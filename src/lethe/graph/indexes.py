"""SIMILAR_TO edge lifecycle — create, sync, enrich, and prune.

Maintains cross-parent SIMILAR_TO edges above a cosine threshold,
enriched with bidirectional NLI scores (support, contradiction,
confidence) via the mandatory DeBERTa NLI sidecar. The NLI kernel
replaces pure cosine weighting in PPR transition matrices.

NLI classification calls the DeBERTa server (/classify_batch) with
(premise, hypothesis) pairs in both directions to derive:

    Raw reductions:
      support_raw   = max(E_fwd, E_bwd)
      contradiction = min(C_fwd, C_bwd)
      independence  = min(N_fwd, N_bwd)
      equivalence   = sqrt(E_fwd · E_bwd)
      confidence    = 1 - max(N_fwd, N_bwd)

    The 4-vector (support, contradiction, independence, equivalence) is
    then L1-normalized to a proper probability simplex (sum = 1.0).
    This guarantees simplex_purity and directional_strength operate on
    well-formed distributions. Confidence is kept separate as it measures
    absolute classifier certainty, not a directional category.

Group-pair pre-filtering avoids O(n^2) full-pairwise: if the max
cross-group similarity is below ``threshold × 0.7``, the pair is
skipped entirely. Full pairwise runs only for promising group pairs.

Called from ``loop/iterate.py`` and ``main.py`` (finalization).
"""

from __future__ import annotations

import asyncio
import logging
import math as _math
import time as _time
from dataclasses import dataclass
from dataclasses import replace as _replace
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

from lethe.embed.smooth import clamp01
from lethe.embed.static_ops import normalize_cosine
from lethe.graph.evidence_ingest import clean_for_embedding
from lethe.graph.schema import (
    NLI_CONFIDENCE_FLOOR,
    NLI_SCORING_THRESHOLD,
    Edge,
    EdgeProps,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
    deberta_contra_baseline,
)

if TYPE_CHECKING:
    from lethe.config.config import NliConfig
    from lethe.graph.store import GraphStore, Tx

log = logging.getLogger(__name__)


_MIN_EDGE_BUDGET: Final[int] = 2000
"""Floor for SIMILAR_TO edge count regardless of evidence size."""

_EDGE_BUDGET_FACTOR: Final[int] = 5
"""Edges per evidence node in the budget formula."""

_MAX_EDGE_BUDGET: Final[int] = 50000
"""Ceiling for SIMILAR_TO edge count to bound sync cost.
Increased from 25000: with 34K+ evidence nodes and degree_cap=40,
25K edges left 26K+ nodes as isolated components (76% unreachable).
50K edges at degree_cap=40 covers ~2500 fully-connected hub nodes
plus sparse connections for the rest, reducing fragmentation."""

_GROUP_PREFILTER_RATIO: Final[float] = 0.7
"""Skip group pairs where max cross-similarity < threshold × this ratio."""

_MAX_DEGREE: Final[int] = 40
"""Per-node degree cap to prevent PPR hub dominance."""

_BRIDGE_RESERVE_FLOOR: Final[int] = 100
"""Minimum edge slots reserved for bridging isolated components."""

_BRIDGE_RESERVE_RATIO: Final[int] = 10
"""Fraction of edge budget reserved for bridges (budget // this)."""

_MAX_BRIDGE_PASSES: Final[int] = 3
"""Greedy bridge passes to connect isolated components."""

_RELAXED_THRESHOLD_RATIO: Final[float] = 0.72
"""Multiplier on threshold for Pass 3 relaxed bridge edges."""

_CONNECTIVITY_RETRY_RATIO: Final[float] = 0.35
"""Bridge retry triggers when this fraction of evidence is connected."""

_BRIDGE_RETRY_THRESHOLD_RATIO: Final[float] = 0.85
"""Threshold relaxation for bridge retry pass."""

_ORPHAN_BUDGET_BOOST_RATIO: Final[float] = 0.7
"""Orphan fraction above which edge budget and factor are boosted.
When >70% of groups are singletons, budget_factor += 3 and cap doubles
to improve connectivity for sparse graphs."""

_ORPHAN_DOMINATED_RATIO: Final[float] = 0.4
"""Fraction of orphan evidence triggering threshold lowering.
Below this, the graph is connected enough that standard thresholds suffice."""

_ORPHAN_SEVERE_RATIO: Final[float] = 0.8
"""Orphan fraction above which the most aggressive threshold relaxation
(_RELAXED_THRESHOLD_RATIO) is applied instead of _BRIDGE_RETRY_THRESHOLD_RATIO."""

_ORPHAN_MIN_EVIDENCE: Final[int] = 100
"""Minimum evidence count for orphan-based threshold adaptation.
Prevents threshold lowering in cold-start scenarios where singletons
are expected (few nodes, nothing to connect yet)."""

_CONFIDENCE_COMMIT_FLOOR: Final[float] = NLI_SCORING_THRESHOLD  # 0.1
"""Minimum NLI confidence for edge creation — aligned with NLI_SCORING_THRESHOLD.

Previously 0.3 while scoring used 0.1, creating a dead zone where edges in
[0.1, 0.3) were treated as enriched in-memory but dropped at commit. Next
iteration treated them as new → re-classified → dropped again (infinite
re-enrichment loop). Now aligned: if scoring considers an edge enriched,
it gets committed to Neo4j."""

_NLI_HEALTH_HIGH_CONTRA: Final[float] = 0.22
"""Baseline-corrected contradiction excess above which an edge is flagged.
With the recalibrated baseline (0.15) for cosine-filtered pairs, excess
of 0.22 corresponds to raw contradiction > 0.37. This catches genuine
semantic conflicts (top ~5-10% of edge pairs) while ignoring the expected
contradiction background for topically similar evidence."""

_NLI_HEALTH_ZERO_RATIO: Final[float] = 0.5
"""Fraction of zero-score edges triggering NLI health warning."""

_NLI_HEALTH_CONTRA_RATIO: Final[float] = 0.40
"""Fraction of baseline-corrected high-contradiction edges triggering
cluster conflict warning. Raised from 0.30 to account for DeBERTa's
natural same-topic contradiction floor (~0.28)."""

_NLI_HEALTH_MIN_CLASSIFIED: Final[int] = 3
"""Minimum classified edges before contradiction ratio is meaningful."""

_SIM_DRIFT_THRESHOLD: Final[float] = 0.08
"""Cosine similarity drift triggering NLI re-enrichment for existing edges."""

_NLI_ATTEMPT_FLOOR: Final[float] = 1e-6
"""Confidence floor distinguishing 'NLI model attempted but returned near-zero'
from 'never attempted'. Edges with confidence in [_NLI_ATTEMPT_FLOOR, NLI_SCORING_THRESHOLD)
were already evaluated by the NLI model and should NOT be re-enriched — the model
determined they are semantically unrelated. Only edges below this floor (truly
unattempted) or with similarity drift are candidates for re-enrichment."""


# ---------------------------------------------------------------------------
# NLI scores — bidirectional DeBERTa classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NliScores:
    """Derived NLI scores for a single (A, B) pair.

    6 scores from 6 raw probabilities (entailment, neutral, contradiction
    in each direction). support/contradiction/confidence feed the PPR kernel;
    independence gates the kernel; equivalence drives MIG redundancy (only
    true bidirectional entailment signals paraphrase-level redundancy).
    """

    support: float
    contradiction: float
    confidence: float
    independence: float = 0.0
    equivalence: float = 0.0


_ZERO_SCORES = NliScores(support=0.0, contradiction=0.0, confidence=0.0)
"""Default scores: triggers graceful degradation at all consumer sites."""


_NLI_BASE_ENRICH_PER_ITER: Final[int] = 12000
"""Base cap on edges to NLI-enrich per iteration."""

_NLI_HARD_MAX_ENRICH: Final[int] = 50000
"""Absolute maximum NLI edges per iteration.

With batch_size=32 and 6 concurrent connections across 2 GPU replicas,
throughput is ~130 pairs/sec → 50K pairs ≈ ~385s.  The previous cap
of 30K left a persistent ~35K backlog when the graph grew by 95K+
edges per iteration, causing repeated NLI_RE_ENRICH cycles.  50K
covers typical growth without extending past the ~6 minute budget."""

_NLI_WALL_CLOCK_BUDGET_S: Final[float] = 30.0
"""Maximum wall-clock seconds for NLI HTTP classification in a single
ctx-phase enrichment call.  Chunks already dispatched run to completion;
new chunks are skipped once the deadline passes.  Deferred edges keep
prior props and are retried next iteration via stale_nli_keys."""


def _nli_text(node: NodeType | None) -> str:
    """Extract clean text for NLI classification, matching embedding text.

    Fallback chain: embed_text → cleaned primary_text → cleaned content.
    """
    if node is None:
        return ""
    if node.embed_text:
        return node.embed_text
    if node.primary_text:
        text = clean_for_embedding(node.primary_text)
        if text:
            return text
    content = getattr(node, "content", "")
    if content:
        text = clean_for_embedding(content)
        if text:
            return text
    log.debug("NLI_EMPTY_TEXT: node=%s has no usable text", node.id)
    return ""


async def _classify_pairs(
    pairs: list[tuple[str, str]],
    config: NliConfig,
    *,
    deadline: float | None = None,
) -> list[NliScores]:
    """Classify (text_a, text_b) pairs via bidirectional NLI.

    Each pair is sent in both directions (A->B, B->A). The 6 raw
    probabilities are reduced to 3 consumed scores per pair.

    Chunks are dispatched in parallel (bounded by config.max_concurrent)
    across round-robin backends for full utilization of both GPU replicas.
    Returns one NliScores per input pair, in order.

    When *deadline* (monotonic timestamp) is set, chunks whose dispatch
    starts after the deadline are skipped with zero scores.  Already-
    dispatched chunks run to completion — this caps wall-clock without
    killing in-flight GPU work.
    """
    if not pairs:
        return []

    bs = config.batch_size
    chunks = [pairs[i : i + bs] for i in range(0, len(pairs), bs)]
    n_chunks = len(chunks)
    timeout = httpx.Timeout(config.timeout_s, connect=10.0)

    urls = [u.strip() for u in config.base_url.split(",") if u.strip()]
    if not urls:
        urls = [config.base_url]
    per_backend_conns = max(2, config.max_concurrent // len(urls))
    limits = httpx.Limits(
        max_connections=per_backend_conns,
        max_keepalive_connections=per_backend_conns,
    )
    clients = [httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits) for url in urls]
    sem = asyncio.Semaphore(config.max_concurrent)
    rr_counter = 0
    backend_failures: list[int] = [0] * len(clients)
    backend_latencies: list[list[float]] = [[] for _ in clients]
    _BACKEND_TRIP_THRESHOLD = 3
    _LATENCY_TRIP_RATIO = 5.0
    _LATENCY_MIN_SAMPLES = 3

    def _pick_backend() -> int:
        nonlocal rr_counter
        idx = rr_counter % len(clients)
        rr_counter += 1
        if backend_failures[idx] >= _BACKEND_TRIP_THRESHOLD:
            alt = min(range(len(clients)), key=lambda i: backend_failures[i])
            if backend_failures[alt] >= _BACKEND_TRIP_THRESHOLD:
                return -1
            return alt
        if len(clients) > 1 and len(backend_latencies[idx]) >= _LATENCY_MIN_SAMPLES:
            my_median = sorted(backend_latencies[idx])[-1 - len(backend_latencies[idx]) // 2]
            best_other = None
            for j in range(len(clients)):
                if j == idx or backend_failures[j] >= _BACKEND_TRIP_THRESHOLD:
                    continue
                if len(backend_latencies[j]) >= _LATENCY_MIN_SAMPLES:
                    other_median = sorted(backend_latencies[j])[
                        -1 - len(backend_latencies[j]) // 2
                    ]
                    if best_other is None or other_median < best_other:
                        best_other = other_median
            if best_other is not None and my_median > best_other * _LATENCY_TRIP_RATIO:
                alt = min(
                    (
                        j
                        for j in range(len(clients))
                        if backend_failures[j] < _BACKEND_TRIP_THRESHOLD
                    ),
                    key=lambda j: (
                        sorted(backend_latencies[j])[-1 - len(backend_latencies[j]) // 2]
                        if len(backend_latencies[j]) >= _LATENCY_MIN_SAMPLES
                        else float("inf")
                    ),
                )
                if alt != idx:
                    log.info(
                        "NLI_LATENCY_REROUTE: backend=%d median=%.1fs > "
                        "%.1f× backend=%d median=%.1fs",
                        idx,
                        my_median,
                        _LATENCY_TRIP_RATIO,
                        alt,
                        sorted(backend_latencies[alt])[-1 - len(backend_latencies[alt]) // 2]
                        if len(backend_latencies[alt]) >= _LATENCY_MIN_SAMPLES
                        else 0,
                    )
                    return alt
        return idx

    n_deadline_skipped = 0

    async def _process_chunk(chunk_idx: int, chunk: list[tuple[str, str]]) -> list[NliScores]:
        nonlocal n_deadline_skipped
        if deadline is not None and _time.monotonic() >= deadline:
            n_deadline_skipped += 1
            return [_ZERO_SCORES] * len(chunk)
        backend_idx = _pick_backend()
        if backend_idx < 0:
            return [_ZERO_SCORES] * len(chunk)
        client = clients[backend_idx]
        t0 = _time.monotonic()
        try:
            async with sem:
                batch_scores = await _classify_chunk(chunk, client)
        except Exception as exc:
            dt = _time.monotonic() - t0
            log.warning(
                "NLI_CHUNK_FAIL: chunk=%d/%d backend=%d err=%s dt=%.1fs — using zero scores",
                chunk_idx + 1,
                n_chunks,
                backend_idx,
                exc,
                dt,
            )
            backend_failures[backend_idx] += 1
            backend_latencies[backend_idx].append(dt)
            return [_ZERO_SCORES] * len(chunk)
        dt = _time.monotonic() - t0
        backend_latencies[backend_idx].append(dt)
        if len(backend_latencies[backend_idx]) > 20:
            backend_latencies[backend_idx] = backend_latencies[backend_idx][-20:]
        n_zero = sum(1 for s in batch_scores if s.confidence == 0.0 and s.support == 0.0)
        if n_zero == len(batch_scores):
            backend_failures[backend_idx] += 1
        elif n_zero <= len(batch_scores) * 0.8:
            backend_failures[backend_idx] = max(0, backend_failures[backend_idx] - 1)
        if n_chunks >= 4 and (chunk_idx + 1) % max(1, n_chunks // 4) == 0:
            log.info(
                "NLI_PROGRESS: chunk=%d/%d",
                chunk_idx + 1,
                n_chunks,
            )
        return batch_scores

    try:
        results = await asyncio.gather(
            *(_process_chunk(i, chunk) for i, chunk in enumerate(chunks))
        )
    finally:
        for client in clients:
            await client.aclose()

    if n_deadline_skipped > 0:
        log.info(
            "NLI_TIME_CAP: skipped=%d/%d chunks (deadline reached), "
            "deferred pairs retried next iteration",
            n_deadline_skipped,
            n_chunks,
        )

    all_scores: list[NliScores] = []
    for chunk_scores in results:
        all_scores.extend(chunk_scores)
    return all_scores


_NEUTRAL_TRIPLE: Final[tuple[float, float, float]] = (0.0, 1.0, 0.0)
"""Neutral (entailment=0, neutral=1, contradiction=0) for failed NLI direction."""

_REFINE_ALPHA: Final[float] = 0.3
"""Maximum relative strength boost from NLI corroboration (30%)."""

_REFINE_TAU: Final[float] = 2.0
"""Saturation scale for corroboration signal: boost ≈ alpha at corr ≫ tau."""

_REFINE_CONTRA_ALPHA: Final[float] = 0.2
"""Maximum relative strength penalty from NLI contradiction excess (20%).
Lower than the boost alpha because false contradiction (DeBERTa noise)
is more common than false support, and we apply baseline correction."""

_REFINE_CONTRA_TAU: Final[float] = 1.5
"""Saturation scale for contradiction penalty. Lower than corroboration
tau — contradiction signals are rarer after baseline subtraction, so
the penalty saturates faster for genuine contradictions."""

_REFINE_EQUIV_WEIGHT: Final[float] = 0.5
"""Equivalence contribution weight for corroboration accumulation.
Bidirectional entailment (equivalence) signals paraphrase-level
agreement and contributes to the corroboration axis. Weighted at 50%
of support since equivalence indicates redundancy (strong agreement)
rather than independent corroboration, but still meaningfully signals
that evidence is well-grounded in the knowledge graph."""


_bidi_fallback_logged = False


async def _classify_chunk(
    pairs: list[tuple[str, str]],
    client: httpx.AsyncClient,
) -> list[NliScores]:
    """Classify one batch chunk via bidirectional NLI endpoint.

    Uses /classify_bidirectional for single-pass fwd+bwd classification,
    halving HTTP round-trips. Falls back to dual /classify_batch calls
    if the bidirectional endpoint is unavailable.
    """
    global _bidi_fallback_logged
    n = len(pairs)
    payload = [{"premise": a, "hypothesis": b} for a, b in pairs]

    try:
        resp = await client.post("/classify_bidirectional", json={"pairs": payload})
        if resp.status_code == 404:
            raise httpx.HTTPStatusError("not found", request=resp.request, response=resp)
        resp.raise_for_status()
        items = resp.json()
        if len(items) != n:
            raise ValueError(f"NLI bidi response length mismatch: sent {n}, got {len(items)}")
        scores: list[NliScores] = []
        for item in items:
            if item.get("oom", False):
                scores.append(_ZERO_SCORES)
                continue
            fwd_s = item["fwd"]
            bwd_s = item["bwd"]
            e_f, n_f, c_f = fwd_s["entailment"], fwd_s["neutral"], fwd_s["contradiction"]
            e_b, n_b, c_b = bwd_s["entailment"], bwd_s["neutral"], bwd_s["contradiction"]
            scores.append(_reduce_bidi(e_f, n_f, c_f, e_b, n_b, c_b))
        return scores
    except (httpx.HTTPStatusError, httpx.HTTPError, OSError, KeyError, ValueError) as exc:
        if not _bidi_fallback_logged:
            log.info(
                "NLI_BIDI_UNAVAILABLE: %s — falling back to dual classify_batch",
                type(exc).__name__,
            )
            _bidi_fallback_logged = True

    fwd_payload = payload
    bwd_payload = [{"premise": b, "hypothesis": a} for a, b in pairs]
    neutral = [_NEUTRAL_TRIPLE] * n

    fwd_raw, bwd_raw = await asyncio.gather(
        _batch_request(client, fwd_payload),
        _batch_request(client, bwd_payload),
        return_exceptions=True,
    )
    fwd_resp = neutral if isinstance(fwd_raw, BaseException) else fwd_raw
    bwd_resp = neutral if isinstance(bwd_raw, BaseException) else bwd_raw
    if isinstance(fwd_raw, BaseException):
        log.warning("NLI_FWD_FAIL: %s — using neutral for %d pairs", fwd_raw, n)
    if isinstance(bwd_raw, BaseException):
        log.warning("NLI_BWD_FAIL: %s — using neutral for %d pairs", bwd_raw, n)
    if isinstance(fwd_raw, BaseException) and isinstance(bwd_raw, BaseException):
        return [_ZERO_SCORES] * n

    scores = []
    for fwd, bwd in zip(fwd_resp, bwd_resp, strict=True):
        e_f, n_f, c_f = fwd
        e_b, n_b, c_b = bwd
        scores.append(_reduce_bidi(e_f, n_f, c_f, e_b, n_b, c_b))
    return scores


def _reduce_bidi(
    e_f: float,
    n_f: float,
    c_f: float,
    e_b: float,
    n_b: float,
    c_b: float,
) -> NliScores:
    """Reduce bidirectional NLI probabilities to edge scores."""
    conf = clamp01(1.0 - max(n_f, n_b))

    sup_raw = max(0.0, max(e_f, e_b))
    con_raw = max(0.0, min(c_f, c_b))
    indep_raw = max(0.0, min(n_f, n_b))
    equiv_raw = _math.sqrt(max(0.0, e_f) * max(0.0, e_b))

    simplex_total = sup_raw + con_raw + indep_raw + equiv_raw
    if simplex_total > 1e-8:
        inv_total = 1.0 / simplex_total
        sup = clamp01(sup_raw * inv_total)
        con = clamp01(con_raw * inv_total)
        indep = clamp01(indep_raw * inv_total)
        equiv = clamp01(equiv_raw * inv_total)
    else:
        sup = con = equiv = 0.0
        indep = 1.0

    return NliScores(
        support=sup,
        contradiction=con,
        confidence=conf,
        independence=indep,
        equivalence=equiv,
    )


async def _batch_request(
    client: httpx.AsyncClient,
    payload: list[dict[str, str]],
    *,
    max_retries: int = 2,
) -> list[tuple[float, float, float]]:
    """Single /classify_batch call with retry on transient failures."""
    last_exc: BaseException = ValueError("no attempts")
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post("/classify_batch", json={"pairs": payload})
            resp.raise_for_status()
            items = resp.json()
            if len(items) != len(payload):
                raise ValueError(
                    f"NLI response length mismatch: sent {len(payload)}, got {len(items)}"
                )
            results: list[tuple[float, float, float]] = []
            n_oom = 0
            for item in items:
                if item.get("oom", False):
                    results.append(_NEUTRAL_TRIPLE)
                    n_oom += 1
                else:
                    s = item["scores"]
                    results.append(
                        (float(s["entailment"]), float(s["neutral"]), float(s["contradiction"]))
                    )
            if n_oom > 0:
                log.warning("NLI_OOM_RECEIVED: %d/%d pairs OOM neutral", n_oom, len(items))
            return results
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
            last_exc = exc
            if attempt < max_retries:
                await asyncio.sleep(1.0 * (2**attempt))
    raise last_exc


# ---------------------------------------------------------------------------
# SIMILAR_TO edge computation and sync
# ---------------------------------------------------------------------------


_BLOCK_TILE_SIZE: Final[int] = 4096
"""Tile size for blocked matrix similarity when groups are degenerate.
Chosen to fit ~4096×1024 float32 tiles (~16 MB) in L3 cache while
keeping the matmul large enough for BLAS multi-threading."""

_SINGLETON_RATIO_THRESHOLD: Final[float] = 0.5
"""Switch to blocked-matrix path when this fraction of groups are singletons."""


def _blocked_matrix_candidates(
    node_ids: list[NodeId],
    embs: np.ndarray,
    parent_ids: np.ndarray,
    threshold: float,
    non_similar_adjacent: set[tuple[str, str]],
    *,
    new_node_mask: np.ndarray | None = None,
) -> list[tuple[float, NodeId, NodeId]]:
    """Vectorized blocked-matrix pairwise similarity for degenerate groups.

    When ``new_node_mask`` is provided (bool array, True for new nodes),
    only pairs where at least one node is new are emitted. This enables
    incremental computation: O(delta×n) instead of O(n²).

    When most groups are singletons, the O(G²) Python group-pair loop
    becomes the bottleneck (~1660s for 29K nodes). This function replaces
    it with tiled BLAS matrix multiplies that run ~50-100x faster by
    keeping the hot path in NumPy/BLAS.

    Candidate extraction is fully vectorized: after BLAS matmul, NumPy
    fancy-indexing replaces the per-element Python loop, and
    non_similar_adjacent filtering uses a pre-built set of index pairs
    for O(1) lookup without per-candidate string conversion.
    """
    n = len(node_ids)
    if n < 2:
        return []

    tile = _BLOCK_TILE_SIZE
    nid_strs = [str(nid) for nid in node_ids]

    non_sim_idx: set[tuple[int, int]] | None = None
    if non_similar_adjacent:
        str_to_idx = {s: i for i, s in enumerate(nid_strs)}
        non_sim_idx = set()
        for sa, sb in non_similar_adjacent:
            ia = str_to_idx.get(sa)
            ib = str_to_idx.get(sb)
            if ia is not None and ib is not None:
                non_sim_idx.add((min(ia, ib), max(ia, ib)))

    tile_has_new: np.ndarray | None = None
    if new_node_mask is not None:
        tile_has_new = np.array(
            [np.any(new_node_mask[s : min(s + tile, n)]) for s in range(0, n, tile)]
        )

    all_sims: list[np.ndarray] = []
    all_idx_a: list[np.ndarray] = []
    all_idx_b: list[np.ndarray] = []

    for i_start in range(0, n, tile):
        i_end = min(i_start + tile, n)
        i_tile_idx = i_start // tile
        embs_a = embs[i_start:i_end]

        j_start_min = i_start
        for j_start in range(j_start_min, n, tile):
            j_end = min(j_start + tile, n)
            j_tile_idx = j_start // tile

            if (
                tile_has_new is not None
                and not tile_has_new[i_tile_idx]
                and not tile_has_new[j_tile_idx]
            ):
                continue

            embs_b = embs[j_start:j_end]

            sim_block = embs_a @ embs_b.T

            if i_start == j_start:
                np.fill_diagonal(sim_block, 0.0)

            parents_a = parent_ids[i_start:i_end]
            parents_b = parent_ids[j_start:j_end]
            same_parent = parents_a[:, None] == parents_b[None, :]
            sim_block[same_parent] = 0.0

            if i_start == j_start:
                rows_local, cols_local = np.triu_indices(
                    i_end - i_start,
                    k=1,
                    m=j_end - j_start,
                )
                mask = sim_block[rows_local, cols_local] >= threshold
                rows_above = rows_local[mask]
                cols_above = cols_local[mask]
                sims_above = sim_block[rows_above, cols_above]
            else:
                rows_above, cols_above = np.where(sim_block >= threshold)
                if len(rows_above) == 0:
                    continue
                sims_above = sim_block[rows_above, cols_above]

            gi = rows_above + i_start
            gj = cols_above + j_start

            ordered = gi < gj
            gi, gj, sims_above = gi[ordered], gj[ordered], sims_above[ordered]

            if len(gi) == 0:
                continue

            all_sims.append(sims_above)
            all_idx_a.append(gi)
            all_idx_b.append(gj)

    if not all_sims:
        return []

    flat_sims = np.concatenate(all_sims)
    flat_a = np.concatenate(all_idx_a)
    flat_b = np.concatenate(all_idx_b)

    if non_sim_idx:
        keep = np.ones(len(flat_sims), dtype=bool)
        for k in range(len(flat_sims)):
            if (int(flat_a[k]), int(flat_b[k])) in non_sim_idx:
                keep[k] = False
        flat_sims = flat_sims[keep]
        flat_a = flat_a[keep]
        flat_b = flat_b[keep]

    if new_node_mask is not None:
        involves_new = new_node_mask[flat_a] | new_node_mask[flat_b]
        flat_sims = flat_sims[involves_new]
        flat_a = flat_a[involves_new]
        flat_b = flat_b[involves_new]

    # NOTE: Pre-cap by degree was here previously but removed because it
    # eliminated cross-component bridge candidates before Pass 2/3 of
    # compute_similar_pairs could use them. Degree enforcement is already
    # done inside compute_similar_pairs (Pass 1 line 994, Pass 2 line 1054,
    # Pass 3 line 1120). Pre-capping here caused graph fragmentation in
    # orphan-dominated sessions where bridging is most critical.
    # Memory guard: if candidate count is extreme, apply a soft volume cap
    # that preserves bridge-eligible pairs (keeps top N*MAX_DEGREE*2 by sim).
    _VOLUME_FACTOR = _MAX_DEGREE * 2
    if len(flat_sims) > n * _VOLUME_FACTOR:
        topk = n * _VOLUME_FACTOR
        partition_idx = np.argpartition(-flat_sims, topk)[:topk]
        flat_sims = flat_sims[partition_idx]
        flat_a = flat_a[partition_idx]
        flat_b = flat_b[partition_idx]

    candidates = [
        (float(flat_sims[k]), node_ids[int(flat_a[k])], node_ids[int(flat_b[k])])
        for k in range(len(flat_sims))
    ]

    return candidates


def compute_similar_pairs(
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    typed_edges: tuple[Edge, ...] = (),
    *,
    new_node_ids: frozenset[str] | None = None,
) -> tuple[Edge, ...]:
    """Compute cross-parent SIMILAR_TO edges above threshold.

    Only creates edges between nodes with *different* parents (via
    PRODUCED/SUBTASK_OF). Intra-parent similarity is noise — chunks
    from the same research share topic trivially. SIMILAR_TO provides
    inter-topic PPR topology only.

    When ``new_node_ids`` is provided, only emits candidate pairs where
    at least one node is new. Tiles containing exclusively old nodes
    are skipped entirely, reducing compute from O(n²) to O(delta×n).

    Two code paths:
    - **Blocked matrix** (fast): when >50% of groups are singletons
      (typical in multi-session runs where orphaned evidence dominates),
      falls through to tiled BLAS matmul with vectorized cross-parent
      mask. ~50-100x faster than the group-pair loop for 29K+ nodes.
    - **Group-pair** (original): when groups have meaningful structure,
      pre-filters on max cross-group similarity to avoid O(n²).
    """
    if new_node_ids is not None and len(new_node_ids) == 0:
        log.debug(
            "SIMILAR_SKIP_INCREMENTAL: 0 new nodes → 0 candidates (existing edges preserved)"
        )
        return ()

    non_similar_adjacent: set[tuple[str, str]] = set()
    for e in typed_edges:
        if e.etype != EdgeType.SIMILAR_TO:
            non_similar_adjacent.add((str(e.src), str(e.tgt)))
            non_similar_adjacent.add((str(e.tgt), str(e.src)))

    parents_of: dict[str, set[str]] = {}
    for e in typed_edges:
        if e.etype == EdgeType.PRODUCED:
            parents_of.setdefault(str(e.tgt), set()).add(str(e.src))

    groups: dict[str, list[tuple[NodeId, np.ndarray]]] = {}
    for nid, node in all_nodes.items():
        if not isinstance(node, EvidenceNode):
            continue
        if node.superseded:
            continue
        if node.has_embedding:
            nid_str = str(nid)
            node_parents = parents_of.get(nid_str)
            if not node_parents:
                groups.setdefault(nid_str, []).append((nid, node.embedding))
            else:
                for p in node_parents:
                    groups.setdefault(p, []).append((nid, node.embedding))

    allow_intra = len(groups) < 2
    if allow_intra:
        single_key = next(iter(groups)) if groups else None
        if single_key is None or len(groups[single_key]) < 2:
            n_items = sum(len(v) for v in groups.values())
            log.debug(
                "SIMILAR_SKIP: groups=%d items=%d (need >=2 evidence)",
                len(groups),
                n_items,
            )
            return ()
        log.debug(
            "SIMILAR_INTRA: single parent, %d evidence, threshold=%.2f",
            len(groups[single_key]),
            threshold,
        )

    group_keys = list(groups.keys())
    node_group_membership: dict[str, set[str]] = {}
    for gk, items in groups.items():
        for nid_item, _ in items:
            node_group_membership.setdefault(str(nid_item), set()).add(gk)

    n_singletons = sum(1 for gk in group_keys if len(groups[gk]) == 1)
    use_blocked = (
        not allow_intra
        and len(group_keys) > 100
        and (n_singletons / len(group_keys) >= _SINGLETON_RATIO_THRESHOLD)
    )

    log.debug(
        "SIMILAR_GROUPS: n=%d sizes=%s singletons=%d/%d blocked=%s",
        len(group_keys),
        [len(groups[k]) for k in group_keys[:10]],
        n_singletons,
        len(group_keys),
        use_blocked,
    )
    n_evidence = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))
    n_orphan_est = sum(1 for gk in group_keys if len(groups[gk]) == 1)
    orphan_frac = n_orphan_est / max(len(group_keys), 1)
    budget_factor = (
        _EDGE_BUDGET_FACTOR + 3
        if orphan_frac > _ORPHAN_BUDGET_BOOST_RATIO
        else _EDGE_BUDGET_FACTOR
    )
    budget_cap = (
        _MAX_EDGE_BUDGET * 2 if orphan_frac > _ORPHAN_BUDGET_BOOST_RATIO else _MAX_EDGE_BUDGET
    )
    max_edges = max(_MIN_EDGE_BUDGET, min(n_evidence * budget_factor, budget_cap))
    candidates: list[tuple[float, NodeId, NodeId]] = []

    group_embs: dict[str, np.ndarray] = {}
    expected_dim: int | None = None
    for gk in group_keys:
        raw = [emb for _, emb in groups[gk]]
        if expected_dim is None:
            expected_dim = raw[0].shape[0]
        filtered = [e for e in raw if e.shape[0] == expected_dim]
        if len(filtered) < len(raw):
            groups[gk] = [(nid, emb) for nid, emb in groups[gk] if emb.shape[0] == expected_dim]
        if not filtered:
            continue
        stacked = np.stack(filtered)
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        group_embs[gk] = stacked / np.maximum(norms, 1e-8)
    group_keys = [gk for gk in group_keys if gk in group_embs]

    if use_blocked and expected_dim is not None:
        t_blocked = _time.monotonic()
        all_node_list: list[NodeId] = []
        all_emb_list: list[np.ndarray] = []
        parent_label_map: dict[str, int] = {}
        parent_labels: list[int] = []
        is_new_list: list[bool] = []
        label_counter = 0
        node_seen: dict[str, int] = {}

        for gk in group_keys:
            if gk not in parent_label_map:
                parent_label_map[gk] = label_counter
                label_counter += 1
            gk_label = parent_label_map[gk]
            embs_normed = group_embs[gk]
            for local_idx, (nid_item, _emb) in enumerate(groups[gk]):
                nid_s = str(nid_item)
                if nid_s in node_seen:
                    continue
                node_seen[nid_s] = len(all_node_list)
                all_node_list.append(nid_item)
                all_emb_list.append(embs_normed[local_idx])
                parent_labels.append(gk_label)
                is_new_list.append(new_node_ids is not None and nid_s in new_node_ids)

        if len(all_node_list) >= 2:
            block_new_mask: np.ndarray | None = None
            if new_node_ids is not None:
                new_flags = np.array(is_new_list, dtype=bool)
                order = np.argsort(~new_flags, kind="stable")
                all_node_list = [all_node_list[i] for i in order]
                all_emb_list = [all_emb_list[i] for i in order]
                parent_labels = [parent_labels[i] for i in order]
                is_new_list = [is_new_list[i] for i in order]
                block_new_mask = np.array(is_new_list, dtype=bool)

            flat_embs = np.stack(all_emb_list)
            norms = np.linalg.norm(flat_embs, axis=1, keepdims=True)
            flat_embs = flat_embs / np.maximum(norms, 1e-8)
            parent_arr = np.array(parent_labels, dtype=np.int32)

            candidates = _blocked_matrix_candidates(
                all_node_list,
                flat_embs,
                parent_arr,
                threshold,
                non_similar_adjacent,
                new_node_mask=block_new_mask,
            )
            dt_blocked = _time.monotonic() - t_blocked
            n_new_in_block = sum(is_new_list) if new_node_ids is not None else len(all_node_list)
            log.info(
                "SIMILAR_BLOCKED: n=%d new=%d candidates=%d threshold=%.3f elapsed=%.1fs",
                len(all_node_list),
                n_new_in_block,
                len(candidates),
                threshold,
                dt_blocked,
            )
    else:
        if allow_intra:
            for gk in group_keys:
                items = groups[gk]
                embs_normed = group_embs[gk]
                if len(items) < 2:
                    continue
                self_sim = embs_normed @ embs_normed.T
                for i_local in range(len(items)):
                    for j_local in range(i_local + 1, len(items)):
                        sim_val = float(self_sim[i_local, j_local])
                        if sim_val < threshold:
                            continue
                        nid_a, nid_b = items[i_local][0], items[j_local][0]
                        if (str(nid_a), str(nid_b)) in non_similar_adjacent:
                            continue
                        candidates.append((sim_val, nid_a, nid_b))

        for gi in range(len(group_keys)):
            items_a = groups[group_keys[gi]]
            embs_a_normed = group_embs[group_keys[gi]]

            for gj in range(gi + 1, len(group_keys)):
                items_b = groups[group_keys[gj]]
                embs_b_normed = group_embs[group_keys[gj]]

                cross_sim = embs_a_normed @ embs_b_normed.T
                max_cross = float(cross_sim.max()) if cross_sim.size > 0 else 0.0
                if max_cross < threshold * _GROUP_PREFILTER_RATIO:
                    continue
                above = np.argwhere(cross_sim >= threshold)
                for idx in above:
                    i_local, j_local = int(idx[0]), int(idx[1])
                    nid_a = items_a[i_local][0]
                    nid_b = items_b[j_local][0]
                    if nid_a == nid_b:
                        continue
                    if (str(nid_a), str(nid_b)) in non_similar_adjacent:
                        continue
                    groups_a = node_group_membership.get(str(nid_a), set())
                    groups_b = node_group_membership.get(str(nid_b), set())
                    if groups_a == groups_b and not allow_intra:
                        continue
                    candidates.append((float(cross_sim[i_local, j_local]), nid_a, nid_b))

    candidates.sort(key=lambda x: -x[0])
    max_degree = _MAX_DEGREE
    degree: dict[str, int] = {}
    edges: list[Edge] = []
    n_degree_dropped = 0
    used_pairs: set[tuple[str, str]] = set()

    # Union-Find for connected component tracking.
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    # Collect all node IDs from candidates for component analysis.
    all_node_ids: set[str] = set()
    for _sim, nid_a, nid_b in candidates:
        all_node_ids.add(str(nid_a))
        all_node_ids.add(str(nid_b))

    # Reserve 10% of edge budget for bridging isolated components.
    bridge_reserve = max(_BRIDGE_RESERVE_FLOOR, max_edges // _BRIDGE_RESERVE_RATIO)
    quality_budget = max_edges - bridge_reserve

    # Pass 1: Greedy quality edges (highest similarity first) with degree cap.
    for sim, nid_a, nid_b in candidates:
        if len(edges) >= quality_budget:
            break
        ka, kb = str(nid_a), str(nid_b)
        if degree.get(ka, 0) >= max_degree or degree.get(kb, 0) >= max_degree:
            n_degree_dropped += 1
            continue
        pair_key = (min(ka, kb), max(ka, kb))
        used_pairs.add(pair_key)
        degree[ka] = degree.get(ka, 0) + 1
        degree[kb] = degree.get(kb, 0) + 1
        _union(ka, kb)
        edges.append(
            Edge(
                src=nid_a,
                tgt=nid_b,
                etype=EdgeType.SIMILAR_TO,
                props=EdgeProps(similarity=normalize_cosine(sim)),
            )
        )

    n_quality = len(edges)

    # Pass 2: Bridge disconnected components to the largest component.
    # Multi-pass: first bridge directly to largest, then bridge remaining
    # through any already-connected component (transitive bridging).
    component_sizes: dict[str, int] = {}
    for nid in all_node_ids:
        root = _find(nid)
        component_sizes[root] = component_sizes.get(root, 0) + 1
    largest_root = (
        max(component_sizes, key=lambda k: component_sizes[k]) if component_sizes else ""
    )

    n_bridges = 0
    if largest_root:
        for _pass in range(_MAX_BRIDGE_PASSES):
            if len(edges) >= max_edges:
                break
            best_bridge: dict[str, tuple[float, NodeId, NodeId]] = {}
            for sim, nid_a, nid_b in candidates:
                ka, kb = str(nid_a), str(nid_b)
                pair_key = (min(ka, kb), max(ka, kb))
                if pair_key in used_pairs:
                    continue
                ra, rb = _find(ka), _find(kb)
                if ra == rb:
                    continue
                in_main_a = _find(ka) == _find(largest_root)
                in_main_b = _find(kb) == _find(largest_root)
                if not (in_main_a or in_main_b):
                    continue
                isolated_root = rb if in_main_a else ra
                if isolated_root not in best_bridge or sim > best_bridge[isolated_root][0]:
                    best_bridge[isolated_root] = (sim, nid_a, nid_b)

            if not best_bridge:
                break
            for _comp_root, (sim, nid_a, nid_b) in sorted(
                best_bridge.items(), key=lambda x: -x[1][0]
            ):
                if len(edges) >= max_edges:
                    break
                ka, kb = str(nid_a), str(nid_b)
                if degree.get(ka, 0) >= max_degree or degree.get(kb, 0) >= max_degree:
                    continue
                pair_key = (min(ka, kb), max(ka, kb))
                used_pairs.add(pair_key)
                degree[ka] = degree.get(ka, 0) + 1
                degree[kb] = degree.get(kb, 0) + 1
                _union(ka, kb)
                n_bridges += 1
                edges.append(
                    Edge(
                        src=nid_a,
                        tgt=nid_b,
                        etype=EdgeType.SIMILAR_TO,
                        props=EdgeProps(similarity=normalize_cosine(sim)),
                    )
                )

    n_components_after = len({_find(nid) for nid in all_node_ids}) if all_node_ids else 0

    # Pass 3: Relaxed bridge — recompute low-threshold similarity for
    # isolated components that couldn't be bridged via standard candidates.
    relaxed_threshold = threshold * _RELAXED_THRESHOLD_RATIO
    isolated_nodes: set[str] = set()
    if largest_root and n_components_after > 1:
        for nid in all_node_ids:
            if _find(nid) != _find(largest_root):
                isolated_nodes.add(nid)

    if isolated_nodes and len(edges) < max_edges and group_embs:
        nid_to_emb: dict[str, np.ndarray] = {}
        for gk, items in groups.items():
            embs_normed = group_embs.get(gk)
            if embs_normed is None:
                continue
            for idx, (nid_item, _) in enumerate(items):
                nid_to_emb[str(nid_item)] = embs_normed[idx]

        main_nodes = [
            nid for nid in all_node_ids if _find(nid) == _find(largest_root) and nid in nid_to_emb
        ]
        iso_list = [nid for nid in isolated_nodes if nid in nid_to_emb]

        if main_nodes and iso_list:
            main_embs = np.stack([nid_to_emb[n] for n in main_nodes])
            iso_embs = np.stack([nid_to_emb[n] for n in iso_list])
            bridge_sim = iso_embs @ main_embs.T

            iso_component_best: dict[str, tuple[float, str, str]] = {}
            for i_iso in range(len(iso_list)):
                best_j = int(bridge_sim[i_iso].argmax())
                sim_val = float(bridge_sim[i_iso, best_j])
                if sim_val < relaxed_threshold:
                    continue
                iso_root = _find(iso_list[i_iso])
                if iso_root not in iso_component_best or sim_val > iso_component_best[iso_root][0]:
                    iso_component_best[iso_root] = (sim_val, iso_list[i_iso], main_nodes[best_j])

            n_relaxed = 0
            for _comp_root, (sim_val, iso_nid, main_nid) in sorted(
                iso_component_best.items(), key=lambda x: -x[1][0]
            ):
                if len(edges) >= max_edges:
                    break
                pair_key = (min(iso_nid, main_nid), max(iso_nid, main_nid))
                if pair_key in used_pairs:
                    continue
                if degree.get(iso_nid, 0) >= max_degree or degree.get(main_nid, 0) >= max_degree:
                    continue
                if (iso_nid, main_nid) in non_similar_adjacent:
                    continue
                used_pairs.add(pair_key)
                degree[iso_nid] = degree.get(iso_nid, 0) + 1
                degree[main_nid] = degree.get(main_nid, 0) + 1
                _union(iso_nid, main_nid)
                n_bridges += 1
                n_relaxed += 1
                edges.append(
                    Edge(
                        src=NodeId(iso_nid),
                        tgt=NodeId(main_nid),
                        etype=EdgeType.SIMILAR_TO,
                        props=EdgeProps(similarity=normalize_cosine(sim_val)),
                    )
                )
            if n_relaxed:
                log.info(
                    "SIMILAR_RELAXED_BRIDGE: threshold=%.3f connected %d additional components",
                    relaxed_threshold,
                    n_relaxed,
                )
            n_components_after = len({_find(nid) for nid in all_node_ids})

    if n_degree_dropped > 0 or len(candidates) > max_edges or n_bridges > 0:
        log.info(
            "SIMILAR_CAP: %d candidates → %d edges (degree_cap=%d dropped=%d global_cap=%d "
            "quality=%d bridges=%d components=%d)",
            len(candidates),
            len(edges),
            max_degree,
            n_degree_dropped,
            max_edges,
            n_quality,
            n_bridges,
            n_components_after,
        )
    return tuple(edges)


@dataclass(frozen=True, slots=True)
class SimilarSyncPlan:
    """Intermediate state between read and write phases of sync.

    Separates Neo4j reads from NLI HTTP calls to avoid holding
    a transaction open during network I/O.
    """

    desired: tuple[Edge, ...]
    desired_keys: set[tuple[str, str]]
    existing_keys: set[tuple[str, str]]
    enriched_existing_keys: set[tuple[str, str]]
    stale_nli_keys: set[tuple[str, str]]
    new_edges: tuple[Edge, ...]
    stale_edges: tuple[Edge, ...]
    existing_props: dict[tuple[str, str], EdgeProps]
    t_pairs: float
    n_evidence: int


async def prepare_similar_sync(
    tx: Tx,
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    typed_edges: tuple[Edge, ...] = (),
    *,
    prev_evidence_ids: frozenset[str] | None = None,
    session_id: str = "",
) -> SimilarSyncPlan:
    """Phase 1: read graph state and compute which edges need NLI.

    Pure reads — safe to run in a short transaction.

    When ``prev_evidence_ids`` is provided, uses incremental mode:
    existing SIMILAR_TO edges between previously-known nodes are
    preserved from Neo4j, and only new×all pairs are recomputed.
    This reduces O(n²) to O(delta×n) when delta << n.
    """
    t0 = _time.monotonic()
    n_evidence = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))

    # Detect orphan-dominated graphs to avoid expensive double-compute.
    # Build parents_of once (O(edges)) then count orphans (O(nodes)).
    produced_targets: set[str] = set()
    for e in typed_edges:
        if e.etype == EdgeType.PRODUCED:
            produced_targets.add(str(e.tgt))
    n_orphans = 0
    for nid, node in all_nodes.items():
        if (
            isinstance(node, EvidenceNode)
            and not node.superseded
            and node.has_embedding
            and str(nid) not in produced_targets
        ):
            n_orphans += 1
    orphan_ratio = n_orphans / max(n_evidence, 1)
    orphan_dominated = n_evidence > _ORPHAN_MIN_EVIDENCE and orphan_ratio > _ORPHAN_DOMINATED_RATIO

    effective_threshold = threshold
    if orphan_dominated:
        if orphan_ratio > _ORPHAN_SEVERE_RATIO:
            effective_threshold = threshold * _RELAXED_THRESHOLD_RATIO
        else:
            effective_threshold = threshold * _BRIDGE_RETRY_THRESHOLD_RATIO
        log.info(
            "SIMILAR_THRESHOLD_LOWER: orphan_ratio=%.2f lowering threshold %.3f→%.3f",
            orphan_ratio,
            threshold,
            effective_threshold,
        )

    current_ev_ids = frozenset(
        str(nid) for nid, n in all_nodes.items() if isinstance(n, EvidenceNode)
    )
    incremental_ids: frozenset[str] | None = None
    _MIN_INCREMENTAL_RATIO = 0.3
    if prev_evidence_ids is not None and len(prev_evidence_ids) > 0:
        new_ids = current_ev_ids - prev_evidence_ids
        if len(new_ids) < len(current_ev_ids) * _MIN_INCREMENTAL_RATIO:
            incremental_ids = new_ids
            log.info(
                "SIMILAR_INCREMENTAL: %d new / %d total evidence — computing delta×all only",
                len(new_ids),
                len(current_ev_ids),
            )

    desired = compute_similar_pairs(
        all_nodes,
        effective_threshold,
        typed_edges,
        new_node_ids=incremental_ids,
    )

    t_pairs = _time.monotonic() - t0

    if session_id:
        result = await tx.run(
            "MATCH (a:Node)-[r:SIMILAR_TO]->(b:Node) "
            "WHERE a.session_id = $sid AND b.session_id = $sid "
            "RETURN a.id AS src, b.id AS tgt, r.similarity AS sim, "
            "r.confidence AS conf, r.support AS sup, r.contradiction AS con, "
            "r.independence AS indep, r.equivalence AS equiv",
            sid=session_id,
        )
    else:
        result = await tx.run(
            "MATCH (a:Node)-[r:SIMILAR_TO]->(b:Node) "
            "RETURN a.id AS src, b.id AS tgt, r.similarity AS sim, "
            "r.confidence AS conf, r.support AS sup, r.contradiction AS con, "
            "r.independence AS indep, r.equivalence AS equiv"
        )
    existing_keys: set[tuple[str, str]] = set()
    existing_sim: dict[tuple[str, str], float] = {}
    existing_props: dict[tuple[str, str], EdgeProps] = {}
    enriched_existing_keys: set[tuple[str, str]] = set()
    stale_nli_keys: set[tuple[str, str]] = set()
    existing_edges_by_key: dict[tuple[str, str], Edge] = {}
    async for record in result:
        fwd = (record["src"], record["tgt"])
        existing_keys.add(fwd)
        existing_keys.add((fwd[1], fwd[0]))
        existing_sim[fwd] = float(record["sim"] or 0.0)
        conf = record["conf"]
        props = EdgeProps(
            similarity=float(record["sim"] or 0.0),
            support=float(record["sup"] or 0.0),
            contradiction=float(record["con"] or 0.0),
            confidence=float(conf or 0.0),
            independence=float(record["indep"] or 0.0),
            equivalence=float(record["equiv"] or 0.0),
        )
        existing_props[fwd] = props
        existing_edges_by_key[fwd] = Edge(
            src=NodeId(fwd[0]),
            tgt=NodeId(fwd[1]),
            etype=EdgeType.SIMILAR_TO,
            props=props,
        )
        if conf is not None and conf >= NLI_SCORING_THRESHOLD:
            enriched_existing_keys.add(fwd)
            enriched_existing_keys.add((fwd[1], fwd[0]))
        if conf is None or conf < _NLI_ATTEMPT_FLOOR:
            stale_nli_keys.add(fwd)

    if incremental_ids is not None:
        incremental_keys = {(str(e.src), str(e.tgt)) for e in desired}
        incremental_keys |= {(t, s) for s, t in incremental_keys}
        preserved: list[Edge] = []
        for fwd, edge in existing_edges_by_key.items():
            if fwd not in incremental_keys and (fwd[1], fwd[0]) not in incremental_keys:
                preserved.append(edge)
        desired = tuple(preserved) + desired
        log.info(
            "SIMILAR_MERGE: preserved=%d incremental=%d total=%d",
            len(preserved),
            len(desired) - len(preserved),
            len(desired),
        )

    connected_nodes: set[str] = set()
    for e in desired:
        connected_nodes.add(str(e.src))
        connected_nodes.add(str(e.tgt))
    connected_ratio = len(connected_nodes) / max(n_evidence, 1)

    if connected_ratio < _CONNECTIVITY_RETRY_RATIO and n_evidence > _ORPHAN_MIN_EVIDENCE:
        retry_threshold = threshold * _RELAXED_THRESHOLD_RATIO * _BRIDGE_RETRY_THRESHOLD_RATIO
        log.info(
            "SIMILAR_CONNECTIVITY_RETRY: connected_ratio=%.2f < %.2f, "
            "retrying with threshold=%.3f",
            connected_ratio,
            _CONNECTIVITY_RETRY_RATIO,
            retry_threshold,
        )
        retry_edges = compute_similar_pairs(all_nodes, retry_threshold, typed_edges)
        if incremental_ids is not None:
            existing_desired_keys = {(str(e.src), str(e.tgt)) for e in desired}
            extra = tuple(
                e for e in retry_edges if (str(e.src), str(e.tgt)) not in existing_desired_keys
            )
            desired = desired + extra
            log.info(
                "SIMILAR_CONNECTIVITY_MERGE: kept=%d added=%d total=%d",
                len(desired) - len(extra),
                len(extra),
                len(desired),
            )
        else:
            desired = retry_edges

    desired_keys: set[tuple[str, str]] = set()
    for edge in desired:
        k = (str(edge.src), str(edge.tgt))
        desired_keys.add(k)
        desired_keys.add((k[1], k[0]))

    new_edges = tuple(e for e in desired if (str(e.src), str(e.tgt)) not in existing_keys)
    new_edge_keys = {(str(e.src), str(e.tgt)) for e in new_edges}

    for e in desired:
        k = (str(e.src), str(e.tgt))
        if k in new_edge_keys or k in stale_nli_keys:
            continue
        old_sim = existing_sim.get(k)
        if old_sim is not None and abs(e.props.similarity - old_sim) > _SIM_DRIFT_THRESHOLD:
            stale_nli_keys.add(k)

    stale_edges = tuple(
        e
        for e in desired
        if (str(e.src), str(e.tgt)) not in new_edge_keys
        and (
            (str(e.src), str(e.tgt)) in stale_nli_keys
            or (str(e.tgt), str(e.src)) in stale_nli_keys
        )
    )

    return SimilarSyncPlan(
        desired=desired,
        desired_keys=desired_keys,
        existing_keys=existing_keys,
        enriched_existing_keys=enriched_existing_keys,
        stale_nli_keys=stale_nli_keys,
        new_edges=new_edges,
        stale_edges=stale_edges,
        existing_props=existing_props,
        t_pairs=t_pairs,
        n_evidence=n_evidence,
    )


async def enrich_plan_with_nli(
    plan: SimilarSyncPlan,
    all_nodes: dict[NodeId, NodeType],
    nli_config: NliConfig,
    *,
    nli_cache: dict[tuple[str, str], NliScores] | None = None,
    wall_clock_budget_s: float = _NLI_WALL_CLOCK_BUDGET_S,
) -> tuple[Edge, ...]:
    """Phase 2: NLI enrichment — runs OUTSIDE any Neo4j transaction.

    Returns the final desired edge set with NLI scores populated.
    When ``nli_cache`` is provided (from the previous iteration's
    ``incremental_nli_enrich`` or from the global session cache),
    pre-classified pairs are merged before HTTP calls, reducing
    redundant GPU work.

    The cache lookup is symmetric: (A, B) and (B, A) resolve to the
    same NLI scores. This is critical because the edge plan's pair
    ordering depends on node IDs which change across iterations.

    ``wall_clock_budget_s``: maximum seconds for NLI HTTP classification.
    Chunks exceeding the deadline return zero scores; deferred edges
    retain prior props and are retried next iteration.
    """
    to_enrich = plan.new_edges + plan.stale_edges
    desired = plan.desired
    if to_enrich:
        pre_resolved: list[Edge] = []
        still_needed: list[Edge] = []
        if nli_cache:
            for e in to_enrich:
                k = (str(e.src), str(e.tgt))
                kr = (str(e.tgt), str(e.src))
                cached = nli_cache.get(k) or nli_cache.get(kr)
                if cached is not None:
                    pre_resolved.append(
                        Edge(
                            src=e.src,
                            tgt=e.tgt,
                            etype=e.etype,
                            props=EdgeProps(
                                similarity=e.props.similarity,
                                support=cached.support,
                                contradiction=cached.contradiction,
                                confidence=cached.confidence,
                                independence=cached.independence,
                                equivalence=cached.equivalence,
                            ),
                        )
                    )
                else:
                    still_needed.append(e)
            if pre_resolved:
                log.info(
                    "NLI_CACHE_HIT: %d/%d edges resolved from cache, %d still need HTTP",
                    len(pre_resolved),
                    len(to_enrich),
                    len(still_needed),
                )
            to_enrich = still_needed

        _deadline = _time.monotonic() + wall_clock_budget_s if wall_clock_budget_s > 0 else None
        enriched = (
            await _enrich_with_nli(
                tuple(to_enrich),
                all_nodes,
                nli_config,
                deadline=_deadline,
            )
            if to_enrich
            else ()
        )
        if pre_resolved:
            enriched = tuple(pre_resolved) + tuple(enriched)

        if nli_cache is not None:
            for e in enriched:
                if e.props.confidence >= _NLI_ATTEMPT_FLOOR:
                    scores = NliScores(
                        support=e.props.support,
                        contradiction=e.props.contradiction,
                        confidence=e.props.confidence,
                        independence=e.props.independence,
                        equivalence=e.props.equivalence,
                    )
                    nli_cache[(str(e.src), str(e.tgt))] = scores
                    nli_cache[(str(e.tgt), str(e.src))] = scores

        enriched_map = {(str(e.src), str(e.tgt)): e for e in enriched}

        def _resolve(e: Edge) -> Edge:
            k = (str(e.src), str(e.tgt))
            hit = enriched_map.get(k)
            if hit is not None:
                return hit
            existing = plan.existing_props.get(k)
            if existing is not None and existing.confidence >= NLI_SCORING_THRESHOLD:
                return Edge(
                    src=e.src,
                    tgt=e.tgt,
                    etype=e.etype,
                    props=EdgeProps(
                        similarity=e.props.similarity,
                        support=existing.support,
                        contradiction=existing.contradiction,
                        confidence=existing.confidence,
                        independence=existing.independence,
                        equivalence=existing.equivalence,
                    ),
                )
            return e

        desired = tuple(_resolve(e) for e in desired)
        n_low_conf = sum(
            1
            for e in plan.stale_edges
            if (str(e.src), str(e.tgt)) not in {(str(n.src), str(n.tgt)) for n in plan.new_edges}
            and e.props.confidence < NLI_SCORING_THRESHOLD
        )
        n_drifted = len(plan.stale_edges) - n_low_conf
        if plan.stale_edges:
            log.info(
                "NLI_RE_ENRICH: refreshed %d stale edges (low_conf=%d sim_drift=%d)",
                len(plan.stale_edges),
                n_low_conf,
                n_drifted,
            )
    return desired


async def commit_similar_sync(
    tx: Tx,
    plan: SimilarSyncPlan,
    desired: tuple[Edge, ...],
) -> int:
    """Phase 3: write enriched edges — short transaction, no HTTP calls."""
    t0 = _time.monotonic()
    n_before = len(desired)
    desired = tuple(e for e in desired if e.props.confidence >= _CONFIDENCE_COMMIT_FLOOR)
    n_gated = n_before - len(desired)
    if n_gated > 0:
        log.debug(
            "COMMIT_CONFIDENCE_GATE: filtered %d/%d edges below %.2f",
            n_gated,
            n_before,
            _CONFIDENCE_COMMIT_FLOOR,
        )
    full_upsert = [
        {
            "src": str(e.src),
            "tgt": str(e.tgt),
            "sim": e.props.similarity,
            "sup": e.props.support,
            "con": e.props.contradiction,
            "conf": e.props.confidence,
            "indep": e.props.independence,
            "equiv": e.props.equivalence,
        }
        for e in desired
        if (str(e.src), str(e.tgt)) not in plan.existing_keys
        or (str(e.src), str(e.tgt)) in plan.stale_nli_keys
        or (str(e.tgt), str(e.src)) in plan.stale_nli_keys
    ]
    if full_upsert:
        await tx.run(
            "UNWIND $edges AS e "
            "MATCH (a:Node {id: e.src}), (b:Node {id: e.tgt}) "
            "MERGE (a)-[r:SIMILAR_TO]->(b) "
            "SET r.similarity = e.sim, r.support = e.sup, "
            "r.contradiction = e.con, r.confidence = e.conf, "
            "r.independence = e.indep, r.equivalence = e.equiv",
            edges=full_upsert,
        )
    full_upsert_keys = {(e["src"], e["tgt"]) for e in full_upsert}
    sim_refresh = []
    n_sim_unchanged = 0
    for e in desired:
        k = (str(e.src), str(e.tgt))
        if k in full_upsert_keys or k not in plan.existing_keys:
            continue
        old_sim = plan.existing_props.get(k)
        if old_sim is not None and abs(e.props.similarity - old_sim.similarity) < 0.001:
            n_sim_unchanged += 1
            continue
        sim_refresh.append({"src": k[0], "tgt": k[1], "sim": e.props.similarity})
    if sim_refresh:
        await tx.run(
            "UNWIND $edges AS e "
            "MATCH (a:Node {id: e.src})-[r:SIMILAR_TO]->(b:Node {id: e.tgt}) "
            "SET r.similarity = e.sim",
            edges=sim_refresh,
        )
    to_upsert = full_upsert

    stale = [
        k
        for k in plan.existing_keys
        if k not in plan.desired_keys and k[0] < k[1] and k not in plan.enriched_existing_keys
    ]
    if stale:
        stale_params = [{"src": s, "tgt": t} for s, t in stale]
        await tx.run(
            "UNWIND $edges AS e "
            "OPTIONAL MATCH (a:Node {id: e.src})-[r1:SIMILAR_TO]->(b:Node {id: e.tgt}) "
            "OPTIONAL MATCH (c:Node {id: e.tgt})-[r2:SIMILAR_TO]->(d:Node {id: e.src}) "
            "DELETE r1, r2",
            edges=stale_params,
        )

    n_mutations = len(to_upsert) + len(stale) + len(sim_refresh)
    t_write = _time.monotonic() - t0
    to_enrich = plan.new_edges + plan.stale_edges

    if sim_refresh:
        log.debug(
            "SIMILAR_SIM_REFRESH: %d existing edges had cosine updated without NLI re-enrichment",
            len(sim_refresh),
        )

    nli_enriched_count = sum(1 for e in desired if e.props.confidence >= NLI_SCORING_THRESHOLD)
    nli_coverage = nli_enriched_count / max(len(desired), 1)

    log.info(
        "SIMILAR_SYNC_TIMING: pairs=%.1fs write=%.1fs upsert=%d prune=%d "
        "sim_refresh=%d sim_unchanged=%d enrich=%d",
        plan.t_pairs,
        t_write,
        len(to_upsert),
        len(stale),
        len(sim_refresh),
        n_sim_unchanged,
        len(to_enrich),
    )

    zero_conf = sum(1 for e in desired if e.props.confidence < 1e-6)
    neo4j_unenriched = len(plan.stale_nli_keys)
    log.info(
        "SIMILAR_SYNC: desired=%d upsert=%d prune=%d mutations=%d evidence=%d "
        "neo4j_unenriched=%d obj_zero_conf=%d nli_coverage=%.2f",
        len(desired),
        len(to_upsert),
        len(stale),
        n_mutations,
        plan.n_evidence,
        neo4j_unenriched,
        zero_conf,
        nli_coverage,
    )
    return n_mutations


async def refine_strengths_nli(
    store: GraphStore,
    all_nodes: dict[NodeId, NodeType],
    enriched_edges: tuple[Edge, ...],
    *,
    alpha: float = _REFINE_ALPHA,
    tau: float = _REFINE_TAU,
) -> int:
    """Modulate evidence strength using NLI signals from SIMILAR_TO edges.

    Contest-aware refinement:

    Engagement gate (independence modulation):
      engagement = 1 - independence
      All signals are scaled by engagement so cross-topic edges
      (high independence) contribute minimally.

    Contest decomposition:
      contest_floor = min(support, contra_excess)
      net_sup = support - contest_floor
      net_contra = contra_excess - contest_floor
      Contested edges (high support AND contradiction) have their
      conflicting signals neutralized — only the net winner accumulates.
      This prevents double-counting where contested evidence would
      simultaneously boost AND penalize strength.

    Corroboration accumulator:
      corr += (net_sup + equivalence × equiv_weight) × confidence × engagement
      Equivalence contributes at 50% weight (paraphrase, not independent
      corroboration).

    Boost curve:
      boost = 1 + alpha × (1 - exp(-corr / tau))
      Range: [1.0, 1.0 + alpha].

    Contradiction penalty:
      contra_acc += net_contra × confidence × engagement
      penalty = 1 - contra_alpha × (1 - exp(-contra_acc / contra_tau))
      Range: [1.0 - contra_alpha, 1.0].

    Combined: new_strength = base_strength × boost × penalty
    All curves are C∞, monotone, bounded, and degrade to identity
    when NLI data is absent or edges have high independence.

    Updates both Neo4j and the in-memory all_nodes dict.
    Returns the number of evidence nodes whose strength was updated.
    """
    evidence = {
        str(n.id): n for n in all_nodes.values() if isinstance(n, EvidenceNode) and n.is_active
    }
    if not evidence:
        return 0

    id_list = list(evidence.keys())
    id_to_idx = {nid: i for i, nid in enumerate(id_list)}
    n_nodes = len(id_list)
    corr = np.zeros(n_nodes, dtype=np.float64)
    contra_acc = np.zeros(n_nodes, dtype=np.float64)
    neighbor_count = np.zeros(n_nodes, dtype=np.float64)

    for edge in enriched_edges:
        if edge.etype != EdgeType.SIMILAR_TO:
            continue
        engagement = 1.0 - edge.props.independence
        contra_excess = max(
            0.0, edge.props.contradiction - deberta_contra_baseline(edge.props.confidence)
        )
        contest_floor = min(edge.props.support, contra_excess)
        net_sup = max(0.0, edge.props.support - contest_floor)
        net_contra = max(0.0, contra_excess - contest_floor)
        sup_signal = net_sup * edge.props.confidence * engagement
        equiv_signal = (
            edge.props.equivalence * edge.props.confidence * _REFINE_EQUIV_WEIGHT * engagement
        )
        corr_signal = sup_signal + equiv_signal
        contra_signal = net_contra * edge.props.confidence * engagement

        s_str, t_str = str(edge.src), str(edge.tgt)
        if s_str in id_to_idx:
            neighbor_count[id_to_idx[s_str]] += 1.0
        if t_str in id_to_idx:
            neighbor_count[id_to_idx[t_str]] += 1.0
        if corr_signal > 1e-8:
            if s_str in id_to_idx:
                corr[id_to_idx[s_str]] += corr_signal
            if t_str in id_to_idx:
                corr[id_to_idx[t_str]] += corr_signal
        if contra_signal > 1e-8:
            if s_str in id_to_idx:
                contra_acc[id_to_idx[s_str]] += contra_signal
            if t_str in id_to_idx:
                contra_acc[id_to_idx[t_str]] += contra_signal

    # Normalize by neighbor count: average signal per neighbor, not sum.
    # This prevents hub nodes (many NLI edges) from being inflated purely
    # by having more neighbors.  Nodes with 1 strong supporting neighbor
    # should boost roughly the same as nodes with 10 weak supporters.
    safe_count = np.maximum(neighbor_count, 1.0)
    corr_normalized = corr / safe_count
    contra_normalized = contra_acc / safe_count

    boost = 1.0 + alpha * (1.0 - np.exp(-corr_normalized / tau))
    penalty = 1.0 - _REFINE_CONTRA_ALPHA * (1.0 - np.exp(-contra_normalized / _REFINE_CONTRA_TAU))
    combined = boost * penalty

    active_mask = (corr > 1e-8) | (contra_acc > 1e-8)
    updates: list[dict[str, str | float]] = []
    for i, nid in enumerate(id_list):
        if not active_mask[i]:
            continue
        node = evidence[nid]
        base_strength = getattr(node, "base_strength", node.strength)
        new_strength = max(0.01, min(1.0, base_strength * float(combined[i])))
        if abs(new_strength - node.strength) < 1e-6:
            continue
        updates.append({"id": nid, "strength": new_strength})

    if not updates:
        return 0

    async with store.transaction() as tx:
        await tx.run(
            "UNWIND $updates AS u MATCH (n:Evidence {id: u.id}) SET n.strength = u.strength",
            updates=updates,
        )

    for u in updates:
        nid_str = str(u["id"])
        node_id = NodeId(nid_str)
        old_node = evidence[nid_str]
        all_nodes[node_id] = _replace(old_node, strength=float(u["strength"]))

    n_boosted = int(np.sum(boost[active_mask] > 1.01))
    n_penalized = int(np.sum(penalty[active_mask] < 0.99))
    active_boost = boost[active_mask]
    active_penalty = penalty[active_mask]
    log.info(
        "NLI_STRENGTH_REFINE: updated=%d/%d evidence nodes "
        "boost=[min=%.4f max=%.4f mean=%.4f n_boosted=%d] "
        "penalty=[min=%.4f max=%.4f mean=%.4f n_penalized=%d] "
        "alpha=%.2f tau=%.1f",
        len(updates),
        len(evidence),
        float(active_boost.min()) if len(active_boost) > 0 else 1.0,
        float(active_boost.max()) if len(active_boost) > 0 else 1.0,
        float(active_boost.mean()) if len(active_boost) > 0 else 1.0,
        n_boosted,
        float(active_penalty.min()) if len(active_penalty) > 0 else 1.0,
        float(active_penalty.max()) if len(active_penalty) > 0 else 1.0,
        float(active_penalty.mean()) if len(active_penalty) > 0 else 1.0,
        n_penalized,
        alpha,
        tau,
    )
    return len(updates)


# ---------------------------------------------------------------------------
# Incremental NLI pre-enrichment for newly ingested evidence
# ---------------------------------------------------------------------------

_INCREMENTAL_NLI_TOP_K: Final[int] = 30
"""Max existing neighbors to NLI-classify per new evidence node.
Increased from 20 to cover more of the edges that prepare_similar_sync
will select. With degree_cap=40, most new nodes connect to 10-30
existing nodes; covering 30 neighbors per new node ensures the
incremental cache covers 75%+ of the new-to-existing pairs that the
sync plan will need, reducing the main enrich_plan_with_nli HTTP cost."""

_INCREMENTAL_NLI_MAX_PAIRS: Final[int] = 40000
"""Total cap on incremental NLI pairs per call.

Raised from 15K to 40K to cover both EvidenceOp and CallOp ingest paths.
At ~130 pairs/sec with 2 GPU replicas: 40K → ~308s, overlapping with the
LLM generation window. The higher cap significantly improves NLI coverage
(from ~12% to ~40%+ at 100K evidence) by pre-enriching more edges before
the next ctx-phase sync. Excess beyond the LLM window is capped here
rather than extending iteration wall-clock."""

_INCREMENTAL_SIM_FLOOR: Final[float] = 0.35
"""Minimum cosine similarity for incremental NLI candidate selection."""


async def incremental_nli_enrich(
    new_nodes: tuple[EvidenceNode, ...],
    all_nodes: dict[NodeId, NodeType],
    nli_config: NliConfig,
    threshold: float,
    nli_cache: dict[tuple[str, str], NliScores] | None = None,
    parents_of: dict[str, set[str]] | None = None,
) -> dict[tuple[str, str], NliScores]:
    """Pre-enrich new evidence against existing nodes during ingest.

    Runs concurrently with other ingest work. For each new node, finds
    top-K most similar existing evidence nodes above threshold, then
    classifies pairs via bidirectional NLI. Results are cached and
    merged into the next ``enrich_plan_with_nli`` call.

    When ``parents_of`` is provided, same-parent pairs are skipped to
    align with ``compute_similar_pairs`` (cross-parent only). This
    prevents wasting NLI calls on intra-task noise pairs that would
    never become SIMILAR_TO edges.

    Accepts an optional ``nli_cache`` to skip pairs already classified
    in a previous iteration, avoiding duplicate GPU work.
    """
    if not new_nodes:
        return {}

    existing = [
        n
        for n in all_nodes.values()
        if isinstance(n, EvidenceNode) and n.has_embedding and not n.superseded
    ]
    if not existing:
        return {}

    new_with_emb = [n for n in new_nodes if n.has_embedding]
    if not new_with_emb:
        return {}

    new_embs = np.stack([n.embedding for n in new_with_emb])
    norms = np.linalg.norm(new_embs, axis=1, keepdims=True)
    new_embs = new_embs / np.maximum(norms, 1e-8)

    existing_ids = [str(n.id) for n in existing]
    new_ids_set = {str(n.id) for n in new_with_emb}
    existing_filtered = [(i, n) for i, n in enumerate(existing) if str(n.id) not in new_ids_set]
    if not existing_filtered:
        return {}

    ex_indices = [i for i, _ in existing_filtered]
    ex_embs = np.stack([existing[i].embedding for i in ex_indices])
    ex_norms = np.linalg.norm(ex_embs, axis=1, keepdims=True)
    ex_embs = ex_embs / np.maximum(ex_norms, 1e-8)

    sim_matrix = new_embs @ ex_embs.T

    pairs: list[tuple[str, str]] = []
    pair_keys: list[tuple[str, str]] = []
    effective_floor = max(_INCREMENTAL_SIM_FLOOR, threshold * _RELAXED_THRESHOLD_RATIO)
    cache = nli_cache or {}
    n_cache_hits = 0

    score_map: dict[tuple[str, str], NliScores] = {}

    for i, new_node in enumerate(new_with_emb):
        if len(pairs) >= _INCREMENTAL_NLI_MAX_PAIRS:
            break
        row = sim_matrix[i]
        above = row >= effective_floor
        if not above.any():
            continue
        indices = np.where(above)[0]
        sims = row[indices]
        top_k = min(_INCREMENTAL_NLI_TOP_K, len(indices))
        if top_k >= len(sims):
            top_indices = np.arange(len(sims))
        else:
            top_indices = np.argpartition(-sims, top_k)[:top_k]
        new_nid_str = str(new_node.id)
        new_parents = parents_of.get(new_nid_str, set()) if parents_of else set()
        for ti in top_indices:
            if len(pairs) >= _INCREMENTAL_NLI_MAX_PAIRS:
                break
            j = ex_indices[int(indices[ti])]
            ex_nid_str = existing_ids[j]
            if parents_of is not None and new_parents:
                ex_parents = parents_of.get(ex_nid_str, set())
                if ex_parents and not new_parents.isdisjoint(ex_parents):
                    continue
            key = (new_nid_str, ex_nid_str)
            cached = cache.get(key) or cache.get((key[1], key[0]))
            if cached is not None:
                n_cache_hits += 1
                if cached.confidence >= NLI_CONFIDENCE_FLOOR:
                    score_map[key] = cached
                    score_map[(key[1], key[0])] = cached
                continue
            text_a = _nli_text(new_node)
            text_b = _nli_text(existing[j])
            if text_a and text_b:
                pairs.append((text_a, text_b))
                pair_keys.append(key)

    if not pairs and not score_map:
        return {}

    if pairs:
        t0 = _time.monotonic()
        results = await _classify_pairs(pairs, nli_config)
        dt = _time.monotonic() - t0
        for key, scores in zip(pair_keys, results, strict=True):
            if scores.confidence >= NLI_CONFIDENCE_FLOOR:
                score_map[key] = scores
                score_map[(key[1], key[0])] = scores
    else:
        dt = 0.0

    n_capped = len(pairs) >= _INCREMENTAL_NLI_MAX_PAIRS
    log.info(
        "INCREMENTAL_NLI: new_nodes=%d pairs=%d cache_hits=%d classified=%d elapsed=%.1fs%s",
        len(new_with_emb),
        len(pairs),
        n_cache_hits,
        len(score_map) // 2,
        dt,
        f" (capped at {_INCREMENTAL_NLI_MAX_PAIRS}, remainder deferred)" if n_capped else "",
    )
    return score_map


async def _enrich_with_nli(
    edges: tuple[Edge, ...],
    all_nodes: dict[NodeId, NodeType],
    nli_config: NliConfig,
    *,
    deadline: float | None = None,
) -> tuple[Edge, ...]:
    """Classify SIMILAR_TO edge pairs via bidirectional NLI.

    Uses embed_text (one-sentence atomic claim) as input to DeBERTa
    for each edge's (src, tgt) pair. Prioritizes zero-confidence edges
    (backlog from prior iterations) before edges needing re-enrichment.

    Within each bucket, edges are ranked by a relevance-weighted
    priority score: similarity × max(strength_src, strength_tgt).
    This ensures edges between high-GA evidence (most likely to
    appear in context) are enriched first, reducing the effective
    NLI coverage latency for relevant evidence.

    Un-attempted edges retain their existing props — no _ZERO_SCORES
    assignment so they won't pollute PPR kernel or DIN serialization.

    Adaptively caps NLI enrichment: scales up from _NLI_BASE_ENRICH_PER_ITER
    when the backlog is large, capped at _NLI_HARD_MAX_ENRICH. This ensures
    NLI coverage recovers within 1-2 iterations even during rapid graph growth.
    """
    zero_conf: list[tuple[int, Edge]] = []
    has_conf: list[tuple[int, Edge]] = []
    for idx, e in enumerate(edges):
        if e.props.confidence < NLI_CONFIDENCE_FLOOR:
            zero_conf.append((idx, e))
        else:
            has_conf.append((idx, e))

    def _edge_priority(item: tuple[int, Edge]) -> float:
        _, e = item
        src_node = all_nodes.get(e.src)
        tgt_node = all_nodes.get(e.tgt)
        src_str = getattr(src_node, "strength", 0.5) if isinstance(src_node, EvidenceNode) else 0.5
        tgt_str = getattr(tgt_node, "strength", 0.5) if isinstance(tgt_node, EvidenceNode) else 0.5
        return e.props.similarity * max(src_str, tgt_str)

    zero_conf.sort(key=_edge_priority, reverse=True)
    has_conf.sort(key=_edge_priority, reverse=True)
    ranked = zero_conf + has_conf

    n_zero = len(zero_conf)
    adaptive_cap = _NLI_BASE_ENRICH_PER_ITER
    if n_zero > _NLI_BASE_ENRICH_PER_ITER:
        adaptive_cap = min(n_zero, _NLI_HARD_MAX_ENRICH)
    effective_cap = max(_NLI_BASE_ENRICH_PER_ITER, min(len(ranked), adaptive_cap))

    pairs: list[tuple[str, str]] = []
    pair_indices: list[int] = []
    n_skipped_no_text = 0
    cap_hit = False
    for idx, e in ranked:
        if len(pairs) >= effective_cap:
            cap_hit = True
            break
        src_node = all_nodes.get(e.src)
        tgt_node = all_nodes.get(e.tgt)
        text_a = _nli_text(src_node)
        text_b = _nli_text(tgt_node)
        if text_a and text_b:
            pairs.append((text_a, text_b))
            pair_indices.append(idx)
        else:
            n_skipped_no_text += 1

    n_backlog = len(edges) - len(pairs) - n_skipped_no_text
    if n_backlog > 0 or n_skipped_no_text > 0:
        log.info(
            "NLI_BACKLOG: enriched=%d/%d backlog=%d "
            "(zero_conf_queued=%d skipped_no_text=%d cap_hit=%s)",
            len(pairs),
            len(edges),
            n_backlog,
            len(zero_conf),
            n_skipped_no_text,
            cap_hit,
        )

    scores_by_idx: dict[int, NliScores] = {}
    if pairs:
        results = await _classify_pairs(pairs, nli_config, deadline=deadline)
        for idx, scores in zip(pair_indices, results, strict=True):
            scores_by_idx[idx] = scores

    enriched: list[Edge] = []
    n_actually_enriched = 0
    sent_indices = set(pair_indices)
    for idx, edge in enumerate(edges):
        s = scores_by_idx.get(idx)
        if s is not None:
            n_actually_enriched += 1
            enriched.append(
                Edge(
                    src=edge.src,
                    tgt=edge.tgt,
                    etype=edge.etype,
                    props=EdgeProps(
                        similarity=edge.props.similarity,
                        support=s.support,
                        contradiction=s.contradiction,
                        confidence=s.confidence,
                        independence=s.independence,
                        equivalence=s.equivalence,
                    ),
                )
            )
        elif idx not in sent_indices and edge.props.confidence < _NLI_ATTEMPT_FLOOR:
            enriched.append(
                Edge(
                    src=edge.src,
                    tgt=edge.tgt,
                    etype=edge.etype,
                    props=EdgeProps(
                        similarity=edge.props.similarity,
                        support=0.0,
                        contradiction=0.0,
                        confidence=_NLI_ATTEMPT_FLOOR,
                        independence=0.0,
                        equivalence=0.0,
                    ),
                )
            )
        else:
            enriched.append(edge)

    classified = [e for e in enriched if e.props.confidence > NLI_CONFIDENCE_FLOOR]
    n_classified = len(classified)
    if n_classified > 0:
        avg_sup = sum(e.props.support for e in classified) / n_classified
        avg_con = sum(e.props.contradiction for e in classified) / n_classified
        avg_conf = sum(e.props.confidence for e in classified) / n_classified
        avg_equiv = sum(e.props.equivalence for e in classified) / n_classified
    else:
        avg_sup = avg_con = avg_conf = avg_equiv = 0.0

    n_high_contra = sum(
        1
        for e in classified
        if max(0.0, e.props.contradiction - deberta_contra_baseline(e.props.confidence))
        > _NLI_HEALTH_HIGH_CONTRA
    )
    n_low_conf = sum(1 for e in enriched if e.props.confidence < NLI_SCORING_THRESHOLD)
    n_zero_scores = sum(
        1 for e in enriched if e.props.support == 0.0 and e.props.confidence == 0.0
    )

    if n_zero_scores > len(enriched) * _NLI_HEALTH_ZERO_RATIO and n_actually_enriched > 2:
        log.warning(
            "NLI_HEALTH: %d/%d edges still at zero scores — "
            "NLI server may be unhealthy or text pairs degenerate",
            n_zero_scores,
            len(enriched),
        )
    high_contra_over = n_high_contra > n_classified * _NLI_HEALTH_CONTRA_RATIO
    if high_contra_over and n_classified > _NLI_HEALTH_MIN_CLASSIFIED:
        log.warning(
            "NLI_HEALTH: %d/%d classified edges have excess contradiction "
            "(baseline-corrected >%.2f) — genuine evidence conflicts detected",
            n_high_contra,
            n_classified,
            _NLI_HEALTH_HIGH_CONTRA,
        )

    avg_contra_excess = (
        max(0.0, avg_con - deberta_contra_baseline(avg_conf)) if avg_con > 0.0 else 0.0
    )
    log.info(
        "NLI_ENRICH: %d edges classified=%d avg(sup)=%.3f avg(con)=%.3f "
        "avg(con_excess)=%.3f avg(conf)=%.3f avg(equiv)=%.3f "
        "high_contra=%d low_conf=%d zero_scores=%d",
        len(enriched),
        n_classified,
        avg_sup,
        avg_con,
        avg_contra_excess,
        avg_conf,
        avg_equiv,
        n_high_contra,
        n_low_conf,
        n_zero_scores,
    )
    return tuple(enriched)

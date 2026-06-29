"""SIMILAR_TO edge lifecycle — create, sync, enrich, and prune.

Maintains cross-parent SIMILAR_TO edges above a cosine threshold,
enriched with bidirectional NLI scores (support, contradiction,
confidence) via the mandatory DeBERTa NLI sidecar. The NLI kernel
replaces pure cosine weighting in PPR transition matrices.

NLI classification calls the DeBERTa server (/classify_batch) with
(premise, hypothesis) pairs in both directions to derive:

    support       = max(E_fwd, E_bwd)       — entailment in best direction
    contradiction = min(C_fwd, C_bwd)        — conservative contradiction
    confidence    = 1 - max(N_fwd, N_bwd)    — low when either direction uncertain

All scores in [0,1], Lipschitz-1 compositions of calibrated softmax
probabilities. Feasibility: support + contradiction <= 1 (simplex).

Centroid pre-filtering avoids O(n^2) full-pairwise: group centroids
are compared first, full pairwise runs only for promising pairs.

Called from ``loop/iterate.py`` before context composition.
"""

from __future__ import annotations

import asyncio
import logging
import time as _time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

from lethe.embed.smooth import clamp01
from lethe.embed.static_ops import normalize_cosine
from lethe.graph.evidence_ingest import clean_for_embedding
from lethe.graph.schema import (
    Edge,
    EdgeProps,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
)

if TYPE_CHECKING:
    from lethe.config.config import NliConfig
    from lethe.graph.store import GraphStore, Tx

log = logging.getLogger(__name__)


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


_NLI_MAX_ENRICH_PER_ITER: Final[int] = 8000
"""Cap on edges to NLI-enrich per iteration. DeBERTa on GPU (int8,
sub_batch=4) processes pairs in chunks; 8000 pairs ≈ 500 batches at ~0.5s.
Scaled to match increased SIMILAR_TO edge budget (n*5, cap 25K, degree 40)
so NLI coverage keeps pace with the denser graph construction. At 2500+
evidence nodes with degree=40, edge counts of 5000-7000 are typical."""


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
) -> list[NliScores]:
    """Classify (text_a, text_b) pairs via bidirectional NLI.

    Each pair is sent in both directions (A->B, B->A). The 6 raw
    probabilities are reduced to 3 consumed scores per pair.

    Chunks are dispatched in parallel (bounded by config.max_concurrent)
    across round-robin backends for full utilization of both GPU replicas.
    Returns one NliScores per input pair, in order.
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
    clients = [httpx.AsyncClient(base_url=url, timeout=timeout) for url in urls]
    sem = asyncio.Semaphore(config.max_concurrent)
    rr_counter = 0
    consecutive_failures = 0

    async def _process_chunk(chunk_idx: int, chunk: list[tuple[str, str]]) -> list[NliScores]:
        nonlocal rr_counter, consecutive_failures
        if consecutive_failures >= 3:
            return [_ZERO_SCORES] * len(chunk)
        client = clients[rr_counter % len(clients)]
        rr_counter += 1
        async with sem:
            batch_scores = await _classify_chunk(chunk, client)
        if all(s.confidence < 0.01 for s in batch_scores):
            consecutive_failures += 1
        else:
            consecutive_failures = 0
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

    all_scores: list[NliScores] = []
    for chunk_scores in results:
        all_scores.extend(chunk_scores)
    return all_scores


_NEUTRAL_TRIPLE: Final[tuple[float, float, float]] = (0.0, 1.0, 0.0)
"""Neutral (entailment=0, neutral=1, contradiction=0) for failed NLI direction."""


async def _classify_chunk(
    pairs: list[tuple[str, str]],
    client: httpx.AsyncClient,
) -> list[NliScores]:
    """Classify one batch chunk via concurrent fwd + bwd /classify_batch calls.

    Each direction is fetched independently; if one fails, the other
    still contributes scores (failed direction uses neutral defaults).
    """
    fwd_payload = [{"premise": a, "hypothesis": b} for a, b in pairs]
    bwd_payload = [{"premise": b, "hypothesis": a} for a, b in pairs]
    n = len(pairs)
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

    scores: list[NliScores] = []
    for fwd, bwd in zip(fwd_resp, bwd_resp, strict=True):
        e_f, n_f, c_f = fwd
        e_b, n_b, c_b = bwd
        scores.append(
            NliScores(
                support=clamp01(max(e_f, e_b)),
                contradiction=clamp01(min(c_f, c_b)),
                confidence=clamp01(1.0 - max(n_f, n_b)),
                independence=clamp01(min(n_f, n_b)),
                equivalence=clamp01(min(e_f, e_b)),
            )
        )
    return scores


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


def compute_similar_pairs(
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    typed_edges: tuple[Edge, ...] = (),
) -> tuple[Edge, ...]:
    """Compute cross-parent SIMILAR_TO edges above threshold.

    Only creates edges between nodes with *different* parents (via
    PRODUCED/SUBTASK_OF). Intra-parent similarity is noise — chunks
    from the same research share topic trivially. SIMILAR_TO provides
    inter-topic PPR topology only.

    Optimization: groups nodes by parent, samples representatives per
    group, then only computes full pairwise between groups where
    centroids exceed a pre-threshold. Avoids O(n^2) for large graphs.
    """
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

    log.debug(
        "SIMILAR_GROUPS: n=%d sizes=%s",
        len(group_keys),
        [len(groups[k]) for k in group_keys[:10]],
    )
    n_evidence = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))
    max_edges = max(2000, min(n_evidence * 5, 25000))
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
            if max_cross < threshold * 0.7:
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
    max_degree = 40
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
    bridge_reserve = max(100, max_edges // 10)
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
    max_bridge_passes = 3
    if largest_root:
        for _pass in range(max_bridge_passes):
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
    relaxed_threshold = threshold * 0.72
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
    t_pairs: float
    n_evidence: int


async def prepare_similar_sync(
    tx: Tx,
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    typed_edges: tuple[Edge, ...] = (),
) -> SimilarSyncPlan:
    """Phase 1: read graph state and compute which edges need NLI.

    Pure reads — safe to run in a short transaction.
    """
    t0 = _time.monotonic()
    desired = compute_similar_pairs(all_nodes, threshold, typed_edges)
    t_pairs = _time.monotonic() - t0
    n_evidence = sum(1 for n in all_nodes.values() if isinstance(n, EvidenceNode))
    if n_evidence >= 10 and desired:
        connected: set[str] = set()
        for e in desired:
            connected.add(str(e.src))
            connected.add(str(e.tgt))
        if len(connected) / max(n_evidence, 1) <= 0.35:
            retry_threshold = threshold * 0.85
            bridge_edges = compute_similar_pairs(all_nodes, retry_threshold, typed_edges)
            existing_pairs = {(e.src, e.tgt) for e in desired}
            new_bridges = [e for e in bridge_edges if (e.src, e.tgt) not in existing_pairs]
            budget = max(2000, min(n_evidence * 4, 20000)) - len(desired)
            if new_bridges and budget > 0:
                desired = (*desired, *new_bridges[:budget])
                log.info(
                    "SIMILAR_BRIDGE_RETRY: threshold %.3f→%.3f added %d bridge edges (total=%d)",
                    threshold,
                    retry_threshold,
                    min(len(new_bridges), budget),
                    len(desired),
                )
    desired_keys: set[tuple[str, str]] = set()
    for edge in desired:
        k = (str(edge.src), str(edge.tgt))
        desired_keys.add(k)
        desired_keys.add((k[1], k[0]))

    result = await tx.run(
        "MATCH (a:Node)-[r:SIMILAR_TO]->(b:Node) "
        "RETURN a.id AS src, b.id AS tgt, r.similarity AS sim, r.confidence AS conf"
    )
    existing_keys: set[tuple[str, str]] = set()
    existing_sim: dict[tuple[str, str], float] = {}
    enriched_existing_keys: set[tuple[str, str]] = set()
    stale_nli_keys: set[tuple[str, str]] = set()
    async for record in result:
        fwd = (record["src"], record["tgt"])
        existing_keys.add(fwd)
        existing_keys.add((fwd[1], fwd[0]))
        existing_sim[fwd] = float(record["sim"] or 0.0)
        conf = record["conf"]
        if conf is not None and conf >= 0.1:
            enriched_existing_keys.add(fwd)
            enriched_existing_keys.add((fwd[1], fwd[0]))
        if conf is None or conf < 0.1:
            stale_nli_keys.add(fwd)

    new_edges = tuple(e for e in desired if (str(e.src), str(e.tgt)) not in existing_keys)
    new_edge_keys = {(str(e.src), str(e.tgt)) for e in new_edges}

    _SIM_DRIFT_THRESHOLD = 0.08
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
        t_pairs=t_pairs,
        n_evidence=n_evidence,
    )


async def enrich_plan_with_nli(
    plan: SimilarSyncPlan,
    all_nodes: dict[NodeId, NodeType],
    nli_config: NliConfig,
) -> tuple[Edge, ...]:
    """Phase 2: NLI enrichment — runs OUTSIDE any Neo4j transaction.

    Returns the final desired edge set with NLI scores populated.
    """
    to_enrich = plan.new_edges + plan.stale_edges
    desired = plan.desired
    if to_enrich:
        enriched = await _enrich_with_nli(to_enrich, all_nodes, nli_config)
        enriched_map = {(str(e.src), str(e.tgt)): e for e in enriched}
        desired = tuple(enriched_map.get((str(e.src), str(e.tgt)), e) for e in desired)
        n_low_conf = sum(
            1
            for e in plan.stale_edges
            if (str(e.src), str(e.tgt)) not in {(str(n.src), str(n.tgt)) for n in plan.new_edges}
            and e.props.confidence < 0.1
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
    sim_refresh = [
        {"src": str(e.src), "tgt": str(e.tgt), "sim": e.props.similarity}
        for e in desired
        if (str(e.src), str(e.tgt)) not in full_upsert_keys
        and (str(e.src), str(e.tgt)) in plan.existing_keys
    ]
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

    log.info(
        "SIMILAR_SYNC_TIMING: pairs=%.1fs write=%.1fs upsert=%d prune=%d sim_refresh=%d enrich=%d",
        plan.t_pairs,
        t_write,
        len(to_upsert),
        len(stale),
        len(sim_refresh),
        len(to_enrich),
    )

    zero_conf = sum(1 for e in desired if e.props.confidence < 1e-6)
    neo4j_unenriched = len(plan.stale_nli_keys)
    log.info(
        "SIMILAR_SYNC: desired=%d upsert=%d prune=%d mutations=%d evidence=%d "
        "neo4j_unenriched=%d obj_zero_conf=%d",
        len(desired),
        len(to_upsert),
        len(stale),
        n_mutations,
        plan.n_evidence,
        neo4j_unenriched,
        zero_conf,
    )
    return n_mutations


async def sync_similar_edges(
    store: GraphStore,
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    nli_config: NliConfig,
    typed_edges: tuple[Edge, ...] = (),
) -> int:
    """Full SIMILAR_TO sync: prepare → NLI enrich → commit.

    Three-phase pattern extracted from iterate/main to avoid duplication.
    Releases Neo4j lock between read and NLI HTTP calls.
    """
    async with store.transaction() as tx:
        plan = await prepare_similar_sync(tx, all_nodes, threshold, typed_edges)
    desired = await enrich_plan_with_nli(plan, all_nodes, nli_config)
    async with store.transaction() as tx:
        return await commit_similar_sync(tx, plan, desired)


async def _enrich_with_nli(
    edges: tuple[Edge, ...],
    all_nodes: dict[NodeId, NodeType],
    nli_config: NliConfig,
) -> tuple[Edge, ...]:
    """Classify SIMILAR_TO edge pairs via bidirectional NLI.

    Uses embed_text (one-sentence atomic claim) as input to DeBERTa
    for each edge's (src, tgt) pair. Prioritizes zero-confidence edges
    (backlog from prior iterations) before new high-similarity edges.

    Un-attempted edges retain their existing props — no _ZERO_SCORES
    assignment so they won't pollute PPR kernel or DIN serialization.

    Caps at _NLI_MAX_ENRICH_PER_ITER to prevent NLI from blocking
    the iteration loop on large graphs.
    """
    zero_conf: list[tuple[int, Edge]] = []
    has_conf: list[tuple[int, Edge]] = []
    for idx, e in enumerate(edges):
        if e.props.confidence < 0.01:
            zero_conf.append((idx, e))
        else:
            has_conf.append((idx, e))

    zero_conf.sort(key=lambda item: item[1].props.similarity, reverse=True)
    has_conf.sort(key=lambda item: item[1].props.similarity, reverse=True)
    ranked = zero_conf + has_conf

    pairs: list[tuple[str, str]] = []
    pair_indices: list[int] = []
    n_skipped_no_text = 0
    for idx, e in ranked:
        if len(pairs) >= _NLI_MAX_ENRICH_PER_ITER:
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

    n_backlog = len(edges) - len(pairs)
    if n_backlog > 0:
        log.info(
            "NLI_BACKLOG: enriched=%d/%d backlog=%d (zero_conf_queued=%d skipped_no_text=%d)",
            len(pairs),
            len(edges),
            n_backlog,
            len(zero_conf),
            n_skipped_no_text,
        )

    scores_by_idx: dict[int, NliScores] = {}
    if pairs:
        results = await _classify_pairs(pairs, nli_config)
        for idx, scores in zip(pair_indices, results, strict=True):
            scores_by_idx[idx] = scores

    enriched: list[Edge] = []
    n_actually_enriched = 0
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
        else:
            enriched.append(edge)

    classified = [e for e in enriched if e.props.confidence > 0.01]
    n_classified = len(classified)
    if n_classified > 0:
        avg_sup = sum(e.props.support for e in classified) / n_classified
        avg_con = sum(e.props.contradiction for e in classified) / n_classified
        avg_conf = sum(e.props.confidence for e in classified) / n_classified
        avg_equiv = sum(e.props.equivalence for e in classified) / n_classified
    else:
        avg_sup = avg_con = avg_conf = avg_equiv = 0.0

    n_high_contra = sum(1 for e in classified if e.props.contradiction > 0.5)
    n_low_conf = sum(1 for e in enriched if e.props.confidence < 0.3)
    n_zero_scores = sum(
        1 for e in enriched if e.props.support == 0.0 and e.props.confidence == 0.0
    )

    if n_zero_scores > len(enriched) * 0.5 and n_actually_enriched > 2:
        log.warning(
            "NLI_HEALTH: %d/%d edges still at zero scores — "
            "NLI server may be unhealthy or text pairs degenerate",
            n_zero_scores,
            len(enriched),
        )
    if n_high_contra > n_classified * 0.3 and n_classified > 3:
        log.warning(
            "NLI_HEALTH: %d/%d classified edges have high contradiction (>0.5) — "
            "graph may contain conflicting evidence clusters",
            n_high_contra,
            n_classified,
        )

    log.info(
        "NLI_ENRICH: %d edges classified=%d avg(sup)=%.3f avg(con)=%.3f "
        "avg(conf)=%.3f avg(equiv)=%.3f high_contra=%d low_conf=%d zero_scores=%d",
        len(enriched),
        n_classified,
        avg_sup,
        avg_con,
        avg_conf,
        avg_equiv,
        n_high_contra,
        n_low_conf,
        n_zero_scores,
    )
    return tuple(enriched)

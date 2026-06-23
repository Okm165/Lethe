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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

from lethe.embed.smooth import clamp01
from lethe.embed.static_ops import normalize_cosine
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
    from lethe.graph.store import Tx

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NLI scores — bidirectional DeBERTa classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NliScores:
    """Derived NLI scores for a single (A, B) pair."""

    support: float
    contradiction: float
    confidence: float


_ZERO_SCORES = NliScores(support=0.0, contradiction=0.0, confidence=0.0)
"""Default scores: triggers graceful degradation at all consumer sites."""


async def _classify_pairs(
    pairs: list[tuple[str, str]],
    config: NliConfig,
) -> list[NliScores]:
    """Classify (text_a, text_b) pairs via bidirectional NLI.

    Each pair is sent in both directions (A->B, B->A). The 6 raw
    probabilities are reduced to 3 consumed scores per pair.
    Returns one NliScores per input pair, in order.
    """
    if not pairs:
        return []

    all_scores: list[NliScores] = []
    bs = config.batch_size
    async with httpx.AsyncClient(base_url=config.base_url, timeout=config.timeout_s) as client:
        for i in range(0, len(pairs), bs):
            chunk = pairs[i : i + bs]
            batch_scores = await _classify_chunk(chunk, client)
            all_scores.extend(batch_scores)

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
            )
        )
    return scores


async def _batch_request(
    client: httpx.AsyncClient,
    payload: list[dict[str, str]],
) -> list[tuple[float, float, float]]:
    """Single /classify_batch call returning (entailment, neutral, contradiction) per pair."""
    resp = await client.post("/classify_batch", json={"pairs": payload})
    resp.raise_for_status()
    items = resp.json()
    if len(items) != len(payload):
        raise ValueError(f"NLI response length mismatch: sent {len(payload)}, got {len(items)}")
    results: list[tuple[float, float, float]] = []
    for item in items:
        s = item["scores"]
        results.append((float(s["entailment"]), float(s["neutral"]), float(s["contradiction"])))
    return results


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

    if len(groups) < 2:
        log.debug("SIMILAR_SKIP: groups=%d (need >=2 parents)", len(groups))
        return ()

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
    max_edges = 2000
    candidates: list[tuple[float, NodeId, NodeId]] = []

    for gi in range(len(group_keys)):
        items_a = groups[group_keys[gi]]
        embs_a = np.stack([emb for _, emb in items_a])
        norms_a = np.linalg.norm(embs_a, axis=1, keepdims=True)
        embs_a_normed = embs_a / np.maximum(norms_a, 1e-8)

        for gj in range(gi + 1, len(group_keys)):
            items_b = groups[group_keys[gj]]
            embs_b = np.stack([emb for _, emb in items_b])
            norms_b = np.linalg.norm(embs_b, axis=1, keepdims=True)
            embs_b_normed = embs_b / np.maximum(norms_b, 1e-8)

            centroid_a = embs_a_normed.mean(axis=0)
            centroid_b = embs_b_normed.mean(axis=0)
            centroid_sim = float(
                centroid_a
                @ centroid_b
                / (np.linalg.norm(centroid_a) * np.linalg.norm(centroid_b) + 1e-8)
            )
            if centroid_sim < threshold * 0.5:
                continue

            cross_sim = embs_a_normed @ embs_b_normed.T
            above = np.argwhere(cross_sim >= threshold)
            for idx in above:
                i_local, j_local = int(idx[0]), int(idx[1])
                nid_a = items_a[i_local][0]
                nid_b = items_b[j_local][0]
                if (str(nid_a), str(nid_b)) in non_similar_adjacent:
                    continue
                groups_a = node_group_membership.get(str(nid_a), set())
                groups_b = node_group_membership.get(str(nid_b), set())
                if groups_a & groups_b:
                    continue
                candidates.append((float(cross_sim[i_local, j_local]), nid_a, nid_b))

    candidates.sort(key=lambda x: -x[0])
    if len(candidates) > max_edges:
        log.warning(
            "SIMILAR_TO_TRUNCATED: %d pairs above threshold, capped to %d",
            len(candidates),
            max_edges,
        )
    edges: list[Edge] = []
    for sim, nid_a, nid_b in candidates[:max_edges]:
        edges.append(
            Edge(
                src=nid_a,
                tgt=nid_b,
                etype=EdgeType.SIMILAR_TO,
                props=EdgeProps(similarity=normalize_cosine(sim)),
            )
        )
    return tuple(edges)


async def sync_similar_edges(
    tx: Tx,
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    typed_edges: tuple[Edge, ...] = (),
    *,
    nli_config: NliConfig,
) -> int:
    """Create new SIMILAR_TO edges above threshold, prune stale ones below.

    New edges are classified via bidirectional DeBERTa NLI to populate
    support, contradiction, and confidence scores on each EdgeProps.
    """
    desired = compute_similar_pairs(all_nodes, threshold, typed_edges)
    desired_keys: set[tuple[str, str]] = set()
    for edge in desired:
        k = (str(edge.src), str(edge.tgt))
        desired_keys.add(k)
        desired_keys.add((k[1], k[0]))

    result = await tx.run(
        "MATCH (a:Node)-[r:SIMILAR_TO]->(b:Node) RETURN a.id AS src, b.id AS tgt"
    )
    existing_keys: set[tuple[str, str]] = set()
    async for record in result:
        fwd = (record["src"], record["tgt"])
        existing_keys.add(fwd)
        existing_keys.add((fwd[1], fwd[0]))

    new_edges = tuple(e for e in desired if (str(e.src), str(e.tgt)) not in existing_keys)
    if new_edges:
        enriched = await _enrich_with_nli(new_edges, all_nodes, nli_config)
        enriched_map = {(str(e.src), str(e.tgt)): e for e in enriched}
        desired = tuple(enriched_map.get((str(e.src), str(e.tgt)), e) for e in desired)

    to_upsert = [
        {
            "src": str(e.src),
            "tgt": str(e.tgt),
            "sim": e.props.similarity,
            "sup": e.props.support,
            "con": e.props.contradiction,
            "conf": e.props.confidence,
        }
        for e in desired
        if (str(e.src), str(e.tgt)) not in existing_keys
    ]
    if to_upsert:
        await tx.run(
            "UNWIND $edges AS e "
            "MATCH (a:Node {id: e.src}), (b:Node {id: e.tgt}) "
            "MERGE (a)-[r:SIMILAR_TO]->(b) "
            "SET r.similarity = e.sim, r.support = e.sup, "
            "r.contradiction = e.con, r.confidence = e.conf",
            edges=to_upsert,
        )

    stale = [k for k in existing_keys if k not in desired_keys and k[0] < k[1]]
    if stale:
        stale_params = [{"src": s, "tgt": t} for s, t in stale]
        await tx.run(
            "UNWIND $edges AS e "
            "OPTIONAL MATCH (a:Node {id: e.src})-[r1:SIMILAR_TO]->(b:Node {id: e.tgt}) "
            "OPTIONAL MATCH (c:Node {id: e.tgt})-[r2:SIMILAR_TO]->(d:Node {id: e.src}) "
            "DELETE r1, r2",
            edges=stale_params,
        )

    n_mutations = len(to_upsert) + len(stale)
    log.debug(
        "SIMILAR_SYNC: desired=%d upsert=%d prune=%d mutations=%d threshold=%.3f",
        len(desired),
        len(to_upsert),
        len(stale),
        n_mutations,
        threshold,
    )
    return n_mutations


async def _enrich_with_nli(
    edges: tuple[Edge, ...],
    all_nodes: dict[NodeId, NodeType],
    nli_config: NliConfig,
) -> tuple[Edge, ...]:
    """Classify SIMILAR_TO edge pairs via bidirectional NLI.

    Uses embed_text (one-sentence atomic claim) as input to DeBERTa
    for each edge's (src, tgt) pair. Falls back to _ZERO_SCORES for
    pairs where either node lacks text or the NLI call fails.
    """
    pairs: list[tuple[str, str]] = []
    pair_indices: list[int] = []
    for idx, e in enumerate(edges):
        src_node = all_nodes.get(e.src)
        tgt_node = all_nodes.get(e.tgt)
        text_a = (src_node.embed_text or src_node.primary_text) if src_node else ""
        text_b = (tgt_node.embed_text or tgt_node.primary_text) if tgt_node else ""
        if text_a and text_b:
            pairs.append((text_a, text_b))
            pair_indices.append(idx)

    scores_by_idx: dict[int, NliScores] = {}
    if pairs:
        results = await _classify_pairs(pairs, nli_config)
        for idx, scores in zip(pair_indices, results, strict=True):
            scores_by_idx[idx] = scores

    enriched: list[Edge] = []
    for idx, edge in enumerate(edges):
        s = scores_by_idx.get(idx, _ZERO_SCORES)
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
                ),
            )
        )
    log.debug(
        "NLI_ENRICH: %d edges, avg(sup)=%.3f avg(con)=%.3f avg(conf)=%.3f",
        len(enriched),
        sum(e.props.support for e in enriched) / max(len(enriched), 1),
        sum(e.props.contradiction for e in enriched) / max(len(enriched), 1),
        sum(e.props.confidence for e in enriched) / max(len(enriched), 1),
    )
    return tuple(enriched)

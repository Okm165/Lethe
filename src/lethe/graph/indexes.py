"""SIMILAR_TO edge lifecycle — create, sync, and prune.

Maintains cross-parent SIMILAR_TO edges above the configured cosine
threshold. Only connects nodes from *different* parent tasks — intra-
task similarity is noise (same research naturally clusters). This
provides meaningful inter-topic topology for PPR navigation.

Optimized via centroid pre-filtering: computes group centroids first,
skips group pairs whose centroids are far apart, then does full
pairwise only for promising cross-group pairs. Avoids O(n^2) for
large graphs with many evidence nodes.

Called from ``loop/iterate.py`` before context composition.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from lethe.graph.schema import (
    Edge,
    EdgeProps,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
)

if TYPE_CHECKING:
    from lethe.graph.store import Tx

log = logging.getLogger(__name__)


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
    edges: list[Edge] = []
    for sim, nid_a, nid_b in candidates[:max_edges]:
        edges.append(
            Edge(
                src=nid_a,
                tgt=nid_b,
                etype=EdgeType.SIMILAR_TO,
                props=EdgeProps(similarity=min(sim, 1.0)),
            )
        )
    return tuple(edges)


async def sync_similar_edges(
    tx: Tx,
    all_nodes: dict[NodeId, NodeType],
    threshold: float,
    typed_edges: tuple[Edge, ...] = (),
) -> int:
    """Create new SIMILAR_TO edges above threshold, prune stale ones below.

    Uses bulk Cypher queries instead of per-node round-trips.
    """
    desired = compute_similar_pairs(all_nodes, threshold, typed_edges)
    desired_keys: set[tuple[str, str]] = set()
    for edge in desired:
        k = (str(edge.src), str(edge.tgt))
        desired_keys.add(k)
        desired_keys.add((k[1], k[0]))

    # Bulk fetch all existing SIMILAR_TO edges in one query
    result = await tx.run(
        "MATCH (a:Node)-[r:SIMILAR_TO]->(b:Node) RETURN a.id AS src, b.id AS tgt"
    )
    existing_keys: set[tuple[str, str]] = set()
    async for record in result:
        fwd = (record["src"], record["tgt"])
        existing_keys.add(fwd)
        existing_keys.add((fwd[1], fwd[0]))

    # Bulk upsert edges via UNWIND — creates new AND updates stale similarities
    to_upsert = [
        {"src": str(e.src), "tgt": str(e.tgt), "sim": e.props.similarity} for e in desired
    ]
    if to_upsert:
        await tx.run(
            "UNWIND $edges AS e "
            "MATCH (a:Node {id: e.src}), (b:Node {id: e.tgt}) "
            "MERGE (a)-[r:SIMILAR_TO]->(b) SET r.similarity = e.sim",
            edges=to_upsert,
        )

    # Bulk prune stale edges (match either direction)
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

    n_new = sum(1 for e in to_upsert if (e["src"], e["tgt"]) not in existing_keys)
    delta = n_new - len(stale)
    log.debug(
        "SIMILAR_SYNC: desired=%d upsert=%d(new=%d) prune=%d delta=%d threshold=%.3f",
        len(desired),
        len(to_upsert),
        n_new,
        len(stale),
        delta,
        threshold,
    )
    return delta

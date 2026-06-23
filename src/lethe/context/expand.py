"""PPR-based context expansion from seed nodes.

First step in context composition: expand -> score_candidates -> pack.
Computes Personalized PageRank to expand seed context via structural
and SIMILAR_TO edges.

Transition weights: w_ij = exp(tau * k_ij) / sum_k exp(tau * k_ik).
Structural edges: k_ij = normalize_cosine(cos(emb_i, emb_j)) ∈ [0, 1].
SIMILAR_TO edges: k_ij = c·h + (1-c)·sim·(1-contra) where
    h = support·(1-contra). Contradiction penalizes both the NLI
    term and the cosine fallback (degrades to sim·(1-contra)).
All transition logits live on [0, 1] for commensurate softmax scales.

Seeds = {task, parent, done children},
seed weights = normalize_cosine(ga)² + 0.01.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from lethe.config.config import ContextConfig  # noqa: TCH001
from lethe.embed.static_ops import cosine_similarity, normalize_cosine
from lethe.graph.schema import (
    CandidateNode,
    Edge,
    EdgeType,
    NodeId,
    NodeType,
    TaskNode,
)

log = logging.getLogger(__name__)

_UNEMBEDDED_SIM: float = 0.5
"""Neutral similarity for transitions involving unembedded nodes.

When embeddings are missing, PPR transitions receive uniform probability
rather than edge-type heuristics. Content relevance decisions come from
embeddings alone — structural topology only determines reachability.
"""


def expand(
    task: TaskNode,
    all_nodes: dict[NodeId, NodeType],
    adjacency: dict[NodeId, tuple[NodeId, ...]],
    goal_emb: np.ndarray,
    ctx_cfg: ContextConfig,
    edges: tuple[Edge, ...] = (),
) -> tuple[CandidateNode, ...]:
    """Expand context from weighted multi-seed set using PPR.

    Structural transitions: softmax(tau * cosine(emb_i, emb_j)).
    SIMILAR_TO transitions: softmax(tau * NLI_kernel) where the
    NLI kernel degrades to stored similarity when confidence=0.
    Seeds: current task + parent + terminal children (via SUBTASK_OF).
    Each seed weighted by goal_alignment².
    """
    top_k = ctx_cfg.ppr_top_k
    damping = ctx_cfg.ppr_damping
    max_iter = ctx_cfg.ppr_max_iter
    tolerance = ctx_cfg.ppr_tolerance

    node_list = list(all_nodes.keys())
    n = len(node_list)
    if n == 0:
        return ()
    idx_map = {nid: i for i, nid in enumerate(node_list)}

    if n == 1:
        log.debug("PPR_SINGLE: only 1 node, returning directly")
        return _build_candidates(
            node_list,
            np.array([0]),
            all_nodes,
            np.array([1.0]),
        )

    weighted_adj = _build_weighted_adjacency(
        node_list,
        idx_map,
        all_nodes,
        adjacency,
        edges,
        tau=ctx_cfg.ppr_softmax_tau,
    )

    seed_weights = np.zeros(n)
    seed_ids = _collect_seeds(task, all_nodes, edges)
    for seed_id in seed_ids:
        seed_weights[idx_map[seed_id]] = max(
            seed_weights[idx_map[seed_id]],
            _seed_weight(all_nodes[seed_id], goal_emb),
        )

    total = seed_weights.sum()
    if total < 1e-12:
        seed_weights = np.full(n, 1.0 / n)
    else:
        seed_weights /= total

    scores = seed_weights.copy()
    iters_run = max_iter
    last_residual = float("inf")
    for it in range(max_iter):
        new_scores = (1.0 - damping) * seed_weights
        dangling_mass = 0.0
        for i in range(n):
            neighbors = weighted_adj.get(i)
            if not neighbors:
                dangling_mass += damping * scores[i]
                continue
            mass = damping * scores[i]
            for j, w in neighbors:
                new_scores[j] += mass * w
        if dangling_mass > 1e-12:
            new_scores += dangling_mass * seed_weights

        last_residual = float(np.sum(np.abs(new_scores - scores)))
        scores = new_scores
        if last_residual < tolerance:
            iters_run = it + 1
            break

    n_edges_adj = sum(len(v) for v in weighted_adj.values())
    if iters_run >= max_iter:
        log.warning(
            "PPR_NO_CONVERGE: hit max_iter=%d residual=%.6f tol=%.1e nodes=%d edges=%d",
            max_iter,
            last_residual,
            tolerance,
            n,
            n_edges_adj,
        )

    ranked = np.argsort(-scores)
    seed_indices = frozenset(idx_map[nid] for nid in seed_ids if nid in idx_map)
    top_set = set(ranked[:top_k].tolist())
    top_set.update(seed_indices)
    final_indices = np.array(sorted(top_set, key=lambda i: -scores[i]))

    n_seeds = int(np.sum(seed_weights > 1e-8))
    n_with_emb = sum(1 for nid in node_list if all_nodes[nid].has_embedding)
    top5_scores = [float(scores[ranked[i]]) for i in range(min(5, n))]
    log.debug(
        "PPR: iters=%d nodes=%d(emb=%d) edges=%d seeds=%d top5=%s",
        iters_run,
        n,
        n_with_emb,
        n_edges_adj,
        n_seeds,
        [f"{s:.4f}" for s in top5_scores],
    )
    return _build_candidates(
        node_list,
        final_indices,
        all_nodes,
        scores,
    )


def _build_weighted_adjacency(
    node_list: list[NodeId],
    idx_map: dict[NodeId, int],
    all_nodes: dict[NodeId, NodeType],
    adjacency: dict[NodeId, tuple[NodeId, ...]],
    edges: tuple[Edge, ...],
    tau: float,
) -> dict[int, tuple[tuple[int, float], ...]]:
    """Build softmax-normalized transition table for PPR.

    For each node i, transition weights to neighbors are:
      w_ij = exp(tau * k_ij) / sum_k exp(tau * k_ik)

    Structural edges: k_ij = normalize_cosine(cos(emb_i, emb_j)) ∈ [0, 1].
    SIMILAR_TO edges: k_ij = c·h + (1-c)·sim·(1-contra) where h = support·(1-contra).
      Contradiction penalizes both the NLI term and the cosine fallback,
      so contradicting neighbors are universally suppressed in the walk.
    Unembedded structural edges: k_ij = 0.5 (neutral).
    All logits on [0, 1] before softmax for commensurate scales.
    """
    raw: dict[int, dict[int, float]] = {}

    for i, nid in enumerate(node_list):
        node_i = all_nodes[nid]
        emb_i = node_i.embedding if node_i.has_embedding else None
        for neighbor_id in adjacency.get(nid, ()):
            j = idx_map.get(neighbor_id)
            if j is None:
                continue
            node_j = all_nodes[neighbor_id]
            emb_j = node_j.embedding if node_j.has_embedding else None
            if emb_i is not None and emb_j is not None:
                sim = normalize_cosine(cosine_similarity(emb_i, emb_j))
            else:
                sim = _UNEMBEDDED_SIM
            neighbors_i = raw.setdefault(i, {})
            neighbors_i[j] = max(neighbors_i.get(j, 0.0), sim)

    for edge in edges:
        if edge.etype != EdgeType.SIMILAR_TO:
            continue
        ei = idx_map.get(edge.src)
        ej = idx_map.get(edge.tgt)
        if ei is None or ej is None:
            continue
        p = edge.props
        contra_pen = 1.0 - p.contradiction
        h = p.support * contra_pen
        sim = p.confidence * h + (1.0 - p.confidence) * p.similarity * contra_pen
        neighbors_i = raw.setdefault(ei, {})
        neighbors_i[ej] = max(neighbors_i.get(ej, 0.0), sim)
        neighbors_j = raw.setdefault(ej, {})
        neighbors_j[ei] = max(neighbors_j.get(ei, 0.0), sim)

    result: dict[int, tuple[tuple[int, float], ...]] = {}
    for i, neighbors in raw.items():
        sims = list(neighbors.values())
        max_sim = max(sims)
        exp_vals = {j: math.exp(tau * (s - max_sim)) for j, s in neighbors.items()}
        exp_total = sum(exp_vals.values())
        if exp_total > 1e-10:
            result[i] = tuple((j, v / exp_total) for j, v in exp_vals.items())
    return result


def _collect_seeds(
    task: TaskNode,
    all_nodes: dict[NodeId, NodeType],
    edges: tuple[Edge, ...],
) -> list[NodeId]:
    """Collect seed set: task + parent + terminal children.

    Terminal (done/failed) children as seeds lets PPR reach evidence
    that supported them — critical during composition, where the parent
    needs to see the evidence its children synthesized from.
    """
    seen: set[NodeId] = {task.id}
    seeds: list[NodeId] = [task.id]

    for edge in edges:
        if (
            edge.src == task.id
            and edge.etype == EdgeType.SUBTASK_OF
            and edge.tgt in all_nodes
            and edge.tgt not in seen
        ):
            seen.add(edge.tgt)
            seeds.append(edge.tgt)
        if edge.tgt == task.id and edge.etype == EdgeType.SUBTASK_OF:
            child = all_nodes.get(edge.src)
            if isinstance(child, TaskNode) and child.is_terminal and edge.src not in seen:
                seen.add(edge.src)
                seeds.append(edge.src)

    return seeds


def _seed_weight(node: NodeType, goal_emb: np.ndarray) -> float:
    """Compute seed weight as ga² + 0.01.

    Squaring amplifies differentiation between seeds: a seed with GA=0.8
    gets weight 0.65 vs GA=0.4 getting 0.17 (≈4x ratio instead of 2x).
    The additive 0.01 prevents zero-weight seeds from being invisible.
    Unembedded nodes receive _UNEMBEDDED_SIM² + 0.01.
    """
    if not node.has_embedding or goal_emb.shape[0] == 0:
        return _UNEMBEDDED_SIM * _UNEMBEDDED_SIM + 0.01
    raw_ga = cosine_similarity(node.embedding, goal_emb)
    ga = normalize_cosine(raw_ga)
    return ga * ga + 0.01


def _build_candidates(
    node_list: list[NodeId],
    indices: np.ndarray,
    all_nodes: dict[NodeId, NodeType],
    scores: np.ndarray,
) -> tuple[CandidateNode, ...]:
    """Build CandidateNodes from PPR-ranked indices."""
    candidates: list[CandidateNode] = []
    for idx in indices:
        nid = node_list[int(idx)]
        node = all_nodes[nid]
        candidates.append(
            CandidateNode(
                node=node,
                pagerank_score=float(scores[int(idx)]),
            )
        )
    return tuple(candidates)

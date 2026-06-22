"""Greedy submodular knapsack with incremental MIG.

Greedy selection over candidates ordered by (relevance - beta * redundancy)
under token budget. Falls back to best singleton when greedy selects nothing.
MIG computed incrementally during selection.
AdaGReS beta: mean/max geodesic ratio clamped [beta_min, beta_max].

Public utilities:
    group_by_budget — generic left-to-right arithmetic partitioning.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from lethe.graph.schema import (
    EMPTY_EMBEDDING_2D,
    CandidateNode,
    NodeId,
    NodeLabel,
    PositionedSubgraph,
    Subgraph,
    Verbosity,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from lethe.config.config import ContextConfig

log = logging.getLogger(__name__)


def group_by_budget[T](
    ordered: Sequence[T],
    budget_tokens: int,
    token_fn: Callable[[T], int],
) -> tuple[tuple[T, ...], ...]:
    """Left-to-right greedy partitioning. Preserves order. Generic over item type."""
    groups: list[list[T]] = [[]]
    current_tokens = 0
    for item in ordered:
        tok = token_fn(item)
        if current_tokens + tok > budget_tokens and groups[-1]:
            groups.append([])
            current_tokens = 0
        groups[-1].append(item)
        current_tokens += tok
    return tuple(tuple(g) for g in groups if g)


def pack(
    scored_candidates: tuple[tuple[CandidateNode, float], ...],
    budget_tokens: int,
    ctx_cfg: ContextConfig,
    priority_ids: frozenset[NodeId] = frozenset(),
) -> Subgraph:
    """Single-phase greedy MIG packing under token budget.

    priority_ids are pre-reserved at VERBATIM before greedy selection.
    This guarantees the active task and goal are always in context
    without post-pack verbosity upgrades that could overflow the budget.
    Falls back to best singleton when greedy selects nothing.
    """
    if not scored_candidates:
        return Subgraph(nodes=())

    beta = _compute_adagres_beta(
        scored_candidates, ctx_cfg.adagres_beta_min, ctx_cfg.adagres_beta_max
    )

    selected: list[tuple[CandidateNode, Verbosity]] = []
    sel_embs = _SelectedEmbeddings()
    total_tokens = 0
    greedy_objective = 0.0

    remaining = list(scored_candidates)
    reserved_nids: set[NodeId] = set()
    for idx in range(len(remaining) - 1, -1, -1):
        candidate, _rel = remaining[idx]
        if candidate.node.id in priority_ids:
            verb, tok = _downgrade_to_fit(
                candidate, Verbosity.VERBATIM, budget_tokens - total_tokens
            )
            if verb is not None:
                selected.append((candidate, verb))
                sel_embs.add(candidate)
                total_tokens += tok
                reserved_nids.add(candidate.node.id)
            remaining.pop(idx)
    if reserved_nids:
        log.debug(
            "KNAPSACK_RESERVE: %d priority nodes (%d tokens)",
            len(reserved_nids),
            total_tokens,
        )

    while remaining:
        best_idx = -1
        best_density = 0.0
        best_verb = Verbosity.GIST
        best_tok = 0
        best_mig_val = 0.0

        mig_scores = _batch_incremental_mig(remaining, sel_embs.matrix, beta)

        for idx, (candidate, _relevance) in enumerate(remaining):
            mig = mig_scores[idx]
            verb = Verbosity.VERBATIM
            tok = candidate.estimated_tokens(verb)
            if total_tokens + tok > budget_tokens:
                verb, tok = _downgrade_to_fit(candidate, verb, budget_tokens - total_tokens)
                if verb is None:
                    continue
            density = mig / max(1, tok)
            if density > best_density:
                best_density = density
                best_idx = idx
                best_verb = verb
                best_tok = tok
                best_mig_val = mig

        if best_idx < 0:
            break

        candidate, _relevance = remaining.pop(best_idx)
        selected.append((candidate, best_verb))
        greedy_objective += best_mig_val
        sel_embs.add(candidate)
        total_tokens += best_tok

    log.debug(
        "KNAPSACK_GREEDY: selected=%d tokens=%d/%d objective=%.3f beta=%.3f verbosities=%s",
        len(selected),
        total_tokens,
        budget_tokens,
        greedy_objective,
        beta,
        {v.value: sum(1 for _, vb in selected if vb == v) for v in Verbosity},
    )

    if not selected:
        best_single: tuple[CandidateNode, float, Verbosity] | None = None
        for c, rel in scored_candidates:
            verb, tok = _downgrade_to_fit(c, Verbosity.VERBATIM, budget_tokens)
            if verb is None:
                continue
            if best_single is None or rel > best_single[1]:
                best_single = (c, rel, verb)
        if best_single is not None:
            bs_c, _bs_rel, bs_verb = best_single
            return Subgraph(nodes=((bs_c, bs_verb),))

    return Subgraph(nodes=tuple(selected))


class _SelectedEmbeddings:
    """Incrementally-built matrix of selected embeddings for vectorized MIG.

    matrix is always a valid ndarray — EMPTY_EMBEDDING_2D when no rows,
    a stacked (N, D) matrix otherwise. No None in the algebraic path.
    """

    __slots__ = ("_rows", "_matrix")

    def __init__(self) -> None:
        self._rows: list[np.ndarray] = []
        self._matrix: np.ndarray = EMPTY_EMBEDDING_2D

    def add(self, candidate: CandidateNode) -> None:
        if not candidate.node.has_embedding:
            return
        emb = candidate.node.embedding
        norm = float(np.linalg.norm(emb))
        if norm < 1e-8:
            return
        self._rows.append(emb / norm)
        self._matrix = EMPTY_EMBEDDING_2D

    @property
    def matrix(self) -> np.ndarray:
        """Always returns a valid array. shape[0]==0 when empty."""
        if not self._rows:
            return EMPTY_EMBEDDING_2D
        if self._matrix.shape[0] == 0:
            self._matrix = np.stack(self._rows)
        return self._matrix


_BETA_SAMPLE_SIZE: int = 200


def _compute_adagres_beta(
    candidates: tuple[tuple[CandidateNode, float], ...],
    beta_min: float,
    beta_max: float,
) -> float:
    """AdaGReS beta: diversity-scaled redundancy penalty.

    Identical pool -> beta ~ beta_min (low penalty — redundancy inevitable).
    Diverse pool -> beta ~ beta_max (high penalty — redundancy avoidable).
    Samples up to _BETA_SAMPLE_SIZE embeddings to keep O(n^2) tractable.
    """
    embs: list[np.ndarray] = []
    for c, _ in candidates:
        if c.node.has_embedding:
            embs.append(c.node.embedding)

    if len(embs) < 2:
        return beta_min

    if len(embs) > _BETA_SAMPLE_SIZE:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(embs), size=_BETA_SAMPLE_SIZE, replace=False)
        embs = [embs[i] for i in indices]

    matrix = np.stack(embs)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normed = matrix / norms
    sim_matrix = np.clip(normed @ normed.T, -1.0, 1.0)
    dist_matrix = np.arccos(sim_matrix) / np.pi

    n = len(embs)
    mask = ~np.eye(n, dtype=bool)
    pairwise_dist: np.ndarray[tuple[int], np.dtype[np.float64]] = dist_matrix[mask]

    mean_dist = float(np.mean(pairwise_dist))
    max_dist = float(np.max(pairwise_dist))

    ratio = mean_dist / max(max_dist, 1e-10)
    return float(np.clip(ratio, beta_min, beta_max))


def _batch_incremental_mig(
    remaining: list[tuple[CandidateNode, float]],
    selected_matrix: np.ndarray,
    beta: float,
) -> list[float]:
    """MIG for all remaining candidates in one matrix multiply."""
    relevances = np.array([rel for _, rel in remaining], dtype=np.float64)
    mig = relevances.copy()

    if selected_matrix.shape[0] == 0:
        return [float(x) for x in mig]

    embedded_indices: list[int] = []
    embedded_rows: list[np.ndarray] = []
    for i, (candidate, _) in enumerate(remaining):
        if not candidate.node.has_embedding:
            continue
        emb = candidate.node.embedding
        if float(np.linalg.norm(emb)) < 1e-8:
            continue
        embedded_indices.append(i)
        embedded_rows.append(emb)

    if not embedded_indices:
        return [float(x) for x in mig]

    emb_stack = np.stack(embedded_rows)
    norms = np.maximum(np.linalg.norm(emb_stack, axis=1, keepdims=True), 1e-8)
    normed = emb_stack / norms
    sims = selected_matrix @ normed.T
    max_redund = np.maximum(sims.max(axis=0), 0.0)
    for j, i in enumerate(embedded_indices):
        mig[i] = remaining[i][1] * (1.0 - beta * max_redund[j])

    return [float(x) for x in mig]


def _downgrade_to_fit(
    candidate: CandidateNode,
    preferred: Verbosity,
    remaining_tokens: int,
) -> tuple[Verbosity | None, int]:
    """Try preferred verbosity, fall back to GIST. Returns (None, 0) if neither fits."""
    tok = candidate.estimated_tokens(preferred)
    if tok <= remaining_tokens:
        return preferred, tok
    if preferred != Verbosity.GIST:
        tok = candidate.estimated_tokens(Verbosity.GIST)
        if tok <= remaining_tokens:
            return Verbosity.GIST, tok
    return None, 0


def assign_positions(
    subgraph: Subgraph,
    current_task_id: NodeId,
    goal_task_id: NodeId,
    dependency_ids: frozenset[NodeId] = frozenset(),
) -> PositionedSubgraph:
    """Assign nodes to head/bulk/tail zones (U-shape attention bias).

    Head: goal task, dependencies.
    Tail: current task (verbatim).
    Bulk: PageRank-ordered remaining nodes.
    """
    head: list[tuple[CandidateNode, Verbosity]] = []
    bulk: list[tuple[CandidateNode, Verbosity]] = []
    tail: list[tuple[CandidateNode, Verbosity]] = []

    for candidate, verbosity in subgraph.nodes:
        node = candidate.node
        nid = node.id

        if node.label == NodeLabel.TASK and nid == current_task_id:
            tail.append((candidate, verbosity))
        elif (node.label == NodeLabel.TASK and nid == goal_task_id) or nid in dependency_ids:
            head.append((candidate, verbosity))
        else:
            bulk.append((candidate, verbosity))

    bulk.sort(key=lambda pair: pair[0].pagerank_score, reverse=True)

    return PositionedSubgraph(
        head=tuple(head),
        bulk=tuple(bulk),
        tail=tuple(tail),
    )

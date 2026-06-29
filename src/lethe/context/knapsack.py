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
    EvidenceNode,
    NodeId,
    NodeLabel,
    PositionedSubgraph,
    Subgraph,
    Verbosity,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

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
    goal_task_id: NodeId | None = None,
    rel_counts: Mapping[NodeId, int] | None = None,
    nli_adj: Mapping[tuple[NodeId, NodeId], tuple[float, float, float, float]] | None = None,
    budget_pressure: float = 0.0,
) -> Subgraph:
    """Single-phase greedy MIG packing under token budget.

    priority_ids are pre-reserved at VERBATIM before greedy selection,
    with goal_task_id reserved first to prevent budget-pressure drops.
    Falls back to best singleton when greedy selects nothing.

    rel_counts maps node IDs to their relationship line count in the DIN
    output, used to account for relationship token overhead in budget.
    nli_adj: pre-computed NLI pair adjacency from index_nli_edges().
    budget_pressure: modulates AdaGReS beta — higher pressure increases
    anti-redundancy, selecting fewer nodes with more depth per node.
    """
    if not scored_candidates:
        return Subgraph(nodes=())

    _rc = rel_counts or {}
    nli_adj = nli_adj or {}

    def _tok(c: CandidateNode, v: Verbosity) -> int:
        return c.estimated_tokens(v, n_rels=_rc.get(c.node.id, 0))

    base_beta = _compute_adagres_beta(
        scored_candidates, ctx_cfg.adagres_beta_min, ctx_cfg.adagres_beta_max
    )
    pressure_boost = budget_pressure * budget_pressure * 0.3
    beta = min(base_beta + pressure_boost, ctx_cfg.adagres_beta_max)

    selected: list[tuple[CandidateNode, Verbosity]] = []
    selected_nids: list[NodeId] = []
    selected_scores: list[float] = []
    sel_embs = _SelectedEmbeddings()
    total_tokens = 0
    greedy_objective = 0.0

    remaining = list(scored_candidates)
    reserved_nids: set[NodeId] = set()
    dropped_priority: list[NodeId] = []
    priority_order = sorted(
        [i for i, (c, _) in enumerate(remaining) if c.node.id in priority_ids],
        key=lambda i: (
            0 if remaining[i][0].node.id == goal_task_id else 1,
            -remaining[i][1],
        ),
    )
    indices_to_remove: list[int] = []
    for idx in priority_order:
        candidate, _rel = remaining[idx]
        remaining_budget = budget_tokens - total_tokens
        verb, tok = _downgrade_to_fit(candidate, Verbosity.VERBATIM, remaining_budget, _rc)
        if verb is not None:
            selected.append((candidate, verb))
            sel_embs.add(candidate)
            selected_nids.append(candidate.node.id)
            selected_scores.append(_rel)
            total_tokens += tok
            reserved_nids.add(candidate.node.id)
        else:
            dropped_priority.append(candidate.node.id)
        indices_to_remove.append(idx)
    for idx in sorted(indices_to_remove, reverse=True):
        remaining.pop(idx)
    if reserved_nids:
        log.debug(
            "KNAPSACK_RESERVE: %d priority nodes (%d tokens)",
            len(reserved_nids),
            total_tokens,
        )
    if dropped_priority:
        log.warning(
            "KNAPSACK_PRIORITY_DROP: %d priority nodes could not fit budget "
            "(budget=%d used=%d ids=%s)",
            len(dropped_priority),
            budget_tokens,
            total_tokens,
            [str(nid)[:12] for nid in dropped_priority],
        )

    while remaining:
        best_idx = -1
        best_density = 0.0
        best_verb = Verbosity.GIST
        best_tok = 0
        best_mig_val = 0.0

        mig_scores = _batch_incremental_mig(
            remaining,
            sel_embs.matrix,
            beta,
            nli_adj=nli_adj,
            selected_nids=selected_nids,
            selected_scores=selected_scores,
        )

        for idx, (candidate, _relevance) in enumerate(remaining):
            mig = mig_scores[idx]
            verb = Verbosity.VERBATIM
            tok = _tok(candidate, verb)
            if total_tokens + tok > budget_tokens:
                verb, tok = _downgrade_to_fit(candidate, verb, budget_tokens - total_tokens, _rc)
                if verb is None:
                    continue
            strength_tiebreak = (
                candidate.node.strength * 1e-6
                if isinstance(candidate.node, EvidenceNode)
                else 1e-6
            )
            density = mig / max(1, tok) + strength_tiebreak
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
        selected_nids.append(candidate.node.id)
        selected_scores.append(_relevance)
        total_tokens += best_tok

    fill_pct = total_tokens / max(budget_tokens, 1) * 100
    log.info(
        "KNAPSACK: selected=%d tokens=%d/%d(%.0f%%) objective=%.3f beta=%.3f verbosities=%s",
        len(selected),
        total_tokens,
        budget_tokens,
        fill_pct,
        greedy_objective,
        beta,
        {v.value: sum(1 for _, vb in selected if vb == v) for v in Verbosity},
    )

    if not selected:
        best_single: tuple[CandidateNode, float, Verbosity] | None = None
        for c, rel in scored_candidates:
            verb, tok = _downgrade_to_fit(c, Verbosity.VERBATIM, budget_tokens, rc=_rc)
            if verb is None:
                continue
            if best_single is None or rel > best_single[1]:
                best_single = (c, rel, verb)
        if best_single is not None:
            bs_c, _bs_rel, bs_verb = best_single
            log.warning(
                "KNAPSACK_FALLBACK: greedy selected nothing, using singleton %s (rel=%.3f)",
                bs_c.node.short_id,
                _bs_rel,
            )
            return Subgraph(nodes=((bs_c, bs_verb),), node_scores=((bs_c.node.id, _bs_rel),))

    score_lookup = {c.node.id: s for c, s in scored_candidates}
    ns = tuple((cn.node.id, score_lookup.get(cn.node.id, 0.0)) for cn, _ in selected)
    return Subgraph(nodes=tuple(selected), node_scores=ns)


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
        if norm < 1e-8 or not np.all(np.isfinite(emb)):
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
    expected_dim: int | None = None
    for c, _ in candidates:
        if c.node.has_embedding:
            e = c.node.embedding
            if expected_dim is None:
                expected_dim = e.shape[0]
            if e.shape[0] == expected_dim:
                embs.append(e)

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

    return float(np.clip(mean_dist / 0.5, beta_min, beta_max))


_NLI_REDUND_WEIGHT: float = 0.4
"""Weight for NLI logical redundancy adjustment in MIG.

Modulates cosine redundancy: high mutual equivalence → more redundant
(true paraphrases), high contradiction → less redundant (disputants
should co-occur for balanced context), high independence → less redundant
(genuinely novel topic not captured by cosine). Uses the full NLI
classification simplex for principled redundancy estimation."""


def _batch_incremental_mig(
    remaining: list[tuple[CandidateNode, float]],
    selected_matrix: np.ndarray,
    beta: float,
    *,
    nli_adj: Mapping[tuple[NodeId, NodeId], tuple[float, float, float, float]] | None = None,
    selected_nids: list[NodeId] | None = None,
    selected_scores: list[float] | None = None,
) -> list[float]:
    """MIG for all remaining candidates in one matrix multiply.

    When NLI adjacency is available, modulates cosine redundancy using
    the full classification simplex, **weighted by selected node relevance**:
    - Equivalence with HIGH-SCORING selected node → strong redundancy
      (paraphrase of already-included quality evidence)
    - Contradiction with HIGH-SCORING selected node → reduced redundancy
      (we want both sides of a substantive disagreement)
    - High independence from ALL selected nodes → minimal redundancy
      (genuinely novel perspective not measurable by cosine alone)

    Score-weighting ensures redundancy with low-relevance selected nodes
    (which are in the set due to priority reservation) doesn't suppress
    high-quality diverse candidates.
    """
    relevances = np.array([rel for _, rel in remaining], dtype=np.float64)
    mig = relevances.copy()

    if selected_matrix.shape[0] == 0:
        return [float(x) for x in mig]

    embedded_indices: list[int] = []
    embedded_rows: list[np.ndarray] = []
    expected_dim = selected_matrix.shape[1] if selected_matrix.ndim == 2 else 0
    for i, (candidate, _) in enumerate(remaining):
        if not candidate.node.has_embedding:
            continue
        emb = candidate.node.embedding
        if expected_dim > 0 and emb.shape[0] != expected_dim:
            continue
        embedded_indices.append(i)
        embedded_rows.append(emb)

    if not embedded_indices:
        for i, (c, _) in enumerate(remaining):
            node = c.node
            strength = node.strength if isinstance(node, EvidenceNode) else 1.0
            mig[i] = max(0.0, mig[i] * (0.5 + 0.5 * strength) * (1.0 - 0.5 * beta))
        return [float(x) for x in mig]

    emb_stack = np.stack(embedded_rows)
    norms = np.maximum(np.linalg.norm(emb_stack, axis=1, keepdims=True), 1e-8)
    normed = emb_stack / norms
    sims = np.clip(selected_matrix @ normed.T, -1.0, 1.0)
    max_redund = np.maximum(sims.max(axis=0), 0.0)
    mean_sel_redund = float(max_redund.mean()) if max_redund.size > 0 else 0.0

    nli_corrections = np.zeros(len(embedded_indices))
    sel_scores = selected_scores or []
    if nli_adj and selected_nids:
        for j, i in enumerate(embedded_indices):
            cand_nid = remaining[i][0].node.id
            equiv_sum = 0.0
            con_sum = 0.0
            indep_sum = 0.0
            weight_sum = 0.0
            for k, sel_nid in enumerate(selected_nids):
                pair = nli_adj.get((cand_nid, sel_nid))
                if pair is not None:
                    conf = pair[2]
                    score_w = sel_scores[k] if k < len(sel_scores) else 1.0
                    w = conf * (0.3 + 0.7 * score_w)
                    equiv_sum += pair[3] * w
                    con_sum += pair[1] * w
                    indep_sum += (1.0 - pair[0] - pair[1] - pair[3]) * w
                    weight_sum += w
            if weight_sum > 0.0:
                mean_equiv = equiv_sum / weight_sum
                mean_con = con_sum / weight_sum
                mean_indep = indep_sum / weight_sum
                nli_corrections[j] = (
                    mean_equiv * 1.2 - mean_con * 0.8 - mean_indep * 0.4 * (1.0 - mean_equiv)
                )

    for j, i in enumerate(embedded_indices):
        node = remaining[i][0].node
        strength = node.strength if isinstance(node, EvidenceNode) else 1.0
        quality = 0.5 + 0.5 * strength
        effective_redund = max_redund[j] + _NLI_REDUND_WEIGHT * nli_corrections[j]
        effective_redund = max(0.0, min(1.0, effective_redund))
        mig[i] = max(0.0, remaining[i][1] * quality * (1.0 - beta * effective_redund))

    for i, (c, _) in enumerate(remaining):
        if c.node.has_embedding:
            continue
        node = c.node
        strength = node.strength if isinstance(node, EvidenceNode) else 1.0
        quality = 0.5 + 0.5 * strength
        mig[i] = max(0.0, mig[i] * quality * (1.0 - beta * mean_sel_redund))

    return [float(x) for x in mig]


def _downgrade_to_fit(
    candidate: CandidateNode,
    preferred: Verbosity,
    remaining_tokens: int,
    rc: Mapping[NodeId, int] | None = None,
) -> tuple[Verbosity | None, int]:
    """Try preferred verbosity, fall back to GIST. Returns (None, 0) if neither fits."""
    n_rels = (rc or {}).get(candidate.node.id, 0)
    tok = candidate.estimated_tokens(preferred, n_rels=n_rels)
    if tok <= remaining_tokens:
        return preferred, tok
    if preferred != Verbosity.GIST:
        tok = candidate.estimated_tokens(Verbosity.GIST, n_rels=n_rels)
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

    score_map = dict(subgraph.node_scores)
    bulk.sort(key=lambda pair: score_map.get(pair[0].node.id, 0.0), reverse=True)

    return PositionedSubgraph(
        head=tuple(head),
        bulk=tuple(bulk),
        tail=tuple(tail),
    )

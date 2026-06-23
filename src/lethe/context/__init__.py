"""Context composition — scoring, packing, and positioning evidence into LLM prompts.

:func:`compose_context` is the single entry point — scores, packs, and
positions candidate nodes under a token budget for iteration context.
Final answer assembly uses a separate DFS + MMR path (``compose.assembly``).

Scoring blends goal alignment with PPR centrality via entropy-adaptive
weighting. Budget pressure shifts the blend toward GA as iterations
progress — continuous algebraic weight shift, no prompting.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from lethe.context.knapsack import assign_positions, pack
from lethe.embed.smooth import clamp01
from lethe.embed.static_ops import batch_cosine_similarity, normalize_cosine
from lethe.graph.schema import EvidenceNode

if TYPE_CHECKING:
    from lethe.config.config import ContextConfig
    from lethe.graph.schema import (
        CandidateNode,
        NodeId,
        PositionedSubgraph,
    )

log = logging.getLogger(__name__)

_ENTROPY_ATTENUATION: float = 0.5
"""Entropy's contribution is halved vs pressure (p²) to prevent uniform
PPR distributions from fully overriding the configured GA weight."""

_SCORE_FLOOR: float = 0.01
"""Anti-starvation epsilon added to every candidate score before clamp.

Prevents zero-score candidates from being invisible to the greedy knapsack.
MIG diversity can still surface low-relevance items, but only if their score
is nonzero. Without this floor, unembedded candidates (GA=0, PR>0) would get
exactly PR weight — fine — but candidates with both GA=0 and PR→0 vanish."""


def compose_context(
    candidates: tuple[CandidateNode, ...],
    goal_emb: np.ndarray,
    *,
    n_ctx: int,
    ctx_cfg: ContextConfig,
    budget_pressure: float = 0.0,
    current_task_id: NodeId,
    goal_task_id: NodeId,
    dependency_ids: frozenset[NodeId] = frozenset(),
    framing_tokens: int,
) -> PositionedSubgraph:
    """Score → pack → position candidates under token budget.

    Used by the iteration loop to build DIN-Read context. Final answer
    composition uses a separate path (compose/assembly.py with DFS+MMR).
    Scoring blends goal alignment with PPR centrality, modulated by
    budget pressure. Packing uses incremental MIG under token budget.
    Positioning assigns head/bulk/tail zones for U-shape attention.

    framing_tokens: total DIN overhead (static protocol framing + dynamic
    WARN block) subtracted from context budget.
    """
    scored = _score_candidates(
        candidates,
        goal_emb,
        budget_pressure,
        ga_weight=ctx_cfg.scoring_ga_weight,
    )

    overhead = framing_tokens
    context_budget = max(0, int(n_ctx * ctx_cfg.context_ratio) - overhead)

    priority_ids = frozenset({current_task_id, goal_task_id}) | dependency_ids
    subgraph = pack(
        scored,
        context_budget,
        ctx_cfg,
        priority_ids=priority_ids,
    )

    positioned = assign_positions(
        subgraph,
        current_task_id,
        goal_task_id=goal_task_id,
        dependency_ids=dependency_ids,
    )

    log.debug(
        "CTX_COMPOSE: candidates=%d scored=%d packed=%d budget=%d",
        len(candidates),
        len(scored),
        len(positioned),
        context_budget,
    )

    return positioned


def _score_candidates(
    candidates: tuple[CandidateNode, ...],
    goal_emb: np.ndarray,
    budget_pressure: float = 0.0,
    ga_weight: float = 0.5,
) -> tuple[tuple[CandidateNode, float], ...]:
    """Score each candidate by relevance for knapsack input.

    The GA/PR blend adapts to two signals:
    1. PPR entropy — when PPR is uniform (uninformative), GA dominates.
    2. Budget pressure — as pressure rises, GA weight increases further,
       making context increasingly goal-focused (synthesis-encouraging).

    The pressure effect is quadratic (p²) matching the smooth-curve
    design: gentle early, aggressive late.
    """
    if not candidates:
        return ()

    pr_scores = np.array([c.pagerank_score for c in candidates])
    pr_total = float(pr_scores.sum())
    if pr_total < 1e-10 or len(candidates) < 2:
        normalized_entropy = 1.0
        pr_norm = np.full(len(candidates), 1.0 / len(candidates))
    else:
        pr_norm = pr_scores / pr_total
        positive = pr_norm[pr_norm > 1e-12]
        pr_entropy = float(-np.sum(positive * np.log(positive)))
        normalized_entropy = pr_entropy / math.log(len(candidates))

    p = clamp01(budget_pressure)
    entropy_shift = (1.0 - ga_weight) * normalized_entropy * _ENTROPY_ATTENUATION
    pressure_shift = (1.0 - ga_weight) * p * p
    effective_ga_weight = clamp01(ga_weight + entropy_shift + pressure_shift)
    effective_pr_weight = 1.0 - effective_ga_weight

    embedded_indices = [i for i, c in enumerate(candidates) if c.node.has_embedding]
    ga_map: dict[int, float] = {}
    if embedded_indices:
        emb_matrix = np.stack([candidates[i].node.embedding for i in embedded_indices])
        raw_cos = batch_cosine_similarity(emb_matrix, goal_emb)
        ga_map = {
            idx: normalize_cosine(float(raw_cos[j])) for j, idx in enumerate(embedded_indices)
        }

    scored: list[tuple[CandidateNode, float]] = []
    for i, c in enumerate(candidates):
        ga = ga_map.get(i, 0.0)
        pr = float(pr_norm[i])
        raw = effective_ga_weight * ga + effective_pr_weight * pr + _SCORE_FLOOR
        if isinstance(c.node, EvidenceNode):
            raw *= 0.5 + 0.5 * c.node.strength
        scored.append((c, clamp01(raw)))

    if scored:
        top_score = max(s for _, s in scored)
        mean_score = sum(s for _, s in scored) / len(scored)
        log.debug(
            "SCORING: n=%d ga_w=%.3f(eff=%.3f) pr_w=%.3f entropy=%.3f p=%.3f top=%.3f mean=%.3f",
            len(scored),
            ga_weight,
            effective_ga_weight,
            effective_pr_weight,
            normalized_entropy,
            p,
            top_score,
            mean_score,
        )
    return tuple(scored)

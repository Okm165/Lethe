"""Relevance scoring per candidate node.

Entropy-adaptive GA/PR blend producing (CandidateNode, score) pairs
for the knapsack. MIG and coverage live in knapsack.py.

Budget pressure works algebraically: as pressure rises (0→1), GA weight
shifts toward 1.0. This makes the context increasingly goal-focused,
naturally encouraging synthesis over exploration without any prompting.
Follows the smooth-cost-curve principle from architecture narrations:
continuous algebraic weight shifts for all quantitative signals.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from lethe.embed.smooth import clamp01
from lethe.embed.static_ops import batch_cosine_similarity, normalize_cosine

if TYPE_CHECKING:
    from lethe.graph.schema import CandidateNode

log = logging.getLogger(__name__)


def score_candidates(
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
    design: gentle early, aggressive late. This is the algebraic budget
    mechanism — no prompting, no phases, just continuous weight shifts.

    Entropy uses ε-floor log: p·log(p+ε) → 0 as p→0 (L'Hôpital).
    No boolean filters needed in the summation.
    """
    if not candidates:
        return ()

    pr_scores = [c.pagerank_score for c in candidates]
    max_pr = max(pr_scores) + 1e-10
    pr_norm = [p / max_pr for p in pr_scores]
    pr_total = sum(pr_norm) + 1e-10
    pr_probs = [p / pr_total for p in pr_norm]
    pr_entropy = -sum(p * math.log(p + 1e-10) for p in pr_probs)
    max_entropy = math.log(len(candidates) + 1e-10) if len(candidates) > 1 else 1.0
    normalized_entropy = pr_entropy / (max_entropy + 1e-10)

    p = clamp01(budget_pressure)
    entropy_shift = (1.0 - ga_weight) * normalized_entropy * 0.5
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

    from lethe.graph.schema import EvidenceNode

    scored: list[tuple[CandidateNode, float]] = []
    for i, (c, pr) in enumerate(zip(candidates, pr_norm, strict=True)):
        ga = ga_map.get(i, 0.0)
        raw = effective_ga_weight * ga + effective_pr_weight * pr + 0.01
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

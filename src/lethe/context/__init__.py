"""Context composition — scoring, packing, and positioning evidence into LLM prompts.

:func:`compose_context` is the pipeline that scores, packs, and
positions candidate nodes under a token budget for iteration context.
Final answer assembly uses a separate DFS + MMR path (``compose.assembly``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from lethe.context.knapsack import assign_positions, pack
from lethe.context.score import score_candidates

if TYPE_CHECKING:
    import numpy as np

    from lethe.config.config import ContextConfig
    from lethe.graph.schema import (
        CandidateNode,
        NodeId,
        PositionedSubgraph,
    )

log = logging.getLogger(__name__)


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
) -> PositionedSubgraph:
    """Score → pack → position candidates under token budget.

    Used by the iteration loop to build DIN-Read context. Final answer
    composition uses a separate path (compose/assembly.py with DFS+MMR).
    Scoring blends goal alignment with PPR centrality, modulated by
    budget pressure. Packing uses incremental MIG under token budget.
    Positioning assigns head/bulk/tail zones for U-shape attention.
    """
    scored = score_candidates(
        candidates,
        goal_emb,
        budget_pressure,
        ga_weight=ctx_cfg.scoring_ga_weight,
    )

    context_budget = max(0, int(n_ctx * ctx_cfg.context_ratio) - ctx_cfg.din_framing_tokens)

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

"""Context composition — scoring, packing, and positioning evidence into LLM prompts.

:func:`compose_context` is the single entry point — scores, packs, and
positions candidate nodes under a token budget for iteration context.
Final answer assembly uses a separate DFS + MMR path (``compose.assembly``).

Scoring combines goal alignment with PPR centrality via entropy-adaptive
weighting, MODULATED by an NLI coherence factor that acts as a
multiplicative gate on relevance.

The NLI coherence factor uses dead-zone semantics:
  - Dead zone: majority of evidence stays at coherence=1.0 (untouched)
  - Penalty zone: nodes with high reliable-contradiction + isolation → suppressed
  - Boost zone: nodes with strong support from multiple neighbors → amplified

This targets vocabulary-collision noise (e.g. "Stake Casino" matching
"Stake DAO" by cosine) while preserving legitimate diverse evidence
that is merely NLI-independent from other nodes.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Final

import numpy as np

from lethe.context.knapsack import assign_positions, pack
from lethe.embed.smooth import clamp01
from lethe.embed.spectral import EMPTY_SVD, SharedSVD
from lethe.embed.static_ops import batch_cosine_similarity, normalize_cosine_batch
from lethe.graph.schema import Edge, EdgeType, EvidenceNode, NodeId

if TYPE_CHECKING:
    from lethe.config.config import ContextConfig
    from lethe.graph.schema import (
        CandidateNode,
        PositionedSubgraph,
    )

log = logging.getLogger(__name__)

_ENTROPY_ATTENUATION: float = 0.5
"""Entropy's contribution is halved vs pressure (p²) to prevent uniform
PPR distributions from fully overriding the configured GA weight."""

_COHERENCE_FLOOR: float = 0.30
"""Minimum coherence factor — prevents total suppression of any candidate.
Even strongly contradicted nodes retain 30% of their base score."""

_COHERENCE_CEIL: float = 1.35
"""Maximum coherence factor — well-supported nodes can amplify up to 135%."""

_PENALTY_THRESHOLD: float = 0.22
"""Net signal below which penalty activates. Set BELOW DeBERTa's typical
baseline net (~-0.12 for same-topic non-entailing pairs) to ensure only
evidence significantly MORE contradicted than average gets penalized.
DeBERTa inherently outputs higher contradiction (~0.35) than support (~0.14)
for topically similar but non-entailing text."""

_BOOST_THRESHOLD: float = -0.08
"""Net signal above which boost activates. Set slightly below zero to
account for DeBERTa's inherent contradiction bias (baseline net ≈ -0.12).
Evidence with net > -0.08 is LESS contradicted than the typical baseline,
indicating genuine relevance confirmation from its NLI neighborhood."""

_PENALTY_STEEPNESS: float = 5.0
"""Sigmoid steepness for penalty region. Controls how quickly penalty
deepens beyond the threshold. At 5.0, depth=0.2 gives ~47% penalty."""

_BOOST_STEEPNESS: float = 4.0
"""Sigmoid steepness for boost region. Slightly gentler than penalty
since support is rarer and should be rewarded generously."""

_GAP_WEIGHT: float = 0.1
"""SVD gap bonus weight — scales the coverage gap contribution to scoring."""

_SCORE_FLOOR: float = 0.01
"""Anti-starvation epsilon added to every candidate score before clamp."""


NliAdj = dict[tuple[NodeId, NodeId], tuple[float, float, float, float]]
"""Symmetric pair adjacency: (nid_a, nid_b) → (support, contradiction, confidence, equivalence)."""

NliNeighborEntry = tuple[NodeId, float, float, float, float]
"""(neighbor_id, contradiction, support, independence, base_weight)."""

NliNeighborhoods = dict[NodeId, list[NliNeighborEntry]]
"""Per-node raw NLI neighbor data — enables GA-weighted coherence computation."""


def index_nli_edges(
    edges: tuple[Edge, ...],
) -> tuple[NliNeighborhoods, NliAdj]:
    """Single-pass NLI edge index — returns (neighborhoods, adjacency).

    Neighborhoods: per-node list of raw NLI neighbor data for GA-weighted
    coherence computation. Each entry preserves the full classification
    simplex and base weight (confidence * similarity_blend), enabling
    downstream scoring to incorporate neighbor quality (GA) as a weight.

    Adjacency: symmetric pair lookup for MIG redundancy in knapsack.
    Both skip edges with confidence < 0.1 (unenriched or circuit-breaker zeros).
    """
    neighborhoods: NliNeighborhoods = defaultdict(list)
    adj: NliAdj = {}
    for e in edges:
        if e.etype != EdgeType.SIMILAR_TO or e.props.confidence < 0.1:
            continue
        base_w = e.props.confidence * (0.5 + 0.5 * e.props.similarity)
        neighborhoods[e.src].append(
            (e.tgt, e.props.contradiction, e.props.support, e.props.independence, base_w)
        )
        neighborhoods[e.tgt].append(
            (e.src, e.props.contradiction, e.props.support, e.props.independence, base_w)
        )
        pair = (e.props.support, e.props.contradiction, e.props.confidence, e.props.equivalence)
        adj[(e.src, e.tgt)] = pair
        adj[(e.tgt, e.src)] = pair
    return dict(neighborhoods), adj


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
    svd: SharedSVD = EMPTY_SVD,
    edges: tuple[Edge, ...] = (),
) -> PositionedSubgraph:
    """Score → pack → position candidates under token budget.

    Used by the iteration loop to build DIN-Read context. Final answer
    composition uses a separate path (compose/assembly.py with DFS+MMR).
    Scoring blends goal alignment with PPR centrality, modulated by
    NLI coherence factor. Packing uses incremental MIG under token budget.
    Positioning assigns head/bulk/tail zones for U-shape attention.

    framing_tokens: total DIN overhead (static protocol framing + dynamic
    WARN block) subtracted from context budget.
    """
    neighborhoods, nli_adj = index_nli_edges(edges)
    if edges:
        n_similar = sum(1 for e in edges if e.etype == EdgeType.SIMILAR_TO)
        log.debug(
            "NLI_INDEX: similar_edges=%d nodes_with_neighbors=%d adj_pairs=%d",
            n_similar,
            len(neighborhoods),
            len(nli_adj) // 2,
        )
    scored = _score_candidates(
        candidates,
        goal_emb,
        budget_pressure,
        ga_weight=ctx_cfg.scoring_ga_weight,
        svd=svd,
        neighborhoods=neighborhoods,
    )

    context_budget = max(0, int(n_ctx * ctx_cfg.context_ratio) - framing_tokens)

    from lethe.din.read import MAX_RELS_PER_NODE

    candidate_ids = {c.node.id for c, _ in scored}
    structural_rc: dict[NodeId, int] = defaultdict(int)
    similar_rc: dict[NodeId, int] = defaultdict(int)
    for e in edges:
        if e.src not in candidate_ids or e.tgt not in candidate_ids:
            continue
        if e.etype == EdgeType.SIMILAR_TO:
            similar_rc[e.src] += 1
            similar_rc[e.tgt] += 1
        elif e.etype == EdgeType.SUBTASK_OF:
            structural_rc[e.tgt] += 1
        elif e.etype == EdgeType.DEPENDS_ON:
            structural_rc[e.src] += 1
    all_nids = set(structural_rc) | set(similar_rc)
    capped_rc: dict[NodeId, int] = {
        nid: structural_rc.get(nid, 0) + min(similar_rc.get(nid, 0), MAX_RELS_PER_NODE)
        for nid in all_nids
    }

    priority_ids = frozenset({current_task_id, goal_task_id}) | dependency_ids
    subgraph = pack(
        scored,
        context_budget,
        ctx_cfg,
        priority_ids=priority_ids,
        goal_task_id=goal_task_id,
        rel_counts=capped_rc,
        nli_adj=nli_adj,
        budget_pressure=budget_pressure,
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


_EMPTY_NEIGHBORHOODS: Final[NliNeighborhoods] = {}


def _compute_coherence_factor(
    mean_sup: float,
    mean_contra: float,
    mean_indep: float,
    *,
    goal_alignment: float = 0.0,
) -> float:
    """Compute NLI coherence modulator with dead-zone semantics.

    Key semantic insight: NLI independence between evidence PAIRS means
    "topically unrelated statements" — this DISCOUNTS the reliability of
    both contradiction and support signals. Two perfectly relevant facts
    about the same protocol can be NLI-independent (different aspects).

    The formula uses a **dead zone** where coherence stays at 1.0 for the
    majority of evidence. Only clear statistical outliers get modulated:

    1. High reliable-contradiction + low support → PENALTY (vocabulary-collision noise)
    2. High support AND low contradiction → BOOST (thesis-confirmed)
    3. Everything else → 1.0 (neutral, legitimate diverse evidence)

    goal_alignment gates the isolation penalty: high-GA nodes that show
    NLI independence are contextual background — not noise.
    """
    reliability = 1.0 - mean_indep * 0.4

    effective_contra = mean_contra * reliability
    effective_sup = mean_sup * (1.0 + 0.3 * (1.0 - mean_indep))

    ga_protection = goal_alignment * goal_alignment
    isolation_boost = max(0.0, mean_indep - 0.55) * mean_contra * 2.5 * (1.0 - ga_protection)

    net = effective_sup - effective_contra - isolation_boost

    if net < -_PENALTY_THRESHOLD:
        depth = -net - _PENALTY_THRESHOLD
        sigmoid = 1.0 / (1.0 + math.exp(-_PENALTY_STEEPNESS * depth))
        activation = 2.0 * (sigmoid - 0.5)
        return 1.0 - (1.0 - _COHERENCE_FLOOR) * activation
    elif net > _BOOST_THRESHOLD:
        height = net - _BOOST_THRESHOLD
        sigmoid = 1.0 / (1.0 + math.exp(-_BOOST_STEEPNESS * height))
        activation = 2.0 * (sigmoid - 0.5)
        return 1.0 + (_COHERENCE_CEIL - 1.0) * activation
    else:
        return 1.0


def _ga_weighted_coherence(
    node_id: NodeId,
    neighborhoods: NliNeighborhoods,
    ga_lookup: dict[NodeId, float],
    own_ga: float,
) -> float:
    """Compute coherence using GA-weighted NLI signals from neighbors.

    The algebraic insight: coherence measures whether a node's NLI
    neighborhood CONFIRMS its relevance. Confirmation from high-GA
    neighbors (topically relevant evidence) is a strong quality signal.
    Confirmation from low-GA neighbors (noise) is meaningless co-clustering.

    For each NLI neighbor, the contribution weight is:
        w_effective = base_weight * (0.2 + 0.8 * neighbor_ga²)

    The neighbor_ga² term makes this highly discriminative:
    - GA=0.9 neighbor → weight factor = 0.2 + 0.8*0.81 = 0.848 (strong)
    - GA=0.5 neighbor → weight factor = 0.2 + 0.8*0.25 = 0.400 (moderate)
    - GA=0.2 neighbor → weight factor = 0.2 + 0.8*0.04 = 0.232 (weak)

    This ensures noise clusters (all low-GA) barely influence each other's
    coherence, while relevant evidence clusters propagate mutual support.
    """
    neighbors = neighborhoods.get(node_id)
    if not neighbors:
        return 1.0

    weighted_con = 0.0
    weighted_sup = 0.0
    weighted_indep = 0.0
    total_weight = 0.0

    for neighbor_id, con, sup, indep, base_w in neighbors:
        neighbor_ga = ga_lookup.get(neighbor_id, 0.0)
        ga_factor = 0.2 + 0.8 * neighbor_ga * neighbor_ga
        w = base_w * ga_factor
        weighted_con += con * w
        weighted_sup += sup * w
        weighted_indep += indep * w
        total_weight += w

    if total_weight < 0.1:
        return 1.0

    mean_con = weighted_con / total_weight
    mean_sup = weighted_sup / total_weight
    mean_indep = weighted_indep / total_weight

    return _compute_coherence_factor(mean_sup, mean_con, mean_indep, goal_alignment=own_ga)


def _score_candidates(
    candidates: tuple[CandidateNode, ...],
    goal_emb: np.ndarray,
    budget_pressure: float = 0.0,
    ga_weight: float = 0.5,
    svd: SharedSVD = EMPTY_SVD,
    neighborhoods: NliNeighborhoods = _EMPTY_NEIGHBORHOODS,
) -> tuple[tuple[CandidateNode, float], ...]:
    """Score each candidate by relevance for knapsack input.

    The GA/PR blend adapts to two signals:
    1. PPR entropy — when PPR is uniform (uninformative), GA dominates.
    2. Budget pressure — as pressure rises, GA weight increases further.

    NLI coherence is computed with **GA-weighted neighbor contributions**:
    each neighbor's NLI signal is scaled by that neighbor's own goal-alignment
    squared. This implements quality-aware coherence propagation:
    - Support from high-GA nodes strongly boosts (thesis confirmed by quality evidence)
    - Support from low-GA nodes barely matters (noise co-clustering)
    - Contradiction from high-GA nodes penalizes (genuine conflict with quality evidence)
    - Contradiction from low-GA nodes barely matters (noise disagreeing is irrelevant)

    This algebraically solves vocabulary-collision noise: "Stake Casino" articles
    have low GA for a "Stake DAO" query, so they can't boost each other's coherence
    even though they're mutually NLI-supporting within their noise cluster.

    When SVD is available, candidates filling unexplored subspace
    directions receive a gap bonus (scaled by GA to avoid boosting
    irrelevant evidence).
    """
    if not candidates:
        return ()

    pr_scores = np.array([c.pagerank_score for c in candidates])
    pr_total = float(pr_scores.sum())
    if pr_total < 1e-10 or len(candidates) < 2:
        normalized_entropy = 0.0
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

    ga_map: dict[int, float] = {}
    ga_by_nid: dict[NodeId, float] = {}
    gap_map: dict[int, float] = {}
    expected_dim = goal_emb.shape[0]
    embedded_pairs = [
        (i, candidates[i].node.embedding)
        for i in range(len(candidates))
        if candidates[i].node.has_embedding
        and candidates[i].node.embedding.shape[0] == expected_dim
    ]
    embedded_indices = [p[0] for p in embedded_pairs]
    if embedded_indices:
        emb_matrix = np.stack([p[1] for p in embedded_pairs])
        raw_cos = batch_cosine_similarity(emb_matrix, goal_emb)
        gas = normalize_cosine_batch(raw_cos)
        ga_map = dict(zip(embedded_indices, (float(g) for g in gas), strict=True))
        for idx, ga_val in ga_map.items():
            ga_by_nid[candidates[idx].node.id] = ga_val
        if svd.s.shape[0] > 0:
            coverages = svd.coverage(emb_matrix)
            for j, idx in enumerate(embedded_indices):
                gap_map[idx] = 1.0 - float(coverages[j])

    raw_scores: list[float] = []
    n_evidence = n_unembedded = n_zero_ga = 0
    n_coherence_boosted = n_coherence_penalized = 0
    coherence_values: list[float] = []
    for i, c in enumerate(candidates):
        ga = ga_map.get(i, 0.0)
        pr = float(pr_norm[i])
        gap_bonus = gap_map.get(i, 0.0) * ga * _GAP_WEIGHT

        base = effective_ga_weight * ga + effective_pr_weight * pr + gap_bonus

        coherence = 1.0
        if isinstance(c.node, EvidenceNode) and neighborhoods:
            coherence = _ga_weighted_coherence(
                c.node.id,
                neighborhoods,
                ga_by_nid,
                ga,
            )
            if coherence != 1.0:
                coherence_values.append(coherence)
                if coherence > 1.05:
                    n_coherence_boosted += 1
                elif coherence < 0.85:
                    n_coherence_penalized += 1

        raw = max(0.0, base * coherence + _SCORE_FLOOR)
        raw_scores.append(raw)
        if isinstance(c.node, EvidenceNode):
            n_evidence += 1
        if not c.node.has_embedding:
            n_unembedded += 1
        if ga < 0.01:
            n_zero_ga += 1

    max_raw = max(raw_scores) if raw_scores else 1.0
    normalizer = max_raw if max_raw > 1e-10 else 1.0
    scored: list[tuple[CandidateNode, float]] = []
    total_score = 0.0
    top_score = 0.0
    for c, raw in zip(candidates, raw_scores, strict=True):
        s = raw / normalizer
        scored.append((c, s))
        total_score += s
        if s > top_score:
            top_score = s

    if scored:
        min_score = min(s for _, s in scored)
        mean_score = total_score / len(scored)
        spread = top_score - min_score
        coh_stats = ""
        if coherence_values:
            coh_arr = np.array(coherence_values)
            coh_stats = (
                f" coh=[min={float(coh_arr.min()):.3f} "
                f"mean={float(coh_arr.mean()):.3f} "
                f"max={float(coh_arr.max()):.3f}]"
            )
        log.debug(
            "SCORING: n=%d(ev=%d) ga_w=%.3f(eff=%.3f) pr_w=%.3f entropy=%.3f "
            "p=%.3f top=%.3f mean=%.3f min=%.3f spread=%.4f "
            "unembed=%d zero_ga=%d contra=%d support=%d%s",
            len(scored),
            n_evidence,
            ga_weight,
            effective_ga_weight,
            effective_pr_weight,
            normalized_entropy,
            p,
            top_score,
            mean_score,
            min_score,
            spread,
            n_unembedded,
            n_zero_ga,
            n_coherence_penalized,
            n_coherence_boosted,
            coh_stats,
        )
        if spread < 0.01 and len(scored) >= 5:
            log.warning(
                "SCORE_COLLAPSE: spread=%.4f across %d candidates — "
                "knapsack will degenerate to insertion order",
                spread,
                len(scored),
            )
    return tuple(scored)

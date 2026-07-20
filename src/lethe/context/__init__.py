"""Context composition — scoring, packing, and positioning evidence into LLM prompts.

:func:`compose_context` is the single entry point — scores, packs, and
positions candidate nodes under a token budget for iteration context.
Final answer assembly uses a separate DFS + MMR path (``compose.assembly``).

Scoring combines goal alignment with PPR centrality via entropy-adaptive
weighting, MODULATED by NLI coherence, thesis polarity, and dialectic value.

Coherence uses **directional_strength** on the NLI 4-simplex:
  direction = engagement · (sup - contra_excess) / (sup + contra_excess)
Gated linearly by **purity** (entropy distance from uniform simplex)
and classifier confidence. This is a signed, centered modulator:
  - Positive direction with appreciable purity → coherence > 1 (boost)
  - Negative direction with appreciable purity → coherence < 1 (suppress)
  - Low purity or high independence → coherence ≈ 1 (uncertain)

Dialectic bonus: nodes with strong contradiction from high-GA neighbors
receive a bonus that rewards including opposing evidence — essential for
balanced research. Contradiction penalizes coherence but boosts dialectic
value, ensuring the final context includes counterarguments.

Scores are z-scored then softmax-normalized (temperature τ=3.0) to
preserve relative magnitude and dynamic range for the knapsack,
preventing the score-collapse that occurred with max-normalization.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Final

import numpy as np

from lethe.context.knapsack import assign_positions, pack
from lethe.din.read import MAX_RELS_PER_NODE
from lethe.embed.smooth import clamp01, directional_strength, simplex_purity, soft_gate
from lethe.embed.spectral import EMPTY_SVD, SharedSVD
from lethe.embed.static_ops import batch_cosine_similarity, normalize_cosine_batch
from lethe.graph.schema import (
    NLI_SCORING_THRESHOLD,
    Edge,
    EdgeType,
    EvidenceNode,
    NodeId,
    deberta_contra_baseline,
)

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

_COHERENCE_FLOOR: float = 0.20
"""Minimum coherence factor — prevents total suppression of any candidate.
Lowered from 0.30 to 0.20 for more aggressive noise suppression. Nodes
that are both highly contradicted AND isolated (vocabulary collision
signature) now retain only 20% of their base score. The prior 30% floor
was too generous — it let noise evidence with moderate GA (0.65-0.75)
maintain enough density to outcompete lower-GA but genuinely relevant
evidence in the knapsack."""

_COHERENCE_CEIL: float = 1.50
"""Maximum coherence factor — well-supported nodes can amplify up to 150%.
Raised from 1.40 to widen the coherence dynamic range. With the recalibrated
baseline (0.15) and log-ratio polarity, the penalty arm now works (floor=0.20),
creating a 5:1 ratio between maximally penalized and neutral (0.20 vs 1.0).
The ceiling needs to match: at 1.50, the boost/penalty ratio is 1.50/0.20 = 7.5,
giving sufficient discriminative power for the knapsack to separate well-
corroborated evidence from noise while preserving the asymmetry between
boost (moderate) and penalty (aggressive) that matches the Bayesian prior
that most evidence in a topically-filtered graph is relevant."""

_GAP_WEIGHT: float = 0.20
"""SVD gap bonus weight — scales the coverage gap contribution to scoring.
Raised from 0.15 to increase reward for evidence in unexplored subspace
directions. The gap bonus is already GA-gated (low-GA noise can't claim
gap credit), so the higher weight preferentially pulls in quality evidence
from underrepresented research angles, improving context breadth."""

_ISOLATION_INDEP_THRESHOLD: float = 0.55
"""Independence level above which isolation penalty activates."""

_ISOLATION_PENALTY_SCALE: float = 3.0
"""Isolation penalty strength multiplier for vocabulary-collision detection."""

_NEIGHBOR_CONFIDENCE_SCALE: float = 2.5
"""Exponential ramp scale for neighborhood density. At 2.5 neighbors,
confidence reaches ~63%. At 5 neighbors, ~87%. Below 2, the coherence
signal is attenuated toward neutral (1.0) to prevent single noisy
edges from dominating the coherence factor."""

_SCORE_FLOOR: float = 0.01
"""Anti-starvation epsilon added to every candidate score before clamp."""

_SPECTRAL_NLI_CROSS_WEIGHT: float = 0.15
"""Weight for the spectral-NLI cross-term in scoring.

Raised from 0.08 to make the coherence×gap interaction materially influence
candidate ranking. At 0.15, a candidate with gap=0.3 and coherence=1.1:
  cross = 0.3 × 0.1 × 0.15 = 0.0045 (additive bonus)
and with gap=0.3 and coherence=0.7:
  cross = 0.3 × (-0.3) × 0.15 = -0.0135 (additive penalty)
The sign matters: NLI-corroborated evidence in spectral gaps gets amplified;
NLI-contradicted evidence in gaps gets suppressed — vocabulary collision
in an unexplored direction should not claim coverage credit."""

_POLARITY_WEIGHT: float = 0.12
"""Weight for thesis polarity in candidate scoring.

Thesis polarity modulates the raw score multiplicatively:
  score *= (1 + polarity * weight)
At 0.12, a strongly thesis-supporting node (polarity=+0.8) gets a ~10% boost,
while a thesis-challenging node (polarity=-0.5) gets a ~6% penalty. This is
large enough for the knapsack to prefer thesis-aligned evidence when scores
are close, but small enough that high-GA contradicting evidence still enters
the context for balanced reasoning. Raised from 0.05 where the signal was
negligible (max 5% modulation, invisible to the knapsack)."""

_POLARITY_EQUIV_WEIGHT: float = 0.5
"""Equivalence contribution to thesis polarity.

Equivalence (bidirectional entailment) indicates the neighbor paraphrases
the thesis, contributing positively to polarity at 50% weight since
paraphrase is weaker evidence of thesis support than direct entailment."""

_DIALECTIC_BONUS_WEIGHT: float = 0.10
"""Additive bonus for nodes with strong dialectic signal from high-GA neighbors.

Evidence that is contradicted by other high-GA evidence represents genuine
conflict worth surfacing to the LLM. Without this, coherence penalizes
contradicted nodes, hiding counterarguments from the context.

The bonus uses the *dialectic variance* of the node's NLI neighborhood:
when neighbors exhibit both strong support AND strong contradiction
(high variance in directional_strength), the node sits at a point of
genuine intellectual tension. The bonus scales with:
  dialectic_var * GA * engagement
where dialectic_var = var(directional_strength_j) across GA-weighted neighbors."""

_DIALECTIC_POLARITY_THRESHOLD: float = 0.15
"""Minimum |polarity| required to activate dialectic bonus.
Below this, the NLI signal is too weak to represent genuine disagreement."""

_DIALECTIC_VARIANCE_FLOOR: float = 0.02
"""Minimum variance in directional signals across neighbors to activate
dialectic bonus. Below this, the neighborhood is directionally uniform
(all supporting or all contradicting) and there's no dialectic tension."""

_PPR_NLI_OVERLAP_FACTOR: float = 0.55
"""How much to attenuate coherence's deviation from 1.0 when PPR already
carries NLI signal.

NLI affects scoring three ways: (1) PPR kernel weights, (2) coherence factor,
(3) strength refinement. When PPR weight is high and NLI coverage is good, the
coherence multiplier double-counts the same edge data. This factor scales the
coherence deviation: coh' = 1 + (coh - 1) * (1 - factor * pr_weight * nli_cov).
At pr_weight=0.5, nli_coverage=0.85: attenuation = 1 - 0.55*0.5*0.85 ≈ 0.77."""


NliAdj = dict[tuple[NodeId, NodeId], tuple[float, float, float, float, float]]
"""Symmetric pair adjacency: (nid_a, nid_b) → (sup, contra, conf, equiv, indep).

All five NLI simplex components are stored from the L1-normalized classifier
output (support + contradiction + independence + equivalence = 1.0).
Confidence is separate and measures absolute classifier certainty."""

NliNeighborEntry = tuple[NodeId, float, float, float, float, float, float]
"""(neighbor_id, contradiction, support, independence, base_weight, equivalence, confidence).

confidence is the raw classifier confidence, stored separately from base_weight
(which is confidence * sim_blend) so downstream functions can use pure classifier
confidence for purity attenuation without cosine-similarity contamination."""

NliNeighborhoods = dict[NodeId, list[NliNeighborEntry]]
"""Per-node raw NLI neighbor data — enables GA-weighted coherence computation."""

SimilarDegreeMap = dict[NodeId, int]
"""Per-node total SIMILAR_TO degree (including unenriched edges)."""


def index_nli_edges(
    edges: tuple[Edge, ...],
) -> tuple[NliNeighborhoods, NliAdj, SimilarDegreeMap]:
    """Single-pass NLI edge index — returns (neighborhoods, adjacency, total_degree).

    Neighborhoods: per-node list of raw NLI neighbor data for GA-weighted
    coherence computation. Each entry preserves the full classification
    simplex and base weight (confidence * similarity_blend), enabling
    downstream scoring to incorporate neighbor quality (GA) as a weight.

    Adjacency: symmetric pair lookup for MIG redundancy in knapsack.
    Both skip edges with confidence < NLI_SCORING_THRESHOLD (unenriched or circuit-breaker zeros).

    Total degree: counts ALL SIMILAR_TO edges per node (including unenriched).
    Used for NLI coverage-aware coherence attenuation — when a node has
    many total SIMILAR_TO neighbors but few enriched ones, the coherence
    signal is based on incomplete data and should be attenuated toward 1.0.
    """
    neighborhoods: NliNeighborhoods = defaultdict(list)
    adj: NliAdj = {}
    total_degree: dict[NodeId, int] = defaultdict(int)
    for e in edges:
        if e.etype != EdgeType.SIMILAR_TO:
            continue
        total_degree[e.src] += 1
        total_degree[e.tgt] += 1
        if e.props.confidence < NLI_SCORING_THRESHOLD:
            continue
        base_w = e.props.confidence * (0.5 + 0.5 * e.props.similarity)
        neighborhoods[e.src].append(
            (
                e.tgt,
                e.props.contradiction,
                e.props.support,
                e.props.independence,
                base_w,
                e.props.equivalence,
                e.props.confidence,
            )
        )
        neighborhoods[e.tgt].append(
            (
                e.src,
                e.props.contradiction,
                e.props.support,
                e.props.independence,
                base_w,
                e.props.equivalence,
                e.props.confidence,
            )
        )
        pair = (
            e.props.support,
            e.props.contradiction,
            e.props.confidence,
            e.props.equivalence,
            e.props.independence,
        )
        adj[(e.src, e.tgt)] = pair
        adj[(e.tgt, e.src)] = pair
    return dict(neighborhoods), adj, dict(total_degree)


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
    neighborhoods, nli_adj, similar_degree = index_nli_edges(edges)
    if edges:
        n_similar = sum(1 for e in edges if e.etype == EdgeType.SIMILAR_TO)
        n_enriched_similar = sum(
            1
            for e in edges
            if e.etype == EdgeType.SIMILAR_TO and e.props.confidence >= NLI_SCORING_THRESHOLD
        )
        coverage_pct = 100.0 * n_enriched_similar / max(1, n_similar)
        log.debug(
            "NLI_INDEX: similar_edges=%d enriched=%d(%.0f%%) nodes_with_neighbors=%d adj_pairs=%d",
            n_similar,
            n_enriched_similar,
            coverage_pct,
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
        similar_degree=similar_degree,
    )

    raw_budget = int(n_ctx * ctx_cfg.context_ratio)
    context_budget = max(0, raw_budget - framing_tokens)
    if context_budget == 0:
        log.error(
            "CONTEXT_BUDGET_ZERO: framing_tokens=%d >= allocation=%d (n_ctx=%d × ratio=%.2f) "
            "— packing will produce empty context",
            framing_tokens,
            raw_budget,
            n_ctx,
            ctx_cfg.context_ratio,
        )
    elif context_budget < raw_budget // 4:
        log.warning(
            "CONTEXT_BUDGET_LOW: framing_tokens=%d consumed %.0f%% of allocation=%d — "
            "only %d tokens remain for node content",
            framing_tokens,
            (1 - context_budget / raw_budget) * 100,
            raw_budget,
            context_budget,
        )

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
"""Immutable empty default for NLI neighborhood lookups.
Avoids mutable default arg while providing a typed sentinel."""

_EMPTY_DEGREE_MAP: Final[SimilarDegreeMap] = {}
"""Immutable empty default for SIMILAR_TO degree counts.
Avoids mutable default arg while providing a typed sentinel."""

_COVERAGE_ATTENUATION_FLOOR: float = 0.3
"""Minimum NLI coverage factor — even at 0% coverage, coherence
retains 30% of its distance from 1.0 (combined with density_confidence).
This prevents total loss of coherence signal when NLI enrichment is
just starting for a node's neighborhood."""


def _compute_coherence_factor(
    mean_sup: float,
    mean_contra: float,
    mean_indep: float,
    *,
    goal_alignment: float = 0.0,
    n_neighbors: int = 0,
    mean_equiv: float = 0.0,
    mean_confidence: float = 1.0,
) -> float:
    """Compute NLI coherence modulator via directional signal algebra.

    Three orthogonal signal dimensions from the NLI 4-simplex:

    1. **Direction** (support vs contradiction axis):
       direction = (sup - contra_excess) / (sup + contra_excess) * engagement
       Linear in the sup-con difference, no epsilon log-ratio needed.
       Equivalence contributes a bonus on the support side.

    2. **Isolation penalty** (vocabulary collision detector):
       High independence + contradiction + low GA → noise signature.
       Uses soft_gate for smooth activation.

    3. **Signal quality** (how much to trust the direction):
       product of purity (simplex concentration), confidence (classifier
       certainty), and density (neighborhood sample size).

    The separation of direction from quality is the key algebraic insight:
    direction determines the sign and magnitude, quality gates how far
    the coherence factor deviates from 1.0. This avoids the prior
    log-ratio's pathological behavior where contra_excess ≈ 0 collapsed
    polarity to +1 regardless of support level.

    Output: coherence in [_COHERENCE_FLOOR, _COHERENCE_CEIL], centered at 1.0.
    """
    contra_excess = max(0.0, mean_contra - deberta_contra_baseline(mean_confidence))

    raw_direction = directional_strength(
        mean_sup + mean_equiv * _POLARITY_EQUIV_WEIGHT,
        contra_excess,
        mean_indep,
    )

    ga_protection = goal_alignment * goal_alignment
    isolation_gate = soft_gate(mean_indep, _ISOLATION_INDEP_THRESHOLD, temperature=15.0)
    collision = isolation_gate * contra_excess * (1.0 - ga_protection)
    direction = raw_direction - collision * _ISOLATION_PENALTY_SCALE

    purity = simplex_purity(mean_sup, contra_excess, mean_indep, mean_equiv)
    # Linear purity with a floor: even at purity=0.05, some signal passes.
    # purity^2 was too aggressive — at typical DeBERTa purity (0.10-0.20),
    # squaring attenuated the coherence signal by 98%+, making it useless.
    # Linear gating preserves the purity's discriminative role while
    # allowing the typical signal range to produce measurable coherence.
    purity_gate = max(0.05, purity)
    conf_trust = 0.5 + 0.5 * mean_confidence
    density_confidence = 1.0 - math.exp(-n_neighbors / _NEIGHBOR_CONFIDENCE_SCALE)

    quality = purity_gate * conf_trust * density_confidence
    deviation = direction * quality

    amplitude = (_COHERENCE_CEIL - 1.0) if deviation > 0 else (1.0 - _COHERENCE_FLOOR)
    return max(_COHERENCE_FLOOR, min(_COHERENCE_CEIL, 1.0 + amplitude * deviation))


def _ga_weighted_coherence(
    node_id: NodeId,
    neighborhoods: NliNeighborhoods,
    ga_lookup: dict[NodeId, float],
    own_ga: float,
    total_similar_degree: int = 0,
) -> float:
    """Compute coherence using GA-weighted NLI signals from neighbors.

    The algebraic insight: coherence measures whether a node's NLI
    neighborhood CONFIRMS its relevance. Confirmation from high-GA
    neighbors (topically relevant evidence) is a strong quality signal.
    Confirmation from low-GA neighbors (noise) is meaningless co-clustering.

    For each NLI neighbor, the contribution weight is:
        w_effective = base_weight * (0.1 + 0.9 * neighbor_ga²)

    The neighbor_ga² term makes this highly discriminative:
    - GA=0.9 neighbor → weight factor = 0.1 + 0.9*0.81 = 0.829 (strong)
    - GA=0.5 neighbor → weight factor = 0.1 + 0.9*0.25 = 0.325 (moderate)
    - GA=0.2 neighbor → weight factor = 0.1 + 0.9*0.04 = 0.136 (weak)

    Coverage attenuation: when a node has many SIMILAR_TO edges but
    only a fraction are NLI-enriched, the coherence signal is based on
    incomplete data. The coverage ratio (enriched / total) attenuates
    the coherence deviation from 1.0:
        effective = 1.0 + (raw_coherence - 1.0) × coverage_factor
    This prevents both false penalties (noise looks coherent because
    contradicting edges aren't enriched yet) and false boosts (support
    from a non-representative sample of neighbors).
    """
    neighbors = neighborhoods.get(node_id)
    if not neighbors:
        return 1.0

    weighted_con = 0.0
    weighted_sup = 0.0
    weighted_indep = 0.0
    total_weight = 0.0
    n_effective = 0
    weighted_equiv = 0.0
    conf_sum = 0.0
    conf_count = 0

    for neighbor_id, con, sup, indep, base_w, equiv, raw_conf in neighbors:
        neighbor_ga = ga_lookup.get(neighbor_id, 0.0)
        ga_factor = 0.1 + 0.9 * neighbor_ga * neighbor_ga
        w = base_w * ga_factor
        if w < 1e-6:
            continue
        weighted_con += con * w
        weighted_sup += sup * w
        weighted_indep += indep * w
        weighted_equiv += equiv * w
        total_weight += w
        conf_sum += raw_conf
        conf_count += 1
        n_effective += 1

    if total_weight < 0.1:
        return 1.0

    inv_w = 1.0 / total_weight
    mean_con = weighted_con * inv_w
    mean_sup = weighted_sup * inv_w
    mean_indep = weighted_indep * inv_w
    mean_equiv = weighted_equiv * inv_w
    mean_conf = conf_sum / conf_count if conf_count > 0 else 1.0

    raw_coherence = _compute_coherence_factor(
        mean_sup,
        mean_con,
        mean_indep,
        goal_alignment=own_ga,
        n_neighbors=n_effective,
        mean_equiv=mean_equiv,
        mean_confidence=mean_conf,
    )
    n_enriched = len(neighbors)
    if total_similar_degree > 0 and n_enriched < total_similar_degree:
        coverage = n_enriched / total_similar_degree
        coverage_factor = (
            _COVERAGE_ATTENUATION_FLOOR + (1.0 - _COVERAGE_ATTENUATION_FLOOR) * coverage
        )
        return 1.0 + (raw_coherence - 1.0) * coverage_factor
    return raw_coherence


def _thesis_polarity_and_variance(
    node_id: NodeId,
    neighborhoods: NliNeighborhoods,
    ga_lookup: dict[NodeId, float],
) -> tuple[float, float]:
    """Compute thesis polarity and dialectic variance.

    Returns (polarity, variance) where:
    - polarity in [-1, +1]: mean directional signal (confirms/challenges thesis)
    - variance >= 0: GA-weighted variance of directional signals across neighbors

    Dialectic variance captures whether the neighborhood has uniform
    agreement (low variance) or genuine intellectual tension (high variance).
    A node surrounded by some supporters AND some contradicters has high
    variance, indicating it sits at a point of dialectic conflict — exactly
    the kind of evidence that should be surfaced for balanced research.

    The GA-weighted computation ensures only topically relevant neighbors
    influence both the polarity mean and its variance. Low-GA noise
    neighbors contribute minimally regardless of their NLI signals.
    """
    neighbors = neighborhoods.get(node_id)
    if not neighbors:
        return 0.0, 0.0

    weighted_sum = 0.0
    weighted_sq_sum = 0.0
    total_weight = 0.0

    for neighbor_id, con, sup, indep, base_w, equiv, _conf in neighbors:
        neighbor_ga = ga_lookup.get(neighbor_id, 0.0)
        ga_factor = 0.1 + 0.9 * neighbor_ga * neighbor_ga
        w = base_w * ga_factor
        if w < 1e-6:
            continue

        contra_excess = max(0.0, con - deberta_contra_baseline(_conf))
        effective_sup = sup + equiv * _POLARITY_EQUIV_WEIGHT
        pair_polarity = directional_strength(effective_sup, contra_excess, indep)

        weighted_sum += pair_polarity * w
        weighted_sq_sum += pair_polarity * pair_polarity * w
        total_weight += w

    if total_weight < 0.1:
        return 0.0, 0.0

    mean_pol = weighted_sum / total_weight
    mean_sq = weighted_sq_sum / total_weight
    variance = max(0.0, mean_sq - mean_pol * mean_pol)

    return max(-1.0, min(1.0, mean_pol)), variance


def _score_candidates(
    candidates: tuple[CandidateNode, ...],
    goal_emb: np.ndarray,
    budget_pressure: float = 0.0,
    ga_weight: float = 0.5,
    svd: SharedSVD = EMPTY_SVD,
    neighborhoods: NliNeighborhoods = _EMPTY_NEIGHBORHOODS,
    similar_degree: SimilarDegreeMap = _EMPTY_DEGREE_MAP,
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
    directions receive a gap bonus that scales with both GA and the
    spectral significance of the gap (how much variance the unexplored
    direction captures). This prevents boosting irrelevant evidence
    into unexplored-but-unimportant subspace directions.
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
    _MIN_PR_WEIGHT = 0.08
    effective_ga_weight = clamp01(ga_weight + entropy_shift + pressure_shift)
    effective_pr_weight = max(_MIN_PR_WEIGHT, 1.0 - effective_ga_weight)
    effective_ga_weight = 1.0 - effective_pr_weight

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

    # Compute mean GA for spectral gap scaling: gap bonus is amplified
    # when overall evidence GA is high (the subspace is well-populated
    # and gaps represent genuinely unexplored research directions).
    all_gas = list(ga_map.values())
    mean_ga = sum(all_gas) / len(all_gas) if all_gas else 0.0
    gap_amplifier = 1.0 + mean_ga  # [1.0, 2.0] range

    raw_scores: list[float] = []
    n_evidence = n_unembedded = n_zero_ga = 0
    n_coherence_boosted = n_coherence_penalized = 0
    n_has_nli = n_no_nli = 0
    coverage_ratios: list[float] = []
    coherence_values: list[float] = []
    polarity_values: list[float] = []
    dialectic_vars: list[float] = []
    for i, c in enumerate(candidates):
        ga = ga_map.get(i, 0.0)
        pr = float(pr_norm[i])
        raw_gap = gap_map.get(i, 0.0)
        gap_bonus = raw_gap * ga * _GAP_WEIGHT * gap_amplifier

        base = effective_ga_weight * ga + effective_pr_weight * pr + gap_bonus

        coherence = 1.0
        node_polarity = 0.0
        dialectic_var = 0.0
        if isinstance(c.node, EvidenceNode) and neighborhoods:
            nid = c.node.id
            n_enriched = len(neighborhoods.get(nid, ()))
            n_total_sim = similar_degree.get(nid, 0)
            nli_cov = n_enriched / n_total_sim if n_total_sim > 0 else 0.0
            if n_enriched > 0:
                n_has_nli += 1
                if n_total_sim > 0:
                    coverage_ratios.append(nli_cov)
            elif n_total_sim > 0:
                n_no_nli += 1
            raw_coherence = _ga_weighted_coherence(
                nid,
                neighborhoods,
                ga_by_nid,
                ga,
                total_similar_degree=n_total_sim,
            )
            overlap_atten = 1.0 - _PPR_NLI_OVERLAP_FACTOR * effective_pr_weight * nli_cov
            coherence = 1.0 + (raw_coherence - 1.0) * overlap_atten
            node_polarity, dialectic_var = _thesis_polarity_and_variance(
                nid,
                neighborhoods,
                ga_by_nid,
            )
            if coherence != 1.0:
                coherence_values.append(coherence)
                if coherence > 1.01:
                    n_coherence_boosted += 1
                elif coherence < 0.99:
                    n_coherence_penalized += 1
            if abs(node_polarity) > 0.01:
                polarity_values.append(node_polarity)
            if dialectic_var > 0.001:
                dialectic_vars.append(dialectic_var)

        spectral_nli_cross = 0.0
        if raw_gap > 0.0:
            coherence_excess = coherence - 1.0
            spectral_nli_cross = raw_gap * coherence_excess * _SPECTRAL_NLI_CROSS_WEIGHT

        polarity_modulator = 1.0
        dialectic_bonus = 0.0
        if abs(node_polarity) > 0.01:
            polarity_modulator = 1.0 + node_polarity * _POLARITY_WEIGHT
        if dialectic_var >= _DIALECTIC_VARIANCE_FLOOR and ga > 0.3:
            # Variance-driven dialectic bonus: reward nodes at points of
            # genuine intellectual tension. sqrt(variance) gives the standard
            # deviation of directional signals — a measure of how spread
            # the neighborhood opinions are. Scale by GA so only relevant
            # evidence gets the bonus.
            dialectic_bonus = _DIALECTIC_BONUS_WEIGHT * math.sqrt(dialectic_var) * ga

        raw = max(
            0.0,
            base * coherence * polarity_modulator
            + spectral_nli_cross
            + dialectic_bonus
            + _SCORE_FLOOR,
        )
        raw_scores.append(raw)
        if isinstance(c.node, EvidenceNode):
            n_evidence += 1
        if not c.node.has_embedding:
            n_unembedded += 1
        if ga < 0.01:
            n_zero_ga += 1

    scores_arr = np.array(raw_scores)
    if len(scores_arr) > 1:
        mu = float(scores_arr.mean())
        sigma = float(scores_arr.std())
        z_scores = (scores_arr - mu) / sigma if sigma > 1e-10 else np.zeros_like(scores_arr)
        _SOFTMAX_TAU = 3.0
        exp_z = np.exp(z_scores / _SOFTMAX_TAU)
        softmax_scores = exp_z / float(exp_z.sum())
        shifted = softmax_scores * len(scores_arr)
    else:
        shifted = np.ones(len(scores_arr))
    scored: list[tuple[CandidateNode, float]] = []
    total_score = 0.0
    top_score = 0.0
    for c, s in zip(candidates, shifted.tolist(), strict=True):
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
        pol_stats = ""
        if polarity_values:
            pol_arr = np.array(polarity_values)
            n_thesis = int(np.sum(pol_arr > 0.05))
            n_anti = int(np.sum(pol_arr < -0.05))
            pol_stats = f" pol=[mean={float(pol_arr.mean()):.3f} thesis={n_thesis} anti={n_anti}]"
        nli_cov_stats = ""
        if n_has_nli + n_no_nli > 0:
            mean_cov = sum(coverage_ratios) / len(coverage_ratios) if coverage_ratios else 0.0
            nli_cov_stats = f" nli_cov=[has={n_has_nli} miss={n_no_nli} mean_ratio={mean_cov:.2f}]"
        dv_stats = ""
        if dialectic_vars:
            dv_arr = np.array(dialectic_vars)
            n_dialectic = int(np.sum(dv_arr >= _DIALECTIC_VARIANCE_FLOOR))
            dv_stats = (
                f" dial=[n={n_dialectic} mean_var={float(dv_arr.mean()):.4f} "
                f"max_var={float(dv_arr.max()):.4f}]"
            )
        log.debug(
            "SCORING: n=%d(ev=%d) ga_w=%.3f(eff=%.3f) pr_w=%.3f entropy=%.3f "
            "p=%.3f top=%.3f mean=%.3f min=%.3f spread=%.4f "
            "unembed=%d zero_ga=%d contra=%d support=%d%s%s%s%s",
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
            pol_stats,
            nli_cov_stats,
            dv_stats,
        )
        if spread < 0.01 and len(scored) >= 5:
            log.warning(
                "SCORE_COLLAPSE: spread=%.4f across %d candidates — "
                "knapsack will degenerate to insertion order",
                spread,
                len(scored),
            )
    return tuple(scored)

"""PPR-based context expansion from seed nodes.

First step in context composition: expand -> score_candidates -> pack.
Computes Personalized PageRank to expand seed context via structural
and SIMILAR_TO edges.

Transition weights: w_ij = exp(tau * k_ij) / sum_k exp(tau * k_ik).
Structural edges: k_ij = normalize_cosine(cos(emb_i, emb_j)) ∈ [0, 1].
SIMILAR_TO edges: NLI kernel with five additive components:
    k_ij = base × indep_gate + equiv_boost + thesis_polarity + purity_bonus + contest_bridge
  where:
    base = (conf·h + (1-conf)·sim·(1-contra_excess)) and h = support·(1-contra_excess)
    indep_gate = 1 - sigmoid(conf)·independence
    equiv_boost = equivalence·confidence·0.25
    thesis_polarity = (support - contra_excess)·engagement·0.12
    purity_bonus = simplex_purity·confidence·0.06
    contest_bridge = min(support, contra_excess)·engagement·0.08
Unenriched SIMILAR_TO: k_ij = similarity × 0.15 (connectivity fallback).
All transition logits live on [0, 1] for commensurate softmax scales.

Seeds = {task, parent, terminal children},
seed weights = goal_alignment(emb, goal)² + 0.01.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs]

from lethe.config.config import ContextConfig  # noqa: TCH001
from lethe.embed.smooth import directional_strength as _directional_strength
from lethe.embed.smooth import simplex_purity
from lethe.embed.static_ops import cosine_similarity, goal_alignment, normalize_cosine
from lethe.graph.schema import (
    NLI_SCORING_THRESHOLD,
    CandidateNode,
    Edge,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
    TaskNode,
    deberta_contra_baseline,
)

log = logging.getLogger(__name__)

_UNEMBEDDED_SIM: float = 0.5
"""Neutral similarity for transitions involving unembedded nodes.

When embeddings are missing, PPR transitions receive uniform probability
rather than edge-type heuristics. Content relevance decisions come from
embeddings alone — structural topology only determines reachability.
"""

_PRODUCED_SIM_BASE: float = 0.55
"""Structural bias for PRODUCED (task→evidence) edges.

Task descriptions and evidence chunks operate at different granularity,
so raw cosine(task_emb, chunk_emb) is often 0.2–0.4 despite structural
certainty. The smooth blend `base + (1-base) * sim` ensures structural
edges always carry meaningful PPR mass while still differentiating by
embedding relevance — unlike a hard floor which collapses the gradient.
"""

_PPR_PRESSURE_SCALE: float = 0.6
"""Quadratic pressure coefficient for top_k narrowing.
At full pressure, effective top_k = (1 - 0.6) × ppr_top_k = 40%."""

_PPR_MIN_TOP_K: int = 50
"""Minimum PPR candidates regardless of pressure narrowing."""

_INDEP_GATE_CONF_CENTER: float = 0.3
"""Sigmoid center for NLI confidence gating on independence.
Below 0.3, independence carries too little discriminative signal."""

_INDEP_GATE_CONF_TAU: float = 8.0
"""Softmax temperature for independence gate confidence activation.

At low NLI confidence (mostly-neutral), independence carries little
discriminative signal and would penalize low-conf edges below the
cosine fallback. The smooth activation `conf_weight = 1 / (1 + exp(-τ(conf - 0.3)))`
ramps the independence gate in gradually: near-zero at conf=0.1,
half-active at conf=0.3, fully active at conf≥0.5.
"""

_EQUIV_PPR_BOOST: float = 0.25
"""Additive PPR kernel boost from equivalence × confidence.
Bidirectional entailment (paraphrase-level agreement) should create
strong PPR bridges between semantically identical evidence pieces.
Scaled by confidence to prevent low-confidence equivalence from
inflating transitions beyond what cosine similarity justifies."""

_THESIS_POLARITY_WEIGHT: float = 0.12
"""Weight for the thesis polarity cross-term in the PPR NLI kernel.

The polarity term captures the interaction between the thesis-antithesis
axis (support - contradiction) and the engagement axis (1 - independence).
When both support and engagement are high, the polarity amplifies the
kernel above what either would contribute alone. When contradiction
dominates, polarity suppresses the kernel. This second-order effect is
the algebraic signature of genuine thesis-aligned evidence clusters vs
vocabulary-collision noise clusters."""

_SIMPLEX_PURITY_WEIGHT: float = 0.06
"""Weight for the NLI simplex purity signal in the PPR kernel.

Purity measures how far the NLI classification is from the maximum-
entropy uniform distribution (sup=con=indep=equiv=1/4). Higher purity
means the NLI model is more decisive, which amplifies the kernel's
trust in the directional classification. Low purity indicates classifier
uncertainty and attenuates the NLI contribution toward pure cosine.

Mathematical form: purity = 1 - H(p)/log(4) where H is the Shannon
entropy of the 4-simplex-normalized (support, contradiction, independence,
equivalence) and H_max = log(4) for the 4-category uniform prior."""

_POLARITY_EQUIV_WEIGHT_PPR: float = 0.5
"""Equivalence contribution to PPR thesis polarity, consistent with
context scoring. Paraphrase evidence boosts the support axis at 50% weight."""

_CONTEST_BRIDGE_WEIGHT: float = 0.08
"""Weight for contested-evidence bridge bonus in the PPR kernel.

When both support AND excess contradiction are present, the edge
represents genuine dialectic tension. The bridge bonus ensures PPR
mass flows through contested pairs so both sides reach context."""

_PPR_COLD_START_SEEDS: int = 20
"""Number of evidence nodes to add as secondary seeds when the task
seed is isolated (no structural or similarity edges). This occurs
in iteration 1 of multi-session runs where old tasks were deleted
but evidence persists. Without cold-start expansion, PPR degenerates
to uniform random selection (observed: 0/19761 nodes reachable).
The top-20 by goal alignment provides a diverse entry point into
the existing evidence graph."""

_UNENRICHED_SIMILAR_DISCOUNT: float = 0.15
"""Discount factor for SIMILAR_TO edges without NLI enrichment.

Cross-session evidence loses structural edges (PRODUCED) when tasks
are reset, leaving SIMILAR_TO as the only reachability path. Without
this fallback, unenriched edges are completely skipped in PPR,
making prior-session evidence invisible (observed: 49% of nodes
unreachable in multi-session runs).

The discount is deliberately low (15% of raw cosine) to:
- Maintain graph connectivity for evidence discovery
- Prevent unenriched noise from dominating PPR flow
- Degrade gracefully to full NLI kernel weight once enriched
"""


def expand(
    task: TaskNode,
    all_nodes: dict[NodeId, NodeType],
    adjacency: dict[NodeId, tuple[NodeId, ...]],
    goal_emb: np.ndarray,
    ctx_cfg: ContextConfig,
    edges: tuple[Edge, ...] = (),
    budget_pressure: float = 0.0,
) -> tuple[CandidateNode, ...]:
    """Expand context from weighted multi-seed set using PPR.

    Structural transitions: softmax(tau * normalize_cosine(cos(emb_i, emb_j))).
    SIMILAR_TO transitions: softmax(tau * NLI_kernel) where the
    NLI kernel degrades to stored similarity when confidence=0.
    Seeds: current task + parent + terminal children (via SUBTASK_OF).
    Each seed weighted by goal_alignment(emb, goal)².

    budget_pressure modulates effective top_k: at p=0 uses full top_k,
    at p=1 narrows to 40% of top_k. This smoothly focuses context as
    the session converges — fewer candidates means the knapsack packs
    deeper (more VERBATIM content per node) rather than broader.
    """
    pressure_scale = 1.0 - _PPR_PRESSURE_SCALE * budget_pressure * budget_pressure
    top_k = max(_PPR_MIN_TOP_K, int(ctx_cfg.ppr_top_k * pressure_scale))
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

    seeds_isolated = all(idx_map[sid] not in weighted_adj for sid in seed_ids if sid in idx_map)
    if seeds_isolated and goal_emb.shape[0] > 0:
        ev_gas: list[tuple[float, NodeId]] = []
        for nid in node_list:
            nd = all_nodes[nid]
            if (
                isinstance(nd, EvidenceNode)
                and nd.has_embedding
                and nd.embedding.shape[0] == goal_emb.shape[0]
            ):
                ga = goal_alignment(nd.embedding, goal_emb)
                ev_gas.append((ga, nid))
        if ev_gas:
            ev_gas.sort(reverse=True)
            n_cold_seeds = min(_PPR_COLD_START_SEEDS, len(ev_gas))
            for _ga_val, nid in ev_gas[:n_cold_seeds]:
                if nid not in seed_ids:
                    seed_ids.append(nid)
            log.info(
                "PPR_COLD_START: task seed isolated, expanded seeds by top-%d "
                "evidence nodes (GA range [%.3f, %.3f])",
                n_cold_seeds,
                ev_gas[n_cold_seeds - 1][0],
                ev_gas[0][0],
            )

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

    # Build CSR transition matrix: M[j, i] = w_ij so M @ scores scatters mass.
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    dangling_mask = np.ones(n, dtype=bool)
    for i, neighbors in weighted_adj.items():
        dangling_mask[i] = False
        for j, w in neighbors:
            rows.append(j)
            cols.append(i)
            vals.append(w)
    M = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    scores = seed_weights.copy()
    iters_run = max_iter
    last_residual = float("inf")
    teleport = (1.0 - damping) * seed_weights
    for it in range(max_iter):
        dangling_mass = damping * float(scores[dangling_mask].sum())
        new_scores = teleport + damping * M.dot(scores)
        if dangling_mass > 1e-12:
            new_scores += dangling_mass * seed_weights

        last_residual = float(np.sum(np.abs(new_scores - scores)))
        scores = new_scores
        if not np.all(np.isfinite(scores)):
            n_nan = int(np.sum(~np.isfinite(scores)))
            log.error(
                "PPR_NAN: %d/%d scores non-finite at iter %d — "
                "replacing with uniform (check edge properties for NaN)",
                n_nan,
                n,
                it,
            )
            scores = seed_weights.copy()
            iters_run = it + 1
            break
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
    seed_indices = frozenset(idx_map[nid] for nid in seed_ids)
    top_set = set(ranked[:top_k].tolist())
    top_set.update(seed_indices)
    final_indices = np.array(sorted(top_set, key=lambda i: -scores[i]))  # pyright: ignore[reportUnknownLambdaType]
    if len(final_indices) > top_k:
        log.debug(
            "PPR_SEED_EXPAND: seeds pushed candidates %d→%d (top_k=%d)",
            top_k,
            len(final_indices),
            top_k,
        )

    n_seeds = int(np.sum(seed_weights > 1e-8))
    n_with_emb = sum(1 for nid in node_list if all_nodes[nid].has_embedding)
    top5_scores = [float(scores[ranked[i]]) for i in range(min(5, n))]

    uniform_score = 1.0 / n
    n_reachable = int(np.sum(scores > uniform_score * 0.1))
    n_ev_total = sum(1 for nid in node_list if isinstance(all_nodes[nid], EvidenceNode))
    n_ev_reachable = sum(
        1
        for i, nid in enumerate(node_list)
        if isinstance(all_nodes[nid], EvidenceNode) and scores[i] > uniform_score * 0.1
    )
    if n_ev_total >= 10 and n_ev_reachable < n_ev_total * 0.3:
        log.warning(
            "PPR_FRAGMENTED: only %d/%d evidence nodes reachable (>0.1×uniform) — "
            "graph is disconnected, injecting GA-weighted fallback scores",
            n_ev_reachable,
            n_ev_total,
        )
        if n_ev_reachable < max(10, n_ev_total * 0.05) and goal_emb.shape[0] > 0:
            ga_fallback = np.zeros(n)
            for i, nid in enumerate(node_list):
                nd = all_nodes[nid]
                if (
                    isinstance(nd, EvidenceNode)
                    and nd.has_embedding
                    and nd.embedding.shape[0] == goal_emb.shape[0]
                ):
                    ga_fallback[i] = goal_alignment(nd.embedding, goal_emb)
            ga_mass = float(ga_fallback.sum())
            if ga_mass > 1e-8:
                ga_fallback /= ga_mass
                alpha = 0.5 if n_ev_reachable == 0 else 0.3
                scores = (1.0 - alpha) * scores + alpha * ga_fallback
                ranked = np.argsort(-scores)
                top_set = set(ranked[:top_k].tolist())
                top_set.update(seed_indices)
                final_indices = np.array(sorted(top_set, key=lambda i: -scores[i]))  # pyright: ignore[reportUnknownLambdaType]
                n_ev_reachable_post = sum(
                    1
                    for i, nid in enumerate(node_list)
                    if isinstance(all_nodes[nid], EvidenceNode) and scores[i] > uniform_score * 0.1
                )
                log.info(
                    "PPR_GA_FALLBACK: alpha=%.2f evidence_reachable %d→%d/%d",
                    alpha,
                    n_ev_reachable,
                    n_ev_reachable_post,
                    n_ev_total,
                )

    log.debug(
        "PPR: iters=%d nodes=%d(emb=%d) edges=%d seeds=%d reachable=%d/%d(ev=%d/%d) top5=%s",
        iters_run,
        n,
        n_with_emb,
        n_edges_adj,
        n_seeds,
        n_reachable,
        n,
        n_ev_reachable,
        n_ev_total,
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
    SIMILAR_TO edges: k_ij = (c·h + (1-c)·sim·(1-contra)) · gate
      where h = support·(1-contra) and gate = (1 - σ(conf)·indep).
      σ(conf) is a smooth sigmoid ramp around conf=0.3, preventing
      low-conf neutral NLI from suppressing bridges more aggressively
      than absent NLI.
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
            is_provenance = isinstance(node_i, TaskNode) != isinstance(node_j, TaskNode)
            if is_provenance:
                sim = _PRODUCED_SIM_BASE + (1.0 - _PRODUCED_SIM_BASE) * sim
            neighbors_i = raw.setdefault(i, {})
            neighbors_i[j] = max(neighbors_i.get(j, 0.0), sim)

    n_gate_active = 0
    n_gate_bypassed = 0
    n_unenriched_included = 0
    kernel_values: list[float] = []

    for edge in edges:
        if edge.etype != EdgeType.SIMILAR_TO:
            continue
        ei = idx_map.get(edge.src)
        ej = idx_map.get(edge.tgt)
        if ei is None or ej is None:
            continue

        if edge.props.confidence < NLI_SCORING_THRESHOLD:
            sim = edge.props.similarity * _UNENRICHED_SIMILAR_DISCOUNT
            if sim > 0.01:
                n_unenriched_included += 1
                neighbors_i = raw.setdefault(ei, {})
                neighbors_i[ej] = max(neighbors_i.get(ej, 0.0), sim)
                neighbors_j = raw.setdefault(ej, {})
                neighbors_j[ei] = max(neighbors_j.get(ei, 0.0), sim)
            continue

        p = edge.props
        contra_excess = max(0.0, p.contradiction - deberta_contra_baseline(p.confidence))
        contra_pen = 1.0 - contra_excess
        h = p.support * contra_pen
        conf_weight = 1.0 / (
            1.0 + math.exp(-_INDEP_GATE_CONF_TAU * (p.confidence - _INDEP_GATE_CONF_CENTER))
        )
        indep_gate = 1.0 - conf_weight * p.independence
        if conf_weight > 0.5:
            n_gate_active += 1
        else:
            n_gate_bypassed += 1

        equiv_boost = p.equivalence * p.confidence * _EQUIV_PPR_BOOST

        direction = _directional_strength(
            p.support + p.equivalence * _POLARITY_EQUIV_WEIGHT_PPR,
            contra_excess,
            p.independence,
        )
        thesis_polarity = direction * _THESIS_POLARITY_WEIGHT

        purity = simplex_purity(p.support, contra_excess, p.independence, p.equivalence)
        purity_bonus = purity * p.confidence * _SIMPLEX_PURITY_WEIGHT

        contest = min(p.support, contra_excess)
        engagement = 1.0 - p.independence
        contest_bridge = contest * engagement * _CONTEST_BRIDGE_WEIGHT

        raw_k = (
            (p.confidence * h + (1.0 - p.confidence) * p.similarity * contra_pen) * indep_gate
            + equiv_boost
            + thesis_polarity
            + purity_bonus
            + contest_bridge
        )
        sim = max(0.0, min(1.0, raw_k))
        kernel_values.append(sim)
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

    n_structural = sum(len(adjacency.get(nid, ())) for nid in node_list if idx_map.get(nid) in raw)
    n_similar = sum(1 for e in edges if e.etype == EdgeType.SIMILAR_TO)
    n_isolated = sum(1 for i in range(len(node_list)) if i not in result)
    all_weights = [w for neighbors in result.values() for _, w in neighbors]
    if all_weights:
        w_arr = np.array(all_weights)
        log.debug(
            "PPR_EDGE_MIX: structural=%d similar=%d nodes_with_nbrs=%d/%d "
            "isolated=%d weights=[min=%.4f mean=%.4f max=%.4f std=%.4f]",
            n_structural,
            n_similar,
            len(result),
            len(node_list),
            n_isolated,
            float(w_arr.min()),
            float(w_arr.mean()),
            float(w_arr.max()),
            float(w_arr.std()),
        )
    else:
        log.debug(
            "PPR_EDGE_MIX: structural=%d similar=%d — no weighted transitions (all isolated)",
            n_structural,
            n_similar,
        )
    if kernel_values:
        k_arr = np.array(kernel_values)
        log.debug(
            "PPR_NLI_KERNEL: edges=%d gate_active=%d gate_bypassed=%d "
            "unenriched_fallback=%d "
            "kernel=[min=%.4f mean=%.4f max=%.4f] "
            "weak(<0.1)=%d mid(0.1-0.5)=%d strong(>0.5)=%d",
            len(kernel_values),
            n_gate_active,
            n_gate_bypassed,
            n_unenriched_included,
            float(k_arr.min()),
            float(k_arr.mean()),
            float(k_arr.max()),
            int(np.sum(k_arr < 0.1)),
            int(np.sum((k_arr >= 0.1) & (k_arr <= 0.5))),
            int(np.sum(k_arr > 0.5)),
        )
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
    ga = goal_alignment(node.embedding, goal_emb)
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

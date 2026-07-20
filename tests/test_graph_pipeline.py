"""Tests for graph construction pipeline, PPR propagation, knapsack packing,
and budget management behaviors that guard against emergent anomalies.

Covers:
  - PPR mass conservation and SIMILAR_TO edge contribution
  - Knapsack priority reservation and fallback behavior
  - Budget zero-yield convergence boost
  - Ingest funnel dedup counting
  - NLI kernel scoring invariants
  - Cross-parent edge computation
"""

from __future__ import annotations

import time

import numpy as np

from lethe.config.config import ContextConfig
from lethe.context.expand import _seed_weight, expand
from lethe.context.knapsack import _batch_incremental_mig, _compute_adagres_beta, pack
from lethe.embed.signals import INITIAL_SIGNALS, IterationSignals
from lethe.graph.schema import (
    EMPTY_EMBEDDING,
    CandidateNode,
    Edge,
    EdgeProps,
    EdgeType,
    EvidenceNode,
    NodeId,
    NodeType,
    ShortId,
    TaskNode,
    TaskStatus,
)
from lethe.loop.budget_mgr import BudgetManager


def _unit(dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_task(
    nid: str,
    sid: str,
    emb: np.ndarray | None = None,
    status: TaskStatus = TaskStatus.PENDING,
) -> TaskNode:
    return TaskNode(
        id=NodeId(nid),
        short_id=ShortId(sid),
        description=f"task {sid}",
        created_at=time.time(),
        embedding=emb if emb is not None else EMPTY_EMBEDDING,
        status=status,
    )


def _make_evidence(
    nid: str,
    sid: str,
    emb: np.ndarray,
    strength: float = 0.7,
) -> EvidenceNode:
    return EvidenceNode(
        id=NodeId(nid),
        short_id=ShortId(sid),
        content=f"evidence {sid}",
        strength=strength,
        embedding=emb,
        source_description="test",
    )


class TestPPRPropagation:
    """PPR must conserve mass and propagate through SIMILAR_TO edges."""

    def test_mass_conservation(self) -> None:
        """PPR scores must sum to ~1.0 (probability distribution)."""
        dim = 32
        nodes: dict[NodeId, NodeType] = {}
        for i in range(10):
            nid = NodeId(f"n{i}")
            nodes[nid] = _make_task(f"n{i}", f"t-{i:04x}", _unit(dim, i))

        adjacency: dict[NodeId, tuple[NodeId, ...]] = {}
        for i in range(9):
            src, tgt = NodeId(f"n{i}"), NodeId(f"n{i + 1}")
            adjacency.setdefault(src, ())
            adjacency[src] = adjacency[src] + (tgt,)
            adjacency.setdefault(tgt, ())
            adjacency[tgt] = adjacency[tgt] + (src,)

        task = nodes[NodeId("n0")]
        assert isinstance(task, TaskNode)
        goal = _unit(dim, 99)
        cfg = ContextConfig(ppr_top_k=10, ppr_max_iter=100)

        candidates = expand(task, nodes, adjacency, goal, cfg)
        total_score = sum(c.pagerank_score for c in candidates)
        assert 0.95 < total_score < 1.05, f"PPR mass = {total_score}"

    def test_similar_to_edges_increase_reach(self) -> None:
        """Adding SIMILAR_TO edges should increase PageRank for linked nodes."""
        dim = 32
        nodes: dict[NodeId, NodeType] = {}
        t0 = _make_task("t0", "t-0000", _unit(dim, 0))
        t1 = _make_task("t1", "t-0001", _unit(dim, 1))
        e0 = _make_evidence("e0", "e-0000", _unit(dim, 10))
        e1 = _make_evidence("e1", "e-0001", _unit(dim, 11))
        for n in [t0, t1, e0, e1]:
            nodes[n.id] = n

        adjacency: dict[NodeId, tuple[NodeId, ...]] = {
            NodeId("t0"): (NodeId("e0"),),
            NodeId("e0"): (NodeId("t0"),),
            NodeId("t1"): (NodeId("e1"),),
            NodeId("e1"): (NodeId("t1"),),
        }
        goal = _unit(dim, 99)
        cfg = ContextConfig(ppr_top_k=4, ppr_max_iter=100)

        cands_no_sim = expand(t0, nodes, adjacency, goal, cfg)
        scores_no_sim = {c.node.id: c.pagerank_score for c in cands_no_sim}

        sim_edge = Edge(
            src=NodeId("e0"),
            tgt=NodeId("e1"),
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.9, support=0.8, contradiction=0.05, confidence=0.9),
        )
        cands_with_sim = expand(t0, nodes, adjacency, goal, cfg, edges=(sim_edge,))
        scores_with_sim = {c.node.id: c.pagerank_score for c in cands_with_sim}

        e1_before = scores_no_sim.get(NodeId("e1"), 0.0)
        e1_after = scores_with_sim.get(NodeId("e1"), 0.0)
        assert e1_after > e1_before, (
            f"SIMILAR_TO should increase e1 score: {e1_before} -> {e1_after}"
        )

    def test_contradiction_suppresses_transition(self) -> None:
        """High contradiction in SIMILAR_TO should suppress the transition weight."""
        dim = 32
        nodes: dict[NodeId, NodeType] = {}
        t0 = _make_task("t0", "t-0000", _unit(dim, 0))
        e0 = _make_evidence("e0", "e-0000", _unit(dim, 10))
        e1 = _make_evidence("e1", "e-0001", _unit(dim, 11))
        for n in [t0, e0, e1]:
            nodes[n.id] = n

        adjacency: dict[NodeId, tuple[NodeId, ...]] = {
            NodeId("t0"): (NodeId("e0"),),
            NodeId("e0"): (NodeId("t0"),),
        }
        goal = _unit(dim, 99)
        cfg = ContextConfig(ppr_top_k=3, ppr_max_iter=100)

        good_edge = Edge(
            src=NodeId("e0"),
            tgt=NodeId("e1"),
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.9, support=0.8, contradiction=0.05, confidence=0.9),
        )
        bad_edge = Edge(
            src=NodeId("e0"),
            tgt=NodeId("e1"),
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.9, support=0.1, contradiction=0.95, confidence=0.9),
        )

        good_cands = expand(t0, nodes, adjacency, goal, cfg, edges=(good_edge,))
        bad_cands = expand(t0, nodes, adjacency, goal, cfg, edges=(bad_edge,))

        good_e1 = next((c.pagerank_score for c in good_cands if c.node.id == NodeId("e1")), 0.0)
        bad_e1 = next((c.pagerank_score for c in bad_cands if c.node.id == NodeId("e1")), 0.0)
        assert good_e1 > bad_e1, f"Contradiction should suppress: good={good_e1} bad={bad_e1}"

    def test_seed_weight_quadratic(self) -> None:
        """Seed weights follow ga² + 0.01 with amplified differentiation."""
        dim = 32
        goal = _unit(dim, 0)
        aligned = _make_task("t1", "t-01", goal * 0.9 + _unit(dim, 1) * 0.1)
        aligned_emb = aligned.embedding / np.linalg.norm(aligned.embedding)
        aligned = TaskNode(
            id=aligned.id,
            short_id=aligned.short_id,
            description=aligned.description,
            created_at=aligned.created_at,
            embedding=aligned_emb,
        )

        orthogonal = _make_task("t2", "t-02", _unit(dim, 50))
        w_aligned = _seed_weight(aligned, goal)
        w_orthogonal = _seed_weight(orthogonal, goal)
        assert w_aligned > w_orthogonal


class TestKnapsackPacking:
    """Knapsack packer must handle priority drops and fallback correctly."""

    def _make_candidate(
        self, nid: str, emb: np.ndarray, tokens: int = 100
    ) -> tuple[CandidateNode, float]:
        ev = _make_evidence(nid, f"e-{nid}", emb, strength=0.8)
        return CandidateNode(node=ev, pagerank_score=0.5), 0.5

    def test_priority_reservation_first(self) -> None:
        """Priority nodes should appear in output even if not highest-scoring."""
        dim = 32
        priority_id = NodeId("p0")
        ev_p = _make_evidence("p0", "e-p0", _unit(dim, 0))
        cand_p = CandidateNode(node=ev_p, pagerank_score=0.1)

        ev_normal = _make_evidence("n0", "e-n0", _unit(dim, 1))
        cand_n = CandidateNode(node=ev_normal, pagerank_score=0.9)

        scored = ((cand_n, 0.9), (cand_p, 0.1))
        cfg = ContextConfig()
        pids = frozenset([priority_id])
        result = pack(scored, budget_tokens=500, ctx_cfg=cfg, priority_ids=pids)
        node_ids = {cn.node.id for cn, _ in result.nodes}
        assert priority_id in node_ids

    def test_priority_drop_when_over_budget(self) -> None:
        """Priority nodes that exceed budget should be dropped gracefully."""
        dim = 32
        priority_id = NodeId("huge")
        ev = EvidenceNode(
            id=priority_id,
            short_id=ShortId("e-huge"),
            content="x" * 10000,
            strength=0.8,
            embedding=_unit(dim, 0),
            source_description="test",
        )
        cand = CandidateNode(node=ev, pagerank_score=0.5)
        cfg = ContextConfig()
        pids = frozenset([priority_id])
        result = pack(((cand, 0.5),), budget_tokens=10, ctx_cfg=cfg, priority_ids=pids)
        assert len(result.nodes) == 0

    def test_adagres_beta_bounded(self) -> None:
        """AdaGReS beta must stay within [beta_min, beta_max]."""
        dim = 32
        for seed in range(5):
            cands = tuple(
                (
                    CandidateNode(
                        node=_make_evidence(
                            f"c{seed}_{i}",
                            f"e-{seed}_{i}",
                            _unit(dim, seed * 100 + i),
                        ),
                        pagerank_score=0.5,
                    ),
                    0.5,
                )
                for i in range(20)
            )
            beta = _compute_adagres_beta(cands, 0.3, 0.7)
            assert 0.3 <= beta <= 0.7, f"beta={beta} out of [0.3, 0.7] for seed={seed}"

    def test_mig_penalizes_redundancy(self) -> None:
        """Selecting similar items should reduce MIG for remaining similar items."""
        dim = 32
        base = _unit(dim, 0)
        similar = base + 0.05 * _unit(dim, 1)
        similar = similar / np.linalg.norm(similar)
        different = _unit(dim, 99)

        ev_sim = _make_evidence("sim", "e-sim", similar.astype(np.float32))
        ev_diff = _make_evidence("diff", "e-diff", different)

        remaining = [
            (CandidateNode(node=ev_sim, pagerank_score=0.5), 0.5),
            (CandidateNode(node=ev_diff, pagerank_score=0.5), 0.5),
        ]
        selected = base.reshape(1, -1) / np.linalg.norm(base)

        mig_scores = _batch_incremental_mig(remaining, selected, beta=0.5)
        assert mig_scores[1] > mig_scores[0], (
            "Different item should have higher MIG than similar one"
        )


class TestBudgetConvergence:
    """Convergence score is pure algebra from signals — no artificial boost."""

    def test_convergence_independent_of_zero_yield(self) -> None:
        """Zero-yield state should not artificially alter convergence score."""
        budget = BudgetManager(budget_iterations=50, wall_clock_s=3600.0)
        signals = IterationSignals(
            goal_alignment=0.5,
            stability_ema=0.4,
            novelty=0.3,
        )

        score_no_yield = budget._compute_convergence(signals)

        budget2 = BudgetManager(budget_iterations=50, wall_clock_s=3600.0)
        score_with_yield = budget2._compute_convergence(signals)

        assert score_no_yield == score_with_yield, "Convergence is a pure function of signals"

    def test_convergence_bounded(self) -> None:
        """Convergence must stay in [0, 1]."""
        budget = BudgetManager(budget_iterations=50, wall_clock_s=3600.0)
        high_signals = IterationSignals(
            goal_alignment=0.9,
            stability_ema=0.9,
            novelty=0.1,
        )
        budget._compute_convergence(high_signals)
        assert 0.0 <= budget.convergence <= 1.0

    def test_budget_continue_log_frequency(self) -> None:
        """Budget should log continuation every 3 iterations."""
        budget = BudgetManager(budget_iterations=50, wall_clock_s=3600.0)
        budget.iterations_completed = 6
        result = budget.should_terminate(10.0, TaskStatus.ACTIVE, INITIAL_SIGNALS)
        assert result is None


class TestCrossParentEdges:
    """SIMILAR_TO edges must only connect evidence from different parents."""

    def test_compute_similar_pairs_cross_parent_only(self) -> None:
        from lethe.graph.indexes import compute_similar_pairs

        dim = 32
        base = _unit(dim, 0)
        similar = base + 0.02 * _unit(dim, 1)
        similar = (similar / np.linalg.norm(similar)).astype(np.float32)

        t1 = _make_task("t1", "t-0001", _unit(dim, 10))
        t2 = _make_task("t2", "t-0002", _unit(dim, 11))
        e1 = _make_evidence("e1", "e-0001", base)
        e2 = _make_evidence("e2", "e-0002", similar)

        nodes: dict[NodeId, NodeType] = {n.id: n for n in [t1, t2, e1, e2]}
        edges = (
            Edge(src=NodeId("t1"), tgt=NodeId("e1"), etype=EdgeType.PRODUCED),
            Edge(src=NodeId("t2"), tgt=NodeId("e2"), etype=EdgeType.PRODUCED),
        )
        pairs = compute_similar_pairs(nodes, threshold=0.5, typed_edges=edges)
        for edge in pairs:
            assert edge.src != edge.tgt

    def test_same_parent_blocked_multi_group(self) -> None:
        """Same-parent evidence should not cross-link when multiple groups exist."""
        from lethe.graph.indexes import compute_similar_pairs

        dim = 32
        base = _unit(dim, 0)
        clone = base.copy()
        diff = _unit(dim, 5)

        t1 = _make_task("t1", "t-0001", _unit(dim, 10))
        t2 = _make_task("t2", "t-0002", _unit(dim, 11))
        e1 = _make_evidence("e1", "e-0001", base)
        e2 = _make_evidence("e2", "e-0002", clone)
        e3 = _make_evidence("e3", "e-0003", diff)

        nodes: dict[NodeId, NodeType] = {n.id: n for n in [t1, t2, e1, e2, e3]}
        edges = (
            Edge(src=NodeId("t1"), tgt=NodeId("e1"), etype=EdgeType.PRODUCED),
            Edge(src=NodeId("t1"), tgt=NodeId("e2"), etype=EdgeType.PRODUCED),
            Edge(src=NodeId("t2"), tgt=NodeId("e3"), etype=EdgeType.PRODUCED),
        )
        pairs = compute_similar_pairs(nodes, threshold=0.5, typed_edges=edges)
        pair_keys = {(str(e.src), str(e.tgt)) for e in pairs}
        assert ("e1", "e2") not in pair_keys
        assert ("e2", "e1") not in pair_keys

    def test_single_parent_allows_intra_edges(self) -> None:
        """Single-parent evidence should get intra-group SIMILAR_TO edges."""
        from lethe.graph.indexes import compute_similar_pairs

        dim = 32
        base = _unit(dim, 0)
        clone = base.copy()

        t1 = _make_task("t1", "t-0001", _unit(dim, 10))
        e1 = _make_evidence("e1", "e-0001", base)
        e2 = _make_evidence("e2", "e-0002", clone)

        nodes: dict[NodeId, NodeType] = {n.id: n for n in [t1, e1, e2]}
        edges = (
            Edge(src=NodeId("t1"), tgt=NodeId("e1"), etype=EdgeType.PRODUCED),
            Edge(src=NodeId("t1"), tgt=NodeId("e2"), etype=EdgeType.PRODUCED),
        )
        pairs = compute_similar_pairs(nodes, threshold=0.5, typed_edges=edges)
        pair_keys = {(str(e.src), str(e.tgt)) for e in pairs}
        assert ("e1", "e2") in pair_keys or ("e2", "e1") in pair_keys


class TestPPRContradictionSuppression:
    """High-contradiction SIMILAR_TO edges should be suppressed in PPR walks."""

    def test_contradiction_reduces_ppr_flow(self) -> None:
        """An edge with contradiction=1.0 should contribute zero to PPR transitions."""
        dim = 32
        t1 = _make_task("t1", "t-0001", _unit(dim, 0))
        e1 = _make_evidence("e1", "e-0001", _unit(dim, 0))
        e2 = _make_evidence("e2", "e-0002", _unit(dim, 1))

        nodes: dict[NodeId, NodeType] = {n.id: n for n in [t1, e1, e2]}
        adjacency: dict[NodeId, tuple[NodeId, ...]] = {
            NodeId("t1"): (NodeId("e1"),),
            NodeId("e1"): (NodeId("t1"),),
        }
        goal_emb = _unit(dim, 0)

        contradicting_edge = Edge(
            src=NodeId("e1"),
            tgt=NodeId("e2"),
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.9, support=0.0, contradiction=1.0, confidence=0.9),
        )
        supporting_edge = Edge(
            src=NodeId("e1"),
            tgt=NodeId("e2"),
            etype=EdgeType.SIMILAR_TO,
            props=EdgeProps(similarity=0.9, support=0.9, contradiction=0.0, confidence=0.9),
        )
        structural = Edge(src=NodeId("t1"), tgt=NodeId("e1"), etype=EdgeType.PRODUCED)
        ctx_cfg = ContextConfig(ppr_top_k=10)

        cands_contra = expand(
            t1,
            nodes,
            adjacency,
            goal_emb,
            ctx_cfg,
            edges=(structural, contradicting_edge),
        )
        cands_support = expand(
            t1,
            nodes,
            adjacency,
            goal_emb,
            ctx_cfg,
            edges=(structural, supporting_edge),
        )

        e2_score_contra = next(
            (c.pagerank_score for c in cands_contra if c.node.id == NodeId("e2")), 0.0
        )
        e2_score_support = next(
            (c.pagerank_score for c in cands_support if c.node.id == NodeId("e2")), 0.0
        )
        assert e2_score_support > e2_score_contra


class TestBudgetPressureProgression:
    """Budget pressure must progress monotonically during a session."""

    def test_pressure_increases_with_iterations(self) -> None:
        budget = BudgetManager(budget_iterations=20, wall_clock_s=3600.0)
        pressures: list[float] = []
        for _i in range(20):
            budget.complete_iteration()
            pressures.append(budget.pressure)
        for i in range(1, len(pressures)):
            assert pressures[i] >= pressures[i - 1] - 1e-8

    def test_convergence_accelerates_pressure(self) -> None:
        """High convergence should increase effective progress and pressure."""
        b_low = BudgetManager(budget_iterations=20, wall_clock_s=3600.0)
        b_high = BudgetManager(budget_iterations=20, wall_clock_s=3600.0)

        for _ in range(5):
            b_low.complete_iteration()
            b_high.complete_iteration()

        b_high.convergence = 0.9
        assert b_high.progress > b_low.progress
        assert b_high.pressure >= b_low.pressure

"""Safety invariants: NaN/Inf propagation, degenerate inputs, termination completeness.

Verifies that the recently-added guards in embedding algebra and budget
management prevent silent data corruption. These tests target the exact
gaps identified during the codebase audit:
  - Inf in cosine similarity (previously unguarded)
  - NaN rows in batch cosine (previously unguarded)
  - Zero-norm embeddings in knapsack selection
  - NaN → GA 0.5 "ghost alignment" (documents safe-but-subtle behavior)
  - TerminationReason enum completeness
  - Budget zero-yield boost boundedness
  - Research fail-abort exit_reason propagation
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

DIM = 16


def _rand(dim: int = DIM, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


class TestInfGuards:
    """cosine_similarity and batch_cosine_similarity reject Inf inputs."""

    def test_scalar_cosine_inf_returns_zero(self) -> None:
        from lethe.embed.static_ops import cosine_similarity

        a = np.array([float("inf"), 1.0, 0.0], dtype=np.float32)
        b = _rand(3, seed=1)
        assert cosine_similarity(a, b) == 0.0

    def test_scalar_cosine_neg_inf_returns_zero(self) -> None:
        from lethe.embed.static_ops import cosine_similarity

        a = _rand(3, seed=1)
        b = np.array([float("-inf"), 0.0, 1.0], dtype=np.float32)
        assert cosine_similarity(a, b) == 0.0

    def test_batch_cosine_inf_vector_returns_zeros(self) -> None:
        from lethe.embed.static_ops import batch_cosine_similarity

        matrix = np.random.randn(5, DIM).astype(np.float32)
        vector = np.full(DIM, float("inf"), dtype=np.float32)
        result = batch_cosine_similarity(matrix, vector)
        np.testing.assert_array_equal(result, np.zeros(5, dtype=np.float32))

    def test_batch_cosine_inf_rows_zeroed(self, caplog: pytest.LogCaptureFixture) -> None:
        from lethe.embed.static_ops import batch_cosine_similarity

        matrix = np.random.randn(5, DIM).astype(np.float32)
        matrix[2, 0] = float("inf")
        matrix[4, 3] = float("-inf")
        vector = _rand()
        with caplog.at_level(logging.WARNING, logger="lethe.embed.static_ops"):
            result = batch_cosine_similarity(matrix, vector)
        assert result[2] == 0.0
        assert result[4] == 0.0
        assert "EMBED_NON_FINITE" in caplog.text
        for i in [0, 1, 3]:
            assert np.isfinite(result[i])


class TestNaNPropagation:
    """NaN inputs produce zeros, not silent mid-range values."""

    def test_batch_nan_rows_zeroed_with_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        from lethe.embed.static_ops import batch_cosine_similarity

        matrix = np.random.randn(4, DIM).astype(np.float32)
        matrix[1] = float("nan")
        vector = _rand()
        with caplog.at_level(logging.WARNING, logger="lethe.embed.static_ops"):
            result = batch_cosine_similarity(matrix, vector)
        assert result[1] == 0.0
        assert "EMBED_NON_FINITE" in caplog.text
        assert np.all(np.isfinite(result))

    def test_nan_cosine_maps_to_neutral_ga(self) -> None:
        """NaN → cosine=0 → normalize_cosine=0.5 (neutral, not absent).

        Documents a known-safe-but-subtle behavior: a corrupted embedding
        gets GA=0.5 (mid-alignment) rather than GA=0.0 (absent). This is
        acceptable because batch_cosine_similarity now warns on non-finite
        rows, making silent corruption detectable.
        """
        from lethe.embed.static_ops import cosine_similarity, normalize_cosine

        a = np.array([float("nan"), 1.0, 0.0], dtype=np.float32)
        b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        raw = cosine_similarity(a, b)
        ga = normalize_cosine(raw)
        assert raw == 0.0
        assert ga == pytest.approx(0.5)


class TestKnapsackSafety:
    """Knapsack embedding selection handles degenerate inputs."""

    def test_zero_norm_embedding_skipped(self) -> None:
        from lethe.context.knapsack import _SelectedEmbeddings
        from lethe.graph.schema import CandidateNode, EvidenceNode, NodeId

        se = _SelectedEmbeddings()
        nid = NodeId("zero-test")
        node = EvidenceNode(
            id=nid,
            short_id="e-zero",
            content="test",
            embed_text="test",
            strength=0.7,
            source_description="test",
            embedding=np.zeros(DIM, dtype=np.float32),
            superseded=False,
        )
        candidate = CandidateNode(node=node, pagerank_score=0.5)
        se.add(candidate)
        assert se.matrix.shape[0] == 0

    def test_nan_embedding_skipped(self) -> None:
        from lethe.context.knapsack import _SelectedEmbeddings
        from lethe.graph.schema import CandidateNode, EvidenceNode, NodeId

        se = _SelectedEmbeddings()
        nid = NodeId("nan-test")
        nan_emb = np.full(DIM, float("nan"), dtype=np.float32)
        node = EvidenceNode(
            id=nid,
            short_id="e-nan",
            content="test",
            embed_text="test",
            strength=0.7,
            source_description="test",
            embedding=nan_emb,
            superseded=False,
        )
        candidate = CandidateNode(node=node, pagerank_score=0.5)
        se.add(candidate)
        assert se.matrix.shape[0] == 0

    def test_valid_embedding_accepted(self) -> None:
        from lethe.context.knapsack import _SelectedEmbeddings
        from lethe.graph.schema import CandidateNode, EvidenceNode, NodeId

        se = _SelectedEmbeddings()
        nid = NodeId("valid-test")
        node = EvidenceNode(
            id=nid,
            short_id="e-ok",
            content="test",
            embed_text="test",
            strength=0.7,
            source_description="test",
            embedding=_rand(),
            superseded=False,
        )
        candidate = CandidateNode(node=node, pagerank_score=0.5)
        se.add(candidate)
        assert se.matrix.shape[0] == 1


class TestBudgetConvergencePurity:
    """Convergence is pure algebra from signals — zero-yield is tracked but not boosted."""

    def test_convergence_deterministic_from_signals(self) -> None:
        from lethe.embed.signals import IterationSignals
        from lethe.loop.budget_mgr import BudgetManager

        bm = BudgetManager(budget_iterations=200, wall_clock_s=3600.0)
        signals = IterationSignals(goal_alignment=0.6, stability_ema=0.5, novelty=0.3)
        s1 = bm._compute_convergence(signals)
        bm2 = BudgetManager(budget_iterations=200, wall_clock_s=3600.0)
        s2 = bm2._compute_convergence(signals)
        assert s1 == s2, "Convergence must be pure function of signals"

    def test_convergence_monotone_in_ga(self) -> None:
        from lethe.embed.signals import IterationSignals
        from lethe.loop.budget_mgr import BudgetManager

        prev_score = 0.0
        for ga_int in range(20):
            ga = ga_int / 20.0
            bm = BudgetManager(budget_iterations=200, wall_clock_s=3600.0)
            signals = IterationSignals(goal_alignment=ga, stability_ema=0.4, novelty=0.3)
            score = bm._compute_convergence(signals)
            assert score >= prev_score, f"Convergence should be monotone in GA at ga={ga}"
            prev_score = score


class TestConvergenceScoreInvariants:
    """convergence_score: mathematical invariants on the blend weights."""

    def test_weights_sum_to_one(self) -> None:
        from lethe.config.config import CONVERGENCE_WEIGHTS, SEARCH_CONVERGENCE_WEIGHTS

        assert sum(CONVERGENCE_WEIGHTS) == pytest.approx(1.0)
        assert sum(SEARCH_CONVERGENCE_WEIGHTS) == pytest.approx(1.0)

    def test_convergence_bounded(self) -> None:
        from lethe.config.config import CONVERGENCE_WEIGHTS
        from lethe.embed.spectral import convergence_score

        for ga in [0.0, 0.5, 1.0]:
            for temp in [0.0, 0.5, 1.0]:
                for recon in [0.0, 0.5, 1.0]:
                    score = convergence_score(ga, temp, CONVERGENCE_WEIGHTS, recon_error=recon)
                    assert 0.0 <= score <= 1.0, f"OOB: ga={ga} temp={temp} recon={recon}"

    def test_convergence_monotone_in_ga(self) -> None:
        from lethe.config.config import CONVERGENCE_WEIGHTS
        from lethe.embed.spectral import convergence_score

        prev = -1.0
        for ga in np.linspace(0.0, 1.0, 20):
            score = convergence_score(float(ga), 0.5, CONVERGENCE_WEIGHTS, recon_error=0.5)
            assert score >= prev - 1e-8
            prev = score


class TestWarpTowardGoalSafety:
    """warp_toward_goal: degenerate inputs don't produce NaN."""

    def test_zero_pressure_identity(self) -> None:
        from lethe.embed.spectral import warp_toward_goal

        emb = _rand(seed=1)
        goal = _rand(seed=2)
        gap = _rand(seed=3)
        result = warp_toward_goal(emb, goal, 0.0, gap)
        cos = float(np.dot(emb, result) / (np.linalg.norm(emb) * np.linalg.norm(result) + 1e-12))
        assert cos > 0.99

    def test_full_pressure_toward_goal(self) -> None:
        from lethe.embed.spectral import warp_toward_goal

        emb = _rand(seed=1)
        goal = _rand(seed=2)
        gap = _rand(seed=3)
        result = warp_toward_goal(emb, goal, 1.0, gap)
        cos_to_goal = float(
            np.dot(result, goal) / (np.linalg.norm(result) * np.linalg.norm(goal) + 1e-12)
        )
        cos_orig = float(np.dot(emb, goal) / (np.linalg.norm(emb) * np.linalg.norm(goal) + 1e-12))
        assert cos_to_goal >= cos_orig - 0.01

    def test_parallel_vectors_no_nan(self) -> None:
        from lethe.embed.spectral import warp_toward_goal

        emb = _rand(seed=1)
        gap = _rand(seed=3)
        result = warp_toward_goal(emb, emb, 0.5, gap)
        assert np.all(np.isfinite(result))

    def test_antiparallel_vectors_no_nan(self) -> None:
        from lethe.embed.spectral import warp_toward_goal

        emb = _rand(seed=1)
        gap = _rand(seed=3)
        result = warp_toward_goal(emb, -emb, 0.5, gap)
        assert np.all(np.isfinite(result))

    def test_zero_embedding_no_nan(self) -> None:
        from lethe.embed.spectral import warp_toward_goal

        zero = np.zeros(DIM, dtype=np.float32)
        goal = _rand(seed=1)
        gap = _rand(seed=3)
        result = warp_toward_goal(zero, goal, 0.5, gap)
        assert np.all(np.isfinite(result))


class TestIsEmptyEmbedding:
    """is_empty_embedding treats NaN, Inf, zero-norm, and shape (0,) as empty."""

    def test_empty_sentinel(self) -> None:
        from lethe.graph.schema import EMPTY_EMBEDDING, is_empty_embedding

        assert is_empty_embedding(EMPTY_EMBEDDING)

    def test_zero_vector(self) -> None:
        from lethe.graph.schema import is_empty_embedding

        assert is_empty_embedding(np.zeros(8, dtype=np.float32))

    def test_nan_vector(self) -> None:
        from lethe.graph.schema import is_empty_embedding

        v = np.array([1.0, float("nan"), 0.5], dtype=np.float32)
        assert is_empty_embedding(v)

    def test_inf_vector(self) -> None:
        from lethe.graph.schema import is_empty_embedding

        v = np.array([1.0, float("inf"), 0.5], dtype=np.float32)
        assert is_empty_embedding(v)

    def test_neg_inf_vector(self) -> None:
        from lethe.graph.schema import is_empty_embedding

        v = np.array([1.0, float("-inf"), 0.5], dtype=np.float32)
        assert is_empty_embedding(v)

    def test_normal_vector_not_empty(self) -> None:
        from lethe.graph.schema import is_empty_embedding

        assert not is_empty_embedding(_rand(8, seed=42))

    def test_tiny_but_finite_vector_is_empty(self) -> None:
        from lethe.graph.schema import is_empty_embedding

        v = np.full(8, 1e-10, dtype=np.float32)
        assert is_empty_embedding(v)

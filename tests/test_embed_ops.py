"""Tests for embedding operations — static, temporal, batch, spectral, signal pipeline."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lethe.embed.batch_ops import (
    batch_strengths,
    novelty,
)
from lethe.embed.signals import (
    INITIAL_SIGNALS,
    EMATracker,
    SignalInputs,
    compute_iteration_signals,
)
from lethe.embed.smooth import budget_horizon
from lethe.embed.spectral import (
    compute_evidence_svd,
    convergence_score,
    warp_toward_goal,
)
from lethe.embed.static_ops import cosine_similarity, goal_alignment


def _sphere_log(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Riemannian log map on S^(D-1). Test helper."""
    dot = float(np.clip(np.dot(base, target), -1.0, 1.0))
    theta = math.acos(dot)
    if theta < 1e-8:
        return np.zeros_like(base)
    sin_theta = math.sin(theta)
    if sin_theta < 1e-8:
        return np.zeros_like(base)
    return (theta / sin_theta) * (target - dot * base)


def _unit_vec(dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestVectorOperations:
    """Core embedding ops: alignment, progress, novelty, redundancy, residual, EMA."""

    def test_goal_alignment_anti(self) -> None:
        v = _unit_vec(4)
        assert cosine_similarity(v, -v) == pytest.approx(-1.0, abs=1e-5)
        assert goal_alignment(v, -v) == pytest.approx(0.0, abs=1e-5)

    def test_goal_alignment_parallel(self) -> None:
        v = _unit_vec(4)
        assert goal_alignment(v, v) == pytest.approx(1.0, abs=1e-5)

    def test_goal_alignment_orthogonal(self) -> None:
        a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        assert goal_alignment(a, b) == pytest.approx(0.5, abs=1e-5)

    def test_novelty_spectrum(self) -> None:
        v = _unit_vec(4)
        assert novelty(v, np.empty((0, 4))) == 1.0
        assert novelty(v, v.reshape(1, -1)) < 0.01

        orthogonal = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        assert (
            novelty(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), orthogonal.reshape(1, -1))
            > 0.9
        )

    def test_ema_tracker_initialization_and_update(self) -> None:
        t = EMATracker(alpha=0.3)
        assert t.value == 0.0
        first = t.update(0.5)
        # α=0.3: value = 0.3*0.0 + 0.7*0.5 = 0.35
        assert 0.3 < first < 0.4
        second = t.update(1.0)
        assert first < second < 1.0


class TestBatchStrengths:
    """batch_strengths: GA ∈ [0, 1] → strength ∈ [floor, ceil]."""

    def test_empty_passthrough(self) -> None:
        result = batch_strengths(np.array([], dtype=np.float32))
        assert len(result) == 0

    def test_range_within_floor_ceil(self) -> None:
        gas = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        strengths = batch_strengths(gas, floor=0.3, ceil=0.95)
        assert all(0.3 - 1e-6 <= s <= 0.95 + 1e-6 for s in strengths)

    def test_monotone(self) -> None:
        gas = np.linspace(0.0, 1.0, 20, dtype=np.float32)
        strengths = batch_strengths(gas)
        for a, b in zip(strengths[:-1], strengths[1:], strict=True):
            assert a <= b + 1e-7

    def test_ga_zero_maps_near_floor(self) -> None:
        strengths = batch_strengths(np.array([0.0], dtype=np.float32), floor=0.3, ceil=0.95)
        assert strengths[0] == pytest.approx(0.3, abs=0.01)

    def test_ga_one_maps_near_ceil(self) -> None:
        strengths = batch_strengths(np.array([1.0], dtype=np.float32), floor=0.3, ceil=0.95)
        assert strengths[0] == pytest.approx(0.95, abs=0.01)

    def test_negative_ga_clamps_near_floor(self) -> None:
        strengths = batch_strengths(np.array([-0.5], dtype=np.float32), floor=0.3, ceil=0.95)
        assert strengths[0] == pytest.approx(0.3, abs=0.01)


class TestSmoothPrimitives:
    """Smooth numeric primitive correctness."""

    def test_soft_gate_vec_matches_scalar(self) -> None:
        """soft_gate_vec must produce identical results to scalar soft_gate."""
        from lethe.embed.smooth import soft_gate, soft_gate_vec

        values = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
        threshold, temperature = 0.4, 10.0
        vec_result = soft_gate_vec(values, threshold, temperature)
        scalar_results = np.array(
            [soft_gate(float(v), threshold, temperature) for v in values], dtype=np.float32
        )
        np.testing.assert_allclose(vec_result, scalar_results, atol=1e-6)


class TestSpectral:
    """Budget horizon, sphere geometry, SVD, convergence score."""

    def test_budget_horizon_range(self) -> None:
        assert budget_horizon(0.0) == pytest.approx(0.0, abs=0.01)
        assert 0.0 < budget_horizon(0.5) < 1.0
        assert budget_horizon(1.0) > 0.98

    def test_budget_horizon_monotone(self) -> None:
        vals = [budget_horizon(t / 20.0) for t in range(21)]
        for a, b in zip(vals[:-1], vals[1:], strict=True):
            assert a <= b + 1e-12

    def test_budget_horizon_small_alpha_near_linear(self) -> None:
        """Small alpha should give near-linear c(t) ~ t."""
        assert budget_horizon(0.5, alpha=0.01) == pytest.approx(0.5, abs=0.05)
        assert budget_horizon(0.0, alpha=0.01) == pytest.approx(0.0, abs=0.01)
        assert budget_horizon(1.0, alpha=0.01) == pytest.approx(1.0, abs=0.01)

    def test_sphere_log_tangent_orthogonal(self) -> None:
        base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        target = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        tangent = _sphere_log(base, target)
        assert abs(np.dot(tangent, base)) < 1e-10

    def test_sphere_log_identity(self) -> None:
        v = _unit_vec(8).astype(np.float64)
        tangent = _sphere_log(v, v)
        assert np.linalg.norm(tangent) < 1e-10

    def test_warp_returns_unit_vector(self) -> None:
        emb = _unit_vec(16)
        goal = _unit_vec(16, seed=1)
        warped = warp_toward_goal(emb, goal, pressure=0.5, gap_direction=np.zeros(16))
        assert abs(float(np.linalg.norm(warped)) - 1.0) < 1e-6

    def test_warp_zero_pressure_identity(self) -> None:
        emb = _unit_vec(16)
        goal = _unit_vec(16, seed=1)
        warped = warp_toward_goal(emb, goal, pressure=0.0, gap_direction=np.zeros(16))
        assert np.allclose(warped, emb, atol=1e-6)

    def test_warp_increases_goal_alignment(self) -> None:
        emb = _unit_vec(16)
        goal = _unit_vec(16, seed=1)
        warped = warp_toward_goal(emb, goal, pressure=0.8, gap_direction=np.zeros(16))
        assert float(np.dot(warped, goal)) >= float(np.dot(emb, goal)) - 1e-6

    def test_compute_evidence_svd_min_n(self) -> None:
        evs = np.stack([_unit_vec(8, i) for i in range(2)])
        result = compute_evidence_svd(evs, min_n=3)
        assert result.s.shape[0] == 0

    def test_compute_evidence_svd_fields(self) -> None:
        evs = np.stack([_unit_vec(16, i) for i in range(5)])
        svd = compute_evidence_svd(evs)
        assert svd.s.shape[0] > 0
        assert svd.vt.shape[1] == 16

    def test_convergence_score_bounds(self) -> None:
        w = (0.30, 0.40, 0.30)
        s = convergence_score(1.0, 1.0, weights=w, recon_error=0.0)
        assert 0.98 <= s <= 1.0
        s_low = convergence_score(0.0, 0.0, weights=w, recon_error=1.0)
        assert s_low < 0.1


class TestCoverageNormalization:
    """SharedSVD.coverage normalizes by ‖x‖² — result is norm-invariant."""

    def test_coverage_unit_norm_in_01(self) -> None:
        """Coverage of unit vector lies in [0, 1]."""
        evs = np.stack([_unit_vec(16, i) for i in range(5)])
        svd = compute_evidence_svd(evs)
        x = _unit_vec(16, 99)
        cov = float(svd.coverage(x)[0])
        assert 0.0 <= cov <= 1.0

    def test_coverage_scaled_vector_matches_unit(self) -> None:
        """Coverage of 3x is the same as coverage of x (norm-invariant)."""
        evs = np.stack([_unit_vec(16, i) for i in range(5)])
        svd = compute_evidence_svd(evs)
        x = _unit_vec(16, 42)
        cov_unit = float(svd.coverage(x)[0])
        cov_scaled = float(svd.coverage(3.0 * x)[0])
        assert cov_unit == pytest.approx(cov_scaled, abs=1e-5)

    def test_coverage_evidence_direction_higher_than_random(self) -> None:
        """Coverage along an evidence direction exceeds random direction."""
        evs = np.stack([_unit_vec(16, i) for i in range(8)])
        svd = compute_evidence_svd(evs)
        along_ev = _unit_vec(16, 0)
        random_dir = _unit_vec(16, 999)
        cov_ev = float(svd.coverage(along_ev)[0])
        cov_rand = float(svd.coverage(random_dir)[0])
        assert cov_ev > cov_rand

    def test_coverage_batch_matches_single(self) -> None:
        """Batch (N, D) coverage matches single-vector calls."""
        evs = np.stack([_unit_vec(16, i) for i in range(5)])
        svd = compute_evidence_svd(evs)
        xs = np.stack([_unit_vec(16, i + 100) for i in range(4)])
        batch_cov = svd.coverage(xs)
        for i in range(4):
            single_cov = float(svd.coverage(xs[i])[0])
            assert float(batch_cov[i]) == pytest.approx(single_cov, abs=1e-6)


class TestGAScaleConsistency:
    """Task GA and evidence GA use the same affine [−1,1]→[0,1] map."""

    def test_identical_vectors_produce_same_ga(self) -> None:
        """When task and evidence are the same vector, their GA must match.

        Final GA = ga_conf × ga_peak where ga_conf = 1 - exp(-n_ev).
        With 1 evidence node, ga_conf ≈ 0.632.
        """
        import math

        dim = 8
        v = _unit_vec(dim, 0)
        goal = _unit_vec(dim, 1)
        inp = SignalInputs(
            task_emb=v,
            goal_emb=goal,
            result_emb=v,
            evidence_embs=v.reshape(1, -1),
            evidence_strengths=np.array([1.0]),
            existing_embs=v.reshape(1, -1),
        )
        sig = compute_iteration_signals(inp, INITIAL_SIGNALS)
        raw_cos = float(np.dot(v, goal) / (np.linalg.norm(v) * np.linalg.norm(goal)))
        affine_ga = 0.5 * (1.0 + raw_cos)
        ga_conf = 1.0 - math.exp(-1.0)
        expected_ga = ga_conf * affine_ga
        assert sig.goal_alignment == pytest.approx(expected_ga, abs=0.05)

    def test_anti_aligned_task_maps_to_low_ga(self) -> None:
        """Anti-aligned task should map to ~0 via affine, not negative."""
        dim = 8
        v = _unit_vec(dim, 0)
        goal = -v
        inp = SignalInputs(
            task_emb=v,
            goal_emb=goal,
            result_emb=v,
            evidence_embs=np.empty((0, dim)),
            evidence_strengths=np.array([]),
            existing_embs=np.empty((0, dim)),
        )
        sig = compute_iteration_signals(inp, INITIAL_SIGNALS)
        assert sig.goal_alignment >= 0.0
        assert sig.goal_alignment < 0.1


class TestFullSignalPipeline:
    """compute_iteration_signals wires all ops correctly across iterations."""

    def test_two_iterations_produce_valid_signals(self) -> None:
        dim = 8
        task = _unit_vec(dim, 0)
        goal = _unit_vec(dim, 1)
        result = _unit_vec(dim, 2)
        ev = np.stack([_unit_vec(dim, i) for i in range(3)])
        inp = SignalInputs(
            task_emb=task,
            goal_emb=goal,
            result_emb=result,
            evidence_embs=ev,
            evidence_strengths=np.array([0.8, 0.6, 0.7]),
            existing_embs=ev,
        )
        s1 = compute_iteration_signals(inp, INITIAL_SIGNALS)
        assert 0.0 <= s1.novelty <= 1.0

        s2 = compute_iteration_signals(inp, s1)
        assert 0.0 <= s2.stability_ema <= 1.0

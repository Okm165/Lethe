"""Spectral algebra: domain-specific constructions on S^(D-1).

Riemannian sphere operations, shared SVD, and continuous convergence
scoring. All functions are pure numpy with no side effects.
Shared algebraic toolkit used by both the agentic loop (iterate.py)
and the research engine (engine.py) — same math, different config.

Smooth numeric primitives (clamp01, soft_gate, budget_horizon)
live in :mod:`lethe.embed.smooth` — this module imports them.

Output space conventions:
  S^(D-1) — unit-norm vector, safe for dot products as cosine similarity.
  T_p S^(D-1) — tangent vector at p, ||result|| = geodesic distance.
  R^D — ambient vector, must be normalized before use as direction.

References:
  - Riemannian exp/log: Absil et al. 2008, Miolane et al. 2020 (Geomstats)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.linalg import svd

from lethe.embed.smooth import clamp01, clamp01_vec, soft_gate

log = logging.getLogger(__name__)

ATTENTION_SOFTMAX_TAU: Final[float] = 10.0
"""Softmax temperature for attention-weighted aggregations.

Used in attention_weighted_ga and novelty. Higher values sharpen
attention toward high-scoring items; at τ=10, GA=0.8 vs GA=0.2
gives e^8 / e^2 ≈ 400:1 attention ratio."""

_PLATEAU_LEVEL_TEMPERATURE: Final[float] = 8.0
"""Soft-gate temperature for the plateau level boost.

Controls the steepness of the transition around min_level in
plateau_signal. At 8.0, tanh(8×(x−threshold)) transitions
from 0 → 1 over ≈0.15 units around the threshold."""


def warp_toward_goal(
    emb: np.ndarray,
    goal: np.ndarray,
    pressure: float,
    gap_direction: np.ndarray,
) -> np.ndarray:
    """Gap-adaptive geodesic rotation on S^(D-1). Branchless algebra.

    warp_dir = normalize(goal + pressure × gap_direction)
    angle = pressure × 0.5 radians
    result = cos(angle) × emb + sin(angle) × tangent(warp_dir, emb)

    When pressure → 0, angle → 0, cos → 1, sin → 0: identity.
    When emb ∥ warp_dir, tangent → 0, sin/||t|| → 0: identity.
    All degenerate cases resolve to identity via continuous limits.
    """
    # Continuous warp direction: goal + pressure-scaled gap
    raw_dir = goal + pressure * gap_direction
    dir_norm = float(np.linalg.norm(raw_dir))
    warp_dir = raw_dir / max(dir_norm, 1e-12)

    # Tangent-space projection (branchless: 0/1e-12 → safe_norm dominates)
    dot_we = float(np.clip(np.dot(warp_dir, emb), -1.0, 1.0))
    tangent = warp_dir - dot_we * emb
    tangent_norm = float(np.linalg.norm(tangent))
    safe_t_norm = max(tangent_norm, 1e-12)

    # Geodesic rotation: angle scales linearly with pressure.
    # Final renorm projects back to S^(D-1) — eliminates FP drift.
    angle = pressure * 0.5
    result = math.cos(angle) * emb + math.sin(angle) * (tangent / safe_t_norm)
    r_norm = float(np.linalg.norm(result))
    return (result / max(r_norm, 1e-12)).astype(emb.dtype)


def convergence_score(
    goal_alignment: float,
    temporal_quality: float,
    weights: tuple[float, ...],
    *,
    recon_error: float = 1.0,
) -> float:
    """Continuous 3-signal convergence score.

    score = w1*ga + w2*tq + w3*(1-recon)

    Signals:
      goal_alignment   — proximity to goal (cosine, clipped to [0,1])
      temporal_quality  — context-dependent temporal signal in [0,1]:
          agent loop: centroid stability (has the evidence settled?)
          research:   IG saturation (1 − ig_ema, are new pages still useful?)
      1-recon_error    — coverage of the goal:
          agent loop: weight 0 (unused — defaults to 1.0)
          research:   1 − mean(GA), average evidence quality (breadth)

    Both callers (BudgetManager and research engine) pass explicit weights.
    Agent loop omits recon_error (weight=0); research engine passes it.
    """
    if len(weights) != 3:
        raise ValueError(f"convergence_score requires 3 weights, got {len(weights)}")
    if any(w < 0.0 for w in weights):
        raise ValueError(f"convergence_score weights must be non-negative, got {weights}")
    w_sum = sum(weights)
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"convergence_score weights must sum to 1.0, got {w_sum}")

    signals = (
        clamp01(goal_alignment),
        clamp01(temporal_quality),
        clamp01(1.0 - recon_error),
    )
    return sum(w * s for w, s in zip(weights, signals, strict=True))


@dataclass(frozen=True, slots=True)
class SharedSVD:
    """Shared SVD computation for one iteration's evidence matrix.

    Energy-weighted SVD projection: coverage and reconstruction use
    sᵢ²/Σsⱼ² weights so dominant singular directions contribute more.

    Attributes:
        s: Singular values from mean-centered evidence SVD.
        vt: Right singular vectors (k x D), top-k rows.
    """

    s: np.ndarray
    vt: np.ndarray

    def _energy_weights(self) -> np.ndarray:
        """Normalized squared singular values: sᵢ²/Σsⱼ²."""
        s_sq = self.s**2
        return (s_sq / float(s_sq.sum())).astype(np.float32)

    def coverage(self, x: np.ndarray) -> np.ndarray:
        """Unweighted subspace projection coverage onto SVD basis.

        coverage(x) = Σᵢ (vᵢ·x)² / ‖x‖²

        Measures the fraction of x's energy that lies in the evidence
        subspace, independent of singular value magnitudes. Reaches 1.0
        when x is fully spanned by the evidence basis.
        Energy weighting is reserved for reconstruct() (gap direction),
        where dominant patterns should contribute more to the residual.

        Normalizing by ‖x‖² makes coverage a true fraction in [0,1]
        regardless of input norm. Accepts (D,) or (N, D).
        Returns shape (N,) or (1,) for single vector.
        """
        single = x.ndim == 1
        if single:
            x = x.reshape(1, -1)

        if float((self.s**2).sum()) < 1e-16:
            result: np.ndarray = np.zeros(x.shape[0], dtype=np.float32)
            return result

        proj = x @ self.vt.T
        raw = np.sum(proj**2, axis=1)
        x_norms_sq = np.maximum(np.sum(x**2, axis=1), 1e-16)
        return clamp01_vec((raw / x_norms_sq).astype(np.float32))

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """Energy-weighted reconstruction of x from SVD subspace.

        recon(x) = Σᵢ eᵢ×(vᵢ·x)×vᵢ

        The residual (x - recon) points toward least-covered dimensions.
        """
        if float((self.s**2).sum()) < 1e-16:
            return np.zeros_like(x)

        energy_w = self._energy_weights()
        projections = self.vt @ x
        return (energy_w * projections.astype(np.float32)) @ self.vt.astype(np.float32)


EMPTY_SVD: Final[SharedSVD] = SharedSVD(
    s=np.array([], dtype=np.float32),
    vt=np.empty((0, 0), dtype=np.float32),
)
"""Degenerate SVD sentinel — algebraic zero of the spectral field.

All algebra participates correctly:
  coverage(x) → zeros (total_energy=0 → early return)

Eliminates Optional[SharedSVD] from the type system entirely.
"""


def attention_weighted_ga(
    per_item_ga: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Attention-weighted goal alignment aggregate.

    Softmax attention (τ=10) over GA values concentrates weight on
    highest-GA items — C∞ approximation of top-k without discrete
    boundary. Weights (e.g. evidence strength) further modulate contribution.

    combined_weight = softmax(τ × ga) × (weight + ε)
    result = Σ(ga × combined_weight) / Σ(combined_weight)

    Epsilon floor ensures continuous fallback: when weights→0 (or all ones),
    combined_w ∝ attention, so result converges to attention-only average.
    """
    n = len(per_item_ga)
    if n == 0:
        return 0.0
    tau = ATTENTION_SOFTMAX_TAU
    scaled = tau * per_item_ga
    scaled = scaled - scaled.max()
    attention = np.exp(scaled)
    attention /= attention.sum()
    combined_w = attention * (weights + 1e-8)
    return float(np.dot(per_item_ga, combined_w) / combined_w.sum())


def compute_evidence_svd(
    evidence_embs: np.ndarray,
    min_n: int = 2,
) -> SharedSVD:
    """Compute shared SVD of mean-centered evidence matrix.

    Always returns a valid SharedSVD. When data is insufficient or SVD
    fails, returns EMPTY_SVD — the algebraic zero that participates in
    all downstream math correctly (coverage → 0).
    No caller ever receives None. No branching required downstream.
    """
    n = evidence_embs.shape[0]
    if n < min_n:
        return EMPTY_SVD

    mean_emb = np.mean(evidence_embs, axis=0)
    centered = evidence_embs - mean_emb

    try:
        _u, s, vt = svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        log.debug("SVD_FAIL: n=%d shape=%s", n, evidence_embs.shape)
        return EMPTY_SVD

    tol = float(s[0]) * max(centered.shape) * float(np.finfo(s.dtype).eps)
    s_pos = s[s > tol]
    if len(s_pos) == 0:
        return EMPTY_SVD

    nrank = len(s_pos)
    return SharedSVD(s=s[:nrank], vt=vt[:nrank])


_TRACKER_MAX_HISTORY: Final = 32
"""Ring buffer cap for ConvergenceTracker — plateau_signal only uses the
last ``window`` entries (max 12 in production). 32 provides ample margin
without unbounded growth in long research sessions."""


class ConvergenceTracker:
    """Records convergence scores for warmup gating in research loops."""

    __slots__ = ("_history",)

    def __init__(self) -> None:
        self._history: list[float] = []

    def record(self, score: float) -> None:
        """Append a convergence score, capping history at _TRACKER_MAX_HISTORY."""
        self._history.append(score)
        if len(self._history) > _TRACKER_MAX_HISTORY:
            self._history = self._history[-_TRACKER_MAX_HISTORY:]

    def plateau_signal(
        self,
        window: int = 3,
        threshold: float = 0.03,
        min_level: float = 0.60,
    ) -> float:
        """Continuous plateau strength in [0, 1].

        plateau = stability × level × data_confidence

        stability = exp(−(σ/threshold)²): Gaussian decay of standard
            deviation. σ is smooth (differentiable w.r.t. each element),
            unlike range which depends only on extremes.
        level = soft_gate(mean, min_level): scores must reach meaningful
            floor. Configurable because different weight distributions
            produce different steady-state score ranges.
        data_confidence = 1 − exp(−n/window): no cliff at exact window size.

        Product form: high plateau requires BOTH stable AND high scores.
        """
        n = len(self._history)
        if n == 0:
            return 0.0
        data_confidence = 1.0 - math.exp(-n / max(window, 1))
        recent = self._history[-window:]
        mean_score = sum(recent) / len(recent)
        variance = sum((x - mean_score) ** 2 for x in recent) / len(recent)
        std = math.sqrt(variance)
        stability = math.exp(-((std / threshold) ** 2))
        level_boost = soft_gate(mean_score, min_level, temperature=_PLATEAU_LEVEL_TEMPERATURE)
        return stability * level_boost * data_confidence

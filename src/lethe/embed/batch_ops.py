"""Batch embedding operations: set-level computations on S^(D-1).

Novelty, strength mapping, and gap projection. All aggregations
use C∞ operators (softmax attention, smooth-max) rather than
discrete selection.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from lethe.embed.smooth import clamp01, clamp01_vec
from lethe.embed.spectral import ATTENTION_SOFTMAX_TAU, EMPTY_SVD
from lethe.embed.static_ops import unit_vector

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from lethe.embed.spectral import SharedSVD

_CENTERING_FADE_SCALE: float = 8.0
"""Mean-centering fade-in half-life: α = 1 − exp(−n/scale).

At n=8, α ≈ 0.63; at n=16, α ≈ 0.87. Small corpora use raw cosine;
large corpora use mean-centered similarity (IDF-like effect)."""

_NORM_GATE_FLOOR: float = 1e-4
"""Shifted-embedding norm below which novelty is suppressed to zero.

Prevents near-centroid vectors (which project to near-zero after
mean-centering) from producing unreliable similarity values."""


def novelty(
    new_emb: np.ndarray,
    existing_embs: np.ndarray,
) -> float:
    """1 − softmax-weighted similarity, clamped [0, 1].

    Soft attention (τ=10) over cosines concentrates >95% of weight on
    the 2-3 nearest neighbors — C∞ approximation of top-k.

    Mean-centering fades in via α = 1 − exp(−n/8): small corpus → raw
    cosine, large corpus → mean-centered. The shift x − α·μ is applied
    uniformly to both new and existing embeddings, making near-centroid
    items more distinguishable (analogous to IDF weighting).
    """
    if existing_embs.shape[0] == 0 or new_emb.shape[0] == 0:
        return 1.0
    if not np.all(np.isfinite(new_emb)):
        return 1.0
    if float(np.linalg.norm(new_emb)) < 1e-8:
        return 1.0
    if existing_embs.ndim == 2:
        finite_mask = np.all(np.isfinite(existing_embs), axis=1)
        if not np.all(finite_mask):
            existing_embs = existing_embs[finite_mask]
            if existing_embs.shape[0] == 0:
                return 1.0
    if existing_embs.ndim == 2 and new_emb.shape[0] != existing_embs.shape[1]:
        log.warning(
            "NOVELTY_DIM_MISMATCH: new_emb(%s) vs existing(%s) — returning 0.0 (neutral)",
            new_emb.shape,
            existing_embs.shape,
        )
        return 0.0

    n = existing_embs.shape[0]
    shift = (1.0 - math.exp(-n / _CENTERING_FADE_SCALE)) * np.mean(existing_embs, axis=0)
    shifted_existing = existing_embs - shift
    shifted_new = new_emb - shift

    cn_norm = float(np.linalg.norm(shifted_new))
    norm_gate = clamp01(cn_norm / _NORM_GATE_FLOOR)
    safe_cn_norm = max(cn_norm, 1e-12)
    norms = np.linalg.norm(shifted_existing, axis=1) + 1e-8
    sims = np.clip(
        (shifted_existing / norms[:, np.newaxis]) @ (shifted_new / safe_cn_norm), -1.0, 1.0
    )
    scaled = ATTENTION_SOFTMAX_TAU * sims
    scaled -= scaled.max()
    weights = np.exp(scaled)
    weights /= weights.sum()
    return clamp01((1.0 - float(np.dot(weights, sims))) * norm_gate)


def evidence_strength(ga: float, floor: float, ceil: float) -> float:
    """Scalar GA→strength: floor + clamp01(ga) × (ceil − floor)."""
    return floor + clamp01(ga) * (ceil - floor)


def batch_strengths(
    gas: np.ndarray,
    floor: float = 0.30,
    ceil: float = 0.95,
) -> np.ndarray:
    """Vectorized GA→strength: floor + clamp01(ga) × (ceil − floor).

    GA ∈ [0, 1] → strength ∈ [floor, ceil]. C∞, monotone,
    respects the original signal magnitudes. Items with similar
    GA receive similar strength — the knapsack's MIG and coverage
    properly differentiate them based on novelty, not artificial
    rank spreading.
    """
    if len(gas) == 0:
        return gas
    bounded = clamp01_vec(gas.astype(np.float32))
    return (floor + bounded * (ceil - floor)).astype(np.float32)


def goal_projected_gap(
    goal_emb: np.ndarray,
    shared_svd: SharedSVD = EMPTY_SVD,
) -> tuple[np.ndarray, float]:
    """Continuous spectral gap: direction of least-covered goal dimensions.

    Uses singular-value-weighted projection so that directions with low
    evidence representation (small σᵢ) are only partially subtracted from
    the goal. The residual points toward under-explored subspaces even
    when the SVD basis spans the full ambient space (rank = D).

    Without weighting, full-rank SVD gives gap=0 trivially — the evidence
    basis perfectly reconstructs the goal even if some directions have
    negligible variance (1-2 evidence nodes in that direction).

    Returns (unit_gap_direction, unexplored_fraction ∈ [0, 1]).
    """
    if goal_emb.ndim == 0 or goal_emb.shape[0] == 0:
        return goal_emb.astype(np.float32), 1.0
    if not np.all(np.isfinite(goal_emb)):
        return unit_vector(goal_emb.astype(np.float32)), 1.0
    rank = shared_svd.s.shape[0]
    if rank == 0 or shared_svd.vt.shape[1] != goal_emb.shape[0]:
        return unit_vector(goal_emb.astype(np.float32)), 1.0
    goal_2d = goal_emb.reshape(1, -1)
    cov = float(shared_svd.coverage(goal_2d)[0])
    s_weights = (shared_svd.s / float(shared_svd.s[0])) ** 2
    components = shared_svd.vt @ goal_emb
    weighted_components = components * s_weights
    proj = shared_svd.vt.T @ weighted_components
    gap = goal_emb - proj
    return unit_vector(gap.astype(np.float32)), clamp01(1.0 - cov)

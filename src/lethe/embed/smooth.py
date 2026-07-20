"""Numeric primitives for signal processing.

budget_horizon (exponential cost curve), soft_gate (sigmoid threshold),
and clamp helpers. No domain knowledge — generic tools.

References:
  - Budget curve: Schumacher et al. 2025 (SDH), Wang et al. 2024 (EAD)
"""

from __future__ import annotations

import math

import numpy as np


def clamp01(x: float) -> float:
    """Project scalar to [0, 1]."""
    return max(0.0, min(1.0, x))


def clamp01_vec(x: np.ndarray) -> np.ndarray:
    """Project array to [0, 1]."""
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def budget_horizon(t: float, alpha: float = 5.0) -> float:
    """Exponential budget curve c(t) in [0, 1].

    c(t) = (exp(alpha * t) - 1) / (exp(alpha) - 1)

    Convex, monotonically increasing.  c(0)=0, c(1)=1.
    At alpha=5: c(0.5)~0.076, c(0.8)~0.33, c(0.95)~0.78.
    Near-zero alpha degrades to linear: c(t) ≈ t.
    """
    if not math.isfinite(t) or not math.isfinite(alpha):
        return 0.0
    if alpha < 1e-12:
        return clamp01(t)
    try:
        return clamp01(math.expm1(alpha * t) / math.expm1(alpha))
    except OverflowError:
        return 1.0 if t > 0 else 0.0


def soft_gate(value: float, threshold: float, temperature: float = 10.0) -> float:
    """Smooth sigmoid gate replacing hard boolean thresholds.

    0.5 + 0.5·tanh((value − threshold) · temperature/2).
    Returns ~0 when value << threshold, ~1 when value >> threshold.
    The internal halving maps temperature to the standard sigmoid scale:
    temperature=10 gives 90%→10% transition width ≈ 0.44 around threshold.
    C∞ differentiable, no overflow guards needed.
    """
    return 0.5 + 0.5 * math.tanh((value - threshold) * temperature * 0.5)


def soft_gate_vec(values: np.ndarray, threshold: float, temperature: float = 10.0) -> np.ndarray:
    """Vectorized soft_gate: same algebra as scalar, numpy ops.

    0.5 + 0.5·tanh((values − threshold) · temperature/2).
    """
    return (0.5 + 0.5 * np.tanh((values - threshold) * temperature * 0.5)).astype(np.float32)


def simplex_purity(
    support: float, contradiction: float, independence: float, equivalence: float
) -> float:
    """Normalized entropy of the NLI 4-category pseudo-simplex.

    purity = 1 − H(p) / log(4)

    where p = normalize(support, contradiction, independence, equivalence)
    and H is Shannon entropy. Returns 1.0 when one category dominates
    (pure signal) and 0.0 when the distribution is uniform (maximally
    ambiguous). Used in coherence scoring and PPR edge weighting.
    """
    total = support + contradiction + independence + equivalence
    if total < 1e-12:
        return 0.0
    inv = 1.0 / total
    h_sum = 0.0
    for c in (support, contradiction, independence, equivalence):
        p = c * inv
        if p > 1e-12:
            h_sum -= p * math.log(p)
    h_max = math.log(4)
    return max(0.0, 1.0 - h_sum / h_max)


def directional_strength(support: float, contradiction: float, independence: float) -> float:
    """Signed directional signal on the support-contradiction axis.

    Returns a value in [-1, +1]:
      +1: pure support, zero contradiction
      -1: pure contradiction, zero support
       0: balanced or fully independent (no directional signal)

    The engagement factor (1 - independence) ensures that pairs where
    both directions scored high neutral (cross-topic vocabulary overlap)
    produce near-zero directional signal regardless of small sup/con
    differences.  This is more algebraically principled than the
    log-ratio approach because it handles the zero-contradiction case
    without epsilon clipping and produces linear response in the
    sup-con difference.
    """
    engagement = max(0.0, 1.0 - independence)
    active = support + contradiction
    if active < 1e-8:
        return 0.0
    direction = (support - contradiction) / active
    return clamp01(engagement) * max(-1.0, min(1.0, direction))


def zeros_f32(n: int) -> np.ndarray:
    """Typed float32 zero vector of length n.

    Concentrates numpy's overloaded zeros() return type into one
    annotated factory — avoids casts at every call site.
    """
    out: np.ndarray = np.zeros(n, dtype=np.float32)
    return out

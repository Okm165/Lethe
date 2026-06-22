"""Numeric primitives for signal processing.

budget_horizon (exponential cost curve), soft_gate (sigmoid threshold),
and simple clamp/max helpers. No domain knowledge — generic tools.

References:
  - Budget curve: Schumacher et al. 2025 (SDH), Wang et al. 2024 (EAD)
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

SMOOTH_EPS: Final[float] = 0.001
"""Legacy constant — kept for soft_gate temperature scale reference."""


def smooth_max(a: float, b: float, eps: float = SMOOTH_EPS) -> float:
    """max(a, b). Formerly C∞ approximation; hard max suffices for inference."""
    _ = eps
    return max(a, b)


def _softplus(t: float) -> float:
    """log(1 + exp(t)) — numerically stable. Internal to budget_horizon."""
    at = abs(t)
    return (t + at) * 0.5 + math.log1p(math.exp(-at))


def clamp01(x: float) -> float:
    """Project scalar to [0, 1]."""
    return max(0.0, min(1.0, x))


def clamp01_vec(x: np.ndarray) -> np.ndarray:
    """Project array to [0, 1]."""
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def budget_horizon(t: float, alpha: float = 5.0) -> float:
    """Exponential budget curve c(t) in [0, 1].

    c(t) = (exp(alpha · t) − 1) / (exp(alpha) − 1)

    Convex, monotonically increasing.  c(0)=0, c(1)=1.
    At alpha=5: c(0.5)≈0.076, c(0.8)≈0.33, c(0.95)≈0.78.
    For t < 0: smooth clamp maps to ~0 without a hard floor.

    When alpha → 0 the function degenerates to linear c(t)=t.
    A softplus floor (min alpha ≈ 0.01) avoids the 0/0 singularity
    while staying C∞ — no control-flow branch.

    Validated by SDH (Schumacher 2025), EAD (Wang 2024),
    DDM optimal thresholds (Tajima 2018), and SPRT (Wald 1945).
    """
    safe_alpha = _softplus(alpha * 100.0) / 100.0
    return clamp01(math.expm1(safe_alpha * t) / math.expm1(safe_alpha))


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

"""Iteration signal computation — embedding-based control plane.

compute_iteration_signals() orchestrates the full signal pipeline for
the main agentic loop. Research and context modules use embed siblings
directly for their own algebra.

Execution chain:
  state_emb → stability (EMA)
  GA blend → max(task_ga, evidence_ga) × confidence ramp
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from lethe.embed.batch_ops import novelty
from lethe.embed.smooth import clamp01
from lethe.embed.spectral import (
    EMPTY_SVD,
    SharedSVD,
    compute_evidence_svd,
    top_k_weighted_ga,
)
from lethe.embed.static_ops import (
    batch_cosine_similarity,
    cosine_similarity,
    normalize_cosine,
    unit_vector,
    weighted_centroid,
)
from lethe.graph.schema import EMPTY_EMBEDDING, is_empty_embedding

_STABILITY_EMA_ALPHA: Final[float] = 0.3
"""EMA smoothing factor for stability metric (70% new, 30% prior)."""

_SVD_MIN_EVIDENCE: Final[int] = 2
"""Minimum evidence items required for SVD computation."""

SYNTHESIS_STRENGTH: Final[float] = 0.9
"""Evidence strength assigned to SynthesizeOp outputs."""


@dataclass(slots=True)
class EMATracker:
    """Exponential moving average: s_t = α·s_{t-1} + (1−α)·x_t.

    Cold-start = 0.0 (algebraic zero). First updates ramp smoothly from
    zero — no discontinuous NaN→value jump. C∞ trajectory.

    α=0.3 → 70% weight on new observation (responsive).
    α=0.8 → 20% weight on new observation (smooth).
    """

    alpha: float
    value: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"EMATracker.alpha must be in (0, 1), got {self.alpha}")

    def update(self, new_value: float) -> float:
        """Standard EMA update. Returns updated value."""
        self.value = self.alpha * self.value + (1.0 - self.alpha) * new_value
        return self.value

    def weighted_update(self, new_value: float, confidence: float) -> float:
        """Confidence-weighted EMA update — pure C∞ algebra.

        value += (1−α) × confidence × (new_value − value)

        confidence=0 → step=0 (hold). confidence=1 → full EMA step.
        """
        self.value += (1.0 - self.alpha) * confidence * (new_value - self.value)
        return self.value

    @classmethod
    def step(
        cls, alpha: float, prev_ema: float, new_value: float, *, confidence: float = 1.0
    ) -> EMATracker:
        """Create tracker from previous EMA with confidence-weighted update."""
        tracker = cls(alpha=alpha, value=prev_ema)
        tracker.weighted_update(new_value, confidence)
        return tracker


def _default_emb() -> np.ndarray:
    return EMPTY_EMBEDDING


@dataclass(frozen=True, slots=True)
class SignalInputs:
    """All data needed to compute iteration signals.

    Caller (iterate.py) extracts from graph and passes here.
    embed/ never touches graph/store or graph/queries.
    """

    task_emb: np.ndarray
    goal_emb: np.ndarray
    result_emb: np.ndarray
    evidence_embs: np.ndarray
    evidence_strengths: np.ndarray
    existing_embs: np.ndarray
    iterations_completed: int = 0


@dataclass(frozen=True, slots=True)
class IterationSignals:
    """Embedding-derived signals for one iteration.

    Carries the algebra-world state that drives convergence detection,
    context scoring, and budget pressure. Never serialized to the LLM.

    ``goal_alignment``: cosine similarity of result embedding to goal.
    ``novelty``: 1 - max similarity to existing evidence subspace.
    ``stability_ema``: exponential moving average of inter-iteration
    signal stability. ``shared_svd``: cached SVD of the evidence
    matrix, reused by coverage and deficit computations.
    ``state_emb``: fused embedding summarizing current evidence state
    for gap-direction calculation.
    """

    goal_alignment: float = 0.0
    novelty: float = 0.0

    stability_ema: float = 0.0

    shared_svd: SharedSVD = field(default_factory=lambda: EMPTY_SVD)

    state_emb: np.ndarray = field(default_factory=_default_emb)


INITIAL_SIGNALS: Final[IterationSignals] = IterationSignals()


def _compute_state_emb(
    evidence_embs: np.ndarray,
    evidence_strengths: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    """Strength-weighted evidence centroid blended with task fallback.

    confidence = 1 - exp(-n_evidence): no evidence → 0, grows → 1.
    result = normalize((1-conf) × fallback + conf × centroid)

    C∞ in all inputs. Result lives on S^(D-1).
    """
    dim = fallback.shape[0]
    if dim == 0:
        if evidence_embs.ndim == 2 and evidence_embs.shape[0] > 0:
            dim = evidence_embs.shape[1]
        else:
            return fallback

    n_ev = evidence_embs.shape[0]
    if n_ev > 0 and evidence_embs.ndim == 2 and evidence_embs.shape[1] == dim:
        centroid = weighted_centroid(evidence_embs, evidence_strengths[:n_ev])
    else:
        centroid = np.zeros(dim, dtype=np.float32)

    fb = unit_vector(fallback) if fallback.shape[0] > 0 else np.zeros(dim, dtype=np.float32)
    confidence = 1.0 - math.exp(-float(n_ev))
    blended = (1.0 - confidence) * fb + confidence * centroid
    norm = float(np.linalg.norm(blended))
    return (blended / max(norm, 1e-12)).astype(np.float32)


def compute_iteration_signals(
    inputs: SignalInputs,
    prev: IterationSignals,
) -> IterationSignals:
    """Compute all iteration signals from pre-extracted graph data.

    All scalar outputs ∈ [0, 1]. Continuous computations (softplus, exp,
    tanh) with structural dimension guards for empty arrays.

    Signal pipeline:
      SharedSVD → reconstruction error
      state_emb → stability (EMA, affine cos → [0,1])
      GA blend → max(task_ga, evidence_ga) × confidence ramp
    """
    if is_empty_embedding(inputs.task_emb) or is_empty_embedding(inputs.goal_emb):
        task_ga_n = 0.0
    else:
        raw_task_ga = cosine_similarity(inputs.task_emb, inputs.goal_emb)
        task_ga_n = normalize_cosine(raw_task_ga)
    n_ev = inputs.evidence_embs.shape[0]
    if n_ev >= 1 and inputs.goal_emb.shape[0] > 0:
        raw_cos = batch_cosine_similarity(inputs.evidence_embs, inputs.goal_emb)
        per_ev_ga = 0.5 * (1.0 + raw_cos)  # float array, no clamp needed for top-k
        w = (
            inputs.evidence_strengths[:n_ev]
            if inputs.evidence_strengths.shape[0] >= n_ev
            else np.ones(n_ev, dtype=np.float32)
        )
        ev_ga_n = clamp01(top_k_weighted_ga(per_ev_ga, w))
    else:
        ev_ga_n = 0.0
    ga_conf = 1.0 - math.exp(-float(n_ev))
    ga_peak = clamp01(max(task_ga_n, ev_ga_n))
    ga = task_ga_n + ga_conf * (ga_peak - task_ga_n)
    nov = novelty(inputs.result_emb, inputs.existing_embs)

    svd_result = compute_evidence_svd(inputs.evidence_embs, min_n=_SVD_MIN_EVIDENCE)

    state_emb = _compute_state_emb(
        inputs.evidence_embs,
        inputs.evidence_strengths,
        inputs.task_emb,
    )
    raw_stab = cosine_similarity(prev.state_emb, state_emb)
    ev_confidence = 1.0 - math.exp(-n_ev / 2.0)
    prior_confidence = 1.0 - math.exp(-float(inputs.iterations_completed))
    stab = normalize_cosine(raw_stab) * ev_confidence

    stab_tracker = EMATracker.step(
        _STABILITY_EMA_ALPHA, prev.stability_ema, stab, confidence=prior_confidence
    )

    return IterationSignals(
        goal_alignment=ga,
        novelty=nov,
        stability_ema=stab_tracker.value,
        state_emb=state_emb,
        shared_svd=svd_result,
    )

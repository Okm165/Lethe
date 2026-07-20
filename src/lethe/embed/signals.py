"""Iteration signal computation — embedding-based control plane.

compute_iteration_signals() orchestrates the full signal pipeline for
the main agentic loop. Research and context modules use embed siblings
directly for their own algebra.

Execution chain:
  state_emb → stability (EMA)
  GA = confidence_ramp × (evidence_ga if n_ev≥1, else task_ga)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from lethe.embed.batch_ops import novelty
from lethe.embed.smooth import clamp01
from lethe.embed.spectral import (
    EMPTY_SVD,
    SharedSVD,
    attention_weighted_ga,
    compute_evidence_svd,
)
from lethe.embed.static_ops import (
    batch_cosine_similarity,
    cosine_similarity,
    goal_alignment,
    normalize_cosine,
    normalize_cosine_batch,
    unit_vector,
    weighted_centroid,
)
from lethe.graph.schema import EMPTY_EMBEDDING, is_empty_embedding

log = logging.getLogger(__name__)

_STABILITY_EMA_ALPHA: Final[float] = 0.3
"""EMA smoothing factor for stability metric (30% prior, 70% new)."""

_SVD_MIN_EVIDENCE: Final[int] = 2
"""Minimum evidence items required for SVD computation."""

_EV_CONFIDENCE_SCALE: Final[float] = 2.0
"""Scale for evidence confidence ramp: 1 - exp(-n_ev / scale).
At scale=2: 2 pieces ~63%, 5 pieces ~92%, 10 pieces ~99%."""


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

    ``goal_alignment``: confidence_ramp × ga_peak, where ga_peak is
    evidence GA when n_ev≥1, task GA otherwise. Zero when no evidence
    (confidence ramp = 0 at n_ev = 0).
    ``novelty``: softmax-attention-weighted similarity distance to
    existing evidence subspace.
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

    state_emb: np.ndarray = field(default_factory=lambda: EMPTY_EMBEDDING)


INITIAL_SIGNALS: Final[IterationSignals] = IterationSignals()
"""Algebraic zero for iteration signals — cold-start sentinel.
All numeric fields default to 0.0 and embeddings to EMPTY_EMBEDDING.
Used as the initial value for the main loop and as a safe default
when convergence/termination checks run before the first iteration."""


def _compute_state_emb(
    evidence_embs: np.ndarray,
    evidence_strengths: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    """Strength-weighted evidence centroid blended with task fallback.

    confidence = 1 - exp(-n_evidence): no evidence -> 0, grows -> 1.
    result = normalize((1-conf) * fallback + conf * centroid)

    Result lives on S^(D-1).
    """
    dim = fallback.shape[0]
    if dim == 0:
        return fallback

    n_ev = evidence_embs.shape[0]
    if n_ev > 0 and evidence_embs.ndim == 2 and evidence_embs.shape[1] == dim:
        centroid = weighted_centroid(evidence_embs, evidence_strengths[:n_ev])
    else:
        centroid = np.zeros(dim, dtype=np.float32)

    fb = unit_vector(fallback)
    confidence = 1.0 - math.exp(-float(n_ev))
    blended = (1.0 - confidence) * fb + confidence * centroid
    norm = float(np.linalg.norm(blended))
    return (blended / max(norm, 1e-12)).astype(np.float32)


def compute_iteration_signals(
    inputs: SignalInputs,
    prev: IterationSignals,
) -> IterationSignals:
    """Compute all iteration signals from pre-extracted graph data.

    All scalar outputs ∈ [0, 1]. Continuous computations (exp, tanh,
    clamp) with structural dimension guards for empty arrays.

    Signal pipeline:
      SharedSVD for downstream coverage/deficit
      state_emb → stability (EMA, affine cos → [0,1])
      GA = conf × ga_peak (evidence-driven, avoids root-task self-similarity)
      novelty = cosine distance between result embedding and evidence subspace
    """
    if is_empty_embedding(inputs.task_emb) or is_empty_embedding(inputs.goal_emb):
        task_ga_n = 0.0
    else:
        task_ga_n = goal_alignment(inputs.task_emb, inputs.goal_emb)

    ev_embs = inputs.evidence_embs
    ev_strengths = inputs.evidence_strengths
    if ev_embs.shape[0] > 0:
        finite_mask = np.all(np.isfinite(ev_embs), axis=1)
        n_bad = int((~finite_mask).sum())
        if n_bad > 0:
            log.warning(
                "SIGNALS_NAN_EVIDENCE: %d/%d non-finite rows filtered", n_bad, ev_embs.shape[0]
            )
            ev_embs = ev_embs[finite_mask]
            ev_strengths = ev_strengths[finite_mask]

    n_ev = ev_embs.shape[0]
    if n_ev >= 1 and inputs.goal_emb.shape[0] > 0:
        raw_cos = batch_cosine_similarity(ev_embs, inputs.goal_emb)
        per_ev_ga = normalize_cosine_batch(raw_cos)
        ev_ga_n = attention_weighted_ga(per_ev_ga, ev_strengths[:n_ev])
    else:
        ev_ga_n = 0.0
    ga_conf = 1.0 - math.exp(-float(n_ev))
    ga_peak = clamp01(ev_ga_n) if n_ev >= 1 else clamp01(task_ga_n)
    ga = ga_conf * ga_peak
    nov = novelty(inputs.result_emb, inputs.existing_embs)

    svd_result = compute_evidence_svd(ev_embs, min_n=_SVD_MIN_EVIDENCE)

    state_emb = _compute_state_emb(
        ev_embs,
        ev_strengths,
        inputs.task_emb,
    )
    if is_empty_embedding(prev.state_emb) or prev.state_emb.shape != state_emb.shape:
        raw_stab = -1.0
    else:
        raw_stab = cosine_similarity(prev.state_emb, state_emb)
    ev_confidence = 1.0 - math.exp(-n_ev / _EV_CONFIDENCE_SCALE)
    prior_confidence = 1.0 - math.exp(-float(inputs.iterations_completed))
    stab = normalize_cosine(raw_stab) * ev_confidence

    stab_tracker = EMATracker.step(
        _STABILITY_EMA_ALPHA, prev.stability_ema, stab, confidence=prior_confidence
    )

    signals = IterationSignals(
        goal_alignment=ga,
        novelty=nov,
        stability_ema=stab_tracker.value,
        state_emb=state_emb,
        shared_svd=svd_result,
    )

    log.debug(
        "COMPUTE_SIGNALS: ga=%.4f(task=%.4f ev=%.4f) nov=%.4f stab=%.4f n_ev=%d",
        ga,
        task_ga_n,
        ev_ga_n,
        nov,
        stab_tracker.value,
        n_ev,
    )
    return signals

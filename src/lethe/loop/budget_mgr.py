"""Iteration budget tracking, convergence, and termination.

Single authority for "should we stop?" Tracks iterations, wall-clock
time, and convergence signal. Budget pressure is a continuous scalar
from ``embed.spectral.budget_horizon(progress)``.

Hard safety: 2.0× OOM wall-clock cap (catastrophic runaway only).
Smooth termination: resource exhaustion feeds into ψ via soft_gate.
Convergence: embedding subspace plateau + quality-gated pressure →
unified ψ exit. Pressure contribution is attenuated when convergence
quality is low, preventing premature termination from time pressure alone.
Root-complete: explicit structural completion (external signal).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from lethe.config.config import CONVERGENCE_WEIGHTS
from lethe.embed.signals import INITIAL_SIGNALS, IterationSignals
from lethe.embed.smooth import budget_horizon, clamp01, soft_gate
from lethe.embed.spectral import (
    ConvergenceTracker,
    convergence_score,
)

if TYPE_CHECKING:
    from lethe.config.config import TerminationConfig, ThinkingBudgetConfig
    from lethe.graph.schema import TaskStatus

log = logging.getLogger(__name__)


class TerminationReason(Enum):
    """Why the agent loop terminated — logged and included in final status."""

    WALL_CLOCK_TIMEOUT = "wall_clock_timeout"
    ROOT_COMPLETE = "root_complete"
    CONVERGENCE = "convergence"
    NO_READY_TASKS = "no_ready_tasks"
    BUDGET_EXHAUSTED = "budget_exhausted"


class SignalFreshness(Enum):
    """Whether iteration signals are trustworthy for plateau tracking."""

    FRESH = "fresh"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class TerminationResult:
    """Presence means 'should terminate'; callers return None when continuing."""

    reason: TerminationReason
    details: str


@dataclass(slots=True)
class BudgetManager:
    """Mutable budget tracker with convergence-accelerated pressure.

    Owns all termination logic: hard limits (token/wall-clock), soft
    budget (pressure curve), convergence tracking, and root-complete.
    Single interface: ``should_terminate(elapsed_s, root_status, signals?)``
    """

    budget_iterations: int
    wall_clock_s: float
    budget_alpha: float = 4.0
    min_iterations_before_convergence: int = 5
    convergence_weight: float = 0.3
    convergence_term_threshold: float = 0.82
    plateau_window: int = 3
    plateau_std_threshold: float = 0.03
    plateau_min_level: float = 0.60
    tokens_spent: int = 0
    iterations_completed: int = 0
    convergence: float = 0.0
    elapsed_s: float = 0.0
    consecutive_zero_yield: int = 0
    nli_coverage: float = 0.0
    _psi_over_threshold: int = field(default=0, repr=False)
    _quality_tracker: ConvergenceTracker = field(init=False, repr=False)

    @classmethod
    def from_config(cls, tc: TerminationConfig) -> BudgetManager:
        """Construct from a TerminationConfig, avoiding field-by-field copy."""
        return cls(
            budget_iterations=tc.budget_iterations,
            wall_clock_s=tc.wall_clock_timeout_s,
            budget_alpha=tc.budget_alpha,
            min_iterations_before_convergence=tc.min_iterations_before_convergence,
            convergence_weight=tc.convergence_weight,
            convergence_term_threshold=tc.convergence_term_threshold,
            plateau_window=tc.plateau_window,
            plateau_std_threshold=tc.plateau_std_threshold,
            plateau_min_level=tc.plateau_min_level,
        )

    def __post_init__(self) -> None:
        if self.budget_iterations < 1:
            raise ValueError("budget_iterations must be >= 1")
        self._quality_tracker = ConvergenceTracker()

    @property
    def resource_progress(self) -> float:
        """Bottleneck resource progress — max of iteration and clock fractions."""
        iter_progress = self.iterations_completed / max(1, self.budget_iterations)
        clock_progress = self.elapsed_s / max(1.0, self.wall_clock_s)
        return max(0.0, min(1.0, max(iter_progress, clock_progress)))

    @property
    def progress(self) -> float:
        """Convergence-accelerated progress toward budget exhaustion."""
        r = self.resource_progress
        return max(0.0, min(1.0, r + self.convergence_weight * (1.0 - r) * self.convergence))

    @property
    def pressure(self) -> float:
        """Continuous budget pressure via exponential horizon curve."""
        return budget_horizon(self.progress, self.budget_alpha)

    _OOM_SAFETY_FACTOR: float = 2.0
    """Hard safety cap at 2.0x budget — only for catastrophic runaway prevention.

    Pushed far from the soft budget horizon so smooth algebra curves
    control behavior in all typical scenarios.
    """

    _PSI_RESOURCE_THRESHOLD: float = 0.95
    """Soft-gate onset for resource exhaustion urgency.
    At 95% resource progress, urgency ramps toward 1.0. Steep temperature
    (12.0) ensures near-zero contribution below 90%."""

    _PSI_RESOURCE_TEMPERATURE: float = 12.0
    """Sigmoid steepness for resource urgency gate."""

    _PSI_PRESSURE_THRESHOLD: float = 0.85
    """Soft-gate onset for budget pressure urgency.
    Pressure (from exponential horizon curve) above 85% triggers urgency."""

    _PSI_PRESSURE_TEMPERATURE: float = 8.0
    """Sigmoid steepness for pressure urgency gate."""

    _PSI_ITER_READINESS_TEMPERATURE: float = 4.0
    """Sigmoid steepness for iteration readiness gate.
    Gradual ramp around min_iterations - 0.5."""

    _PSI_NLI_GATE_THRESHOLD: float = 0.4
    """Minimum NLI coverage before convergence signal is trusted.
    Below 40% NLI coverage, the graph is too unenriched to judge quality."""

    _PSI_NLI_GATE_TEMPERATURE: float = 8.0
    """Sigmoid steepness for NLI coverage gate."""

    _PSI_NLI_GATE_FLOOR: float = 0.3
    """Minimum weight for convergence/pressure even at zero NLI coverage.
    Prevents complete signal suppression during early iterations."""

    _PSI_QUALITY_GATE_THRESHOLD: float = 0.10
    """Convergence × plateau product below which pressure is attenuated.
    Prevents time pressure from terminating low-quality sessions."""

    _PSI_QUALITY_GATE_TEMPERATURE: float = 15.0
    """Steep sigmoid for quality gate — sharp transition at threshold."""

    def should_terminate(
        self,
        elapsed_s: float,
        root_status: TaskStatus,
        signals: IterationSignals = INITIAL_SIGNALS,
        *,
        freshness: SignalFreshness = SignalFreshness.FRESH,
    ) -> TerminationResult | None:
        """Single termination authority. All signals flow through psi.

        Resource exhaustion (iteration count and wall-clock) feeds into
        pressure_urgency via steep soft_gate — the agent decelerates
        smoothly instead of hitting a cliff. Only a 2.0x OOM safety cap
        remains as a hard stop.

        ``freshness=STALE`` prevents stale signals from a failed
        iteration from being recorded in the plateau tracker.
        """
        from lethe.graph.schema import TaskStatus

        self.elapsed_s = elapsed_s

        if root_status is TaskStatus.DONE:
            return TerminationResult(
                TerminationReason.ROOT_COMPLETE,
                "Root task completed",
            )

        oom_cap = self._OOM_SAFETY_FACTOR
        if elapsed_s >= self.wall_clock_s * oom_cap:
            return TerminationResult(
                TerminationReason.WALL_CLOCK_TIMEOUT,
                f"OOM safety cap: {elapsed_s:.0f}s/{self.wall_clock_s:.0f}s",
            )

        iter_hard_cap = int(self.budget_iterations * oom_cap)
        if self.iterations_completed >= iter_hard_cap:
            return TerminationResult(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Hard iteration cap: {self.iterations_completed}/{iter_hard_cap}",
            )

        score = self._compute_convergence(signals, freshness=freshness)
        if freshness is SignalFreshness.FRESH:
            self.convergence = clamp01(score)

        resource_urgency = soft_gate(
            self.resource_progress,
            threshold=self._PSI_RESOURCE_THRESHOLD,
            temperature=self._PSI_RESOURCE_TEMPERATURE,
        )
        base_pressure_urgency = soft_gate(
            self.pressure,
            threshold=self._PSI_PRESSURE_THRESHOLD,
            temperature=self._PSI_PRESSURE_TEMPERATURE,
        )
        pressure_urgency = clamp01(max(base_pressure_urgency, resource_urgency))

        iter_readiness = soft_gate(
            float(self.iterations_completed),
            threshold=float(self.min_iterations_before_convergence) - 0.5,
            temperature=self._PSI_ITER_READINESS_TEMPERATURE,
        )
        plateau = self._quality_tracker.plateau_signal(
            window=self.plateau_window,
            threshold=self.plateau_std_threshold,
            min_level=self.plateau_min_level,
        )

        nli_gate = soft_gate(
            self.nli_coverage,
            threshold=self._PSI_NLI_GATE_THRESHOLD,
            temperature=self._PSI_NLI_GATE_TEMPERATURE,
        )
        nli_floor = self._PSI_NLI_GATE_FLOOR
        conv_signal = (
            self.convergence
            * plateau
            * iter_readiness
            * (nli_floor + (1.0 - nli_floor) * nli_gate)
        )

        quality_convergence = self.convergence * plateau
        quality_gate = soft_gate(
            quality_convergence,
            threshold=self._PSI_QUALITY_GATE_THRESHOLD,
            temperature=self._PSI_QUALITY_GATE_TEMPERATURE,
        )
        effective_pressure = (
            pressure_urgency * iter_readiness * (nli_floor + (1.0 - nli_floor) * quality_gate)
        )
        psi = 1.0 - (1.0 - conv_signal) * (1.0 - effective_pressure)

        log.info(
            "PSI: %.3f [conv=%.3f plat=%.3f press=%.3f q_gate=%.3f iter_rdy=%.3f nli=%.2f] "
            "ga=%.3f stab=%.3f zy=%d",
            psi,
            self.convergence,
            plateau,
            pressure_urgency,
            quality_gate,
            iter_readiness,
            self.nli_coverage,
            signals.goal_alignment,
            signals.stability_ema,
            self.consecutive_zero_yield,
        )

        if psi > self.convergence_term_threshold:
            self._psi_over_threshold += 1
            if self._psi_over_threshold >= 2:
                log.info(
                    "BUDGET_TERM: psi=%.3f conv=%.3f plateau=%.3f pressure=%.3f iter=%d",
                    psi,
                    self.convergence,
                    plateau,
                    self.pressure,
                    self.iterations_completed,
                )
                return TerminationResult(
                    TerminationReason.CONVERGENCE,
                    f"Converged: psi={psi:.4f} "
                    f"(conv={self.convergence:.3f} plateau={plateau:.3f} "
                    f"pressure={self.pressure:.3f}) "
                    f"after {self.iterations_completed} iterations",
                )
        else:
            self._psi_over_threshold = 0

        if (
            self.resource_progress >= 1.0
            and self.consecutive_zero_yield >= self._EXHAUSTION_ZERO_YIELD_THRESHOLD
            and self.iterations_completed >= self.min_iterations_before_convergence
        ):
            log.info(
                "BUDGET_EXHAUSTED: resource_progress=%.2f zy=%d psi=%.3f iter=%d — "
                "budget fully spent with repeated zero-yield iterations",
                self.resource_progress,
                self.consecutive_zero_yield,
                psi,
                self.iterations_completed,
            )
            return TerminationResult(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Budget exhausted with {self.consecutive_zero_yield} consecutive "
                f"zero-yield iterations (psi={psi:.3f}, iter={self.iterations_completed})",
            )

        return None

    _EXHAUSTION_ZERO_YIELD_THRESHOLD: int = 4
    """Consecutive zero-yield iterations at 100% budget before forced termination.

    When the budget is fully spent (resource_progress >= 1.0) and the system
    has produced no new evidence for 4+ consecutive iterations, terminate
    regardless of PSI. This prevents the system from looping indefinitely
    when the quality gate blocks pressure contribution (e.g. stale signals
    cause low plateau, which keeps quality_gate low, which prevents PSI
    from reaching the termination threshold).
    """

    _ZERO_YIELD_BOOST: float = 0.08
    """Convergence boost per consecutive zero-yield iteration.

    Prevents infinite search loops when tool calls stop producing new
    evidence. Accumulates: 3 consecutive → +0.24 convergence lift.
    """

    _ZERO_YIELD_GA_FLOOR: float = 0.70
    """Minimum goal alignment before zero-yield boost can apply.

    Prevents premature convergence when the agent hasn't found substantive
    evidence yet — zero-yield should only accelerate convergence when we
    already have quality evidence (GA >= 0.70). Below this, repeated search
    failure signals a need for query reformulation, not termination.
    """

    _ZERO_YIELD_STAB_FLOOR: float = 0.30
    """Minimum stability before zero-yield boost can apply."""

    _ZERO_YIELD_MAX_CONSECUTIVE: int = 3
    """Saturating cap on consecutive zero-yield iterations for boost."""

    _NOVELTY_BRAKE_THRESHOLD: float = 0.70
    """When novelty exceeds this, convergence is attenuated.

    High novelty means new content is still being discovered at a
    significant rate. Converging while novelty is above 70% risks
    terminating before the evidence landscape is adequately explored.
    """

    _NOVELTY_BRAKE_TEMPERATURE: float = 10.0
    """Steepness of the novelty brake sigmoid."""

    _STABILITY_RELEASE_THRESHOLD: float = 0.88
    """Stability EMA above which novelty brake begins to release.

    When the evidence embedding space has stabilized (stability_ema > 0.88),
    high novelty is a structural artifact of computing cosine distance against
    a large, diverse corpus — not an indicator of active discovery. The brake
    releases proportionally to stability confidence above this threshold.
    Lowered from 0.95 to 0.88: production runs show stab plateaus at 0.87-0.96;
    the prior threshold only activated near the top of that range, leaving
    the brake at full strength for cold-start runs that plateau around 0.90.
    """

    _STABILITY_RELEASE_FACTOR: float = 0.90
    """Maximum fraction of novelty brake suppression to release under
    high stability. At stability=1.0: up to 90% of the brake's effect
    is removed. Prevents the brake from permanently stalling convergence
    in large corpora where baseline novelty floors at ~0.75-0.80.
    Raised from 0.70 to 0.90: at 100K evidence with stab=1.0 and
    nov=0.869, the 0.70 factor produced brake=0.663 which capped
    PSI at 0.806 — permanently below the 0.82 termination threshold.
    Sessions ran to wall_clock_timeout (15636s) wasting 6000s+ of GPU.
    With 0.90 the brake relaxes to ~0.81, letting convergence drive
    termination within 8-10 iters as designed."""

    def _compute_convergence(
        self,
        signals: IterationSignals,
        *,
        freshness: SignalFreshness = SignalFreshness.FRESH,
    ) -> float:
        """Compute convergence score with quality-gated zero-yield boost.

        Zero-yield boost scales smoothly with both evidence quality
        (GA × stability gates) and consecutive count (saturating at
        ``_ZERO_YIELD_MAX_CONSECUTIVE``). Quality gate uses ``soft_gate``
        so the transition is smooth rather than discontinuous.

        A **novelty brake** attenuates convergence when novelty is high
        (>0.70). This prevents premature convergence when the system is
        still discovering fundamentally new evidence: stable-but-mediocre
        GA should not signal convergence when exploration is fruitful.

        The brake is only applied after iteration 2: on iteration 1,
        novelty=1.0 is a structural artifact (no prior evidence to compare)
        not a meaningful signal. Applying it crushes convergence tracking
        for no informational benefit.

        The *quality tracker* records unbraked scores separately from the
        braked convergence tracker.  Plateau detection uses the quality
        tracker so that embedding-space stabilisation is detected even
        while the novelty brake suppresses the braked scores.
        """
        score = convergence_score(
            goal_alignment=signals.goal_alignment,
            temporal_quality=signals.stability_ema,
            weights=CONVERGENCE_WEIGHTS,
        )
        unbraked_score = score
        if signals.novelty > self._NOVELTY_BRAKE_THRESHOLD and self.iterations_completed >= 2:
            raw_brake = 1.0 - soft_gate(
                signals.novelty,
                self._NOVELTY_BRAKE_THRESHOLD,
                self._NOVELTY_BRAKE_TEMPERATURE,
            )
            stability_release = soft_gate(
                signals.stability_ema,
                self._STABILITY_RELEASE_THRESHOLD,
                temperature=15.0,
            )
            novelty_brake = raw_brake + (
                (1.0 - raw_brake) * stability_release * self._STABILITY_RELEASE_FACTOR
            )
            score *= novelty_brake
            log.debug(
                "CONV_NOVELTY_BRAKE: novelty=%.3f raw_brake=%.3f stab_release=%.3f "
                "effective_brake=%.3f score_attenuated=%.3f unbraked=%.3f",
                signals.novelty,
                raw_brake,
                stability_release,
                novelty_brake,
                score,
                unbraked_score,
            )
        if self.consecutive_zero_yield > 0:
            ga_gate = soft_gate(
                signals.goal_alignment, self._ZERO_YIELD_GA_FLOOR, temperature=15.0
            )
            stab_gate = soft_gate(
                signals.stability_ema, self._ZERO_YIELD_STAB_FLOOR, temperature=15.0
            )
            quality_factor = ga_gate * stab_gate
            effective_zy = min(self.consecutive_zero_yield, self._ZERO_YIELD_MAX_CONSECUTIVE)
            boost = self._ZERO_YIELD_BOOST * effective_zy * quality_factor
            score = clamp01(score + boost)
            unbraked_score = clamp01(unbraked_score + boost)
            log.debug(
                "CONV_ZERO_YIELD_BOOST: consecutive=%d effective=%d "
                "ga=%.3f stab=%.3f q_factor=%.3f boost=%.3f score=%.3f",
                self.consecutive_zero_yield,
                effective_zy,
                signals.goal_alignment,
                signals.stability_ema,
                quality_factor,
                boost,
                score,
            )
        if freshness is SignalFreshness.FRESH:
            self._quality_tracker.record(unbraked_score)
        return score

    def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Record tokens from one LLM call."""
        self.tokens_spent += prompt_tokens + completion_tokens

    def record_zero_yield(self, zero_yield_calls: int, evidence_delta: int) -> None:
        """Update consecutive zero-yield counter.

        Resets to 0 when the iteration produced any new evidence.
        Only increments when tool calls were actually attempted but
        produced no evidence. Task-management iterations (Create/Update
        with no tool calls) are not counted as zero-yield -- they're
        productive planning, not failed research.
        """
        if evidence_delta > 0:
            self.consecutive_zero_yield = 0
        elif zero_yield_calls > 0:
            self.consecutive_zero_yield += 1

    def complete_iteration(self) -> None:
        """Mark one logical iteration as done."""
        self.iterations_completed += 1

    def adjust_thinking_budget(
        self,
        base_budget: int,
        thinking_config: ThinkingBudgetConfig,
    ) -> int:
        """Continuous thinking budget interpolation from pressure."""
        reduction = self.pressure * (base_budget - thinking_config.min_tokens)
        return max(thinking_config.min_tokens, int(base_budget - reduction))

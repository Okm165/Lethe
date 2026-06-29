"""Iteration budget tracking, convergence, and termination.

Single authority for "should we stop?" Tracks iterations, wall-clock
time, and convergence signal. Budget pressure is a continuous scalar
from ``embed.spectral.budget_horizon(progress)``.

Hard safety: 2.0× OOM wall-clock cap (catastrophic runaway only).
Smooth termination: resource exhaustion feeds into ψ via soft_gate.
Convergence: embedding subspace plateau + pressure urgency → unified ψ exit.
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
    _conv_tracker: ConvergenceTracker = field(init=False, repr=False)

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
        self._conv_tracker = ConvergenceTracker()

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

        score = self._compute_convergence(signals, freshness=freshness)
        self.convergence = clamp01(score)

        resource_urgency = soft_gate(self.resource_progress, threshold=0.95, temperature=12.0)
        base_pressure_urgency = soft_gate(self.pressure, threshold=0.85, temperature=8.0)
        pressure_urgency = clamp01(max(base_pressure_urgency, resource_urgency))

        iter_readiness = soft_gate(
            float(self.iterations_completed),
            threshold=float(self.min_iterations_before_convergence) - 0.5,
            temperature=4.0,
        )
        plateau = self._conv_tracker.plateau_signal(
            window=self.plateau_window,
            threshold=self.plateau_std_threshold,
            min_level=self.plateau_min_level,
        )
        conv_signal = self.convergence * plateau * iter_readiness
        psi = 1.0 - (1.0 - conv_signal) * (1.0 - pressure_urgency * iter_readiness)

        log.info(
            "PSI: %.3f [conv=%.3f plat=%.3f press=%.3f iter_rdy=%.3f] ga=%.3f stab=%.3f zy=%d",
            psi,
            self.convergence,
            plateau,
            pressure_urgency,
            iter_readiness,
            signals.goal_alignment,
            signals.stability_ema,
            self.consecutive_zero_yield,
        )

        if psi > self.convergence_term_threshold:
            quality_convergence = self.convergence * plateau
            budget_exhausted = self.iterations_completed >= self.budget_iterations
            pressure_dominant = (
                pressure_urgency > 0.5 and quality_convergence < 0.15 and not budget_exhausted
            )
            if pressure_dominant:
                log.warning(
                    "PSI_PRESSURE_GUARD: psi=%.3f but convergence weak (%.3f) "
                    "and pressure dominant (%.3f) — deferring termination",
                    psi,
                    quality_convergence,
                    pressure_urgency,
                )
            else:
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

        return None

    _ZERO_YIELD_BOOST: float = 0.08
    """Convergence boost per consecutive zero-yield iteration.

    Prevents infinite search loops when tool calls stop producing new
    evidence. Accumulates: 3 consecutive → +0.24 convergence lift.
    """

    _ZERO_YIELD_GA_FLOOR: float = 0.70
    """Minimum goal alignment before zero-yield boost can apply.

    Prevents premature convergence when the agent hasn't found substantive
    evidence yet — zero-yield should only accelerate convergence when we
    already have quality evidence (GA > 0.70). Below this, repeated search
    failure signals a need for query reformulation, not termination.
    """

    def _compute_convergence(
        self,
        signals: IterationSignals,
        *,
        freshness: SignalFreshness = SignalFreshness.FRESH,
    ) -> float:
        """Compute convergence score with quality-gated zero-yield boost.

        Zero-yield boost only applies when goal_alignment >= 0.35 AND
        stability_ema >= 0.3, preventing premature convergence on
        unfound evidence. Boost is capped at 3 consecutive iterations.
        """
        score = convergence_score(
            goal_alignment=signals.goal_alignment,
            temporal_quality=signals.stability_ema,
            weights=CONVERGENCE_WEIGHTS,
        )
        if self.consecutive_zero_yield > 0:
            quality_ok = (
                signals.goal_alignment >= self._ZERO_YIELD_GA_FLOOR
                and signals.stability_ema >= 0.3
            )
            effective_zy = min(self.consecutive_zero_yield, 3)
            boost = self._ZERO_YIELD_BOOST * effective_zy if quality_ok else 0.0
            score = clamp01(score + boost)
            log.debug(
                "CONV_ZERO_YIELD_BOOST: consecutive=%d effective=%d "
                "ga=%.3f stab=%.3f quality_ok=%s boost=%.3f score=%.3f",
                self.consecutive_zero_yield,
                effective_zy,
                signals.goal_alignment,
                signals.stability_ema,
                quality_ok,
                boost,
                score,
            )
        if freshness is SignalFreshness.FRESH:
            self._conv_tracker.record(score)
        return score

    def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Record tokens from one LLM call."""
        self.tokens_spent += prompt_tokens + completion_tokens

    def record_zero_yield(self, zero_yield_calls: int, evidence_delta: int) -> None:
        """Update consecutive zero-yield counter.

        Resets to 0 when the iteration produced any new evidence.
        Increments when tool calls produced no evidence, OR when no
        tool calls were emitted at all (task-management-only stall).
        """
        if evidence_delta > 0:
            self.consecutive_zero_yield = 0
        elif zero_yield_calls > 0 or self.iterations_completed >= 3:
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

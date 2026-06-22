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

    BUDGET_EXHAUSTED = "budget_exhausted"
    WALL_CLOCK_TIMEOUT = "wall_clock_timeout"
    ROOT_COMPLETE = "root_complete"
    CONVERGENCE = "convergence"


class TerminationResult:
    """Presence means 'should terminate'; callers return None when continuing."""

    __slots__ = ("reason", "details")

    def __init__(self, reason: TerminationReason, details: str) -> None:
        self.reason = reason
        self.details = details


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
    min_iterations_before_convergence: int = 3
    convergence_weight: float = 0.3
    convergence_term_threshold: float = 0.55
    plateau_window: int = 3
    plateau_std_threshold: float = 0.03
    plateau_min_level: float = 0.60
    tokens_spent: int = 0
    iterations_completed: int = 0
    convergence: float = 0.0
    elapsed_s: float = 0.0
    _conv_tracker: ConvergenceTracker = field(init=False, repr=False)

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
        zero_yield_calls: int = 0,
    ) -> TerminationResult | None:
        """Single termination authority. All signals flow through psi.

        Token and wall-clock exhaustion feed into pressure_urgency via
        steep soft_gate — the agent decelerates smoothly instead of
        hitting a cliff. Only a 2.0x OOM safety cap remains as a hard stop.

        zero_yield_calls: consecutive tool calls that produced no new evidence.
        Logged for diagnostics; does not affect convergence (zero-yield
        often reflects transient failures, not evidence exhaustion).
        """
        from lethe.graph.schema import TaskStatus as _TS

        self.elapsed_s = elapsed_s

        if root_status is _TS.DONE:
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

        score = self._compute_convergence(signals)
        self.convergence = clamp01(score)

        log.debug(
            "BUDGET_CHECK: iter=%d progress=%.3f pressure=%.3f conv=%.3f zy=%d",
            self.iterations_completed,
            self.progress,
            self.pressure,
            self.convergence,
            zero_yield_calls,
        )

        # Token/clock exhaustion feed into pressure_urgency via steep soft_gate
        # instead of hard L1 stops — agent decelerates smoothly
        token_urgency = soft_gate(self.resource_progress, threshold=0.95, temperature=12.0)
        base_pressure_urgency = soft_gate(self.pressure, threshold=0.85, temperature=8.0)
        pressure_urgency = clamp01(max(base_pressure_urgency, token_urgency))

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

        if psi > self.convergence_term_threshold:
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

    def _compute_convergence(self, signals: IterationSignals) -> float:
        """Compute convergence score and record in tracker.

        Fields default to 0.0 (algebraic prior), eliminating NaN guards.
        Plateau detector gets continuous data from iteration 1.
        """
        score = convergence_score(
            goal_alignment=signals.goal_alignment,
            temporal_quality=signals.stability_ema,
            weights=CONVERGENCE_WEIGHTS,
        )
        self._conv_tracker.record(score)
        return score

    def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Record tokens from one LLM call."""
        self.tokens_spent += prompt_tokens + completion_tokens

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

    @classmethod
    def from_config(cls, config: TerminationConfig) -> BudgetManager:
        """Construct from root config sections."""
        return cls(
            budget_iterations=config.budget_iterations,
            wall_clock_s=config.wall_clock_timeout_s,
            budget_alpha=config.budget_alpha,
            min_iterations_before_convergence=config.min_iterations_before_convergence,
            convergence_weight=config.convergence_weight,
            convergence_term_threshold=config.convergence_term_threshold,
            plateau_window=config.plateau_window,
            plateau_std_threshold=config.plateau_std_threshold,
            plateau_min_level=config.plateau_min_level,
        )

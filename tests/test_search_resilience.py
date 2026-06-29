"""Tests for search subsystem resilience — circuit breaker, discovery gating,
convergence under failure pressure, and waste termination.

These tests verify that the search pipeline degrades gracefully when
upstream engines are rate-limited or down, rather than amplifying
failures via unbounded retry storms.
"""

from __future__ import annotations

import numpy as np
import pytest

from lethe.config.config import SearchConfig
from lethe.search.engine import (
    _build_suggestion_pool,
    _convergence_step,
    _generate_reformulations,
    _init_convergence_state,
    _rank_suggestions_by_ga,
)
from lethe.search.provider import (
    _CIRCUIT_OPEN_THRESHOLD,
    _CIRCUIT_PROBE_INTERVAL_S,
    SearXNGProvider,
)

DIM = 8
rng = np.random.default_rng(42)


def _emb(*vals: float) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for i, x in enumerate(vals):
        if i < DIM:
            v[i] = x
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _rand_emb() -> np.ndarray:
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / float(np.linalg.norm(v))


class TestCircuitBreaker:
    """SearXNGProvider circuit breaker behavior."""

    def test_circuit_closed_initially(self) -> None:
        from lethe.config.config import SearXNGConfig

        provider = SearXNGProvider(SearXNGConfig(base_url="http://invalid:1"))
        assert not provider.is_circuit_open

    def test_circuit_opens_after_threshold(self) -> None:
        from lethe.config.config import SearXNGConfig

        provider = SearXNGProvider(SearXNGConfig(base_url="http://invalid:1"))
        for _ in range(_CIRCUIT_OPEN_THRESHOLD):
            provider._update_backoff(all_down=True)
        assert provider.is_circuit_open

    def test_circuit_resets_on_success(self) -> None:
        from lethe.config.config import SearXNGConfig

        provider = SearXNGProvider(SearXNGConfig(base_url="http://invalid:1"))
        for _ in range(_CIRCUIT_OPEN_THRESHOLD + 2):
            provider._update_backoff(all_down=True)
        assert provider.is_circuit_open
        provider._update_backoff(all_down=False)
        assert not provider.is_circuit_open

    @pytest.mark.asyncio
    async def test_search_short_circuits_when_open(self) -> None:
        """search() returns empty immediately when circuit is open."""
        import time

        from lethe.config.config import SearXNGConfig

        provider = SearXNGProvider(SearXNGConfig(base_url="http://invalid:1"))
        for _ in range(_CIRCUIT_OPEN_THRESHOLD):
            provider._update_backoff(all_down=True)
        assert provider.is_circuit_open
        provider._last_probe_time = time.monotonic()
        hits, suggestions = await provider.search("test query")
        assert hits == ()
        assert suggestions == ()

    @pytest.mark.asyncio
    async def test_search_does_not_increment_counter_on_skip(self) -> None:
        """Short-circuited search must NOT increment all-down counter
        (self-reinforcing circuit breaker prevented recovery)."""
        import time

        from lethe.config.config import SearXNGConfig

        provider = SearXNGProvider(SearXNGConfig(base_url="http://invalid:1"))
        for _ in range(_CIRCUIT_OPEN_THRESHOLD):
            provider._update_backoff(all_down=True)
        provider._last_probe_time = time.monotonic()
        prev = provider._consecutive_all_down
        await provider.search("q")
        assert provider._consecutive_all_down == prev

    @pytest.mark.asyncio
    async def test_circuit_probe_allows_query_after_interval(self) -> None:
        """After probe interval, circuit allows one query through."""
        import time

        from lethe.config.config import SearXNGConfig

        provider = SearXNGProvider(SearXNGConfig(base_url="http://invalid:1"))
        for _ in range(_CIRCUIT_OPEN_THRESHOLD):
            provider._update_backoff(all_down=True)
        assert provider.is_circuit_open
        provider._last_probe_time = time.monotonic() - _CIRCUIT_PROBE_INTERVAL_S - 1
        _, _ = await provider.search("probe test")
        assert provider._last_probe_time > 0


class TestSuggestionPool:
    """_build_suggestion_pool: suggestion diversity and bounds."""

    def test_always_includes_original_query(self) -> None:
        pool = _build_suggestion_pool("quantum computing", ())
        assert pool[0] == "quantum computing"

    def test_includes_external_suggestions(self) -> None:
        pool = _build_suggestion_pool("quantum computing", ("qubits explained",))
        assert "qubits explained" in pool

    def test_no_domain_pollution_in_queries(self) -> None:
        pool = _build_suggestion_pool("quantum computing", ())
        for item in pool:
            assert ".com" not in item or '"' in item

    def test_deduplication(self) -> None:
        pool = _build_suggestion_pool(
            "quantum computing",
            ("quantum computing", "QUANTUM COMPUTING"),
        )
        lower_pool = [s.lower() for s in pool]
        assert len(lower_pool) == len(set(lower_pool))

    def test_generates_reformulations(self) -> None:
        pool = _build_suggestion_pool("quantum computing", ())
        has_overview = any("overview" in s for s in pool)
        has_quoted = any('"' in s for s in pool)
        assert has_overview
        assert has_quoted


class TestReformulations:
    """_generate_reformulations: synthetic query diversity."""

    def test_generates_known_suffixes(self) -> None:
        collected: list[str] = []
        _generate_reformulations("quantum computing", collected.append)
        texts = " ".join(collected).lower()
        assert "overview" in texts
        assert '"' in texts

    def test_exact_match_variant(self) -> None:
        collected: list[str] = []
        _generate_reformulations("quantum computing basics", collected.append)
        has_quoted = any(s.startswith('"') for s in collected)
        assert has_quoted

    def test_short_query_produces_variants(self) -> None:
        collected: list[str] = []
        _generate_reformulations("AI", collected.append)
        assert len(collected) >= 2

    def test_long_query_produces_variants(self) -> None:
        collected: list[str] = []
        _generate_reformulations(
            "quantum computing superposition entanglement qubits",
            collected.append,
        )
        assert len(collected) >= 2
        has_overview = any("overview" in s for s in collected)
        assert has_overview


class TestSuggestionRanking:
    """_rank_suggestions_by_ga: GA-based ordering without hard drops."""

    def test_highest_ga_first(self) -> None:
        suggestions = ("far away", "very close", "medium")
        goal = _emb(1, 0, 0, 0)
        embs = np.stack([_emb(-1, 0, 0, 0), _emb(1, 0, 0, 0), _emb(0.5, 0.5, 0, 0)])
        ranked = _rank_suggestions_by_ga(suggestions, embs, goal)
        assert ranked[0] == "very close"

    def test_empty_suggestions(self) -> None:
        goal = _emb(1, 0, 0, 0)
        ranked = _rank_suggestions_by_ga((), np.empty((0, DIM), dtype=np.float32), goal)
        assert ranked == ()

    def test_preserves_all_suggestions(self) -> None:
        suggestions = ("a", "b", "c")
        embs = np.stack([_rand_emb() for _ in range(3)])
        goal = _rand_emb()
        ranked = _rank_suggestions_by_ga(suggestions, embs, goal)
        assert set(ranked) == set(suggestions)


class TestWasteTermination:
    """Convergence step under high failure rates."""

    def test_waste_pressure_activates_after_min_attempts(self) -> None:
        config = SearchConfig()
        state = _init_convergence_state()
        psi_low_attempts = 0.0
        psi_high_fail = 0.0

        for i in range(5):
            psi_low_attempts, _ = _convergence_step(
                state,
                page_novelty=0.5,
                page_ga=0.5,
                page_gas=np.array([0.5] * (i + 1), dtype=np.float32),
                n_pages=i + 1,
                n_attempted=5,
                n_failed=5,
                n_skipped=0,
                elapsed_s=1.0,
                time_budget_s=1e18,
                session_pressure=0.0,
                config=config,
            )

        state2 = _init_convergence_state()
        for i in range(5):
            psi_high_fail, _ = _convergence_step(
                state2,
                page_novelty=0.5,
                page_ga=0.5,
                page_gas=np.array([0.5] * (i + 1), dtype=np.float32),
                n_pages=i + 1,
                n_attempted=50,
                n_failed=50,
                n_skipped=0,
                elapsed_s=1.0,
                time_budget_s=1e18,
                session_pressure=0.0,
                config=config,
            )

        assert psi_high_fail > psi_low_attempts

    def test_session_pressure_contributes_to_termination(self) -> None:
        config = SearchConfig()
        state1 = _init_convergence_state()
        state2 = _init_convergence_state()

        psi_no_pressure, _ = _convergence_step(
            state1,
            page_novelty=0.5,
            page_ga=0.5,
            page_gas=np.array([0.5], dtype=np.float32),
            n_pages=1,
            n_attempted=1,
            n_failed=0,
            n_skipped=0,
            elapsed_s=1.0,
            time_budget_s=1e18,
            session_pressure=0.0,
            config=config,
        )
        psi_high_pressure, _ = _convergence_step(
            state2,
            page_novelty=0.5,
            page_ga=0.5,
            page_gas=np.array([0.5], dtype=np.float32),
            n_pages=1,
            n_attempted=1,
            n_failed=0,
            n_skipped=0,
            elapsed_s=1.0,
            time_budget_s=1e18,
            session_pressure=0.95,
            config=config,
        )
        assert psi_high_pressure > psi_no_pressure


class TestConvergenceStepEdgeCases:
    """Edge cases in the research convergence pipeline."""

    def test_zero_novelty_drives_ig_down(self) -> None:
        config = SearchConfig()
        state = _init_convergence_state()
        for i in range(10):
            _convergence_step(
                state,
                page_novelty=0.0,
                page_ga=0.8,
                page_gas=np.array([0.8] * (i + 1), dtype=np.float32),
                n_pages=i + 1,
                n_attempted=i + 1,
                n_failed=0,
                n_skipped=0,
                elapsed_s=1.0,
                time_budget_s=1e18,
                session_pressure=0.0,
                config=config,
            )
        assert state.ig_ema.value < 0.05

    def test_recon_error_tracks_mean_ga(self) -> None:
        config = SearchConfig()
        state = _init_convergence_state()
        gas = np.array([0.9, 0.8, 0.85], dtype=np.float32)
        _convergence_step(
            state,
            page_novelty=0.5,
            page_ga=0.85,
            page_gas=gas,
            n_pages=3,
            n_attempted=3,
            n_failed=0,
            n_skipped=0,
            elapsed_s=1.0,
            time_budget_s=1e18,
            session_pressure=0.0,
            config=config,
        )
        expected_recon = 1.0 - float(gas.mean())
        assert abs(state.recon_error - expected_recon) < 1e-6

    def test_empty_gas_recon_error_one(self) -> None:
        config = SearchConfig()
        state = _init_convergence_state()
        _convergence_step(
            state,
            page_novelty=0.5,
            page_ga=0.5,
            page_gas=np.array([], dtype=np.float32),
            n_pages=1,
            n_attempted=1,
            n_failed=0,
            n_skipped=0,
            elapsed_s=1.0,
            time_budget_s=1e18,
            session_pressure=0.0,
            config=config,
        )
        assert state.recon_error == 1.0

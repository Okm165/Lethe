"""Tests for search/ package — core algorithmic contracts only."""

from __future__ import annotations

import numpy as np
import pytest

from lethe.config.config import SearchConfig
from lethe.search.adapters import FetchResult, normalize_url
from lethe.search.engine import (
    DiscoveredPage,
    RankedURL,
    _convergence_step,
    _init_convergence_state,
    _score_page,
)
from lethe.search.provider import SearchHit

DIM = 8
rng = np.random.default_rng(42)


def _emb(*vals: float) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for i, x in enumerate(vals):
        if i < DIM:
            v[i] = x
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def _rand_emb() -> np.ndarray:
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class TestScorePage:
    """_score_page: pure GA + novelty computation per fetched page."""

    def test_aligned_novel_page(self) -> None:
        goal = _emb(1, 0, 0, 0)
        page = _emb(1, 0.1, 0, 0)
        result = FetchResult(url="https://example.com", chunks=("content",), title="T")
        scored = _score_page(result, page, goal, np.empty((0, DIM), dtype=np.float32))
        assert scored.goal_alignment > 0.9
        assert scored.novelty > 0.9

    def test_redundant_page_low_novelty(self) -> None:
        goal = _emb(1, 0, 0, 0)
        page = _emb(1, 0, 0, 0)
        existing = page.reshape(1, -1)
        result = FetchResult(url="https://example.com", chunks=("content",), title="T")
        scored = _score_page(result, page, goal, existing)
        assert scored.novelty < 0.05

    def test_offtopic_page_low_ga(self) -> None:
        goal = _emb(1, 0, 0, 0)
        page = _emb(-1, 0, 0, 0)
        result = FetchResult(url="https://example.com", chunks=("content",), title="T")
        scored = _score_page(result, page, goal, np.empty((0, DIM), dtype=np.float32))
        assert scored.goal_alignment < 0.1

    def test_preserves_fetch_result_fields(self) -> None:
        goal = _emb(1, 0, 0, 0)
        page = _emb(1, 0, 0, 0)
        result = FetchResult(url="https://example.com/page", chunks=("a", "b"), title="Title")
        scored = _score_page(result, page, goal, np.empty((0, DIM), dtype=np.float32))
        assert scored.url == "https://example.com/page"
        assert scored.title == "Title"
        assert scored.chunks == ("a", "b")


class TestConvergenceStep:
    """_convergence_step: pure state-step with EMAs, ψ termination."""

    def test_first_step_no_termination(self) -> None:
        config = SearchConfig()
        state = _init_convergence_state()
        psi, reason = _convergence_step(
            state,
            page_novelty=0.5,
            page_ga=0.5,
            page_gas=np.array([0.9], dtype=np.float32),
            n_pages=1,
            n_attempted=1,
            n_failed=0,
            n_skipped=0,
            elapsed_s=1.0,
            time_budget_s=1e18,
            session_pressure=0.0,
            config=config,
        )
        assert reason is None
        assert psi < config.termination_psi_threshold

    def test_high_time_pressure_terminates(self) -> None:
        """Time pressure alone can trigger termination."""
        config = SearchConfig()
        state = _init_convergence_state()
        reason = None
        for i in range(5):
            gas = np.array([0.8] * (i + 1), dtype=np.float32)
            _, reason = _convergence_step(
                state,
                page_novelty=0.5,
                page_ga=0.5,
                page_gas=gas,
                n_pages=i + 1,
                n_attempted=i + 1,
                n_failed=0,
                n_skipped=0,
                elapsed_s=950.0,
                time_budget_s=1000.0,
                session_pressure=0.0,
                config=config,
            )
            if reason is not None:
                break
        assert reason is not None and reason.value == "pressure"

    def test_converges_on_exhausted_high_coverage(self) -> None:
        """Redundant pages at high coverage converge (not stall).

        High GA (good coverage) + zero novelty (evidence exhausted) drives
        IG saturation to 1.0 and the score to a stable high plateau. The
        only valid early exit is 'converged' — there is no stall path.
        """
        config = SearchConfig()
        state = _init_convergence_state()
        reason = None
        for i in range(50):
            gas = np.array([0.85] * (i + 1), dtype=np.float32)
            _, reason = _convergence_step(
                state,
                page_novelty=0.0,
                page_ga=0.85,
                page_gas=gas,
                n_pages=i + 1,
                n_attempted=i + 1,
                n_failed=0,
                n_skipped=0,
                elapsed_s=1.0,
                time_budget_s=1e18,
                session_pressure=0.0,
                config=config,
            )
            if reason is not None:
                break
        assert reason is not None and reason.value == "converged"

    def test_converges_on_moderate_plateau(self) -> None:
        """Stable moderate plateau converges without page budget.

        With cross-prefix embeddings GA saturates at ~0.5-0.7, so a healthy
        research plateau sits at a moderate level. When the score holds flat
        (the evidence is sufficient) the system must converge rather than
        keep fetching. Feeds a constant moderate signal and asserts an
        early 'converged' exit driven purely by convergence algebra.
        """
        config = SearchConfig()
        state = _init_convergence_state()
        reason = None
        fired_at = None
        for i in range(120):
            gas = np.array([0.55] * (i + 1), dtype=np.float32)
            _, reason = _convergence_step(
                state,
                page_novelty=0.3,
                page_ga=0.55,
                page_gas=gas,
                n_pages=i + 1,
                n_attempted=i + 1,
                n_failed=0,
                n_skipped=0,
                elapsed_s=1.0,
                time_budget_s=1e18,
                session_pressure=0.0,
                config=config,
            )
            if reason is not None:
                fired_at = i + 1
                break
        assert reason is not None and reason.value == "converged"
        assert fired_at is not None and fired_at < 120

    def test_low_coverage_does_not_converge(self) -> None:
        """Poor coverage never claims convergence — runs until exhaustion.

        With mediocre GA the score stays below the plateau level gate, so
        no convergence fires. Without page budget or time pressure, the
        research continues until all URLs are exhausted.
        """
        config = SearchConfig()
        state = _init_convergence_state()
        reason = None
        for i in range(50):
            gas = np.array([0.20] * (i + 1), dtype=np.float32)
            _, reason = _convergence_step(
                state,
                page_novelty=0.3,
                page_ga=0.20,
                page_gas=gas,
                n_pages=i + 1,
                n_attempted=i + 1,
                n_failed=0,
                n_skipped=0,
                elapsed_s=1.0,
                time_budget_s=1e18,
                session_pressure=0.0,
                config=config,
            )
            if reason is not None:
                break
        assert reason is None

    def test_init_state_defaults(self) -> None:
        state = _init_convergence_state()
        assert state.recon_error == 1.0
        assert state.ig_ema.value == 0.0


class TestNormalizeUrl:
    """normalize_url strips www, fragments, trailing slashes."""

    def test_strips_www(self) -> None:
        assert normalize_url("https://www.example.com/page") == "https://example.com/page"

    def test_strips_fragment(self) -> None:
        assert normalize_url("https://example.com/page#section") == "https://example.com/page"

    def test_strips_trailing_slash(self) -> None:
        assert normalize_url("https://example.com/page/") == "https://example.com/page"

    def test_lowercases_host(self) -> None:
        assert normalize_url("https://EXAMPLE.COM/Path") == "https://example.com/Path"

    def test_root_path(self) -> None:
        assert normalize_url("https://example.com") == "https://example.com/"


class TestSearchHitDefaults:
    """SearchHit construction with required fields."""

    def test_minimal_construction(self) -> None:
        hit = SearchHit(url="https://example.com", title="T", snippet="S")
        assert hit.url == "https://example.com"


class TestRankedURL:
    """RankedURL validates invariants at construction."""

    def test_valid_construction(self) -> None:
        r = RankedURL(url="https://example.com", ga=0.85)
        assert r.ga == pytest.approx(0.85)

    def test_empty_url_rejected(self) -> None:
        with pytest.raises(ValueError, match="url must not be empty"):
            RankedURL(url="", ga=0.5)


class TestDiscoveredPage:
    """DiscoveredPage validates invariants at construction."""

    def test_valid_construction(self) -> None:
        page = DiscoveredPage(
            url="https://example.com",
            title="Test",
            chunks=("content",),
            goal_alignment=0.7,
            novelty=0.3,
        )
        assert page.goal_alignment == pytest.approx(0.7)

    def test_empty_url_rejected(self) -> None:
        with pytest.raises(ValueError, match="url must not be empty"):
            DiscoveredPage(
                url="",
                title="Test",
                chunks=("content",),
                goal_alignment=0.7,
                novelty=0.3,
            )

    def test_empty_chunks_rejected(self) -> None:
        with pytest.raises(ValueError, match="chunks must not be empty"):
            DiscoveredPage(
                url="https://example.com",
                title="Test",
                chunks=(),
                goal_alignment=0.7,
                novelty=0.3,
            )

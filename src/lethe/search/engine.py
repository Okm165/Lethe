"""Research engine coordinator: zero-LLM continuous web research pipeline.

Orchestrates discover -> rank -> stream(fetch+embed) -> score -> converge
without any LLM calls. Shares convergence_score and smooth primitives with
the agentic loop but computes signals differently: IG saturation as leading
indicator, best-evidence GA as coverage, no SVD (n ≪ D in research).

Architecture:
    _score_page          — pure function: GA, novelty, IG
    _ConvergenceState    — mutable carry: ig_ema, conv_tracker, recon
    _convergence_step    — pure state-step: 3-signal convergence + ψ
    _discover_urls       — multi-query SearXNG discovery, GA ranking
    _stream_pages        — async generator: sliding window fetch+embed
    _fetch_and_embed     — I/O coroutine per URL
    research()           — async-for consumer driving _convergence_step
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

from lethe.chunk import compose_page_embedding
from lethe.config.config import SEARCH_CONVERGENCE_WEIGHTS, SearchConfig  # noqa: TCH001
from lethe.embed.batch_ops import novelty as _novelty
from lethe.embed.client import format_query_prompt
from lethe.embed.signals import EMATracker
from lethe.embed.smooth import budget_horizon, clamp01, soft_gate
from lethe.embed.spectral import (
    ConvergenceTracker,
    attention_weighted_ga,
    convergence_score,
)
from lethe.embed.static_ops import (
    batch_cosine_similarity,
    goal_alignment,
    normalize_cosine_batch,
)
from lethe.graph.evidence_ingest import clean_for_embedding
from lethe.graph.schema import EMPTY_EMBEDDING_2D, is_empty_embedding
from lethe.search.adapters import (
    FetchResult,
    is_fetchable_url,
    is_researchable_url,
    normalize_domain,
    normalize_url,
)
from lethe.search.provider import SearchHit, SearXNGProvider  # noqa: TCH001

log = logging.getLogger(__name__)

_MAX_EMBED_CHUNKS: Final = 24
"""Cap per-page chunks sent to the embedder.

Weight-decay (1/√(i+1)) renders later chunks negligible:
chunk 24 contributes only 20% of chunk 0. Keeping 24 instead of 64
cuts embed time ~3x while preserving >95% of the composed embedding
quality. GPU embedding (~14ms/item) handles 24 chunks per page easily.
See chunk.py:compose_page_embedding for the math.
"""


class _FetchSkip(Enum):
    """Non-success outcomes of _fetch_and_embed, distinguished for stats."""

    DOMAIN_SKIPPED = "domain_skipped"
    FAILED = "failed"


_WASTE_FAIL_SCALE: Final[float] = 0.8
"""Fail ratio → waste pressure scale. At 100% fail, waste_pressure = 0.8.
Feeds into smooth ψ termination — no hard abort paths.  Aggressive
enough that pure-failure sessions exit via ψ convergence after ~6-10
attempts, without needing heuristic cutoffs."""

_WASTE_MIN_ATTEMPTS: Final[int] = 6
"""Minimum attempted pages before waste_pressure activates.
Early activation (6) replaces the deleted hard abort paths — waste
flows into ψ alongside budget/convergence for smooth termination."""

_WASTE_SKIP_WEIGHT: Final[float] = 0.5
"""Domain-skip contribution to waste, relative to failure weight.
Skips reflect exhausted URL space (domain blocked by Tor), not transient
errors — half weight since the domain may work on retry next session."""

_RECON_GA_WINDOW: Final[int] = 8
"""Sliding window for recon error (recent pages only).
Uses most recent pages rather than full history: recent GA is a better
estimate of current exploration quality than lifetime average."""

_SESSION_PRESSURE_ALPHA: Final[float] = 2.0
"""Steepness for session-level pressure curve.
Lower than ``SearchConfig.budget_alpha`` (5.0) because session pressure
comes from the agent loop and already incorporates iteration progress."""

_DISCOVERY_GA_RATIO: Final[float] = 0.6
"""Discovery floor = ga_floor × this ratio.
Looser than chunk ingestion since URL titles are shorter and noisier."""

_PAGE_GA_OFFSET: Final[float] = 0.05
"""Page filter threshold = ga_floor + offset.
Slightly above chunk floor: a page centroid barely above the floor
will still produce many below-floor chunks after splitting."""


@dataclass(frozen=True, slots=True)
class RankedURL:
    """A search-engine URL ranked by goal alignment of its title+snippet."""

    url: str
    ga: float

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("RankedURL.url must not be empty")


@dataclass(frozen=True, slots=True)
class DiscoveredPage:
    """A fetched web page with pre-chunked content and convergence signals.

    goal_alignment and novelty drive the convergence step (and final
    GA-ranking); chunks/title/url feed evidence extraction downstream.
    chunk_embeddings carries pre-computed embeddings to avoid re-embedding
    at ingest time.
    """

    url: str
    title: str
    chunks: tuple[str, ...]
    goal_alignment: float
    novelty: float
    chunk_embeddings: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("DiscoveredPage.url must not be empty")
        if not self.chunks:
            raise ValueError("DiscoveredPage.chunks must not be empty")


@dataclass(frozen=True, slots=True)
class ResearchResult:
    """Final output of a web research session."""

    pages: tuple[DiscoveredPage, ...]


class _SessionEnd(Enum):
    """How a streaming research session ended."""

    ACTIVE = "active"
    TIME_ABORTED = "time_aborted"


@dataclass(slots=True)
class _SessionStats:
    """Per-research-session fetch statistics (mutable, not shared).

    ``skipped`` tracks domain skips separately from failures so
    waste_pressure can account for both: sessions where most URLs
    are domain-blocked should still terminate via ψ.
    """

    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    cancelled: int = 0
    end: _SessionEnd = _SessionEnd.ACTIVE


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Iterator

    from lethe.embed.client import EmbedClient
    from lethe.search.fetch import BoundedCrawlProvider

    _AddFn = Callable[[str], None]


def _build_suggestion_pool(
    query: str,
    search_suggestions: tuple[str, ...],
) -> tuple[str, ...]:
    """Build diverse suggestion pool from query, SearXNG suggestions,
    and synthetic reformulations.

    When SearXNG engines are rate-limited, external suggestions and results
    may be empty. Synthetic reformulations ensure the discovery phase always
    has enough diverse queries to populate the URL pool — independent of
    search engine cooperation.
    """
    seen: set[str] = set()
    out: list[str] = []

    def _add(s: str) -> None:
        key = s.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(s.strip())

    _add(query)
    for s in search_suggestions:
        _add(s)

    _generate_reformulations(query, _add)

    return tuple(out)


def _generate_reformulations(query: str, add: _AddFn) -> None:
    """Generate structural query variants (language/topic agnostic).

    Kept minimal — the LLM controls semantic intent via query phrasing,
    and discovery queries (from search suggestions) provide diversity.
    Only adds a truncated variant for very long queries.
    """
    words = query.split()
    if len(words) > 6:
        add(" ".join(words[:5]))


def _rank_suggestions_by_ga(
    suggestions: tuple[str, ...],
    embs: np.ndarray,
    goal_emb: np.ndarray,
) -> tuple[str, ...]:
    """Rank suggestions by goal-alignment without hard-dropping.

    Returns ALL suggestions sorted by descending GA. The caller caps
    the count via ``max_discovery_queries``; GA determines priority,
    not eligibility. Previous hard threshold (min_ga + relative_cutoff)
    dropped most synthetic reformulations, limiting expansion to ~3
    queries regardless of the configured ceiling of 10.
    """
    if not suggestions:
        return ()
    raw_gas = batch_cosine_similarity(embs, goal_emb)
    gas = normalize_cosine_batch(raw_gas)
    order = np.argsort(-gas)
    return tuple(suggestions[int(i)] for i in order)


def _score_page(
    result: FetchResult,
    page_emb: np.ndarray,
    goal_query_emb: np.ndarray,
    existing_embs: np.ndarray,
    *,
    chunk_embs: np.ndarray | None = None,
) -> DiscoveredPage:
    """Compute GA and novelty for a fetched page. Pure computation.

    The convergence step derives information gain H(novelty, GA) itself;
    storing it per page would duplicate that computation for no consumer.
    """
    ga = goal_alignment(page_emb, goal_query_emb)
    nov = clamp01(_novelty(page_emb, existing_embs))
    return DiscoveredPage(
        url=result.url,
        title=result.title,
        chunks=result.chunks[:_MAX_EMBED_CHUNKS],
        goal_alignment=ga,
        novelty=nov,
        chunk_embeddings=chunk_embs if chunk_embs is not None else np.empty((0, 0)),
    )


@dataclass(slots=True)
class _ConvergenceState:
    """Mutable carry state for the per-page convergence loop."""

    ig_ema: EMATracker
    conv_tracker: ConvergenceTracker
    recon_error: float


def _init_convergence_state() -> _ConvergenceState:
    """Create fresh convergence state for a research session.

    ig_ema starts at 0.0 (cold-start, matching EMATracker convention).
    With α=0.8, the EMA converges to the true IG level within ~5 pages.
    The plateau signal's data_confidence (1 − exp(−n/window)) prevents
    premature termination before the EMA has warmed up.

    Previous 0.5 init inflated ig_saturation = (1 − 0.5) = 0.5 on the
    first page regardless of actual novelty, biasing early convergence.
    """
    return _ConvergenceState(
        ig_ema=EMATracker(alpha=0.8, value=0.0),
        conv_tracker=ConvergenceTracker(),
        recon_error=1.0,
    )


class ResearchExitReason(Enum):
    """Why a research convergence step decided to terminate."""

    WASTE = "waste"
    PRESSURE = "pressure"
    CONVERGED = "converged"


def _convergence_step(
    state: _ConvergenceState,
    *,
    page_novelty: float,
    page_ga: float,
    page_gas: np.ndarray,
    n_pages: int,
    n_attempted: int,
    n_failed: int,
    n_skipped: int,
    elapsed_s: float,
    time_budget_s: float,
    session_pressure: float,
    config: SearchConfig,
) -> tuple[float, ResearchExitReason | None]:
    """Update convergence state and compute termination potential ψ.

    Mutates ``state`` EMAs/trackers in place. Returns ``(psi, exit_reason)``.
    ``exit_reason`` is ``None`` when ψ < threshold (continue researching).

    Three pressure sources combine into ψ via independent complements:
      ψ = 1 − (1−budget)(1−plateau)(1−waste)
    where waste combines failure ratio and skip ratio. Domain skips
    (Tor-hostile hosts) contribute to waste at half weight since they
    represent exhausted URL space, not transient errors.
    """
    if len(page_gas) > 0:
        recent = page_gas[-min(len(page_gas), _RECON_GA_WINDOW) :]
        state.recon_error = clamp01(1.0 - float(recent.mean()))
    else:
        state.recon_error = 1.0

    raw_ig = 2.0 * page_novelty * page_ga / (page_novelty + page_ga + 1e-8)
    state.ig_ema.update(raw_ig)

    ga_weighted = attention_weighted_ga(page_gas, np.ones_like(page_gas))
    ig_saturation = 1.0 - state.ig_ema.value
    score = convergence_score(
        goal_alignment=ga_weighted,
        temporal_quality=ig_saturation,
        recon_error=state.recon_error,
        weights=SEARCH_CONVERGENCE_WEIGHTS,
    )
    state.conv_tracker.record(score)

    time_fraction = elapsed_s / time_budget_s if time_budget_s > 0 else 0.0
    time_pressure = budget_horizon(time_fraction, config.budget_alpha)
    session_term = budget_horizon(session_pressure, alpha=_SESSION_PRESSURE_ALPHA)
    budget_term = 1.0 - (1.0 - session_term) * (1.0 - time_pressure)

    total_dispatched = n_attempted + n_skipped
    fail_ratio = n_failed / max(n_attempted, 1)
    skip_ratio = n_skipped / max(total_dispatched, 1)
    raw_waste = (
        fail_ratio * _WASTE_FAIL_SCALE + skip_ratio * _WASTE_FAIL_SCALE * _WASTE_SKIP_WEIGHT
    )
    data_confidence = soft_gate(
        float(total_dispatched), float(_WASTE_MIN_ATTEMPTS), temperature=3.0
    )
    waste_pressure = clamp01(raw_waste) * data_confidence

    plateau = state.conv_tracker.plateau_signal(
        window=config.convergence_window,
        min_level=config.convergence_min_level,
    )

    psi = 1.0 - (1.0 - budget_term) * (1.0 - plateau) * (1.0 - waste_pressure)

    if n_pages % 5 == 0 or n_pages <= 3:
        log.debug(
            "CONV_STEP: n=%d score=%.3f psi=%.3f recon=%.3f "
            "ig=%.3f(raw=%.3f) b=%.3f(time=%.3f sess=%.3f) p=%.3f w=%.3f "
            "fail=%.2f(%d/%d) skip=%d elapsed=%.0fs "
            "ga_page=%.3f nov_page=%.3f ga_all_mean=%.3f",
            n_pages,
            score,
            psi,
            state.recon_error,
            state.ig_ema.value,
            raw_ig,
            budget_term,
            time_pressure,
            session_term,
            plateau,
            waste_pressure,
            fail_ratio,
            n_failed,
            n_attempted,
            n_skipped,
            elapsed_s,
            page_ga,
            page_novelty,
            float(page_gas.mean()) if len(page_gas) > 0 else 0.0,
        )

    if n_pages > 10 and fail_ratio > 0.7:
        log.warning(
            "RESEARCH_HEALTH: high failure ratio %.1f%% (%d/%d) after %d pages — "
            "Tor exit nodes may be widely blocked for current domain mix",
            fail_ratio * 100,
            n_failed,
            n_attempted,
            n_pages,
        )

    if psi > config.termination_psi_threshold:
        reason = (
            ResearchExitReason.WASTE
            if waste_pressure >= max(budget_term, plateau)
            else ResearchExitReason.PRESSURE
            if budget_term >= plateau
            else ResearchExitReason.CONVERGED
        )
        log.debug(
            "RESEARCH_TERM: reason=%s psi=%.3f b=%.3f p=%.3f w=%.3f pages=%d",
            reason.value,
            psi,
            budget_term,
            plateau,
            waste_pressure,
            n_pages,
        )
        return psi, reason
    return psi, None


_PW_HANDLER_INSTALLED: set[int] = set()
"""Event-loop IDs that already have the Playwright exception filter."""


def _install_playwright_handler() -> None:
    """Suppress orphaned Playwright futures from the asyncio exception handler.

    Playwright's page.goto() creates internal futures for navigation.
    When pages are closed or navigations are abandoned (stream moves on),
    these futures get rejected but nobody awaits them. Python logs
    "Future exception was never retrieved" — harmless but noisy.
    Installs once per event loop via module-level ID tracking.
    """
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    if loop_id in _PW_HANDLER_INSTALLED:
        return
    _PW_HANDLER_INSTALLED.add(loop_id)
    prev_handler = loop.get_exception_handler()

    def _handler(
        ev_loop: asyncio.AbstractEventLoop,
        ctx: dict[str, object],
    ) -> None:
        exc = ctx.get("exception")
        if exc is not None and getattr(type(exc), "__module__", "").startswith("playwright"):
            return
        if prev_handler is not None:
            prev_handler(ev_loop, ctx)
        else:
            ev_loop.default_exception_handler(ctx)

    loop.set_exception_handler(_handler)


class ResearchEngine:
    """Coordinates continuous web research pipeline. Zero LLM calls."""

    def __init__(
        self,
        provider: SearXNGProvider,
        embedder: EmbedClient,
        config: SearchConfig,
        crawler: BoundedCrawlProvider,
        *,
        ga_floor: float,
    ) -> None:
        """Build a research engine from its four dependencies.

        ga_floor: Absolute goal-alignment floor for URL discovery and
            suggestion ranking. Shared with the evidence ingest GA floor.
        """
        self._provider = provider
        self._embed = embedder
        self._config = config
        self._crawler = crawler
        self._ga_floor = ga_floor
        self._session_sem = asyncio.Semaphore(config.max_inflight)

    async def close(self) -> None:
        """Release provider resources (HTTP connections)."""
        await self._provider.close()

    @property
    def crawler(self) -> BoundedCrawlProvider:
        """Public accessor for the crawl pipeline (used by fetch_url tool)."""
        return self._crawler

    @property
    def is_search_degraded(self) -> bool:
        """True when the search provider's circuit breaker is open."""
        return self._provider.is_circuit_open

    async def embed_query(self, text: str) -> np.ndarray:
        """Embed a query string for semantic comparison."""
        return await self._embed.embed_query(text)

    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts. Returns (N, D) array."""
        return await self._embed.embed_batch(texts)

    async def _discover_urls(
        self,
        initial_hits: tuple[SearchHit, ...],
        suggestions: tuple[str, ...],
        goal_emb: np.ndarray,
    ) -> list[RankedURL]:
        """Run multi-query SearXNG discovery. Returns GA-sorted, quality-filtered URLs.

        Seeds with initial_hits (already fetched in Phase 1), then queries
        top suggestions **sequentially** — checking the circuit breaker
        between each query. Previous asyncio.gather fired all queries at
        once, preventing mid-stream abort when engines go down.
        """
        all_hits: list[SearchHit] = []
        seen: set[str] = set()

        for h in initial_hits:
            norm = normalize_url(h.url)
            if norm not in seen:
                seen.add(norm)
                all_hits.append(h)

        queries_attempted = 0
        new_hits = 0
        for q in suggestions:
            if self._provider.is_circuit_open:
                log.info(
                    "DISCOVERY_ABORT: circuit open after %d/%d queries (%d new hits)",
                    queries_attempted,
                    len(suggestions),
                    new_hits,
                )
                break
            queries_attempted += 1
            try:
                disc_hits, _ = await self._provider.search(
                    q, max_pages=self._config.discovery_max_pages
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                log.warning("DISCOVERY_QUERY_FAIL: %s", exc)
                continue
            for h in disc_hits:
                norm = normalize_url(h.url)
                if norm not in seen:
                    seen.add(norm)
                    all_hits.append(h)
                    new_hits += 1

        if not all_hits:
            return []

        texts = [f"{h.title} {h.snippet}" for h in all_hits]
        disc_timeout = max(60.0, 5.0 * len(texts))
        try:
            embs = await asyncio.wait_for(self._embed.embed_batch(texts), timeout=disc_timeout)
        except (TimeoutError, httpx.HTTPError, OSError, ValueError) as exc:
            log.warning("DISCOVER_EMBED_FAIL: %s — ranking by position", type(exc).__name__)
            return [
                RankedURL(url=hit.url, ga=1.0 / (i + 1))
                for i, hit in enumerate(all_hits)
                if is_researchable_url(hit.url)
            ][: self._config.max_discovery_urls]

        raw_gas = batch_cosine_similarity(embs, goal_emb)
        all_gas = normalize_cosine_batch(raw_gas)

        max_ga = float(all_gas.max()) if len(all_gas) > 0 else 0.0
        discovery_floor = self._ga_floor * _DISCOVERY_GA_RATIO
        ga_floor = max(discovery_floor, max_ga * self._config.research_ga_relative)
        fetchable = [(i, hit) for i, hit in enumerate(all_hits) if is_researchable_url(hit.url)]
        ranked = sorted(
            (RankedURL(url=hit.url, ga=float(all_gas[i])) for i, hit in fetchable),
            key=lambda r: -r.ga,
        )
        qualified = [r for r in ranked if r.ga >= ga_floor]
        if not qualified and ranked:
            qualified = ranked[:1]
        ranked = qualified[: self._config.max_discovery_urls]
        log.info(
            "DISCOVER: seeded=%d extra_queries=%d total=%d ranked=%d top_ga=%.3f",
            len(initial_hits),
            len(suggestions),
            len(all_hits),
            len(ranked),
            ranked[0].ga if ranked else 0.0,
        )
        return ranked

    def _should_attempt(
        self,
        url: str,
        call_fetched: set[str],
    ) -> str | None:
        """Pre-filter: return normalized URL if this URL should be fetched, else None.

        Rejects blocked hosts and per-session duplicates. Cross-session
        dedup is handled at evidence ingest (content_hashes, seen_urls,
        EvidenceIndex.find_dup) — NOT here. Blocking cross-session fetches
        caused silent URL drops when parallel research() calls overlapped.
        """
        if not is_fetchable_url(url):
            return None
        norm = normalize_url(url)
        if norm in call_fetched:
            return None
        call_fetched.add(norm)
        return norm

    async def _fetch_and_embed(
        self,
        url: str,
        domain_failures: dict[str, int],
    ) -> tuple[FetchResult, np.ndarray, np.ndarray] | _FetchSkip:
        """Render, extract, and embed a single URL. Pure I/O, no scoring.

        Tracks per-domain failure counts. Domains that fail repeatedly
        (Tor-hostile) are skipped to avoid wasting browser semaphore slots.
        Returns _FetchSkip.DOMAIN_SKIPPED on skip so callers can
        distinguish skips from genuine failures in waste_pressure.
        Returns (result, page_embedding, chunk_embeddings) on success.
        """
        domain = normalize_domain(url)
        n_fails = domain_failures.get(domain, 0)
        if n_fails >= self._config.domain_fail_threshold:
            log.debug(
                "DOMAIN_SKIP: url=%s domain=%s fails=%d",
                url[:80],
                domain,
                n_fails,
            )
            return _FetchSkip.DOMAIN_SKIPPED

        result = await self._crawler.fetch_one(url)
        if not result.chunks:
            if result.auth_blocked:
                domain_failures[domain] = self._config.domain_fail_threshold
                log.info("DOMAIN_AUTH_BLOCKED: domain=%s — immediate skip", domain)
            else:
                domain_failures[domain] = domain_failures.get(domain, 0) + 1
            return _FetchSkip.FAILED
        domain_failures.pop(domain, None)
        capped = [clean_for_embedding(c) for c in result.chunks[:_MAX_EMBED_CHUNKS]]
        embed_timeout = max(60.0, 10.0 * len(capped))
        try:
            chunk_embs = await asyncio.wait_for(
                self._embed.embed_batch(capped),
                timeout=embed_timeout,
            )
            page_emb = compose_page_embedding(chunk_embs)
        except TimeoutError:
            log.warning(
                "EMBED_TIMEOUT: url=%s chunks=%d timeout=%.0fs",
                url[:80],
                len(capped),
                embed_timeout,
            )
            return _FetchSkip.FAILED
        except (httpx.HTTPError, OSError, ValueError) as exc:
            msg = str(exc).split("\n", 1)[0][:80]
            log.warning("EMBED_FAIL: url=%s %s(%s)", url[:80], type(exc).__name__, msg)
            return _FetchSkip.FAILED
        if is_empty_embedding(page_emb):
            return _FetchSkip.FAILED
        return result, page_emb, chunk_embs

    def _next_eligible(
        self,
        url_iter: Iterator[RankedURL],
        call_fetched: set[str],
    ) -> tuple[str, str] | None:
        """Advance url_iter until a fetchable, non-duplicate URL is found.

        Returns (url, norm) or None when the iterator is exhausted.
        """
        for url_info in url_iter:
            norm = self._should_attempt(url_info.url, call_fetched)
            if norm is not None:
                return (url_info.url, norm)
        return None

    async def _stream_pages(
        self,
        ranked: Iterable[RankedURL],
        stats: _SessionStats,
        call_fetched: set[str],
        domain_failures: dict[str, int],
        *,
        time_budget_s: float = 0.0,
        t0: float = 0.0,
    ) -> AsyncIterator[tuple[FetchResult, np.ndarray, np.ndarray]]:
        """Sliding window of fetch+embed coroutines over GA-ranked URLs.

        Yields (FetchResult, page_embedding, chunk_embeddings) in completion order.
        Mutates ``stats`` in place so the caller's convergence step sees
        live fetch counts. Pre-filters blocked/duplicate URLs so only
        genuine fetch attempts count toward failure statistics. Domain
        skips (_FetchSkip.DOMAIN_SKIPPED) are excluded from attempted/failed to
        avoid inflating waste_pressure.
        """
        max_inflight = self._config.max_inflight
        pending: set[asyncio.Task[tuple[FetchResult, np.ndarray, np.ndarray] | _FetchSkip]] = set()
        _task_norms: dict[int, str] = {}
        url_iter = iter(ranked)

        try:
            while len(pending) < max_inflight:
                pair = self._next_eligible(url_iter, call_fetched)
                if pair is None:
                    break
                url, norm = pair
                t = asyncio.create_task(self._fetch_and_embed(url, domain_failures))
                _task_norms[id(t)] = norm
                pending.add(t)

            while pending:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                for task in done:
                    norm_key: str = _task_norms.pop(id(task), "")
                    try:
                        result = task.result()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        msg = str(exc).split("\n", 1)[0][:80]
                        log.warning("PIPELINE_FAIL: %s(%s)", type(exc).__name__, msg)
                        stats.attempted += 1
                        stats.failed += 1
                        if norm_key:
                            call_fetched.discard(norm_key)
                        continue
                    if isinstance(result, _FetchSkip):
                        if result is _FetchSkip.DOMAIN_SKIPPED:
                            stats.skipped += 1
                        else:
                            stats.attempted += 1
                            stats.failed += 1
                        if norm_key and result is not _FetchSkip.DOMAIN_SKIPPED:
                            call_fetched.discard(norm_key)
                        continue
                    stats.attempted += 1
                    stats.succeeded += 1
                    yield result

                if time_budget_s > 0 and t0 > 0:
                    elapsed = time.perf_counter() - t0
                    if elapsed > time_budget_s:
                        log.info(
                            "STREAM_TIME_DRAIN: %.0fs > %.0fs budget — "
                            "draining %d pending (no new fetches)",
                            elapsed,
                            time_budget_s,
                            len(pending),
                        )
                        stats.end = _SessionEnd.TIME_ABORTED
                        continue

                while len(pending) < max_inflight:
                    pair = self._next_eligible(url_iter, call_fetched)
                    if pair is None:
                        break
                    url, norm = pair
                    t = asyncio.create_task(self._fetch_and_embed(url, domain_failures))
                    _task_norms[id(t)] = norm
                    pending.add(t)
        finally:
            stats.cancelled = len(pending)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def research(
        self,
        query: str,
        goal_query_emb: np.ndarray,
        session_pressure: float,
        time_budget_s: float,
    ) -> ResearchResult:
        """Run a full continuous research session.

        time_budget_s: wall-clock seconds remaining for the entire session.
            Research computes dynamic time-pressure each page as elapsed/budget.
        Concurrent sessions are limited by ``max_inflight`` to prevent
        embedding server overload when multiple tool calls run in parallel.
        """
        async with self._session_sem:
            return await self._research_inner(
                query, goal_query_emb, session_pressure, time_budget_s
            )

    async def _research_inner(
        self,
        query: str,
        goal_query_emb: np.ndarray,
        session_pressure: float,
        time_budget_s: float,
    ) -> ResearchResult:
        _install_playwright_handler()

        research_t0 = time.perf_counter()

        domain_failures: dict[str, int] = {}

        log.debug(
            "RESEARCH_START: query='%s' dim=%d session_pressure=%.3f time_budget=%.0fs",
            query[:80],
            goal_query_emb.shape[0],
            session_pressure,
            time_budget_s,
        )

        try:
            hits, search_suggestions = await self._provider.search(query)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            log.warning(
                "RESEARCH_SEARCH_FAIL: query=%r %s(%s)", query[:60], type(exc).__name__, exc
            )
            hits, search_suggestions = (), ()

        if self._provider.is_circuit_open and not hits:
            log.warning(
                "RESEARCH_CIRCUIT_OPEN: all engines down and primary returned no hits — "
                "skipping discovery phase entirely for query='%s'",
                query[:80],
            )
            return ResearchResult(pages=())

        circuit_open = self._provider.is_circuit_open
        if circuit_open:
            max_discovery = min(2, self._config.max_discovery_queries)
            log.info(
                "RESEARCH_DISCOVERY_GATE: circuit open, reducing discovery from %d to %d queries",
                self._config.max_discovery_queries,
                max_discovery,
            )
        else:
            max_discovery = self._config.max_discovery_queries

        raw_suggestions = _build_suggestion_pool(query, search_suggestions)

        try:
            raw_embs = await asyncio.wait_for(
                self._embed.embed_batch([format_query_prompt(s) for s in raw_suggestions]),
                timeout=30.0,
            )
            suggestions = _rank_suggestions_by_ga(
                raw_suggestions,
                raw_embs,
                goal_query_emb,
            )
        except (TimeoutError, httpx.HTTPError, OSError, ValueError) as exc:
            log.warning(
                "DISCOVERY_EMBED_FAIL: %s(%s) — using unranked suggestions",
                type(exc).__name__,
                str(exc)[:60],
            )
            suggestions = raw_suggestions[:max_discovery]
        if not suggestions:
            suggestions = (query,)

        query_key = query.strip().lower()
        extra_queries = tuple(s for s in suggestions if s.strip().lower() != query_key)
        extra_queries = extra_queries[:max_discovery]
        ranked = await self._discover_urls(hits, extra_queries, goal_query_emb)
        if not ranked:
            log.info("RESEARCH_DONE: no URLs discovered, returning empty result")
            return ResearchResult(pages=())

        # Phase 3: Continuous processing pipeline
        all_pages: list[DiscoveredPage] = []
        page_embs: list[np.ndarray] = []
        conv = _init_convergence_state()
        stats = _SessionStats()
        call_fetched: set[str] = set()
        exit_reason = "urls_exhausted"
        async for fetch_result, page_emb, chunk_embs in self._stream_pages(
            ranked,
            stats,
            call_fetched,
            domain_failures,
            time_budget_s=time_budget_s,
            t0=research_t0,
        ):
            if page_embs:
                expected_dim = page_embs[0].shape[0]
                valid_embs = [e for e in page_embs if e.shape[0] == expected_dim]
                emb_matrix = np.stack(valid_embs) if valid_embs else EMPTY_EMBEDDING_2D
            else:
                emb_matrix = EMPTY_EMBEDDING_2D
            page = _score_page(
                fetch_result,
                page_emb,
                goal_query_emb,
                emb_matrix,
                chunk_embs=chunk_embs,
            )
            all_pages.append(page)
            page_embs.append(page_emb)

            page_gas = np.clip(
                np.array([p.goal_alignment for p in all_pages], dtype=np.float32),
                0.0,
                1.0,
            )
            _, reason = _convergence_step(
                conv,
                page_novelty=page.novelty,
                page_ga=page.goal_alignment,
                page_gas=page_gas,
                n_pages=len(all_pages),
                n_attempted=stats.attempted,
                n_failed=stats.failed,
                n_skipped=stats.skipped,
                elapsed_s=time.perf_counter() - research_t0,
                time_budget_s=time_budget_s,
                session_pressure=session_pressure,
                config=self._config,
            )
            if reason is not None:
                exit_reason = reason.value
                break

        if stats.end is _SessionEnd.TIME_ABORTED:
            exit_reason = "time_budget"
        elif exit_reason == "urls_exhausted" and all_pages:
            exit_reason = "pool_drained"
        elif not all_pages and stats.attempted >= _WASTE_MIN_ATTEMPTS:
            fail_ratio = stats.failed / max(stats.attempted, 1)
            if fail_ratio > 0.5:
                exit_reason = "total_waste"
                log.warning(
                    "RESEARCH_TOTAL_WASTE: attempted=%d failed=%d (%.0f%%) — no pages yielded",
                    stats.attempted,
                    stats.failed,
                    fail_ratio * 100,
                )

        # Phase 4: Page-level GA filter + ranking.
        # Reject pages whose GA is below the ingest floor — prevents volume
        # amplification from polysemy collisions (e.g. "surface codes" vs
        # "Microsoft Surface"). Each rejected page avoids 20-50 wasted embed calls.
        # Page threshold is slightly above chunk floor: a page whose centroid
        # is barely above the floor will still produce many below-floor chunks.
        # Adaptive minimum: if strict filter would starve the query, preserve
        # the top pages by GA to guarantee evidence availability.
        page_ga_min = self._ga_floor + _PAGE_GA_OFFSET
        ranked = sorted(all_pages, key=lambda p: p.goal_alignment, reverse=True)
        qualified = [p for p in ranked if p.goal_alignment >= page_ga_min]
        if not qualified and ranked:
            qualified = ranked[:1]
        n_rejected = len(all_pages) - len(qualified)
        if n_rejected > 0:
            log.info(
                "RESEARCH_PAGE_FILTER: rejected %d/%d pages below page_ga_min=%.3f",
                n_rejected,
                len(all_pages),
                page_ga_min,
            )
        result_pages = tuple(qualified)
        top_ga = [p.goal_alignment for p in result_pages[:5]]
        top_nov = [p.novelty for p in result_pages[:5]]
        research_dt = time.perf_counter() - research_t0
        log.info(
            "RESEARCH_DONE: pages=%d duration=%.1fs exit=%s "
            "fetch=[attempted=%d ok=%d fail=%d cancelled=%d] "
            "recon=%.3f top5_ga=%s top5_nov=%s ig_ema=%.3f",
            len(all_pages),
            research_dt,
            exit_reason,
            stats.attempted,
            stats.succeeded,
            stats.failed,
            stats.cancelled,
            conv.recon_error,
            [f"{g:.2f}" for g in top_ga],
            [f"{n:.2f}" for n in top_nov],
            conv.ig_ema.value,
        )
        return ResearchResult(pages=result_pages)

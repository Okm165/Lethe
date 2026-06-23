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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from urllib.parse import urlparse

import httpx
import numpy as np

from lethe.chunk import compose_page_embedding
from lethe.config.config import SEARCH_CONVERGENCE_WEIGHTS, SearchConfig  # noqa: TCH001
from lethe.embed.batch_ops import novelty as _novelty
from lethe.embed.signals import EMATracker
from lethe.embed.smooth import budget_horizon, clamp01
from lethe.embed.spectral import (
    ConvergenceTracker,
    attention_weighted_ga,
    convergence_score,
)
from lethe.embed.static_ops import (
    batch_cosine_similarity,
    cosine_similarity,
    normalize_cosine,
    normalize_cosine_batch,
)
from lethe.graph.schema import EMPTY_EMBEDDING_2D, is_empty_embedding
from lethe.search.adapters import FetchResult, is_blocked_host, is_fetchable_url, normalize_url
from lethe.search.provider import SearchHit, SearXNGProvider  # noqa: TCH001

log = logging.getLogger(__name__)

_MAX_EMBED_CHUNKS: Final = 64
"""Cap per-page chunks sent to the embedder (weight-decay renders later chunks negligible)."""

_DOMAIN_FAIL_THRESHOLD: Final[int] = 2
"""After this many consecutive failures, skip domain entirely.
Previous probabilistic skip (random + exp decay) obscured systematic
Tor-hostile domains and made failure patterns non-reproducible."""

_DOMAIN_SKIPPED: Final = "DOMAIN_SKIPPED"
"""Sentinel returned by _fetch_and_embed_inner when a domain skip fires.
Distinct from None (genuine failure) so callers don't inflate fail_ratio."""

_WASTE_FAIL_SCALE: Final[float] = 0.2
"""Fail ratio → waste pressure scale. At 100% fail rate, waste_pressure = 0.2."""

_WASTE_MIN_ATTEMPTS: Final[int] = 30
"""Minimum attempted pages before waste_pressure activates."""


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
    """

    url: str
    title: str
    chunks: tuple[str, ...]
    goal_alignment: float
    novelty: float

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("DiscoveredPage.url must not be empty")
        if not self.chunks:
            raise ValueError("DiscoveredPage.chunks must not be empty")


@dataclass(frozen=True, slots=True)
class ResearchResult:
    """Final output of a web research session."""

    pages: tuple[DiscoveredPage, ...]


@dataclass(slots=True)
class _SessionStats:
    """Per-research-session fetch statistics (mutable, not shared).

    Previous design stored these as instance attributes on ResearchEngine,
    causing concurrent sessions to clobber each other's stats — a race
    condition that produced wrong waste_pressure and misleading logs.
    """

    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Iterator

    from lethe.embed.client import EmbedClient
    from lethe.search.fetch import BoundedCrawlProvider

    _AddFn = Callable[[str], None]


def _build_suggestion_pool(
    query: str,
    search_suggestions: tuple[str, ...],
    hit_urls: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Build diverse suggestion pool from query, SearXNG suggestions,
    domain variants, and synthetic reformulations.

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

    _MAX_DOMAIN_VARIANTS = 5
    domains: list[str] = []
    domain_seen: set[str] = set()
    for url in hit_urls:
        if len(domains) >= _MAX_DOMAIN_VARIANTS:
            break
        parsed = urlparse(url)
        host = parsed.netloc.lower().removeprefix("www.")
        if host and host not in domain_seen and not is_blocked_host(host):
            domain_seen.add(host)
            domains.append(host)
    for domain in domains:
        _add(f"{query} {domain}")

    _generate_reformulations(query, _add)

    return tuple(out)


def _generate_reformulations(query: str, add: _AddFn) -> None:
    """Generate synthetic query variants that diversify search coverage.

    Strategies are query-agnostic — they work for any research topic.
    Each variant targets a different slice of the web (documentation,
    community discussion, news, academic, exact-match) to maximize
    the breadth of URLs discovered.
    """
    words = query.split()
    core = " ".join(w for w in words if len(w) > 2)
    if not core:
        core = query

    add(f'"{core}"')
    add(f"{query} explained")
    add(f"{query} documentation")
    add(f"{query} overview")
    add(f"{core} how it works")
    add(f"{core} guide")
    add(f"{core} analysis")
    add(f"{core} review")

    if len(words) >= 3:
        half = len(words) // 2
        add(" ".join(words[:half]) + " " + " ".join(words[half:]) + " details")
        add(" ".join(words[:half]))
        add(" ".join(words[half:]))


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
    if len(suggestions) == 0:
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
) -> DiscoveredPage:
    """Compute GA and novelty for a fetched page. Pure computation.

    The convergence step derives information gain H(novelty, GA) itself;
    storing it per page would duplicate that computation for no consumer.
    """
    raw_ga = cosine_similarity(page_emb, goal_query_emb)
    ga = normalize_cosine(raw_ga)
    nov = clamp01(_novelty(page_emb, existing_embs))
    return DiscoveredPage(
        url=result.url,
        title=result.title,
        chunks=result.chunks[:_MAX_EMBED_CHUNKS],
        goal_alignment=ga,
        novelty=nov,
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


def _convergence_step(
    state: _ConvergenceState,
    *,
    page_novelty: float,
    page_ga: float,
    page_gas: np.ndarray,
    n_pages: int,
    n_attempted: int,
    n_failed: int,
    elapsed_s: float,
    time_budget_s: float,
    session_pressure: float,
    config: SearchConfig,
) -> tuple[float, str | None]:
    """Update convergence state and compute termination potential ψ.

    Mutates ``state`` EMAs/trackers in place. Returns ``(psi, exit_reason)``.
    ``exit_reason`` is ``None`` when ψ < threshold (continue researching).

    Four pressure sources combine into ψ via independent complements:
      ψ = 1 − (1−budget)(1−plateau)(1−waste)
    where waste is the smooth failure-ratio pressure from attempted fetches.
    This ensures sessions with high failure rates terminate instead of
    exhausting the entire URL pool with unbounded HTTP requests.
    """
    state.recon_error = clamp01(1.0 - float(page_gas.mean())) if len(page_gas) > 0 else 1.0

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

    time_fraction = elapsed_s / max(time_budget_s, 1e-6)
    time_pressure = budget_horizon(time_fraction, config.budget_alpha)
    session_term = budget_horizon(session_pressure, alpha=2.0)
    budget_term = 1.0 - (1.0 - session_term) * (1.0 - time_pressure)

    fail_ratio = n_failed / max(n_attempted, 1)
    waste_pressure = (
        clamp01(fail_ratio * _WASTE_FAIL_SCALE) if n_attempted >= _WASTE_MIN_ATTEMPTS else 0.0
    )

    plateau = state.conv_tracker.plateau_signal(
        window=config.convergence_window,
        min_level=config.convergence_min_level,
    )

    psi = 1.0 - (1.0 - budget_term) * (1.0 - plateau) * (1.0 - waste_pressure)

    if n_pages % 5 == 0 or n_pages <= 3:
        log.debug(
            "CONV_STEP: n=%d score=%.3f psi=%.3f recon=%.3f "
            "ig=%.3f b=%.3f p=%.3f w=%.3f fail_ratio=%.2f",
            n_pages,
            score,
            psi,
            state.recon_error,
            state.ig_ema.value,
            budget_term,
            plateau,
            waste_pressure,
            fail_ratio,
        )

    if psi > config.termination_psi_threshold:
        reason = "pressure" if budget_term >= plateau else "converged"
        log.debug(
            "RESEARCH_TERM: reason=%s psi=%.3f b=%.3f p=%.3f w=%.3f pages=%d",
            reason,
            psi,
            budget_term,
            plateau,
            waste_pressure,
            n_pages,
        )
        return psi, reason
    return psi, None


def _install_playwright_handler() -> None:
    """Suppress orphaned Playwright futures from the asyncio exception handler.

    Playwright's page.goto() creates internal futures for navigation.
    When pages are closed or navigations are abandoned (stream moves on),
    these futures get rejected but nobody awaits them. Python logs
    "Future exception was never retrieved" — harmless but noisy.
    Suppresses all Playwright-originated exceptions (TargetClosedError,
    net::ERR_NAME_NOT_RESOLVED, etc.) since the rendering pipeline
    already handles errors on the awaited path.
    """
    loop = asyncio.get_running_loop()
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


_playwright_handler_installed = False


class ResearchEngine:
    """Coordinates continuous web research pipeline. Zero LLM calls."""

    def __init__(
        self,
        provider: SearXNGProvider,
        embedder: EmbedClient,
        config: SearchConfig,
        crawler: BoundedCrawlProvider,
        *,
        ga_floor: float = 0.50,
    ) -> None:
        """Build a research engine from its four dependencies.

        ``_session_fetched`` tracks URLs fetched across the entire session
        for logging/statistics only. NOT used to block re-fetches — evidence
        dedup at ingest (content_hashes, seen_urls, EvidenceIndex.find_dup)
        catches duplicates cheaply. Blocking re-fetches caused catastrophic
        URL pool exhaustion: iteration 2+ found the same URLs via SearXNG but
        _should_attempt rejected ALL of them, producing attempted=0 pages=0.

        ga_floor: Absolute goal-alignment floor for URL discovery and
            suggestion ranking. Shared with the evidence ingest GA floor.
        """
        self._provider = provider
        self._embed = embedder
        self._config = config
        self._crawler = crawler
        self._ga_floor = ga_floor
        self._session_fetched: set[str] = set()
        self._in_flight: set[str] = set()
        self._fetched_lock = asyncio.Lock()

    async def close(self) -> None:
        """Release provider resources (HTTP connections)."""
        await self._provider.close()

    async def embed_query(self, text: str) -> np.ndarray:
        """Embed a query string for semantic comparison."""
        return await self._embed.embed_query(text)

    async def _discover_urls(
        self,
        initial_hits: tuple[SearchHit, ...],
        suggestions: tuple[str, ...],
        goal_emb: np.ndarray,
    ) -> list[RankedURL]:
        """Run multi-query SearXNG discovery. Returns GA-sorted, quality-filtered URLs.

        Seeds with initial_hits (already fetched in Phase 1), then queries
        top suggestions. Embeds title+snippet as documents (cross-prefix
        convention: doc vs goal query). GA(title+snippet, goal) is the
        quality signal — rich natural language from search engines.
        """
        all_hits: list[SearchHit] = []
        seen: set[str] = set()

        for h in initial_hits:
            norm = normalize_url(h.url)
            if norm not in seen:
                seen.add(norm)
                all_hits.append(h)

        discovery_tasks = [
            self._provider.search(q, max_pages=self._config.discovery_max_pages)
            for q in suggestions
        ]
        discovery_results = await asyncio.gather(*discovery_tasks, return_exceptions=True)
        for result in discovery_results:
            if isinstance(result, BaseException):
                log.warning("DISCOVERY_QUERY_FAIL: %s", result)
                continue
            disc_hits, _ = result
            for h in disc_hits:
                norm = normalize_url(h.url)
                if norm not in seen:
                    seen.add(norm)
                    all_hits.append(h)

        if not all_hits:
            return []

        texts = [f"{h.title} {h.snippet}" for h in all_hits]
        embs = await self._embed.embed_batch(texts)

        raw_gas = batch_cosine_similarity(embs, goal_emb)
        all_gas = normalize_cosine_batch(raw_gas)

        max_ga = float(all_gas.max()) if len(all_gas) > 0 else 0.0
        ga_floor = max(self._ga_floor, max_ga * self._config.research_ga_relative)
        ranked = [
            RankedURL(url=hit.url, ga=float(all_gas[i]))
            for i, hit in enumerate(all_hits)
            if float(all_gas[i]) >= ga_floor and is_fetchable_url(hit.url)
        ]
        ranked.sort(key=lambda r: -r.ga)
        ranked = ranked[: self._config.max_discovery_urls]
        log.info(
            "DISCOVER: seeded=%d extra_queries=%d total=%d ranked=%d top_ga=%.3f",
            len(initial_hits),
            len(suggestions),
            len(all_hits),
            len(ranked),
            ranked[0].ga if ranked else 0.0,
        )
        return ranked

    async def _should_attempt(
        self,
        url: str,
        call_fetched: set[str],
    ) -> str | None:
        """Pre-filter: return normalized URL if this URL should be fetched, else None.

        Rejects blocked hosts, already-fetched URLs within same call, and
        in-flight duplicates. Two dedup layers prevent wasted browser slots:
          - ``call_fetched``: per-research() call (prevents intra-call repeats)
          - ``_in_flight``: concurrency guard (prevents parallel duplicate fetches)

        Cross-call dedup is handled at evidence ingest (content_hashes,
        seen_urls, EvidenceIndex.find_dup) — NOT here. Blocking re-fetches
        here caused catastrophic URL pool exhaustion in later iterations.
        """
        if not is_fetchable_url(url):
            return None
        norm = normalize_url(url)
        async with self._fetched_lock:
            if norm in call_fetched or norm in self._in_flight:
                return None
            self._in_flight.add(norm)
        return norm

    async def _fetch_and_embed(
        self,
        url: str,
        norm: str,
        call_fetched: set[str],
        domain_failures: dict[str, int],
    ) -> tuple[FetchResult, np.ndarray] | str | None:
        """Render, extract, and embed a single URL. Pure I/O, no scoring.

        Returns:
            (FetchResult, embedding) on success.
            _DOMAIN_SKIPPED sentinel when domain exceeds failure threshold.
            None on genuine fetch/embed failure.
        """
        try:
            return await self._fetch_and_embed_inner(url, norm, call_fetched, domain_failures)
        finally:
            async with self._fetched_lock:
                self._in_flight.discard(norm)

    async def _fetch_and_embed_inner(
        self,
        url: str,
        norm: str,
        call_fetched: set[str],
        domain_failures: dict[str, int],
    ) -> tuple[FetchResult, np.ndarray] | str | None:
        """Fetch and embed a URL, marking it completed only on success.

        Tracks per-domain failure counts. Domains that fail repeatedly
        (Tor-hostile) are skipped to avoid wasting browser semaphore slots.
        Returns _DOMAIN_SKIPPED sentinel (not None) on skip so callers
        can distinguish skips from genuine failures in waste_pressure.
        """
        domain = urlparse(url).netloc.lower().removeprefix("www.")
        n_fails = domain_failures.get(domain, 0)
        if n_fails >= _DOMAIN_FAIL_THRESHOLD:
            log.debug(
                "DOMAIN_SKIP: url=%s domain=%s fails=%d",
                url[:80],
                domain,
                n_fails,
            )
            return _DOMAIN_SKIPPED

        result = await self._crawler.fetch_one(url)
        if result.is_empty:
            domain_failures[domain] = domain_failures.get(domain, 0) + 1
            return None
        domain_failures.pop(domain, None)
        try:
            capped = list(result.chunks[:_MAX_EMBED_CHUNKS])
            chunk_embs = await self._embed.embed_batch(capped)
            page_emb = compose_page_embedding(chunk_embs)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            msg = str(exc).split("\n", 1)[0][:80]
            log.debug("EMBED_FAIL: url=%s %s(%s)", url[:80], type(exc).__name__, msg)
            return None
        if is_empty_embedding(page_emb):
            return None
        async with self._fetched_lock:
            call_fetched.add(norm)
            self._session_fetched.add(norm)
        return result, page_emb

    async def _next_eligible(
        self,
        url_iter: Iterator[RankedURL],
        call_fetched: set[str],
    ) -> tuple[str, str] | None:
        """Advance url_iter until a fetchable, non-duplicate URL is found.

        Returns (url, norm) or None when the iterator is exhausted.
        Acquires the in-flight slot for the returned URL.
        """
        for url_info in url_iter:
            norm = await self._should_attempt(url_info.url, call_fetched)
            if norm is not None:
                return (url_info.url, norm)
        return None

    async def _stream_pages(
        self,
        ranked: Iterable[RankedURL],
        stats: _SessionStats,
        call_fetched: set[str],
        domain_failures: dict[str, int],
    ) -> AsyncIterator[tuple[FetchResult, np.ndarray]]:
        """Sliding window of fetch+embed coroutines over GA-ranked URLs.

        Yields (FetchResult, page_embedding) in completion order.
        Mutates ``stats`` in place so the caller's convergence step sees
        live fetch counts. Pre-filters blocked/duplicate URLs so only
        genuine fetch attempts count toward failure statistics. Domain
        skips (_DOMAIN_SKIPPED) are excluded from attempted/failed to
        avoid inflating waste_pressure.
        """
        max_inflight = self._config.max_inflight
        pending: set[asyncio.Task[tuple[FetchResult, np.ndarray] | str | None]] = set()
        url_iter = iter(ranked)

        try:
            while len(pending) < max_inflight:
                pair = await self._next_eligible(url_iter, call_fetched)
                if pair is None:
                    break
                url, norm = pair
                task = self._fetch_and_embed(url, norm, call_fetched, domain_failures)
                pending.add(asyncio.create_task(task))

            while pending:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                for task in done:
                    try:
                        result = task.result()
                    except (OSError, httpx.HTTPError, asyncio.CancelledError, ValueError) as exc:
                        msg = str(exc).split("\n", 1)[0][:80]
                        log.debug("PIPELINE_FAIL: %s(%s)", type(exc).__name__, msg)
                        stats.attempted += 1
                        stats.failed += 1
                        continue
                    if not isinstance(result, tuple):
                        if result is not _DOMAIN_SKIPPED:
                            stats.attempted += 1
                            stats.failed += 1
                        continue
                    stats.attempted += 1
                    stats.succeeded += 1
                    yield result

                while len(pending) < max_inflight:
                    pair = await self._next_eligible(url_iter, call_fetched)
                    if pair is None:
                        break
                    url, norm = pair
                    task = self._fetch_and_embed(url, norm, call_fetched, domain_failures)
                    pending.add(asyncio.create_task(task))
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
        """
        global _playwright_handler_installed  # noqa: PLW0603
        if not _playwright_handler_installed:
            _install_playwright_handler()
            _playwright_handler_installed = True

        research_t0 = time.perf_counter()

        domain_failures: dict[str, int] = {}

        log.debug(
            "RESEARCH_START: query='%s' dim=%d session_pressure=%.3f time_budget=%.0fs",
            query[:80],
            goal_query_emb.shape[0],
            session_pressure,
            time_budget_s,
        )

        hits, search_suggestions = await self._provider.search(query)
        raw_suggestions = _build_suggestion_pool(
            query, search_suggestions, tuple(h.url for h in hits)
        )

        raw_embs = await self._embed.embed_batch(
            [
                f"Instruct: Given a web search query, retrieve relevant passages "
                f"that answer the query\nQuery: {s}"
                for s in raw_suggestions
            ]
        )
        suggestions = _rank_suggestions_by_ga(
            raw_suggestions,
            raw_embs,
            goal_query_emb,
        )
        if not suggestions:
            suggestions = (query,)

        # Phase 2: Multi-query discovery + GA ranking
        query_key = query.strip().lower()
        extra_queries = tuple(s for s in suggestions if s.strip().lower() != query_key)
        extra_queries = extra_queries[: self._config.max_discovery_queries]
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
        async for fetch_result, page_emb in self._stream_pages(
            ranked, stats, call_fetched, domain_failures
        ):
            emb_matrix = np.stack(page_embs) if page_embs else EMPTY_EMBEDDING_2D
            page = _score_page(
                fetch_result,
                page_emb,
                goal_query_emb,
                emb_matrix,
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
                elapsed_s=time.perf_counter() - research_t0,
                time_budget_s=time_budget_s,
                session_pressure=session_pressure,
                config=self._config,
            )
            if reason is not None:
                exit_reason = reason
                break

        if exit_reason == "urls_exhausted" and all_pages:
            exit_reason = "pool_drained"

        # Phase 4: Final ranking and reporting.
        result_pages = tuple(
            sorted(all_pages, key=lambda p: p.goal_alignment, reverse=True),
        )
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

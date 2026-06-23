"""SearXNG HTTP adapter — sole search provider implementation.

Wraps the SearXNG metasearch engine REST API. Two layers of rate control:
  1. Concurrency semaphore (``config.max_concurrent``) — limits parallel
     requests, symmetric with browser/LLM/embed clients.
  2. Global rate lock (``_rate_lock`` + ``_MIN_REQUEST_GAP_S``) — minimum
     gap between consecutive requests, preventing burst patterns that
     trigger upstream engine suspensions.

The ``search()`` method supports a ``max_pages`` override so discovery
queries (breadth-oriented) can use fewer pages than primary queries
(depth-oriented), dramatically reducing total request volume.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from lethe.config.config import SearXNGConfig  # noqa: TCH001

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A single search result from SearXNG."""

    url: str
    title: str
    snippet: str

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("SearchHit.url must not be empty")


_MIN_REQUEST_GAP_S: float = 1.5
"""Minimum seconds between consecutive SearXNG HTTP requests (global).
Higher gap (1.5s vs 0.5s) dramatically reduces engine rate-limit cascades.
Most scraping-based engines (Bing, Startpage) tolerate 1 req/s but collapse
under burst patterns. Combined with per-page delay and concurrency semaphore,
this produces ~0.7 req/s — sustainable for long research sessions."""

_BACKOFF_MAX_S: float = 60.0
"""Maximum global backoff when upstream engines are persistently down."""


class SearXNGProvider:
    """HTTP adapter for the SearXNG JSON API.

    Concurrency bounded by ``asyncio.Semaphore(config.max_concurrent)``,
    symmetric with LLM, embed, and browser clients. A global rate limiter
    (``_last_request_lock`` + minimum gap) prevents burst patterns that
    cause upstream engine suspensions, even when many research sessions
    query concurrently.

    Circuit-breaker: when consecutive queries return with all engines
    suspended, a global backoff grows exponentially (5s → 10s → … → 60s)
    to let upstream rate limits cool. Any query that returns results
    resets the backoff immediately.
    """

    def __init__(self, config: SearXNGConfig) -> None:
        self._config = config
        self._client = httpx.AsyncClient(base_url=config.base_url, timeout=config.timeout_s)
        self._sem = asyncio.Semaphore(config.max_concurrent)
        self._last_request_time: float = 0.0
        self._rate_lock = asyncio.Lock()
        self._consecutive_all_down: int = 0
        self._backoff_lock = asyncio.Lock()
        self._ready = False

    async def wait_ready(self, *, max_wait_s: float = 120.0, poll_s: float = 5.0) -> None:
        """Block until SearXNG returns results for a trivial probe query.

        Prevents wasted research cycles when SearXNG engines haven't warmed
        up after container restart. Called once at startup before any research.
        """
        if self._ready:
            return
        t0 = time.monotonic()
        while time.monotonic() - t0 < max_wait_s:
            try:
                resp = await self._client.get(
                    "/search", params={"q": "test", "format": "json"}, timeout=10.0
                )
                if resp.status_code == 200:
                    data = resp.json()
                    results = data.get("results", [])
                    if results:
                        self._ready = True
                        elapsed = time.monotonic() - t0
                        log.info(
                            "SEARXNG_READY: engines responding after %.1fs, %d results",
                            elapsed,
                            len(results),
                        )
                        return
            except (httpx.HTTPError, OSError, ValueError):
                pass
            log.debug("SEARXNG_WARMUP: engines not ready, retrying in %.0fs", poll_s)
            await asyncio.sleep(poll_s)
        log.warning(
            "SEARXNG_WARMUP_TIMEOUT: proceeding after %.0fs without confirmation",
            max_wait_s,
        )
        self._ready = True

    async def search(
        self,
        query: str,
        *,
        max_pages: int | None = None,
    ) -> tuple[tuple[SearchHit, ...], tuple[str, ...]]:
        """Search SearXNG, returning ``(hits, suggestions)``.

        Queries pass through verbatim. Each HTTP call acquires a semaphore
        slot. With max_concurrent=1, requests serialize naturally.

        max_pages overrides config.max_pages when set — used by discovery
        queries that need breadth (many queries × few pages) rather than
        depth (few queries × many pages).
        """
        limit = self._config.max_results
        base_params: dict[str, str | int] = {
            "q": query,
            "format": "json",
        }
        if self._config.language:
            base_params["language"] = self._config.language
        if self._config.categories:
            base_params["categories"] = self._config.categories
        if self._config.time_range:
            base_params["time_range"] = self._config.time_range

        await self._apply_backoff()

        hits: list[SearchHit] = []
        suggestions: tuple[str, ...] = ()
        seen_urls: set[str] = set()
        all_engines_down = False
        max_pages = max_pages if max_pages is not None else self._config.max_pages
        for pageno in range(1, max_pages + 1):
            if pageno > 1:
                await asyncio.sleep(_MIN_REQUEST_GAP_S)
            params = {**base_params, "pageno": pageno}
            data = await self._fetch_page(query, params, pageno)
            if data is None:
                break
            page_results = data.get("results", [])
            if pageno == 1:
                suggestions = tuple(str(s) for s in data.get("suggestions", []))
                unresponsive: list[Any] = data.get("unresponsive_engines", [])
                if unresponsive:
                    engine_names: list[str] = [
                        str(e[0]) if isinstance(e, list) else str(e) for e in unresponsive
                    ]
                    log.warning(
                        "SEARCH_ENGINES_DOWN: query=%r engines=%s",
                        query[:80],
                        engine_names,
                    )
                    if not page_results:
                        all_engines_down = True
            if not page_results:
                if pageno == 1:
                    log.warning("SEARCH_EMPTY: query=%r page=1 no results", query[:80])
                break
            for item in page_results:
                if len(hits) >= limit:
                    break
                url = str(item.get("url", ""))
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                hits.append(
                    SearchHit(
                        url=url,
                        title=str(item.get("title", "")),
                        snippet=str(item.get("content", "")),
                    )
                )
            if len(hits) >= limit:
                break

        self._update_backoff(all_engines_down)
        return tuple(hits), suggestions

    async def _apply_backoff(self) -> None:
        """Wait if circuit-breaker is active from consecutive all-down responses."""
        async with self._backoff_lock:
            n = self._consecutive_all_down
        if n < 3:
            return
        delay = min(5.0 * (2 ** (n - 3)), _BACKOFF_MAX_S)
        log.info("SEARCH_BACKOFF: %d consecutive all-down, waiting %.1fs", n, delay)
        await asyncio.sleep(delay)

    def _update_backoff(self, all_down: bool) -> None:
        """Update circuit-breaker state (not async — just an int update)."""
        if all_down:
            self._consecutive_all_down += 1
        else:
            if self._consecutive_all_down > 0:
                log.info(
                    "SEARCH_BACKOFF_RESET: engines recovered after %d consecutive failures",
                    self._consecutive_all_down,
                )
            self._consecutive_all_down = 0

    async def _fetch_page(
        self,
        query: str,
        params: dict[str, str | int],
        pageno: int,
        *,
        _max_retries: int = 2,
    ) -> dict[str, Any] | None:
        """Fetch a single SearXNG result page with retry + exponential backoff.

        Retries on transient HTTP errors (network failures, 429 rate limits,
        5xx server errors). Returns parsed JSON or None on permanent failure.
        """
        for attempt in range(_max_retries + 1):
            async with self._sem:
                async with self._rate_lock:
                    now = time.monotonic()
                    gap = _MIN_REQUEST_GAP_S - (now - self._last_request_time)
                    if gap > 0:
                        await asyncio.sleep(gap)
                    self._last_request_time = time.monotonic()
                try:
                    response = await self._client.get("/search", params=params)
                except httpx.HTTPError as exc:
                    log.warning(
                        "SEARCH_HTTP_FAIL: query=%r page=%d attempt=%d %s(%s)",
                        query[:60],
                        pageno,
                        attempt,
                        type(exc).__name__,
                        exc,
                    )
                    if attempt < _max_retries:
                        await asyncio.sleep(1.0 * (2**attempt))
                        continue
                    return None
            if response.status_code == 429:
                if attempt < _max_retries:
                    delay = 2.0 * (2**attempt)
                    log.info("SEARCH_429_BACKOFF: query=%r delay=%.1fs", query[:60], delay)
                    await asyncio.sleep(delay)
                    continue
                log.warning("SEARCH_RATE_LIMIT: query=%r — exhausted retries", query[:60])
                return None
            if response.status_code >= 500:
                if attempt < _max_retries:
                    await asyncio.sleep(1.0 * (2**attempt))
                    continue
                log.warning("SEARCH_HTTP_%d: query=%r", response.status_code, query[:60])
                return None
            if response.status_code >= 400:
                log.warning("SEARCH_HTTP_%d: query=%r", response.status_code, query[:60])
                return None
            try:
                result: dict[str, Any] = response.json()
                return result
            except (ValueError, KeyError):
                log.warning("SEARCH_PARSE_FAIL: non-JSON response for query=%r", query[:60])
                return None
        return None

    async def close(self) -> None:
        await self._client.aclose()

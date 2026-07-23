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

Search operators (site:, filetype:, intitle:, etc.) are passed through
verbatim — the agent decides what operators to use based on its reasoning;
stripping them silently would violate agent autonomy.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, cast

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


_MIN_REQUEST_GAP_S: float = 3.0
"""Base minimum seconds between consecutive SearXNG HTTP requests.

Raised from 2.0s to reduce upstream rate-limit triggers. With 3 engines
per general-web query (bing, duckduckgo, brave), SearXNG fans out each
request — 3s between Lethe calls means ~1s per engine on average."""

_PRESSURE_REQUEST_GAP_S: float = 6.0
"""Gap when engines are under pressure (any engine down). Higher gap lets
suspended engines recover between requests. Applied when engine health
tracking shows active suspensions."""

_BACKOFF_MAX_S: float = 60.0
"""Maximum global backoff when upstream engines are persistently down.

Reduced from 120s: with shorter SearXNG ban times (30-300s) and more
engines, a 120s cap was longer than most bans themselves. 60s is still
enough to span 2 ban cycles while not starving long research sessions."""

_CIRCUIT_OPEN_THRESHOLD: int = 3
"""Consecutive mostly-down queries before the circuit breaker opens.

With 8 active engines and ``_MOSTLY_DOWN_THRESHOLD=4``, the circuit
trips when 4+ engines are unresponsive for 3 queries in a row. This
catches sustained degradation (e.g. DuckDuckGo CAPTCHA cascade + ArXiv
timeout) while tolerating isolated single-engine blips."""

_MOSTLY_DOWN_THRESHOLD: int = 4
"""Unresponsive engines count at which the query counts as "mostly down".
With 8 active engines (2 general-web: bing, brave; 2 academic: arxiv,
crossref; 1 news: bing news; 2 reference: wikipedia, wikidata) —
4 down means only 4 remain (50% degraded).
Lowered from 7: previous threshold required 7/8 engines down, making
the circuit breaker effectively dead. DuckDuckGo disabled due to
persistent CAPTCHA/VQD failures; Brave re-enabled as replacement."""

_CIRCUIT_PROBE_INTERVAL_S: float = 45.0
"""Seconds between recovery probes when circuit is open.

Reduced from 180s to match shorter SearXNG ban times (30-300s). With
ban_time_on_fail=30s, a 180s probe interval meant waiting 6x longer
than the actual ban. 45s gives engines 1-2 ban cycles to recover
before we re-check."""


class SearXNGProvider:
    """HTTP adapter for the SearXNG JSON API.

    Concurrency bounded by ``asyncio.Semaphore(config.max_concurrent)``,
    symmetric with LLM, embed, and browser clients. A global rate limiter
    (``_last_request_lock`` + minimum gap) prevents burst patterns that
    cause upstream engine suspensions, even when many research sessions
    query concurrently.

    Circuit-breaker: when consecutive queries return with most engines
    suspended (``_MOSTLY_DOWN_THRESHOLD``), a global backoff grows
    exponentially (10s → 20s → … → 120s cap) to let upstream rate
    limits cool. Any query that returns results resets immediately.
    """

    def __init__(self, config: SearXNGConfig) -> None:
        self._config = config
        self._client = httpx.AsyncClient(base_url=config.base_url, timeout=config.timeout_s)
        self._sem = asyncio.Semaphore(config.max_concurrent)
        self._last_request_time: float = 0.0
        self._rate_lock = asyncio.Lock()
        self._consecutive_all_down: int = 0
        self._backoff_lock = asyncio.Lock()
        self._last_probe_time: float = time.monotonic()
        self._ready = False
        self._engine_down_counts: dict[str, int] = {}
        self._engine_query_count: int = 0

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
            except (httpx.HTTPError, OSError, ValueError) as exc:
                log.debug("SEARXNG_WARMUP_ERR: %s", exc)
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

        Short-circuits immediately when the circuit breaker is open,
        returning empty results to prevent wasted HTTP round-trips.
        The caller (ResearchEngine) checks is_circuit_open to gate
        discovery queries — but individual search() calls also need
        this guard because discovery queries are issued sequentially.
        """
        if self.is_circuit_open:
            now = time.monotonic()
            since_probe = now - self._last_probe_time
            if since_probe < _CIRCUIT_PROBE_INTERVAL_S:
                log.debug("SEARCH_CIRCUIT_SKIP: query=%r (circuit open)", query[:60])
                return (), ()
            log.info(
                "SEARCH_CIRCUIT_PROBE: allowing query through after %.0fs to test recovery",
                since_probe,
            )
            self._last_probe_time = now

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
        mostly_down = False
        max_pages = max_pages if max_pages is not None else self._config.max_pages
        transport_failed = False
        for pageno in range(1, max_pages + 1):
            if pageno > 1:
                await asyncio.sleep(_MIN_REQUEST_GAP_S)
            params = {**base_params, "pageno": pageno}
            data = await self._fetch_page(query, params, pageno)
            if data is None:
                transport_failed = True
                break
            page_results = data.get("results", [])
            if pageno == 1:
                suggestions = tuple(str(s) for s in data.get("suggestions", []))
                unresponsive: list[Any] = data.get("unresponsive_engines", [])
                if unresponsive:
                    engine_names: list[str] = []
                    for e in unresponsive:
                        try:
                            engine_names.append(str(e[0]))
                        except (TypeError, IndexError, KeyError):
                            engine_names.append(str(e))
                    n_down = len(engine_names)
                    for name in engine_names:
                        self._engine_down_counts[name] = self._engine_down_counts.get(name, 0) + 1
                    self._engine_query_count += 1
                    log.warning(
                        "SEARCH_ENGINES_DOWN: query=%r engines=%s (%d down, %d results)",
                        query[:80],
                        engine_names,
                        n_down,
                        len(page_results),
                    )
                    if self._engine_query_count % 20 == 0:
                        sorted_engines = sorted(
                            self._engine_down_counts.items(),
                            key=lambda x: x[1],
                            reverse=True,
                        )
                        log.info(
                            "SEARCH_ENGINE_HEALTH: queries=%d down_counts=%s",
                            self._engine_query_count,
                            dict(sorted_engines[:10]),
                        )
                    if n_down >= _MOSTLY_DOWN_THRESHOLD:
                        mostly_down = True
            if not page_results:
                if pageno == 1:
                    log.warning("SEARCH_EMPTY: query=%r page=1 no results", query[:80])
                break
            for raw_item in page_results:
                if len(hits) >= limit:
                    break
                if not isinstance(raw_item, dict):
                    continue
                item = cast("dict[str, object]", raw_item)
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

        effective_down = mostly_down or (transport_failed and not hits)
        await self._update_backoff(effective_down, has_results=len(hits) > 0)
        return tuple(hits), suggestions

    @property
    def is_circuit_open(self) -> bool:
        """True when the circuit breaker is active (engines persistently down)."""
        return self._consecutive_all_down >= _CIRCUIT_OPEN_THRESHOLD

    async def _apply_backoff(self) -> None:
        """Wait if circuit-breaker is active from consecutive all-down responses."""
        async with self._backoff_lock:
            n = self._consecutive_all_down
        if n < _CIRCUIT_OPEN_THRESHOLD:
            return
        delay = min(10.0 * (2 ** (n - _CIRCUIT_OPEN_THRESHOLD)), _BACKOFF_MAX_S)
        log.info("SEARCH_BACKOFF: %d consecutive all-down, waiting %.1fs", n, delay)
        await asyncio.sleep(delay)

    async def _update_backoff(self, mostly_down: bool, *, has_results: bool = False) -> None:
        """Update circuit-breaker state under the backoff lock.

        Recovery condition: engines not mostly-down, OR a probe returned
        results despite degraded engine health. The probe exists to test
        whether search is *usable*, not whether every engine is healthy.
        """
        async with self._backoff_lock:
            if mostly_down and not has_results:
                self._consecutive_all_down += 1
            else:
                if self._consecutive_all_down > 0:
                    log.info(
                        "SEARCH_BACKOFF_RESET: recovered after %d consecutive failures "
                        "(has_results=%s mostly_down=%s)",
                        self._consecutive_all_down,
                        has_results,
                        mostly_down,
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

        Rate-limiting sleep happens BEFORE acquiring the semaphore so we
        don't hold a concurrency slot during the gap wait.
        """
        for attempt in range(_max_retries + 1):
            response: httpx.Response | None = None
            async with self._rate_lock:
                now = time.monotonic()
                async with self._backoff_lock:
                    under_pressure = self._consecutive_all_down > 0
                min_gap = _PRESSURE_REQUEST_GAP_S if under_pressure else _MIN_REQUEST_GAP_S
                gap = min_gap - (now - self._last_request_time)
                if gap > 0:
                    await asyncio.sleep(gap)
                self._last_request_time = time.monotonic()
            async with self._sem:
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
            if response is None:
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

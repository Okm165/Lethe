"""Content fetch orchestrator.

Primary path: CloakBrowser handles JS-rendered pages with stealth
(Cloudflare bypass, fingerprint resistance). Fallback: HTTP via
Trafilatura extraction for pages where the browser render fails
(timeouts, render errors). An optional SOCKS proxy can be configured
for either path via ``LETHE_PROXY_URL``.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import re
import time as _time
from typing import TYPE_CHECKING, Final

import httpx

from lethe.drivers.browser import PageKind, proxy_url_for_domain
from lethe.search.adapters import EMPTY_FETCH, FetchResult, normalize_domain
from lethe.search.adapters import html as html_adapter
from lethe.search.adapters import pdf as pdf_adapter
from lethe.search.adapters import video as video_adapter

if TYPE_CHECKING:
    from lethe.drivers.browser import BrowserPool, RenderedPage
    from lethe.drivers.stt import STTClient

log = logging.getLogger(__name__)

_FALLBACK_MAX_BODY: Final[int] = 5 * 1024 * 1024
_FALLBACK_MAX_PDF: Final[int] = 10 * 1024 * 1024

_DIRECT_ACCESS_DOMAINS: Final[frozenset[str]] = frozenset(
    {
        # EU institutions — public legislative content, no anonymization needed
        "europa.eu",
        "ec.europa.eu",
        "eur-lex.europa.eu",
        "consilium.europa.eu",
        # US government — public records, Tor-blocked on many .gov sites
        "congress.gov",
        "govinfo.gov",
        "senate.gov",
        "house.gov",
        "whitehouse.gov",
        "gao.gov",
        "cbo.gov",
        "federalregister.gov",
        "regulations.gov",
        "supremecourt.gov",
        "uscourts.gov",
        "justice.gov",
        "state.gov",
        "treasury.gov",
        "sec.gov",
        "ftc.gov",
        "fcc.gov",
        "epa.gov",
        "nih.gov",
        "cdc.gov",
        "fda.gov",
        "nasa.gov",
        "nsf.gov",
        "ed.gov",
        # Academic / open-access — direct HTTP is faster and always works
        "arxiv.org",
        "github.com",
        "githubusercontent.com",
        "scholar.google.com",
        "pubmed.ncbi.nlm.nih.gov",
        # UK government
        "gov.uk",
        "legislation.gov.uk",
        "parliament.uk",
    }
)
"""Domains served via direct HTTP (no CloakBrowser, no Tor proxy).

These are public institutions and open-access sites that:
1. Don't require anonymization (public legislative/academic content)
2. Often block Tor exit nodes (46 congress.gov failures in CLARITY session)
3. Respond faster and more reliably via direct HTTP
The domain match is suffix-based: 'congress.gov' matches 'www.congress.gov'."""

_ARXIV_MIN_GAP_S: Final[float] = 3.0
"""arXiv API TOS requests ≤1 req/3s. Rate-limit direct HTTP fetches."""
_arxiv_lock = asyncio.Lock()
_arxiv_last_ts: float = 0.0


async def _arxiv_rate_limit() -> None:
    """Enforce arXiv's 1-request-per-3-seconds policy."""
    global _arxiv_last_ts
    async with _arxiv_lock:
        gap = _ARXIV_MIN_GAP_S - (_time.monotonic() - _arxiv_last_ts)
        if gap > 0:
            await asyncio.sleep(gap)
        _arxiv_last_ts = _time.monotonic()


_GITHUB_BLOB_RE = re.compile(
    r"^(https?://github\.com/[^/]+/[^/]+/)blob/(.+)$",
    re.IGNORECASE,
)


def _rewrite_github_blob(url: str) -> str:
    """Convert GitHub blob viewer URLs to raw download URLs.

    GitHub blob pages serve HTML (the web UI viewer), not the file
    content. For PDFs and other binary files this causes parse failures.
    Rewriting blob/ → raw/ produces a direct download URL.
    """
    m = _GITHUB_BLOB_RE.match(url)
    if m:
        raw_url = f"{m.group(1)}raw/{m.group(2)}"
        log.info("GITHUB_BLOB_REWRITE: %s → %s", url[:100], raw_url[:100])
        return raw_url
    return url


_FALLBACK_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/146.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class BoundedCrawlProvider:
    """Orchestrates content extraction with browser + HTTP fallback.

    ``fetch_one()`` tries CloakBrowser first. On failure (403, timeout,
    render error), retries via HTTP + Trafilatura extraction. An optional
    proxy (``proxy_url``) routes fallback traffic through SOCKS if set.
    """

    def __init__(
        self,
        browser: BrowserPool,
        stt: STTClient,
        *,
        page_timeout_ms: int = 30_000,
        stt_max_duration_s: int = 600,
        fallback_concurrency: int = 12,
        proxy_urls: list[str] | None = None,
    ) -> None:
        self._browser = browser
        self._stt = stt
        self._page_timeout_ms = page_timeout_ms
        self._stt_max_duration_s = stt_max_duration_s
        self._fallback_sem = asyncio.Semaphore(fallback_concurrency)
        self._proxy_pool: tuple[str, ...] = tuple(proxy_urls) if proxy_urls else ()
        self._proxy_counter = itertools.count()
        self._fallback_timeout = min(page_timeout_ms / 1000.0, 45.0)
        if self._proxy_pool:
            log.info(
                "CRAWLER_INIT: fallback via %d proxy(ies): %s",
                len(self._proxy_pool),
                ", ".join(p[:40] for p in self._proxy_pool),
            )
        else:
            log.info("CRAWLER_INIT: fallback HTTP is direct (no proxy)")

    async def fetch_one(self, url: str) -> FetchResult:
        """Fetch and extract a URL with wall-clock cap.

        Browser render first, HTTP fallback on failure. Total per-URL
        time capped to prevent PyAV/STT/Tor stalls from burning minutes.
        """
        wall_clock_s = self._page_timeout_ms / 1000.0 + 30.0
        try:
            return await asyncio.wait_for(self._fetch_one_inner(url), timeout=wall_clock_s)
        except TimeoutError:
            log.warning("FETCH_WALL_TIMEOUT: url=%s cap=%.0fs", url[:80], wall_clock_s)
            return EMPTY_FETCH

    async def _fetch_one_inner(self, url: str) -> FetchResult:
        url = _rewrite_github_blob(url)
        domain = normalize_domain(url)
        is_direct = any(domain == d or domain.endswith(f".{d}") for d in _DIRECT_ACCESS_DOMAINS)
        if is_direct:
            if "arxiv.org" in domain:
                await _arxiv_rate_limit()
            return await self._fetch_fallback(url)
        rendered = await self._browser.render(url, timeout_ms=self._page_timeout_ms)
        if rendered:
            try:
                result = await self._extract(url, rendered)
                if result.chunks:
                    log.info(
                        "BROWSER_EXTRACT_OK: url=%s kind=%s chunks=%d",
                        url[:100],
                        rendered.kind.value,
                        len(result.chunks),
                    )
                    return result
            except Exception as exc:
                msg = str(exc).split("\n", 1)[0][:100]
                log.warning(
                    "ADAPTER_FAIL: url=%s kind=%s %s(%s)",
                    url[:80],
                    rendered.kind.value,
                    type(exc).__name__,
                    msg,
                )
        else:
            log.warning("RENDER_EMPTY: url=%s — browser returned nothing", url[:80])

        return await self._fetch_fallback(url)

    async def _extract(self, url: str, rendered: RenderedPage) -> FetchResult:
        """Route rendered page to content adapter. Async for STT I/O.

        Video path: attempt PyAV + Whisper transcription. Any failure
        at any stage falls through to HTML extraction from the same page.
        Returns EMPTY_FETCH only when all paths produce nothing.
        """
        if rendered.kind == PageKind.PDF:
            result = await asyncio.to_thread(pdf_adapter.process_pdf, url, rendered.pdf_bytes)
            return result if result.chunks else EMPTY_FETCH

        if rendered.kind == PageKind.VIDEO and rendered.media_bytes:
            try:
                wav = await asyncio.wait_for(
                    asyncio.to_thread(
                        video_adapter.to_whisper_wav,
                        rendered.media_bytes,
                        max_duration_s=self._stt_max_duration_s,
                    ),
                    timeout=45.0,
                )
            except TimeoutError:
                log.warning("PYAV_TIMEOUT: url=%s media=%d", url[:80], len(rendered.media_bytes))
                wav = None
            if wav:
                segments = await self._stt.transcribe(wav)
                if segments:
                    result = video_adapter.process_video(url, segments, rendered.html)
                    if result.chunks:
                        return result
                    log.debug("VIDEO_EMPTY_RESULT: url=%s segments=%d", url[:120], len(segments))
                else:
                    log.warning(
                        "STT_NO_SEGMENTS: url=%s wav_size=%d — falling back to HTML",
                        url[:120],
                        len(wav),
                    )
            else:
                log.debug(
                    "PYAV_NO_WAV: url=%s media=%d — not a convertible media format",
                    url[:120],
                    len(rendered.media_bytes),
                )
        inner_text = getattr(rendered, "inner_text", "")
        result = await asyncio.to_thread(html_adapter.process_page, url, rendered.html, inner_text)
        if not result.chunks:
            log.warning(
                "EXTRACT_EMPTY: url=%s html_len=%d txt_len=%d",
                url[:120],
                len(rendered.html),
                len(inner_text),
            )
        return result

    def _next_proxy(self) -> str:
        """Round-robin proxy from the pool. Empty string when no proxies."""
        if not self._proxy_pool:
            return ""
        return self._proxy_pool[next(self._proxy_counter) % len(self._proxy_pool)]

    _FALLBACK_MAX_ATTEMPTS: int = 3

    async def _fetch_fallback(self, url: str) -> FetchResult:
        """Fallback HTTP fetch + Trafilatura extraction.

        When proxies are configured, round-robins across the pool with
        per-domain isolation via IsolateSOCKSAuth — distributes fallback
        traffic across all Tor instances instead of saturating one.

        On transient failure (network error, Tor circuit timeout), rotates
        to the next proxy and retries up to ``_FALLBACK_MAX_ATTEMPTS`` times.
        Auth-blocked responses (401/403) are never retried.

        Public government/academic domains that block Tor get direct access
        (no anonymization needed for public legislative content).
        """
        url = _rewrite_github_blob(url)
        domain = normalize_domain(url)
        needs_direct = any(domain == d or domain.endswith(f".{d}") for d in _DIRECT_ACCESS_DOMAINS)
        max_attempts = (
            1 if needs_direct else min(self._FALLBACK_MAX_ATTEMPTS, len(self._proxy_pool) or 1)
        )
        for attempt in range(max_attempts):
            base_proxy = self._next_proxy() if not needs_direct else ""
            proxy = proxy_url_for_domain(base_proxy, domain) if base_proxy else None
            async with self._fallback_sem:
                try:
                    async with httpx.AsyncClient(
                        headers=_FALLBACK_HEADERS,
                        follow_redirects=True,
                        timeout=self._fallback_timeout,
                        limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
                        proxy=proxy,
                    ) as client:
                        resp = await client.get(url)
                    break
                except (httpx.HTTPError, OSError) as exc:
                    if attempt < max_attempts - 1:
                        log.debug(
                            "FALLBACK_RETRY: url=%s attempt=%d/%d %s — rotating proxy",
                            url[:80],
                            attempt + 1,
                            max_attempts,
                            type(exc).__name__,
                        )
                        continue
                    log.warning(
                        "FALLBACK_FAIL: url=%s %s(%s) attempts=%d",
                        url[:80],
                        type(exc).__name__,
                        str(exc)[:80],
                        max_attempts,
                    )
                    return EMPTY_FETCH
        else:
            return EMPTY_FETCH

        if resp.status_code >= 400:
            if resp.status_code in (401, 403):
                log.warning("FALLBACK_HTTP_%d: url=%s", resp.status_code, url[:100])
                return FetchResult(url=url, chunks=(), auth_blocked=True)
            log.debug("FALLBACK_HTTP_%d: url=%s", resp.status_code, url[:100])
            return EMPTY_FETCH

        body_size = len(resp.content)
        if body_size > _FALLBACK_MAX_BODY:
            log.debug(
                "FALLBACK_TOO_LARGE: url=%s size=%d limit=%d",
                url[:80],
                body_size,
                _FALLBACK_MAX_BODY,
            )
            return EMPTY_FETCH

        ct = resp.headers.get("content-type", "")
        if "pdf" in ct or url.lower().endswith(".pdf"):
            pdf_bytes = resp.content
            if len(pdf_bytes) > _FALLBACK_MAX_PDF:
                log.debug(
                    "FALLBACK_PDF_TOO_LARGE: url=%s size=%d limit=%d",
                    url[:80],
                    len(pdf_bytes),
                    _FALLBACK_MAX_PDF,
                )
                return EMPTY_FETCH
            if pdf_bytes:
                result = await asyncio.to_thread(pdf_adapter.process_pdf, url, pdf_bytes)
                if result.chunks:
                    log.info("FALLBACK_PDF_OK: url=%s chunks=%d", url[:100], len(result.chunks))
                    return result
            return EMPTY_FETCH

        html = resp.text
        if not html:
            return EMPTY_FETCH

        result = await asyncio.to_thread(html_adapter.process_page, url, html)
        if not result.chunks:
            log.warning("FALLBACK_EXTRACT_EMPTY: url=%s html_len=%d", url[:80], len(html))
            return EMPTY_FETCH

        log.info("FALLBACK_OK: url=%s chunks=%d", url[:100], len(result.chunks))
        return result

"""Content fetch orchestrator — all traffic routed through Tor.

Primary path: CloakBrowser over Tor handles JS-rendered pages with full
stealth (Cloudflare bypass, fingerprint resistance). Fallback: HTTP via
the same Tor SOCKS proxy + Trafilatura extraction for pages where the
browser render fails (timeouts, render errors).

Both paths route through Tor for anonymity. The fallback uses a simpler
HTTP client (no JS rendering) which succeeds on static/SSR HTML that
CloakBrowser's full render pipeline fails to extract.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Final
from urllib.parse import urlparse

import httpx

from lethe.drivers.browser import PageKind, proxy_url_for_domain
from lethe.search.adapters import EMPTY_FETCH, FetchResult
from lethe.search.adapters import html as html_adapter
from lethe.search.adapters import pdf as pdf_adapter
from lethe.search.adapters import video as video_adapter

if TYPE_CHECKING:
    from lethe.drivers.browser import BrowserClient, RenderedPage
    from lethe.drivers.stt import STTClient

log = logging.getLogger(__name__)

_FALLBACK_MAX_BODY: Final[int] = 5 * 1024 * 1024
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
    """Orchestrates content extraction — all traffic routed through Tor.

    ``fetch_one()`` tries CloakBrowser (Tor) first. On failure (403, timeout,
    render error), retries via HTTP through the same Tor SOCKS proxy +
    Trafilatura extraction. Both paths maintain Tor anonymity.
    """

    def __init__(
        self,
        browser: BrowserClient,
        stt: STTClient,
        *,
        page_timeout_ms: int = 30_000,
        stt_max_duration_s: int = 600,
        fallback_concurrency: int = 12,
        proxy_url: str = "",
    ) -> None:
        self._browser = browser
        self._stt = stt
        self._page_timeout_ms = page_timeout_ms
        self._stt_max_duration_s = stt_max_duration_s
        self._fallback_sem = asyncio.Semaphore(fallback_concurrency)
        self._fallback_concurrency = fallback_concurrency
        self._fallback_proxy = proxy_url
        self._fallback_timeout = page_timeout_ms / 1000.0
        if proxy_url:
            log.info("CRAWLER_INIT: fallback via Tor proxy=%s (per-domain isolation)", proxy_url)
        else:
            log.warning("CRAWLER_INIT: no proxy configured — fallback HTTP is direct (no Tor)")

    async def fetch_one(self, url: str) -> FetchResult:
        """Fetch and extract a URL with wall-clock cap.

        Browser render first, HTTP fallback on failure. Total per-URL
        time capped to prevent PyAV/STT/Tor stalls from burning minutes.
        """
        wall_clock_s = self._page_timeout_ms / 1000.0 + 90.0
        try:
            return await asyncio.wait_for(self._fetch_one_inner(url), timeout=wall_clock_s)
        except TimeoutError:
            log.warning("FETCH_WALL_TIMEOUT: url=%s cap=%.0fs", url[:80], wall_clock_s)
            return EMPTY_FETCH

    async def _fetch_one_inner(self, url: str) -> FetchResult:
        rendered = await self._browser.render(url, timeout_ms=self._page_timeout_ms)
        if rendered:
            try:
                result = await self._extract(url, rendered)
                if result.chunks:
                    return result
            except (OSError, ValueError) as exc:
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
            result = pdf_adapter.process_pdf(url, rendered.pdf_bytes)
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
        result = html_adapter.process_page(url, rendered.html)
        if not result.chunks:
            log.debug("EXTRACT_EMPTY: url=%s html_len=%d", url[:120], len(rendered.html))
        return result

    async def _fetch_fallback(self, url: str) -> FetchResult:
        """Fallback HTTP fetch via Tor SOCKS proxy + Trafilatura extraction.

        Uses per-domain Tor circuit isolation (IsolateSOCKSAuth) to prevent
        all fallback traffic from sharing one circuit — fixes PoolTimeout
        under concurrent load.
        """
        domain = urlparse(url).netloc.lower().removeprefix("www.")
        proxy = (
            proxy_url_for_domain(self._fallback_proxy, domain) if self._fallback_proxy else None
        )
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
            except (httpx.HTTPError, OSError) as exc:
                log.warning(
                    "FALLBACK_FAIL: url=%s %s(%s)",
                    url[:80],
                    type(exc).__name__,
                    str(exc)[:80],
                )
                return EMPTY_FETCH

        if resp.status_code >= 400:
            if resp.status_code == 403:
                log.warning("FALLBACK_HTTP_403: url=%s", url[:100])
            else:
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
            if pdf_bytes:
                result = pdf_adapter.process_pdf(url, pdf_bytes)
                if result.chunks:
                    log.info("FALLBACK_PDF_OK: url=%s chunks=%d", url[:100], len(result.chunks))
                    return result
            return EMPTY_FETCH

        html = resp.text
        if not html:
            return EMPTY_FETCH

        result = html_adapter.process_page(url, html)
        if not result.chunks:
            log.debug("FALLBACK_EXTRACT_EMPTY: url=%s", url[:80])
            return EMPTY_FETCH

        log.info("FALLBACK_OK: url=%s chunks=%d", url[:100], len(result.chunks))
        return result

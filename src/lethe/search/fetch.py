"""Content fetch orchestrator — CloakBrowser (Tor) with clearnet HTTP fallback.

Primary path: CloakBrowser over Tor handles JS-rendered pages with full
stealth (Cloudflare bypass, fingerprint resistance). Fallback: direct
clearnet HTTP + Trafilatura for sites that block Tor exit nodes but serve
static/SSR HTML (medium.com, etherscan.io, blockworks.co, etc.).

The fallback dramatically increases URL yield — Tor-hostile sites are
often the highest-quality research sources (crypto news, analytics,
block explorers). Without it, ~40% of discovered URLs return empty.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Final

import httpx

from lethe.drivers.browser import PageKind
from lethe.search.adapters import EMPTY_FETCH, FetchResult
from lethe.search.adapters import html as html_adapter
from lethe.search.adapters import pdf as pdf_adapter
from lethe.search.adapters import video as video_adapter

if TYPE_CHECKING:
    from lethe.drivers.browser import BrowserClient, RenderedPage
    from lethe.drivers.stt import STTClient

log = logging.getLogger(__name__)

_CLEARNET_MAX_BODY: Final[int] = 5 * 1024 * 1024
_CLEARNET_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/146.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class BoundedCrawlProvider:
    """Orchestrates content extraction with Tor-first, clearnet-fallback strategy.

    ``fetch_one()`` tries CloakBrowser (Tor) first. On failure (403, timeout,
    render error), retries via direct clearnet HTTP + Trafilatura extraction.
    Concurrency on the clearnet path is bounded by a separate semaphore.
    """

    def __init__(
        self,
        browser: BrowserClient,
        stt: STTClient,
        *,
        page_timeout_ms: int = 30_000,
        stt_max_duration_s: int = 600,
        clearnet_concurrency: int = 12,
    ) -> None:
        self._browser = browser
        self._stt = stt
        self._page_timeout_ms = page_timeout_ms
        self._stt_max_duration_s = stt_max_duration_s
        self._clearnet_sem = asyncio.Semaphore(clearnet_concurrency)
        self._clearnet_client = httpx.AsyncClient(
            headers=_CLEARNET_HEADERS,
            follow_redirects=True,
            timeout=page_timeout_ms / 1000.0,
            limits=httpx.Limits(max_connections=clearnet_concurrency, max_keepalive_connections=8),
        )

    async def fetch_one(self, url: str) -> FetchResult:
        """Fetch and extract a URL. Tor first, clearnet fallback on failure."""
        rendered = await self._browser.render(url, timeout_ms=self._page_timeout_ms)
        if rendered:
            try:
                result = await self._extract(url, rendered)
                if not result.is_empty:
                    return result
            except (OSError, ValueError) as exc:
                msg = str(exc).split("\n", 1)[0][:100]
                log.debug(
                    "ADAPTER_FAIL: url=%s kind=%s %s(%s)",
                    url[:80],
                    rendered.kind.value,
                    type(exc).__name__,
                    msg,
                )

        return await self._fetch_clearnet(url)

    async def _extract(self, url: str, rendered: RenderedPage) -> FetchResult:
        """Route rendered page to content adapter. Async for STT I/O.

        Video path: attempt PyAV + Whisper transcription. Any failure
        at any stage falls through to HTML extraction from the same page.
        Returns EMPTY_FETCH only when all paths produce nothing.
        """
        if rendered.kind == PageKind.PDF:
            result = pdf_adapter.process_pdf(url, rendered.pdf_bytes)
            return result if not result.is_empty else EMPTY_FETCH

        if rendered.kind == PageKind.VIDEO and rendered.media_bytes:
            wav = await asyncio.to_thread(
                video_adapter.to_whisper_wav,
                rendered.media_bytes,
                max_duration_s=self._stt_max_duration_s,
            )
            if wav:
                segments = await self._stt.transcribe(wav)
                if segments:
                    result = video_adapter.process_video(url, segments, rendered.html)
                    if not result.is_empty:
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
        if result.is_empty:
            log.debug("EXTRACT_EMPTY: url=%s html_len=%d", url[:120], len(rendered.html))
        return result

    async def _fetch_clearnet(self, url: str) -> FetchResult:
        """Direct clearnet HTTP fetch + Trafilatura extraction.

        Bypasses Tor entirely — used as fallback when CloakBrowser fails
        (403 from Tor-hostile sites, timeouts, render errors). Most
        high-quality research sources (medium.com, etherscan.io, crypto
        news) serve SSR HTML that Trafilatura extracts perfectly.
        """
        async with self._clearnet_sem:
            try:
                resp = await self._clearnet_client.get(url)
            except (httpx.HTTPError, OSError) as exc:
                log.debug(
                    "CLEARNET_FAIL: url=%s %s(%s)",
                    url[:80],
                    type(exc).__name__,
                    str(exc)[:80],
                )
                return EMPTY_FETCH

        if resp.status_code >= 400:
            log.debug("CLEARNET_HTTP_%d: url=%s", resp.status_code, url[:100])
            return EMPTY_FETCH

        ct = resp.headers.get("content-type", "")
        if "pdf" in ct or url.lower().endswith(".pdf"):
            pdf_bytes = resp.content
            if pdf_bytes:
                result = pdf_adapter.process_pdf(url, pdf_bytes)
                if not result.is_empty:
                    log.info("CLEARNET_PDF_OK: url=%s chunks=%d", url[:100], len(result.chunks))
                    return result
            return EMPTY_FETCH

        html = resp.text
        if not html:
            return EMPTY_FETCH

        result = html_adapter.process_page(url, html)
        if result.is_empty:
            log.debug("CLEARNET_EXTRACT_EMPTY: url=%s", url[:80])
            return EMPTY_FETCH

        log.info("CLEARNET_OK: url=%s chunks=%d", url[:100], len(result.chunks))
        return result

    async def close(self) -> None:
        """Release clearnet HTTP client resources."""
        await self._clearnet_client.aclose()

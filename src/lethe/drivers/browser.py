"""Driver: async CloakBrowser CDP client.

Connects to CloakBrowser Docker sidecar via Chrome DevTools Protocol.
Each ``render()`` call gets an isolated browser context (no cookie/state
leakage between URLs). Concurrency bounded by semaphore (configurable
max tabs, ~30MB/tab).

CloakBrowser: Chromium 146 with 58 source-level C++ stealth patches.
Passes Cloudflare Turnstile, reCAPTCHA v3, FingerprintJS, BrowserScan.
Docker sidecar runs ``cloakserve`` on port 9222.

Connection: ``cloakserve`` exposes a management HTTP API at port 9222.
The actual CDP WebSocket is obtained from ``/json/version`` → field
``webSocketDebuggerUrl``. The client resolves this on first connect
and reconnects automatically on sidecar restart.

This is the SOLE content fetcher for all research. SearXNG discovers URLs;
this driver visits them. PDFs are fetched directly via HTTP (Chrome's PDF
viewer intercepts resp.body()). HTML/video still use CDP rendering.

Media interception: CDP Network events capture video/* and audio/*
responses during page load. When media >50KB is intercepted, the page
is classified as VIDEO with both html and media_bytes populated.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import hashlib
import itertools
import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib.parse import urlparse, urlunparse

import httpx
from playwright.async_api import Browser, Playwright, async_playwright

if TYPE_CHECKING:
    from collections.abc import Callable

log = logging.getLogger(__name__)

_MAX_PDF_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MB — larger PDFs timeout during download
_MIN_VIDEO_BYTES: Final = 50_000


def is_media_signature(data: bytes) -> bool:
    """Fast check for known audio/video container magic bytes.

    Rejects JavaScript blobs, HTML fragments, and player initialization
    data before expensive av.open() call. False negatives are acceptable
    (PyAV handles them); false positives waste one av.open().
    """
    if len(data) < 12:
        return False
    if data[4:8] == b"ftyp":
        return True
    head = data[:4]
    if head == b"RIFF" or head == b"fLaC" or head == b"OggS":
        return True
    if data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return True
    return head == b"\x1a\x45\xdf\xa3"


def proxy_url_for_domain(base_proxy: str, domain: str) -> str:
    """Inject per-domain SOCKS5 auth for circuit isolation.

    SOCKS5 proxies that support auth-based isolation (e.g. IsolateSOCKSAuth)
    assign a separate upstream circuit per unique user:pass pair.

    Uses a deterministic hash of the domain as the password so requests
    to the same domain reuse the same Tor circuit. Random auth per request
    caused circuit build storms — hundreds of new circuits for the same
    domain in a single research session. Deterministic auth gives stable
    circuits while still isolating different domains from each other.
    """
    parsed = urlparse(base_proxy)
    if parsed.username:
        return base_proxy
    domain_hash = hashlib.sha256(domain.encode()).hexdigest()[:12]
    auth = f"{domain}:{domain_hash}"
    replaced = parsed._replace(
        netloc=f"{auth}@{parsed.hostname}" + (f":{parsed.port}" if parsed.port else "")
    )
    return urlunparse(replaced)


async def _fetch_pdf_direct(url: str, timeout_ms: int, proxy_url: str = "") -> bytes:
    """Fetch PDF bytes via direct HTTP — bypasses browser PDF viewer.

    Chrome's PDF viewer intercepts application/pdf responses and renders
    them in-page, making resp.body() return the viewer shell (~536 bytes)
    instead of the actual PDF. Direct HTTP sidesteps this entirely.
    PDFs are static documents; they never need JavaScript rendering.

    When proxy_url is set, routes through the SOCKS5 proxy with per-domain
    session isolation via auth-based routing.
    """
    domain = urlparse(url).hostname or "unknown"
    proxy = proxy_url_for_domain(proxy_url, domain) if proxy_url else None
    try:
        async with httpx.AsyncClient(
            proxy=proxy,
            follow_redirects=True,
            timeout=timeout_ms / 1000.0,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        ) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                log.debug("PDF_HTTP_%d: url=%s", resp.status_code, url[:100])
                return b""
            ct = resp.headers.get("content-type", "")
            if "pdf" not in ct and resp.content[:5] != b"%PDF-":
                return b""
            if len(resp.content) > _MAX_PDF_BYTES:
                return b""
            return resp.content
    except (httpx.HTTPError, OSError) as exc:
        log.debug("PDF_FETCH_FAIL: url=%s err=%s(%s)", url[:80], type(exc).__name__, str(exc)[:80])
        return b""


class PageKind(Enum):
    """Discriminant for rendered page content type.

    Based on IANA media type registry (RFC 6838). VIDEO is detected
    post-render via CDP network interception, not Content-Type header.
    """

    HTML = "text/html"
    PDF = "application/pdf"
    VIDEO = "video"


def _classify_content_type(raw: str) -> PageKind:
    """Parse Content-Type header into PageKind.

    Extracts the MIME type (type/subtype) per RFC 6838, ignoring parameters.
    Never returns VIDEO -- video detection is post-render via CDP.
    Unknown types default to HTML since the browser already rendered them.
    """
    mime = raw.split(";", 1)[0].strip().lower()
    if mime == "application/pdf":
        return PageKind.PDF
    return PageKind.HTML


_CDPParams = dict[str, object]
"""CDP event/response payload — narrows Playwright's unparameterized Dict."""


class _CDP(Protocol):
    """Properly-typed subset of Playwright CDPSession.

    Playwright generates CDPSession with bare ``Dict`` (no type params)
    for ``send()``. This protocol declares the actual CDP JSON types.
    A single ``cast`` at session creation narrows the upstream gap;
    all downstream code gets full type safety without wrappers.
    """

    async def send(self, method: str, params: _CDPParams | None = None) -> _CDPParams: ...
    def on(self, event: str, f: Callable[..., None]) -> None: ...
    async def detach(self) -> None: ...


def _on_cdp_response(captured: dict[str, str], params: _CDPParams) -> None:
    """CDP Network.responseReceived handler -- collect media request IDs.

    Captures video/* and audio/* responses for potential STT extraction.
    HLS/DASH manifests are excluded — they cannot be decoded by PyAV
    as single containers and always fail to produce audio.
    """
    resp_raw = params.get("response")
    if not isinstance(resp_raw, dict):
        return
    resp = cast("_CDPParams", resp_raw)
    mime = str(resp.get("mimeType", ""))
    url = str(resp.get("url", ""))
    if "video/" not in mime and "audio/" not in mime:
        return
    rid = str(params.get("requestId", ""))
    if rid:
        captured[rid] = url


_MAX_MEDIA_BYTES: int = 50_000_000


async def _collect_media(cdp: _CDP, captured: dict[str, str]) -> bytes:
    """Fetch the largest intercepted video/audio body with media validation.

    Skips player assets, initialization segments, and CDN manifests by
    requiring valid container magic bytes (ftyp, RIFF, OggS, etc.).
    Returns b'' if no valid media found above _MIN_VIDEO_BYTES.
    Caps at 50 MB to prevent memory exhaustion from large video containers.
    """
    best = b""
    for rid, url in list(captured.items()):
        try:
            body_resp = await cdp.send("Network.getResponseBody", {"requestId": rid})
            raw = str(body_resp.get("body", ""))
            data = base64.b64decode(raw) if body_resp.get("base64Encoded") else raw.encode()
            if len(data) <= len(best):
                continue
            if len(data) > _MAX_MEDIA_BYTES:
                log.info("CDP_MEDIA_TOO_LARGE: size=%dMB url=%s", len(data) // 1_000_000, url[:60])
                continue
            if not is_media_signature(data):
                log.debug(
                    "CDP_SKIP_NON_MEDIA: rid=%s url=%s size=%d", rid[:24], url[:60], len(data)
                )
                continue
            best = data
        except Exception as exc:
            log.debug(
                "CDP_BODY_FAIL: rid=%s url=%s err=%s",
                rid[:24],
                url[:60],
                type(exc).__name__,
            )
    return best if len(best) >= _MIN_VIDEO_BYTES else b""


@dataclass(frozen=True, slots=True)
class RenderedPage:
    """Result of rendering a URL in CloakBrowser.

    Discriminated union on ``kind``: HTML populates ``html``, PDF
    populates ``pdf_bytes``, VIDEO populates both ``html`` and
    ``media_bytes`` (html available for fallback text extraction).

    ``inner_text`` captures the browser's visible text rendering
    (``document.body.innerText``). When Trafilatura fails on DOM HTML,
    inner_text provides a reliable fallback — it reflects what the
    browser actually displayed, including JS-rendered content.
    """

    kind: PageKind
    html: str = ""
    pdf_bytes: bytes = b""
    media_bytes: bytes = b""
    inner_text: str = ""


class BrowserClient:
    """Async client for CloakBrowser Docker sidecar.

    Manages CDP connection lifecycle, page concurrency, and graceful shutdown.
    Each render() gets an isolated browser context (no shared state).
    Reconnects automatically on sidecar restart.
    """

    def __init__(self, cdp_endpoint: str, max_pages: int = 16, proxy_url: str = "") -> None:
        """Connect to CloakBrowser at ``cdp_endpoint`` with at most
        ``max_pages`` concurrent browser contexts (semaphore-governed).
        """
        self._endpoint: Final = cdp_endpoint
        self._proxy_url: Final = proxy_url
        self._sem = asyncio.Semaphore(max_pages)
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._resolved_url: str | None = None
        self._connect_lock = asyncio.Lock()
        self._reconnect_attempted = False

    @property
    def free_slots(self) -> int:
        """Number of available semaphore slots (for pool load balancing)."""
        return self._sem._value  # noqa: SLF001

    async def _ensure_connected(self) -> Browser:
        """Lazy connect + auto-reconnect on sidecar restart.

        CloakBrowser's ``cloakserve`` exposes an HTTP management API at the
        configured port. The actual CDP WebSocket endpoint is dynamic and
        obtained from ``GET /json/version`` → ``webSocketDebuggerUrl``.
        Uses a lock to prevent thundering herd on first connect.
        """
        if self._browser is not None and self._browser.is_connected():
            return self._browser
        async with self._connect_lock:
            if self._browser is not None and self._browser.is_connected():
                return self._browser
            if self._browser is not None:
                with contextlib.suppress(Exception):
                    await self._browser.close()
                self._browser = None
            if self._pw is None:
                self._pw = await async_playwright().start()
            self._resolved_url = await self._resolve_cdp_url()
            self._browser = await asyncio.wait_for(
                self._pw.chromium.connect_over_cdp(self._resolved_url),
                timeout=15.0,
            )
            log.info("Connected to CloakBrowser at %s", self._resolved_url)
        return self._browser

    async def _resolve_cdp_url(self) -> str:
        """Resolve the actual CDP WebSocket URL from CloakBrowser's management API.

        Appends native fingerprint params so CloakBrowser's C++ stealth patches
        handle all fingerprinting. Playwright-level overrides (user_agent, locale,
        timezone_id) are intentionally NOT used — they conflict with CloakBrowser's
        58 source-level patches and can be detected as inconsistent property descriptors.
        """
        parsed = urlparse(self._endpoint)
        port = parsed.port or 9222
        http_base = f"http://{parsed.hostname}:{port}"
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{http_base}/json/version")
            resp.raise_for_status()
            data = resp.json()
        if "webSocketDebuggerUrl" not in data:
            raise RuntimeError(
                f"CDP /json/version missing webSocketDebuggerUrl: {list(data.keys())}"
            )
        ws_url: str = data["webSocketDebuggerUrl"]
        if parsed.hostname and "localhost" in ws_url:
            ws_url = ws_url.replace("localhost", parsed.hostname)
            ws_url = ws_url.replace("127.0.0.1", parsed.hostname)
        separator = "&" if "?" in ws_url else "?"
        ws_url += f"{separator}fingerprint=lethe&locale=en-US&timezone=America/New_York"
        log.debug("CDP_RESOLVE: %s → %s", self._endpoint, ws_url)
        return ws_url

    async def render(self, url: str, *, timeout_ms: int = 60_000) -> RenderedPage | None:
        """Render a single URL. Returns None on any failure.

        CDP network interception runs during every page load (cheap --
        just event listening). If a video/* response >50KB is captured,
        the page is classified as VIDEO with both html and media_bytes.

        Global asyncio timeout prevents hung Playwright connections from
        blocking the entire pipeline indefinitely.
        """
        if url.rstrip("/").lower().endswith(".pdf"):
            try:
                pdf_bytes = await _fetch_pdf_direct(url, timeout_ms, self._proxy_url)
                if pdf_bytes:
                    log.info(
                        "RENDER_OK: url=%s kind=PDF_DIRECT pdf_bytes=%d",
                        url[:120],
                        len(pdf_bytes),
                    )
                    return RenderedPage(kind=PageKind.PDF, pdf_bytes=pdf_bytes)
            except Exception:
                log.debug(
                    "PDF_DIRECT_FAIL: url=%s — caller retries via fallback",
                    url[:80],
                )
            return None
        try:
            return await asyncio.wait_for(
                self._render_inner(url, timeout_ms=timeout_ms),
                timeout=timeout_ms / 1000.0 + 60.0,
            )
        except TimeoutError:
            log.warning("RENDER_GLOBAL_TIMEOUT: url=%s timeout_ms=%d", url[:80], timeout_ms)
            return None

    async def _render_inner(self, url: str, *, timeout_ms: int = 60_000) -> RenderedPage | None:
        """Inner render implementation, wrapped by global timeout."""
        async with self._sem:
            ctx = None
            cdp = None
            try:
                browser = await self._ensure_connected()
                ctx = await browser.new_context(
                    accept_downloads=True,
                    ignore_https_errors=True,
                    viewport={"width": 1920, "height": 1080},
                )
                page = await ctx.new_page()
                await page.route(
                    "**/*.{png,jpg,jpeg,gif,webp,svg,ico,woff,woff2,ttf,eot}",
                    lambda route: route.abort(),
                )
                cdp = cast("_CDP", await ctx.new_cdp_session(page))
                captured: dict[str, str] = {}
                cdp.on(
                    "Network.responseReceived",
                    functools.partial(_on_cdp_response, captured),
                )
                await cdp.send("Network.enable", {})
                try:
                    resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                except Exception:
                    resp = None
                if resp is None:
                    log.debug("RENDER_NO_RESP: url=%s", url[:120])
                    return None
                if resp.status >= 400:
                    # Challenge pages (Cloudflare, Akamai) often return 403
                    # with parseable HTML — capture it instead of discarding.
                    try:
                        html = await asyncio.wait_for(page.content(), timeout=5.0)
                    except Exception:
                        html = ""
                    if html and len(html) > 512:
                        log.info(
                            "RENDER_HTTP_%d_WITH_BODY: url=%s html_len=%d",
                            resp.status,
                            url[:120],
                            len(html),
                        )
                        if len(html) > 2_000_000:
                            html = html[:2_000_000]
                        return RenderedPage(kind=PageKind.HTML, html=html)
                    log.debug("RENDER_HTTP_%d: url=%s", resp.status, url[:120])
                    return None
                kind = _classify_content_type(resp.headers.get("content-type", ""))
                if kind == PageKind.PDF:
                    cl = resp.headers.get("content-length", "")
                    if cl.isdigit() and int(cl) > _MAX_PDF_BYTES:
                        log.debug("PDF_SKIP_LARGE: %s size=%s", url[:80], cl)
                        return None
                    pdf_bytes = await _fetch_pdf_direct(url, timeout_ms, self._proxy_url)
                    if pdf_bytes:
                        log.info(
                            "RENDER_OK: url=%s kind=PDF pdf_bytes=%d",
                            url[:120],
                            len(pdf_bytes),
                        )
                        return RenderedPage(kind=PageKind.PDF, pdf_bytes=pdf_bytes)
                    return None
                try:
                    await page.wait_for_function(
                        "() => document.body && document.body.innerText.trim().length > 200",
                        timeout=min(15_000, timeout_ms // 3),
                    )
                except Exception:
                    await asyncio.sleep(0.5)
                # Capture both DOM HTML and visible text in parallel.
                # innerText reflects what the browser actually rendered
                # (including JS-generated content) — used as extraction
                # fallback when Trafilatura fails on the DOM structure.
                html, inner_text = await asyncio.gather(
                    asyncio.wait_for(page.content(), timeout=15.0),
                    asyncio.wait_for(
                        page.evaluate("() => (document.body && document.body.innerText) || ''"),
                        timeout=5.0,
                    ),
                )
                if len(html) > 2_000_000:
                    html = html[:2_000_000]
                inner_text = (inner_text or "").strip()
                media = await asyncio.wait_for(_collect_media(cdp, captured), timeout=20.0)
                if media:
                    log.info(
                        "RENDER_OK: url=%s kind=VIDEO html_len=%d media=%d txt_len=%d",
                        url[:120],
                        len(html),
                        len(media),
                        len(inner_text),
                    )
                    return RenderedPage(
                        kind=PageKind.VIDEO, html=html, media_bytes=media, inner_text=inner_text
                    )
                log.info(
                    "RENDER_OK: url=%s kind=HTML html_len=%d status=%d txt_len=%d",
                    url[:120],
                    len(html),
                    resp.status,
                    len(inner_text),
                )
                return RenderedPage(kind=PageKind.HTML, html=html, inner_text=inner_text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_msg = str(exc).split("\n", 1)[0][:100]
                is_disconnect = any(
                    s in err_msg
                    for s in ("Target closed", "Target page", "Browser closed", "disconnected")
                )
                if is_disconnect and not getattr(self, "_reconnect_attempted", False):
                    self._reconnect_attempted = True
                    log.warning(
                        "RENDER_RECONNECT: url=%s err=%s — reconnecting and retrying once",
                        url[:80],
                        err_msg,
                    )
                    self._browser = None
                    try:
                        return await self._render_inner(url, timeout_ms=timeout_ms)
                    finally:
                        self._reconnect_attempted = False
                log.warning(
                    "RENDER_FAIL: url=%s err=%s(%s)", url[:80], type(exc).__name__, err_msg
                )
                return None
            finally:
                if cdp is not None:
                    with contextlib.suppress(Exception):
                        await cdp.detach()
                if ctx is not None:
                    with contextlib.suppress(Exception):
                        await ctx.close()

    async def close(self) -> None:
        """Graceful shutdown — tolerates dead CDP connections."""
        if self._browser:
            with contextlib.suppress(Exception):
                await self._browser.close()
        if self._pw:
            with contextlib.suppress(Exception):
                await self._pw.stop()
        self._pw = None
        self._browser = None
        self._resolved_url = None


class BrowserPool:
    """Round-robin pool of BrowserClient instances for horizontal scaling.

    When multiple CloakBrowser containers are available (each with its
    own Tor proxy), distributes render() calls across them. Each instance
    gets independent Tor circuits, solving the shared-circuit bottleneck
    of a single browser → single proxy setup.

    Works with any number of endpoints (including 1).
    """

    def __init__(
        self,
        cdp_endpoints: list[str],
        max_pages_per_instance: int = 16,
        proxy_urls: list[str] | None = None,
    ) -> None:
        if not cdp_endpoints:
            raise ValueError("At least one CDP endpoint required")
        proxies = proxy_urls or []
        self._max_pages = max_pages_per_instance
        self._clients = tuple(
            BrowserClient(
                ep,
                max_pages=max_pages_per_instance,
                proxy_url=proxies[i % len(proxies)] if proxies else "",
            )
            for i, ep in enumerate(cdp_endpoints)
        )
        self._counter = itertools.count()
        proxy_info = f", {len(proxies)} proxy(ies)" if proxies else ", no proxy"
        log.info(
            "BROWSER_POOL: %d instance(s) × %d tabs = %d total capacity%s",
            len(self._clients),
            max_pages_per_instance,
            len(self._clients) * max_pages_per_instance,
            proxy_info,
        )

    def _next(self) -> BrowserClient:
        """Least-loaded selection: pick the client with most free semaphore slots.

        Falls back to round-robin when all clients report equal load.
        This prevents the structural imbalance where load-blind RR assigns
        tasks to saturated instances while others sit idle — tasks block on
        the saturated client's semaphore instead of using free capacity.
        """
        if len(self._clients) == 1:
            return self._clients[0]
        best_client = self._clients[0]
        best_free = 0
        for client in self._clients:
            free = client.free_slots
            if free > best_free:
                best_free = free
                best_client = client
        if best_free == 0:
            return self._clients[next(self._counter) % len(self._clients)]
        return best_client

    async def render(self, url: str, *, timeout_ms: int = 60_000) -> RenderedPage | None:
        """Render via the least-loaded browser in the pool."""
        return await self._next().render(url, timeout_ms=timeout_ms)

    async def close(self) -> None:
        for client in self._clients:
            await client.close()

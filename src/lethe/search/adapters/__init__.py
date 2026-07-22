"""Content extraction adapters -- each produces tuple[str, ...] chunks.

Content arrives via two paths: CloakBrowser (CDP rendering) and HTTP
fallback (httpx GET + Trafilatura). An optional SOCKS proxy can be
configured for the fallback path. Adapters process output into
embeddable chunks.

Modules:
    html  -- trafilatura extraction from rendered HTML + lxml title parsing
    pdf   -- pypdf extraction from PDF bytes
    video -- PyAV audio extraction + Whisper STT transcription
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
"""Only http(s) URLs are fetchable — reject file://, data:, javascript:, etc."""


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Canonical output from any content adapter.

    Callers receive chunks ready to embed.
    Empty sentinel (EMPTY_FETCH) represents failed/empty extraction —
    eliminates Optional[FetchResult] from the type system.
    """

    url: str
    chunks: tuple[str, ...]
    title: str = ""
    auth_blocked: bool = False


EMPTY_FETCH: FetchResult = FetchResult(url="", chunks=())


_BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        # === TECHNICALLY UNFETCHABLE ===
        # Login-required walled gardens — no public content extractable
        "facebook.com",
        "instagram.com",
        "tiktok.com",
        "linkedin.com",
        "pinterest.com",
        "snapchat.com",
        "whatsapp.com",
        "x.com",
        "twitter.com",
        "discord.com",
        "discord.gg",
        "t.me",
        "telegram.org",
        # Google services — require auth or non-textual
        "apps.apple.com",
        "play.google.com",
        "photos.google.com",
        "drive.google.com",
        "docs.google.com",
        "translate.google.com",
        "maps.google.com",
        "search.google.com",
        "chrome.google.com",
        "support.google.com",
        "workspace.google.com",
        # SPA/dashboard — render megabytes of JS but trafilatura extracts nothing
        "rootdata.com",
        "binance.com",
        "debank.com",
        "tradingview.com",
        "coingecko.com",
        "coinmarketcap.com",
        # Paywalled news — consistently 403/401, never fetchable via Tor
        "nytimes.com",
        "wsj.com",
        "ft.com",
        "bloomberg.com",
        "economist.com",
        "washingtonpost.com",
        # Email / auth portals — unfetchable
        "outlook.com",
        "outlook.office.com",
        "outlook.live.com",
        "signup.live.com",
        "fr.mail.yahoo.com",
        "mail.yahoo.com",
        # Phishing / typosquat domains (impersonating legitimate services)
        "defilama.com",
        "defil1ama.com",
        "defilllama.com",
        "defilllama.at",
        "home-defi.net",
        "cryip.co",
        "app.v1-aave.com",
        "aave-finance.com",
        "us-microsoft.com",
    }
)
"""Domains that are TECHNICALLY unfetchable or actively malicious.

Only includes: login-required walled gardens, SPA-only rendering where
trafilatura extracts nothing, email/auth portals, and phishing domains.

Content relevance (noise vs signal) is determined algebraically downstream
by goal-alignment scoring and NLI coherence — NOT by domain heuristics.
Domains that CAN be fetched and might contain useful content (even if
usually irrelevant) are NOT blocked here."""

_BLOCKED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".zip",
        ".tar",
        ".gz",
        ".exe",
        ".dmg",
        ".iso",
        ".mp3",
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".wav",
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".webp",
        ".svg",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
    }
)
"""File extensions that cannot be extracted by CloakBrowser text pipeline."""


def is_blocked_host(host: str) -> bool:
    """Check if host or any parent domain is in the blocklist.

    Walks up the domain hierarchy: for ``sub.example.com`` checks
    ``sub.example.com``, ``example.com``, ``com`` against the frozenset.
    O(depth) with frozenset lookups — constant per domain level.

    Only blocks TECHNICALLY unfetchable domains (login walls, SPAs).
    Content relevance is handled algebraically by GA/NLI downstream.
    """
    if host in _BLOCKED_HOSTS:
        return True
    parts = host.split(".")
    return any(".".join(parts[i:]) in _BLOCKED_HOSTS for i in range(1, len(parts)))


def normalize_domain(url: str) -> str:
    """Extract and normalize domain: lowercase, strip www. prefix.

    Uses ``hostname`` (not ``netloc``) to exclude port numbers and
    embedded credentials — prevents blocklist bypasses via explicit
    port or ``user:pass@host`` URLs.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    return host


def is_fetchable_url(url: str) -> bool:
    """Pre-filter URLs that will almost always fail or waste resources.

    Rejects non-http(s) schemes, URLs with embedded credentials, blocked
    hosts (walled gardens, noise), and binary file extensions.
    Content relevance is determined downstream by goal-alignment scoring.
    """
    parsed = urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        return False
    if parsed.username or parsed.password:
        return False
    host = normalize_domain(url)
    if not host:
        return False
    if is_blocked_host(host):
        return False
    suffix = PurePosixPath(parsed.path).suffix.lower()
    return suffix not in _BLOCKED_EXTENSIONS


def normalize_url(url: str) -> str:
    """Normalize URL for deduplication.

    Lowercases host, strips www/fragment/trailing slash/query string/
    credentials, and normalizes scheme to https (same resource, different
    transport). Query strings are stripped because the same canonical
    page is often reached with different tracking/session parameters.
    """
    parsed = urlparse(url)
    host = normalize_domain(url)
    return parsed._replace(
        scheme="https",
        netloc=host,
        query="",
        fragment="",
        path=parsed.path.rstrip("/") or "/",
    ).geturl()

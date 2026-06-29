"""Content extraction adapters -- each produces tuple[str, ...] chunks.

Content arrives via two paths: CloakBrowser (Tor-proxied CDP rendering)
and Tor-proxied HTTP fallback (httpx GET via SOCKS5 + Trafilatura).
Both paths route through Tor for anonymity. Adapters process the
output into embeddable chunks.

Modules:
    html  -- trafilatura extraction from rendered HTML + lxml title parsing
    pdf   -- pypdf extraction from PDF bytes
    video -- PyAV audio extraction + Whisper STT transcription
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse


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


def is_fetchable_url(url: str) -> bool:
    """Pre-filter URLs that will almost always fail or waste resources.

    Rejects blocked hosts (walled gardens, noise) and binary file extensions.
    Content relevance is determined downstream by goal-alignment scoring.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    if is_blocked_host(host):
        return False
    path_lower = parsed.path.lower()
    return not any(path_lower.endswith(ext) for ext in _BLOCKED_EXTENSIONS)


def normalize_url(url: str) -> str:
    """Normalize URL for deduplication.

    Lowercases host, strips www/fragment/trailing slash,
    and normalizes scheme to https (same resource, different transport).
    """
    parsed = urlparse(url)
    netloc = parsed.netloc.lower().removeprefix("www.")
    return parsed._replace(
        scheme="https",
        netloc=netloc,
        fragment="",
        path=parsed.path.rstrip("/") or "/",
    ).geturl()

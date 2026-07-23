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
        # Auth-walled content aggregators — consistently 401/403
        "reuters.com",
        "agiliosoftware.com",
        # Google infrastructure — tracking pixels, empty widgets, no content
        "ogs.google.com",
        "ogs.google.fr",
        "ogs.google.de",
        "ogs.google.co.uk",
        # AI/LLM services — return generated content, not source material
        "gemini.google.com",
        "bard.google.com",
        "chat.openai.com",
        "chatgpt.com",
        "perplexity.ai",
        "you.com",
        # Dictionary / translation — low research value, high crawl cost
        "merriam-webster.com",
        "dictionary.com",
        "thesaurus.com",
        "preply.com",
        "wordreference.com",
        # Phishing / typosquat domains (impersonating legitimate services)
        "m00nshot.com",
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

_LOW_VALUE_HOSTS: frozenset[str] = frozenset(
    {
        # Travel / review sites — noisy UGC, cookie walls, Tor-blocked
        "tripadvisor.com",
        "tripadvisor.co.uk",
        "yelp.com",
        "trustpilot.com",
        "booking.com",
        # Consumer finance — unrelated to research, auth-blocked
        "risecredit.com",
        "creditkarma.com",
        "nerdwallet.com",
        # Non-English UGC / encyclopedias — low GA for English research
        "baike.baidu.com",
        "jingyan.baidu.com",
        "zhihu.com",
        "tieba.baidu.com",
        # UGC Q&A — high noise-to-signal for structured research
        "quora.com",
        "answers.yahoo.com",
        # E-learning platforms (course paywalls, not source material)
        "udemy.com",
        "coursera.org",
        "skillshare.com",
        # E-commerce / retail — auth walls, bot detection, no research value
        "autozone.com",
        "fnacspectacles.com",
        "canva.com",
        # Forums / utility — consistently off-topic, waste fetch slots
        "briskoda.net",
        "whitescreen.online",
        "partcatalog.com",
    }
)

_TOR_UNREACHABLE_TLDS: frozenset[str] = frozenset(
    {
        ".cn",
        ".gov.pk",
    }
)
"""TLDs that are unreachable through Tor (Great Firewall, geo-blocks).
100% failure rate observed in live sessions — every .cn fetch through
Tor fails at TLS handshake or circuit establishment."""
"""Domains that are technically fetchable but consistently low-value.

Unlike _BLOCKED_HOSTS (unfetchable), these produce valid HTML but the
content is almost always irrelevant (travel reviews, consumer credit,
non-English UGC). Pre-filtered in search discovery to avoid wasting
browser/fallback slots. The agent can still explicitly fetch these
via url_fetch tool if needed."""


def is_low_value_host(host: str) -> bool:
    """Check if host is in the low-value list (fetchable but noisy)."""
    if host in _LOW_VALUE_HOSTS:
        return True
    parts = host.split(".")
    return any(".".join(parts[i:]) in _LOW_VALUE_HOSTS for i in range(1, len(parts)))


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


_JUNK_PATH_PREFIXES: frozenset[str] = frozenset(
    {
        "/fp_",
        "/widget/",
        "/gen_204",
        "/sorry/",
    }
)
"""URL path prefixes that always produce empty content (tracking pixels,
Google error pages, 1x1 GIFs). Checked early to avoid wasting browser slots."""


def is_fetchable_url(url: str) -> bool:
    """Pre-filter URLs that will almost always fail or waste resources.

    Rejects non-http(s) schemes, URLs with embedded credentials, blocked
    hosts (walled gardens, noise), binary file extensions, and known
    junk URL patterns (tracking pixels, Google widgets).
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
    path = parsed.path.lower()
    if any(path.startswith(p) or f"/{p.lstrip('/')}" in path for p in _JUNK_PATH_PREFIXES):
        return False
    suffix = PurePosixPath(path).suffix.lower()
    return suffix not in _BLOCKED_EXTENSIONS


def is_tor_unreachable(host: str) -> bool:
    """Check if domain is behind a TLD that blocks Tor exit nodes.

    .cn domains are behind the Great Firewall and never complete TLS
    through Tor circuits. .gov.pk has similar geo-blocking. Checked
    in discovery to avoid 180s wall timeouts on guaranteed failures.
    """
    return any(host.endswith(tld) for tld in _TOR_UNREACHABLE_TLDS)


def is_researchable_url(url: str) -> bool:
    """Stricter pre-filter for search discovery — drops junk before ranking.

    Combines is_fetchable_url (technical blocks) with is_low_value_host
    (noise domains) and Tor-unreachable TLDs. Used in discovery ranking
    to avoid wasting browser and fallback slots on sites that never
    produce useful evidence. The agent can still explicitly fetch
    low-value URLs via url_fetch.
    """
    if not is_fetchable_url(url):
        return False
    host = normalize_domain(url)
    if is_low_value_host(host):
        return False
    return not is_tor_unreachable(host)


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

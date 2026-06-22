"""Content extraction adapters -- each produces tuple[str, ...] chunks.

Content arrives via two paths: CloakBrowser (Tor-proxied CDP rendering)
and clearnet HTTP fallback (direct httpx GET + Trafilatura extraction).
Adapters process the output into embeddable chunks. The orchestrator
(search/fetch.py) tries Tor first, falls back to clearnet on failure.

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

    @property
    def is_empty(self) -> bool:
        """True when this is the empty sentinel (no content extracted)."""
        return len(self.chunks) == 0


EMPTY_FETCH: FetchResult = FetchResult(url="", chunks=())


_BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        # Social media walled gardens — login required, no public content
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
        # App stores / non-textual / Google services
        "apps.apple.com",
        "play.google.com",
        "photos.google.com",
        "drive.google.com",
        "docs.google.com",
        "translate.google.com",
        "maps.google.com",
        "search.google.com",
        "chrome.google.com",
        # E-commerce / real estate / retail — never research-relevant
        "amazon.com",
        "ebay.com",
        "walmart.com",
        "bestbuy.com",
        "homedepot.com",
        "homes.com",
        "zillow.com",
        "realtor.com",
        "agoda.com",
        # Travel / booking
        "kayak.com",
        "expedia.com",
        "booking.com",
        "hotels.com",
        "travelated.com",
        "tripadvisor.com",
        # Gaming / entertainment / sports
        "xbox.com",
        "store.steampowered.com",
        "steamstatic.com",
        "flashscore.com",
        "livescore.com",
        "speedtest.net",
        "avicasino.com",
        "downloadfestival.co.uk",
        # Food / restaurants / lifestyle
        "zomato.com",
        "yelp.com",
        "athome.com",
        # Support / help / non-research platforms
        "support.google.com",
        "workspace.google.com",
        "techmeme.com",
        "codesandbox.io",
        # Non-research generics
        "duolingo.com",
        "canva.com",
        "quillbot.com",
        "apkpure.com",
        "idealista.it",
        "indeed.com",
        "aboutyou.com",
        "aboutyou.de",
        "m.aboutyou.de",
        "globalindustrial.com",
        "trackcargo.co",
        "curvesbyseanbrown.com",
        "defilllama.at",
        "avi-on.com",
        "sign.com",
        "examples.com",
        "projectmanager.com",
        "nationalgridus.com",
        "findhelp.org",
        "osha.gov",
        "isro.gov.in",
        "detail.chiebukuro.yahoo.co.jp",
        "reclamefolder.nl",
        "app.v1-aave.com",
        "aave-finance.com",
        # SPA/dashboard — render large HTML but trafilatura extracts nothing
        "rootdata.com",
        "binance.com",
        "coinmarketcap.com",
        "debank.com",
        "tradingview.com",
        "coingecko.com",
        # Exchange/trading — login-gated or irrelevant noise
        "studocu.com",
        "bitcoinira.com",
        "lobehub.com",
        "kucoin.com",
        "bitstamp.net",
        "mexc.co",
        "deezer.com",
        # Generic non-research domains that appear as SearXNG noise
        "zhihu.com",
        "ricardo.ch",
        "hub.misk.org.sa",
        "misk.org.sa",
        "outlook.com",
        "outlook.office.com",
        "signup.live.com",
        "52pojie.cn",
        "jingyan.baidu.com",
        "forums.commentcamarche.net",
        "tenforums.com",
        "fr.mail.yahoo.com",
        "mail.yahoo.com",
        "betika.com",
        # Tor-hostile or irrelevant — observed in production runs
        "blablacar.fr",
        "caisse-epargne.fr",
        "askubuntu.com",
        "docs.unity.com",
        "seloger.com",
        "superimmo.com",
        "coteparticuliers.com",
        "leboncoin.fr",
        "redbull.com",
        "kicker.de",
        "kicker.ch",
        "kicker.at",
        "m6.fr",
        "groupem6.fr",
        "lpp.com",
        "fightwearshop.eu",
        "tvn24.pl",
        "digitalcitizen.life",
        "keysight.com",
        "tastycrypto.com",
        # Japanese welfare/care sites — irrelevant noise from SearXNG
        "kaigokensaku.mhlw.go.jp",
        "fukushijinzai.metro.tokyo.lg.jp",
        "ansinkaigo.jp",
        "minnanofukushi.com",
        # French/EU entertainment and telecom — Tor-hostile
        "jeuxvideo.com",
        "aldi-nord.de",
        "a1.net",
        "telekom.de",
        # Low-value Q&A / noise
        "justanswer.com",
        "mspoweruser.com",
        # Misc noise domains
        "excel.cloud.microsoft.com",
        "techcommunity.microsoft.com",
        "wanteatfood.com",
        "uptogo.com.tw",
        "storesinfo.com",
        "techbloat.com",
        "hostmerchantservices.com",
        "quantumrun.com",
        "beatable.co",
        "knaken.eu",
        # Phishing / typosquat domains (defilllama, defilama, etc.)
        "defilama.com",
        "defil1ama.com",
        "defilllama.com",
        "home-defi.net",
        "cryip.co",
        "worldcupwiki.com",
        "geckoterminal.com",
    }
)
"""Domains that are truly unfetchable or never relevant to research.
Walled gardens (login-required social media), non-textual content,
irrelevant noise. Tor-hostile domains (medium.com, etherscan.io, etc.)
are NOT blocked — they get fetched via clearnet HTTP fallback."""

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

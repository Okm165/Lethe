"""HTML content extraction -- trafilatura with fallback chain + lxml title.

Receives rendered HTML from CloakBrowser (JS already executed, anti-bot
already bypassed). Extraction chain: trafilatura main → baseline → html2txt.
Content quality is determined downstream by embedding goal-alignment, not
by regex heuristics here.
"""

from __future__ import annotations

import logging

from lxml import etree
from trafilatura import baseline, html2txt
from trafilatura import extract as traf_extract

from lethe.chunk import chunk_page
from lethe.search.adapters import EMPTY_FETCH, FetchResult

log = logging.getLogger(__name__)
_MAX_HTML_BYTES: int = 2_000_000


def process_page(url: str, html: str) -> FetchResult:
    """Extract content from rendered HTML. CloakBrowser already executed JS.

    Falls back through trafilatura → baseline → html2txt. Content relevance
    is judged by goal-alignment scoring after embedding, not here.
    Truncates HTML > 2 MB to prevent lxml/trafilatura memory spikes.
    """
    try:
        return _extract(url, html)
    except Exception as exc:
        log.debug("HTML_EXTRACT_FAIL: url=%s %s(%s)", url[:80], type(exc).__name__, str(exc)[:100])
        return EMPTY_FETCH


def _extract(url: str, html: str) -> FetchResult:
    if len(html) > _MAX_HTML_BYTES:
        html = html[:_MAX_HTML_BYTES]
    md = traf_extract(
        html,
        output_format="markdown",
        include_links=False,
        include_tables=True,
        favor_recall=True,
        url=url,
    )

    if not md:
        _, text, _ = baseline(html)
        md = text if text else None

    if not md:
        md = html2txt(html)

    if not md or not md.strip():
        return EMPTY_FETCH

    md = md.encode("utf-8", errors="replace").decode("utf-8")

    title = _parse_title(html)
    chunks = tuple(chunk_page(md))
    if not chunks:
        return EMPTY_FETCH

    return FetchResult(url=url, chunks=chunks, title=title)


def _parse_title(html: str) -> str:
    """Extract <title> from HTML via a single lxml parse.

    Never raises — title failure must not discard a successfully
    extracted body.
    """
    try:
        tree = etree.HTML(html)
        title_el = tree.find(".//title")
        return (title_el.text or "").strip()[:200] if title_el is not None else ""
    except Exception:
        return ""

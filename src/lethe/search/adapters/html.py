"""HTML content extraction -- trafilatura with fallback chain + lxml title.

Receives rendered HTML from CloakBrowser (JS already executed, anti-bot
already bypassed). Extraction chain: trafilatura main → baseline → html2txt.
Content quality is determined downstream by embedding goal-alignment, not
by regex heuristics here.
"""

from __future__ import annotations

from lxml import etree
from trafilatura import baseline, html2txt
from trafilatura import extract as traf_extract

from lethe.chunk import chunk_page
from lethe.search.adapters import EMPTY_FETCH, FetchResult


def process_page(url: str, html: str) -> FetchResult:
    """Extract content from rendered HTML. CloakBrowser already executed JS.

    Falls back through trafilatura → baseline → html2txt. Content relevance
    is judged by goal-alignment scoring after embedding, not here.
    """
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
    """Extract <title> from HTML via a single lxml parse."""
    try:
        tree = etree.HTML(html)
    except (etree.XMLSyntaxError, etree.ParserError, ValueError):
        return ""

    if tree is None:  # pyright: ignore[reportUnnecessaryComparison]
        return ""

    title_el = tree.find(".//title")
    return title_el.text.strip()[:200] if title_el is not None and title_el.text else ""

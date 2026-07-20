"""PDF content extraction -- pypdf + short-page merge + chunk_page.

Receives PDF bytes fetched via direct HTTP (bypassing browser PDF viewer).
When Content-Type indicates application/pdf, the driver fetches raw bytes
over HTTP since PDFs never require JavaScript rendering. Extracts text
per page, merges short pages (slides/TOC), chunks result.
"""

from __future__ import annotations

import logging
from io import BytesIO

from pypdf import PdfReader

from lethe.chunk import chunk_page
from lethe.search.adapters import EMPTY_FETCH, FetchResult

log = logging.getLogger(__name__)

_MIN_MERGE_WORDS: int = 40


_MIN_PDF_BYTES: int = 1024
_MAX_PDF_PAGES: int = 100
_MAX_PDF_CHARS: int = 500_000


def process_pdf(url: str, pdf_bytes: bytes) -> FetchResult:
    """Extract text from PDF bytes, merge short pages, chunk.

    Returns EMPTY_FETCH on any failure path. Caps extraction at 100 pages
    and 500k chars to bound memory from large academic PDFs.
    """
    if len(pdf_bytes) < _MIN_PDF_BYTES:
        log.warning(
            "PDF_UNDERSIZE: url=%s size=%d — likely redirect/error page, not actual PDF",
            url[:120],
            len(pdf_bytes),
        )
        return EMPTY_FETCH
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        pages_to_read = reader.pages[:_MAX_PDF_PAGES]
        if len(reader.pages) > _MAX_PDF_PAGES:
            log.info(
                "PDF_PAGE_CAP: url=%s total=%d capped=%d",
                url[:80],
                len(reader.pages),
                _MAX_PDF_PAGES,
            )
        raw_pages: list[str] = []
        total_chars = 0
        for page in pages_to_read:
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            remaining = _MAX_PDF_CHARS - total_chars
            if remaining <= 0:
                break
            if len(text) > remaining:
                text = text[:remaining]
            raw_pages.append(text)
            total_chars += len(text)
    except Exception as exc:
        log.warning(
            "PDF_PARSE_FAIL: url=%s size=%d err=%s(%s)",
            url[:120],
            len(pdf_bytes),
            type(exc).__name__,
            str(exc)[:120],
        )
        return EMPTY_FETCH

    if not raw_pages:
        log.debug("PDF_EMPTY_TEXT: url=%s pages=%d", url[:120], len(reader.pages))
        return EMPTY_FETCH

    sections = _merge_short_pages(raw_pages)
    md_text = "\n\n".join(sections)

    if len(md_text.split()) < 10:
        log.debug("PDF_TOO_SHORT: url=%s words=%d", url[:120], len(md_text.split()))
        return EMPTY_FETCH

    try:
        meta = reader.metadata
        pdf_title = meta.title if meta and meta.title else ""
    except Exception:
        pdf_title = ""
    fallback = url.rsplit("/", 1)[-1].removesuffix(".pdf").replace("-", " ")
    title = pdf_title or fallback

    chunks = tuple(chunk_page(md_text))
    if not chunks:
        return EMPTY_FETCH

    return FetchResult(url=url, chunks=chunks, title=title)


def _merge_short_pages(pages: list[str]) -> list[str]:
    """Merge consecutive short PDF pages to reduce chunk degeneracy.

    Slide decks and fragmented PDFs produce many tiny pages that create
    near-duplicate embeddings. Merging short adjacent pages preserves
    natural section breaks at longer pages.
    """
    if not pages:
        return pages
    merged: list[str] = [pages[0]]
    for page in pages[1:]:
        if len(merged[-1].split()) < _MIN_MERGE_WORDS:
            merged[-1] = merged[-1] + "\n\n" + page
        else:
            merged.append(page)
    if len(merged) > 1 and len(merged[-1].split()) < _MIN_MERGE_WORDS:
        merged[-2] = merged[-2] + "\n\n" + merged[-1]
        merged.pop()
    return merged

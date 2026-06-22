"""Paragraph-group chunking and page-level embedding composition.

Chunks markdown text at structural boundaries (headers, blank lines).
Composes chunk embeddings into a single page vector via position-weighted
mean pooling. Both functions are used by the ingest pipeline.

Chunking strategy: Paragraph Group Chunking — #1 in 36-method benchmark
(Volz et al. 2026, nDCG@5 ≈ 0.459). Zero overlap (ECIR 2026: overlap
provides no measurable retrieval benefit).
"""

from __future__ import annotations

import re

import numpy as np

from lethe.embed.static_ops import unit_vector

_SPLIT_RE = re.compile(r"(?:^|\n)(?=#{1,4}\s)|\n{2,}")
"""Split on markdown headers or double-newlines (paragraph boundaries)."""

_SENTENCE_END_RE = re.compile(r"[.!?]\s+")


def chunk_page(text: str, *, min_chars: int = 100, max_chars: int = 500) -> list[str]:
    """Split markdown into fine-grained paragraph groups. No overlap.

    Splits on headers (##, ###) and double-newlines. Merges only
    very small sections with predecessor. Caps oversized sections
    at sentence boundaries. Small chunks produce more embedding vectors,
    enabling finer-grained vector-space retrieval.
    """
    raw = _SPLIT_RE.split(text)
    sections = [s.strip() for s in raw if s.strip()]
    if not sections:
        return [text.strip()] if text.strip() else []

    merged: list[str] = []
    for section in sections:
        if merged and len(merged[-1]) < min_chars:
            merged[-1] = merged[-1] + "\n\n" + section
        else:
            merged.append(section)

    if len(merged) > 1 and len(merged[-1]) < min_chars:
        merged[-2] = merged[-2] + "\n\n" + merged[-1]
        merged.pop()

    result: list[str] = []
    for section in merged:
        if len(section) <= max_chars:
            result.append(section)
        else:
            result.extend(_split_oversized(section, max_chars))

    return result


def _split_oversized(text: str, max_chars: int) -> list[str]:
    """Split text exceeding max_chars at sentence boundaries, hard-cap remainder."""
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_END_RE.split(text):
        candidate = (current + " " + sentence).strip() if current else sentence.strip()
        if len(candidate) > max_chars and current:
            parts.extend(_hard_cap(current, max_chars))
            current = sentence.strip()
        else:
            current = candidate
    if current:
        parts.extend(_hard_cap(current, max_chars))
    return parts


def _hard_cap(text: str, max_chars: int) -> list[str]:
    """Hard split text that exceeds max_chars when no sentence boundary exists."""
    if len(text) <= max_chars:
        return [text]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def compose_page_embedding(chunk_embs: np.ndarray) -> np.ndarray:
    """Position-weighted mean of chunk embeddings, L2-normalized.

    Weight: w_i = 1/sqrt(i+1). Early chunks (title, intro) dominate.
    Result stays in the same R^D vector space — HNSW-compatible.

    For contrastively fine-tuned models, mean pooling is robust to
    second-order collapse (Hara et al. 2026, SOCM metric).
    """
    n = chunk_embs.shape[0]
    if n == 0:
        return np.array(np.zeros(chunk_embs.shape[1]), dtype=np.float32)
    clean = np.where(np.isfinite(chunk_embs), chunk_embs, 0.0).astype(np.float32)
    if n == 1:
        return unit_vector(clean[0])
    positions = np.arange(1, n + 1, dtype=np.float32)
    weights = np.array(1.0 / np.sqrt(positions), dtype=np.float32)
    composed = (clean * weights[:, np.newaxis]).sum(axis=0)
    return unit_vector(composed)

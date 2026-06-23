"""Evidence ingest: chunk, filter, dedup, score, and persist evidence nodes.

Owns the pipeline from raw content string to embedded EvidenceNode(s)
in the graph. Strength mapping (batch_strengths) lives in embed/batch_ops.

Public interface:
    ingest_evidence — multi-chunk pipeline with dedup and GA scoring.
    make_evidence — single evidence node creation (synthesis path).
    EvidenceIndex — semantic dedup index for batch CallOp ingest.
    content_fingerprint — hash-based content dedup.
    extract_evidence_url — URL extraction from evidence content.
    split_evidence_header — header/body split for source attribution.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Final

import numpy as np

from lethe.chunk import chunk_page
from lethe.embed.batch_ops import batch_strengths, evidence_strength
from lethe.embed.smooth import soft_gate, soft_gate_vec
from lethe.embed.static_ops import (
    batch_cosine_similarity,
    cosine_similarity,
    normalize_cosine,
    normalize_cosine_batch,
)
from lethe.graph.schema import (
    EMPTY_EMBEDDING,
    EMPTY_NODE_ID,
    EvidenceNode,
    NodeId,
    NodeType,
    ShortIdPrefix,
    is_empty_embedding,
)

if TYPE_CHECKING:
    from lethe.embed.client import EmbedClient
    from lethe.graph.store import GraphStore, Tx

log = logging.getLogger(__name__)

_EMBED_CHUNK_THRESHOLD: Final[int] = 400
"""Above this, evidence content is chunked before embedding."""

_MAX_CHUNKS_PER_PAGE: Final[int] = 300
"""Adaptive re-chunking target."""

_CHUNK_TARGET_CHARS: Final[int] = 500
"""Initial max_chars for adaptive re-chunking."""

_CHUNK_GROWTH_STEP: Final[int] = 200
"""Increment to max_chars when chunk count exceeds _MAX_CHUNKS_PER_PAGE."""

_EVIDENCE_HEADER_RE: Final = re.compile(r"^(\[.*?\]\(https?://[^)]+\)):\s*")

_DEDUP_STRIP_RE: Final = re.compile(r"[#*_`\u2013\u2014\u201c\u201d\u2018\u2019\s]+")

_IMG_MD_RE: Final = re.compile(r"!\[.*?\]\(.*?\)")
_MD_LINK_RE: Final = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BARE_URL_RE: Final = re.compile(r"https?://\S+")
_MD_HEADING_RE: Final = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MULTI_SPACE_RE: Final = re.compile(r"[ \t]{2,}")


def clean_for_embedding(text: str) -> str:
    """Strip markdown noise for embedding quality without LLM round-trip.

    Converts [label](url) → label, removes bare URLs, image refs,
    heading markers, and collapses whitespace. The embedding model
    encodes semantic content rather than formatting artifacts.
    """
    cleaned = _IMG_MD_RE.sub("", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _BARE_URL_RE.sub("", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip() or text


def content_fingerprint(text: str) -> int:
    """Dedup hash invariant to markdown formatting and punctuation."""
    return hash(_DEDUP_STRIP_RE.sub(" ", text.lower()).strip())


def extract_evidence_url(content: str) -> str:
    """Extract URL from evidence formatted as [Title](URL): content."""
    m = _EVIDENCE_HEADER_RE.match(content)
    if m:
        inner = re.search(r"\((https?://[^)]+)\)", m.group(1))
        return inner.group(1) if inner else ""
    return ""


def split_evidence_header(content: str) -> tuple[str, str]:
    """Split '[Title](URL): body' into (header, body)."""
    m = _EVIDENCE_HEADER_RE.match(content)
    if m:
        return m.group(1), content[m.end() :]
    return "", content


class EvidenceIndex:
    """Pre-computed index for batch semantic dedup via matrix dot product.

    Mutable: call ``add()`` after ingesting new evidence so subsequent
    CallOps within the same iteration detect cross-call duplicates.
    """

    __slots__ = ("_normed", "_ids")

    def __init__(self, all_nodes: dict[NodeId, NodeType]) -> None:
        ids: list[NodeId] = []
        embs: list[np.ndarray] = []
        for nid, node in all_nodes.items():
            if isinstance(node, EvidenceNode) and node.has_embedding:
                ids.append(nid)
                embs.append(node.embedding)
        if embs:
            mat = np.stack(embs)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            self._normed = mat / np.maximum(norms, 1e-8)
        else:
            self._normed = np.empty((0, 0))
        self._ids = ids

    def add(self, nid: NodeId, emb: np.ndarray) -> None:
        """Register a freshly ingested evidence node for future dedup."""
        norm = float(np.linalg.norm(emb))
        if norm < 1e-8:
            return
        normed = (emb / norm).reshape(1, -1)
        if self._normed.shape[0] == 0:
            self._normed = normed
        else:
            self._normed = np.vstack([self._normed, normed])
        self._ids.append(nid)

    def find_dup(self, candidate_emb: np.ndarray, threshold: float) -> NodeId:
        """Find the nearest existing node above threshold, or EMPTY_NODE_ID."""
        if self._normed.shape[0] == 0:
            return EMPTY_NODE_ID
        c_norm = float(np.linalg.norm(candidate_emb))
        if c_norm < 1e-8:
            return EMPTY_NODE_ID
        sims = self._normed @ (candidate_emb / c_norm)
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= threshold:
            return self._ids[best_idx]
        return EMPTY_NODE_ID


async def make_evidence(
    store: GraphStore,
    tx: Tx,
    content: str,
    strength: float,
    embedder: EmbedClient,
    source_description: str = "",
    embed_text: str = "",
    precomputed_emb: np.ndarray = EMPTY_EMBEDDING,
) -> EvidenceNode:
    """Create an embedded EvidenceNode and persist it."""
    ev_id = store.generate_node_id()
    ev_sid = store.next_short_id(ShortIdPrefix.EVIDENCE)
    resolved_et = embed_text or clean_for_embedding(content)
    ev_emb = (
        precomputed_emb
        if not is_empty_embedding(precomputed_emb)
        else await embedder.embed_doc(resolved_et)
    )
    node = EvidenceNode(
        id=ev_id,
        short_id=ev_sid,
        content=content,
        embed_text=resolved_et,
        strength=strength,
        embedding=ev_emb,
        source_description=source_description,
    )
    await store.create_node(tx, node)
    return node


async def ingest_evidence(
    store: GraphStore,
    tx: Tx,
    content: str,
    embedder: EmbedClient,
    goal_query_emb: np.ndarray,
    content_hashes: set[int],
    ga_floor: float,
    strength_floor: float,
    strength_ceil: float,
    source_description: str = "",
    embed_text: str = "",
    precomputed_emb: np.ndarray = EMPTY_EMBEDDING,
) -> tuple[EvidenceNode, ...]:
    """Create atomic evidence nodes — one per paragraph chunk.

    Long content is split via chunk_page; each chunk gets per-chunk
    embedding + GA scoring. Short content uses precomputed_emb if given.
    Unified pipeline: dedup → embed → GA gate → strength → persist.
    """
    if not content.strip():
        return ()

    if len(content) >= _EMBED_CHUNK_THRESHOLD and is_empty_embedding(precomputed_emb):
        max_chars = _CHUNK_TARGET_CHARS
        chunks = chunk_page(content, max_chars=max_chars)
        while len(chunks) > _MAX_CHUNKS_PER_PAGE:
            max_chars = max(max_chars + _CHUNK_GROWTH_STEP, len(content) // _MAX_CHUNKS_PER_PAGE)
            chunks = chunk_page(content, min_chars=max_chars // 3, max_chars=max_chars)
        if len(chunks) > 1:
            return await _ingest_multi(
                store,
                tx,
                chunks,
                embedder,
                goal_query_emb,
                content_hashes,
                source_description,
                ga_floor,
                strength_floor,
                strength_ceil,
            )

    h = content_fingerprint(content)
    if h in content_hashes:
        return ()

    resolved_et = embed_text or clean_for_embedding(content)
    emb = (
        precomputed_emb
        if not is_empty_embedding(precomputed_emb)
        else await embedder.embed_doc(resolved_et)
    )
    content_hashes.add(h)

    raw_ga = cosine_similarity(emb, goal_query_emb)
    ga = normalize_cosine(raw_ga)
    strength = evidence_strength(ga, strength_floor, strength_ceil) * soft_gate(ga, ga_floor)

    ev = await make_evidence(
        store,
        tx,
        content,
        strength,
        embedder,
        source_description,
        embed_text=embed_text,
        precomputed_emb=emb,
    )
    return (ev,)


async def _ingest_multi(
    store: GraphStore,
    tx: Tx,
    chunks: list[str],
    embedder: EmbedClient,
    goal_query_emb: np.ndarray,
    content_hashes: set[int],
    source_description: str,
    ga_floor: float,
    strength_floor: float,
    strength_ceil: float,
) -> tuple[EvidenceNode, ...]:
    """Batch ingest multiple chunks with vectorized GA scoring."""
    unique_chunks: list[str] = []
    pending_hashes: list[int] = []
    for chunk_text in chunks:
        if not chunk_text.strip():
            continue
        h = content_fingerprint(chunk_text)
        if h in content_hashes:
            continue
        pending_hashes.append(h)
        unique_chunks.append(chunk_text)
    if not unique_chunks:
        return ()

    cleaned_chunks = [clean_for_embedding(c) for c in unique_chunks]
    chunk_embs = await embedder.embed_batch(cleaned_chunks)
    for h in pending_hashes:
        content_hashes.add(h)

    emb_mat = np.array(chunk_embs, dtype=np.float32)
    raw_cos = batch_cosine_similarity(emb_mat, goal_query_emb)
    chunk_gas = normalize_cosine_batch(raw_cos)
    base_strengths = batch_strengths(chunk_gas, strength_floor, strength_ceil)
    gates = soft_gate_vec(chunk_gas, ga_floor)
    effective_strengths = base_strengths * gates

    nodes: list[EvidenceNode] = []
    for idx, (chunk_text, chunk_emb) in enumerate(zip(unique_chunks, chunk_embs, strict=True)):
        if float(gates[idx]) < 1e-6:
            continue
        node = EvidenceNode(
            id=store.generate_node_id(),
            short_id=store.next_short_id(ShortIdPrefix.EVIDENCE),
            content=chunk_text,
            embed_text=cleaned_chunks[idx],
            strength=float(effective_strengths[idx]),
            embedding=chunk_emb,
            source_description=source_description,
        )
        await store.create_node(tx, node)
        nodes.append(node)
    return tuple(nodes)

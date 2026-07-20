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

import hashlib
import logging
import math
import re
from typing import TYPE_CHECKING, Final

import numpy as np

from lethe.chunk import CHUNK_MAX_CHARS, MIN_EVIDENCE_CHARS, chunk_page
from lethe.embed.batch_ops import batch_strengths, evidence_strength
from lethe.embed.smooth import soft_gate, soft_gate_vec
from lethe.embed.static_ops import (
    batch_cosine_similarity,
    goal_alignment,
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
    new_node_id,
)

if TYPE_CHECKING:
    from lethe.embed.client import EmbedClient
    from lethe.graph.store import GraphStore, Tx

log = logging.getLogger(__name__)

_EMBED_CHUNK_THRESHOLD: Final[int] = CHUNK_MAX_CHARS
"""Re-chunk trigger: only content exceeding CHUNK_MAX_CHARS (the fetch
chunker's limit) needs re-splitting. Aligned with chunk.py geometry."""

_MAX_CHUNKS_PER_PAGE: Final[int] = 300
"""Adaptive re-chunking target for very long LLM-generated evidence."""

_CHUNK_GROWTH_STEP: Final[int] = 200
"""Increment to max_chars when chunk count exceeds _MAX_CHUNKS_PER_PAGE."""

GATE_REJECTION_THRESHOLD: Final[float] = 0.35
"""Hard rejection floor for soft_gate output. Evidence with gate value
below this is discarded entirely (not just attenuated). With ga_floor=0.62
and temperature=10, this rejects evidence with GA < ~0.56, eliminating
completely irrelevant content that passes the length filter.

Public: shared with apply_ops.py synthesis gating."""

_CENTROID_MIN_CHUNKS: Final[int] = 4
"""Minimum chunks for centroid outlier analysis to be meaningful."""

_CENTROID_MIN_SPREAD: Final[float] = 0.05
"""Below this std-dev, chunks are sufficiently coherent — no outlier penalty."""

_CENTROID_CUTOFF_PERCENTILE: Final[float] = 15.0
"""Percentile of centroid similarity below which chunks are considered outliers."""

_CENTROID_CUTOFF_FLOOR: Final[float] = 0.3
"""Minimum cutoff to prevent penalizing legitimately diverse (but relevant) chunks."""

NORM_LOWER_BOUND: Final[float] = 0.9
"""Embeddings with L2 norm below this trigger anomaly warning.

Public: shared with main.py bootstrap checks."""

NORM_UPPER_BOUND: Final[float] = 1.1
"""Embeddings with L2 norm above this trigger anomaly warning.

Public: shared with main.py bootstrap checks."""

_MIN_EVIDENCE_CHARS: Final[int] = MIN_EVIDENCE_CHARS
"""Alias for the centralized constant in chunk.py.

Short fragments (< 60 chars) produce unreliable embeddings due to
dimensional concentration in high-D space — random short text gets
cosine ~0.1-0.3 with any target, mapping to GA 0.55-0.65 after
normalization. This spurious GA allows irrelevant snippets through
the soft gate. Enforcing a length minimum eliminates this class of
noise without affecting genuine evidence (which is always longer).
"""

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
    """Dedup hash invariant to markdown formatting and punctuation.

    Applies ``clean_for_embedding`` first so the fingerprint mirrors the
    text that actually drives embedding similarity — two bodies that embed
    identically also fingerprint identically.

    Uses blake2b for deterministic, cross-process stability (Python's
    built-in hash() is randomized per-process since PEP 456).
    """
    cleaned = clean_for_embedding(text)
    canonical = _DEDUP_STRIP_RE.sub(" ", cleaned.lower()).strip()
    digest = hashlib.blake2b(canonical.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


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
    Excludes superseded evidence — dedup should not match onto dead nodes.
    """

    __slots__ = ("_normed", "_ids", "_id_set")

    def __init__(self, all_nodes: dict[NodeId, NodeType]) -> None:
        ids: list[NodeId] = []
        embs: list[np.ndarray] = []
        expected_dim: int | None = None
        n_dim_skip = 0
        for nid, node in all_nodes.items():
            if isinstance(node, EvidenceNode) and node.has_embedding and node.is_active:
                dim = node.embedding.shape[0]
                if expected_dim is None:
                    expected_dim = dim
                if dim != expected_dim:
                    n_dim_skip += 1
                    continue
                ids.append(nid)
                embs.append(node.embedding)
        if n_dim_skip > 0:
            log.warning(
                "EVIDENCE_INDEX_DIM_MISMATCH: %d nodes skipped (dim≠%d)",
                n_dim_skip,
                expected_dim,
            )
        if embs:
            mat = np.stack(embs)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            self._normed = mat / np.maximum(norms, 1e-8)
        else:
            self._normed = np.empty((0, 0))
        self._ids = ids
        self._id_set = set(ids)

    def remove(self, nid: NodeId) -> None:
        """Remove a superseded node from the index."""
        if nid not in self._id_set:
            return
        idx = self._ids.index(nid)
        self._ids.pop(idx)
        self._id_set.discard(nid)
        if self._normed.shape[0] > 1:
            self._normed = np.delete(self._normed, idx, axis=0)
        else:
            self._normed = np.empty((0, self._normed.shape[1] if self._normed.ndim == 2 else 0))

    def add(self, nid: NodeId, emb: np.ndarray) -> None:
        """Register a freshly ingested evidence node for future dedup."""
        norm = float(np.linalg.norm(emb))
        if norm < 1e-8:
            log.warning("EVINDEX_ZERO_NORM: skipping node %s — dedup index gap", nid)
            return
        if not math.isfinite(norm):
            log.warning("EVIDENCE_INDEX_NAN: skipping node %s with non-finite embedding", nid)
            return
        normed = (emb / norm).reshape(1, -1)
        if self._normed.shape[0] == 0:
            self._normed = normed
        elif self._normed.shape[1] != normed.shape[1]:
            log.error(
                "EVIDENCE_INDEX_DIM: node %s dim=%d vs index dim=%d — skipping",
                nid,
                normed.shape[1],
                self._normed.shape[1],
            )
            return
        else:
            self._normed = np.vstack([self._normed, normed])
        self._ids.append(nid)
        self._id_set.add(nid)

    def find_dup(self, candidate_emb: np.ndarray, threshold: float) -> NodeId:
        """Find the nearest existing node above threshold, or EMPTY_NODE_ID."""
        if self._normed.shape[0] == 0:
            return EMPTY_NODE_ID
        if not np.all(np.isfinite(candidate_emb)):
            log.warning("DEDUP_NONFINITE: candidate embedding contains NaN/Inf")
            return EMPTY_NODE_ID
        c_norm = float(np.linalg.norm(candidate_emb))
        if c_norm < 1e-8:
            return EMPTY_NODE_ID
        sims = self._normed @ (candidate_emb / c_norm)
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= threshold:
            dup_id = self._ids[best_idx]
            log.debug(
                "DEDUP_MATCH: sim=%.4f target=%s",
                float(sims[best_idx]),
                dup_id,
            )
            return dup_id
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
    ev_id = new_node_id()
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
    log.debug(
        "EVIDENCE_CREATED: sid=%s strength=%.3f emb_dim=%d src=%s",
        ev_sid,
        strength,
        ev_emb.shape[0] if not is_empty_embedding(ev_emb) else 0,
        source_description[:60],
    )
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
    *,
    staged_hashes: set[int] | None = None,
) -> tuple[EvidenceNode, ...]:
    """Create atomic evidence nodes from fetched page content.

    Short content (below rechunk threshold) produces a single node
    using precomputed_emb if available. Long content is split via
    chunk_page; each chunk gets per-chunk embedding + GA scoring.
    Pipeline: dedup → embed → GA gate → strength → persist.
    """
    if not content.strip():
        return ()

    _, body = split_evidence_header(content)
    fp_text = body or content
    chunk_text = body or content

    if len(chunk_text.strip()) < _MIN_EVIDENCE_CHARS:
        log.debug(
            "INGEST_TOO_SHORT: body_len=%d min=%d src=%s",
            len(chunk_text.strip()),
            _MIN_EVIDENCE_CHARS,
            source_description[:60],
        )
        return ()

    has_precomputed = not is_empty_embedding(precomputed_emb)
    if len(chunk_text) >= _EMBED_CHUNK_THRESHOLD and not has_precomputed:
        max_chars = CHUNK_MAX_CHARS
        chunks = chunk_page(chunk_text, max_chars=max_chars)
        original_chunks = len(chunks)
        while len(chunks) > _MAX_CHUNKS_PER_PAGE:
            page_min = len(chunk_text) // _MAX_CHUNKS_PER_PAGE
            max_chars = max(max_chars + _CHUNK_GROWTH_STEP, page_min)
            chunks = chunk_page(chunk_text, min_chars=max_chars // 3, max_chars=max_chars)
        if len(chunks) < original_chunks:
            log.info(
                "INGEST_RECHUNK: %d→%d chunks (max_chars=%d) src=%s",
                original_chunks,
                len(chunks),
                max_chars,
                source_description[:60],
            )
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
                staged_hashes=staged_hashes,
            )
        if len(chunks) == 1:
            chunk_text = chunks[0]
            _, fp_body = split_evidence_header(chunk_text)
            fp_text = fp_body or chunk_text
            content = chunk_text
            embed_text = clean_for_embedding(chunk_text)
            precomputed_emb = EMPTY_EMBEDDING

    h = content_fingerprint(fp_text)
    if h in content_hashes:
        log.debug(
            "INGEST_HASH_DEDUP: content_len=%d fingerprint=%d src=%s",
            len(content),
            h,
            source_description[:60],
        )
        return ()

    resolved_et = embed_text or clean_for_embedding(content)
    emb = (
        precomputed_emb
        if not is_empty_embedding(precomputed_emb)
        else await embedder.embed_doc(resolved_et)
    )

    if not np.all(np.isfinite(emb)):
        content_hashes.add(h)
        log.warning(
            "INGEST_NONFINITE_EMBED: single-chunk skipped (NaN/Inf) fp=%d src=%s",
            h,
            source_description[:60],
        )
        return ()
    emb_norm = float(np.linalg.norm(emb))
    if emb_norm < 1e-8:
        content_hashes.add(h)
        log.warning(
            "INGEST_ZERO_EMBED: single-chunk skipped (zero-norm) fp=%d src=%s",
            h,
            source_description[:60],
        )
        return ()
    ga = goal_alignment(emb, goal_query_emb)
    gate_val = soft_gate(ga, ga_floor)
    strength = evidence_strength(ga, strength_floor, strength_ceil) * gate_val

    if gate_val < GATE_REJECTION_THRESHOLD:
        content_hashes.add(h)
        log.info(
            "INGEST_GATED: ga=%.3f gate=%.6f floor=%.3f "
            "emb_norm=%.4f fp=%d — evidence rejected by GA gate",
            ga,
            gate_val,
            ga_floor,
            emb_norm,
            h,
        )
        return ()

    _commit_target = staged_hashes if staged_hashes is not None else content_hashes
    _commit_target.add(h)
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
    log.debug(
        "INGEST_OK: ev=%s ga=%.3f strength=%.3f content_len=%d src=%s",
        ev.short_id,
        ga,
        strength,
        len(content),
        source_description[:60],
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
    staged_hashes: set[int] | None = None,
) -> tuple[EvidenceNode, ...]:
    """Batch ingest multiple chunks with vectorized GA scoring."""
    unique_chunks: list[str] = []
    precomputed_fps: list[int] = []
    batch_fps: set[int] = set()
    n_hash_dedup = 0
    n_short = 0
    for chunk_text in chunks:
        if not chunk_text.strip():
            continue
        _, body = split_evidence_header(chunk_text)
        raw_body = (body or chunk_text).strip()
        if len(raw_body) < _MIN_EVIDENCE_CHARS:
            n_short += 1
            continue
        fp = content_fingerprint(body or chunk_text)
        if fp in content_hashes or fp in batch_fps:
            n_hash_dedup += 1
            continue
        unique_chunks.append(chunk_text)
        precomputed_fps.append(fp)
        batch_fps.add(fp)
    if n_short > 0:
        log.debug(
            "INGEST_SHORT_CHUNKS: %d/%d chunks below min=%d src=%s",
            n_short,
            len(chunks),
            _MIN_EVIDENCE_CHARS,
            source_description[:60],
        )
    if n_hash_dedup > 0:
        log.debug(
            "INGEST_HASH_DEDUP_BATCH: %d/%d chunks rejected by hash dedup src=%s",
            n_hash_dedup,
            len(chunks),
            source_description[:60],
        )
    if not unique_chunks:
        return ()

    cleaned_chunks = [clean_for_embedding(c) for c in unique_chunks]
    chunk_embs = await embedder.embed_batch(cleaned_chunks)

    emb_mat = np.array(chunk_embs, dtype=np.float32)
    raw_cos = batch_cosine_similarity(emb_mat, goal_query_emb)
    chunk_gas = normalize_cosine_batch(raw_cos)
    base_strengths = batch_strengths(chunk_gas, strength_floor, strength_ceil)
    gates = soft_gate_vec(chunk_gas, ga_floor)

    if len(emb_mat) >= _CENTROID_MIN_CHUNKS:
        norms_c = np.linalg.norm(emb_mat, axis=1, keepdims=True)
        normed_mat = emb_mat / np.maximum(norms_c, 1e-8)
        centroid = normed_mat.mean(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-8:
            centroid /= c_norm
            centroid_sims = normed_mat @ centroid
            spread = float(centroid_sims.std())
            if spread > _CENTROID_MIN_SPREAD:
                cutoff = max(
                    float(np.percentile(centroid_sims, _CENTROID_CUTOFF_PERCENTILE)),
                    _CENTROID_CUTOFF_FLOOR,
                )
                outlier_mask = centroid_sims < cutoff
                n_outliers = int(outlier_mask.sum())
                if n_outliers > 0:
                    penalty = spread * spread
                    gates[outlier_mask] *= penalty
                    log.info(
                        "INGEST_CENTROID: %d/%d chunks below cutoff=%.3f "
                        "(spread=%.3f penalty=%.3f)",
                        n_outliers,
                        len(emb_mat),
                        cutoff,
                        spread,
                        penalty,
                    )

    effective_strengths = base_strengths * gates

    n_gated = int((gates < GATE_REJECTION_THRESHOLD).sum())
    emb_norms = np.linalg.norm(emb_mat, axis=1)
    norm_anomalies = int(((emb_norms < NORM_LOWER_BOUND) | (emb_norms > NORM_UPPER_BOUND)).sum())
    if norm_anomalies > 0:
        log.warning(
            "INGEST_BATCH_ANOMALY: %d/%d chunks have abnormal emb norms "
            "[min=%.3f max=%.3f mean=%.3f] — check embedding model",
            norm_anomalies,
            len(unique_chunks),
            float(emb_norms.min()),
            float(emb_norms.max()),
            float(emb_norms.mean()),
        )

    nodes: list[EvidenceNode] = []
    for idx, chunk_text in enumerate(unique_chunks):
        _, body = split_evidence_header(chunk_text)
        fp = precomputed_fps[idx]
        if float(gates[idx]) < GATE_REJECTION_THRESHOLD:
            content_hashes.add(fp)
            continue
        if float(emb_norms[idx]) < 1e-8 or not np.all(np.isfinite(emb_mat[idx])):
            content_hashes.add(fp)
            log.warning(
                "INGEST_ZERO_EMBED: chunk %d/%d skipped (norm=%.4f) fp=%d",
                idx,
                len(unique_chunks),
                float(emb_norms[idx]),
                fp,
            )
            continue
        _ct = staged_hashes if staged_hashes is not None else content_hashes
        _ct.add(fp)
        node = EvidenceNode(
            id=new_node_id(),
            short_id=store.next_short_id(ShortIdPrefix.EVIDENCE),
            content=chunk_text,
            embed_text=cleaned_chunks[idx],
            strength=float(effective_strengths[idx]),
            embedding=emb_mat[idx],
            source_description=source_description,
        )
        await store.create_node(tx, node)
        nodes.append(node)

    ga_persisted = chunk_gas[
        [i for i, g in enumerate(gates) if float(g) >= 1e-6 and float(emb_norms[i]) >= 1e-8]
    ]
    log.info(
        "INGEST_BATCH: chunks=%d unique=%d persisted=%d gated=%d "
        "ga=[min=%.3f max=%.3f mean=%.3f] src=%s",
        len(chunks),
        len(unique_chunks),
        len(nodes),
        n_gated,
        float(ga_persisted.min()) if len(ga_persisted) > 0 else 0.0,
        float(ga_persisted.max()) if len(ga_persisted) > 0 else 0.0,
        float(ga_persisted.mean()) if len(ga_persisted) > 0 else 0.0,
        source_description[:60],
    )
    return tuple(nodes)

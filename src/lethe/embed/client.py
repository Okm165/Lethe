"""HTTP client for the llama.cpp embedding server.

Async interface to the dedicated embedding server (Qwen3-Embedding-0.6B
on GPU). Handles batching, L2 normalization, and auto-chunking for
texts exceeding server ctx-size.

Qwen3-native format: raw text for documents, ``Instruct/Query`` prefix
for queries. Long texts are chunked via ``chunk_page`` and composed via
position-weighted mean (``compose_page_embedding``).

Load balancing: when ``base_url`` contains comma-separated URLs
(e.g. ``http://node-0:8090,http://node-1:8090``), requests are
distributed round-robin across all backends. This ensures both GPU
replicas are utilized evenly regardless of K8s kube-proxy behavior.

Resilience: on 500 (KV cache pressure from --parallel), the batch is
split into individual requests. On HTTP errors, the batch is retried
as singles after a 1s delay. 400 errors (oversized input) trigger the
same split-to-singles path.

Wrapped by ``drivers/embed.py`` (coalescing + semaphore). Used by
``loop/iterate.py`` and ``search/engine.py`` for all embedding I/O.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Final, Protocol

import httpx
import numpy as np

from lethe.chunk import CHUNK_MAX_CHARS, chunk_page, compose_page_embedding
from lethe.config.config import EmbedServerConfig  # noqa: TCH001

_MAX_SINGLE_CHARS: int = CHUNK_MAX_CHARS
"""Max chars for a single embed request — aligned with chunk.CHUNK_MAX_CHARS."""

log = logging.getLogger(__name__)


QUERY_INSTRUCTION_DEFAULT: Final[str] = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
"""Qwen3-Embedding default query instruction prefix."""


def format_query_prompt(text: str, instruction: str = QUERY_INSTRUCTION_DEFAULT) -> str:
    """Wrap text in the Qwen3-Embedding ``Instruct/Query`` prefix."""
    return f"Instruct: {instruction}\nQuery: {text}"


class EmbedClient(Protocol):
    """Embedding client protocol."""

    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts. Returns (N, D) L2-normalized matrix."""
        ...

    async def embed_doc(self, text: str) -> np.ndarray:
        """Embed document text. Qwen3: raw text, no prefix."""
        ...

    async def embed_query(self, text: str, instruction: str = "") -> np.ndarray:
        """Embed query text. Qwen3: Instruct/Query format."""
        ...

    async def close(self) -> None:
        """Release resources."""
        ...


class HttpEmbedClient:
    """Production adapter: HTTP to llama.cpp embedding server.

    Supports round-robin load balancing across multiple URLs. When
    ``config.base_url`` contains commas, each request is routed to
    the next backend in sequence (atomic modulo counter).
    """

    def __init__(self, config: EmbedServerConfig) -> None:
        self._config = config
        urls = [u.strip() for u in config.base_url.split(",") if u.strip()]
        if not urls:
            urls = [config.base_url]
        self._clients: list[httpx.AsyncClient] = []
        for url in urls:
            self._clients.append(
                httpx.AsyncClient(
                    base_url=url,
                    timeout=config.timeout_s,
                    limits=httpx.Limits(
                        max_connections=max(1, config.max_concurrent * 2 // len(urls)),
                        max_keepalive_connections=max(1, config.max_concurrent // len(urls)),
                        keepalive_expiry=30,
                    ),
                )
            )
        self._rr_counter = 0
        self._fallback_sem = asyncio.Semaphore(config.max_concurrent)

    @property
    def _client(self) -> httpx.AsyncClient:
        """Round-robin select next backend."""
        idx = self._rr_counter % len(self._clients)
        self._rr_counter += 1
        return self._clients[idx]

    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed texts in server-sized batches, returning (N, D) L2-normalized matrix.

        Oversized texts (>``_MAX_SINGLE_CHARS``) are split to single-request
        mode to avoid server 413s. Server 500s on a batch trigger automatic
        split-to-singles fallback for that chunk.
        """
        if not texts:
            return np.empty((0, self._config.model_dimensions), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        bs = self._config.batch_size
        for i in range(0, len(texts), bs):
            chunk = texts[i : i + bs]
            long_set = {j for j, t in enumerate(chunk) if len(t) > _MAX_SINGLE_CHARS}
            if long_set:
                short_texts = [t for j, t in enumerate(chunk) if j not in long_set]
                short_vecs: list[np.ndarray] = []
                if short_texts:
                    sub = await self.embed_batch(short_texts)
                    short_vecs = [sub[k] for k in range(len(short_texts))]
                long_vecs: list[np.ndarray] = []
                await self._split_to_singles(
                    [chunk[j] for j in sorted(long_set)], long_vecs, delay=0.0
                )
                si, li = 0, 0
                for j in range(len(chunk)):
                    if j in long_set:
                        all_embeddings.append(long_vecs[li])
                        li += 1
                    else:
                        all_embeddings.append(short_vecs[si])
                        si += 1
                continue
            try:
                response = await self._client.post(
                    "/v1/embeddings",
                    json={"input": chunk, "model": "default"},
                )
                if response.status_code >= 500:
                    log.debug(
                        "EMBED_500: KV cache pressure (n=%d), splitting batch",
                        len(chunk),
                    )
                    await self._split_to_singles(chunk, all_embeddings, delay=0.5)
                    continue
                if response.status_code == 400:
                    log.warning(
                        "EMBED_400: server rejected batch (n=%d), splitting",
                        len(chunk),
                    )
                    await self._split_to_singles(chunk, all_embeddings, delay=0.0)
                    continue
                response.raise_for_status()
            except (httpx.HTTPError, httpx.RemoteProtocolError) as exc:
                log.warning("EMBED_BATCH_RETRY: %s (n=%d), splitting to singles", exc, len(chunk))
                await self._split_to_singles(chunk, all_embeddings, delay=1.0)
                continue
            try:
                data = response.json()["data"]
                for item in sorted(data, key=lambda x: x["index"]):
                    vec = np.array(item["embedding"], dtype=np.float32)
                    all_embeddings.append(vec)
            except (KeyError, ValueError, TypeError) as exc:
                log.warning(
                    "EMBED_PARSE_FAIL: n=%d status=%d err=%s — splitting to singles",
                    len(chunk),
                    response.status_code,
                    exc,
                )
                await self._split_to_singles(chunk, all_embeddings, delay=0.5)
                continue

        result = _normalize(np.stack(all_embeddings))
        if result.shape[0] != len(texts):
            raise ValueError(
                f"Embed batch shape mismatch: expected {len(texts)} rows, got {result.shape[0]}"
            )
        expected_dim = self._config.model_dimensions
        if result.shape[1] != expected_dim:
            raise ValueError(f"Embed dim mismatch: expected {expected_dim}, got {result.shape[1]}")
        return result

    async def _split_to_singles(
        self,
        texts: list[str],
        out: list[np.ndarray],
        *,
        delay: float,
    ) -> None:
        """Fallback: embed each text individually after a batch failure.

        Connection errors yield zero vectors (caught by downstream
        ``EV_ZERO_NORM_SKIP`` checks) instead of crashing the pipeline.
        """
        if delay > 0:
            await asyncio.sleep(delay)
        dim = self._config.model_dimensions
        sem = self._fallback_sem

        async def _one(text: str, idx: int) -> np.ndarray:
            async with sem:
                try:
                    return await self._embed_with_chunking(text)
                except (httpx.HTTPError, OSError, ValueError) as exc:
                    log.warning(
                        "EMBED_SINGLE_FAIL: item %d/%d (%d chars) %s — zero vector",
                        idx,
                        len(texts),
                        len(text),
                        type(exc).__name__,
                    )
                    return np.zeros(dim, dtype=np.float32)

        results = await asyncio.gather(*(_one(t, i) for i, t in enumerate(texts)))
        out.extend(results)

    async def _embed_with_chunking(self, text: str) -> np.ndarray:
        """Embed a single text, chunking if it exceeds server capacity.

        Returns L2-normalized vector regardless of path (short or chunked).
        Raises ``httpx.HTTPError`` or ``ValueError`` on unrecoverable failure.
        """
        if len(text) <= _MAX_SINGLE_CHARS:
            resp = await self._client.post(
                "/v1/embeddings",
                json={"input": [text], "model": "default"},
            )
            resp.raise_for_status()
            data = resp.json().get("data")
            if not data or "embedding" not in data[0]:
                raise ValueError(f"Malformed embed response for text len={len(text)}")
            vec = np.array(data[0]["embedding"], dtype=np.float32)
            result: np.ndarray = _normalize(vec.reshape(1, -1))[0]
            return result
        chunks = chunk_page(text, max_chars=_MAX_SINGLE_CHARS)
        if not chunks:
            chunks = [text[:_MAX_SINGLE_CHARS]]
        chunk_embs = await self.embed_batch(chunks)
        composed = compose_page_embedding(chunk_embs)
        result_c: np.ndarray = _normalize(composed.reshape(1, -1))[0]
        return result_c

    async def embed_doc(self, text: str) -> np.ndarray:
        """Embed document text. Auto-chunks if text exceeds server capacity."""
        return await self._embed_with_chunking(text)

    async def embed_query(self, text: str, instruction: str = "") -> np.ndarray:
        """Embed query text. Qwen3: Instruct/Query format with task-specific instruction.

        Long queries are chunked and composed via position-weighted mean
        rather than truncated, preserving full semantic content.
        """
        prompt = format_query_prompt(text, instruction or QUERY_INSTRUCTION_DEFAULT)
        if len(prompt) <= _MAX_SINGLE_CHARS:
            batch = await self.embed_batch([prompt])
            return batch[0]
        return await self._embed_with_chunking(prompt)

    async def close(self) -> None:
        for client in self._clients:
            await client.aclose()


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows to S^(D-1).  Sub-eps rows become zero (not noise)."""
    matrix = np.where(np.isfinite(matrix), matrix, 0.0)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    out = np.zeros_like(matrix)
    np.divide(matrix, norms, out=out, where=norms > 1e-8)
    return out

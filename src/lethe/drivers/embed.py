"""Driver adapter: coalescing embed client.

Wraps ``embed/client.py`` behind the ``EmbedClient`` protocol.
Concurrent single-item embed calls are coalesced into batched HTTP
requests, reducing round-trip overhead. A background task flushes
pending items when either ``batch_size`` items accumulate or a 50ms
debounce window expires.

Used by ``loop/iterate.py`` and ``search/engine.py`` for all
embedding I/O. Configured via ``EmbedServerConfig``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import httpx
import numpy as np

from lethe.embed.client import format_query_prompt

if TYPE_CHECKING:
    from lethe.config.config import EmbedServerConfig
    from lethe.embed.client import EmbedClient

log = logging.getLogger(__name__)

_FLUSH_DEBOUNCE_S: Final[float] = 0.05


@dataclass(slots=True)
class _PendingItem:
    """Single text awaiting embedding, with its result future."""

    text: str
    future: asyncio.Future[np.ndarray]


class CoalescingEmbedClient:
    """EmbedClient wrapper that coalesces concurrent embed_doc/embed_query calls.

    Maintains separate queues for doc and query embeddings (different
    formatting in the underlying model). Flush triggers on batch_size
    accumulation or debounce timeout.
    """

    def __init__(self, inner: EmbedClient, config: EmbedServerConfig) -> None:
        """Wrap ``inner`` with coalescing queues bounded by ``config``.

        Separate doc and query queues flush on batch-size threshold or
        after a debounce timeout (50ms). A semaphore limits concurrent
        API calls to match the embedding server's capacity.
        """
        self._inner = inner
        self._sem = asyncio.Semaphore(config.max_concurrent)
        self._batch_size = config.batch_size
        self._doc_queue: list[_PendingItem] = []
        self._query_queues: dict[str, list[_PendingItem]] = {}
        self._flush_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    def _cancel_debounce(self) -> None:
        """Cancel pending debounce flush when a batch-size flush fires."""
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
            self._flush_task = None

    async def _schedule_flush(self) -> None:
        """Start or restart the debounce timer for flushing queues."""
        if self._flush_task is not None and not self._flush_task.done():
            return
        self._flush_task = asyncio.create_task(self._debounce_flush())

    async def _debounce_flush(self) -> None:
        """Wait for debounce window then flush all pending queues."""
        await asyncio.sleep(_FLUSH_DEBOUNCE_S)
        await self._flush_all()

    async def _flush_all(self) -> list[asyncio.Task[None]]:
        """Flush doc and query queues, returning spawned tasks."""
        tasks: list[asyncio.Task[None]] = []
        async with self._lock:
            if self._doc_queue:
                batch = self._doc_queue[:]
                self._doc_queue.clear()
                tasks.append(asyncio.create_task(self._flush_doc_batch(batch)))
            for instruction, queue in list(self._query_queues.items()):
                if queue:
                    batch = queue[:]
                    queue.clear()
                    tasks.append(asyncio.create_task(self._flush_query_batch(batch, instruction)))
                else:
                    del self._query_queues[instruction]
        return tasks

    async def _flush_doc_batch(self, batch: list[_PendingItem]) -> None:
        """Batch-embed coalesced doc texts.

        Partitions into short (<500 chars) and long texts BEFORE acquiring
        the semaphore. Short texts go as a single batch HTTP call; long
        texts are processed concurrently outside the semaphore to avoid
        head-of-line blocking (a single long text previously held the
        semaphore for the entire sequential embed_doc chain).

        On batch failure, falls back to per-item embedding so one bad
        text doesn't kill all unrelated documents in the same flush.
        """
        short_items: list[_PendingItem] = []
        long_items: list[_PendingItem] = []
        for item in batch:
            (short_items if len(item.text) <= 500 else long_items).append(item)

        t0 = time.perf_counter()
        try:
            tasks: list[asyncio.Task[None]] = []
            if short_items:
                tasks.append(asyncio.create_task(self._embed_short_batch(short_items)))
            for item in long_items:
                tasks.append(asyncio.create_task(self._embed_long_single(item)))
            if tasks:
                await asyncio.gather(*tasks)
            dt = time.perf_counter() - t0
            if dt > 30.0 and len(batch) / dt < 1.0:
                log.warning(
                    "EMBED_BATCH_SLOW: %.1fs n=%d rate=%.1f/s", dt, len(batch), len(batch) / dt
                )
        except Exception as exc:
            log.warning(
                "EMBED_DOC_BATCH_FAIL: n=%d err=%s(%s) — retrying per-item",
                len(batch),
                type(exc).__name__,
                exc,
            )
            await self._fallback_per_item(batch)

    async def _embed_short_batch(self, items: list[_PendingItem]) -> None:
        """Embed a batch of short texts in one HTTP call under the semaphore."""
        async with self._sem:
            texts = [it.text for it in items]
            vecs = await self._inner.embed_batch(texts)
        for i, item in enumerate(items):
            if i < len(vecs) and not item.future.done():
                item.future.set_result(vecs[i])
        if len(vecs) != len(items):
            log.warning(
                "EMBED_DOC_LEN_MISMATCH: expected=%d got=%d — fallback for remainder",
                len(items),
                len(vecs),
            )
            remainder = [it for it in items[len(vecs) :] if not it.future.done()]
            if remainder:
                await self._fallback_per_item(remainder)

    async def _embed_long_single(self, item: _PendingItem) -> None:
        """Embed a single long text under the semaphore (auto-chunks internally)."""
        try:
            async with self._sem:
                vec = await self._inner.embed_doc(item.text)
            if not item.future.done():
                item.future.set_result(vec)
        except (OSError, httpx.HTTPError, ValueError) as exc:
            if not item.future.done():
                item.future.set_exception(exc)

    async def _fallback_per_item(self, batch: list[_PendingItem]) -> None:
        """Retry each unresolved item individually after a batch failure."""
        for item in batch:
            if item.future.done():
                continue
            try:
                async with self._sem:
                    vec = await self._inner.embed_doc(item.text)
                if not item.future.done():
                    item.future.set_result(vec)
            except Exception as exc:
                if not item.future.done():
                    item.future.set_exception(exc)

    async def _fallback_query_per_item(self, batch: list[_PendingItem], instruction: str) -> None:
        """Retry each unresolved query item individually after a batch failure."""
        for item in batch:
            if item.future.done():
                continue
            try:
                async with self._sem:
                    vec = await self._inner.embed_query(item.text, instruction)
                if not item.future.done():
                    item.future.set_result(vec)
            except Exception as exc:
                if not item.future.done():
                    item.future.set_exception(exc)

    async def _flush_query_batch(self, batch: list[_PendingItem], instruction: str) -> None:
        """Batch-embed coalesced query texts with Qwen3 Instruct/Query format.

        Applies the same instruct prefix that embed_query uses, then
        sends as a single batch POST for efficiency.
        """
        t0 = time.perf_counter()
        try:
            async with self._sem:
                texts = [format_query_prompt(item.text, instruction) for item in batch]
                vecs = await self._inner.embed_batch(texts)
            dt = time.perf_counter() - t0
            if dt > 10.0 and len(batch) / dt < 10.0:
                log.warning(
                    "EMBED_BATCH_SLOW: %.1fs n=%d rate=%.1f/s", dt, len(batch), len(batch) / dt
                )
            for i, item in enumerate(batch):
                if i < len(vecs) and not item.future.done():
                    item.future.set_result(vecs[i])
            if len(vecs) != len(batch):
                log.warning(
                    "EMBED_QUERY_LEN_MISMATCH: expected=%d got=%d — fallback for remainder",
                    len(batch),
                    len(vecs),
                )
                remainder = [item for item in batch[len(vecs) :] if not item.future.done()]
                if remainder:
                    await self._fallback_query_per_item(remainder, instruction)
        except (OSError, httpx.HTTPError, ValueError) as exc:
            log.warning(
                "EMBED_QUERY_BATCH_FAIL: n=%d err=%s(%s) — retrying per-item",
                len(batch),
                type(exc).__name__,
                exc,
            )
            await self._fallback_query_per_item(batch, instruction)

    async def embed_doc(self, text: str) -> np.ndarray:
        """Enqueue a doc embed, coalescing with concurrent callers."""
        loop = asyncio.get_running_loop()
        item = _PendingItem(text=text, future=loop.create_future())
        async with self._lock:
            self._doc_queue.append(item)
            if len(self._doc_queue) >= self._batch_size:
                batch = self._doc_queue[:]
                self._doc_queue.clear()
                self._cancel_debounce()
                asyncio.create_task(self._flush_doc_batch(batch))
            else:
                await self._schedule_flush()
        return await item.future

    async def embed_query(self, text: str, instruction: str = "") -> np.ndarray:
        """Enqueue a query embed, coalescing with same-instruction callers."""
        loop = asyncio.get_running_loop()
        item = _PendingItem(text=text, future=loop.create_future())
        async with self._lock:
            queue = self._query_queues.setdefault(instruction, [])
            queue.append(item)
            if len(queue) >= self._batch_size:
                batch = queue[:]
                queue.clear()
                self._cancel_debounce()
                asyncio.create_task(self._flush_query_batch(batch, instruction))
            else:
                await self._schedule_flush()
        return await item.future

    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed texts in parallel chunks, one semaphore slot per HTTP batch.

        Splits into batch_size chunks and sends them concurrently —
        uses all available K8s replicas instead of serializing through
        one semaphore slot.
        """
        if not texts:
            return await self._inner.embed_batch(texts)

        bs = self._batch_size
        chunks = [texts[i : i + bs] for i in range(0, len(texts), bs)]

        async def _embed_chunk(chunk: list[str]) -> np.ndarray:
            async with self._sem:
                return await self._inner.embed_batch(chunk)

        t0 = time.perf_counter()
        if len(chunks) == 1:
            result = await _embed_chunk(chunks[0])
        else:
            parts = await asyncio.gather(*(_embed_chunk(c) for c in chunks))
            result = np.concatenate(parts, axis=0)
        dt = time.perf_counter() - t0
        if dt > 30.0 and len(texts) / dt < 10.0:
            log.warning(
                "EMBED_BATCH_SLOW: %.1fs n=%d rate=%.1f/s", dt, len(texts), len(texts) / dt
            )
        return result

    async def close(self) -> None:
        """Flush pending work, await completion, then close inner client."""
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
        tasks = await self._flush_all()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._inner.close()

"""Driver adapters for external services.

CoalescingEmbedClient: batched embedding with request coalescing.

BrowserClient and STTClient are imported directly from their submodules.
LLM concurrency is owned by ``llm/client.HttpLLMClient`` (internal semaphore).
Search concurrency is owned by ``search/provider.SearXNGProvider`` (internal semaphore).
"""

from __future__ import annotations

from lethe.drivers.embed import CoalescingEmbedClient

__all__ = [
    "CoalescingEmbedClient",
]

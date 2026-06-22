"""Tests for driver wrappers — semaphore bounding and coalescing behavior."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from lethe.config.config import EmbedServerConfig, LLMServerConfig
from lethe.drivers.browser import is_media_signature
from lethe.drivers.embed import CoalescingEmbedClient
from lethe.llm.client import HttpLLMClient, LLMResponse


def _rand_vec(seed: int, dim: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32)


def _mock_embed_client(dim: int = 8) -> AsyncMock:
    mock = AsyncMock()

    async def _embed_doc(text: str) -> np.ndarray:
        return _rand_vec(len(text), dim)

    async def _embed_query(text: str, instruction: str = "") -> np.ndarray:
        return _rand_vec(len(text) + len(instruction), dim)

    async def _embed_single(text: str) -> np.ndarray:
        return _rand_vec(len(text), dim)

    async def _embed_batch(texts: list[str]) -> np.ndarray:
        return np.stack(
            [np.random.default_rng(len(t)).standard_normal(dim).astype(np.float32) for t in texts]
        )

    mock.embed_doc = AsyncMock(side_effect=_embed_doc)
    mock.embed_query = AsyncMock(side_effect=_embed_query)
    mock.embed_single = AsyncMock(side_effect=_embed_single)
    mock.embed_batch = AsyncMock(side_effect=_embed_batch)
    mock.close = AsyncMock()
    return mock


class TestIsMediaSignature:
    """is_media_signature: known container magic bytes."""

    def test_too_short_rejected(self) -> None:
        assert not is_media_signature(b"\x00" * 11)

    def test_ftyp_mp4(self) -> None:
        data = b"\x00\x00\x00\x1cftypmp42" + b"\x00" * 4
        assert is_media_signature(data)

    def test_riff_wav(self) -> None:
        assert is_media_signature(b"RIFF" + b"\x00" * 8)

    def test_flac(self) -> None:
        assert is_media_signature(b"fLaC" + b"\x00" * 8)

    def test_ogg(self) -> None:
        assert is_media_signature(b"OggS" + b"\x00" * 8)

    def test_id3_mp3(self) -> None:
        assert is_media_signature(b"ID3" + b"\x00" * 9)

    def test_mp3_sync_word(self) -> None:
        assert is_media_signature(b"\xff\xe0" + b"\x00" * 10)

    def test_ebml_webm(self) -> None:
        assert is_media_signature(b"\x1a\x45\xdf\xa3" + b"\x00" * 8)

    def test_html_rejected(self) -> None:
        assert not is_media_signature(b"<!DOCTYPE html>" + b"\x00" * 4)

    def test_javascript_rejected(self) -> None:
        assert not is_media_signature(b"var player = " + b"\x00" * 4)

    def test_empty_rejected(self) -> None:
        assert not is_media_signature(b"")


class TestLLMClientSemaphore:
    """HttpLLMClient bounds concurrent calls via internal semaphore."""

    async def test_semaphore_serializes(self) -> None:
        """With max_concurrent=1, calls should not overlap."""
        config = LLMServerConfig(max_concurrent=1)
        client = HttpLLMClient(config)
        call_active = False
        call_overlap = False

        async def slow_post(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_active, call_overlap
            if call_active:
                call_overlap = True
            call_active = True
            await asyncio.sleep(0.01)
            call_active = False
            resp = MagicMock()
            resp.status_code = 200
            resp.raise_for_status = MagicMock()
            resp.json = MagicMock(
                return_value={
                    "choices": [
                        {
                            "message": {"content": "answer", "reasoning_content": ""},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )
            return resp

        http_client: Any = client  # access internal httpx client for patching
        with patch.object(http_client._client, "post", side_effect=slow_post):
            results = await asyncio.gather(
                client.complete("s", "u1", 100),
                client.complete("s", "u2", 100),
            )
        assert not call_overlap, "Calls overlapped despite max_concurrent=1"
        assert all(isinstance(r, LLMResponse) for r in results)
        await client.close()


class TestCoalescingEmbedClient:
    """CoalescingEmbedClient batches and bounds embed calls."""

    @pytest.fixture
    def config(self) -> EmbedServerConfig:
        return EmbedServerConfig(model_dimensions=8, batch_size=4, max_concurrent=1)

    async def test_embed_doc_returns_vector(self, config: EmbedServerConfig) -> None:
        inner = _mock_embed_client(dim=8)
        driver = CoalescingEmbedClient(inner, config)
        result = await driver.embed_doc("hello world")
        assert result.shape == (8,)
        await driver.close()

    async def test_embed_single_passthrough(self, config: EmbedServerConfig) -> None:
        inner = _mock_embed_client(dim=8)
        driver = CoalescingEmbedClient(inner, config)
        result = await driver.embed_single("test")
        assert result.shape == (8,)
        inner.embed_single.assert_awaited_once_with("test")
        await driver.close()

    async def test_embed_batch_passthrough(self, config: EmbedServerConfig) -> None:
        inner = _mock_embed_client(dim=8)
        driver = CoalescingEmbedClient(inner, config)
        result = await driver.embed_batch(["a", "b", "c"])
        assert result.shape == (3, 8)
        inner.embed_batch.assert_awaited_once_with(["a", "b", "c"])
        await driver.close()

"""Driver: async whisper.cpp speech-to-text client.

Connects to whisper.cpp server sidecar via HTTP. Single method: POST
WAV bytes to /inference, receive timestamped transcript segments.
All audio is translated to English regardless of source language
(whisper's built-in translate mode).

Leaf module -- no lethe imports. Same structural role as embed/client.py.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Final, cast

import httpx

log = logging.getLogger(__name__)


def _fmt_ts(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _to_float(val: object) -> float:
    """Narrow a JSON value to float. Returns 0.0 for non-numeric types."""
    if isinstance(val, (int, float)):
        return float(val)
    return 0.0


class STTClient:
    """Async HTTP client for whisper.cpp /inference endpoint.

    Reuses a single httpx.AsyncClient across requests. Call close()
    when done (handled by main.py shutdown via ResearchEngine).
    """

    def __init__(self, base_url: str, *, timeout_s: float = 120.0, language: str = "") -> None:
        self._url: Final = f"{base_url.rstrip('/')}/inference"
        self._client = httpx.AsyncClient(timeout=timeout_s)
        self._language = language
        self._sem = asyncio.Semaphore(2)

    async def transcribe(self, wav_bytes: bytes) -> tuple[str, ...]:
        """POST 16kHz mono WAV, return timestamped text segments.

        Each segment: "[MM:SS - MM:SS] transcribed text".
        Returns empty tuple on failure (never raises) — caller
        falls through to HTML extraction.
        """
        if not wav_bytes:
            return ()
        async with self._sem:
            return await self._transcribe_inner(wav_bytes)

    async def _transcribe_inner(self, wav_bytes: bytes) -> tuple[str, ...]:
        data: dict[str, str] = {
            "response_format": "verbose_json",
            "temperature": "0.0",
            "translate": "true",
        }
        if self._language:
            data["language"] = self._language
        for attempt in range(2):
            try:
                resp = await self._client.post(
                    self._url,
                    files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                    data=data,
                )
                if resp.status_code == 503 and attempt == 0:
                    log.debug("STT_LOADING: model loading, retrying after 1s")
                    await asyncio.sleep(1.0)
                    continue
                resp.raise_for_status()
                return _parse_segments(resp.json())
            except (
                httpx.TimeoutException,
                httpx.HTTPError,
                OSError,
                ValueError,
                KeyError,
            ) as exc:
                if attempt == 0:
                    log.debug("STT_RETRY: %s(%s)", type(exc).__name__, str(exc)[:80])
                    continue
                log.warning(
                    "STT_FAIL: wav_size=%d %s(%s)",
                    len(wav_bytes),
                    type(exc).__name__,
                    str(exc)[:100],
                )
                return ()
        return ()

    async def close(self) -> None:
        await self._client.aclose()


def _parse_segments(body: dict[str, object]) -> tuple[str, ...]:
    """Parse whisper verbose_json response into timestamped strings."""
    segments_raw = body.get("segments")
    if not isinstance(segments_raw, list) or not segments_raw:
        text = body.get("text", "")
        return (str(text).strip(),) if text else ()
    segments = cast("list[dict[str, object]]", segments_raw)
    result: list[str] = []
    for seg in segments:
        t0 = _to_float(seg.get("start", seg.get("t0", 0)))
        t1 = _to_float(seg.get("end", seg.get("t1", 0)))
        text = str(seg.get("text", "")).strip()
        if text:
            result.append(f"[{_fmt_ts(t0)} - {_fmt_ts(t1)}] {text}")
    return tuple(result)

"""Tests for the resumable SSE streaming server logic."""

from __future__ import annotations

import asyncio

import pytest

from lethe.server import ResponseState, _stream_from_state


async def _collect_stream(state: ResponseState, *, starting_after: int = -1) -> list[str]:
    """Collect all SSE chunks from a stream generator."""
    chunks: list[str] = []
    async for chunk in _stream_from_state(state, starting_after=starting_after):
        chunks.append(chunk)
    return chunks


def _event_lines(chunks: list[str]) -> list[dict]:
    """Parse SSE chunks back into dicts (excluding heartbeats and [DONE])."""
    import json

    events = []
    for chunk in chunks:
        lines = chunk.strip().split("\n")
        for line in lines:
            if line.startswith("data: "):
                data = line[6:]
                if data != "[DONE]":
                    events.append(json.loads(data))
    return events


# ── Replay dedup: no duplicate events ─────────────────────────────────────


@pytest.mark.asyncio
async def test_stream_replay_no_duplicates_when_complete() -> None:
    """Completed state replays each event exactly once."""
    state = ResponseState(id="test-1")
    state.append_event({"type": "response.created", "response": {"id": "test-1"}})
    state.append_event({"type": "lethe:progress", "detail": "step 1"})
    state.mark_completed("Final answer")

    chunks = await _collect_stream(state, starting_after=-1)
    events = _event_lines(chunks)

    seq_numbers = [e["sequence_number"] for e in events]
    assert seq_numbers == sorted(set(seq_numbers)), "Duplicate sequence numbers detected"
    assert chunks[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_stream_replay_with_starting_after_skips_old() -> None:
    """starting_after=N skips events with seq <= N."""
    state = ResponseState(id="test-2")
    state.append_event({"type": "response.created", "response": {"id": "test-2"}})
    state.append_event({"type": "lethe:progress", "detail": "step 1"})
    state.append_event({"type": "lethe:progress", "detail": "step 2"})
    state.mark_completed("Answer")

    chunks = await _collect_stream(state, starting_after=2)
    events = _event_lines(chunks)

    assert all(e["sequence_number"] > 2 for e in events)
    assert any(e["type"] == "response.completed" for e in events)


@pytest.mark.asyncio
async def test_stream_live_follow_no_replay_dupe() -> None:
    """Events appended during replay phase are not sent twice in live-follow."""
    state = ResponseState(id="test-3")
    state.append_event({"type": "response.created", "response": {"id": "test-3"}})
    state.append_event({"type": "response.in_progress", "response": {"id": "test-3"}})

    collected: list[str] = []

    async def _stream_and_collect():
        async for chunk in _stream_from_state(state, starting_after=-1):
            collected.append(chunk)

    task = asyncio.create_task(_stream_and_collect())
    await asyncio.sleep(0.05)

    state.append_event({"type": "lethe:progress", "detail": "working"})
    await asyncio.sleep(0.05)
    state.mark_completed("Done")
    await asyncio.sleep(0.05)

    await task

    events = _event_lines(collected)
    seq_numbers = [e["sequence_number"] for e in events]
    assert seq_numbers == sorted(set(seq_numbers)), f"Duplicate seq numbers: {seq_numbers}"


@pytest.mark.asyncio
async def test_heartbeat_emitted_during_idle() -> None:
    """Heartbeat ping is emitted when no events arrive within the interval."""
    from unittest.mock import patch

    state = ResponseState(id="test-4")
    state.append_event({"type": "response.created", "response": {"id": "test-4"}})

    collected: list[str] = []

    with patch("lethe.server._HEARTBEAT_INTERVAL_S", 0.05):

        async def _stream_and_collect():
            async for chunk in _stream_from_state(state, starting_after=-1):
                collected.append(chunk)

        task = asyncio.create_task(_stream_and_collect())
        await asyncio.sleep(0.15)
        state.mark_completed("Done")
        await asyncio.sleep(0.05)
        await task

    pings = [c for c in collected if c == ": ping\n\n"]
    assert len(pings) >= 1, "Expected at least one heartbeat ping"


@pytest.mark.asyncio
async def test_stream_fast_completion_no_data_loss() -> None:
    """Events appended after snapshot but before status check are not lost.

    Simulates a response that completes almost instantly — the early-return
    path must still deliver all events including the completion.
    """
    state = ResponseState(id="test-5")
    state.append_event({"type": "response.created", "response": {"id": "test-5"}})
    state.append_event({"type": "response.in_progress", "response": {"id": "test-5"}})
    state.mark_completed("Fast result")

    chunks = await _collect_stream(state, starting_after=-1)
    events = _event_lines(chunks)

    types = [e["type"] for e in events]
    assert "response.output_text.done" in types, "Text done event missing"
    assert "response.completed" in types, "Completed event missing"
    assert chunks[-1] == "data: [DONE]\n\n"

    completed_evt = next(e for e in events if e["type"] == "response.completed")
    msg_item = completed_evt["response"]["output"][0]
    assert msg_item["content"][0]["text"] == "Fast result"

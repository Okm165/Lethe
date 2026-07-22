"""OpenAI Responses API server — the Lethe entry point.

``POST /v1/responses``              — run a Lethe session (background + stream).
``GET  /v1/responses/{id}``         — reconnect / resume streaming from a cursor.
``POST /v1/responses/{id}/cancel``  — cancel a queued or in-progress response.
``GET  /v1/queue``                  — queue position visibility.
``GET  /v1/models``                 — list the ``lethe`` model.
``GET  /health``                    — liveness probe.
``POST /v1/reset``                  — clear graph for a session.

Wire format strictly follows the OpenAI Responses API specification.
The SSE stream emits only standard event types (response.created,
response.in_progress, response.output_item.added, etc.).

Start with ``lethe`` or ``python -m lethe.server``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

import httpx
import uvicorn
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from lethe.config.config import Config
from lethe.graph.store import GraphStore
from lethe.main import connect_neo4j, run

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.requests import Request

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────

MODEL_ID: Final = "lethe"
_JSON: Final = "application/json"
_HEARTBEAT_INTERVAL_S: Final[float] = 15.0
_RESPONSE_TTL_S: Final[float] = 1800.0
_RESPONSE_MAX_AGE_S: Final[float] = 28800.0
_CLEANUP_INTERVAL_S: Final[float] = 60.0
_QUEUE_SIZE: Final[int] = int(os.environ.get("LETHE_QUEUE_SIZE", "64"))
_JOB_TIMEOUT_S: Final[float] = float(os.environ.get("LETHE_JOB_TIMEOUT_S", "14400"))

# ── API Key Authentication ────────────────────────────────────────────────

_VALID_KEYS: Final[frozenset[str]] = frozenset(
    k.strip() for k in os.environ.get("LETHE_API_KEYS", "").split(",") if k.strip()
)
_PER_KEY_MAX: Final[int] = int(os.environ.get("LETHE_PER_KEY_MAX_QUEUED", "3"))
_key_usage: dict[str, int] = {}

_config_cache: Config | None = None


def _get_config() -> Config:
    global _config_cache  # noqa: PLW0603
    if _config_cache is None:
        _config_cache = Config.from_env()
    return _config_cache


def _authenticate(request: Request) -> str | None:
    """Extract and validate Bearer token. Returns key or None."""
    if not _VALID_KEYS:
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.startswith("Bearer ") else ""
        return token or "__noauth__"
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth[7:].strip()
    return token if token in _VALID_KEYS else None


def _require_auth(request: Request) -> tuple[str, Response | None]:
    """Returns (api_key, None) on success or ("", error_response) on failure."""
    key = _authenticate(request)
    if key is None:
        return "", _error("Invalid or missing API key", status=401)
    return key, None


# ── Response State ────────────────────────────────────────────────────────


@dataclass
class ResponseState:
    """Tracks a single response lifecycle with sequence-numbered event buffer."""

    id: str
    api_key: str = ""
    session_id: str = ""
    status: Literal["queued", "in_progress", "completed", "failed"] = "queued"
    events: deque[dict[str, object]] = field(default_factory=deque)
    new_event: asyncio.Event = field(default_factory=asyncio.Event)
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    output_items: list[dict[str, object]] = field(default_factory=list)
    _seq: int = field(default=0, repr=False)

    def append_event(self, event: dict[str, object]) -> None:
        """Add an event with the next sequence number and notify waiters."""
        event["sequence_number"] = self._seq
        self._seq += 1
        self.events.append(event)
        self.new_event.set()

    def mark_completed(self, answer: str, reasoning_item: dict[str, object] | None = None) -> None:
        """Emit completion events and transition to completed state."""
        if self.status in ("completed", "failed"):
            return
        item_id = f"msg_{self.id[5:]}"
        text_part: dict[str, object] = {"type": "output_text", "annotations": [], "text": answer}
        output_item: dict[str, object] = {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [text_part],
        }
        self.append_event(
            {
                "type": "response.content_part.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": text_part,
            }
        )
        self.append_event(
            {
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "text": answer,
            }
        )
        self.append_event(
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": output_item,
            }
        )
        self.output_items.append(output_item)
        if reasoning_item:
            self.output_items.append(reasoning_item)
        self.append_event(
            {
                "type": "response.completed",
                "response": {
                    "id": self.id,
                    "object": "response",
                    "status": "completed",
                    "output": list(self.output_items),
                },
            }
        )
        self.status = "completed"
        self.completed_at = time.time()

    def mark_failed(self, message: str, error_type: str) -> None:
        """Emit failure event and transition to failed state."""
        if self.status in ("completed", "failed"):
            return
        self.append_event(
            {
                "type": "response.failed",
                "response": {
                    "id": self.id,
                    "status": "failed",
                    "error": {"message": message, "type": error_type},
                },
            }
        )
        self.status = "failed"
        self.completed_at = time.time()


_responses: dict[str, ResponseState] = {}


# ── Queue Infrastructure ──────────────────────────────────────────────────


@dataclass
class _QueueItem:
    state: ResponseState
    goal: str
    system_instructions: str
    session_id: str
    api_key: str
    usage_counted: bool = True


_task_queue: asyncio.Queue[_QueueItem] = asyncio.Queue(maxsize=_QUEUE_SIZE)
_pending_items: deque[_QueueItem] = deque()
_active_item: _QueueItem | None = None
_active_task: asyncio.Task[None] | None = None  # noqa: F842
_run_lock: asyncio.Lock = asyncio.Lock()


def _decrement_key_usage(api_key: str) -> None:
    if api_key in _key_usage:
        _key_usage[api_key] = max(0, _key_usage[api_key] - 1)


# ── Request models ───────────────────────────────────────────────────────


class ResponseInput(BaseModel):
    """Single input item for the responses API."""

    model_config = ConfigDict(frozen=True)
    role: Literal["system", "user", "assistant"] = "user"
    content: str | list[dict[str, str]] | None = ""

    def text(self) -> str:
        """Extract text content whether string or structured array."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return " ".join(
            p.get("text", "") for p in self.content if p.get("type") in ("input_text", "text")
        ).strip()


class CreateResponseRequest(BaseModel):
    """Validated subset of the OpenAI responses.create request."""

    model_config = ConfigDict(frozen=True)
    model: str = MODEL_ID
    input: list[ResponseInput] | str = ""
    instructions: str | None = None
    stream: bool = True
    session_id: str = ""

    def goal(self) -> str | None:
        if isinstance(self.input, str):
            return self.input if self.input else None
        for item in reversed(self.input):
            if item.role == "user":
                text = item.text()
                if text:
                    return text
        return None

    def system_instructions(self) -> str | None:
        if isinstance(self.input, str):
            return None
        parts: list[str] = []
        for item in self.input:
            if item.role == "system":
                text = item.text()
                if text:
                    parts.append(text)
        return "\n\n".join(parts) if parts else None


class ResetRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str


# ── Agent Execution (called by queue worker) ──────────────────────────────


async def _execute_agent(
    state: ResponseState,
    goal: str,
    system_instructions: str,
    session_id: str,
) -> None:
    """Execute the agent, pushing events into the ResponseState buffer."""
    progress_q: asyncio.Queue[str] = asyncio.Queue()
    run_task: asyncio.Task[str] | None = None

    msg_id = f"msg_{state.id[5:]}"
    reasoning_id = f"rs_{state.id[5:]}"

    state.append_event(
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [{"type": "output_text", "text": ""}],
            },
        }
    )
    state.append_event(
        {
            "type": "response.content_part.added",
            "item_id": msg_id,
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": ""},
        }
    )
    reasoning_started_at = time.time()
    state.append_event(
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "id": reasoning_id,
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
                "started_at": reasoning_started_at,
            },
        }
    )
    state.append_event(
        {
            "type": "response.reasoning_summary_part.added",
            "item_id": reasoning_id,
            "output_index": 1,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
        }
    )

    summary_text_parts: list[str] = []

    try:
        run_task = asyncio.create_task(
            run(
                goal,
                _get_config(),
                system_instructions=system_instructions,
                session_id=session_id,
                progress_queue=progress_q,
            )
        )

        while not run_task.done():
            try:
                detail = await asyncio.wait_for(progress_q.get(), timeout=0.3)
                summary_text_parts.append(detail)
                state.append_event(
                    {
                        "type": "response.output_text.delta",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": detail + "\n",
                    }
                )
                state.append_event(
                    {
                        "type": "response.reasoning_summary_text.delta",
                        "item_id": reasoning_id,
                        "output_index": 1,
                        "summary_index": 0,
                        "delta": detail + "\n",
                    }
                )
            except TimeoutError:
                pass

        while not progress_q.empty():
            detail = progress_q.get_nowait()
            summary_text_parts.append(detail)
            state.append_event(
                {
                    "type": "response.output_text.delta",
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": detail + "\n",
                }
            )
            state.append_event(
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": reasoning_id,
                    "output_index": 1,
                    "summary_index": 0,
                    "delta": detail + "\n",
                }
            )

        full_summary = "\n".join(summary_text_parts)
        state.append_event(
            {
                "type": "response.reasoning_summary_text.done",
                "item_id": reasoning_id,
                "output_index": 1,
                "summary_index": 0,
                "text": full_summary,
            }
        )
        state.append_event(
            {
                "type": "response.reasoning_summary_part.done",
                "item_id": reasoning_id,
                "output_index": 1,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": full_summary},
            }
        )
        state.append_event(
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "id": reasoning_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": full_summary}],
                    "started_at": reasoning_started_at,
                    "ended_at": time.time(),
                },
            }
        )
        reasoning_item: dict[str, object] = {
            "id": reasoning_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": full_summary}],
            "started_at": reasoning_started_at,
            "ended_at": time.time(),
        }

        state.mark_completed(run_task.result(), reasoning_item)

    except asyncio.CancelledError:
        state.mark_failed("Response was cancelled", "cancelled")
        raise
    except Exception as exc:
        err_msg, err_type = _format_agent_error(exc, goal)
        state.mark_failed(err_msg, err_type)
    finally:
        if run_task is not None and not run_task.done():
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await run_task


def _format_agent_error(exc: BaseException, goal: str) -> tuple[str, str]:
    """Log and format an agent execution error. Returns (message, type)."""
    if isinstance(exc, (OSError, httpx.HTTPError)):
        log.error(
            "AGENT_FAIL: goal='%s' err=%s(%s)",
            goal[:80],
            type(exc).__name__,
            str(exc)[:200],
        )
        return (
            f"Upstream service unavailable: {type(exc).__name__}",
            "dependency_error",
        )
    log.exception(
        "AGENT_FAIL: goal='%s' err=%s(%s)",
        goal[:80],
        type(exc).__name__,
        str(exc)[:200],
    )
    return (
        f"Internal error: {type(exc).__name__}: {str(exc)[:100]}",
        "internal_error",
    )


# ── Queue Worker ──────────────────────────────────────────────────────────


async def _queue_worker() -> None:
    """Drain the task queue one item at a time."""
    global _active_item, _active_task  # noqa: PLW0603
    while True:
        item = await _task_queue.get()
        if item in _pending_items:
            _pending_items.remove(item)

        try:
            if item.state.status in ("failed", "completed"):
                continue

            async with _run_lock:
                if item.state.status in ("failed", "completed"):  # pyright: ignore[reportUnnecessaryContains]
                    continue

                item.state.status = "in_progress"
                _active_item = item
                item.state.append_event(
                    {
                        "type": "response.in_progress",
                        "response": {
                            "id": item.state.id,
                            "object": "response",
                            "status": "in_progress",
                            "output": [],
                        },
                    }
                )

                agent_task = asyncio.create_task(
                    _execute_agent(
                        item.state,
                        item.goal,
                        item.system_instructions,
                        item.session_id,
                    )
                )
                _active_task = agent_task
                try:
                    await asyncio.wait_for(asyncio.shield(agent_task), timeout=_JOB_TIMEOUT_S)
                except TimeoutError:
                    agent_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await agent_task
                    if item.state.status == "in_progress":
                        item.state.mark_failed("Job exceeded maximum runtime", "timeout")
                except asyncio.CancelledError:
                    agent_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await agent_task
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        raise
                    if item.state.status == "in_progress":
                        item.state.mark_failed("Cancelled", "cancelled")
                finally:
                    _active_task = None
        except Exception:
            log.exception("WORKER_ERROR: unexpected failure for %s", item.state.id)
            if item.state.status not in ("failed", "completed"):
                item.state.mark_failed("Internal server error", "server_error")
        finally:
            _active_item = None
            if item.usage_counted:
                item.usage_counted = False
                _decrement_key_usage(item.api_key)
            _task_queue.task_done()


# ── SSE streaming helpers ────────────────────────────────────────────────


_STANDARD_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
        "response.failed",
        "response.incomplete",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "error",
    }
)


def _sse_line(event_type: str, data: dict[str, object]) -> str:
    """Format a single SSE event with event type, id, and JSON data."""
    seq = data.get("sequence_number", "")
    return f"id: {seq}\nevent: {event_type}\ndata: {json.dumps(data)}\n\n"


async def _stream_from_state(
    state: ResponseState,
    *,
    starting_after: int = -1,
) -> AsyncGenerator[str, None]:
    """Stream standard Responses API events from a ResponseState.

    Only emits events whose type is in _STANDARD_EVENT_TYPES (strict OpenAI
    Responses API compliance).  Supports cursor-based resumption via
    starting_after.
    """

    def _seq(ev: dict[str, object]) -> int:
        return int(ev["sequence_number"])  # type: ignore[arg-type]

    def _etype(ev: dict[str, object]) -> str:
        return str(ev["type"])

    # Replay buffered events
    for event in list(state.events):
        if _seq(event) > starting_after:
            starting_after = _seq(event)
            if _etype(event) in _STANDARD_EVENT_TYPES:
                yield _sse_line(_etype(event), event)

    # Live tail until terminal state
    last_yield = time.monotonic()
    while state.status not in ("completed", "failed"):
        state.new_event.clear()

        new_events = [e for e in state.events if _seq(e) > starting_after]
        if new_events:
            for event in new_events:
                starting_after = _seq(event)
                if _etype(event) in _STANDARD_EVENT_TYPES:
                    yield _sse_line(_etype(event), event)
                    last_yield = time.monotonic()
        else:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(state.new_event.wait(), timeout=_HEARTBEAT_INTERVAL_S)
            if time.monotonic() - last_yield >= _HEARTBEAT_INTERVAL_S:
                yield ": ping\n\n"
                last_yield = time.monotonic()

    # Drain any remaining events after terminal transition
    for event in state.events:
        if _seq(event) > starting_after and _etype(event) in _STANDARD_EVENT_TYPES:
            yield _sse_line(_etype(event), event)

    yield "data: [DONE]\n\n"


def _streaming_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }


# ── Enqueue helper ────────────────────────────────────────────────────────


def _enqueue(
    state: ResponseState,
    goal: str,
    system_instructions: str,
    session_id: str,
    api_key: str,
) -> Response | None:
    """Put item on queue. Returns error Response if queue/limit full, else None."""
    usage = _key_usage.get(api_key, 0)
    if _PER_KEY_MAX > 0 and usage >= _PER_KEY_MAX:
        del _responses[state.id]
        return _error(
            f"Per-key queue limit reached ({usage}/{_PER_KEY_MAX})",
            status=429,
        )

    if _active_item is not None and _active_item.session_id == session_id:
        del _responses[state.id]
        return _error(f"Session '{session_id}' already has an active request", status=409)
    for pending in _pending_items:
        if pending.session_id == session_id:
            del _responses[state.id]
            return _error(f"Session '{session_id}' already has a queued request", status=409)

    item = _QueueItem(
        state=state,
        goal=goal,
        system_instructions=system_instructions,
        session_id=session_id,
        api_key=api_key,
    )
    try:
        _task_queue.put_nowait(item)
    except asyncio.QueueFull:
        del _responses[state.id]
        return _error("Queue full — retry later", status=429)

    _pending_items.append(item)
    _key_usage[api_key] = usage + 1
    return None


# ── Endpoints: Responses API ──────────────────────────────────────────────


def _create_state_and_enqueue(
    goal: str,
    system_instructions: str,
    session_id: str,
    api_key: str,
    model: str = MODEL_ID,
) -> tuple[ResponseState, Response | None]:
    """Shared setup: create ResponseState, emit response.created, enqueue.

    Returns (state, None) on success or (state, error_response) on failure.
    """
    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    if not session_id:
        session_id = f"resp-{response_id}"
    state = ResponseState(id=response_id, api_key=api_key, session_id=session_id)
    _responses[response_id] = state

    state.append_event(
        {
            "type": "response.created",
            "response": {
                "id": response_id,
                "object": "response",
                "status": "queued",
                "model": model,
                "output": [],
            },
        }
    )

    enqueue_err = _enqueue(state, goal, system_instructions, session_id, api_key)
    return state, enqueue_err


async def _await_terminal(state: ResponseState) -> None:
    """Block until state reaches completed or failed."""
    while state.status in ("queued", "in_progress"):
        state.new_event.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(state.new_event.wait(), timeout=1.0)


async def create_response(request: Request) -> Response:
    """POST /v1/responses — create a response with background execution + streaming."""
    api_key, err = _require_auth(request)
    if err:
        return err

    try:
        raw: object = await request.json()
    except (json.JSONDecodeError, ValueError) as exc:
        return _error(f"Invalid JSON body: {str(exc)[:80]}")

    try:
        req = CreateResponseRequest.model_validate(raw)
    except ValidationError as exc:
        return _error(f"Request validation failed: {str(exc)[:200]}")

    goal = req.goal()
    if not goal:
        return _error("No user input in request")
    system_instructions = req.instructions or req.system_instructions() or ""

    state, enqueue_err = _create_state_and_enqueue(
        goal,
        system_instructions,
        req.session_id,
        api_key,
        req.model,
    )
    if enqueue_err:
        return enqueue_err

    if not req.stream:
        await _await_terminal(state)
        final_events = [e for e in state.events if e["type"] == "response.completed"]
        if final_events:
            return Response(json.dumps(final_events[-1]["response"]), media_type=_JSON)
        failed_events = [e for e in state.events if e["type"] == "response.failed"]
        if failed_events:
            err_resp = failed_events[-1].get("response")
            if isinstance(err_resp, dict):
                err_obj = err_resp.get("error")
                if isinstance(err_obj, dict):
                    return _error(str(err_obj.get("message", "Agent failed")), status=500)
            return _error("Agent failed", status=500)
        return _error("Response did not complete", status=500)

    return StreamingResponse(
        _stream_from_state(state, starting_after=-1),
        media_type="text/event-stream",
        headers=_streaming_headers(),
    )


async def retrieve_response(request: Request) -> Response:
    """GET /v1/responses/{id} — reconnect to an existing response stream."""
    api_key, err = _require_auth(request)
    if err:
        return err

    response_id = request.path_params["response_id"]
    state = _responses.get(response_id)
    if state is None or state.api_key != api_key:
        return _error(f"Response '{response_id}' not found", status=404)

    stream_param = request.query_params.get("stream", "false")
    try:
        raw = request.query_params.get(
            "starting_after",
            request.headers.get("last-event-id", "-1"),
        )
        starting_after = int(raw)
    except (ValueError, TypeError):
        return _error("starting_after must be an integer")

    if stream_param.lower() != "true":
        if state.status == "completed":
            completed = [e for e in state.events if e["type"] == "response.completed"]
            if completed:
                return Response(json.dumps(completed[-1]["response"]), media_type=_JSON)
        if state.status == "failed":
            failed = [e for e in state.events if e["type"] == "response.failed"]
            if failed:
                return Response(json.dumps(failed[-1]["response"]), media_type=_JSON)
        return Response(
            json.dumps({"id": state.id, "status": state.status}),
            media_type=_JSON,
        )

    return StreamingResponse(
        _stream_from_state(state, starting_after=starting_after),
        media_type="text/event-stream",
        headers=_streaming_headers(),
    )


async def cancel_response(request: Request) -> Response:
    """POST /v1/responses/{id}/cancel — cancel a queued or in-progress response."""
    api_key, err = _require_auth(request)
    if err:
        return err

    response_id = request.path_params["response_id"]
    state = _responses.get(response_id)
    if state is None or state.api_key != api_key:
        return _error(f"Response '{response_id}' not found", status=404)

    if state.status == "queued":
        to_remove = [i for i in _pending_items if i.state.id == response_id]
        for item in to_remove:
            _pending_items.remove(item)
            if item.usage_counted:
                item.usage_counted = False
                _decrement_key_usage(item.api_key)
        state.mark_failed("Cancelled by user", "cancelled")
    elif state.status == "in_progress":
        if _active_task is not None and not _active_task.done():
            _active_task.cancel()

    return Response(
        json.dumps({"id": state.id, "status": state.status}),
        media_type=_JSON,
    )


# ── Endpoints: Queue + Models + Health ────────────────────────────────────


async def get_queue(request: Request) -> Response:
    """GET /v1/queue — current queue state with positions."""
    api_key, err = _require_auth(request)
    if err:
        return err

    items: list[dict[str, object]] = []
    pos = 1
    if _active_item:
        items.append(
            {
                "position": pos,
                "response_id": _active_item.state.id,
                "status": "in_progress",
                "own": _active_item.api_key == api_key,
            }
        )
        pos += 1
    for item in list(_pending_items):
        items.append(
            {
                "position": pos,
                "response_id": item.state.id,
                "status": "queued",
                "own": item.api_key == api_key,
            }
        )
        pos += 1
    return JSONResponse({"queue": items, "total": len(items)})


async def list_models(request: Request) -> Response:
    """GET /v1/models"""
    _api_key, err = _require_auth(request)
    if err:
        return err
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "created": 0,
                    "owned_by": "lethe",
                }
            ],
        }
    )


async def health(_request: Request) -> JSONResponse:
    """GET /health — no auth required."""
    return JSONResponse({"status": "ok"})


# ── Endpoints: Reset ──────────────────────────────────────────────────────


async def reset_graph(request: Request) -> Response:
    """POST /v1/reset — clear graph for a session."""
    _api_key, err = _require_auth(request)
    if err:
        return err

    try:
        raw: object = await request.json()
    except (json.JSONDecodeError, ValueError):
        raw = {}

    try:
        req = ResetRequest.model_validate(raw if isinstance(raw, dict) else {})
    except ValidationError as exc:
        return _error(f"Request validation failed: {str(exc)[:200]}")

    if not req.session_id or not req.session_id.strip():
        return _error("session_id is required and must be non-empty", status=400)

    cancelled_count = 0
    to_remove = [i for i in _pending_items if i.session_id == req.session_id]
    for item in to_remove:
        _pending_items.remove(item)
        if item.usage_counted:
            item.usage_counted = False
            _decrement_key_usage(item.api_key)
        item.state.mark_failed("Cancelled by session reset", "cancelled")
        cancelled_count += 1

    if (
        _active_item is not None
        and _active_item.session_id == req.session_id
        and _active_task is not None
        and not _active_task.done()
    ):
        _active_task.cancel()
        cancelled_count += 1

    try:
        await asyncio.wait_for(_run_lock.acquire(), timeout=30.0)
    except TimeoutError:
        return _error("Agent is busy — retry later", status=429)
    try:
        cfg = _get_config()
        driver = connect_neo4j(cfg.neo4j)
        store = GraphStore(driver, session_id=req.session_id)
        try:
            await store.initialize()
            deleted = await store.reset_session(req.session_id)
        finally:
            await driver.close()
        return Response(
            json.dumps(
                {
                    "status": "ok",
                    "deleted_nodes": deleted,
                    "cancelled_queued": cancelled_count,
                }
            ),
            media_type=_JSON,
        )
    except Exception as exc:
        log.exception("RESET_FAIL: %s(%s)", type(exc).__name__, str(exc)[:200])
        return _error(f"Reset failed: {type(exc).__name__}", status=500)
    finally:
        _run_lock.release()


# ── Error helper ──────────────────────────────────────────────────────────


def _error(msg: str, *, status: int = 400) -> Response:
    """OpenAI-shaped error response."""
    return Response(
        json.dumps({"error": {"message": msg, "type": "invalid_request_error"}}),
        status_code=status,
        media_type=_JSON,
    )


# ── TTL cleanup ──────────────────────────────────────────────────────────


async def _cleanup_expired_responses() -> None:
    """Periodically remove completed/failed responses older than TTL."""
    while True:
        await asyncio.sleep(_CLEANUP_INTERVAL_S)
        now = time.time()
        expired = [
            rid
            for rid, state in _responses.items()
            if state.status not in ("queued", "in_progress")
            and (
                (state.completed_at is not None and (now - state.completed_at) > _RESPONSE_TTL_S)
                or (now - state.created_at) > _RESPONSE_MAX_AGE_S
            )
        ]
        for rid in expired:
            del _responses[rid]
        if expired:
            log.debug("CLEANUP: removed %d expired response(s)", len(expired))


# ── App lifecycle ────────────────────────────────────────────────────────


@contextlib.asynccontextmanager
async def _lifespan(_app: Starlette):  # noqa: ANN202
    """Start queue worker and cleanup on startup, cancel on shutdown."""
    worker_task = asyncio.create_task(_queue_worker())
    cleanup_task = asyncio.create_task(_cleanup_expired_responses())
    yield
    worker_task.cancel()
    cleanup_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await worker_task
    with contextlib.suppress(asyncio.CancelledError):
        await cleanup_task


# ── App + entry point ────────────────────────────────────────────────────

app = Starlette(
    routes=[
        Route("/v1/responses", create_response, methods=["POST"]),
        Route("/v1/responses/{response_id}", retrieve_response, methods=["GET"]),
        Route(
            "/v1/responses/{response_id}/cancel",
            cancel_response,
            methods=["POST"],
        ),
        Route("/v1/queue", get_queue, methods=["GET"]),
        Route("/v1/reset", reset_graph, methods=["POST"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
    ],
    lifespan=_lifespan,
)


def main() -> None:
    """CLI entry point."""
    log_level = os.environ.get("LETHE_LOG_LEVEL", "DEBUG").upper()
    level = getattr(logging, log_level, logging.DEBUG)
    logging.basicConfig(level=level, format="%(name)s | %(levelname)s | %(message)s")
    for noisy in (
        "neo4j",
        "httpcore",
        "httpx",
        "asyncio",
        "urllib3",
        "uvicorn.access",
        "trafilatura",
        "pypdf",
    ):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

    if not _VALID_KEYS:
        log.warning(
            "LETHE_API_KEYS is empty — auth disabled. Set LETHE_API_KEYS in .env for production."
        )

    def _cli_arg(flag: str, default: str) -> str:
        if flag in sys.argv:
            idx = sys.argv.index(flag) + 1
            if idx < len(sys.argv):
                return sys.argv[idx]
        return default

    host = _cli_arg("--host", "0.0.0.0")
    port = int(_cli_arg("--port", "8000"))
    uvicorn.run(app, host=host, port=port, log_level=log_level.lower(), access_log=False)


if __name__ == "__main__":
    main()

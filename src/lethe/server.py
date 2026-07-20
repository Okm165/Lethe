"""OpenAI-compatible chat completions API — the Lethe entry point.

``POST /v1/chat/completions`` — run a Lethe session for the last user message.
``GET  /v1/models``           — list the ``lethe`` model.
``GET  /health``              — liveness probe.

Last user message becomes the goal for :func:`lethe.main.run`.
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

MODEL_ID: Final = "lethe"
_JSON: Final = "application/json"
_AGENT_LOCK: Final = asyncio.Lock()
_LOCK_TIMEOUT_S: Final[float] = 30.0

_config_cache: Config | None = None


def _get_config() -> Config:
    """Lazy-load config on first use instead of import time.

    Allows env var changes to take effect until the first request,
    and enables test isolation without module-reload hacks.
    """
    global _config_cache  # noqa: PLW0603
    if _config_cache is None:
        _config_cache = Config.from_env()
    return _config_cache


# ── Request validation (Pydantic earns its keep here) ───────────────────


class ChatMessage(BaseModel):
    """Single message in a chat conversation."""

    model_config = ConfigDict(frozen=True)
    role: Literal["system", "user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    """Validated subset of the OpenAI chat.completions request."""

    model_config = ConfigDict(frozen=True)
    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False
    session_id: str = ""

    def goal(self) -> str | None:
        """User message content — the substantive intent for the algebra world."""
        for msg in reversed(self.messages):
            if msg.role == "user" and msg.content:
                return msg.content
        return None

    def system_instructions(self) -> str | None:
        """System message(s) — format/schema instructions for LLM world only.

        Kept separate from goal: the algebra (embeddings, SVD, convergence)
        never sees format instructions. Combined with goal only at the final
        LLM composition stage where format compliance matters.
        """
        parts: list[str] = []
        for msg in self.messages:
            if msg.role == "system" and msg.content:
                parts.append(msg.content)
        return "\n\n".join(parts) if parts else None


class ResetRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str


# ── OpenAI wire format ──────────────────────────────────────────────────


def _completion(answer: str, *, rid: str, model: str, ts: int) -> str:
    """Serialised ``chat.completion`` object."""
    return json.dumps(
        {
            "id": rid,
            "object": "chat.completion",
            "created": ts,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
    )


def _chunk(
    *,
    rid: str,
    model: str,
    ts: int,
    role: str | None = None,
    content: str | None = None,
    finish_reason: str | None = None,
) -> str:
    """Single SSE ``data:`` line for a ``chat.completion.chunk``."""
    delta: dict[str, str] = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    payload = {
        "id": rid,
        "object": "chat.completion.chunk",
        "created": ts,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def _error(msg: str, *, status: int = 400) -> Response:
    """OpenAI-shaped error response."""
    return Response(
        json.dumps({"error": {"message": msg, "type": "invalid_request_error"}}),
        status_code=status,
        media_type=_JSON,
    )


def _log_and_format_error(
    exc: BaseException, goal: str, *, log_prefix: str
) -> tuple[str, str, int]:
    """Log and format an agent execution error.

    Returns (error_message, error_type, status_code).
    Uses exception type hierarchy — no string matching on error messages.
    """
    if isinstance(exc, (OSError, httpx.HTTPError)):
        log.error(
            "%s: goal='%s' err=%s(%s)",
            log_prefix,
            goal[:80],
            type(exc).__name__,
            str(exc)[:200],
        )
        return (
            f"Upstream service unavailable: {type(exc).__name__}",
            "dependency_error",
            503,
        )
    log.exception(
        "%s: goal='%s' err=%s(%s)",
        log_prefix,
        goal[:80],
        type(exc).__name__,
        str(exc)[:200],
    )
    return (
        f"Internal error: {type(exc).__name__}: {str(exc)[:100]}",
        "internal_error",
        500,
    )


# ── Endpoints ───────────────────────────────────────────────────────────


async def chat_completions(request: Request) -> Response:
    """POST /v1/chat/completions"""
    try:
        raw: object = await request.json()
    except (json.JSONDecodeError, ValueError) as exc:
        return _error(f"Invalid JSON body: {str(exc)[:80]}")

    try:
        req = CompletionRequest.model_validate(raw)
    except ValidationError as exc:
        return _error(f"Request validation failed: {str(exc)[:200]}")

    goal = req.goal()
    if not goal:
        return _error("No user message in request")
    system_instructions = req.system_instructions() or ""

    rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    ts = int(time.time())

    if req.stream:
        return StreamingResponse(
            _sse_stream(
                goal,
                rid=rid,
                model=req.model,
                ts=ts,
                system_instructions=system_instructions,
                session_id=req.session_id,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        await asyncio.wait_for(_AGENT_LOCK.acquire(), timeout=_LOCK_TIMEOUT_S)
    except TimeoutError:
        return _error("Agent is busy — retry later", status=429)
    try:
        answer = await run(
            goal,
            _get_config(),
            system_instructions=system_instructions,
            session_id=req.session_id,
        )
    except Exception as exc:
        msg, _, status = _log_and_format_error(exc, goal, log_prefix="AGENT_FAIL")
        return _error(msg, status=status)
    finally:
        _AGENT_LOCK.release()

    return Response(_completion(answer, rid=rid, model=req.model, ts=ts), media_type=_JSON)


def _progress_line(detail: str) -> str:
    """SSE line carrying a progress event (not content)."""
    return f"data: {json.dumps({'progress': {'detail': detail}})}\n\n"


async def _sse_stream(
    goal: str,
    *,
    rid: str,
    model: str,
    ts: int,
    system_instructions: str = "",
    session_id: str = "",
) -> AsyncGenerator[str, None]:
    """SSE: role -> progress* -> content -> stop -> [DONE].

    Progress events are emitted as ``{"progress": {"detail": "..."}}``
    between the role chunk and the content chunk, providing genuine
    real-time visibility into the research loop.
    """
    try:
        await asyncio.wait_for(_AGENT_LOCK.acquire(), timeout=_LOCK_TIMEOUT_S)
    except TimeoutError:
        err = {"error": {"message": "Agent is busy — retry later", "type": "rate_limit"}}
        yield f"data: {json.dumps(err)}\n\n"
        return
    run_task: asyncio.Task[str] | None = None
    try:
        yield _chunk(rid=rid, model=model, ts=ts, role="assistant")

        progress_q: asyncio.Queue[str] = asyncio.Queue()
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
                yield _progress_line(detail)
            except TimeoutError:
                pass

        while not progress_q.empty():
            yield _progress_line(progress_q.get_nowait())

        try:
            answer = run_task.result()
        except Exception as exc:
            msg, err_type, _ = _log_and_format_error(exc, goal, log_prefix="AGENT_STREAM_FAIL")
            yield f"data: {json.dumps({'error': {'message': msg, 'type': err_type}})}\n\n"
            return

        yield _chunk(rid=rid, model=model, ts=ts, content=answer)
        yield _chunk(rid=rid, model=model, ts=ts, finish_reason="stop")
        yield "data: [DONE]\n\n"
    finally:
        if run_task is not None and not run_task.done():
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await run_task
        _AGENT_LOCK.release()


async def list_models(_request: Request) -> JSONResponse:
    """GET /v1/models"""
    return JSONResponse(
        {
            "object": "list",
            "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "lethe"}],
        }
    )


async def health(_request: Request) -> JSONResponse:
    """GET /health"""
    return JSONResponse({"status": "ok"})


async def reset_graph(request: Request) -> Response:
    """POST /v1/reset — clear graph for a session (or all)."""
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

    try:
        await asyncio.wait_for(_AGENT_LOCK.acquire(), timeout=_LOCK_TIMEOUT_S)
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
            json.dumps({"status": "ok", "deleted_nodes": deleted}),
            media_type=_JSON,
        )
    except Exception as exc:
        log.exception("RESET_FAIL: %s(%s)", type(exc).__name__, str(exc)[:200])
        return _error(f"Reset failed: {type(exc).__name__}", status=500)
    finally:
        _AGENT_LOCK.release()


# ── App + entry point ───────────────────────────────────────────────────

app = Starlette(
    routes=[
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/reset", reset_graph, methods=["POST"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
    ]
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

"""OpenAI-compatible chat completions API — the Lethe entry point.

``POST /v1/chat/completions`` — run a Lethe session for the last user message.
``GET  /v1/models``           — list the ``lethe`` model.
``GET  /health``              — liveness probe.

Last user message becomes the goal for :func:`lethe.main.run`.
Start with ``lethe`` or ``python -m lethe.server``.
"""

from __future__ import annotations

import asyncio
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
from lethe.main import run

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.requests import Request

log = logging.getLogger(__name__)

MODEL_ID: Final = "lethe"
_JSON: Final = "application/json"
_CONFIG: Final = Config.from_env()
_AGENT_LOCK: Final = asyncio.Lock()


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


def _log_and_format_error(exc: BaseException, goal: str, *, stream: bool) -> tuple[str, str, int]:
    """Log and format an agent execution error.

    Returns (error_message, error_type, status_code).
    Uses exception type hierarchy — no string matching on error messages.
    """
    prefix = "AGENT_STREAM_FAIL" if stream else "AGENT_FAIL"
    if isinstance(exc, (OSError, httpx.HTTPError)):
        log.error(
            "%s: goal='%s' err=%s(%s)",
            prefix,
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
        prefix,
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
                goal, rid=rid, model=req.model, ts=ts, system_instructions=system_instructions
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if _AGENT_LOCK.locked():
        return _error("Agent is busy — retry later", status=429)
    async with _AGENT_LOCK:
        try:
            answer = await run(goal, _CONFIG, system_instructions=system_instructions)
        except Exception as exc:
            msg, _, status = _log_and_format_error(exc, goal, stream=False)
            return _error(msg, status=status)

    return Response(_completion(answer, rid=rid, model=req.model, ts=ts), media_type=_JSON)


async def _sse_stream(
    goal: str,
    *,
    rid: str,
    model: str,
    ts: int,
    system_instructions: str = "",
) -> AsyncGenerator[str, None]:
    """SSE: role -> content -> stop -> [DONE]."""
    if _AGENT_LOCK.locked():
        yield f"data: {json.dumps({'error': 'Agent is busy'})}\n\n"
        return
    async with _AGENT_LOCK:
        yield _chunk(rid=rid, model=model, ts=ts, role="assistant")
        try:
            answer = await run(goal, _CONFIG, system_instructions=system_instructions)
        except Exception as exc:
            msg, err_type, _ = _log_and_format_error(exc, goal, stream=True)
            yield f"data: {json.dumps({'error': {'message': msg, 'type': err_type}})}\n\n"
            return

    yield _chunk(rid=rid, model=model, ts=ts, content=answer)
    yield _chunk(rid=rid, model=model, ts=ts, finish_reason="stop")
    yield "data: [DONE]\n\n"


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


# ── App + entry point ───────────────────────────────────────────────────

app = Starlette(
    routes=[
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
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
    host = sys.argv[sys.argv.index("--host") + 1] if "--host" in sys.argv else "0.0.0.0"
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
    uvicorn.run(app, host=host, port=port, log_level=log_level.lower(), access_log=False)


if __name__ == "__main__":
    main()

"""Session-scoped progress emission via contextvars.

Any code in the call stack can emit genuine progress events without
threading a queue parameter through every function signature.

Usage in ``main.run()``:

    _progress_var.set(queue)
    ...
    # anywhere downstream:
    from lethe.progress import emit
    emit("Searching for primary sources")
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncio

_progress_var: ContextVar[asyncio.Queue[str] | None] = ContextVar("_progress_var", default=None)


def set_queue(q: asyncio.Queue[str] | None) -> None:
    """Bind a progress queue for the current async context."""
    _progress_var.set(q)


def emit(detail: str) -> None:
    """Emit a progress event if a queue is bound."""
    q = _progress_var.get()
    if q is not None:
        q.put_nowait(detail)

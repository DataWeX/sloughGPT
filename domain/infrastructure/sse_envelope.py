"""sse_envelope — SSE frame grammar for streaming responses.

Public API:
    StreamPhase, StreamStatus, SSEEnvelope, sse_event, sse_error, sse_complete, sse_token

Owned by the infrastructure layer that emits the frames (the training and task
queues); ``apps/api`` projects it to HTTP. Moved here from ``domain/api`` so the
producer owns the wire contract (card 20261101_045925).
"""

from __future__ import annotations

from domain.infrastructure._internal.sse_envelope import (
    SSEEnvelope,
    StreamPhase,
    StreamStatus,
    sse_complete,
    sse_error,
    sse_event,
    sse_token,
)

__all__ = [
    "SSEEnvelope",
    "StreamPhase",
    "StreamStatus",
    "sse_event",
    "sse_error",
    "sse_complete",
    "sse_token",
]

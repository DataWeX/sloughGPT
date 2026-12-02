"""
Thread-safe ring buffer for dashboard events.

Captures punchy one-liner summaries from tagged log records and stores
them for the /dashboard/stream SSE endpoint and CLI monitor.

Since card ``20261115_133512`` the buffer is also the **durable action log**:
every record is appended to a JSONL file and the last ``maxlen`` entries are
replayed on boot, so "what happened while I was away?" survives a restart.
The file is bounded (rotation at ``max_bytes``, one previous file kept), the
buffer holds the only writer lock, and every disk write is best-effort — a
failed append never costs an event the live feed already accepted.

Usage::

    from .event_buffer import get_event_buffer
    buf = get_event_buffer()
    buf.record("TRAIN", "Train step 310/500 — loss 2.341")
    events = buf.recent(20)
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

logger = logging.getLogger("slo.event_buffer")

# 50 was a live-feed tail, not a history: a user asking "what failed an hour
# ago?" saw nothing. 500 one-liners (~100 KB) is cheap to hold and to replay.
DEFAULT_MAXLEN = 500
# ~2 MB of JSONL is roughly 10x the in-memory window, so the file always
# covers more than one restart's worth of history.
DEFAULT_MAX_BYTES = 2_000_000


@dataclass(frozen=True)
class DashboardEvent:
    """A single punchy event for the dashboard."""

    ts: float
    category: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def default_log_path() -> Path:
    """Where the durable action log lives (``data/logs/action-events.jsonl``)."""
    from domain.shared import find_repo_root

    return find_repo_root(Path(__file__).resolve()) / "data" / "logs" / "action-events.jsonl"


class EventBuffer:
    """Thread-safe ring buffer of dashboard events, optionally durable.

    Stores the last ``maxlen`` events. Each event is a timestamped
    one-liner with a category tag (MODEL, TRAIN, INFERENCE, SYSTEM, ERROR).
    With ``path`` set, each event is also appended to that JSONL file and
    the newest ``maxlen`` lines are replayed on construction.
    """

    def __init__(
        self,
        maxlen: int = DEFAULT_MAXLEN,
        path: Path | str | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ):
        self._events: deque[DashboardEvent] = deque(maxlen=maxlen)
        self._lock = Lock()
        self._path = Path(path) if path is not None else None
        self._max_bytes = max_bytes
        self._written = 0
        if self._path is not None:
            self._replay()

    # ── persistence ────────────────────────────────────────────────

    @property
    def _previous_path(self) -> Path | None:
        if self._path is None:
            return None
        return self._path.with_name(self._path.name + ".1")

    def _replay(self) -> None:
        """Load the newest ``maxlen`` events from the log (previous file first)."""
        assert self._path is not None
        depth = self._events.maxlen or 0
        for path in (self._previous_path, self._path):
            if path is None or depth <= 0:
                continue
            try:
                if not path.exists():
                    continue
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    lines = deque(fh, maxlen=depth)
            except OSError as exc:  # unreadable log: start empty, never crash boot
                logger.debug("action log replay skipped (%s): %s", path, exc)
                continue
            for line in lines:
                event = self._parse(line)
                if event is not None:
                    self._events.append(event)
        try:
            if self._path.exists():
                self._written = self._path.stat().st_size
        except OSError:
            self._written = 0

    @staticmethod
    def _parse(line: str) -> DashboardEvent | None:
        line = line.strip()
        if not line:
            return None
        try:
            raw = json.loads(line)
            return DashboardEvent(
                ts=float(raw["ts"]),
                category=str(raw["category"]),
                message=str(raw["message"]),
            )
        except (ValueError, KeyError, TypeError):
            # A torn line (killed mid-append) must not poison the replay.
            return None

    def _append(self, event: DashboardEvent) -> None:
        """Best-effort JSONL append; never raises into the caller."""
        if self._path is None:
            return
        line = json.dumps(event.to_dict(), separators=(",", ":")) + "\n"
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            self._written += len(line)
            if self._written >= self._max_bytes:
                self._rotate()
        except OSError as exc:
            logger.debug("action log append failed (%s): %s", self._path, exc)

    def _rotate(self) -> None:
        """Keep the log bounded: current file becomes ``.1`` (old ``.1`` is lost)."""
        assert self._path is not None and self._previous_path is not None
        try:
            self._path.replace(self._previous_path)
            self._written = 0
        except OSError as exc:
            logger.debug("action log rotation failed (%s): %s", self._path, exc)

    # ── public surface ─────────────────────────────────────────────

    def record(self, category: str, message: str, ts: float | None = None) -> None:
        """Append an event to the buffer (and to the log, when durable)."""
        event = DashboardEvent(
            ts=ts or time.time(),
            category=category,
            message=message,
        )
        with self._lock:
            self._events.append(event)
            self._append(event)

    def recent(self, n: int = 20) -> list[dict]:
        """Return the last N events as dicts (newest first)."""
        with self._lock:
            items = list(self._events)[-n:]
        return [e.to_dict() for e in reversed(items)]

    def clear(self) -> None:
        """Flush all events, including the durable log."""
        with self._lock:
            self._events.clear()
            self._written = 0
            for path in (self._path, self._previous_path):
                if path is None:
                    continue
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug("action log clear failed (%s): %s", path, exc)


_buffer: EventBuffer | None = None
_buffer_lock = Lock()


def get_event_buffer() -> EventBuffer:
    """Get (or create) the singleton EventBuffer — durable by default."""
    global _buffer
    if _buffer is None:
        with _buffer_lock:
            if _buffer is None:
                _buffer = EventBuffer(path=default_log_path())
    return _buffer

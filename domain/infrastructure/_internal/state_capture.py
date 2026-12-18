"""
State capture — central stack state snapshot infra.

Captures a point-in-time snapshot of the whole stack (model, inference,
training, health, system) and records snapshots over time in a ring buffer.
Read-only by construction: it observes and records; it never mutates the
stack it observes.

Usage::

    capture = get_state_capture()
    snapshot = capture.capture()          # one-off StackState
    capture.record()                      # capture + append to ring buffer
    snapshots = capture.snapshots(limit=20)

Surfaces captured:

    model      ServerState AtomicRefs (model, provider, tokenizer, …)
    inference  ServerState metrics (counts, tokens/s, latency, uptime)
    health     ServerState.get_health_score() composite diagnostic flow
    training   TrainingState (running flag + config)
    system     Mole system-probe findings (thermal, load, uptime)

Self-training consumes recorded snapshots via the same capture object;
this module owns nothing about training itself.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from domain.core._internal.mole import MoleReport, run_mole
from domain.infrastructure._internal.server_state import get_server_state
from domain.training._internal.state import TrainingState, get_state as get_training_state

logger = logging.getLogger("slo.infrastructure.state_capture")

_MAX_SNAPSHOTS = 50


@dataclass(frozen=True)
class StackState:
    """Immutable point-in-time snapshot of every stack surface."""

    ts: float  # epoch seconds when captured
    model: dict[str, Any]
    inference: dict[str, Any]
    health: dict[str, Any]
    training: dict[str, Any]
    system: dict[str, Any]


def _capture_model(server_state) -> dict[str, Any]:
    """Capture the model surface from ServerState AtomicRefs."""
    model = server_state.model.get()
    provider = server_state.provider.get()
    tokenizer = server_state.tokenizer.get()
    checkpoint = server_state.checkpoint.get()
    soul_engine = server_state.soul_engine.get()
    current_soul = server_state.current_soul.get()
    gen_config = server_state.gen_config.get()
    return {
        "loaded": model is not None,
        "model_type": getattr(model, "name_or_path", None)
        or str(server_state.model_type.get() or ""),
        "provider": getattr(provider, "_device", None)
        or str(getattr(provider, "name", "") or ""),
        "tokenizer": tokenizer is not None,
        "checkpoint": checkpoint,
        "soul_engine": soul_engine is not None,
        "current_soul": current_soul,
        "gen_config": gen_config is not None,
        "torch_available": bool(server_state.torch_available),
        "training_active": bool(server_state.training_active),
    }


def _capture_inference(server_state) -> dict[str, Any]:
    """Capture the inference surface from ServerState metrics."""
    return {
        "inference_count": server_state.inference_count,
        "total_tokens": server_state.total_tokens,
        "tokens_per_second": server_state.get_tokens_per_second(),
        "avg_latency_ms": server_state.get_avg_latency(),
        "request_count": server_state.request_count,
        "error_count": server_state.error_count,
        "uptime_seconds": round(server_state.uptime_seconds, 1),
        "model_events": server_state.get_model_events(limit=10),
        "memory_pressure": server_state.get_memory_pressure_stats(),
    }


def _capture_health(server_state) -> dict[str, Any]:
    """Capture the health surface via the composite diagnostic flow."""
    try:
        return server_state.get_health_score()
    except Exception as exc:  # health flow must never take capture down
        logger.debug("Health score unavailable during capture: %s", exc)
        return {
            "score": 0,
            "status": "unknown",
            "summary": f"health score unavailable: {exc}",
            "diagnoses": [],
        }


def _capture_training(training_state: TrainingState) -> dict[str, Any]:
    """Capture the training surface from TrainingState."""
    config = getattr(training_state, "config", None) or {}
    return {
        "running": bool(getattr(training_state, "running", False)),
        "config": dict(config),
        "complete_enqueued": bool(getattr(training_state, "complete_enqueued", False)),
    }


def _capture_system(report: MoleReport | None) -> dict[str, Any]:
    """Capture the system surface from Mole system-probe findings."""
    findings: list[dict[str, Any]] = []
    if report is not None:
        for finding in report.findings:
            if finding.source == "system" or finding.component == "system":
                findings.append(
                    {
                        "check": finding.check,
                        "severity": str(finding.severity),
                        "score": finding.score,
                        "message": finding.message,
                        "detail": finding.detail,
                    }
                )
    return {"findings": findings, "findings_count": len(findings)}


class StateCapture:
    """Central stack state capture with a ring buffer of recorded snapshots.

    Capture is synchronous and side-effect-free: it only reads AtomicRefs,
    metrics, and the Mole report. Recording appends a snapshot to the ring
    buffer; older snapshots beyond ``_MAX_SNAPSHOTS`` are evicted.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshots: deque[StackState] = deque(maxlen=_MAX_SNAPSHOTS)

    def capture(self, report: MoleReport | None = None) -> StackState:
        """Capture one StackState snapshot across every stack surface.

        Args:
            report: optional pre-run Mole report (avoids a second sweep).
        """
        if report is None:
            try:
                report = run_mole(run_sweep=False, write=False)
            except Exception as exc:  # Mole must never take capture down
                logger.debug("Mole unavailable during capture: %s", exc)
                report = None

        try:
            server_state = get_server_state()
        except Exception as exc:
            logger.debug("ServerState unavailable during capture: %s", exc)
            server_state = None

        training_state = get_training_state()

        model = _capture_model(server_state) if server_state is not None else {}
        inference = (
            _capture_inference(server_state) if server_state is not None else {}
        )
        health = _capture_health(server_state) if server_state is not None else {}
        training = _capture_training(training_state)
        system = _capture_system(report)

        return StackState(
            ts=time.time(),
            model=model,
            inference=inference,
            health=health,
            training=training,
            system=system,
        )

    def record(self, report: MoleReport | None = None) -> StackState:
        """Capture one snapshot and append it to the ring buffer.

        Returns the captured :class:`StackState`.
        """
        snapshot = self.capture(report=report)
        with self._lock:
            self._snapshots.append(snapshot)
        return snapshot

    def snapshots(self, limit: int | None = None) -> list[StackState]:
        """Return recorded snapshots (oldest first), optionally capped."""
        with self._lock:
            items = list(self._snapshots)
        if limit is not None:
            items = items[-limit:]
        return items

    def latest(self) -> StackState | None:
        """Return the most recent recorded snapshot, or None if never recorded."""
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def clear(self) -> None:
        """Clear recorded snapshots (for testing)."""
        with self._lock:
            self._snapshots.clear()


_state_capture: StateCapture | None = None
_state_capture_lock = threading.Lock()


def get_state_capture() -> StateCapture:
    """Get (or create) the singleton StateCapture."""
    global _state_capture
    if _state_capture is None:
        with _state_capture_lock:
            if _state_capture is None:
                _state_capture = StateCapture()
    return _state_capture


def reset_state_capture() -> None:
    """Reset the singleton (for testing)."""
    global _state_capture
    with _state_capture_lock:
        _state_capture = None

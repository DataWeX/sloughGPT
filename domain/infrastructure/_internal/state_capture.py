"""
State capture — one unified State object for the whole stack.

Captures a point-in-time snapshot of every state surface — server,
training, turbo, metacognitive, soul, shell, KV cache, qualia, config,
entity repositories, sequence, and system — into a single immutable
:class:`State` dataclass. Records snapshots over time in a ring buffer.

Read-only by construction: it observes and records; it never mutates the
stack it observes. Every capture surface degrades gracefully — if any one
surface is unavailable, capture continues with an empty dict for that
surface.

Usage::

    capture = get_state_capture()
    state = capture.capture()          # one-off State
    capture.record()                   # capture + append to ring buffer
    states = capture.snapshots(limit=20)
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from domain.core._internal.mole import MoleReport, run_mole
from domain.infrastructure._internal.config import get_config
from domain.infrastructure._internal.entity_repositories import KnowledgeRepository
from domain.infrastructure._internal.server_state import get_server_state
from domain.soul._internal.persistence import QuantumStateStore
from domain.training._internal.sequence import TrainingSequenceState
from domain.training._internal.state import get_state as get_training_state
from domain.training._internal.state import (
    get_turbo_state,
)

logger = logging.getLogger("slo.infrastructure.state_capture")

_MAX_SNAPSHOTS = 50


@dataclass(frozen=True)
class State:
    """One unified snapshot of every state surface in the stack."""

    ts: float  # epoch seconds when captured
    server: dict[str, Any]
    training: dict[str, Any]
    turbo: dict[str, Any]
    metacognitive: dict[str, Any]
    soul: dict[str, Any]
    shell: dict[str, Any]
    kv_cache: dict[str, Any]
    qualia: dict[str, Any]
    config: dict[str, Any]
    entity_repos: dict[str, Any]
    sequence: dict[str, Any]
    system: dict[str, Any]


def _capture_server() -> dict[str, Any]:
    """Capture ServerState: model, inference, health, training-active."""
    try:
        ss = get_server_state()
    except Exception as exc:
        logger.debug("ServerState unavailable during capture: %s", exc)
        return {}

    try:
        model = ss.model.get()
        provider = ss.provider.get()
        tokenizer = ss.tokenizer.get()
        checkpoint = ss.checkpoint.get()
        soul_engine = ss.soul_engine.get()
        current_soul = ss.current_soul.get()
        gen_config = ss.gen_config.get()
    except Exception:
        return {}

    health: dict[str, Any] = {}
    try:
        health = ss.get_health_score()
    except Exception as exc:
        logger.debug("Health score unavailable during capture: %s", exc)
        health = {"score": 0, "status": "unknown", "diagnoses": []}

    return {
        "model": {
            "loaded": model is not None,
            "model_type": getattr(model, "name_or_path", None) or str(ss.model_type.get() or ""),
            "provider": getattr(provider, "_device", None)
            or str(getattr(provider, "name", "") or ""),
            "tokenizer": tokenizer is not None,
            "checkpoint": checkpoint,
            "soul_engine": soul_engine is not None,
            "current_soul": current_soul,
            "gen_config": gen_config is not None,
            "torch_available": bool(ss.torch_available),
            "training_active": bool(ss.training_active),
        },
        "inference": {
            "inference_count": ss.inference_count,
            "total_tokens": ss.total_tokens,
            "tokens_per_second": ss.get_tokens_per_second(),
            "avg_latency_ms": ss.get_avg_latency(),
            "request_count": ss.request_count,
            "error_count": ss.error_count,
            "uptime_seconds": round(ss.uptime_seconds, 1),
            "model_events": ss.get_model_events(limit=10),
            "memory_pressure": ss.get_memory_pressure_stats(),
        },
        "health": health,
    }


def _capture_training() -> dict[str, Any]:
    """Capture TrainingState: running flag + config."""
    try:
        ts = get_training_state()
    except Exception as exc:
        logger.debug("TrainingState unavailable during capture: %s", exc)
        return {}
    config = getattr(ts, "config", None) or {}
    return {
        "running": bool(getattr(ts, "running", False)),
        "config": dict(config),
        "complete_enqueued": bool(getattr(ts, "complete_enqueued", False)),
    }


def _capture_turbo() -> dict[str, Any]:
    """Capture turbo training state dict."""
    try:
        return dict(get_turbo_state())
    except Exception as exc:
        logger.debug("Turbo state unavailable during capture: %s", exc)
        return {}


def _capture_metacognitive() -> dict[str, Any]:
    """Capture metacognitive cognitive state (synchronously).

    The monitor exposes ``current_cognitive_state`` as a plain attribute, so
    it is read directly — the async ``get_cognitive_state_snapshot`` wrapper
    is deliberately NOT awaited (``capture()`` is sync, no event loop). A
    fresh monitor yields its default snapshot; capture degrades to {} on any
    failure rather than dropping the surface.
    """
    try:
        from domain.core._internal.metacognition import MetacognitiveMonitor

        monitor = MetacognitiveMonitor()
        state = getattr(monitor, "current_cognitive_state", None)
        if state is None:
            return {}
        return {
            "attention_level": getattr(state, "attention_level", None),
            "cognitive_load": getattr(state, "cognitive_load", None),
            "working_memory_usage": getattr(state, "working_memory_usage", None),
            "processing_speed": getattr(state, "processing_speed", None),
            "error_rate": getattr(state, "error_rate", None),
            "confidence_average": getattr(state, "confidence_average", None),
            "timestamp": getattr(state, "timestamp", None),
            "monitoring_level": str(getattr(monitor, "monitoring_level", "unknown")),
            "is_monitoring": bool(getattr(monitor, "is_monitoring", False)),
        }
    except Exception as exc:
        logger.debug("Metacognitive snapshot unavailable during capture: %s", exc)
        return {}


def _capture_soul() -> dict[str, Any]:
    """Capture quantum/soul engine persistent state."""
    try:
        store = QuantumStateStore()
        doc = store.load()
        if isinstance(doc, dict):
            return dict(doc)
    except Exception as exc:
        logger.debug("Soul/quantum state unavailable during capture: %s", exc)
    return {}


def _capture_shell() -> dict[str, Any]:
    """Capture shell state: history, aliases, env, last session."""
    try:
        from domain.shell._internal.state import ShellState

        sh = ShellState()
        return {
            "history": list(sh.history),
            "aliases": dict(sh.aliases),
            "env": dict(sh.env),
            "last_session": sh.last_session,
            "first_run": bool(sh.first_run),
        }
    except Exception as exc:
        logger.debug("Shell state unavailable during capture: %s", exc)
    return {}


def _capture_kv_cache() -> dict[str, Any]:
    """Capture KV cache state summary (per-layer paged storage)."""
    try:
        from domain.infrastructure._internal.kv_cache.kv_state import KVState

        kv = KVState(n_layers=1, max_sessions=1, ttl=0.0)
        return {
            "n_layers": kv._n_layers,
            "max_sessions": kv._max_sessions,
            "ttl": kv._ttl,
            "session_count": len(kv._sessions),
        }
    except Exception as exc:
        logger.debug("KV cache state unavailable during capture: %s", exc)
    return {}


def _capture_qualia() -> dict[str, Any]:
    """Capture current qualia state (valence, arousal, dominance, …)."""
    try:
        from domain.cognition._internal.consciousness.qualia import QualiaEngine

        engine = QualiaEngine()
        q = engine.current
        if hasattr(q, "to_dict"):
            return q.to_dict()
        return {
            "valence": getattr(q, "valence", 0.0),
            "arousal": getattr(q, "arousal", 0.0),
            "dominance": getattr(q, "dominance", 0.0),
            "novelty": getattr(q, "novelty", 0.0),
            "coherence": getattr(q, "coherence", 0.0),
            "beauty": getattr(q, "beauty", 0.0),
        }
    except Exception as exc:
        logger.debug("Qualia state unavailable during capture: %s", exc)
    return {}


def _capture_config() -> dict[str, Any]:
    """Capture AppConfig dump."""
    try:
        cfg = get_config()
        return cfg.model_dump() if hasattr(cfg, "model_dump") else dict(cfg)
    except Exception as exc:
        logger.debug("AppConfig unavailable during capture: %s", exc)
    return {}


def _capture_entity_repos() -> dict[str, Any]:
    """Capture knowledge repository + feed state summary."""
    try:
        repo = KnowledgeRepository(data_dir="data/knowledge")
        facts = repo.list_facts()
        feeds = dict(repo._feeds) if hasattr(repo, "_feeds") else {}
        return {
            "fact_count": len(facts),
            "topics": sorted({f.topic for f in facts if f.topic}),
            "feed_count": len(feeds),
        }
    except Exception as exc:
        logger.debug("Entity repositories unavailable during capture: %s", exc)
    return {}


def _capture_sequence() -> dict[str, Any]:
    """Capture training sequence state."""
    try:
        seq = TrainingSequenceState()
        return {
            "current_phase": str(seq.current_phase),
            "phase_results": len(seq.phase_results),
            "is_running": bool(seq.is_running),
            "started_at": seq.started_at,
            "completed_at": seq.completed_at,
            "error": seq.error,
            "early_stop_reason": seq.early_stop_reason,
        }
    except Exception as exc:
        logger.debug("Training sequence state unavailable during capture: %s", exc)
    return {}


def _capture_system(report: MoleReport | None) -> dict[str, Any]:
    """Capture Mole system-probe findings (thermal, load, uptime)."""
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
    """Central stack state capture with a ring buffer of recorded State snapshots.

    Capture is synchronous and side-effect-free: it only reads state sources.
    Recording appends a snapshot to the ring buffer; older snapshots beyond
    ``_MAX_SNAPSHOTS`` are evicted.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshots: deque[State] = deque(maxlen=_MAX_SNAPSHOTS)

    def capture(self, report: MoleReport | None = None, *, run_mole_sweep: bool = True) -> State:
        """Capture one State snapshot across every stack surface.

        Args:
            report: optional pre-run Mole report (avoids a second sweep).
            run_mole_sweep: when no report is given, run the Mole probe sweep.
                Set False for read-only app surfaces (e.g. /health) so a
                health check never triggers a network probe sweep.
        """
        if report is None and run_mole_sweep:
            try:
                # Call the module-level run_mole function (not a shadowed
                # same-named bool param) so the sweep actually runs when this
                # is the default; a failure degrades to report=None (below).
                report = run_mole(run_sweep=False, write=False)
            except Exception as exc:  # Mole must never take capture down
                logger.debug("Mole unavailable during capture: %s", exc)
                report = None
        elif report is None and not run_mole_sweep:
            report = MoleReport()

        return State(
            ts=time.time(),
            server=_capture_server(),
            training=_capture_training(),
            turbo=_capture_turbo(),
            metacognitive=_capture_metacognitive(),
            soul=_capture_soul(),
            shell=_capture_shell(),
            kv_cache=_capture_kv_cache(),
            qualia=_capture_qualia(),
            config=_capture_config(),
            entity_repos=_capture_entity_repos(),
            sequence=_capture_sequence(),
            system=_capture_system(report),
        )

    def record(self, report: MoleReport | None = None, *, run_mole_sweep: bool = True) -> State:
        """Capture one snapshot and append it to the ring buffer.

        ``run_mole_sweep`` defaults True (run the sweep when no report is
        given); pass False for read-only capture that must not probe the
        network. See :meth:`capture`.

        Returns the captured :class:`State`.
        """
        snapshot = self.capture(report=report, run_mole_sweep=run_mole_sweep)
        with self._lock:
            self._snapshots.append(snapshot)
        return snapshot

    def snapshots(self, limit: int | None = None) -> list[State]:
        """Return recorded snapshots (oldest first), optionally capped."""
        with self._lock:
            items = list(self._snapshots)
        if limit is not None:
            items = items[-limit:]
        return items

    def latest(self) -> State | None:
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

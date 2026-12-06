"""
Health flow — composable diagnostic pipeline.

Each check is a function that takes a snapshot and returns a Diagnosis.
Checks run in order; the first critical/summary check wins.

Design:
  - Each check owns ONE concern (errors, latency, throughput, model, uptime)
  - Each check returns a severity + human-readable sentence
  - The flow aggregates into overall score, status, and a single summary line
  - No hardcoded thresholds scattered across files — all in one place
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Severity(StrEnum):
    OK = "ok"
    INFO = "info"
    WARN = "warn"
    CRITICAL = "critical"


@dataclass
class Diagnosis:
    """Result of a single health check."""

    check: str
    severity: Severity
    score: float  # 0-100
    message: str  # human-readable, no jargon
    detail: str = ""


@dataclass
class HealthFlowResult:
    """Aggregated result of the full diagnostic flow."""

    score: int
    status: str  # healthy / degraded / unhealthy
    summary: str  # one-liner for toast / status bar
    diagnoses: list[Diagnosis] = field(default_factory=list)
    model_loaded: bool = False
    model_type: str = ""


def _check_errors(req_count: int, err_count: int) -> Diagnosis:
    """Check error rate and produce a human diagnosis."""
    if req_count == 0:
        return Diagnosis("errors", Severity.OK, 100, "No requests yet — all clear.")

    err_rate = err_count / req_count
    score = max(0.0, 1.0 - err_rate / 0.05) * 100

    if err_rate == 0:
        msg = f"All {req_count} requests OK."
    elif err_rate < 0.01:
        msg = f"{err_count}/{req_count} errors — rare."
    elif err_rate < 0.05:
        msg = f"{err_count}/{req_count} errors — degrading."
    else:
        msg = f"{err_count}/{req_count} errors — failing."

    severity = Severity.OK if score >= 80 else Severity.WARN if score >= 50 else Severity.CRITICAL
    return Diagnosis("errors", severity, score, msg)


def _check_latency(avg_ms: float) -> Diagnosis:
    """Check average response latency."""
    if avg_ms == 0:
        return Diagnosis("latency", Severity.OK, 100, "No requests measured yet.")

    score = max(0.0, 1.0 - (avg_ms - 200) / 1800) * 100

    if avg_ms < 300:
        msg = f"Snappy — {avg_ms:.0f}ms avg."
    elif avg_ms < 800:
        msg = f"Fine — {avg_ms:.0f}ms avg."
    elif avg_ms < 1500:
        msg = f"Slow — {avg_ms:.0f}ms avg."
    else:
        msg = f"Very slow — {avg_ms:.0f}ms avg."

    severity = Severity.OK if score >= 80 else Severity.WARN if score >= 50 else Severity.CRITICAL
    return Diagnosis("latency", severity, score, msg)


# Minimum sample for a throughput verdict: server_state's sliding window
# holds the LAST 10 inferences, so a full window is the smallest honest
# basis for a red badge. A partial window earned a CRITICAL "Very slow"
# verdict from 6 lifetime inferences (card 20261119_091258 Phase 1).
_THROUGHPUT_SAMPLE_FLOOR = 10


#: Generation-speed bands in tok/s: ``(fast, ok, slow)`` thresholds, by the
#: engine's own declared device class. A CPU-only engine on this model family
#: tops out around 10-15 tok/s, so one GPU-calibrated table read a healthy
#: CPU deployment as "critical" (11 tok/s → score 12) while its own message
#: said "OK". The bands feed both the label and the score, so the two cannot
#: disagree again.
_THROUGHPUT_BANDS: dict[str, tuple[float, float, float]] = {
    "cpu": (15.0, 8.0, 3.0),
    "gpu": (30.0, 10.0, 5.0),
}


def _throughput_bands(device: str) -> tuple[float, float, float]:
    """The engine class's ``(fast, ok, slow)`` thresholds in tok/s.

    Unknown/absent device keeps the GPU-calibrated table — the conservative
    reading when the engine cannot say what it is.
    """
    return _THROUGHPUT_BANDS["cpu"] if "cpu" in device.lower() else _THROUGHPUT_BANDS["gpu"]


def _check_throughput(
    tokens_per_sec: float, inference_count: int = 0, device: str = ""
) -> Diagnosis:
    """Check generation speed.

    ``inference_count`` 0 means "unknown" (caller didn't supply) and keeps
    the band logic as before; a known partial sample below the full window
    reports Warming up (INFO) instead of a red verdict. ``device`` selects
    the band table and is named in every message so the verdict is
    self-explaining (CPU-only engine by design, card 20261119_124725).
    """
    if tokens_per_sec == 0:
        return Diagnosis("throughput", Severity.INFO, 50, "No generation data yet.")

    if 0 < inference_count < _THROUGHPUT_SAMPLE_FLOOR:
        return Diagnosis(
            "throughput",
            Severity.INFO,
            50,
            f"Warming up — {tokens_per_sec:.0f} tok/s over {inference_count} generations.",
        )

    fast, ok, slow = _throughput_bands(device)
    if tokens_per_sec >= fast:
        label, severity, score = "Fast", Severity.OK, 100
    elif tokens_per_sec >= ok:
        label, severity, score = "OK", Severity.OK, 85
    elif tokens_per_sec >= slow:
        label, severity, score = "Slow", Severity.WARN, 55
    else:
        label, severity, score = "Very slow", Severity.CRITICAL, 20

    engine = f" ({device} inference)" if device else ""
    return Diagnosis(
        "throughput", severity, score, f"{label} — {tokens_per_sec:.0f} tok/s{engine}."
    )


def _check_model(model_loaded: bool, model_type: str) -> Diagnosis:
    """Check if a model is loaded and ready."""
    if model_loaded and model_type:
        return Diagnosis("model", Severity.OK, 100, f"{model_type} loaded.")
    elif model_loaded:
        return Diagnosis("model", Severity.OK, 100, "Model loaded.")
    else:
        return Diagnosis("model", Severity.WARN, 40, "No model loaded.")


def _check_uptime(uptime_seconds: float) -> Diagnosis:
    """Check server stability (uptime as proxy)."""
    if uptime_seconds > 3600:
        msg = f"Up {uptime_seconds / 3600:.1f}h."
    elif uptime_seconds > 60:
        msg = f"Up {uptime_seconds / 60:.0f}m."
    elif uptime_seconds > 10:
        msg = "Warming up."
    else:
        msg = "Just booted."

    score = 100 if uptime_seconds > 60 else 50 if uptime_seconds > 10 else 30
    severity = Severity.OK if score >= 80 else Severity.INFO
    return Diagnosis("uptime", severity, score, msg)


def _check_resources(cpu_percent: float, memory_percent: float) -> Diagnosis:
    """Check system resource pressure (CPU + memory).

    High CPU (>85%) or high memory (>90%) degrades the score. Both combined
    is worse than either alone. A server at 99% CPU and 95% memory should
    show degraded/unhealthy, not healthy.
    """
    if cpu_percent <= 0 and memory_percent <= 0:
        return Diagnosis("resources", Severity.INFO, 80, "Resource data not available yet.")

    # CPU penalty: 0% at 50%, linear to 0 at 100%
    cpu_score = max(0.0, 1.0 - max(0, cpu_percent - 50) / 50) * 100
    # Memory penalty: 0% at 70%, linear to 0 at 100%
    mem_score = max(0.0, 1.0 - max(0, memory_percent - 70) / 30) * 100

    # Weighted average (CPU 40%, memory 60% — memory pressure is more dangerous)
    score = cpu_score * 0.4 + mem_score * 0.6

    # Build message
    parts = []
    if cpu_percent > 85:
        parts.append(f"CPU at {cpu_percent:.0f}% — throttling risk")
    elif cpu_percent > 50:
        parts.append(f"CPU at {cpu_percent:.0f}%")
    if memory_percent > 90:
        parts.append(f"Memory at {memory_percent:.0f}% — near limit")
    elif memory_percent > 70:
        parts.append(f"Memory at {memory_percent:.0f}%")

    if not parts:
        msg = f"CPU {cpu_percent:.0f}%, memory {memory_percent:.0f}% — headroom OK."
    else:
        msg = " ".join(parts) + "."

    severity = Severity.OK if score >= 70 else Severity.WARN if score >= 40 else Severity.CRITICAL
    return Diagnosis("resources", severity, score, msg)


# ── The flow ──────────────────────────────────────────────────────────────


def run_health_flow(
    req_count: int,
    err_count: int,
    avg_latency_ms: float,
    tokens_per_sec: float,
    uptime_seconds: float,
    model_loaded: bool,
    model_type: str = "",
    cpu_percent: float = 0.0,
    memory_percent: float = 0.0,
    inference_count: int = 0,
    device: str = "",
) -> HealthFlowResult:
    """Run all checks in order, aggregate into a single health verdict.

    Each check is independent — order doesn't matter for scoring, but we
    put errors first because they're the most actionable.
    """
    diagnoses = [
        _check_errors(req_count, err_count),
        _check_latency(avg_latency_ms),
        _check_throughput(tokens_per_sec, inference_count, device),
        _check_model(model_loaded, model_type),
        _check_uptime(uptime_seconds),
        _check_resources(cpu_percent, memory_percent),
    ]

    # Weighted score — resources added to reflect system pressure
    weights = {
        "errors": 0.25,
        "latency": 0.20,
        "throughput": 0.15,
        "model": 0.10,
        "uptime": 0.05,
        "resources": 0.25,
    }
    total = 0.0
    for d in diagnoses:
        w = weights.get(d.check, 0.1)
        total += d.score * w
    score = round(total)

    # Status from score
    if score >= 80:
        status = "healthy"
    elif score >= 50:
        status = "degraded"
    else:
        status = "unhealthy"

    # Summary: pick the most interesting diagnosis (worst severity first)
    severity_order = {Severity.CRITICAL: 0, Severity.WARN: 1, Severity.INFO: 2, Severity.OK: 3}
    worst = min(diagnoses, key=lambda d: severity_order[d.severity])
    summary = worst.message if worst.severity != Severity.OK else diagnoses[0].message

    # Prepend model info if loaded
    if model_loaded and model_type:
        summary = f"{model_type}: {summary}"

    return HealthFlowResult(
        score=score,
        status=status,
        summary=summary,
        diagnoses=diagnoses,
        model_loaded=model_loaded,
        model_type=model_type,
    )

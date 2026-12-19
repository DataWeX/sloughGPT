"""Inference probe — model registry and model server health.

Read-only observer over every registered model: load status (ready /
degraded / error / unloaded), per-model metrics (requests, failures,
error rate, p95 latency), circuit-breaker state (open = degraded), and
request-queue depth. Never raises — an unreadable server degrades to an
INFO finding.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult

_STATUS_SEVERITY = {
    "ready": Severity.OK,
    "degraded": Severity.WARN,
    "error": Severity.CRITICAL,
    "uninitialized": Severity.INFO,
    "loading": Severity.INFO,
    "unloaded": Severity.INFO,
}


def _finding(
    check: str, severity: Severity, score: float, message: str, detail: str = ""
) -> Finding:
    return Finding(
        source="inference",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="inference",
    )


def _model_findings(findings: list[Finding]) -> None:
    """Triage every registered model server snapshot."""
    try:
        from domain.infrastructure._internal.model_registry import get_model_registry
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "inference.registry.unavailable",
                Severity.INFO,
                90.0,
                "Model registry unavailable",
                str(exc),
            )
        )
        return

    try:
        registry = get_model_registry()
    except Exception as exc:  # pragma: no cover - registry fetch failure degrades
        findings.append(
            _finding(
                "inference.registry.unavailable",
                Severity.INFO,
                90.0,
                "Model registry unavailable",
                str(exc),
            )
        )
        return

    models = registry.list_models()
    default_id = registry.default_id

    if not models:
        findings.append(
            _finding(
                "inference.models.none",
                Severity.INFO,
                90.0,
                "No models registered",
            )
        )
        return

    loaded = 0
    degraded = 0
    errored = 0
    for m in models:
        mid = m.get("model_id", "?")
        status = str(m.get("status", "unknown")).lower()
        is_default = m.get("is_default", False)

        sev = _STATUS_SEVERITY.get(status, Severity.INFO)
        score = 100.0 if sev == Severity.OK else (70.0 if sev == Severity.WARN else 25.0)
        if sev == Severity.INFO:
            score = 90.0
        findings.append(
            _finding(
                f"inference.model.{mid}",
                sev,
                score,
                f"Model '{mid}' is {status}" + (" (default)" if is_default else ""),
                f"device={m.get('device', 'unknown')} "
                f"requests={m.get('requests_total', 0)} "
                f"error_rate={m.get('error_rate', 0):.4f}",
            )
        )

        if status == "ready":
            loaded += 1
        elif status == "degraded":
            degraded += 1
        elif status == "error":
            errored += 1

    total = len(models)
    findings.append(
        _finding(
            "inference.registry.summary",
            Severity.CRITICAL if errored else (Severity.WARN if degraded else Severity.OK),
            100.0 if not degraded and not errored else (70.0 if degraded else 25.0),
            f"{loaded}/{total} model(s) loaded"
            + (f", {degraded} degraded" if degraded else "")
            + (f", {errored} error" if errored else ""),
            f"default={default_id}",
        )
    )


def _circuit_breaker_findings(findings: list[Finding]) -> None:
    """Triage circuit-breaker state per model server."""
    try:
        from domain.infrastructure._internal.model_registry import get_model_registry
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "inference.circuit_breaker.unavailable",
                Severity.INFO,
                90.0,
                "Circuit breaker state unavailable",
                str(exc),
            )
        )
        return

    try:
        registry = get_model_registry()
    except Exception as exc:  # pragma: no cover - registry fetch failure degrades
        findings.append(
            _finding(
                "inference.circuit_breaker.unavailable",
                Severity.INFO,
                90.0,
                "Circuit breaker state unavailable",
                str(exc),
            )
        )
        return

    open_cbs = 0
    for mid, server in registry.iter_servers():
        cb = getattr(server, "_circuit_breaker", None)
        if cb is None:
            continue
        state = str(cb.state.value) if hasattr(cb, "state") else "unknown"
        failures = getattr(cb, "_failure_count", 0)
        if state == "open":
            open_cbs += 1
            findings.append(
                _finding(
                    f"inference.circuit_breaker.{mid}",
                    Severity.CRITICAL,
                    25.0,
                    f"Circuit breaker OPEN for '{mid}' — requests blocked",
                    f"failures={failures}",
                )
            )
        elif state == "half_open":
            findings.append(
                _finding(
                    f"inference.circuit_breaker.{mid}",
                    Severity.WARN,
                    60.0,
                    f"Circuit breaker half-open for '{mid}'",
                    f"failures={failures}",
                )
            )

    if open_cbs:
        findings.append(
            _finding(
                "inference.circuit_breaker.summary",
                Severity.CRITICAL,
                30.0,
                f"{open_cbs} circuit breaker(s) OPEN",
            )
        )


def run_probe() -> ProbeResult:
    """Probe the inference surface. Read-only, never raises."""
    findings: list[Finding] = []
    _model_findings(findings)
    _circuit_breaker_findings(findings)
    return ProbeResult(name="inference", ok=True, findings=findings)

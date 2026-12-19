"""Training probe — deep monitoring of all training processes.

Read-only observer over the training surface — not just self-train, but
every training job, monitor alert, and stage the stack runs.

Never raises — failures degrade to INFO findings.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult

_JOB_SEVERITY = {
    "queued": Severity.INFO,
    "running": Severity.OK,
    "completed": Severity.OK,
    "failed": Severity.CRITICAL,
    "cancelled": Severity.WARN,
}

_ALERT_SEVERITY = {
    "info": Severity.INFO,
    "warning": Severity.WARN,
    "error": Severity.CRITICAL,
    "critical": Severity.CRITICAL,
}


def _finding(
    check: str, severity: Severity, score: float, message: str, detail: str = ""
) -> Finding:
    return Finding(
        source="training",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="training",
    )


def _monitor_findings(findings: list[Finding]) -> None:
    """Triage TrainingMonitor global alerts (loss, GPU memory, failures, ...)."""
    try:
        from domain.training._internal.monitor import get_training_monitor

        monitor = get_training_monitor()
    except Exception as exc:  # pragma: no cover - import/fetch failure degrades
        findings.append(
            _finding(
                "training.monitor.unavailable",
                Severity.INFO,
                90.0,
                "TrainingMonitor unavailable",
                str(exc),
            )
        )
        return

    status = monitor.get_status()
    alerts = monitor.get_alerts(limit=50)

    by_severity = status.get("alerts_by_severity", {})
    crit = int(by_severity.get("critical", 0))
    err = int(by_severity.get("error", 0))
    warn = int(by_severity.get("warning", 0))
    info = int(by_severity.get("info", 0))
    total = int(status.get("total_alerts", 0))

    if crit:
        findings.append(
            _finding(
                "training.alerts.critical",
                Severity.CRITICAL,
                25.0,
                f"{crit} critical training alert(s)",
                f"total_alerts={total}, total_metrics={int(status.get('total_metrics', 0))}",
            )
        )
    elif err:
        findings.append(
            _finding(
                "training.alerts.error",
                Severity.WARN,
                55.0,
                f"{err} error-level training alert(s)",
                f"total_alerts={total}",
            )
        )
    elif warn:
        findings.append(
            _finding(
                "training.alerts.warn",
                Severity.WARN,
                70.0,
                f"{warn} warning-level training alert(s)",
            )
        )
    elif info:
        findings.append(
            _finding(
                "training.alerts.info",
                Severity.INFO,
                90.0,
                f"{info} informational training alert(s)",
            )
        )
    else:
        findings.append(_finding("training.alerts.none", Severity.OK, 100.0, "No training alerts"))

    # Per-alert detail for the top few alerts so the report is actionable.
    for alert in alerts[:10]:
        sev = _ALERT_SEVERITY.get(alert.severity.value, Severity.WARN)
        score = 25.0 if sev == Severity.CRITICAL else (55.0 if sev == Severity.WARN else 90.0)
        findings.append(
            _finding(
                f"training.alert.{alert.alert_type.value}",
                sev,
                score,
                alert.message,
                f"epoch={alert.epoch} step={alert.step} value={alert.value}",
            )
        )


def _executor_findings(findings: list[Finding]) -> None:
    """Triage TrainingExecutor job lifecycle (queued/running/completed/failed)."""
    try:
        from domain.training._internal.executor import get_training_executor

        executor = get_training_executor()
    except Exception as exc:  # pragma: no cover - import/fetch failure degrades
        findings.append(
            _finding(
                "training.executor.unavailable",
                Severity.INFO,
                90.0,
                "TrainingExecutor unavailable",
                str(exc),
            )
        )
        return

    jobs = executor.list_jobs()
    job_count = executor.job_count
    active = executor.active_count()
    max_workers = executor.max_workers

    findings.append(
        _finding(
            "training.executor",
            Severity.OK,
            100.0,
            f"{job_count} tracked job(s), {active} active",
            f"max_workers={max_workers}",
        )
    )

    by_status: dict[str, int] = {}
    for job in jobs:
        by_status[job["status"]] = by_status.get(job["status"], 0) + 1

    failed = by_status.get("failed", 0)
    if failed:
        findings.append(
            _finding(
                "training.jobs.failed",
                Severity.CRITICAL,
                20.0,
                f"{failed} training job(s) failed",
                f"statuses={by_status}",
            )
        )

    cancelled = by_status.get("cancelled", 0)
    if cancelled:
        findings.append(
            _finding(
                "training.jobs.cancelled",
                Severity.WARN,
                60.0,
                f"{cancelled} training job(s) cancelled",
            )
        )

    if active >= max_workers and max_workers > 0:
        findings.append(
            _finding(
                "training.executor.saturated",
                Severity.WARN,
                65.0,
                f"Executor saturated: {active}/{max_workers} workers busy",
            )
        )


def run_probe() -> ProbeResult:
    """Probe the training surface. Read-only, never raises."""
    findings: list[Finding] = []
    _monitor_findings(findings)
    _executor_findings(findings)
    return ProbeResult(name="training", ok=True, findings=findings)

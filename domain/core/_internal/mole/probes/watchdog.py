"""Watchdog probe — health watchdog status.

Read-only observer over the HealthWatchdog (domain/infrastructure/
_internal/watchdog.py): whether it's running, poll interval, max failures,
and consecutive failures. Never raises — an unreadable watchdog degrades
to INFO.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult


def _finding(
    check: str, severity: Severity, score: float, message: str, detail: str = ""
) -> Finding:
    return Finding(
        source="watchdog",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="watchdog",
    )


def run_probe() -> ProbeResult:
    """Probe health watchdog. Read-only, never raises."""
    findings: list[Finding] = []
    try:
        from domain.infrastructure._internal.watchdog import get_watchdog

        wd = get_watchdog()
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "watchdog.unavailable",
                Severity.INFO,
                90.0,
                "Health watchdog unavailable",
                str(exc),
            )
        )
        return ProbeResult(name="watchdog", ok=True, findings=findings)

    try:
        running = wd._running  # noqa: SLF001 — read-only seam
        poll_interval = wd._poll_interval  # noqa: SLF001
        max_failures = wd._max_failures  # noqa: SLF001
        consecutive = wd._consecutive_failures  # noqa: SLF001
    except AttributeError:
        findings.append(
            _finding(
                "watchdog.state.unreadable",
                Severity.INFO,
                90.0,
                "Watchdog state unreadable",
            )
        )
        return ProbeResult(name="watchdog", ok=True, findings=findings)

    sev = Severity.OK if running else Severity.INFO
    score = 100.0 if running else 90.0
    findings.append(
        _finding(
            "watchdog.status",
            sev,
            score,
            f"Health watchdog {'running' if running else 'stopped'}",
            f"interval={poll_interval}s max_failures={max_failures} "
            f"consecutive_failures={consecutive}",
        )
    )

    if consecutive > 0:
        findings.append(
            _finding(
                "watchdog.failures",
                Severity.WARN,
                60.0,
                f"{consecutive} consecutive health check failure(s)",
            )
        )

    return ProbeResult(name="watchdog", ok=True, findings=findings)

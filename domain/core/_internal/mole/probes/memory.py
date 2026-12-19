"""Memory probe — memory pressure monitor across the stack.

Read-only observer over the MemoryPressureMonitor (domain/infrastructure/
_internal/memory_pressure.py): current pressure level (normal/warning/
critical/emergency), cleanup counts, loads blocked, idle releases, and
GC forced. Never raises — an unreadable monitor degrades to INFO.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult

_LEVEL_SEVERITY = {
    "normal": Severity.OK,
    "warning": Severity.WARN,
    "critical": Severity.CRITICAL,
    "emergency": Severity.CRITICAL,
}


def _finding(
    check: str, severity: Severity, score: float, message: str, detail: str = ""
) -> Finding:
    return Finding(
        source="memory",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="memory",
    )


def run_probe() -> ProbeResult:
    """Probe memory pressure. Read-only, never raises."""
    findings: list[Finding] = []
    try:
        from domain.infrastructure._internal.memory_pressure import (
            get_memory_pressure_monitor,
        )

        monitor = get_memory_pressure_monitor()
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "memory.monitor.unavailable",
                Severity.INFO,
                90.0,
                "Memory pressure monitor unavailable",
                str(exc),
            )
        )
        return ProbeResult(name="memory", ok=True, findings=findings)

    try:
        last_level = monitor._last_level  # noqa: SLF001 — read-only seam
        cleanup_count = monitor._cleanup_count  # noqa: SLF001
        loads_blocked = monitor._loads_blocked  # noqa: SLF001
        idle_releases = monitor._idle_releases  # noqa: SLF001
        gc_forced = monitor._gc_forced  # noqa: SLF001
    except AttributeError:
        findings.append(
            _finding(
                "memory.state.unreadable",
                Severity.INFO,
                90.0,
                "Memory monitor state unreadable",
            )
        )
        return ProbeResult(name="memory", ok=True, findings=findings)

    sev = _LEVEL_SEVERITY.get(last_level.value, Severity.OK)
    score = 100.0 if sev == Severity.OK else (70.0 if sev == Severity.WARN else 25.0)
    findings.append(
        _finding(
            "memory.pressure",
            sev,
            score,
            f"Memory pressure: {last_level.value}",
            f"cleanups={cleanup_count} loads_blocked={loads_blocked} "
            f"idle_releases={idle_releases} gc_forced={gc_forced}",
        )
    )

    if loads_blocked:
        findings.append(
            _finding(
                "memory.loads_blocked",
                Severity.WARN,
                60.0,
                f"{loads_blocked} model load(s) blocked by memory pressure",
            )
        )

    return ProbeResult(name="memory", ok=True, findings=findings)

"""Process probe — whole-stack app-process monitoring for Mole.

Observes every ProcessGuard (thread/subprocess crash guard for model
inference) and ModelWorkerProcess (worker subprocess) in the stack — not
just one model, but every guard and worker registered at runtime.

Read-only, never raises — an unreadable guard/worker degrades to INFO.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult

_STATUS_SEVERITY = {
    "alive": Severity.OK,
    "dead": Severity.CRITICAL,
    "crashed": Severity.CRITICAL,
    "restarting": Severity.WARN,
    "stopped": Severity.INFO,
}


def _finding(check: str, severity: Severity, score: float, message: str, detail: str = "") -> Finding:
    return Finding(
        source="processes",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="processes",
    )


def _guard_findings(findings: list[Finding]) -> None:
    """Triage every registered ProcessGuard."""
    try:
        from domain.infrastructure._internal.process_guard import get_all_guards

        guards = get_all_guards()
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "processes.guards.unavailable",
                Severity.INFO,
                90.0,
                "ProcessGuard registry unavailable",
                str(exc),
            )
        )
        return

    if not guards:
        findings.append(
            _finding(
                "processes.guards.none",
                Severity.INFO,
                90.0,
                "No ProcessGuards registered",
            )
        )
        return

    alive = 0
    dead = 0
    restarting = 0
    for g in guards:
        wid = g.worker_id
        mid = g._config.model_id
        mode = g._mode.value
        h = g.health()
        is_alive = h["alive"]
        restarts = h["restart_count"]
        max_restarts = h["max_restarts"]
        exhausted = h["exhausted"]
        reqs = h["requests_served"]

        if exhausted:
            sev, score = Severity.CRITICAL, 25.0
            dead += 1
            findings.append(
                _finding(
                    f"processes.guard.{wid}",
                    sev,
                    score,
                    f"Guard '{wid}' ({mid}) exhausted — restart budget spent ({restarts}/{max_restarts})",
                    f"mode={mode} requests={reqs} memory_limit_mb={h['memory_limit_mb']}",
                )
            )
        elif not is_alive:
            sev, score = Severity.CRITICAL, 30.0
            dead += 1
            findings.append(
                _finding(
                    f"processes.guard.{wid}",
                    sev,
                    score,
                    f"Guard '{wid}' ({mid}) not alive",
                    f"mode={mode} requests={reqs}",
                )
            )
        elif restarts > 0:
            sev, score = Severity.WARN, 65.0
            restarting += 1
            findings.append(
                _finding(
                    f"processes.guard.{wid}",
                    sev,
                    score,
                    f"Guard '{wid}' ({mid}) restarted {restarts} time(s)",
                    f"mode={mode} requests={reqs}",
                )
            )
        else:
            alive += 1
            findings.append(
                _finding(
                    f"processes.guard.{wid}",
                    Severity.OK,
                    100.0,
                    f"Guard '{wid}' ({mid}) alive",
                    f"mode={mode} requests={reqs} restarts={restarts}",
                )
            )

    total = len(guards)
    summary_sev = (
        Severity.CRITICAL if dead else (Severity.WARN if restarting else Severity.OK)
    )
    summary_score = (
        25.0 if dead else (65.0 if restarting else 100.0)
    )
    findings.append(
        _finding(
            "processes.guards.summary",
            summary_sev,
            summary_score,
            f"{alive}/{total} guard(s) alive"
            + (f", {dead} dead" if dead else "")
            + (f", {restarting} restarting" if restarting else ""),
        )
    )


def _worker_findings(findings: list[Finding]) -> None:
    """Triage every registered ModelWorkerProcess."""
    try:
        from domain.infrastructure._internal.model_worker import get_all_workers

        workers = get_all_workers()
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "processes.workers.unavailable",
                Severity.INFO,
                90.0,
                "ModelWorkerProcess registry unavailable",
                str(exc),
            )
        )
        return

    if not workers:
        findings.append(
            _finding(
                "processes.workers.none",
                Severity.INFO,
                90.0,
                "No ModelWorkerProcesses registered",
            )
        )
        return

    alive = 0
    crashed = 0
    stalled = 0
    for w in workers:
        wid = w.worker_id
        backend = w.backend
        try:
            h = w.health_check()
        except Exception as exc:  # health_check itself may fail on a dead queue
            findings.append(
                _finding(
                    f"processes.worker.{wid}",
                    Severity.WARN,
                    60.0,
                    f"Worker '{wid}' ({backend}) health check failed",
                    str(exc),
                )
            )
            stalled += 1
            continue

        is_alive = h.alive
        pid = h.pid
        crashes = h.crash_count
        errors = h.errors
        reqs = h.requests_served
        last_hb = h.last_heartbeat

        if not is_alive:
            sev, score = Severity.CRITICAL, 25.0
            crashed += 1
            findings.append(
                _finding(
                    f"processes.worker.{wid}",
                    sev,
                    score,
                    f"Worker '{wid}' ({backend}) not alive — pid={pid}",
                    f"crashes={crashes} errors={errors} requests={reqs}",
                )
            )
        elif h.crashed:
            sev, score = Severity.WARN, 55.0
            crashed += 1
            findings.append(
                _finding(
                    f"processes.worker.{wid}",
                    sev,
                    score,
                    f"Worker '{wid}' ({backend}) crashed previously — pid={pid}",
                    f"crashes={crashes} errors={errors} requests={reqs}",
                )
            )
        elif errors > 0:
            sev, score = Severity.WARN, 70.0
            stalled += 1
            findings.append(
                _finding(
                    f"processes.worker.{wid}",
                    sev,
                    score,
                    f"Worker '{wid}' ({backend}) has {errors} error(s)",
                    f"pid={pid} requests={reqs}",
                )
            )
        else:
            alive += 1
            findings.append(
                _finding(
                    f"processes.worker.{wid}",
                    Severity.OK,
                    100.0,
                    f"Worker '{wid}' ({backend}) alive — pid={pid}",
                    f"requests={reqs} last_hb={last_hb:.1f}s ago" if last_hb else "requests=0",
                )
            )

    total = len(workers)
    summary_sev = (
        Severity.CRITICAL if crashed else (Severity.WARN if stalled else Severity.OK)
    )
    summary_score = 25.0 if crashed else (65.0 if stalled else 100.0)
    findings.append(
        _finding(
            "processes.workers.summary",
            summary_sev,
            summary_score,
            f"{alive}/{total} worker(s) alive"
            + (f", {crashed} crashed" if crashed else "")
            + (f", {stalled} stalled" if stalled else ""),
        )
    )


def run_probe() -> ProbeResult:
    """Probe the app-process stack. Read-only, never raises."""
    findings: list[Finding] = []
    _guard_findings(findings)
    _worker_findings(findings)
    return ProbeResult(name="processes", ok=True, findings=findings)

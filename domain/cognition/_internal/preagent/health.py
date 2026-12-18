"""Health observation layer for Preagent.

Consumes Mole (plugin) probe findings plus local stack health checks,
produces HealthObservation records written to the .txt replay buffer.
Preagent observes; Mole probes; neither applies remediation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from domain.core._internal.mole import MoleReport, run_mole
from domain.core._internal.mole.models import Finding, Severity
from domain.cognition._internal.preagent.replay import ReplayRecord


@dataclass(frozen=True)
class HealthObservation:
    """One stack health observation, derived from Mole findings + local checks."""

    ts: str
    component: str  # api | inference | training | system | journeys | gateway
    check: str
    severity: str  # ok | warn | critical | info
    score: float  # 0-100
    message: str
    detail: str
    source: str  # mole | preagent-local

    def to_replay(self, descriptor_version: str = "1") -> ReplayRecord:
        """Project into a replay record for the evaluate layer."""
        return ReplayRecord(
            ts=self.ts,
            op="health.observe",
            domain="health",
            module=f"preagent.health.{self.component}",
            input={"component": self.component, "check": self.check},
            output={
                "severity": self.severity,
                "score": self.score,
                "message": self.message,
                "detail": self.detail,
            },
            latency_ms=0.0,
            error=self.severity == "critical",
            descriptor_version=descriptor_version,
        )


def observe_mole(report_path: str | None = None) -> list[HealthObservation]:
    """Run Mole probe sweep and convert findings to HealthObservations.

    Mole is the health plugin. This function is the only seam between
    Preagent and Mole — read-only, suggest-only.
    """
    report: MoleReport = run_mole(report_path=report_path, write=False)
    observations: list[HealthObservation] = []
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).isoformat()

    for finding in report.findings:
        observations.append(
            HealthObservation(
                ts=ts,
                component=finding.component or "system",
                check=finding.check,
                severity=str(finding.severity),
                score=finding.score,
                message=finding.message,
                detail=finding.detail,
                source="mole",
            )
        )

    # Add overall report severity as a synthetic observation
    observations.append(
        HealthObservation(
            ts=ts,
            component="stack",
            check="health.overall",
            severity=str(report.overall),
            score=100.0
            - sum(100 - f.score for f in report.findings if f.severity != Severity.OK),
            message=f"Stack overall: {report.overall} ({report.summary['total']} findings)",
            detail=f"By severity: {report.summary['by_severity']}",
            source="mole",
        )
    )

    return observations


def observe_local() -> list[HealthObservation]:
    """Local stack health checks (no Mole dependency). Placeholder for future
    direct probes — port reachability, process liveness, disk, etc.

    Currently returns an empty list; the Mole plugin is the health source.
    """
    return []


def observe_all(report_path: str | None = None) -> list[HealthObservation]:
    """All health observations: Mole + local."""
    return observe_mole(report_path) + observe_local()


def write_observations(
    observations: list[HealthObservation],
    buffer: ReplayBuffer | None = None,
    descriptor_version: str = "1",
) -> list:
    """Write health observations to the replay buffer."""
    from domain.cognition._internal.preagent.replay import ReplayBuffer

    if buffer is None:
        buffer = ReplayBuffer()

    paths: list = []
    for obs in observations:
        path = buffer.append(obs.to_replay(descriptor_version))
        paths.append(path)
    return paths

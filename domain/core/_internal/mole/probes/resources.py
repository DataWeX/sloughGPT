"""Resources probe — CPU topology and thread pool allocation.

Read-only observer over the ResourceManager (domain/infrastructure/
_internal/resource_manager.py): detected topology, compute/IO thread
counts, inference/train pool sizes, dataloader workers. Never raises —
an unreadable manager degrades to INFO.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult


def _finding(
    check: str, severity: Severity, score: float, message: str, detail: str = ""
) -> Finding:
    return Finding(
        source="resources",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="resources",
    )


def run_probe() -> ProbeResult:
    """Probe resource allocation. Read-only, never raises."""
    findings: list[Finding] = []
    try:
        from domain.infrastructure._internal.resource_manager import (
            get_resource_manager,
        )

        rm = get_resource_manager()
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "resources.manager.unavailable",
                Severity.INFO,
                90.0,
                "Resource manager unavailable",
                str(exc),
            )
        )
        return ProbeResult(name="resources", ok=True, findings=findings)

    try:
        topology = rm.topology
        findings.append(
            _finding(
                "resources.topology",
                Severity.OK,
                100.0,
                f"CPU topology: {topology.physical_cores} physical / "
                f"{topology.logical_cores} logical cores",
                f"numa_nodes={topology.numa_nodes} "
                f"compute_threads={rm.compute_threads} "
                f"io_threads={rm.io_threads}",
            )
        )
        findings.append(
            _finding(
                "resources.pools",
                Severity.OK,
                100.0,
                "Thread pool sizes",
                f"inference_pool={rm.inference_pool_size} "
                f"train_pool={rm.train_pool_size} "
                f"task_queue_workers={rm.task_queue_workers} "
                f"dataloader_workers={rm.dataloader_workers}",
            )
        )
    except AttributeError:
        findings.append(
            _finding(
                "resources.state.unreadable",
                Severity.INFO,
                90.0,
                "Resource manager state unreadable",
            )
        )

    return ProbeResult(name="resources", ok=True, findings=findings)

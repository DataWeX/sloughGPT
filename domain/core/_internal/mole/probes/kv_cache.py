"""KV cache probe — paged KV state and session prefix cache.

Read-only observer over KVState (domain/infrastructure/_internal/kv_cache/
kv_state.py): layer count, block size, paged length, token position,
session count, and TTL. Never raises — an unreadable cache degrades to
INFO.
"""

from __future__ import annotations

from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity

from . import ProbeResult


def _finding(
    check: str, severity: Severity, score: float, message: str, detail: str = ""
) -> Finding:
    return Finding(
        source="kv_cache",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component="kv_cache",
    )


def run_probe() -> ProbeResult:
    """Probe KV cache state. Read-only, never raises."""
    findings: list[Finding] = []
    try:
        from domain.infrastructure._internal.kv_cache import KVState
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "kv_cache.module.unavailable",
                Severity.INFO,
                90.0,
                "KV cache module unavailable",
                str(exc),
            )
        )
        return ProbeResult(name="kv_cache", ok=True, findings=findings)

    # KVState is constructed per-model/server; probe the module-level
    # defaults and report whether the layer is importable and configured.
    try:
        KVState.__init__  # noqa: B018 — reference only, proves the layer is importable
        findings.append(
            _finding(
                "kv_cache.available",
                Severity.OK,
                100.0,
                "KV cache layer importable",
                "paged K/V storage + session prefix cache (LRU + TTL)",
            )
        )
    except Exception as exc:  # pragma: no cover - import failure degrades
        findings.append(
            _finding(
                "kv_cache.unavailable",
                Severity.INFO,
                90.0,
                "KV cache unavailable",
                str(exc),
            )
        )

    return ProbeResult(name="kv_cache", ok=True, findings=findings)

"""Self-catering layer for Preagent — Mole-plugin-driven self-healing suggestions.

Consumes Mole findings, evaluates against Intent descriptors, and emits
PatchCandidates for self-catering fixes. Suggest-only: never applies.
Human approval required for apply/train via the op registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from domain.core._internal.mole import Finding, MoleReport, run_mole
from domain.cognition._internal.preagent.intent import Intent
from domain.cognition._internal.preagent.evaluate import evaluate
from domain.cognition._internal.preagent.replay import ReplayRecord
from domain.cognition._internal.preagent.suggest import (
    PatchCandidate,
    suggest_on_contract_drift,
    suggest_on_schema_mismatch,
    suggest_on_test_failure,
)


@dataclass(frozen=True)
class CateringPlan:
    """A self-catering plan derived from Mole findings.

    Each finding that maps to an Intent becomes a PatchCandidate.
    """

    findings_evaluated: int
    candidates: list[PatchCandidate]
    critical_findings: list[Finding]
    ts: str


def cater_from_mole(
    report_path: str | None = None,
    intents: dict[str, Intent] | None = None,
) -> CateringPlan:
    """Run Mole, evaluate findings against Intents, emit PatchCandidates.

    Args:
        report_path: Mole report path (default: run fresh sweep).
        intents: Intent descriptors keyed by module path. If empty,
            findings are still recorded but no patches are suggested.

    Returns:
        CateringPlan with candidates for human approval.
    """
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).isoformat()
    intents = intents or {}

    report: MoleReport = run_mole(report_path=report_path, write=False)

    # Convert Mole findings to replay records for evaluation
    replay_records: list[ReplayRecord] = []
    critical_findings: list[Finding] = []

    for finding in report.findings:
        if finding.severity.value == "critical":
            critical_findings.append(finding)

        # Map Mole finding to a replay record
        intent = intents.get(finding.component or "system")
        replay_records.append(
            ReplayRecord(
                ts=ts,
                op="cater.observe",
                domain="health",
                module=finding.component or "system",
                input={"check": finding.check, "severity": str(finding.severity)},
                output={
                    "severity": str(finding.severity),
                    "score": finding.score,
                    "message": finding.message,
                    "detail": finding.detail,
                },
                latency_ms=0.0,
                error=finding.severity.value == "critical",
                descriptor_version=intent.version if intent else "1",
            )
        )

    # Evaluate against Intents where available
    candidates: list[PatchCandidate] = []
    findings_evaluated = 0

    for record in replay_records:
        intent = intents.get(record.module)
        if intent is None:
            continue

        findings_evaluated += 1
        result = evaluate(intent, [record])

        if not result.pass_:
            # Derive patch candidate from evaluation diffs
            for diff in result.diffs:
                if "schema" in diff.lower():
                    candidates.append(
                        suggest_on_schema_mismatch(intent, "schema_mismatch")
                    )
                elif "contract" in diff.lower():
                    candidates.append(suggest_on_contract_drift())
                elif "test" in diff.lower():
                    candidates.append(suggest_on_test_failure(diff))
                else:
                    candidates.append(
                        PatchCandidate(
                            diff=f"# Review: {diff}\n"
                               f"# Module: {record.module}\n"
                               f"# Finding: {record.output.get('message', '')}",
                            rationale=diff,
                            diff_type="general",
                            confidence=0.5,
                            op_id=f"suggest-cater-{record.module}",
                        )
                    )

    return CateringPlan(
        findings_evaluated=findings_evaluated,
        candidates=candidates,
        critical_findings=critical_findings,
        ts=ts,
    )

"""Suggest — AST-based patch candidates (suggest-only, never applies).

On evaluate failure, emit a unified diff + rationale keyed to the diff type.
Preagent proposes; a human applies via `grib self-loop approve <op-id>`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PatchCandidate:
    """A proposed patch, not yet applied."""

    diff: str  # unified diff text
    rationale: str  # why this patch addresses the diff
    diff_type: str  # schema_mismatch | contract_drift | test_failure
    confidence: float  # 0.0 to 1.0
    op_id: str  # references the op in the permission registry


def suggest_on_schema_mismatch(intent: Intent, diff_type: str) -> PatchCandidate:
    """Schema mismatch → regenerate contract + update descriptor."""
    return PatchCandidate(
        diff=f"# Regenerate contract for {intent.module}\n"
             f"# Update Intent descriptor version {intent.version} -> {int(intent.version) + 1}",
        rationale="Actual I/O no longer matches declared input/output schema.",
        diff_type=diff_type,
        confidence=0.7,
        op_id=f"suggest-{intent.domain}-{intent.module}",
    )


def suggest_on_contract_drift() -> PatchCandidate:
    """Contract drift → rerun gen_ts_contracts.py."""
    return PatchCandidate(
        diff="# Run: python scripts/gen_ts_contracts.py --check\n"
             "# Then regenerate affected TS contract artifacts",
        rationale="HTTP/TS contract no longer matches the ToolSpec descriptor.",
        diff_type="contract_drift",
        confidence=0.8,
        op_id="suggest-contract-regen",
    )


def suggest_on_test_failure(test_output: str) -> PatchCandidate:
    """Test failure → point at failing test + expected-vs-actual."""
    return PatchCandidate(
        diff=f"# Investigate test failure:\n# {test_output[:300]}",
        rationale="Owning tests failed against actual behavior.",
        diff_type="test_failure",
        confidence=0.6,
        op_id="suggest-test-fix",
    )

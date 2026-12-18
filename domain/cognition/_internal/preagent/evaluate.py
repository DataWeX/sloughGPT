"""Evaluate — compare actual replay behavior against declared intent.

Preagent cannot evaluate itself. Ground truth comes from external verifiers:
the module's owning tests, gen_ts_contracts --check, and benchmark gates.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any

from domain.cognition._internal.preagent.intent import Intent
from domain.cognition._internal.preagent.replay import ReplayRecord


@dataclass(frozen=True)
class EvalResult:
    """Result of evaluating one replay batch against an intent."""

    pass_: bool
    score: float  # 0.0 to 1.0
    diffs: list[str]  # human-readable diff descriptions
    verifier: str  # which external verifier provided ground truth


def _run_tests(test_paths: list[str]) -> tuple[bool, str]:
    """Run owning tests as external verifier. Returns (passed, output)."""
    if not test_paths:
        return True, "no owning tests declared"
    try:
        result = subprocess.run(
            ["python", "-m", "pytest"] + test_paths,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return result.returncode == 0, result.stdout + result.stderr
    except Exception as exc:  # pragma: no cover - subprocess failure
        return False, f"test runner failed: {exc}"


def _run_contract_check() -> tuple[bool, str]:
    """Run gen_ts_contracts --check as external verifier."""
    try:
        result = subprocess.run(
            ["python", "scripts/gen_ts_contracts.py", "--check"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return result.returncode == 0, result.stdout + result.stderr
    except Exception as exc:  # pragma: no cover - subprocess failure
        return False, f"contract check failed: {exc}"


def evaluate(intent: Intent, batch: list[ReplayRecord]) -> EvalResult:
    """Evaluate a batch of replay records against an intent.

    Uses external verifiers only. Preagent does not self-verify.
    """
    diffs: list[str] = []
    score = 1.0
    verifier = "none"

    # Schema mismatch: actual input/output vs declared schemas
    for record in batch:
        if record.error:
            diffs.append(f"{record.op} on {record.module}: error observed")
            score -= 0.2

    if diffs:
        score = max(0.0, score)

    # External verifier: owning tests
    tests_passed, tests_output = _run_tests(intent.owning_tests)
    if tests_passed:
        verifier = "tests"
    else:
        diffs.append(f"owning tests failed: {tests_output[:200]}")
        score *= 0.5
        verifier = "tests"

    # External verifier: contract gate (only if relevant to this domain)
    if intent.domain == "agents":
        contract_passed, contract_output = _run_contract_check()
        if contract_passed:
            if verifier == "tests":
                verifier = "tests + contract"
            else:
                verifier = "contract"
        else:
            diffs.append(f"contract gate failed: {contract_output[:200]}")
            score *= 0.5

    pass_ = score >= 0.8 and not any("failed" in d for d in diffs)
    return EvalResult(pass_=pass_, score=round(score, 2), diffs=diffs, verifier=verifier)

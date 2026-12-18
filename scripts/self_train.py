#!/usr/bin/env python3
"""
Whole-system self-training loop.

Collects training data from every system surface — chat conversations,
feedback corrections, tool outcomes, Mole health findings, and live
system/model/training state — then runs SloughGPTTrainer with
data_path="experience" on the aggregated corpus.

Mole findings (health degradations) become training pairs, not just alerts:
each Finding is converted to (system_health_description → remediation) and
written to data/feedback.jsonl, which load_experience_pairs() already reads.

State snapshots (system health + training process state) become training
pairs too, so the model learns to recognize a live condition and produce its
assessment, not just react to chat/feedback which are immaterial signal.

No fourth loop — uses the single SloughGPTTrainer via the experience seam.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "packages" / "core-py"))

from domain.core._internal.mole import MoleReport, run_mole
from domain.training._internal.train_pipeline import SloughGPTTrainer, TrainerConfig
from domain.training._internal.state import get_state, TrainingState

FEEDBACK_PATH = Path("data/feedback.jsonl")


def _mole_finding_to_pair(finding: dict) -> dict | None:
    """Convert a Mole Finding into a (user_msg, assistant_msg) training pair.

    Health degradations become training examples: the model learns to
    recognize a degraded component and produce its remediation.
    """
    severity = str(finding.get("severity", "warn")).lower()
    component = finding.get("component", "system")
    check = finding.get("check", "unknown")
    message = finding.get("message", "")
    detail = finding.get("detail", "")

    # Rating: critical findings are highest-value training signal
    rating = {"critical": 5, "warn": 3, "ok": 1, "info": 1}.get(severity, 3)

    user_msg = (
        f"System health: {component} {check} is {severity} "
        f"(score toward 100). {message}"
    ).strip()

    # Use the detail as the corrected response if available; otherwise derive
    # a remediation from severity.
    if detail:
        corrected_response = detail.strip()
    elif severity == "critical":
        corrected_response = (
            f"Investigate {component} immediately — {check} is critical. "
            "Check logs, restart the component, and escalate if unresolved."
        )
    elif severity == "warn":
        corrected_response = (
            f"Monitor {component} {check} — degraded but not critical. "
            "Schedule investigation before it becomes critical."
        )
    else:
        corrected_response = (
            f"{component} {check} is healthy. No action required."
        )

    return {
        "user_message": user_msg,
        "corrected_response": corrected_response,
        "rating": rating,
        "source": "mole",
    }


def _run_mole_sweep() -> MoleReport | None:
    """Run the Mole probe sweep once, degrading gracefully if unavailable.

    Mole is read-only by construction; if it cannot run, training continues
    on chat + feedback + state data only. Never fail self-train on Mole.
    """
    try:
        return run_mole(run_sweep=False, write=False)
    except Exception as exc:
        print(f"[self-train] Mole probe sweep skipped: {exc}")
        return None


def _collect_mole_pairs(report: MoleReport) -> list[dict]:
    """Convert a Mole report's findings into training pairs."""
    pairs: list[dict] = []
    for finding in report.findings:
        pair = _mole_finding_to_pair(
            {
                "source": finding.source,
                "check": finding.check,
                "severity": str(finding.severity),
                "score": finding.score,
                "message": finding.message,
                "detail": finding.detail,
                "component": finding.component,
            }
        )
        if pair:
            pairs.append(pair)

    print(f"[self-train] Mole contributed {len(pairs)} health-finding pairs")
    return pairs


def _state_snapshot_to_pairs(
    report: MoleReport | None,
    training_state: TrainingState,
) -> list[dict]:
    """Convert system/model/training state snapshots into training pairs.

    States — not just findings — become training signal: the model learns to
    recognize a live system/training condition and produce its assessment.
    Each pair is written to the feedback corpus so SloughGPTTrainer picks it
    up via load_experience_pairs().

    Covers:
      - overall system/model health from the Mole report (severity, finding
        breakdown, which probes are observing/failing)
      - the training process state (running flag + config summary)
    """
    pairs: list[dict] = []

    # ── 1. Overall system/model health state ──
    if report is not None:
        summary = report.summary
        by_sev = summary.get("by_severity", {})
        overall = str(report.overall)
        ok_probes = [p["name"] for p in (report.probes or []) if p.get("ok")]
        bad_probes = [p["name"] for p in (report.probes or []) if not p.get("ok")]

        user_msg = (
            f"System state: overall={overall}, findings={summary.get('total', 0)} "
            f"(critical={by_sev.get('critical', 0)}, warn={by_sev.get('warn', 0)}, "
            f"info={by_sev.get('info', 0)}, ok={by_sev.get('ok', 0)}). "
            f"Observing: {', '.join(ok_probes) if ok_probes else 'none'}."
        )
        if bad_probes:
            user_msg += f" Probes failing: {', '.join(bad_probes)}."

        if overall == "critical":
            corrected = (
                "System is unhealthy — address critical findings before training; "
                "reduce load, restart degraded components, and re-probe."
            )
        elif overall == "warn":
            corrected = (
                "System is degraded — monitor warnings and schedule remediation "
                "before the next training run."
            )
        else:
            corrected = (
                "System state nominal — proceed with training on owned experience."
            )

        pairs.append(
            {
                "user_message": user_msg,
                "corrected_response": corrected,
                "rating": 5,
                "source": "state",
            }
        )

    # ── 2. Training process state ──
    running = bool(getattr(training_state, "running", False))
    config = getattr(training_state, "config", None) or {}
    user_msg = (
        f"Training state: running={running}, "
        f"config={{vocab_size={config.get('vocab_size', '?')}, "
        f"n_layer={config.get('n_layer', '?')}, "
        f"n_head={config.get('n_head', '?')}, "
        f"block_size={config.get('block_size', '?')}, "
        f"device={config.get('device', '?')}, "
        f"epochs={config.get('epochs', '?')}, "
        f"max_steps={config.get('max_steps', '?')}}}."
    )
    corrected = (
        f"Training {'active' if running else 'idle'} on owned experience "
        f"with vocab_size={config.get('vocab_size', '?')}, "
        f"n_layer={config.get('n_layer', '?')}, "
        f"block_size={config.get('block_size', '?')}. "
        "Monitor loss and progress; checkpoint at the configured interval."
    )
    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": 5,
            "source": "state",
        }
    )

    return pairs


def _write_feedback_pairs(pairs: list[dict]) -> None:
    """Append training pairs to data/feedback.jsonl.

    load_experience_pairs() reads this file, so SloughGPTTrainer with
    data_path="experience" will pick them up automatically.
    """
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")


def _count_existing_pairs() -> int:
    """Count non-empty lines in the feedback corpus."""
    if not FEEDBACK_PATH.exists():
        return 0
    count = 0
    with open(FEEDBACK_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def self_train(
    seed: str = "system health",
    max_steps: int = 1000,
    temperature: float = 0.8,
    max_new_tokens: int = 50,
    delay_seconds: float = 0,
    forever: bool = False,
    model: str = "sloughgpt",
    mole: bool = True,
):
    """Whole-system self-training.

    Aggregates chat + feedback + Mole findings + system/model/training state
    snapshots into data/feedback.jsonl, then runs SloughGPTTrainer with
    data_path="experience".

    Args:
        seed: Initial training prompt (legacy, kept for CLI compat).
        max_steps: Max training steps.
        temperature: Sampling temperature (legacy HF param, kept for compat).
        max_new_tokens: Max tokens per generation (legacy HF param).
        delay_seconds: Delay between steps (legacy HF param).
        forever: Run forever until interrupted.
        model: Model name (legacy HF param).
        mole: Whether to run Mole probe sweep for health-finding pairs.
    """
    # ── 1. Collect system-wide training data ──
    report: MoleReport | None = _run_mole_sweep() if mole else None
    mole_pairs: list[dict] = _collect_mole_pairs(report) if report else []

    # State snapshots (system health + training process state) — captured
    # regardless of whether Mole ran, so training state is always represented.
    training_state = get_state()
    state_pairs = _state_snapshot_to_pairs(report, training_state)

    all_pairs = mole_pairs + state_pairs
    if all_pairs:
        _write_feedback_pairs(all_pairs)

    existing = _count_existing_pairs()
    print(
        f"[self-train] Feedback corpus: {existing} pairs total "
        f"({len(mole_pairs)} from Mole, {len(state_pairs)} from state)"
    )

    # ── 2. Run SloughGPTTrainer on owned experience ──
    # data_path="experience" triggers load_experience_text() which aggregates
    # chat corpus + feedback pairs via load_experience_pairs().
    config = TrainerConfig(
        vocab_size=256,
        n_embed=64,
        n_layer=2,
        n_head=4,
        block_size=64,
        batch_size=16,
        epochs=5 if not forever else 1,
        max_steps=max_steps if not forever else None,
        learning_rate=3e-4,
        device="cpu",
        checkpoint_dir="models/auto-training",
        checkpoint_interval=100,
        use_owned_objective=True,
        owned_tool_weight=0.3,
        owned_memory_weight=0.2,
        min_data_quality=1.0,
        max_toxicity_rate=0.5,
    )

    trainer = SloughGPTTrainer(
        data_path="experience",
        config=config,
    )

    print(
        f"[self-train] Starting SloughGPTTrainer on owned experience "
        f"(max_steps={max_steps}, forever={forever})"
    )

    result = trainer.train(
        on_progress=lambda m: print(
            f"  step {m.get('global_step', 0)} "
            f"loss={m.get('train_loss', 0):.4f} "
            f"progress={m.get('progress_percent', 0)}%",
        ),
    )

    print(f"[self-train] Done: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whole-system self-training loop")
    parser.add_argument("--seed", default="system health", help="Initial training prompt")
    parser.add_argument("--steps", type=int, default=1000, help="Max training steps")
    parser.add_argument(
        "--model", default="sloughgpt", help="Model name (kept for CLI compat)"
    )
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=50, help="Max new tokens")
    parser.add_argument(
        "--forever", action="store_true", help="Run forever until interrupted"
    )
    parser.add_argument(
        "--no-mole",
        action="store_true",
        help="Skip Mole probe sweep (train on chat + feedback + state only)",
    )
    parser.add_argument(
        "--delay", type=float, default=0, help="Delay between progress reports"
    )
    args = parser.parse_args()

    self_train(
        seed=args.seed,
        max_steps=args.steps,
        temperature=args.temperature,
        max_new_tokens=args.max_tokens,
        delay_seconds=args.delay,
        forever=args.forever,
        model=args.model,
        mole=not args.no_mole,
    )

#!/usr/bin/env python3
"""
Whole-system self-training loop.

Collects training data from every system surface — chat conversations,
feedback corrections, tool outcomes, Mole health findings, and live
system/model/training/inference state — then runs SloughGPTTrainer with
data_path="experience" on the aggregated corpus.

Mole findings (health degradations) become training pairs, not just alerts:
each Finding is converted to (system_health_description → remediation) and
written to data/feedback.jsonl, which load_experience_pairs() already reads.

Central stack state — system, model, training, inference, and health — is
captured as a snapshot and converted into training pairs too, so the model
learns to recognize a live stack condition and produce its assessment,
not just react to chat/feedback which are immaterial signal.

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

from domain.core._internal.mole import MoleReport, Finding, run_mole
from domain.infrastructure._internal.server_state import get_server_state
from domain.training._internal.train_pipeline import SloughGPTTrainer, TrainerConfig
from domain.training._internal.state import get_state as get_training_state, TrainingState

FEEDBACK_PATH = Path("data/feedback.jsonl")


def _mole_finding_to_pair(finding: Finding) -> dict | None:
    """Convert a Mole Finding into a (user_msg, assistant_msg) training pair.

    Health degradations become training examples: the model learns to
    recognize a degraded component and produce its remediation.
    """
    severity = str(finding.severity).lower()
    component = finding.component or "system"
    check = finding.check or "unknown"
    message = finding.message or ""
    detail = finding.detail or ""

    # Rating: critical findings are highest-value training signal
    rating = {"critical": 5, "warn": 3, "ok": 1, "info": 1}.get(severity, 3)

    user_msg = (
        f"System health: {component} {check} is {severity} "
        f"(score toward 100). {message}"
    ).strip()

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
        pair = _mole_finding_to_pair(finding)
        if pair:
            pairs.append(pair)

    print(f"[self-train] Mole contributed {len(pairs)} health-finding pairs")
    return pairs


def _capture_stack_state(
    report: MoleReport | None,
    training_state: TrainingState,
) -> dict[str, Any]:
    """Capture a central stack state snapshot across every surface.

    Aggregates live state from:
      - ServerState: model, tokenizer, provider, checkpoint, soul_engine,
        current_soul, gen_config, torch_available, training_active, and
        metrics (requests, errors, inferences, tokens/sec, latency,
        model events, health score).
      - TrainingState: running flag and training config.
      - Mole report: system/model health findings (thermal, load, uptime,
        API health score, traffic, errors, rate violations).

    Returns a flat dict keyed by surface, suitable for pair generation.
    """
    state: dict[str, Any] = {}

    # ── ServerState: model / training / inference / health ──
    try:
        server_state = get_server_state()
    except Exception as exc:
        print(f"[self-train] ServerState unavailable: {exc}")
        server_state = None

    if server_state is not None:
        # Model surface
        model = server_state.model.get()
        provider = server_state.provider.get()
        tokenizer = server_state.tokenizer.get()
        checkpoint = server_state.checkpoint.get()
        soul_engine = server_state.soul_engine.get()
        current_soul = server_state.current_soul.get()
        gen_config = server_state.gen_config.get()

        state["model"] = {
            "loaded": model is not None,
            "model_type": getattr(model, "name_or_path", None)
            or str(server_state.model_type.get() or ""),
            "provider": getattr(provider, "_device", None)
            or str(getattr(provider, "name", "") or ""),
            "checkpoint": checkpoint,
            "soul_engine": soul_engine is not None,
            "current_soul": current_soul,
            "gen_config": gen_config is not None,
            "torch_available": bool(server_state.torch_available),
            "training_active": bool(server_state.training_active),
        }

        # Inference surface
        state["inference"] = {
            "inference_count": server_state.inference_count,
            "total_tokens": server_state.total_tokens,
            "tokens_per_second": server_state.get_tokens_per_second(),
            "avg_latency_ms": server_state.get_avg_latency(),
            "request_count": server_state.request_count,
            "error_count": server_state.error_count,
            "uptime_seconds": round(server_state.uptime_seconds, 1),
            "model_events": server_state.get_model_events(limit=10),
            "memory_pressure": server_state.get_memory_pressure_stats(),
        }

        # Health surface (composite diagnostic flow)
        try:
            state["health"] = server_state.get_health_score()
        except Exception as exc:
            print(f"[self-train] Health score unavailable: {exc}")
            state["health"] = {
                "score": 0,
                "status": "unknown",
                "summary": f"health score unavailable: {exc}",
                "diagnoses": [],
            }

    # ── Training surface ──
    state["training"] = {
        "running": bool(getattr(training_state, "running", False)),
        "config": getattr(training_state, "config", None) or {},
        "complete_enqueued": bool(getattr(training_state, "complete_enqueued", False)),
    }

    # ── System surface (from Mole system probe findings) ──
    system_findings: list[dict] = []
    if report is not None:
        for finding in report.findings:
            if finding.source == "system" or finding.component == "system":
                system_findings.append(
                    {
                        "check": finding.check,
                        "severity": str(finding.severity),
                        "score": finding.score,
                        "message": finding.message,
                        "detail": finding.detail,
                    }
                )
    state["system"] = {
        "findings": system_findings,
        "findings_count": len(system_findings),
    }

    return state


def _state_snapshot_to_pairs(state: dict[str, Any]) -> list[dict]:
    """Convert the central stack state snapshot into training pairs.

    Each surface of the stack becomes one (state_description → assessment)
    pair, so the model learns to recognize live conditions and respond with
    the appropriate assessment/remediation rather than treating chat/feedback
    as the only signal.
    """
    pairs: list[dict] = []

    # ── Model surface pair ──
    model = state.get("model", {})
    loaded = bool(model.get("loaded"))
    model_type = model.get("model_type") or "unknown"
    provider = model.get("provider") or "unknown"
    training_active = bool(model.get("training_active"))

    user_msg = (
        f"Model state: loaded={loaded}, model_type={model_type}, "
        f"provider={provider}, training_active={training_active}."
    )
    if loaded and not training_active:
        corrected = (
            "Model is loaded and ready for inference on the declared provider. "
            "No training is active; serve requests normally."
        )
    elif loaded and training_active:
        corrected = (
            "Model is loaded but training is active. Serve from the current "
            "weights and expect checkpoints to arrive at the training interval."
        )
    else:
        corrected = (
            "No model is loaded. Load a checkpoint or run training before "
            "serving inference requests."
        )

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": 5,
            "source": "state",
        }
    )

    # ── Inference surface pair ──
    inf = state.get("inference", {})
    inf_count = inf.get("inference_count", 0)
    tps = inf.get("tokens_per_second", 0.0)
    avg_lat = inf.get("avg_latency_ms", 0.0)
    req_count = inf.get("request_count", 0)
    err_count = inf.get("error_count", 0)
    uptime = inf.get("uptime_seconds", 0.0)

    user_msg = (
        f"Inference state: {inf_count} inferences, {req_count} requests, "
        f"{err_count} errors, {tps} tok/s, {avg_lat:.0f}ms avg latency, "
        f"up {uptime}s."
    )
    if err_count > 0 and req_count > 0 and err_count / req_count > 0.1:
        corrected = (
            "Error rate is elevated — investigate failing paths before "
            "increasing load; reduce concurrency and inspect error history."
        )
    elif tps == 0 and inf_count > 0:
        corrected = (
            "Inferences recorded but no decode throughput — likely all "
            "prompt-cache hits; no generation work is being performed."
        )
    elif inf_count == 0:
        corrected = (
            "No inferences yet — the stack is idle or warming up; "
            "serve traffic to populate inference state."
        )
    else:
        corrected = (
            f"Inference nominal — {tps} tok/s at {avg_lat:.0f}ms avg "
            f"latency over {inf_count} generations."
        )

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": 5,
            "source": "state",
        }
    )

    # ── Health surface pair ──
    health = state.get("health", {}) or {}
    score = health.get("score", 0)
    status = str(health.get("status", "unknown"))
    summary = health.get("summary", "") or ""
    diagnoses = health.get("diagnoses", []) or []

    worst_diag = ""
    if diagnoses:
        sev_order = {"critical": 0, "warn": 1, "info": 2, "ok": 3}
        worst = min(diagnoses, key=lambda d: sev_order.get(str(d.get("severity", "ok")), 3))
        worst_diag = f" — {worst.get('check', '')}: {worst.get('message', '')}"

    user_msg = (
        f"Health state: score={score}, status={status}.{worst_diag}"
    ).strip()
    if status == "unhealthy" or score < 50:
        corrected = (
            "System is unhealthy — address the worst diagnosis before "
            "training; reduce load, restart degraded components, and re-probe."
        )
    elif status == "degraded" or score < 80:
        corrected = (
            "System is degraded — monitor warnings and schedule remediation "
            "before the next training run."
        )
    else:
        corrected = (
            f"System health nominal — {summary} Proceed with training on "
            "owned experience."
        )

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": 5,
            "source": "state",
        }
    )

    # ── Training surface pair ──
    training = state.get("training", {}) or {}
    running = bool(training.get("running"))
    config = training.get("config") or {}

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

    # ── System surface pair (from Mole system probe findings) ──
    system = state.get("system", {}) or {}
    sys_findings = system.get("findings", []) or []

    if sys_findings:
        parts = []
        for f in sys_findings:
            parts.append(f"{f['check']} is {f['severity']} (score {f['score']:.0f}): {f['message']}")
        detail = "; ".join(parts)
        user_msg = f"System state: {len(sys_findings)} probe findings — {detail}."
        sevs = [f["severity"] for f in sys_findings]
        if "critical" in sevs:
            corrected = (
                "System has critical findings — thermal, load, or uptime "
                "issues require immediate attention before training."
            )
        elif "warn" in sevs:
            corrected = (
                "System has warnings — monitor thermal/load/uptime and "
                "schedule remediation before they become critical."
            )
        else:
            corrected = (
                "System probe findings are nominal — thermal, load, and "
                "uptime are within acceptable bounds."
            )
    else:
        user_msg = "System state: no Mole system probe findings available."
        corrected = (
            "No system probe data — run Mole to observe thermal, load, and "
            "uptime before relying on system state."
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

    Aggregates chat + feedback + Mole findings + central stack state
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

    # Central stack state snapshot — captured regardless of whether Mole ran,
    # so model/training/inference/health state is always represented.
    training_state = get_training_state()
    state = _capture_stack_state(report, training_state)
    state_pairs = _state_snapshot_to_pairs(state)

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

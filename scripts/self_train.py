#!/usr/bin/env python3
"""
Whole-system self-training loop.

Collects training data from every system surface — chat conversations,
feedback corrections, tool outcomes, Mole health findings, and live
stack state — then runs SloughGPTTrainer with data_path="experience" on
the aggregated corpus.

Mole findings (health degradations) become training pairs, not just
alerts: each Finding is converted to (system_health_description →
remediation) and written to data/feedback.jsonl, which
load_experience_pairs() already reads.

Central stack state is captured and recorded by the StateCapture
infrastructure (domain.infrastructure._internal.state_capture) — owned by
infrastructure, read-only by construction. Self-training consumes the
single unified :class:`State` snapshot and converts each surface into a
(state_description → assessment) training pair, so the model learns to
recognize live stack conditions rather than reacting only to chat/feedback
which are immaterial signal.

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

from domain.core._internal.mole import Finding, MoleReport, run_mole
from domain.infrastructure._internal.state_capture import (
    State,
    get_state_capture,
)
from domain.training._internal.train_pipeline import SloughGPTTrainer, TrainerConfig
from domain.training._internal.training_well import get_training_well

FEEDBACK_PATH = Path("data/feedback.jsonl")

# Metacognitive degradation thresholds — aligned to the
# MetacognitiveMonitor's own thresholds (cognitive_load_high 0.8,
# error_rate_high 0.2, confidence_low 0.5) so the fresh-monitor default
# (load 0.3 / error 0.1 / confidence 0.75) reads as nominal, not degraded.
METACOGNITIVE_LOAD_HIGH = 0.8
METACOGNITIVE_ERROR_HIGH = 0.2
METACOGNITIVE_CONFIDENCE_LOW = 0.5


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
        f"System health: {component} {check} is {severity} (score toward 100). {message}"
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
        corrected_response = f"{component} {check} is healthy. No action required."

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


def _state_to_pairs(state: State) -> list[dict]:
    """Convert a single unified State snapshot into training pairs.

    Each surface of the single State object becomes one
    (state_description → assessment) pair, so the model learns to
    recognize live stack conditions and respond with the appropriate
    assessment/remediation rather than treating chat/feedback as the only
    signal.
    """
    pairs: list[dict] = []

    # ── Server surface pair ──
    server = state.server or {}
    model = server.get("model", {}) or {}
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
            "Model is loaded and ready for inference on the declared "
            "provider. No training is active; serve requests normally."
        )
        rating = 3
    elif loaded and training_active:
        corrected = (
            "Model is loaded but training is active. Serve from the current "
            "weights and expect checkpoints to arrive at the training "
            "interval."
        )
        rating = 4
    else:
        corrected = (
            "No model is loaded. Load a checkpoint or run training before "
            "serving inference requests."
        )
        rating = 5

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Inference surface pair ──
    inf = server.get("inference", {}) or {}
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
    if req_count > 0 and err_count / req_count > 0.1:
        corrected = (
            "Error rate is elevated — investigate failing paths before "
            "increasing load; reduce concurrency and inspect error history."
        )
        rating = 5
    elif tps == 0 and inf_count > 0:
        corrected = (
            "Inferences recorded but no decode throughput — likely all "
            "prompt-cache hits; no generation work is being performed."
        )
        rating = 4
    elif inf_count == 0:
        corrected = (
            "No inferences yet — the stack is idle or warming up; serve "
            "traffic to populate inference state."
        )
        rating = 3
    else:
        corrected = (
            f"Inference nominal — {tps} tok/s at {avg_lat:.0f}ms avg "
            f"latency over {inf_count} generations."
        )
        rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Health surface pair ──
    health = server.get("health", {}) or {}
    score = health.get("score", 0)
    status = str(health.get("status", "unknown"))
    summary = health.get("summary", "") or ""
    diagnoses = health.get("diagnoses", []) or []

    worst_diag = ""
    if diagnoses:
        sev_order = {"critical": 0, "warn": 1, "info": 2, "ok": 3}
        worst = min(
            diagnoses,
            key=lambda d: sev_order.get(str(d.get("severity", "ok")), 3),
        )
        worst_diag = f" — {worst.get('check', '')}: {worst.get('message', '')}"

    user_msg = (f"Health state: score={score}, status={status}.{worst_diag}").strip()
    if status == "unhealthy" or score < 50:
        corrected = (
            "System is unhealthy — address the worst diagnosis before "
            "training; reduce load, restart degraded components, and "
            "re-probe."
        )
        rating = 5
    elif status == "degraded" or score < 80:
        corrected = (
            "System is degraded — monitor warnings and schedule "
            "remediation before the next training run."
        )
        rating = 4
    else:
        corrected = f"System health nominal — {summary} Proceed with training on owned experience."
        rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Training surface pair ──
    training = state.training or {}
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
    rating = 4 if running else 3
    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── System surface pair (from Mole system-probe findings) ──
    system = state.system or {}
    sys_findings = system.get("findings", []) or []

    if sys_findings:
        parts = []
        for f in sys_findings:
            parts.append(
                f"{f['check']} is {f['severity']} (score {f['score']:.0f}): {f['message']}"
            )
        detail = "; ".join(parts)
        user_msg = f"System state: {len(sys_findings)} probe findings — {detail}."
        sevs = [f["severity"] for f in sys_findings]
        if "critical" in sevs:
            corrected = (
                "System has critical findings — thermal, load, or uptime "
                "issues require immediate attention before training."
            )
            rating = 5
        elif "warn" in sevs:
            corrected = (
                "System has warnings — monitor thermal/load/uptime and "
                "schedule remediation before they become critical."
            )
            rating = 4
        else:
            corrected = (
                "System probe findings are nominal — thermal, load, and "
                "uptime are within acceptable bounds."
            )
            rating = 3
    else:
        user_msg = "System state: no Mole system probe findings available."
        corrected = (
            "No system probe data — run Mole to observe thermal, load, "
            "and uptime before relying on system state."
        )
        rating = 2

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Metacognitive surface pair ──
    # The State captures a metacognitive surface (cognitive load, attention,
    # confidence, error rate, monitoring level); convert it to a training pair
    # so the model learns to recognize degraded metacognitive load, not just
    # stack health. The snapshot accessor is async, so sync capture usually
    # yields {} — degrade to an explicit "no data" assessment, never a crash.
    meta = state.metacognitive or {}
    meta_level = meta.get("monitoring_level", "unknown")
    meta_active = bool(meta.get("is_monitoring", False))

    if not meta:
        user_msg = "Metacognitive state: no cognitive snapshot available."
        corrected = (
            "No metacognitive snapshot was captured — the cognitive state "
            "accessor is async and no event loop was available during capture. "
            "Enable a synchronous accessor or capture under an event loop to "
            "train on metacognitive state."
        )
        rating = 2
    else:
        meta_load = meta.get("cognitive_load")
        meta_error = meta.get("error_rate")
        meta_conf = meta.get("confidence_average")
        user_msg = (
            f"Metacognitive state: attention={meta.get('attention_level')}, "
            f"cognitive_load={meta_load}, "
            f"working_memory={meta.get('working_memory_usage')}, "
            f"processing_speed={meta.get('processing_speed')}, "
            f"error_rate={meta_error}, confidence={meta_conf}, "
            f"monitoring={meta_level} (active={meta_active})."
        )
        high_load = isinstance(meta_load, (int, float)) and meta_load >= METACOGNITIVE_LOAD_HIGH
        high_err = isinstance(meta_error, (int, float)) and meta_error >= METACOGNITIVE_ERROR_HIGH
        low_conf = isinstance(meta_conf, (int, float)) and meta_conf < METACOGNITIVE_CONFIDENCE_LOW
        if high_load or high_err or low_conf:
            corrected = (
                "Metacognitive load is elevated or confidence is low — "
                "reduce concurrent cognitive work, resolve the elevated "
                "error rate, and re-snapshot before relying on this state."
            )
            rating = 5
        else:
            corrected = (
                "Metacognitive state nominal — attention, cognitive load, "
                "and confidence are within bounds while monitoring is "
                f"{'active' if meta_active else 'inactive'}."
            )
            rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Turbo surface pair ──
    turbo = state.turbo or {}
    turbo_status = str(turbo.get("status", "idle"))
    turbo_job = turbo.get("job_id") or "none"
    turbo_progress = turbo.get("progress", 0.0)
    turbo_loss = turbo.get("loss")

    user_msg = (
        f"Turbo training state: status={turbo_status}, job={turbo_job}, "
        f"progress={turbo_progress:.1%}, loss={turbo_loss}."
    )
    if turbo_status == "running":
        corrected = (
            "Turbo training is active. Monitor progress and loss; expect "
            "checkpoints at the configured interval."
        )
        rating = 4
    elif turbo_status == "error":
        corrected = (
            "Turbo training errored — inspect the error detail and restart the job if appropriate."
        )
        rating = 5
    elif turbo_status == "complete":
        corrected = (
            "Turbo training completed. Review results and promote the "
            "checkpoint if quality meets the bar."
        )
        rating = 3
    else:
        corrected = "Turbo training is idle. No job is currently running."
        rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Soul surface pair ──
    soul = state.soul or {}
    soul_schema = soul.get("schema_version", 0)
    soul_key = soul.get("key", "none")

    user_msg = f"Soul state: key={soul_key}, schema_version={soul_schema}."
    if soul_key and soul_key != "none":
        corrected = (
            "Soul state is persisted — the quantum cognitive engine has "
            "durable state available for hydration."
        )
        rating = 4
    else:
        corrected = (
            "No soul state is persisted — the quantum cognitive engine "
            "starts from a null state on next boot."
        )
        rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Shell surface pair ──
    shell = state.shell or {}
    shell_history_count = len(shell.get("history", []) or [])
    shell_alias_count = len(shell.get("aliases", {}) or {})
    shell_env_count = len(shell.get("env", {}) or {})
    shell_first_run = bool(shell.get("first_run", True))

    user_msg = (
        f"Shell state: {shell_history_count} history entries, "
        f"{shell_alias_count} aliases, {shell_env_count} env vars, "
        f"first_run={shell_first_run}."
    )
    corrected = (
        f"Shell state captured — {shell_history_count} commands in "
        f"history, {shell_alias_count} aliases defined."
    )
    rating = 4 if shell_first_run else 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── KV cache surface pair ──
    kv = state.kv_cache or {}
    kv_layers = kv.get("n_layers", 0)
    kv_sessions = kv.get("session_count", 0)

    user_msg = f"KV cache state: {kv_layers} layers, {kv_sessions} active sessions."
    corrected = (
        f"KV cache has {kv_layers} layer(s) with {kv_sessions} session(s) — "
        f"prefix caching is {'active' if kv_sessions > 0 else 'idle'}."
    )
    rating = 4 if kv_sessions > 0 else 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Qualia surface pair ──
    qualia = state.qualia or {}
    qualia_valence = qualia.get("valence", 0.0)
    qualia_arousal = qualia.get("arousal", 0.0)
    qualia_novelty = qualia.get("novelty", 0.0)

    user_msg = (
        f"Qualia state: valence={qualia_valence}, arousal={qualia_arousal}, "
        f"novelty={qualia_novelty}."
    )
    corrected = (
        "Experiential qualia captured — the model's current affect state "
        "is reflected in valence, arousal, and novelty."
    )
    rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Config surface pair ──
    config = state.config or {}
    config_model = config.get("model", {}) or {}
    config_server = config.get("server", {}) or {}

    user_msg = (
        f"Config state: model={config_model.get('name', 'unknown')}, "
        f"server={config_server.get('host', 'unknown')}:{config_server.get('port', '?')}."
    )
    corrected = (
        "Application configuration captured — model and server settings "
        "are reflected in the current AppConfig."
    )
    rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Entity repositories surface pair ──
    repos = state.entity_repos or {}
    fact_count = repos.get("fact_count", 0)
    topic_count = len(repos.get("topics", []) or [])
    feed_count = repos.get("feed_count", 0)

    user_msg = (
        f"Entity repositories: {fact_count} facts across {topic_count} topics, {feed_count} feeds."
    )
    corrected = (
        f"Knowledge repository captured — {fact_count} facts, {topic_count} "
        f"topics, {feed_count} feeds available for training context."
    )
    rating = 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
            "source": "state",
        }
    )

    # ── Sequence surface pair ──
    seq = state.sequence or {}
    seq_phase = str(seq.get("current_phase", "idle"))
    seq_phase_results = seq.get("phase_results", 0)
    seq_is_running = bool(seq.get("is_running", False))

    user_msg = (
        f"Training sequence state: phase={seq_phase}, "
        f"results={seq_phase_results}, running={seq_is_running}."
    )
    corrected = (
        f"Training sequence is {'active' if seq_is_running else 'idle'} "
        f"at phase {seq_phase} with {seq_phase_results} result(s)."
    )
    rating = 4 if seq_is_running else 3

    pairs.append(
        {
            "user_message": user_msg,
            "corrected_response": corrected,
            "rating": rating,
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


def _average_rating(pairs: list[dict]) -> float | None:
    """Mean pair rating across a batch of training pairs (1-5 scale).

    Used to gauge corpus quality: a lower average means weaker/noisier
    signal, so training should run longer to pull the model up; a higher
    average means clean signal, so fewer steps suffice.
    """
    if not pairs:
        return None
    ratings = [p.get("rating", 0) for p in pairs if isinstance(p.get("rating"), (int, float))]
    if not ratings:
        return None
    return sum(ratings) / len(ratings)


def _on_train_progress(metrics: dict, well: Any) -> None:
    """Per-turn progress hook: record the turn in the well and print its verdict.

    This keeps the trainer dataset-agnostic — the trainer calls the callback
    with step/loss metrics; the well (external to the trainer) decides whether
    execution is healthy and what corrective action to recommend.
    """
    step = metrics.get("global_step", 0)
    loss = metrics.get("train_loss") or 0.0  # early steps may report None
    report = well.record_turn(step, loss)
    action = report.action.upper()
    print(
        f"  step {step} loss={loss:.4f} "
        f"turn={report.status} action={action} "
        f"well={well.well_level():.2f} | {report.message}"
    )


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
    # When mole is disabled, pass an empty MoleReport so state capture does
    # not re-run the mole sweep inside capture().
    if mole:
        report: MoleReport | None = _run_mole_sweep()
    else:
        report = MoleReport()
    mole_pairs: list[dict] = _collect_mole_pairs(report) if report else []

    # Central stack state snapshot — captured & recorded by infrastructure,
    # consumed here. Always represented regardless of whether Mole ran.
    capture = get_state_capture()
    capture.record(report=report)

    # Also read recent state history accumulated by the Mole watch cadence,
    # so training incorporates state from multiple points in time rather
    # than a single instant.
    recent_states = capture.snapshots(limit=10)

    # Deduplicate by ts (the freshly recorded state is the newest and may
    # already be present if the watch loop recorded it on the same tick).
    seen_ts: set[float] = set()
    unique_states: list[State] = []
    for s in recent_states:
        if s.ts not in seen_ts:
            seen_ts.add(s.ts)
            unique_states.append(s)

    state_pairs: list[dict] = []
    for s in unique_states:
        state_pairs.extend(_state_to_pairs(s))

    all_pairs = mole_pairs + state_pairs

    # ── Data gate: recognise accurate data before it reaches the corpus ──
    # The well scores every pair (0-5) and rejects anything below its quality
    # threshold. Only accepted pairs are written to data/feedback.jsonl, so
    # SloughGPTTrainer (data_path="experience") trains on clean signal without
    # the trainer needing any dataset awareness.
    well = get_training_well()
    accepted_pairs, rejected_pairs, well_entries = well.validate_batch(all_pairs)
    if accepted_pairs:
        _write_feedback_pairs(accepted_pairs)

    avg_rating = _average_rating(all_pairs) if all_pairs else None
    well_status = well.status()
    # Weaker average signal (low rating) -> train longer to pull the model up;
    # stronger signal (high rating) -> fewer steps suffice. Clamp [0.5x, 1.5x].
    if avg_rating is not None and not forever:
        step_scale = max(0.5, min(1.5, 1.0 + (3.0 - avg_rating) / 4.0))
        effective_max_steps = int(max_steps * step_scale)
    else:
        effective_max_steps = max_steps if not forever else None

    existing = _count_existing_pairs()
    rating_msg = (
        f"average rating {avg_rating:.2f}/5" if avg_rating is not None else "no rated pairs"
    )
    well_msg = (
        f"well level {well_status.well_level:.2f} "
        f"({well_status.pairs_accepted} accepted / {well_status.pairs_rejected} rejected)"
    )
    print(
        f"[self-train] Feedback corpus: {existing} pairs total "
        f"({len(mole_pairs)} from Mole, {len(state_pairs)} from state) | {rating_msg} | {well_msg}"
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
        max_steps=effective_max_steps,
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
        f"(max_steps={effective_max_steps}, forever={forever})"
    )

    result = trainer.train(
        on_progress=lambda m: _on_train_progress(m, well),
    )

    print(f"[self-train] Done: {result}")

    final_well = well.status()
    print(
        f"[self-train] Well: level={final_well.well_level:.2f} "
        f"accepted={final_well.pairs_accepted} rejected={final_well.pairs_rejected} "
        f"turns={final_well.total_turns} "
        f"(healthy={final_well.turns_healthy}, degraded={final_well.turns_degraded}, "
        f"critical={final_well.turns_critical}) | action={final_well.recommended_action}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whole-system self-training loop")
    parser.add_argument("--seed", default="system health", help="Initial training prompt")
    parser.add_argument("--steps", type=int, default=1000, help="Max training steps")
    parser.add_argument("--model", default="sloughgpt", help="Model name (kept for CLI compat)")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=50, help="Max new tokens")
    parser.add_argument("--forever", action="store_true", help="Run forever until interrupted")
    parser.add_argument(
        "--no-mole",
        action="store_true",
        help="Skip Mole probe sweep (train on chat + feedback + state only)",
    )
    parser.add_argument("--delay", type=float, default=0, help="Delay between progress reports")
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

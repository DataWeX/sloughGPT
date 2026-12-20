"""Training well — environment-agnostic, adversarial data-state + training-task gate.

Strictly evaluates the quality of training data and per-turn execution without
assuming conversational structure. Works on any data state (system state, Mole
findings, chat, feedback, raw ``State`` dicts) and any training task.

The well is independent of ``SloughGPTTrainer``: the trainer never imports it.
A caller feeds pairs / state dicts (for the data gate) and per-turn metrics
(for the execution monitor) and consumes ``well_level`` / ``should_pause`` /
``recommended_action`` to decide how to run each turn.

Data gate (agnostic)
--------------------
Each item is scored 0-5 across five schema-free dimensions:

* completeness   — fraction of fields present and non-empty
* consistency    — field value types stable across the batch
* density        — information density (low repetition / whitespace)
* assessment     — presence of a meaningful target/correction/assessment field
* non_triviality — not a near-duplicate of previously seen data

Composite = 5 * weighted mean of the dimensions. Accept only when >= threshold.

Per-turn execution (adversarial)
--------------------------------
Each turn is checked against running statistics:

* finite       — loss / gradient / lr are real finite numbers
* spike        — loss is not a z-score outlier vs history
* trend        — loss is not diverging (positive slope over window)
* stable       — loss is not stagnant (variance above floor)
* gradient     — gradient not exploding / vanishing

Critical (pause) on non-finite, divergence, or gradient explosion.
Degraded on spike / stagnation / high loss / gradient vanishing.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("slo.training.well")


# ── Turn execution status / action ──────────────────────────────────────────


class TurnStatus(str):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"


class TurnAction(str):
    CONTINUE = "continue"
    REDUCE_STEPS = "reduce_steps"
    REDUCE_LR = "reduce_lr"
    PAUSE = "pause"


# ── Data structures ─────────────────────────────────────────────────────────


@dataclass
class DataDimension:
    """One schema-free quality dimension (0-1)."""

    name: str
    score: float
    detail: str


@dataclass
class DataEvaluation:
    """Result of evaluating one data item's quality."""

    accepted: bool
    score: float  # 0-5 composite
    threshold: float
    dimensions: list[DataDimension]
    reasons: list[str]
    is_duplicate: bool = False


@dataclass
class WellEntry:
    """A single training pair after quality gating."""

    user_msg: str
    assistant_msg: str
    quality_score: float  # 0-5
    accepted: bool
    reason: str
    is_duplicate: bool = False


@dataclass
class TurnReport:
    """Result of recording one training turn (step)."""

    step: int
    loss: float
    status: str
    action: str
    gradient_norm: float | None = None
    learning_rate: float | None = None
    step_time_ms: float | None = None
    timestamp: float = field(default_factory=time.time)
    message: str = ""
    flags: dict[str, bool] = field(default_factory=dict)


@dataclass
class WellConfig:
    """Adversarial thresholds for the well."""

    # Data gate
    quality_threshold: float = 2.5  # composite 0-5
    duplicate_similarity: float = 0.9  # near-dup Jaccard ceiling
    min_completeness: float = 0.7  # per-item completeness floor (informational)

    # Per-turn execution
    divergence_window: int = 5
    divergence_min_slope: float = 0.0  # any positive slope over window = diverging
    stagnation_window: int = 8
    stagnation_max_variance: float = 1e-4
    spike_z: float = 3.0  # loss z-score ceiling vs history
    gradient_explosion: float = 100.0
    gradient_vanishing: float = 1e-7
    high_loss: float = 100.0

    # Confidence gating (don't over-trust early samples)
    min_samples_confidence: int = 5  # turns + pairs needed before full trust


@dataclass
class WellStatus:
    """Snapshot of the well's current health."""

    well_level: float  # 0-1
    confidence: float  # 0-1 — sample-size reliability
    total_pairs_seen: int
    pairs_accepted: int
    pairs_rejected: int
    accept_rate: float
    average_quality: float
    total_turns: int
    turns_healthy: int
    turns_degraded: int
    turns_critical: int
    last_turn: TurnReport | None
    should_pause: bool
    recommended_action: str
    quality_threshold: float
    data_dimension_avg: dict[str, float]  # running mean of each data dimension


# ── State input: the well's own data structure ──────────────────────────────

_STATE_SURFACE_FIELDS = (
    "server",
    "training",
    "turbo",
    "metacognitive",
    "soul",
    "shell",
    "kv_cache",
    "qualia",
    "config",
    "entity_repos",
    "sequence",
    "system",
)


@dataclass(frozen=True)
class StateInput:
    """The well's own state-snapshot data structure.

    Mirrors the unified ``State`` (ts + 12 data surfaces) but is owned by the
    well — callers pass a real structure, not a "State-like" dict. Every
    surface is optional (an uncaptured surface is simply absent from
    evaluation); the well scores whatever surfaces are present, schema-free.
    ``ts`` is metadata and is never scored.
    """

    ts: float = 0.0
    server: dict[str, Any] | None = None
    training: dict[str, Any] | None = None
    turbo: dict[str, Any] | None = None
    metacognitive: dict[str, Any] | None = None
    soul: dict[str, Any] | None = None
    shell: dict[str, Any] | None = None
    kv_cache: dict[str, Any] | None = None
    qualia: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    entity_repos: dict[str, Any] | None = None
    sequence: dict[str, Any] | None = None
    system: dict[str, Any] | None = None


# ── Statistical helpers (pure stdlib) ───────────────────────────────────────


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _linear_slope(values: list[float]) -> float:
    """Least-squares slope of values vs their index (0-based)."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    x_mean = _mean(xs)
    y_mean = _mean(values)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values))
    return num / denom


def _variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return sum((v - m) ** 2 for v in values) / len(values)


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# ── Text / signature helpers (agnostic) ─────────────────────────────────────


def _tokens(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", (text or "").lower().strip()) if w]


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict, set, tuple)):
        return len(value) > 0
    if isinstance(value, bool):
        return True
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        return True


def _type_tag(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (list, tuple)):
        return "seq"
    if isinstance(value, dict):
        return "dict"
    return "other"


# ── The well ────────────────────────────────────────────────────────────────


class TrainingWell:
    """Environment-agnostic data gate + adversarial per-turn monitor.

    Independent of ``SloughGPTTrainer``. Callers feed pairs / state dicts and
    per-turn metrics; the well returns acceptance decisions and corrective
    actions. No conversational structure is assumed.
    """

    def __init__(self, *, config: WellConfig | None = None) -> None:
        self.config = config or WellConfig()

        # Data gate state
        self._total_pairs_seen = 0
        self._pairs_accepted = 0
        self._pairs_rejected = 0
        self._quality_scores: deque[float] = deque(maxlen=200)
        self._dimension_sums: dict[str, float] = {}
        self._dimension_counts: dict[str, int] = {}
        # Signatures of previously accepted items for near-dup detection.
        self._seen_signatures: deque[list[str]] = deque(maxlen=500)
        # Per-field type history for consistency scoring.
        self._field_types: dict[str, list[str]] = {}

        # Per-turn execution state
        self._loss_history: deque[float] = deque(maxlen=200)
        self._turn_reports: deque[TurnReport] = deque(maxlen=200)
        self._turns_healthy = 0
        self._turns_degraded = 0
        self._turns_critical = 0

        self._lock = threading.RLock()
        self._last_report: TurnReport | None = None

    # ── Data gate: recognise accurate data (agnostic) ───────────────────

    def evaluate_data(
        self,
        item: dict[str, Any],
        *,
        required_fields: tuple[str, ...] = (),
    ) -> DataEvaluation:
        """Evaluate one data item's quality, schema-free.

        ``required_fields`` names fields that must be present for the item to
        be considered complete (in addition to the schema-free completeness
        check over all present fields).
        """
        cfg = self.config

        # Gather all text content for density / dup checks.
        text_parts: list[str] = []
        for v in item.values():
            if isinstance(v, str):
                text_parts.append(v)
            elif isinstance(v, (list, tuple, dict)):
                text_parts.append(_json_dumps_safe(v))
        all_text = " ".join(text_parts)
        tokens = _tokens(all_text)

        # 1. completeness — fraction of present fields with non-empty values.
        present_keys = [k for k in item if k not in ("rating", "source", "ts")]
        if required_fields:
            present_keys = list(dict.fromkeys([*present_keys, *required_fields]))
        non_empty = sum(1 for k in present_keys if _non_empty(item.get(k)))
        completeness = non_empty / max(1, len(present_keys))

        # 2. consistency — field value types stable (tracked across batch).
        field_types: dict[str, str] = {}
        consistent = 0
        total_typed = 0
        for k in present_keys:
            v = item.get(k)
            if v is None:
                continue
            tag = _type_tag(v)
            field_types[k] = tag
            total_typed += 1
            history = self._field_types.setdefault(k, [])
            if tag in history:
                consistent += 1
            if tag not in history:
                history.append(tag)
        consistency = consistent / max(1, total_typed)

        # 3. density — information density (unique-token ratio).
        if tokens:
            density = len(set(tokens)) / len(tokens)
        else:
            density = 0.0

        # 4. assessment — presence of a meaningful target/correction field.
        assessment_keys = (
            "corrected_response",
            "assistant_msg",
            "assistant_response",
            "target",
            "label",
            "assessment",
            "remediation",
            "response",
            "answer",
        )
        assessment = 0.0
        for k in assessment_keys:
            if _non_empty(item.get(k)):
                assessment = 1.0
                break

        # 5. non_triviality — not a near-duplicate of accepted data.
        sig = tokens
        best_sim = 0.0
        for prev in self._seen_signatures:
            sim = _jaccard(sig, prev)
            if sim > best_sim:
                best_sim = sim
        is_duplicate = best_sim >= cfg.duplicate_similarity
        non_triviality = 0.0 if is_duplicate else 1.0

        # Composite 0-5.
        dims = [
            DataDimension(
                "completeness",
                completeness,
                f"{non_empty}/{len(present_keys)} fields non-empty",
            ),
            DataDimension(
                "consistency",
                consistency,
                f"{consistent}/{max(1, total_typed)} fields type-stable",
            ),
            DataDimension("density", density, f"{len(set(tokens))}/{len(tokens)} unique tokens"),
            DataDimension(
                "assessment",
                assessment,
                "target field present" if assessment else "no target field",
            ),
            DataDimension(
                "non_triviality",
                non_triviality,
                "duplicate" if is_duplicate else "novel",
            ),
        ]
        weights = {
            "completeness": 0.25,
            "consistency": 0.15,
            "density": 0.20,
            "assessment": 0.25,
            "non_triviality": 0.15,
        }
        composite = sum(d.score * weights[d.name] for d in dims) * 5.0
        accepted = composite >= cfg.quality_threshold and not is_duplicate

        reasons: list[str] = []
        for d in dims:
            if d.score < 0.5:
                reasons.append(f"low {d.name} ({d.score:.2f})")
        if is_duplicate:
            reasons.append(f"near-duplicate (jaccard {best_sim:.2f})")

        eval_ = DataEvaluation(
            accepted=accepted,
            score=round(composite, 3),
            threshold=cfg.quality_threshold,
            dimensions=dims,
            reasons=reasons,
            is_duplicate=is_duplicate,
        )

        # Update running stats only for accepted items (keeps stats clean).
        if accepted:
            self._seen_signatures.append(sig)

        return eval_

    def validate_pair(
        self,
        user_msg: str,
        assistant_msg: str,
    ) -> WellEntry:
        """Score and gate a single training pair.

        Agnostic to conversational structure — evaluates the pair as a data
        item with fields ``user_message`` / ``corrected_response``.
        """
        item: dict[str, Any] = {
            "user_message": user_msg or "",
            "corrected_response": assistant_msg or "",
        }
        eval_ = self.evaluate_data(item, required_fields=("user_message", "corrected_response"))

        with self._lock:
            self._total_pairs_seen += 1
            if eval_.accepted:
                self._pairs_accepted += 1
            else:
                self._pairs_rejected += 1
            self._quality_scores.append(eval_.score)
            for d in eval_.dimensions:
                self._dimension_sums[d.name] = self._dimension_sums.get(d.name, 0.0) + d.score
                self._dimension_counts[d.name] = self._dimension_counts.get(d.name, 0) + 1

        reason = (
            f"quality {eval_.score:.1f} >= {eval_.threshold}"
            if eval_.accepted
            else "; ".join(eval_.reasons) or f"quality {eval_.score:.1f} < {eval_.threshold}"
        )
        return WellEntry(
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            quality_score=eval_.score,
            accepted=eval_.accepted,
            reason=reason,
            is_duplicate=eval_.is_duplicate,
        )

    def validate_batch(
        self,
        pairs: list[dict[str, str]],
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], list[WellEntry]]:
        """Score and gate a batch of pairs.

        Returns ``(accepted_pairs, rejected_pairs, entries)``.
        Accepts ``{user_message, corrected_response}`` (self_train) and
        ``{user_msg, assistant_msg}`` (experience adapter / mobile store).
        """
        accepted: list[dict[str, str]] = []
        rejected: list[dict[str, str]] = []
        entries: list[WellEntry] = []
        for p in pairs:
            user_msg = p.get("user_message") or p.get("user_msg", "")
            assistant_msg = (
                p.get("corrected_response")
                or p.get("assistant_msg")
                or p.get("assistant_response", "")
            )
            entry = self.validate_pair(user_msg, assistant_msg)
            entries.append(entry)
            if entry.accepted:
                accepted.append(p)
            else:
                rejected.append(p)
        return accepted, rejected, entries

    def validate_state(self, state: StateInput) -> DataEvaluation:
        """Evaluate a :class:`StateInput` for data-state quality.

        The well's own data structure — not a ``dict``. Only surfaces that
        were captured (non-None) are scored; a missing surface never counts
        against completeness. Agnostic about which surfaces must exist.
        """
        surfaces: dict[str, Any] = {}
        for name in _STATE_SURFACE_FIELDS:
            value = getattr(state, name)
            if value is not None:
                surfaces[name] = value
        return self.evaluate_data(surfaces)

    def validate_state_dict(self, state: dict[str, Any]) -> DataEvaluation:
        """Evaluate a raw dict for data-state quality (backward compatible).

        Wraps the dict in :class:`StateInput` (keeping only known surface
        fields) and delegates to :meth:`validate_state`. Prefer
        :meth:`validate_state` for typed input.
        """
        filtered = {k: v for k, v in state.items() if k in _STATE_SURFACE_FIELDS}
        return self.validate_state(StateInput(**filtered))

    def validate_training_task(self, task: dict[str, Any]) -> DataEvaluation:
        """Evaluate a training task/config for sanity before it runs.

        Checks required training fields (steps, batch size, etc.) are present
        and non-trivial, without assuming a specific trainer.
        """
        required = ("max_steps", "batch_size", "learning_rate", "data_path")
        return self.evaluate_data(task, required_fields=required)

    # ── Per-turn execution: adversarial monitoring ─────────────────────

    def record_turn(
        self,
        step: int,
        loss: float,
        *,
        gradient_norm: float | None = None,
        learning_rate: float | None = None,
        step_time_ms: float | None = None,
    ) -> TurnReport:
        """Record one training turn and return status + corrective action.

        Adversarial: flags non-finite values, loss spikes (z-score),
        divergence (positive trend), stagnation (near-zero variance), and
        gradient explosion / vanishing.
        """
        loss_val = float(loss) if loss is not None and _is_finite(loss) else float("nan")
        with self._lock:
            self._loss_history.append(loss_val)
            report = self._evaluate_turn(
                step=step,
                loss=loss_val,
                gradient_norm=gradient_norm,
                learning_rate=learning_rate,
                step_time_ms=step_time_ms,
            )
            self._turn_reports.append(report)
            self._last_report = report
            if report.status == TurnStatus.HEALTHY:
                self._turns_healthy += 1
            elif report.status == TurnStatus.DEGRADED:
                self._turns_degraded += 1
            else:
                self._turns_critical += 1
        return report

    def _evaluate_turn(
        self,
        *,
        step: int,
        loss: float,
        gradient_norm: float | None,
        learning_rate: float | None,
        step_time_ms: float | None,
    ) -> TurnReport:
        cfg = self.config
        history = [v for v in self._loss_history if _is_finite(v)]
        flags: dict[str, bool] = {}

        # 1. finite — non-finite loss is immediately critical.
        finite = _is_finite(loss)
        flags["finite"] = finite
        if not finite:
            return TurnReport(
                step=step,
                loss=loss,
                status=TurnStatus.CRITICAL,
                action=TurnAction.PAUSE,
                gradient_norm=gradient_norm,
                learning_rate=learning_rate,
                step_time_ms=step_time_ms,
                message="loss is non-finite (NaN / Inf)",
                flags=flags,
            )

        # 2. spike — z-score outlier vs recent history.
        spike = False
        if len(history) >= 3:
            m = _mean(history)
            s = _stdev(history)
            if s > 0 and abs(loss - m) / s > cfg.spike_z:
                spike = True
        flags["spike"] = spike

        # 3. trend — divergence if slope positive over window.
        recent = list(history)[-cfg.divergence_window :]
        slope = _linear_slope(recent)
        diverging = len(recent) >= cfg.divergence_window and slope > cfg.divergence_min_slope
        flags["diverging"] = diverging

        # 4. stagnation — near-zero variance over window.
        stagnant = (
            len(recent) >= cfg.stagnation_window and _variance(recent) < cfg.stagnation_max_variance
        )
        flags["stagnant"] = stagnant

        # 5. gradient sanity.
        grad_explode = (
            gradient_norm is not None
            and _is_finite(gradient_norm)
            and gradient_norm > cfg.gradient_explosion
        )
        grad_vanish = (
            gradient_norm is not None
            and _is_finite(gradient_norm)
            and 0.0 < gradient_norm < cfg.gradient_vanishing
        )
        flags["gradient_explosion"] = grad_explode
        flags["gradient_vanishing"] = grad_vanish

        high_loss = _is_finite(loss) and loss > cfg.high_loss
        flags["high_loss"] = high_loss

        # Decide status + action.
        if grad_explode or diverging or not finite:
            status = TurnStatus.CRITICAL
            action = TurnAction.PAUSE
            parts: list[str] = []
            if grad_explode:
                parts.append(f"gradient explosion {gradient_norm:.2f} > {cfg.gradient_explosion}")
            if diverging:
                parts.append(f"loss diverging (slope {slope:.4f} over {len(recent)})")
            if not finite:
                parts.append("non-finite loss")
            message = "; ".join(parts)
        elif spike or stagnant or high_loss or grad_vanish:
            status = TurnStatus.DEGRADED
            action = TurnAction.REDUCE_LR if diverging else TurnAction.CONTINUE
            if stagnant:
                action = TurnAction.REDUCE_STEPS
            parts = []
            if spike:
                parts.append(f"loss spike z>{cfg.spike_z}")
            if stagnant:
                parts.append(f"loss stagnant (var {_variance(recent):.2e})")
            if high_loss:
                parts.append(f"high loss {loss:.2f} > {cfg.high_loss}")
            if grad_vanish:
                parts.append(f"gradient vanishing {gradient_norm:.2e}")
            message = "; ".join(parts) or "turn degraded"
        else:
            status = TurnStatus.HEALTHY
            action = TurnAction.CONTINUE
            message = "turn healthy"

        return TurnReport(
            step=step,
            loss=loss,
            status=status,
            action=action,
            gradient_norm=gradient_norm,
            learning_rate=learning_rate,
            step_time_ms=step_time_ms,
            message=message,
            flags=flags,
        )

    # ── Well level + status ─────────────────────────────────────────────

    def well_level(self) -> float:
        """Rolling health score 0-1.

        Combines data quality (accept rate × mean quality), execution health
        (fraction of recent turns healthy), and sample-size confidence so
        early runs don't over-trust a small sample.
        """
        with self._lock:
            # Data component.
            if self._total_pairs_seen:
                accept_rate = self._pairs_accepted / self._total_pairs_seen
                avg_q = (
                    sum(self._quality_scores) / len(self._quality_scores)
                    if self._quality_scores
                    else 0.0
                )
                data_component = accept_rate * (avg_q / 5.0)
            else:
                data_component = 0.0

            # Execution component.
            if self._turn_reports:
                recent = list(self._turn_reports)
                weights = {
                    TurnStatus.HEALTHY: 1.0,
                    TurnStatus.DEGRADED: 0.5,
                    TurnStatus.CRITICAL: 0.0,
                }
                exec_component = sum(weights[r.status] for r in recent) / len(recent)
            else:
                exec_component = 0.0  # no execution evidence yet

            # Confidence: suppress level until we have enough samples.
            n_pairs = self._total_pairs_seen
            n_turns = len(self._turn_reports)
            confidence = min(
                1.0,
                n_pairs / max(1, self.config.min_samples_confidence),
            ) * min(
                1.0,
                n_turns / max(1, self.config.min_samples_confidence),
            )

            level = confidence * (0.5 * data_component + 0.5 * exec_component)
            return max(0.0, min(1.0, level))

    def confidence(self) -> float:
        """Sample-size reliability 0-1 (low until enough pairs + turns seen)."""
        with self._lock:
            n_pairs = self._total_pairs_seen
            n_turns = len(self._turn_reports)
            return min(
                1.0,
                n_pairs / max(1, self.config.min_samples_confidence),
            ) * min(
                1.0,
                n_turns / max(1, self.config.min_samples_confidence),
            )

    def should_pause(self) -> bool:
        with self._lock:
            return self._last_report is not None and self._last_report.action == TurnAction.PAUSE

    def recommended_action(self) -> str:
        with self._lock:
            return self._last_report.action if self._last_report else TurnAction.CONTINUE

    def status(self) -> WellStatus:
        with self._lock:
            accept_rate = (
                self._pairs_accepted / self._total_pairs_seen if self._total_pairs_seen else 0.0
            )
            avg_q = (
                sum(self._quality_scores) / len(self._quality_scores)
                if self._quality_scores
                else 0.0
            )
            dim_avg = {
                name: self._dimension_sums.get(name, 0.0)
                / max(1, self._dimension_counts.get(name, 1))
                for name in (
                    "completeness",
                    "consistency",
                    "density",
                    "assessment",
                    "non_triviality",
                )
            }
            return WellStatus(
                well_level=self.well_level(),
                confidence=self.confidence(),
                total_pairs_seen=self._total_pairs_seen,
                pairs_accepted=self._pairs_accepted,
                pairs_rejected=self._pairs_rejected,
                accept_rate=round(accept_rate, 4),
                average_quality=round(avg_q, 3),
                total_turns=len(self._turn_reports),
                turns_healthy=self._turns_healthy,
                turns_degraded=self._turns_degraded,
                turns_critical=self._turns_critical,
                last_turn=self._last_report,
                should_pause=self.should_pause(),
                recommended_action=self.recommended_action(),
                quality_threshold=self.config.quality_threshold,
                data_dimension_avg={k: round(v, 3) for k, v in dim_avg.items()},
            )

    def reset(self) -> None:
        with self._lock:
            self._total_pairs_seen = 0
            self._pairs_accepted = 0
            self._pairs_rejected = 0
            self._quality_scores.clear()
            self._dimension_sums.clear()
            self._dimension_counts.clear()
            self._field_types = {}
            self._seen_signatures.clear()
            self._loss_history.clear()
            self._turn_reports.clear()
            self._turns_healthy = 0
            self._turns_degraded = 0
            self._turns_critical = 0
            self._last_report = None


def _json_dumps_safe(value: Any) -> str:
    """Best-effort JSON serialize for density/dup text extraction."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


# Module-level default well for convenience callers.
_default_well: TrainingWell | None = None


def get_training_well() -> TrainingWell:
    """Return the module-level default ``TrainingWell``."""
    global _default_well
    if _default_well is None:
        _default_well = TrainingWell()
    return _default_well

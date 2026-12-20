"""Training well — standalone data-quality gate + per-turn execution monitor.

The well sits *outside* the trainer: the trainer never imports it and never
needs to know about datasets. A caller (``scripts/self_train.py``, an API
router, or a CLI) feeds the well training pairs and per-turn metrics, and the
well returns:

1. **Accurate-data recognition** — each pair is scored on a 0-5 scale
   (``quality_scorer.score_pair``) and gated by a quality threshold. Low
   signal is rejected before it ever reaches ``data/feedback.jsonl``.
2. **Per-turn execution correction** — each training turn (step) is recorded
   with its loss (and optional gradient norm / learning rate). The well detects
   divergence, stagnation, gradient explosion, and high loss, and returns a
   recommended corrective action (``continue`` / ``reduce_steps`` / ``reduce_lr`` / ``pause``).
3. **Well level** — a rolling 0-1 health score combining data accept-rate /
   average quality with recent turn status, so callers can decide whether to
   proceed, slow down, or stop.

The well is independent of ``SloughGPTTrainer``'s internal dataset knowledge:
it is fed pairs and turn metrics explicitly, never introspecting the trainer's
corpus.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from .quality_scorer import score_pair

logger = logging.getLogger("slo.training.well")


# ── Turn execution status / action ──────────────────────────────────────────


class TurnStatus(str):
    """Per-turn execution status."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"


class TurnAction(str):
    """Recommended corrective action for a turn."""

    CONTINUE = "continue"
    REDUCE_STEPS = "reduce_steps"
    REDUCE_LR = "reduce_lr"
    PAUSE = "pause"


# ── Data structures ─────────────────────────────────────────────────────────


@dataclass
class WellEntry:
    """A single training pair after quality gating."""

    user_msg: str
    assistant_msg: str
    quality_score: float  # 0-5
    accepted: bool
    reason: str  # why accepted / rejected


@dataclass
class TurnReport:
    """Result of recording one training turn (step)."""

    step: int
    loss: float
    status: str
    action: str
    gradient_norm: float | None = None
    learning_rate: float | None = None
    timestamp: float = field(default_factory=time.time)
    message: str = ""


@dataclass
class WellStatus:
    """Snapshot of the well's current health."""

    well_level: float  # 0-1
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


# ── The well ────────────────────────────────────────────────────────────────


class TrainingWell:
    """Data-quality gate + per-turn execution monitor for training.

    Independent of ``SloughGPTTrainer``: the trainer never imports this. A
    caller feeds pairs (for the data gate) and per-turn metrics (for the
    execution monitor) and consumes ``well_level`` / ``should_pause`` /
    ``recommended_action`` to decide how to run each turn.
    """

    def __init__(
        self,
        *,
        quality_threshold: float = 2.5,
        loss_history_window: int = 50,
        divergence_threshold: float = 10.0,
        divergence_window: int = 5,
        stagnation_window: int = 50,
        stagnation_threshold: float = 0.001,
        gradient_explosion_threshold: float = 100.0,
        high_loss_threshold: float = 100.0,
    ) -> None:
        self.quality_threshold = quality_threshold

        # Data gate state
        self._total_pairs_seen = 0
        self._pairs_accepted = 0
        self._pairs_rejected = 0
        self._quality_scores: deque[float] = deque(maxlen=loss_history_window)

        # Per-turn execution state
        self._loss_history: deque[float] = deque(
            maxlen=max(divergence_window, stagnation_window, loss_history_window)
        )
        self._turn_reports: deque[TurnReport] = deque(maxlen=loss_history_window)
        self._turns_healthy = 0
        self._turns_degraded = 0
        self._turns_critical = 0

        # Thresholds
        self.divergence_threshold = divergence_threshold
        self.divergence_window = divergence_window
        self.stagnation_window = stagnation_window
        self.stagnation_threshold = stagnation_threshold
        self.gradient_explosion_threshold = gradient_explosion_threshold
        self.high_loss_threshold = high_loss_threshold

        # RLock (reentrant) so ``status()`` can call ``well_level()`` while
        # already holding the lock without deadlocking.
        self._lock = threading.RLock()
        self._last_report: TurnReport | None = None

    # ── Data gate: recognise accurate data ────────────────────────────────

    def validate_pair(self, user_msg: str, assistant_msg: str) -> WellEntry:
        """Score and gate a single training pair.

        Returns a ``WellEntry`` with ``accepted=True`` only when the pair's
        quality score meets ``quality_threshold``.
        """
        score = score_pair(user_msg or "", assistant_msg or "")
        accepted = score >= self.quality_threshold
        with self._lock:
            self._total_pairs_seen += 1
            if accepted:
                self._pairs_accepted += 1
            else:
                self._pairs_rejected += 1
            self._quality_scores.append(score)
        reason = (
            f"quality {score:.1f} >= {self.quality_threshold}"
            if accepted
            else f"quality {score:.1f} < {self.quality_threshold}"
        )
        return WellEntry(
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            quality_score=score,
            accepted=accepted,
            reason=reason,
        )

    @staticmethod
    def _pair_messages(pair: dict[str, str]) -> tuple[str, str]:
        """Extract (user, assistant) from a pair regardless of key convention.

        Accepts ``{user_message, corrected_response}`` (self_train) and
        ``{user_msg, assistant_msg}`` (experience adapter / mobile store).
        """
        user_msg = pair.get("user_message") or pair.get("user_msg", "")
        assistant_msg = (
            pair.get("corrected_response")
            or pair.get("assistant_msg")
            or pair.get("assistant_response", "")
        )
        return user_msg, assistant_msg

    def validate_batch(
        self, pairs: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], list[WellEntry]]:
        """Score and gate a batch of pairs.

        Returns ``(accepted_pairs, rejected_pairs, entries)``.
        """
        accepted: list[dict[str, str]] = []
        rejected: list[dict[str, str]] = []
        entries: list[WellEntry] = []
        for p in pairs:
            user_msg, assistant_msg = self._pair_messages(p)
            entry = self.validate_pair(user_msg, assistant_msg)
            entries.append(entry)
            if entry.accepted:
                accepted.append(p)
            else:
                rejected.append(p)
        return accepted, rejected, entries

    # ── Per-turn execution: correct training each turn ────────────────────

    def record_turn(
        self,
        step: int,
        loss: float,
        *,
        gradient_norm: float | None = None,
        learning_rate: float | None = None,
    ) -> TurnReport:
        """Record one training turn and return its status + corrective action.

        Called once per training step by whoever drives the loop (not the
        trainer itself — the trainer stays dataset-agnostic).
        """
        with self._lock:
            self._loss_history.append(float(loss) if loss is not None else 0.0)
            report = self._evaluate_turn(
                step=step,
                loss=float(loss) if loss is not None else 0.0,
                gradient_norm=gradient_norm,
                learning_rate=learning_rate,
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
    ) -> TurnReport:
        """Decide turn status + corrective action from current history."""
        history = list(self._loss_history)

        # Gradient explosion → critical, pause.
        if gradient_norm is not None and gradient_norm > self.gradient_explosion_threshold:
            return TurnReport(
                step=step,
                loss=loss,
                status=TurnStatus.CRITICAL,
                action=TurnAction.PAUSE,
                gradient_norm=gradient_norm,
                learning_rate=learning_rate,
                message=(
                    f"gradient explosion: norm {gradient_norm:.4f} > "
                    f"{self.gradient_explosion_threshold}"
                ),
            )

        # Loss divergence: last N values all above threshold → critical, pause.
        if len(history) >= self.divergence_window:
            recent = history[-self.divergence_window :]
            if all(v > self.divergence_threshold for v in recent):
                return TurnReport(
                    step=step,
                    loss=loss,
                    status=TurnStatus.CRITICAL,
                    action=TurnAction.PAUSE,
                    gradient_norm=gradient_norm,
                    learning_rate=learning_rate,
                    message=(
                        f"loss diverging: last {self.divergence_window} steps all > "
                        f"{self.divergence_threshold}"
                    ),
                )

        # High loss (single step) → degraded, warn.
        if loss > self.high_loss_threshold:
            return TurnReport(
                step=step,
                loss=loss,
                status=TurnStatus.DEGRADED,
                action=TurnAction.CONTINUE,
                gradient_norm=gradient_norm,
                learning_rate=learning_rate,
                message=f"high loss {loss:.4f} > {self.high_loss_threshold}",
            )

        # Loss stagnation: no movement over window → degraded, reduce steps.
        if len(history) >= self.stagnation_window:
            recent = history[-self.stagnation_window :]
            loss_range = max(recent) - min(recent)
            if loss_range < self.stagnation_threshold:
                return TurnReport(
                    step=step,
                    loss=loss,
                    status=TurnStatus.DEGRADED,
                    action=TurnAction.REDUCE_STEPS,
                    gradient_norm=gradient_norm,
                    learning_rate=learning_rate,
                    message=(
                        f"loss stagnant over {self.stagnation_window} steps "
                        f"(range {loss_range:.6f})"
                    ),
                )

        return TurnReport(
            step=step,
            loss=loss,
            status=TurnStatus.HEALTHY,
            action=TurnAction.CONTINUE,
            gradient_norm=gradient_norm,
            learning_rate=learning_rate,
            message="turn healthy",
        )

    # ── Well level + status ──────────────────────────────────────────────

    def well_level(self) -> float:
        """Rolling health score 0-1: data quality × execution health."""
        with self._lock:
            # Data component: accept rate weighted by average quality.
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

            # Execution component: recent turn statuses.
            if self._turn_reports:
                recent = list(self._turn_reports)
                weights = {
                    TurnStatus.HEALTHY: 1.0,
                    TurnStatus.DEGRADED: 0.5,
                    TurnStatus.CRITICAL: 0.0,
                }
                exec_component = sum(weights[r.status] for r in recent) / len(recent)
            else:
                exec_component = 1.0  # no turns yet → neutral

            # Data matters more than execution for "recognise accurate data".
            level = 0.6 * data_component + 0.4 * exec_component
            # A completely untouched well (no data, no turns) is 0.0, not the
            # neutral execution midpoint, so callers can tell "never run" from
            # "running and healthy".
            if self._total_pairs_seen == 0 and not self._turn_reports:
                level = 0.0
            return max(0.0, min(1.0, level))

    def should_pause(self) -> bool:
        """True if the most recent turn recommends pausing."""
        with self._lock:
            return self._last_report is not None and self._last_report.action == TurnAction.PAUSE

    def recommended_action(self) -> str:
        """The most recent turn's recommended action (``continue`` default)."""
        with self._lock:
            return self._last_report.action if self._last_report else TurnAction.CONTINUE

    def status(self) -> WellStatus:
        """Full well status snapshot."""
        with self._lock:
            accept_rate = (
                self._pairs_accepted / self._total_pairs_seen if self._total_pairs_seen else 0.0
            )
            avg_q = (
                sum(self._quality_scores) / len(self._quality_scores)
                if self._quality_scores
                else 0.0
            )
            return WellStatus(
                well_level=self.well_level(),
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
                quality_threshold=self.quality_threshold,
            )

    def reset(self) -> None:
        """Clear all well state (for tests / re-runs)."""
        with self._lock:
            self._total_pairs_seen = 0
            self._pairs_accepted = 0
            self._pairs_rejected = 0
            self._quality_scores.clear()
            self._loss_history.clear()
            self._turn_reports.clear()
            self._turns_healthy = 0
            self._turns_degraded = 0
            self._turns_critical = 0
            self._last_report = None


# Module-level default well for convenience callers.
_default_well: TrainingWell | None = None


def get_training_well() -> TrainingWell:
    """Return the module-level default ``TrainingWell``."""
    global _default_well
    if _default_well is None:
        _default_well = TrainingWell()
    return _default_well

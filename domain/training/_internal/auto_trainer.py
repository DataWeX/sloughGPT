"""
Auto Trainer

Background thread that monitors new conversations and triggers
training when a threshold is reached. Eliminates the mobile→server
round-trip by training directly from server inference logs.

Env vars:
    SLO_AUTO_TRAIN=1         Enable auto-training (default: 0)
    SLO_AUTO_TRAIN_THRESHOLD  Conversations before trigger (default: 10)
    SLO_AUTO_TRAIN_INTERVAL   Min seconds between trains (default: 300)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from domain.infrastructure._internal.pugqeep.singleton import ThreadHandle, spawn_loop
from domain.shared import find_repo_root

logger = logging.getLogger("slo.training.auto_trainer")

_REPO_ROOT = find_repo_root(Path(__file__).resolve())
_SESSIONS_DIR = _REPO_ROOT / "data" / "chat_sessions"
_RESPONSE_LOGS_DIR = _REPO_ROOT / "data" / "response_logs"
_CAPTURED_CORPUS = _REPO_ROOT / "data" / "api_conversations" / "corpus.jsonl"


class AutoTrainer:
    """
    Background trainer that monitors inference logs and triggers
    training when enough new conversations accumulate.

    Attributes:
        threshold: Number of new conversations before triggering a train.
        interval_s: Minimum seconds between training runs.
    """

    def __init__(
        self,
        threshold: int = 10,
        interval_s: int = 300,
        settings_provider: Any = None,
    ):
        self.threshold = threshold
        self.interval_s = interval_s
        # Callable returning a TrainingSettings snapshot (or None). Production
        # wires the live settings store; direct construction in tests leaves it
        # None so the suite never reads the user's real settings file.
        self._settings_provider = settings_provider
        self._last_train_ts: float = 0
        self._last_train_loss: float = 0
        self._last_train_checkpoint: str = ""
        self._conversation_count: int = 0
        self._total_trains: int = 0
        self._thread: ThreadHandle | None = None
        self._stop_event = threading.Event()
        self._sessions_mtime: float = 0
        self._logs_mtime: float = 0
        self._corpus_mtime: float = 0
        self._seen_sessions: set[str] = (
            {p.name for p in _SESSIONS_DIR.glob("*.json")} if _SESSIONS_DIR.exists() else set()
        )

    def _training_settings(self) -> Any:
        """Live settings snapshot, or None when no provider is wired."""
        if self._settings_provider is None:
            return None
        try:
            return self._settings_provider()
        except Exception as exc:  # noqa: BLE001 — settings must never break training
            logger.warning(
                "AutoTrainer: could not read training settings: %s",
                exc,
                extra={"tag": "TRAIN"},
            )
            return None

    def _effective_threshold(self, settings: Any) -> int:
        """Conversation-count floor for a run.

        The count gate is *not* a Settings-panel control: the panel's 0-1
        "Auto-train threshold" is the data-quality floor
        (``auto_train_quality_threshold``). The count gate stays the
        constructor/env value and the runtime knob at
        ``PATCH /settings/training/auto-train/config?threshold=``; honouring
        the persisted ``auto_train_threshold`` here would silently shadow that
        endpoint with its default of 100.
        """
        return self.threshold

    def start(self) -> None:
        """Start the background monitoring thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        # Sessions present at start are the baseline: only conversations that
        # arrive afterwards count toward the threshold (no boot-time avalanche).
        self._seen_sessions = (
            {p.name for p in _SESSIONS_DIR.glob("*.json")} if _SESSIONS_DIR.exists() else set()
        )
        self._stop_event.clear()
        self._thread = spawn_loop(self._loop, name="auto-trainer", stop=self._stop_event)
        logger.info(
            "AutoTrainer started (threshold=%d, interval=%ds)",
            self.threshold,
            self.interval_s,
            extra={"tag": "TRAIN"},
        )

    def stop(self) -> None:
        """Stop the background monitoring thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info(
            "AutoTrainer stopped",
            extra={"tag": "TRAIN"},
        )

    def _loop(self) -> None:
        """Main monitoring loop — polls every 30s."""
        while not self._stop_event.is_set():
            try:
                self._check_and_train()
            except Exception as e:
                logger.error(
                    "AutoTrainer error: %s",
                    e,
                    exc_info=True,
                    extra={"tag": "TRAIN"},
                )
            self._stop_event.wait(30)

    def _check_and_train(self) -> None:
        """Check if new conversations exist and train if threshold reached."""
        settings = self._training_settings()
        if settings is not None and not getattr(settings, "auto_train", True):
            return

        # Check for new files
        sessions_mtime = self._dir_mtime(_SESSIONS_DIR)
        logs_mtime = self._dir_mtime(_RESPONSE_LOGS_DIR)
        corpus_mtime = self._dir_mtime(_CAPTURED_CORPUS)

        if (
            sessions_mtime == self._sessions_mtime
            and logs_mtime == self._logs_mtime
            and corpus_mtime == self._corpus_mtime
        ):
            return

        # Count conversations that actually arrived since the last poll. The
        # mtime check is the cheap trigger; session files are the unit of work.
        # A log/corpus-only change still counts as one so those sources are not
        # starved, but new session files count individually.
        new_sessions = 0
        if _SESSIONS_DIR.exists():
            names = {p.name for p in _SESSIONS_DIR.glob("*.json")}
            new_sessions = len(names - self._seen_sessions)
            self._seen_sessions |= names
        self._conversation_count += max(new_sessions, 1)

        # New data detected — advance the mtime watermark
        self._sessions_mtime = sessions_mtime
        self._logs_mtime = logs_mtime
        self._corpus_mtime = corpus_mtime

        # Check if we should train. The panel's threshold is authoritative when
        # settings are wired; the constructor value stays as the fallback.
        threshold = self._effective_threshold(settings)
        now = time.time()
        elapsed = now - self._last_train_ts

        if self._conversation_count >= threshold and elapsed >= self.interval_s:
            self._do_train()

    def _do_train(self) -> bool:
        """Extract pairs and spawn training subprocess."""
        from domain.training._internal.pair_extractor import (
            extract_pairs_from_corpus,
            extract_pairs_from_logs,
            extract_pairs_from_sessions,
            write_training_text,
        )

        # Prefer session pairs, fall back to captured corpus, then logs
        settings = self._training_settings()
        pair_limit = self._effective_threshold(settings) * 3
        pairs = extract_pairs_from_sessions(limit=pair_limit, min_length=5)
        if len(pairs) < 5:
            pairs = extract_pairs_from_corpus(limit=pair_limit, min_length=5)
        if len(pairs) < 5:
            pairs = extract_pairs_from_logs(limit=pair_limit, min_length=5)

        if len(pairs) < 5:
            logger.info(
                "AutoTrainer: only %d pairs found (need 5), skipping",
                len(pairs),
                extra={"tag": "TRAIN"},
            )
            self._conversation_count = 0
            return False

        logger.info(
            "AutoTrainer: found %d pairs, starting training",
            len(pairs),
            extra={"tag": "TRAIN"},
        )

        # Write text file
        text_file = write_training_text(pairs)

        # Quality gate: the Settings panel's "Auto-train threshold" is a 0-1
        # data-quality floor; compute_data_quality reports 0-5, so scale x5.
        quality_floor = float(getattr(settings, "auto_train_quality_threshold", 0.0) or 0.0)
        if quality_floor > 0:
            quality = self._text_quality(text_file)
            if quality is not None and quality < quality_floor * 5.0:
                logger.info(
                    "AutoTrainer: data quality %.2f/5 below gate %.2f/5, skipping",
                    quality,
                    quality_floor * 5.0,
                    extra={"tag": "TRAIN"},
                )
                self._conversation_count = 0
                return False

        # Spawn subprocess
        checkpoint_name = f"auto_{int(time.time())}"
        output_dir = _REPO_ROOT / "models" / "auto-training" / checkpoint_name
        output_dir.mkdir(parents=True, exist_ok=True)

        venv_python = _REPO_ROOT / ".venv" / "bin" / "python3"
        # Owned architecture (goal 12): native SloughGPTTrainer, not HF hf_train.
        train_script = _REPO_ROOT / "scripts" / "train_auto_native.py"

        if not venv_python.exists():
            logger.error(
                "AutoTrainer: .venv Python not found",
                extra={"tag": "TRAIN"},
            )
            return False

        t0 = time.time()
        try:
            proc = subprocess.run(
                [
                    str(venv_python),
                    str(train_script),
                    "--data",
                    str(text_file),
                    "--output",
                    str(output_dir),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "2",
                    "--lr",
                    "1e-3",
                    "--max-steps",
                    "50",
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )

            if proc.returncode != 0:
                logger.error(
                    "AutoTrainer subprocess failed: %s",
                    proc.stderr[-500:],
                    extra={"tag": "TRAIN"},
                )
                return False

            try:
                result = json.loads(proc.stdout.strip().split("\n")[-1])
            except (json.JSONDecodeError, IndexError) as e:
                logger.error(
                    "AutoTrainer: invalid JSON from subprocess",
                    extra={
                        "tag": "TRAIN",
                        "error": str(e),
                        "stdout_tail": proc.stdout[-500:] if proc.stdout else "",
                    },
                )
                return False
            elapsed = time.time() - t0

            if result.get("success"):
                self._last_train_ts = time.time()
                self._last_train_loss = result.get("loss", 0)
                self._last_train_checkpoint = checkpoint_name
                self._total_trains += 1
                self._conversation_count = 0

                logger.info(
                    "AutoTrainer: training complete (loss=%.4f, steps=%d, %.1fs)",
                    result.get("loss", 0),
                    result.get("steps", 0),
                    elapsed,
                    extra={"tag": "TRAIN"},
                )

                # Store pairs in MogDB (with quality scoring)
                try:
                    from domain.training._internal.mobile_training_store import get_training_store
                    from domain.training._internal.quality_scorer import score_batch

                    quality_scores = score_batch(pairs)
                    store = get_training_store()
                    store.add_batch(
                        [
                            {
                                "user_msg": p["user_msg"],
                                "assistant_msg": p["assistant_msg"],
                                "session_id": p.get("session_id", ""),
                                "quality": quality_scores[i] if i < len(quality_scores) else 0,
                            }
                            for i, p in enumerate(pairs)
                        ]
                    )
                except Exception as e:
                    logger.warning(
                        "AutoTrainer: failed to store pairs in MogDB: %s",
                        e,
                        extra={"tag": "TRAIN"},
                    )

                # Keep only the configured number of auto-training checkpoints.
                self._prune_checkpoints(getattr(settings, "max_checkpoints", 5))

                # Record the run for adaptive learning when tracking is on.
                if getattr(settings, "enable_tracking", False):
                    self._record_outcome(settings, checkpoint_name, pairs, result, elapsed)

                return True
            else:
                logger.error(
                    "AutoTrainer training failed: %s",
                    result.get("error"),
                    extra={"tag": "TRAIN"},
                )
                return False

        except subprocess.TimeoutExpired:
            logger.error(
                "AutoTrainer: training timed out (300s)",
                extra={"tag": "TRAIN"},
            )
            return False
        except Exception as e:
            logger.error(
                "AutoTrainer: training error: %s",
                e,
                extra={"tag": "TRAIN"},
            )
            return False

    @staticmethod
    def _text_quality(text_file: Path) -> float | None:
        """Average data quality (0-5) of the written corpus, or None if unreadable."""
        try:
            from domain.training._internal.quality_scorer import compute_data_quality

            text = Path(text_file).read_text(encoding="utf-8")
            return float(compute_data_quality(text).get("avg_quality", 0.0))
        except (OSError, ValueError, ImportError) as exc:
            logger.debug(
                "AutoTrainer: could not score corpus quality: %s",
                exc,
                extra={"tag": "TRAIN"},
            )
            return None

    def _prune_checkpoints(self, keep: int) -> None:
        """Delete all but the newest ``keep`` auto-training checkpoints."""
        keep = int(keep or 0)
        if keep <= 0:
            return
        root = _REPO_ROOT / "models" / "auto-training"
        if not root.exists():
            return
        runs = sorted(
            (p for p in root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in runs[keep:]:
            shutil.rmtree(stale, ignore_errors=True)
            logger.info(
                "AutoTrainer: pruned checkpoint %s (keep=%d)",
                stale.name,
                keep,
                extra={"tag": "TRAIN"},
            )

    @staticmethod
    def _record_outcome(
        settings: Any,
        checkpoint_name: str,
        pairs: list[dict[str, Any]],
        result: dict[str, Any],
        elapsed: float,
    ) -> None:
        """Append a TrainingOutcome; tracking failures never fail the run."""
        try:
            from domain.training._internal.outcome_tracker import (
                TrainingOutcome,
                TrainingOutcomeTracker,
            )

            outcome = TrainingOutcome(
                run_id=checkpoint_name,
                timestamp=time.time(),
                dataset="auto-trainer",
                dataset_size=len(pairs),
                model=getattr(settings, "preferred_model", "") or "auto-native",
                method=getattr(settings, "preferred_method", "") or "auto",
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                final_loss=float(result.get("loss", 0.0) or 0.0),
                training_time_s=elapsed,
            )
            TrainingOutcomeTracker().record(outcome)
        except Exception as exc:  # noqa: BLE001 — tracking is best-effort
            logger.warning(
                "AutoTrainer: failed to record training outcome: %s",
                exc,
                extra={"tag": "TRAIN"},
            )

    @staticmethod
    def _dir_mtime(d: Path) -> float:
        """Get latest mtime of a directory's files (or a single file's mtime)."""
        if not d.exists():
            return 0
        if d.is_file():
            return d.stat().st_mtime
        latest = 0.0
        for f in d.iterdir():
            if f.is_file():
                latest = max(latest, f.stat().st_mtime)
        return latest

    def status(self) -> dict[str, Any]:
        """Return current auto-trainer status."""
        session_count = len(list(_SESSIONS_DIR.glob("*.json"))) if _SESSIONS_DIR.exists() else 0
        log_count = (
            len(list(_RESPONSE_LOGS_DIR.glob("*.jsonl"))) if _RESPONSE_LOGS_DIR.exists() else 0
        )
        from domain.training._internal.pair_extractor import count_pairs_in_corpus

        settings = self._training_settings()
        return {
            "enabled": self._thread is not None and self._thread.is_alive(),
            "threshold": self._effective_threshold(settings),
            "interval_s": self.interval_s,
            "pending_conversations": self._conversation_count,
            "total_trains": self._total_trains,
            "auto_train": bool(getattr(settings, "auto_train", True)),
            "quality_threshold": float(
                getattr(settings, "auto_train_quality_threshold", 0.0) or 0.0
            ),
            "max_checkpoints": int(getattr(settings, "max_checkpoints", 5) or 5),
            "tracking": bool(getattr(settings, "enable_tracking", False)),
            "last_train": (
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._last_train_ts))
                if self._last_train_ts > 0
                else None
            ),
            "last_loss": self._last_train_loss,
            "last_checkpoint": self._last_train_checkpoint,
            "session_count": session_count,
            "response_log_count": log_count,
            "captured_count": count_pairs_in_corpus(),
        }


# Global singleton
_auto_trainer: AutoTrainer | None = None


def _live_training_settings() -> Any:
    """Read the user's training settings from the persistent store.

    Kept as a module function so production wires it into the singleton while
    tests that construct ``AutoTrainer`` directly never touch the real file.
    """
    from domain.settings import get_settings

    return get_settings().load().training


def get_auto_trainer() -> AutoTrainer:
    """Get or create the global AutoTrainer singleton."""
    global _auto_trainer
    if _auto_trainer is None:
        _auto_trainer = AutoTrainer(
            threshold=int(os.environ.get("SLO_AUTO_TRAIN_THRESHOLD", "10")),
            interval_s=int(os.environ.get("SLO_AUTO_TRAIN_INTERVAL", "300")),
            settings_provider=_live_training_settings,
        )
    return _auto_trainer


def start_auto_trainer_if_enabled() -> AutoTrainer | None:
    """Start auto-trainer if SLO_AUTO_TRAIN=1. Returns the trainer or None."""
    if os.environ.get("SLO_AUTO_TRAIN", "0") != "1":
        return None
    trainer = get_auto_trainer()
    trainer.start()
    return trainer


def stop_auto_trainer() -> None:
    """Stop the global auto-trainer if running."""
    if _auto_trainer:
        _auto_trainer.stop()


__all__ = [
    "AutoTrainer",
    "get_auto_trainer",
    "start_auto_trainer_if_enabled",
    "stop_auto_trainer",
]

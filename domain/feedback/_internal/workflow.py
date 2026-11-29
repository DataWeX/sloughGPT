"""
Automated Feedback Workflow Manager.

Orchestrates the complete feedback → training pipeline:
- Records feedback and updates adapters automatically
- Scheduled aggregation and pruning
- Periodic training data export
- Health monitoring and stats
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("slo.feedback")

from domain.infrastructure._internal.pugqeep.singleton import ThreadHandle, spawn_loop
from domain.infrastructure._internal.training_pipeline import TrainingDataPipeline, get_pipeline
from domain.shared import find_repo_root

from .database import FeedbackDB, get_feedback_db
from .meta_weights import MetaWeightManager, get_meta_weight_manager
from .online_train import OnlineLoRAUpdater, get_online_lora_updater
from .per_user_lora import PerUserLoRAStore, get_per_user_lora

# Started managers are tracked so teardown can stop every scheduler/
# training thread promptly (L3: stop() was flag-only and nothing called
# it between tests, so scheduler_loop threads leaked for the whole run).
_started_workflows: list[FeedbackWorkflowManager] = []


def started_workflows() -> list[FeedbackWorkflowManager]:
    """Snapshot of started-and-not-stopped managers."""
    return list(_started_workflows)


def stop_all_workflows(timeout: float = 2.0) -> int:
    """Stop every started manager and wait briefly for its threads."""
    stopped = 0
    for mgr in list(_started_workflows):
        mgr.stop()
        for attr in ("_scheduler_thread", "_training_thread"):
            thread = getattr(mgr, attr, None)
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
        stopped += 1
    return stopped


@dataclass
class WorkflowConfig:
    """Configuration for automated feedback workflow."""

    aggregate_interval_minutes: int = 60
    prune_interval_minutes: int = 120
    auto_dpo_interval_minutes: int = 120
    export_interval_hours: int = 24

    health_check_interval_seconds: int = 30
    background_training_interval_seconds: int = 300  # 5 minutes
    background_training_enabled: bool = True

    auto_aggregate_threshold: int = 50
    auto_prune_threshold: int = 100
    min_feedback_for_aggregation: int = 3

    export_format: str = "dpo"
    export_path: str = "data/training_exports"


class FeedbackWorkflowManager:
    """
    Manages the complete automated feedback workflow.

    Runs scheduled tasks for:
    - Periodic aggregation of user adapters
    - Pruning of low-quality adapters
    - Exporting training data
    - Health monitoring
    """

    def __init__(
        self,
        config: WorkflowConfig = None,
        feedback_db: FeedbackDB = None,
        meta_manager: MetaWeightManager = None,
        lora_store: PerUserLoRAStore = None,
        lora_updater: OnlineLoRAUpdater = None,
    ):
        self.config = config or WorkflowConfig()

        self.db = feedback_db or get_feedback_db()
        self.meta_manager = meta_manager or get_meta_weight_manager()

        if lora_store:
            self.lora_store = lora_store
        else:
            self.lora_store = get_per_user_lora()
            self.lora_store.auto_aggregate_threshold = self.config.auto_aggregate_threshold
            self.lora_store.auto_prune_threshold = self.config.auto_prune_threshold
            self.lora_store.min_feedback_for_aggregation = self.config.min_feedback_for_aggregation

        self.lora_updater = lora_updater or get_online_lora_updater()

        self._pipeline: TrainingDataPipeline | None = None

        self._running = False
        self._stop_event = threading.Event()
        self._scheduler_thread: ThreadHandle | None = None
        self._health_thread: threading.Thread | None = None
        self._last_aggregate_time: float = 0
        self._last_prune_time: float = 0
        self._last_export_time: float = 0
        self._last_dpo_time: float = 0
        self._last_rollback_time: float = 0.0
        self._last_health_check: float = 0

        self._new_thumbs_up = 0
        self._auto_train_threshold = 3

        self._stats = {
            "workflow_runs": 0,
            "aggregations_performed": 0,
            "prunes_performed": 0,
            "exports_performed": 0,
            "feedback_recorded": 0,
            "auto_train_steps": 0,
            "dpo_train_steps": 0,
            "dpo_train_rejected": 0,
            "user_adapter_trained": 0,
            "user_adapter_rejected": 0,
            "start_time": None,
        }

    def set_model(self, model, tokenizer):
        """Set the model and tokenizer for auto-training on feedback."""
        self._model = model
        self._tokenizer = tokenizer

    def record_feedback(
        self,
        user_message: str,
        assistant_response: str,
        rating: str,
        conversation_id: str = None,
        quality_score: float = None,
        user_id: str = "default",
    ) -> str:
        """
        Record feedback and trigger automatic updates.

        This is the main entry point - records feedback and
        automatically updates all learning systems:
        1. Meta weights (abstract quality scoring)
        2. Trait weights (context manager configuration)
        3. LoRA updater (online model adaptation)
        4. Per-user adapter store
        """
        feedback_id = self.meta_manager.record_feedback(
            user_message=user_message,
            assistant_response=assistant_response,
            rating=rating,
            conversation_id=conversation_id,
            quality_score=quality_score,
            user_id=user_id,
        )

        # ── Trait weight update (context manager config) ──
        try:
            from domain.context._internal.managers import get_trait_config

            config = get_trait_config()
            config.update_from_feedback(
                rating=rating,
                user_message=user_message,
                response=assistant_response,
            )
        except Exception as e:
            import logging

            logging.getLogger("slo.feedback.workflow").debug("Trait config update failed: %s", e)

        self.lora_updater.add_feedback(
            prompt=user_message,
            response=assistant_response,
            rating=rating,
            quality_score=quality_score,
        )

        self.lora_store.update_adapter(
            user_id=user_id,
            feedback_signal=1.0 if rating == "thumbs_up" else -1.0,
        )

        # ── Training data pipeline — persist conversation for future training ──
        try:
            if self._pipeline is None:
                self._pipeline = get_pipeline()
            self._pipeline.add_conversation(
                session_id=conversation_id or "unknown",
                user_message=user_message,
                assistant_message=assistant_response,
                model="unknown",
                feedback=rating,
            )
        except Exception as e:
            logger.debug("Training pipeline record failed: %s", e)

        self._stats["feedback_recorded"] += 1

        if rating == "thumbs_up":
            self._new_thumbs_up += 1
            if self._new_thumbs_up >= self._auto_train_threshold:
                self._new_thumbs_up = 0
                self._maybe_auto_train()
            self._maybe_train_user_adapter(user_id)

        if rating == "thumbs_down":
            self._maybe_dpo_train()
            self._maybe_train_user_adapter(user_id)

        return feedback_id

    def _benchmark_ppl(self, net, tok) -> float | None:
        """Evaluate perplexity across multiple benchmark phrases."""
        try:
            import numpy as np

            from domain.training._internal.slonet import SloLSTM, tensor

            benchmarks = [
                "the quick brown fox jumps over the lazy dog",
                "hello how are you doing today",
                "artificial intelligence is transforming the world",
                "once upon a time in a faraway land",
                "the future of technology depends on innovation",
                "machine learning models learn from data",
                "natural language processing enables computers to understand text",
                "deep neural networks have many layers of computation",
            ]

            lstm_layers = [l for l in net.layers if isinstance(l, SloLSTM)]
            if not lstm_layers:
                return None
            lstm = lstm_layers[0]

            all_ppls = []
            for benchmark in benchmarks:
                input_ids = tok.encode(benchmark)
                if len(input_ids) < 2:
                    continue

                log_probs = []
                for i in range(len(input_ids) - 1):
                    ctx = np.array([input_ids[: i + 1][-64:]], dtype=np.int64)
                    x = tensor(ctx, requires_grad=False)
                    h = lstm.init_hidden()
                    logits_t, _ = lstm.forward(x, h)
                    l = logits_t.data[0, -1]
                    l = np.where(np.isfinite(l), l, -1e9)
                    ps = np.exp(l - l.max())
                    ps = ps / (ps.sum() + 1e-10)
                    actual = input_ids[i + 1]
                    if actual < len(ps):
                        log_probs.append(np.log(ps[actual] + 1e-10))

                if log_probs:
                    avg_nll = -sum(log_probs) / len(log_probs)
                    all_ppls.append(float(np.exp(avg_nll)))

            if not all_ppls:
                return None
            return float(np.mean(all_ppls))
        except Exception as e:
            logger.warning(
                "workflow: _benchmark_ppl failed",
                extra={
                    "error": str(e),
                },
            )
            return None

    def _snapshot_weights(self, net):
        """Deep copy all model weights for rollback."""
        return {
            str(i): copy.deepcopy(layer.weight.data)
            for i, layer in enumerate(net.layers)
            if hasattr(layer, "weight") and layer.weight is not None
        }

    def _restore_weights(self, net, snapshot):
        """Restore model weights from a snapshot."""
        for i, layer in enumerate(net.layers):
            key = str(i)
            if key in snapshot and hasattr(layer, "weight"):
                layer.weight.data = snapshot[key]

    def _maybe_auto_train(self):
        """Run a mini training step with a quality guard.

        Before training, snapshots model weights and measures perplexity.
        After training, re-measures perplexity. If quality degraded (>5%),
        rolls back the weights and logs the rejection.
        Uses gradient clipping and cosine LR scheduling for stable updates.
        """
        net = getattr(self, "_model", None)
        tok = getattr(self, "_tokenizer", None)
        if net is None or tok is None:
            logger.debug("Auto-train skipped: no model set", extra={"tag": "INFRA"})
            return

        try:
            from domain.training._internal.slonet import (
                SloAdam,
                create_scheduler,
                cross_entropy,
                tensor,
            )

            from .model_health import get_health_monitor
            from .training import FeedbackTrainer

            if not hasattr(tok, "encode"):
                return

            trainer = FeedbackTrainer()
            sft_data = trainer.prepare_sft_data(min_quality=0.5)
            if not sft_data:
                return

            texts = []
            for item in sft_data:
                prompt = (item.get("prompt") or "").strip()
                response = (item.get("response") or "").strip()
                if prompt and response:
                    texts.append(f"user: {prompt}\nassistant: {response}")
            if not texts:
                return

            before_ppl = self._benchmark_ppl(net, tok)
            snapshot = self._snapshot_weights(net)
            texts = texts[:8]
            optimizer = SloAdam(lr=0.0005, max_grad_norm=1.0)
            steps = 0
            total_loss = 0.0
            total_steps = len(texts) * 2 * 4
            scheduler = create_scheduler(
                optimizer, "cosine", total_steps=max(total_steps, 1), warmup_steps=4, min_lr=1e-5
            )

            for _epoch in range(2):
                for text in texts:
                    input_ids = tok.encode(text[:256])
                    if len(input_ids) < 2:
                        continue
                    seq_len = min(len(input_ids) - 1, 64)
                    chunk_size = 16
                    for i in range(0, seq_len, chunk_size):
                        x_chunk = input_ids[i : i + chunk_size]
                        y_chunk = input_ids[i + 1 : i + chunk_size + 1]
                        while len(x_chunk) < chunk_size:
                            x_chunk.append(tok.pad_id)
                        while len(y_chunk) < chunk_size:
                            y_chunk.append(tok.pad_id)
                        x = tensor([[x_chunk]], requires_grad=True)
                        y = tensor([[y_chunk]])
                        lstm = net.layers[1] if len(net.layers) > 1 else net.layers[0]
                        if not hasattr(lstm, "init_hidden"):
                            continue
                        hidden = lstm.init_hidden()
                        logits, _ = lstm.forward(x, hidden)
                        loss = cross_entropy(logits, y.reshape(-1))
                        loss.backward()
                        optimizer.step(net.parameters())
                        scheduler.step()
                        steps += 1
                        total_loss += loss.data[()]

            after_ppl = self._benchmark_ppl(net, tok)
            avg_loss = total_loss / max(steps, 1)
            ppl_delta = None
            rejected = False

            if before_ppl is not None and after_ppl is not None:
                ppl_delta = ((after_ppl - before_ppl) / before_ppl) * 100
                if ppl_delta > 5.0:
                    self._restore_weights(net, snapshot)
                    rejected = True
                    self._last_rollback_time = time.time()
                    logger.warning(
                        "Auto-train rejected: PPL increased %+.1f%% "
                        "(%.1f → %.1f)",
                        ppl_delta,
                        before_ppl,
                        after_ppl,
                        extra={"tag": "INFRA"},
                    )

            self._stats["auto_train_steps"] += 1
            if rejected:
                self._stats.setdefault("auto_train_rejected", 0)
                self._stats["auto_train_rejected"] += 1
                logger.info(
                    "Auto-train rolled back (quality guard): loss=%.4f, "
                    "ppl_delta=%+.1f%%",
                    avg_loss,
                    ppl_delta,
                    extra={"tag": "INFRA"},
                )
            else:
                # The previous message built its f-string conditionally
                # (``... if ppl_delta else ""``) and used an invalid format
                # spec (``{after_ppl:.1f if after_ppl else '?'}``) — whenever
                # ppl_delta was truthy it raised ValueError, which the outer
                # handler turned into "Auto-train skipped". Success now logs.
                if ppl_delta:
                    logger.info(
                        "Auto-trained on feedback: %s steps, loss=%.4f, "
                        "ppl=%s (%+.1f%% vs before)",
                        steps,
                        avg_loss,
                        f"{after_ppl:.1f}" if after_ppl else "?",
                        ppl_delta,
                        extra={"tag": "INFRA"},
                    )
                else:
                    logger.info("", extra={"tag": "INFRA"})

            try:
                monitor = get_health_monitor()
                monitor.set_model(net, tok)
                monitor.run_benchmark()
            except Exception as e:
                logger.debug("Health monitor benchmark failed: %s", e)
        except Exception as e:
            logger.warning("Auto-train skipped: %s", e, extra={"tag": "INFRA"})

    def _maybe_dpo_train(self):
        """Run DPO preference learning on mixed-feedback pairs.

        When both thumbs-up and thumbs-down exist for the same prompt,
        trains the model to prefer the liked response and avoid the disliked one.

        Uses gradient descent on chosen responses + gradient ascent on rejected
        responses, producing the same effect as DPO: chosen probability up,
        rejected probability down. Quality guard prevents degradation.
        Uses gradient clipping and cosine LR scheduling for stable updates.
        """
        net = getattr(self, "_model", None)
        tok = getattr(self, "_tokenizer", None)
        if net is None or tok is None:
            return

        try:
            from domain.training._internal.slonet import (
                SloAdam,
                create_scheduler,
                cross_entropy,
                tensor,
            )

            from .training import FeedbackTrainer

            trainer = FeedbackTrainer()
            pairs = trainer.prepare_dpo_pairs()
            if len(pairs) < 2:
                return

            before_ppl = self._benchmark_ppl(net, tok)
            snapshot = self._snapshot_weights(net)
            pairs = pairs[:6]
            optimizer = SloAdam(lr=0.0003, max_grad_norm=1.0)
            steps = 0
            total_loss = 0.0
            total_steps = len(pairs) * 2 * 4
            scheduler = create_scheduler(
                optimizer, "cosine", total_steps=max(total_steps, 1), warmup_steps=3, min_lr=1e-5
            )

            for pair in pairs:
                chosen_text = f"user: {pair.prompt}\nassistant: {pair.chosen}"
                rejected_text = f"user: {pair.prompt}\nassistant: {pair.rejected}"

                chosen_ids = tok.encode(chosen_text[:256])
                rejected_ids = tok.encode(rejected_text[:256])

                if len(chosen_ids) < 2 or len(rejected_ids) < 2:
                    continue

                def _train_sequence(ids, do_ascent=False):
                    nonlocal steps, total_loss
                    seq_len = min(len(ids) - 1, 64)
                    chunk_size = 16
                    for i in range(0, seq_len, chunk_size):
                        x_chunk = ids[i : i + chunk_size]
                        y_chunk = ids[i + 1 : i + chunk_size + 1]
                        while len(x_chunk) < chunk_size:
                            x_chunk.append(tok.pad_id)
                        while len(y_chunk) < chunk_size:
                            y_chunk.append(tok.pad_id)
                        x = tensor([[x_chunk]], requires_grad=True)
                        y = tensor([[y_chunk]])
                        lstm = net.layers[1] if len(net.layers) > 1 else net.layers[0]
                        if not hasattr(lstm, "init_hidden"):
                            continue
                        hidden = lstm.init_hidden()
                        logits, _ = lstm.forward(x, hidden)
                        loss = cross_entropy(logits, y.reshape(-1))
                        loss.backward()
                        if do_ascent:
                            for p in net.parameters():
                                if p.grad is not None:
                                    p.grad.data = -p.grad.data
                        optimizer.step(net.parameters())
                        scheduler.step()
                        steps += 1
                        total_loss += loss.data[()]

                _train_sequence(chosen_ids, do_ascent=False)
                _train_sequence(rejected_ids, do_ascent=True)

            after_ppl = self._benchmark_ppl(net, tok)
            avg_loss = total_loss / max(steps, 1)
            ppl_delta = None
            rejected = False

            if before_ppl is not None and after_ppl is not None:
                ppl_delta = ((after_ppl - before_ppl) / before_ppl) * 100
                if ppl_delta > 5.0:
                    self._restore_weights(net, snapshot)
                    rejected = True
                    self._last_rollback_time = time.time()
                    logger.warning(
                        "DPO train rejected: PPL increased %+.1f%% (%s -> %s)",
                        ppl_delta,
                        before_ppl,
                        after_ppl,
                        extra={"tag": "INFRA"},
                    )

            self._stats["dpo_train_steps"] = self._stats.get("dpo_train_steps", 0) + 1
            if rejected:
                self._stats["dpo_train_rejected"] = self._stats.get("dpo_train_rejected", 0) + 1
                logger.info(
                    "DPO train rolled back: loss=%.4f, ppl_delta=%+.1f%%",
                    avg_loss,
                    ppl_delta,
                    extra={"tag": "INFRA"},
                )
            else:
                # NOTE: the previous f-string used an invalid format spec
                # (``{after_ppl:.1f if after_ppl else '?'}``) — it raised
                # ValueError on every call, so this success line never logged.
                logger.info(
                    "DPO trained on %s pairs: %s steps, loss=%.4f, ppl=%s",
                    len(pairs),
                    steps,
                    avg_loss,
                    f"{after_ppl:.1f}" if after_ppl else "?",
                    extra={"tag": "INFRA"},
                )
        except Exception as e:
            logger.warning("DPO train skipped: %s", e, extra={"tag": "INFRA"})

    def _do_aggregate(self) -> None:
        """Run adapter aggregation and log the result.

        Calls the per‑user LoRA store to merge the top‑k adapters into a
        single `.soul` checkpoint, runs the evaluation pipeline, and updates the
        workflow stats. Errors are caught and logged so the scheduler never
        crashes.
        """
        try:
            # Use defaults: top‑k 10, min_feedback_count 5, run_eval=True
            result = self.lora_store.aggregate_best_adapters()
            self._stats.setdefault("aggregations_performed", 0)
            self._stats["aggregations_performed"] += 1
            summary = {
                "output_path": result.get("output_path"),
                "sou_checkpoint": result.get("sou_checkpoint"),
                "user_count": result.get("user_count"),
                "total_feedback": result.get("total_feedback"),
                "weights": {k: str(v.shape) for k, v in (result.get("weights") or {}).items()},
                "eval_verdict": (result.get("eval") or {}).get("delta", {}).get("verdict"),
            }
            logger.info(
                "[Workflow] Adapter aggregation completed: %s", summary, extra={"tag": "INFRA"}
            )
        except Exception as e:
            logger.error("[Workflow] Adapter aggregation failed: %s", e, extra={"tag": "INFRA"})

    def _maybe_train_user_adapter(self, user_id: str):
        """Train a per-user adapter using accumulated feedback."""
        from pathlib import Path

        import numpy as np

        net = getattr(self, "_model", None)
        tok = getattr(self, "_tokenizer", None)
        if net is None or tok is None:
            return

        try:
            from domain.training._internal.slonet import (
                SloAdam,
                SloAdapterLayer,
                SloLSTM,
                cross_entropy,
                tensor,
            )

            from .training import FeedbackTrainer

            trainer = FeedbackTrainer()
            sft_data = trainer.prepare_sft_data(min_quality=0.3)
            user_examples = [d for d in sft_data if d.get("user_id", "default") == user_id]
            if not user_examples:
                user_examples = sft_data[:4]
            if not user_examples:
                return

            texts = []
            for item in user_examples:
                prompt = (item.get("prompt") or "").strip()
                response = (item.get("response") or "").strip()
                if prompt and response:
                    texts.append(f"user: {prompt}\nassistant: {response}")
            if not texts:
                return

            dim = getattr(net, "hidden_dim", 768)
            adapter = SloAdapterLayer(dim=dim, rank=8, name=f"adapter_{user_id}")

            lstm_layers = [l for l in net.layers if isinstance(l, SloLSTM)]
            if not lstm_layers:
                return
            lstm = lstm_layers[0]

            before_ppl = self._benchmark_ppl(net, tok)

            texts = texts[:6]
            optimizer = SloAdam(lr=0.001)
            steps = 0
            total_loss = 0.0

            for _epoch in range(3):
                for text in texts:
                    input_ids = tok.encode(text[:192])
                    if len(input_ids) < 2:
                        continue
                    seq_len = min(len(input_ids) - 1, 32)
                    chunk_size = 8
                    for i in range(0, seq_len, chunk_size):
                        x_chunk = input_ids[i : i + chunk_size]
                        y_chunk = input_ids[i + 1 : i + chunk_size + 1]
                        while len(x_chunk) < chunk_size:
                            x_chunk.append(tok.pad_id)
                        while len(y_chunk) < chunk_size:
                            y_chunk.append(tok.pad_id)
                        x = tensor([[x_chunk]], requires_grad=True)
                        y = tensor([[y_chunk]])
                        hidden = lstm.init_hidden()
                        logits, _ = lstm.forward(x, hidden, adapter=adapter)
                        loss = cross_entropy(logits, y.reshape(-1))
                        loss.backward()
                        optimizer.step(adapter.parameters())
                        for p in net.parameters():
                            if p.grad is not None:
                                p.grad = None
                        steps += 1
                        total_loss += loss.data[()]

            after_ppl = self._benchmark_ppl(net, tok)
            avg_loss = total_loss / max(steps, 1)
            ppl_delta = None
            rejected = False

            if before_ppl is not None and after_ppl is not None:
                ppl_delta = ((after_ppl - before_ppl) / before_ppl) * 100
                if ppl_delta > 5.0:
                    rejected = True
                    self._last_rollback_time = time.time()
                    logger.warning(
                        "User adapter rejected: PPL increased %+.1f%%",
                        ppl_delta,
                        extra={"tag": "INFRA"},
                    )

            adapter_path = (
                find_repo_root(Path(__file__).resolve())
                / "data"
                / "user_adapters"
                / f"{user_id}_adapter.npz"
            )
            adapter_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                str(adapter_path),
                down_weight=adapter.down_proj.weight.data,
                up_weight=adapter.up_proj.weight.data,
                dim=dim,
                rank=8,
                user_id=user_id,
                steps=steps,
                loss=avg_loss,
                ppl_delta=ppl_delta or 0.0,
                rejected=rejected,
            )

            if not rejected and hasattr(net, "get_user_adapter"):
                model_adapter = net.get_user_adapter(user_id, dim=dim, rank=8)
                model_adapter.down_proj.weight.data = adapter.down_proj.weight.data.copy()
                model_adapter.up_proj.weight.data = adapter.up_proj.weight.data.copy()
                net._active_user_id = user_id

            self._stats["user_adapter_trained"] = self._stats.get("user_adapter_trained", 0) + 1
            if rejected:
                self._stats["user_adapter_rejected"] = (
                    self._stats.get("user_adapter_rejected", 0) + 1
                )

            status = "rejected" if rejected else "trained"
            logger.info(
                "User adapter %s for %s: %s steps, loss=%.4f",
                status,
                user_id,
                steps,
                avg_loss,
                extra={"tag": "INFRA"},
            )
        except Exception as e:
            logger.warning("User adapter training skipped: %s", e, extra={"tag": "INFRA"})

    def run_scheduled_tasks(self):
        """Execute periodic tasks based on configured intervals.

        - Aggregate adapters every ``aggregate_interval_minutes``.
        - Prune low‑quality adapters every ``prune_interval_minutes``.
        - Export training data every ``export_interval_hours``.

        Updates the ``_last_*`` timestamps so tasks are not run too
        frequently. Errors are caught and logged – the scheduler must never
        abort the workflow.
        """
        now = time.time()
        # Aggregation
        if now - self._last_aggregate_time >= self.config.aggregate_interval_minutes * 60:
            try:
                self._do_aggregate()
                self._last_aggregate_time = now
            except Exception as e:
                logger.error(
                    "[Workflow] Scheduled aggregation failed: %s", e, extra={"tag": "INFRA"}
                )
        # Pruning
        if now - self._last_prune_time >= self.config.prune_interval_minutes * 60:
            try:
                self._do_prune()
                self._last_prune_time = now
            except Exception as e:
                logger.error("[Workflow] Scheduled pruning failed: %s", e, extra={"tag": "INFRA"})
        # Export
        if now - self._last_export_time >= self.config.export_interval_hours * 3600:
            try:
                self._do_export()
                self._last_export_time = now
            except Exception as e:
                logger.error("[Workflow] Scheduled export failed: %s", e, extra={"tag": "INFRA"})
        # DPO training
        if now - self._last_dpo_time >= self.config.auto_dpo_interval_minutes * 60:
            try:
                self._do_dpo()
                self._last_dpo_time = now
            except Exception as e:
                logger.error("[Workflow] Scheduled DPO failed: %s", e, extra={"tag": "INFRA"})

    def _do_prune(self):
        """Perform pruning task."""
        import time as _time

        t0 = _time.monotonic()
        try:
            deleted = self.lora_store.prune_low_quality(
                min_feedback_count=1,
                max_age_days=7,
            )
            elapsed_ms = (_time.monotonic() - t0) * 1000
            if deleted:
                self._stats["prunes_performed"] += 1
                logger.info(
                    "Pruned %d adapters",
                    len(deleted),
                    extra={
                        "tag": "INFRA",
                        "elapsed_ms": round(elapsed_ms, 1),
                    },
                )
        except Exception as e:
            logger.warning("Prune error: %s", e, extra={"tag": "INFRA"})

    def _do_export(self):
        """Perform training data export task."""
        import time as _time

        t0 = _time.monotonic()
        try:
            from pathlib import Path

            export_path = Path(self.config.export_path)
            export_path.mkdir(parents=True, exist_ok=True)

            timestamp = int(time.time())
            filepath = export_path / f"feedback_export_{timestamp}.jsonl"

            self.db.export_feedback_jsonl(str(filepath))
            elapsed_ms = (_time.monotonic() - t0) * 1000
            self._stats["exports_performed"] += 1
            logger.info(
                "Exported training data to %s",
                filepath,
                extra={
                    "tag": "INFRA",
                    "elapsed_ms": round(elapsed_ms, 1),
                },
            )
        except Exception as e:
            logger.warning("Export error: %s", e, extra={"tag": "INFRA"})

    def _do_dpo(self):
        """Run scheduled DPO preference learning on mixed-feedback pairs.

        Invoked by the scheduler when enough thumbs‑down feedback has been
        accumulated. Delegates to the same `_maybe_dpo_train` logic that is
        also triggered on individual thumbs‑down events.
        """
        try:
            self._maybe_dpo_train()
            self._stats["dpo_train_steps"] = self._stats.get("dpo_train_steps", 0) + 1
        except Exception as e:
            logger.error("[Workflow] Scheduled DPO failed: %s", e, extra={"tag": "INFRA"})

    def _health_check(self):
        """Perform health check and run scheduled tasks."""
        try:
            self.run_scheduled_tasks()

            self._stats["workflow_runs"] += 1
            self._last_health_check = time.time()
        except Exception as e:
            logger.warning("Health check error: %s", e, extra={"tag": "INFRA"})

    def _run_background_training(self):
        """Run background training on accumulated feedback.

        Periodically trains the model on feedback data that hasn't been
        used for training yet. This ensures continuous improvement even
        when no new feedback events are happening.
        """
        net = getattr(self, "_model", None)
        tok = getattr(self, "_tokenizer", None)
        if net is None or tok is None:
            return

        try:
            from .training import FeedbackTrainer

            trainer = FeedbackTrainer()
            sft_data = trainer.prepare_sft_data(min_quality=0.4)
            if not sft_data or len(sft_data) < 3:
                return

            last_training = self._stats.get("last_background_training_time", 0)
            recent_data = [d for d in sft_data if d.get("timestamp", 0) > last_training]
            if not recent_data or len(recent_data) < 2:
                return

            logger.info(
                "Background training: %d new feedback items",
                len(recent_data),
                extra={"tag": "INFRA"},
            )

            self._maybe_auto_train()

            self._stats["last_background_training_time"] = time.time()
            self._stats["background_trainings"] = self._stats.get("background_trainings", 0) + 1

        except Exception as e:
            logger.warning("Background training error: %s", e, extra={"tag": "INFRA"})

    def start(self):
        """Start the automated workflow in background threads."""
        if self._running:
            return

        self._running = True
        self._stop_event.clear()
        self._stats["start_time"] = time.time()
        if self not in _started_workflows:
            _started_workflows.append(self)

        def scheduler_loop():
            while not self._stop_event.is_set():
                self._health_check()
                self.run_scheduled_tasks()
                self._stop_event.wait(self.config.health_check_interval_seconds)

        self._scheduler_thread = spawn_loop(
            scheduler_loop, name="feedback-scheduler", stop=self._stop_event
        )

        if self.config.background_training_enabled:

            def background_training_loop():
                while not self._stop_event.is_set():
                    try:
                        self._run_background_training()
                    except Exception as e:
                        logger.error("Background training failed: %s", e, extra={"tag": "INFRA"})
                    self._stop_event.wait(self.config.background_training_interval_seconds)

            self._training_thread = spawn_loop(
                background_training_loop, name="feedback-training", stop=self._stop_event
            )

        logger.info("Started automated feedback workflow", extra={"tag": "INFRA"})

    def stop(self):
        """Stop the automated workflow (promptly: wakes the sleeping loops)."""
        self._running = False
        self._stop_event.set()
        while self in _started_workflows:
            _started_workflows.remove(self)
        logger.info("Stopped automated feedback workflow", extra={"tag": "INFRA"})

    def get_status(self) -> dict[str, Any]:
        """Get current workflow status and statistics."""
        return {
            "running": self._running,
            "stats": self._stats.copy(),
            "pending_thumbs_up": self._new_thumbs_up,
            "auto_train_threshold": self._auto_train_threshold,
            "config": {
                "aggregate_interval_minutes": self.config.aggregate_interval_minutes,
                "prune_interval_minutes": self.config.prune_interval_minutes,
                "export_interval_hours": self.config.export_interval_hours,
                "auto_dpo_interval_minutes": self.config.auto_dpo_interval_minutes,
                "health_check_interval_seconds": self.config.health_check_interval_seconds,
                "background_training_interval_seconds": self.config.background_training_interval_seconds,
                "background_training_enabled": self.config.background_training_enabled,
            },
            "last_runs": {
                "aggregate": self._last_aggregate_time,
                "prune": self._last_prune_time,
                "export": self._last_export_time,
                "dpo": self._last_dpo_time,
                "health_check": self._last_health_check,
                "last_rollback": self._last_rollback_time,
                "background_training": self._stats.get("last_background_training_time", 0),
            },
            "systems": {
                "feedback_db": self.db.get_stats() if hasattr(self.db, "get_stats") else {},
                "meta_weights": self.meta_manager.get_stats()
                if hasattr(self.meta_manager, "get_stats")
                else {},
                "lora_store": self.lora_store.get_stats(),
                "lora_updater": self.lora_updater.get_stats()
                if hasattr(self.lora_updater, "get_stats")
                else {},
            },
        }

    def trigger_aggregate(self) -> dict[str, Any]:
        """Manually trigger aggregation."""
        self._do_aggregate()
        return {"status": "aggregated", "timestamp": time.time()}

    def trigger_prune(self) -> dict[str, Any]:
        """Manually trigger pruning."""
        self._do_prune()
        return {"status": "pruned", "timestamp": time.time()}

    def trigger_export(self) -> dict[str, Any]:
        """Manually trigger export."""
        self._do_export()
        return {"status": "exported", "timestamp": time.time()}


_workflow_manager: FeedbackWorkflowManager | None = None


def get_feedback_workflow(
    config: WorkflowConfig = None,
) -> FeedbackWorkflowManager:
    """Get or create the global feedback workflow manager."""
    global _workflow_manager
    if _workflow_manager is None:
        _workflow_manager = FeedbackWorkflowManager(config=config)
    return _workflow_manager

"""
Training Robustness Tests — error recovery, config validation, concurrent safety.

Tests the training system's resilience: invalid configs, missing files,
error recovery, and thread safety.

Usage:
    scripts/python -m pytest tests/test_training_robustness.py -x -v
"""

import tempfile
import threading
import time
from pathlib import Path

import pytest

DATA_TEXT = "The quick brown fox jumps over the lazy dog. " * 50

FAST_CONFIG = {
    "method": "sft",
    "data_quality_threshold": 0.0,
    "epochs": 1,
    "batch_size": 8,
    "block_size": 32,
    "max_steps": 2,
    "n_embed": 32,
    "n_layer": 2,
    "n_head": 2,
}


def _install_isolated_response_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the response tracker + pair extractor at this test's temp dir."""
    import domain.feedback._internal.response_tracker as tracker_mod
    import domain.training._internal.pair_extractor as pair_mod

    logs = tmp_path / "response_logs"
    monkeypatch.setattr(
        tracker_mod, "_response_tracker", tracker_mod.ResponseTracker(log_dir=str(logs))
    )
    monkeypatch.setattr(pair_mod, "_RESPONSE_LOGS_DIR", logs)


@pytest.fixture(autouse=True)
def _isolated_response_store(tmp_path, monkeypatch):
    """No test in this module may read the machine's real response store."""
    _install_isolated_response_store(tmp_path, monkeypatch)


def test_response_store_isolation_replaces_a_polluted_singleton(tmp_path, monkeypatch):
    """The validating phase must never inherit another test's response store.

    Regression (card 20261121_121420): a worker that had already created the
    global ResponseTracker against the canonical ``data/response_logs`` let
    ``run_full_cycle``'s validating phase read real MogDB pairs ("Extracted 1
    pairs from MogDB") and fail four config tests together on CI only.
    """
    import domain.feedback._internal.response_tracker as tracker_mod

    sentinel = object()
    monkeypatch.setattr(tracker_mod, "_response_tracker", sentinel)
    _install_isolated_response_store(tmp_path, monkeypatch)
    tracker = tracker_mod.get_response_tracker()
    assert tracker is not sentinel
    assert Path(tracker.log_dir).parent == tmp_path


class TestErrorRecovery:
    """Tests that training recovers gracefully from errors."""

    def test_missing_file_returns_error(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        trainer = ComprehensiveTrainer()
        result = trainer.run_full_cycle(
            data_path="/nonexistent/file.txt",
            config=FAST_CONFIG,
        )
        assert not result.success
        assert result.error is not None

    def test_empty_file_returns_error(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("")
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
            assert not result.success

    def test_short_data_returns_error(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("short")
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
            assert not result.success

    def test_result_has_error_message(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        trainer = ComprehensiveTrainer()
        result = trainer.run_full_cycle(
            data_path="/nonexistent/file.txt",
            config=FAST_CONFIG,
        )
        assert result.error is not None
        assert len(result.error) > 0

    def test_result_phases_recorded_on_error(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        trainer = ComprehensiveTrainer()
        result = trainer.run_full_cycle(
            data_path="/nonexistent/file.txt",
            config=FAST_CONFIG,
        )
        assert len(result.phases) > 0

    def test_failed_result_has_duration(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        trainer = ComprehensiveTrainer()
        result = trainer.run_full_cycle(
            data_path="/nonexistent/file.txt",
            config=FAST_CONFIG,
        )
        assert result.total_duration_s >= 0


class TestConfigValidation:
    """Tests that invalid configs are handled properly."""

    def test_invalid_method_uses_default(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(
                data_path=f.name,
                config={**FAST_CONFIG, "method": "invalid_method_xyz"},
            )
            assert result.success

    def test_zero_epochs_handled(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(
                data_path=f.name,
                config={**FAST_CONFIG, "epochs": 0},
            )
            assert result.success

    def test_negative_epochs_handled(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(
                data_path=f.name,
                config={**FAST_CONFIG, "epochs": -1},
            )
            assert result.success

    def test_large_batch_size_handled(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(
                data_path=f.name,
                config={**FAST_CONFIG, "batch_size": 1024},
            )
            assert result.success

    def test_zero_batch_size_handled(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(
                data_path=f.name,
                config={**FAST_CONFIG, "batch_size": 0},
            )
            assert result.success

    def test_missing_config_keys_use_defaults(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(
                data_path=f.name,
                config={"method": "sft"},
            )
            assert result.success

    def test_empty_config_uses_defaults(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(data_path=f.name, config={})
            assert result.success


class TestConcurrentSafety:
    """Tests that training is safe under concurrent access."""

    def test_sequential_runs_are_safe(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            results = []
            for _ in range(3):
                trainer = ComprehensiveTrainer()
                result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
                results.append(result)
            assert all(r.success for r in results)

    def test_thread_safety(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        results = []
        errors = []

        def run_training():
            try:
                with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                    f.write(DATA_TEXT)
                    f.flush()
                    trainer = ComprehensiveTrainer()
                    result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
                    results.append(result)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=run_training) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert len(errors) == 0, f"Thread errors: {errors}"
        assert len(results) == 3
        failed = [r for r in results if not r.success]
        assert not failed, "Failed results: " + " | ".join(
            f"success={r.success} error={r.error!r} phases="
            + str([(p.phase.value, p.success, p.error) for p in (r.phases or [])])
            for r in failed
        )

    def test_multiple_trainers_same_data(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainers = [ComprehensiveTrainer() for _ in range(3)]
            results = [t.run_full_cycle(data_path=f.name, config=FAST_CONFIG) for t in trainers]
            assert all(r.success for r in results)

    def test_outcome_tracker_thread_safety(self):
        from domain.training._internal.outcome_tracker import (
            TrainingOutcome,
            TrainingOutcomeTracker,
        )

        tracker = TrainingOutcomeTracker()
        errors = []

        def record_outcome():
            try:
                for i in range(5):
                    tracker.record(
                        TrainingOutcome(
                            run_id=f"thread_test_{threading.current_thread().name}_{i}",
                            timestamp=time.time(),
                            dataset_size=100,
                            model="test",
                            method="sft",
                            final_loss=1.0,
                        )
                    )
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=record_outcome, name=f"t{i}") for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert len(errors) == 0, f"Thread errors: {errors}"


class TestResultSerialization:
    """Tests that results can be serialized and deserialized."""

    def test_result_to_dict(self):
        from dataclasses import asdict

        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
            result_dict = asdict(result)
            assert isinstance(result_dict, dict)
            assert "run_id" in result_dict
            assert "success" in result_dict

    def test_result_summary_string(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
            summary = result.summary()
            assert isinstance(summary, str)
            assert len(summary) > 0

    def test_phase_results_have_required_fields(self):
        from domain.training._internal.comprehensive_trainer import ComprehensiveTrainer

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(DATA_TEXT)
            f.flush()
            trainer = ComprehensiveTrainer()
            result = trainer.run_full_cycle(data_path=f.name, config=FAST_CONFIG)
            for phase in result.phases:
                assert hasattr(phase, "phase")
                assert hasattr(phase, "success")
                assert hasattr(phase, "duration_s")
                assert phase.duration_s >= 0

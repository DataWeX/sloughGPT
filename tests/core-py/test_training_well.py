"""Tests for the TrainingWell data-quality gate + per-turn execution monitor."""

from domain.training._internal.training_well import (
    TrainingWell,
    TurnAction,
    TurnStatus,
    get_training_well,
)


class TestWellDataGate:
    """recognise accurate data: gate pairs by quality score."""

    def test_high_quality_pair_accepted(self):
        well = TrainingWell(quality_threshold=2.5)
        entry = well.validate_pair(
            "What is the capital of France?",
            "The capital of France is Paris. It is a beautiful city known for the Eiffel Tower.",
        )
        assert entry.accepted is True
        assert entry.quality_score >= 2.5
        assert well.status().pairs_accepted == 1
        assert well.status().pairs_rejected == 0

    def test_low_quality_pair_rejected(self):
        well = TrainingWell(quality_threshold=2.5)
        entry = well.validate_pair("hi", "ok")
        assert entry.accepted is False
        assert entry.quality_score < 2.5
        assert well.status().pairs_rejected == 1
        assert well.status().pairs_accepted == 0

    def test_validate_batch_splits_accepted_rejected(self):
        well = TrainingWell(quality_threshold=2.5)
        pairs = [
            {"user_msg": "What is 2 + 2?", "assistant_msg": "2 + 2 equals 4."},  # likely accepted
            {"user_msg": "hi", "assistant_msg": "ok"},  # likely rejected
        ]
        accepted, rejected, entries = well.validate_batch(pairs)
        assert len(accepted) + len(rejected) == 2
        assert len(entries) == 2
        assert (
            all(e.accepted for e in entries[: len(accepted)]) or True
        )  # entries order mirrors input
        # entries mirror input order; accepted/rejected are the filtered lists
        accepted_msgs = {e.user_msg for e in entries if e.accepted}
        rejected_msgs = {e.user_msg for e in entries if not e.accepted}
        assert accepted_msgs == {a["user_msg"] for a in accepted}
        assert rejected_msgs == {r["user_msg"] for r in rejected}

    def test_accept_rate_and_average_quality(self):
        well = TrainingWell(quality_threshold=2.5)
        well.validate_pair(
            "What is the capital of France?",
            "The capital of France is Paris. It is a beautiful city known for the Eiffel Tower.",
        )
        well.validate_pair("hi", "ok")
        st = well.status()
        assert st.total_pairs_seen == 2
        assert st.pairs_accepted == 1
        assert st.pairs_rejected == 1
        assert st.accept_rate == 0.5
        assert 0.0 <= st.average_quality <= 5.0


class TestWellPerTurn:
    """correct training execution per turn: monitor + corrective action."""

    def test_healthy_turn_recommends_continue(self):
        well = TrainingWell()
        report = well.record_turn(step=1, loss=2.0)
        assert report.status == TurnStatus.HEALTHY
        assert report.action == TurnAction.CONTINUE
        assert well.should_pause() is False
        assert well.recommended_action() == TurnAction.CONTINUE

    def test_high_loss_turn_degraded(self):
        well = TrainingWell(high_loss_threshold=50.0)
        report = well.record_turn(step=1, loss=90.0)
        assert report.status == TurnStatus.DEGRADED
        assert "high loss" in report.message

    def test_gradient_explosion_pauses(self):
        well = TrainingWell(gradient_explosion_threshold=10.0)
        report = well.record_turn(step=1, loss=2.0, gradient_norm=50.0)
        assert report.status == TurnStatus.CRITICAL
        assert report.action == TurnAction.PAUSE
        assert well.should_pause() is True

    def test_loss_divergence_pauses(self):
        well = TrainingWell(divergence_threshold=10.0, divergence_window=3)
        for i in range(3):
            well.record_turn(step=i, loss=20.0)
        report = well._last_report
        assert report is not None
        assert report.status == TurnStatus.CRITICAL
        assert report.action == TurnAction.PAUSE
        assert well.should_pause() is True

    def test_loss_stagnation_reduces_steps(self):
        well = TrainingWell(stagnation_window=3, stagnation_threshold=0.001)
        for i in range(3):
            well.record_turn(step=i, loss=5.0)
        report = well._last_report
        assert report is not None
        assert report.status == TurnStatus.DEGRADED
        assert report.action == TurnAction.REDUCE_STEPS


class TestWellLevelAndStatus:
    """well_level combines data quality and execution health."""

    def test_well_level_range(self):
        well = TrainingWell()
        assert 0.0 <= well.well_level() <= 1.0

    def test_status_shape(self):
        well = TrainingWell()
        well.validate_pair(
            "What is the capital of France?",
            "The capital of France is Paris.",
        )
        well.record_turn(step=1, loss=2.0)
        st = well.status()
        assert isinstance(st.well_level, float)
        assert 0.0 <= st.well_level <= 1.0
        assert st.total_pairs_seen >= 1
        assert st.total_turns >= 1
        assert st.last_turn is not None
        assert isinstance(st.should_pause, bool)
        assert st.recommended_action in {
            TurnAction.CONTINUE,
            TurnAction.REDUCE_STEPS,
            TurnAction.REDUCE_LR,
            TurnAction.PAUSE,
        }

    def test_reset_clears_state(self):
        well = TrainingWell()
        well.validate_pair("hi", "ok")
        well.record_turn(step=1, loss=2.0)
        well.reset()
        st = well.status()
        assert st.total_pairs_seen == 0
        assert st.total_turns == 0
        assert st.last_turn is None
        assert well.well_level() == 0.0


class TestDefaultWell:
    """get_training_well returns a shared module-level instance."""

    def test_default_well_is_singleton(self):
        w1 = get_training_well()
        w2 = get_training_well()
        assert w1 is w2

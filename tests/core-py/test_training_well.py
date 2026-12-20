"""Tests for the environment-agnostic, adversarial TrainingWell."""

from domain.training._internal.training_well import (
    DataEvaluation,
    StateInput,
    TrainingWell,
    TurnAction,
    TurnStatus,
    WellConfig,
    get_training_well,
)


class TestWellDataGate:
    """recognise accurate data: gate items by schema-free quality dimensions."""

    def test_high_quality_pair_accepted(self):
        well = TrainingWell()
        entry = well.validate_pair(
            "What is the capital of France?",
            "The capital of France is Paris. It is a beautiful city known for the Eiffel Tower.",
        )
        assert entry.accepted is True
        assert entry.quality_score >= well.config.quality_threshold
        assert well.status().pairs_accepted == 1
        assert well.status().pairs_rejected == 0

    def test_empty_messages_rejected(self):
        well = TrainingWell()
        entry = well.validate_pair("", "")
        assert entry.accepted is False
        assert entry.quality_score < well.config.quality_threshold
        assert well.status().pairs_rejected == 1

    def test_missing_required_field_rejected(self):
        well = TrainingWell()
        entry = well.validate_pair("some user msg", "")
        assert entry.accepted is False
        assert (
            "low assessment" in entry.reason or entry.quality_score < well.config.quality_threshold
        )

    def test_near_duplicate_rejected(self):
        well = TrainingWell()
        first = well.validate_pair("What is 2 + 2?", "2 + 2 equals 4.")
        assert first.accepted is True
        second = well.validate_pair("What is 2 + 2?", "2 + 2 equals 4.")
        assert second.accepted is False
        assert second.is_duplicate is True

    def test_validate_batch_splits_accepted_rejected(self):
        well = TrainingWell()
        pairs = [
            {"user_msg": "What is 2 + 2?", "assistant_msg": "2 + 2 equals 4."},
            {"user_msg": "", "assistant_msg": ""},
        ]
        accepted, rejected, entries = well.validate_batch(pairs)
        assert len(accepted) + len(rejected) == 2
        assert len(entries) == 2
        accepted_msgs = {e.user_msg for e in entries if e.accepted}
        rejected_msgs = {e.user_msg for e in entries if not e.accepted}
        assert accepted_msgs == {
            (a.get("user_msg") or a.get("user_message") or "") for a in accepted
        }
        assert rejected_msgs == {
            (r.get("user_msg") or r.get("user_message") or "") for r in rejected
        }

    def test_accept_rate_and_average_quality(self):
        well = TrainingWell()
        well.validate_pair(
            "What is the capital of France?",
            "The capital of France is Paris.",
        )
        well.validate_pair("", "")
        st = well.status()
        assert st.total_pairs_seen == 2
        assert st.pairs_accepted == 1
        assert st.pairs_rejected == 1
        assert st.accept_rate == 0.5
        assert 0.0 <= st.average_quality <= 5.0

    def test_evaluate_data_returns_dimension_breakdown(self):
        well = TrainingWell()
        eval_ = well.evaluate_data(
            {"user_message": "q", "corrected_response": "a", "extra": {"nested": 1}},
        )
        assert isinstance(eval_, DataEvaluation)
        assert 0.0 <= eval_.score <= 5.0
        assert {d.name for d in eval_.dimensions} == {
            "completeness",
            "consistency",
            "density",
            "assessment",
            "non_triviality",
        }

    def test_validate_state_dict_agnostic(self):
        well = TrainingWell()
        state = {"server": {"model": {"loaded": False}}, "system": {"findings": []}}
        eval_ = well.validate_state_dict(state)
        assert isinstance(eval_, DataEvaluation)
        # System state with empty findings should still be evaluable (not crash)
        assert 0.0 <= eval_.score <= 5.0

    def test_validate_state_uses_own_structure(self):
        well = TrainingWell()
        # A fully populated StateInput — every surface present.
        state = StateInput(
            ts=1.0,
            server={"model": {"loaded": True}, "inference": {"request_count": 3}},
            training={"running": False, "config": {}},
            system={"findings": [], "findings_count": 0},
        )
        eval_ = well.validate_state(state)
        assert isinstance(eval_, DataEvaluation)
        assert 0.0 <= eval_.score <= 5.0
        dims = {d.name for d in eval_.dimensions}
        assert dims == {"completeness", "consistency", "density", "assessment", "non_triviality"}

    def test_validate_state_missing_surfaces_do_not_penalize(self):
        well = TrainingWell()
        # Only one surface present — completeness is over present surfaces only.
        sparse = StateInput(server={"model": {"loaded": True}})
        eval_ = well.validate_state(sparse)
        assert eval_.accepted is True  # one complete surface → completeness 1.0
        assert eval_.score > 0.0

    def test_validate_state_dict_adapter_matches_validate_state(self):
        d = {"server": {"model": {"loaded": True}}, "system": {"findings_count": 0}}
        via_dict = TrainingWell().validate_state_dict(d)
        via_state = TrainingWell().validate_state(StateInput(**d))
        assert via_dict.score == via_state.score
        assert via_dict.accepted == via_state.accepted

    def test_validate_training_task_required_fields(self):
        well = TrainingWell()
        complete = {
            "max_steps": 100,
            "batch_size": 16,
            "learning_rate": 3e-4,
            "data_path": "experience",
        }
        ok = well.validate_training_task(complete)
        assert ok.accepted is True

        missing = {"max_steps": 100}  # missing batch_size, learning_rate, data_path
        bad = well.validate_training_task(missing)
        assert bad.accepted is False


class TestWellPerTurn:
    """correct training execution per turn: adversarial monitoring + action."""

    def test_healthy_turn_recommends_continue(self):
        well = TrainingWell()
        report = well.record_turn(step=1, loss=2.0)
        assert report.status == TurnStatus.HEALTHY
        assert report.action == TurnAction.CONTINUE
        assert well.should_pause() is False
        assert well.recommended_action() == TurnAction.CONTINUE

    def test_high_loss_turn_degraded(self):
        well = TrainingWell(config=WellConfig(high_loss=50.0))
        report = well.record_turn(step=1, loss=90.0)
        assert report.status == TurnStatus.DEGRADED
        assert "high loss" in report.message
        assert well.should_pause() is False

    def test_gradient_explosion_pauses(self):
        well = TrainingWell(config=WellConfig(gradient_explosion=10.0))
        report = well.record_turn(step=1, loss=2.0, gradient_norm=50.0)
        assert report.status == TurnStatus.CRITICAL
        assert report.action == TurnAction.PAUSE
        assert well.should_pause() is True

    def test_non_finite_loss_pauses(self):
        well = TrainingWell()
        report = well.record_turn(step=1, loss=float("nan"))
        assert report.status == TurnStatus.CRITICAL
        assert report.action == TurnAction.PAUSE
        assert well.should_pause() is True

    def test_loss_divergence_pauses(self):
        well = TrainingWell(config=WellConfig(divergence_window=3, divergence_min_slope=0.0))
        # Increasing loss over the window → positive slope → diverging.
        for i, loss in enumerate((10.0, 15.0, 20.0)):
            well.record_turn(step=i, loss=loss)
        report = well._last_report
        assert report is not None
        assert report.status == TurnStatus.CRITICAL
        assert report.action == TurnAction.PAUSE
        assert well.should_pause() is True

    def test_loss_stagnation_reduces_steps(self):
        well = TrainingWell(config=WellConfig(stagnation_window=3, stagnation_max_variance=1e-4))
        for i in range(3):
            well.record_turn(step=i, loss=5.0)
        report = well._last_report
        assert report is not None
        assert report.status == TurnStatus.DEGRADED
        assert report.action == TurnAction.REDUCE_STEPS

    def test_turn_flags_recorded(self):
        well = TrainingWell(config=WellConfig(gradient_explosion=10.0))
        report = well.record_turn(step=1, loss=2.0, gradient_norm=50.0)
        assert report.flags["gradient_explosion"] is True
        assert report.flags["finite"] is True


class TestWellLevelAndStatus:
    """well_level combines data quality and execution health with confidence."""

    def test_well_level_range(self):
        well = TrainingWell()
        assert 0.0 <= well.well_level() <= 1.0

    def test_confidence_low_until_enough_samples(self):
        well = TrainingWell()
        assert well.confidence() == 0.0
        # One pair, no turns → still zero (turns half of confidence).
        well.validate_pair(
            "What is the capital of France?",
            "The capital of France is Paris.",
        )
        assert well.confidence() == 0.0
        # Enough pairs + turns → full confidence.
        for i in range(5):
            well.validate_pair(f"q{i}", f"a{i}")
            well.record_turn(step=i, loss=2.0)
        assert well.confidence() == 1.0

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
        assert 0.0 <= st.confidence <= 1.0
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
        assert set(st.data_dimension_avg.keys()) == {
            "completeness",
            "consistency",
            "density",
            "assessment",
            "non_triviality",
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
        assert st.pairs_accepted == 0
        assert st.pairs_rejected == 0
        assert well.well_level() == 0.0
        assert well.confidence() == 0.0


class TestDefaultWell:
    """get_training_well returns a shared module-level instance."""

    def test_default_well_is_singleton(self):
        w1 = get_training_well()
        w2 = get_training_well()
        assert w1 is w2

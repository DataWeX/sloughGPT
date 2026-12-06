"""Tests for domain/infrastructure/_internal/health_flow.py — diagnostic pipeline."""

from domain.infrastructure._internal.health_flow import (
    HealthFlowResult,
    Severity,
    _check_errors,
    _check_latency,
    _check_model,
    _check_throughput,
    _check_uptime,
    run_health_flow,
)


class TestCheckErrors:
    def test_no_requests(self):
        d = _check_errors(0, 0)
        assert d.severity == Severity.OK
        assert d.score == 100

    def test_zero_errors(self):
        d = _check_errors(100, 0)
        assert d.severity == Severity.OK
        assert d.score == 100
        assert "All 100" in d.message

    def test_low_error_rate(self):
        d = _check_errors(100, 1)
        assert d.severity == Severity.OK
        assert d.score == 80.0

    def test_moderate_error_rate(self):
        d = _check_errors(100, 3)
        assert d.severity == Severity.CRITICAL
        assert d.score < 50

    def test_high_error_rate(self):
        d = _check_errors(100, 10)
        assert d.severity == Severity.CRITICAL
        assert "failing" in d.message

    def test_rare_error_rate(self):
        d = _check_errors(1000, 5)
        assert d.severity == Severity.OK
        assert "rare" in d.message


class TestCheckLatency:
    def test_no_data(self):
        d = _check_latency(0)
        assert d.severity == Severity.OK
        assert d.score == 100

    def test_fast(self):
        d = _check_latency(100)
        assert d.severity == Severity.OK
        assert "Snappy" in d.message

    def test_moderate(self):
        d = _check_latency(500)
        assert d.severity == Severity.OK

    def test_slow(self):
        d = _check_latency(1200)
        assert d.severity == Severity.CRITICAL

    def test_very_slow(self):
        d = _check_latency(3000)
        assert d.severity == Severity.CRITICAL


class TestCheckThroughput:
    def test_no_data(self):
        d = _check_throughput(0)
        assert d.severity == Severity.INFO

    def test_fast(self):
        d = _check_throughput(40)
        assert d.severity == Severity.OK
        assert "Fast" in d.message

    def test_ok(self):
        d = _check_throughput(15)
        assert d.severity == Severity.OK
        assert "OK" in d.message

    def test_slow(self):
        d = _check_throughput(7)
        assert d.severity == Severity.WARN
        assert "Slow" in d.message

    def test_very_slow(self):
        d = _check_throughput(2)
        assert d.severity == Severity.CRITICAL

    # ── Sample floor + honest label (card 20261119_124725) ────────────

    def test_thin_sample_does_not_earn_very_slow(self):
        """A partial sliding window (< 10 inferences) cannot earn a red verdict.

        Live Phase-1 sample was 6 lifetime inferences / 231 tokens rendering
        CRITICAL "Very slow — 2 tok/s" — too thin a basis for a red badge.
        """
        d = _check_throughput(2, inference_count=6)
        assert d.severity == Severity.INFO
        assert "Warming up" in d.message
        assert "6 generations" in d.message

    def test_full_window_keeps_the_verdict(self):
        """At the full window (10) the CRITICAL verdict stands."""
        d = _check_throughput(2, inference_count=10)
        assert d.severity == Severity.CRITICAL
        assert "Very slow" in d.message

    def test_slow_band_names_the_engine(self):
        """The slow band states the engine's own declared device — honest label."""
        d = _check_throughput(2, inference_count=10, device="cpu")
        assert "Very slow" in d.message
        assert "(cpu inference)" in d.message

    def test_unknown_device_stays_silent(self):
        """No device known (provider absent) → no engine claim in the message."""
        d = _check_throughput(2, inference_count=10)
        assert "Very slow" in d.message
        assert "inference" not in d.message

    def test_thin_sample_defaults_keep_old_behavior(self):
        """Caller that doesn't supply a count (0 = unknown) gets band logic."""
        d = _check_throughput(7)
        assert d.severity == Severity.WARN
        assert "Slow" in d.message

    def test_cpu_engine_at_11_tok_s_is_ok(self):
        """The product call: 11 tok/s is the CPU baseline, not a red verdict.

        The old table scored it 12/CRITICAL while the message said "OK — 11
        tok/s." — one reading, two stories, on the normal CPU deployment.
        """
        d = _check_throughput(11, inference_count=10, device="cpu")
        assert d.severity == Severity.OK
        assert d.score >= 80
        assert d.message.startswith("OK")
        assert "(cpu inference)" in d.message

    def test_message_and_severity_agree_at_every_speed(self):
        """One band table feeds both, so no speed can read two ways."""
        expected = {
            "Fast": Severity.OK,
            "OK": Severity.OK,
            "Slow": Severity.WARN,
            "Very slow": Severity.CRITICAL,
        }
        for device in ("", "cpu", "cuda:0"):
            for tps in (1, 2, 3, 5, 7, 8, 10, 11, 15, 20, 30, 40, 60):
                d = _check_throughput(float(tps), inference_count=10, device=device)
                label = d.message.split(" — ")[0]
                assert d.severity == expected[label], (
                    f"{device or 'unknown'} @ {tps} tok/s: message {label!r} "
                    f"but severity {d.severity.value}"
                )


class TestRunHealthFlow:
    def test_healthy_system(self):
        result = run_health_flow(
            req_count=100,
            err_count=0,
            avg_latency_ms=200,
            tokens_per_sec=30,
            uptime_seconds=3600,
            model_loaded=True,
            model_type="gpt2",
        )
        assert isinstance(result, HealthFlowResult)
        assert result.score >= 80
        assert result.status == "healthy"
        assert result.model_loaded is True
        assert len(result.diagnoses) > 0

    def test_unhealthy_system(self):
        result = run_health_flow(
            req_count=100,
            err_count=50,
            avg_latency_ms=3000,
            tokens_per_sec=1,
            uptime_seconds=60,
            model_loaded=False,
            model_type="",
        )
        assert result.score < 60
        assert result.status in ("unhealthy", "degraded")

    def test_sample_and_device_pass_through(self):
        """run_health_flow forwards the sample floor + device to the verdict."""
        result = run_health_flow(
            req_count=100,
            err_count=0,
            avg_latency_ms=200,
            tokens_per_sec=2,
            uptime_seconds=600,
            model_loaded=True,
            model_type="qwen",
            inference_count=6,
            device="cpu",
        )
        tp = next(d for d in result.diagnoses if d.check == "throughput")
        assert tp.severity == Severity.INFO
        assert "Warming up" in tp.message

    def test_no_model(self):
        result = run_health_flow(
            req_count=10,
            err_count=0,
            avg_latency_ms=100,
            tokens_per_sec=0,
            uptime_seconds=10,
            model_loaded=False,
            model_type="",
        )
        assert result.model_loaded is False

    def test_diagnoses_have_required_fields(self):
        result = run_health_flow(
            req_count=50,
            err_count=2,
            avg_latency_ms=400,
            tokens_per_sec=20,
            uptime_seconds=600,
            model_loaded=True,
            model_type="gpt2",
        )
        for d in result.diagnoses:
            assert hasattr(d, "check")
            assert hasattr(d, "severity")
            assert hasattr(d, "score")
            assert hasattr(d, "message")
            assert isinstance(d.severity, Severity)

    def test_summary_is_string(self):
        result = run_health_flow(
            req_count=0,
            err_count=0,
            avg_latency_ms=0,
            tokens_per_sec=0,
            uptime_seconds=0,
            model_loaded=False,
        )
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0


class TestCheckModel:
    def test_loaded_with_type(self):
        d = _check_model(True, "gpt2")
        assert d.severity == Severity.OK
        assert d.score == 100
        assert "gpt2 loaded" in d.message

    def test_loaded_without_type(self):
        d = _check_model(True, "")
        assert d.severity == Severity.OK
        assert d.message == "Model loaded."

    def test_not_loaded(self):
        d = _check_model(False, "")
        assert d.severity == Severity.WARN
        assert d.score == 40
        assert "No model loaded" in d.message


class TestCheckUptime:
    def test_hours(self):
        d = _check_uptime(7200)
        assert d.severity == Severity.OK
        assert "Up 2.0h" in d.message

    def test_minutes(self):
        d = _check_uptime(120)
        assert "Up 2m" in d.message

    def test_warming(self):
        d = _check_uptime(30)
        assert d.message == "Warming up."

    def test_just_booted(self):
        d = _check_uptime(5)
        assert d.message == "Just booted."

"""
Tests for the health router endpoints.

Unlike other router tests, this module registers only the health router
(not all routers) to avoid pulling in heavy dependencies (transformers,
torch, peft) that would slow test startup to >10s.
"""

from fastapi.testclient import TestClient
from routers.health import router as health_router

from apps.api.server.main import app as _app

# Register only the health router so tests start fast.
_app.include_router(health_router)
client = TestClient(_app)


class TestHealthRouter:
    """Tests for /health/* endpoints."""

    def _data(self, resp):
        body = resp.json()
        return body.get("data", body)

    def test_basic_health(self):
        """GET /health returns status, timestamp, model info."""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = self._data(resp)
        assert data["status"] in ("healthy", "degraded", "unhealthy")
        assert "timestamp" in data
        assert "model_loaded" in data
        assert "inference_count" in data

    def test_liveness(self):
        """GET /health/live returns status: alive."""
        resp = client.get("/health/live")
        assert resp.status_code == 200
        assert self._data(resp)["status"] == "alive"

    def test_readiness(self):
        """GET /health/ready returns status."""
        resp = client.get("/health/ready")
        assert resp.status_code == 200
        data = self._data(resp)
        assert "status" in data

    def test_detailed_health_structure(self):
        """GET /health/detailed returns system metrics."""
        resp = client.get("/health/detailed")
        assert resp.status_code == 200
        data = self._data(resp)
        assert "status" in data
        assert "uptime_seconds" in data
        assert "timestamp" in data
        assert "system" in data
        assert isinstance(data["system"], dict)
        assert "cpu_percent" in data["system"]
        assert "memory_percent" in data["system"]
        assert "model_loaded" in data
        assert "inference" in data

    def test_detailed_health_process_metrics(self):
        """GET /health/detailed includes real process metrics."""
        data = self._data(client.get("/health/detailed"))
        system = data["system"]
        assert "threads" in system
        assert system["threads"] >= 1
        assert "gc_gen0" in system
        assert "gc_gen1" in system
        assert "gc_gen2" in system
        assert "rss_mb" in system
        assert system["rss_mb"] > 0

    def test_detailed_health_records_trend_snapshots(self):
        """Each cache rebuild records a health + memory trend point."""
        from controllers.health import HealthController

        from domain.infrastructure.server_state import get_server_state

        hc = HealthController()
        # Reset the trend throttle so the first call records
        get_server_state()._last_trend_ts = 0.0
        hc._cache_time = 0.0
        d1 = hc.get_detailed_health()
        assert len(d1["health_history"]) >= 1
        assert len(d1["memory_history"]) >= 1

        # Force both the controller cache and the trend throttle open so
        # the next call rebuilds and records again.
        get_server_state()._last_trend_ts = 0.0
        hc._cache_time = 0.0
        d2 = hc.get_detailed_health()
        assert len(d2["health_history"]) > len(d1["health_history"])
        assert len(d2["memory_history"]) > len(d1["memory_history"])

    def test_health_stream_envelope_shape(self):
        """SSE stream emits a standard envelope with real fields, not a nested envelope."""
        import asyncio
        import json

        from routers.health import HealthRouter

        class _Req:
            async def is_disconnected(self):
                return False

        async def _read_first():
            resp = await HealthRouter().health_stream(_Req())
            gen = resp.body_iterator
            try:
                async for chunk in gen:
                    return chunk
            finally:
                await gen.aclose()
            return None

        raw = asyncio.run(_read_first())
        assert raw is not None
        assert raw.startswith("data: ")
        envelope = json.loads(raw[6:].strip())
        assert envelope["stream"] == "health"
        assert envelope["phase"] == "HEALTH"
        data = envelope["data"]
        # Real snapshot fields live directly under data — no nested envelope.
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)
        assert "health_status" in data
        assert "cpu_percent" in data
        assert "requests_per_minute" in data
        assert "total_tokens" in data
        assert "avg_tokens_per_request" in data
        assert "model_metrics" in data
        assert isinstance(data["model_metrics"], list)
        assert "path_latencies" in data
        assert isinstance(data["path_latencies"], list)
        assert "recent_errors" in data
        assert isinstance(data["recent_errors"], list)
        assert "model_events" in data
        assert isinstance(data["model_events"], list)
        assert "rate_violations" in data
        assert isinstance(data["rate_violations"], list)
        assert "health_history" in data
        assert isinstance(data["health_history"], list)
        assert "memory_history" in data
        assert isinstance(data["memory_history"], list)
        assert "data" not in data
        # Startup fields — the StartupOverlay depends on these to clear.
        assert "startup_stage" in data
        assert isinstance(data["startup_stage"], str)
        assert "startup_stage_value" in data
        assert "startup_elapsed" in data
        assert "startup_model_progress" in data
        assert "startup_hooks" in data
        assert isinstance(data["startup_hooks"], dict)
        assert "startup_progress" in data
        assert isinstance(data["startup_progress"], dict)

    def test_startup_progress(self):
        """GET /health/startup-progress returns phase."""
        resp = client.get("/health/startup-progress")
        assert resp.status_code == 200
        data = self._data(resp)
        assert "step" in data or "phase" in data

    def test_debug_info(self):
        """GET /health/debug returns debug snapshot."""
        resp = client.get("/health/debug")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, dict)

    def test_all_health_endpoints_respond_without_crash(self):
        """All health endpoints return 200 without crashing."""
        for path in (
            "/health",
            "/health/live",
            "/health/ready",
            "/health/detailed",
            "/health/startup-progress",
            "/health/debug",
        ):
            resp = client.get(path)
            assert resp.status_code == 200, f"{path} returned {resp.status_code}"

    def test_detailed_health_has_kv_sessions(self):
        """GET /health/detailed includes a kv_sessions block."""
        data = self._data(client.get("/health/detailed"))
        assert "kv_sessions" in data
        assert isinstance(data["kv_sessions"], dict)
        assert "enabled" in data["kv_sessions"]

    def test_basic_health_kv_sessions_disabled_by_default(self):
        """Without a slonet provider, kv_sessions stays out of basic health."""
        data = self._data(client.get("/health"))
        assert data.get("kv_sessions") is None

    def test_basic_health_kv_sessions_reflects_provider(self):
        """A provider exposing session_stats surfaces stats in /health."""
        from domain.models._internal.provider import register_provider

        class _FakeProvider:
            def session_stats(self):
                return {
                    "active_sessions": 2,
                    "cached_tokens": 128,
                    "ttl_seconds": 3600.0,
                }

        register_provider("slonet-native", _FakeProvider())
        try:
            data = self._data(client.get("/health"))
            kv = data.get("kv_sessions")
            assert kv is not None
            assert kv["enabled"] is True
            assert kv["active_sessions"] == 2
            assert kv["cached_tokens"] == 128
        finally:
            from domain.models._internal.provider import _providers

            _providers.pop("slonet-native", None)

    def test_model_health(self):
        """GET /health/model returns model health status."""
        resp = client.get("/health/model")
        assert resp.status_code == 200
        data = self._data(resp)
        assert "status" in data

    def test_health_summary(self):
        """GET /health/summary returns aggregated health info."""
        resp = client.get("/health/summary")
        assert resp.status_code == 200
        data = self._data(resp)
        assert "status" in data
        assert "score" in data
        assert "diagnoses" in data

    def test_services_health(self):
        """GET /health/services returns service status."""
        resp = client.get("/health/services")
        assert resp.status_code == 200
        data = self._data(resp)
        assert isinstance(data, dict)

    def test_all_endpoints_with_model_health(self):
        """All health endpoints return 200."""
        for path in (
            "/health",
            "/health/live",
            "/health/ready",
            "/health/detailed",
            "/health/startup-progress",
            "/health/debug",
            "/health/model",
            "/health/summary",
            "/health/services",
        ):
            resp = client.get(path)
            assert resp.status_code == 200, f"{path} returned {resp.status_code}"


class TestHealthVerdictIsOneOpinion:
    """/health and /health/detailed must not tell two stories.

    The defect: `get_basic_health` seeded `"status": "healthy"` as a literal,
    while `/health/detailed` derived its status from the lifecycle. A server
    still parked in `init` answered `"healthy"` to the operator-facing
    endpoint and `"init"` to the detailed one. Each half looked reasonable on
    its own; only a consumer asking both at once could see the disagreement.

    The composite score made it worse rather than catching it: it is computed
    from request/latency/throughput counters, which on a freshly booted server
    are *absent rather than bad*, so it scored 92/"healthy" for a process that
    had never reached RUNNING. A score that cannot see the lifecycle must not
    be the thing that declares health.
    """

    def _data(self, resp):
        body = resp.json()
        return body.get("data", body)

    def test_lifecycle_gates_the_verdict_even_when_the_score_glows(self):
        """Not running -> degraded, whatever the score says."""
        from controllers.health import _derive_verdict

        glowing = {"score": 92, "status": "healthy"}
        parked = {"phase": "init", "is_running": False}

        assert _derive_verdict(parked, glowing) == "degraded", (
            "a process that never reached RUNNING cannot be healthy, however "
            "good its counters look — absence of traffic is not health"
        )

    def test_running_takes_the_weighted_score(self):
        from controllers.health import _derive_verdict

        running = {"phase": "running", "is_running": True}

        assert _derive_verdict(running, {"status": "healthy"}) == "healthy"
        assert _derive_verdict(running, {"status": "degraded"}) == "degraded"
        assert _derive_verdict(running, {"status": "unhealthy"}) == "unhealthy"

    def test_verdict_is_always_in_the_documented_vocabulary(self):
        """Whatever the inputs, an agent gets one of the three known words."""
        from controllers.health import _derive_verdict

        for lifecycle in (
            {},
            {"phase": "init", "is_running": False},
            {"phase": "running", "is_running": True},
            {"phase": "draining", "is_running": True},
        ):
            for score in ({}, {"status": None}, {"status": "healthy"}):
                verdict = _derive_verdict(lifecycle, score)
                assert verdict in ("healthy", "degraded", "unhealthy"), (
                    f"unexpected verdict {verdict!r} for {lifecycle} / {score}"
                )

    def test_both_endpoints_agree(self):
        """The regression test proper: one process, one verdict."""
        basic = self._data(client.get("/health"))
        detailed = self._data(client.get("/health/detailed"))

        assert basic["status"] == detailed["status"], (
            f"/health said {basic['status']!r} while /health/detailed said "
            f"{detailed['status']!r} for the same process"
        )

    def test_basic_health_carries_the_score_and_its_reasoning(self):
        """A verdict an agent cannot interrogate can only be alerted on."""
        data = self._data(client.get("/health"))

        score = data.get("health_score")
        assert isinstance(score, dict), "basic /health must expose health_score"
        assert "score" in score and "status" in score


class TestLifecycleTruthComesFromTheBootPath:
    """The verdict must gate on the state this process actually reaches.

    `_get_lifecycle_info` used to read the legacy lifecycle manager, which
    only the embeddable instance starts. The API process boots through the
    staged loader, so the manager stayed in `init` forever and `/health`
    answered `degraded` even on a fully ready server — the gate was
    permanently false, and it could not tell "still starting" from "sick".
    """

    @staticmethod
    def _staged(stage_value, stage):
        from unittest.mock import MagicMock

        loader = MagicMock()
        loader.get_status.return_value = {
            "stage": stage,
            "stage_value": stage_value,
            "elapsed_seconds": 12.5,
        }
        return loader

    def test_booting_is_starting_not_running(self):
        from unittest.mock import patch

        import infrastructure.staged_loader as staged_loader
        from controllers.health import _get_lifecycle_info

        with patch.object(
            staged_loader, "get_staged_loader", return_value=self._staged(1, "critical")
        ):
            info = _get_lifecycle_info()

        assert info["phase"] == "starting"
        assert info["is_running"] is False

    def test_ready_stage_is_running(self):
        from unittest.mock import patch

        import infrastructure.staged_loader as staged_loader
        from controllers.health import _get_lifecycle_info

        with patch.object(
            staged_loader, "get_staged_loader", return_value=self._staged(2, "ready")
        ):
            info = _get_lifecycle_info()

        assert info["phase"] == "ready"
        assert info["is_running"] is True


class TestHealthStreamCarriesTheVerdict:
    """/health/stream is the view StatusBar and the banner consume.

    It published only the composite score, so the live view stayed green
    ("healthy", 87) while `/health` answered `degraded` with
    "Starting — phase=…". Same process, two stories — the same defect the
    verdict function exists to prevent, one layer up the wire.
    """

    def test_snapshot_carries_the_verdict_not_just_the_score(self):
        from unittest.mock import MagicMock

        from routers.health import HealthRouter

        ctrl = MagicMock()
        ctrl.get_detailed_health.return_value = {
            "status": "degraded",
            "status_message": "Starting — phase=starting, profile=full.",
            "lifecycle": {"phase": "starting", "is_running": False},
            "health_score": {"score": 87, "status": "healthy", "summary": "Qwen: OK."},
            "startup_progress": {"stage": "critical", "stage_value": 1},
        }

        snap = HealthRouter()._build_health_snapshot(ctrl)
        data = snap["data"]

        assert data["health_status"] == "healthy", "the score's own reading stays available"
        assert data["status"] == "degraded", "the verdict must ride the stream"
        assert data["status_message"].startswith("Starting")
        assert data["lifecycle"]["is_running"] is False

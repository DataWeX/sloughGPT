"""
Server tests for the training router (router.py) — advisor, monitor, log,
checkpoints, stop routes projected via create_router.

Covers routes that were missing from docs/routers.md truth-up:
  GET /training/recommend, GET /training/trends,
  GET /monitor, GET /monitor/alerts, GET /monitor/metrics,
  GET /monitor/reset, GET /monitor/resources
plus key utility routes: GET /training/log, GET /training/checkpoints.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from infrastructure.exception_handlers import register_all_handlers

import apps.api.server.training.router as training_router_module
from apps.api.server.training.jobs import training_jobs


@pytest.fixture
def client():
    training_jobs.clear()
    app = FastAPI()
    register_all_handlers(app)
    app.include_router(training_router_module.router)
    yield TestClient(app, raise_server_exceptions=False)
    training_jobs.clear()


# ── /training/recommend (advisor) ──────────────────────────────────────────

class TestTrainingRecommend:
    @patch("domain.training.engine.get_training_engine")
    def test_recommend_returns_advisor_payload(self, mock_engine, client):
        engine = mock_engine.return_value
        rec = MagicMock()
        rec.learning_rate = 3e-4
        rec.batch_size = 32
        rec.epochs = 20
        rec.warmup_steps = 50
        rec.early_stopping_patience = 5
        rec.reason = "Medium dataset: standard training configuration"
        rec.confidence = 0.8
        engine.recommend_training_config.return_value = rec
        engine.get_training_tips.return_value = ["Training looks healthy. Keep going!"]

        resp = client.get("/training/recommend")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        data = body["data"]
        assert data["dataset_size"] == 0
        assert data["recommendation"]["learning_rate"] == 3e-4
        assert data["recommendation"]["batch_size"] == 32
        assert data["recommendation"]["epochs"] == 20
        assert data["tips"] == ["Training looks healthy. Keep going!"]

    @patch("domain.training.engine.get_training_engine")
    def test_recommend_with_dataset_path(self, mock_engine, client):
        engine = mock_engine.return_value
        rec = MagicMock()
        rec.learning_rate = 1e-4
        rec.batch_size = 8
        rec.epochs = 10
        rec.warmup_steps = 10
        rec.early_stopping_patience = 3
        rec.reason = "Small dataset: moderate reduction in learning rate"
        rec.confidence = 0.7
        engine.recommend_training_config.return_value = rec
        engine.get_training_tips.return_value = []

        resp = client.get("/training/recommend?dataset_path=/abs/path/data.jsonl&method=finetune")

        assert resp.status_code == 200
        engine.recommend_training_config.assert_called_once_with(
            dataset_size=0, method="finetune", avg_quality=None
        )


# ── /training/trends ───────────────────────────────────────────────────────

class TestTrainingTrends:
    @patch("domain.training.engine.get_training_engine")
    def test_trends_returns_runs_and_summary(self, mock_engine, client):
        engine = mock_engine.return_value
        outcome = MagicMock()
        outcome.model = "sloughgpt"
        outcome.dataset = ""
        outcome.quality_score = 4.5
        outcome.final_loss = 0.5
        outcome.training_time_s = 100
        outcome.converged = True
        outcome.early_stopped = False
        outcome.perplexity = 1.2
        engine.load_outcomes.return_value = [outcome]

        resp = client.get("/training/trends")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        data = body["data"]
        assert len(data["runs"]) == 1
        assert data["runs"][0]["model"] == "sloughgpt"
        assert data["summary"]["total_runs"] == 1
        assert data["summary"]["best_quality"] == 4.5


# ── /monitor ───────────────────────────────────────────────────────────────

class TestMonitorStatus:
    @patch("domain.training.engine.get_training_engine")
    def test_monitor_status(self, mock_engine, client):
        engine = mock_engine.return_value
        monitor = MagicMock()
        monitor.get_status.return_value = {
            "active_jobs": 0,
            "alerts": [],
            "metrics_history": [],
        }
        engine.get_training_monitor.return_value = monitor

        resp = client.get("/monitor")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["active_jobs"] == 0


# ── /monitor/alerts ────────────────────────────────────────────────────────

class TestMonitorAlerts:
    @patch("domain.training.engine.get_training_engine")
    def test_monitor_alerts(self, mock_engine, client):
        engine = mock_engine.return_value
        monitor = MagicMock()
        alert = MagicMock()
        alert.to_dict.return_value = {"id": "a1", "severity": "warning", "message": "high loss"}
        monitor.get_alerts.return_value = [alert]
        engine.get_training_monitor.return_value = monitor
        engine.alert_severity.return_value = "warning"

        resp = client.get("/monitor/alerts?severity=warning&limit=10")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        data = body["data"]
        assert len(data["alerts"]) == 1
        assert data["total"] == 1


# ── /monitor/metrics ───────────────────────────────────────────────────────

class TestMonitorMetrics:
    @patch("domain.training.engine.get_training_engine")
    def test_monitor_metrics(self, mock_engine, client):
        engine = mock_engine.return_value
        monitor = MagicMock()
        metric = MagicMock()
        metric.to_dict.return_value = {"step": 1, "loss": 0.5}
        monitor.get_metrics_history.return_value = [metric]
        engine.get_training_monitor.return_value = monitor

        resp = client.get("/monitor/metrics?limit=5")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        data = body["data"]
        assert len(data["metrics"]) == 1
        assert data["total"] == 1


# ── /monitor/reset ─────────────────────────────────────────────────────────

class TestMonitorReset:
    @patch("domain.training.engine.get_training_engine")
    def test_monitor_reset(self, mock_engine, client):
        engine = mock_engine.return_value
        monitor = MagicMock()
        engine.get_training_monitor.return_value = monitor

        resp = client.post("/monitor/reset")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["message"] == "Monitor reset"
        monitor.reset.assert_called_once()


# ── /monitor/resources ─────────────────────────────────────────────────────

class TestMonitorResources:
    @patch("domain.training.engine.get_training_engine")
    def test_monitor_resources(self, mock_engine, client):
        engine = mock_engine.return_value
        monitor = MagicMock()
        monitor.check_resources.return_value = {
            "cpu_percent": 45.0,
            "memory_percent": 60.0,
            "gpu": {"backend": None},
        }
        engine.get_training_monitor.return_value = monitor

        resp = client.get("/monitor/resources")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["cpu_percent"] == 45.0


# ── /training/log ──────────────────────────────────────────────────────────

class TestTrainingLog:
    @patch("domain.training.engine.get_training_engine")
    def test_training_log(self, mock_engine, client):
        engine = mock_engine.return_value
        engine.get_log = AsyncMock(return_value=["line1", "line2"])

        resp = client.get("/training/log")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["lines"] == ["line1", "line2"]
        assert body["data"]["total"] == 2


# ── /training/checkpoints ──────────────────────────────────────────────────

class TestTrainingCheckpoints:
    @patch("domain.training.engine.get_training_engine")
    def test_list_checkpoints(self, mock_engine, client):
        engine = mock_engine.return_value
        engine.list_stored_checkpoints = AsyncMock(return_value=["ckpt_1", "ckpt_2"])

        resp = client.get("/training/checkpoints")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"] == ["ckpt_1", "ckpt_2"]


# ── /training/stop ─────────────────────────────────────────────────────────

class TestTrainingStop:
    @patch("apps.api.server.training.sse_stream.stop_all_training")
    def test_training_stop(self, mock_stop, client):
        mock_stop.return_value = {"status": "stopped", "jobs": 0}

        resp = client.post("/training/stop")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["status"] == "stopped"
        mock_stop.assert_called_once()


# ── /training/finetuned-models ─────────────────────────────────────────────

class TestFinetunedModels:
    @patch("apps.api.server.training.router._finetuned_dir")
    def test_list_finetuned_models(self, mock_dir, client, tmp_path):
        mock_dir.return_value = tmp_path
        (tmp_path / "model_1").mkdir()
        (tmp_path / "model_2").mkdir()

        resp = client.get("/training/finetuned-models")

        assert resp.status_code == 200
        body = resp.json()
        names = [m["name"] for m in body["models"]]
        assert "model_1" in names
        assert "model_2" in names


# ── Recovery routes ────────────────────────────────────────────────────────

class TestRecovery:
    @patch("domain.training.engine.get_training_engine")
    def test_recovery_check(self, mock_engine, client):
        from apps.api.server.training.job_store import get_job_store

        with patch("apps.api.server.training.router.get_job_store") as mock_store:
            store = mock_store.return_value
            store.detect_crashed_jobs.return_value = []

            resp = client.get("/recovery/check")

            assert resp.status_code == 200
            body = resp.json()
            assert body["detected_crashes"] == 0

    @patch("domain.training.engine.get_training_engine")
    def test_recovery_recoverable(self, mock_engine, client):
        with patch("apps.api.server.training.router.get_job_store") as mock_store:
            store = mock_store.return_value
            store.get_recoverable_jobs.return_value = []

            resp = client.get("/recovery/recoverable")

            assert resp.status_code == 200
            body = resp.json()
            assert body["count"] == 0

    @patch("domain.training.engine.get_training_engine")
    def test_recovery_stats(self, mock_engine, client):
        with patch("apps.api.server.training.router.get_job_store") as mock_store:
            store = mock_store.return_value
            store.get_stats.return_value = {}
            store.detect_crashed_jobs.return_value = []
            store.get_recoverable_jobs.return_value = []

            resp = client.get("/recovery/stats")

            assert resp.status_code == 200
            body = resp.json()
            assert "crashed_jobs" in body


# ── Checkpoint sub-routes ──────────────────────────────────────────────────

class TestCheckpointSubRoutes:
    @patch("domain.training.engine.get_training_engine")
    def test_delete_checkpoint(self, mock_engine, client):
        engine = mock_engine.return_value
        engine.is_valid_ckpt_name.return_value = True
        engine.delete_checkpoint = AsyncMock(return_value=True)

        resp = client.delete("/training/checkpoints/ckpt_1")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["deleted"] is True

    @patch("domain.training.engine.get_training_engine")
    def test_checkpoint_info(self, mock_engine, client):
        engine = mock_engine.return_value
        engine.is_valid_ckpt_name.return_value = True
        engine.checkpoint_info = AsyncMock(return_value={"name": "ckpt_1", "size": 100})

        resp = client.get("/training/checkpoints/ckpt_1/info")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["data"]["name"] == "ckpt_1"


# ── Metrics export ─────────────────────────────────────────────────────────

class TestMetricsExport:
    @patch("domain.training.engine.get_training_engine")
    def test_metrics_export(self, mock_engine, client):
        engine = mock_engine.return_value
        engine.get_all_checkpoint_data = AsyncMock(return_value=[])

        resp = client.get("/training/metrics/export")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/json"
        assert "training-metrics.json" in resp.headers.get("content-disposition", "")

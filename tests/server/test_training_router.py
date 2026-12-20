"""
Server tests for the training router (router.py) — advisor, monitor, log,
checkpoints, stop routes projected via create_router.

Covers routes that were missing from docs/routers.md truth-up:
  GET /training/recommend, GET /training/trends,
  GET /monitor, GET /monitor/alerts, GET /monitor/metrics,
  GET /monitor/reset, GET /monitor/resources
plus key utility routes: GET /training/log, GET /training/checkpoints,
and the /training/status, /training/control/* and /training/jobs*
sub-router surfaces projected through route() in control.py and jobs_api.py.
"""

from __future__ import annotations

import time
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


# ── /training/status and /training/control/* (control.py) ──────────────────

def _make_job(job_id="job_1", status="completed", checkpoint=None, **extra):
    """Seed a tracker job with the shape _job_summary projects."""
    job = {
        "id": job_id,
        "name": f"job_{job_id}",
        "status": status,
        "model": "test-model",
        "dataset": "test-dataset",
        "progress": 100,
        "checkpoint": checkpoint,
        "updated_at": time.time(),
    }
    job.update(extra)
    return job


class TestControlRoutes:
    @patch("apps.api.server.training.control.get_training_controller")
    def test_status(self, mock_controller, client):
        controller = mock_controller.return_value
        controller.get_status.return_value = {"state": "idle", "current_job_id": None}

        resp = client.get("/training/status")

        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == "idle"
        assert body["running_jobs"] == []
        assert body["total_tracked_jobs"] == 0

    @patch("apps.api.server.training.control.get_training_controller")
    def test_start_when_idle(self, mock_controller, client):
        controller = mock_controller.return_value
        controller.is_running.return_value = False
        controller.is_paused.return_value = False
        controller.get_status.return_value = {"state": "idle"}

        resp = client.post("/training/control/start")

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["message"] == "Ready to start training"

    @patch("apps.api.server.training.control.get_training_controller")
    def test_start_when_running(self, mock_controller, client):
        controller = mock_controller.return_value
        controller.is_running.return_value = True
        controller.get_status.return_value = {"state": "running"}

        resp = client.post("/training/control/start")

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is False
        assert "already running" in body["message"]

    @patch("apps.api.server.training.control.get_training_controller")
    def test_pause_resume_stop_reset(self, mock_controller, client):
        controller = mock_controller.return_value
        controller.pause.return_value = {"success": True}
        controller.resume.return_value = {"success": True}
        controller.stop.return_value = {"success": True}
        controller.reset.return_value = {"success": True}

        assert client.post("/training/control/pause").json()["success"] is True
        assert client.post("/training/control/resume").json()["success"] is True
        assert client.post("/training/control/stop").json()["success"] is True
        assert client.post("/training/control/reset").json()["success"] is True

        controller.pause.assert_called_once()
        controller.resume.assert_called_once()
        controller.stop.assert_called_once()
        controller.reset.assert_called_once()

    @patch("apps.api.server.training.control.get_training_controller")
    def test_is_running(self, mock_controller, client):
        controller = mock_controller.return_value
        controller.is_running.return_value = True
        controller.is_paused.return_value = False
        controller.is_idle.return_value = False
        controller.state.value = "running"
        controller.current_job_id = "job_1"

        resp = client.get("/training/is-running")

        assert resp.status_code == 200
        body = resp.json()
        assert body["is_running"] is True
        assert body["is_paused"] is False
        assert body["current_job"] == "job_1"


# ── /training/jobs* (jobs_api.py) ──────────────────────────────────────────

class TestJobsRoutes:
    def test_list_jobs(self, client):
        training_jobs["job_1"] = _make_job("job_1", "running", progress=42)

        resp = client.get("/training/jobs")

        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, list)
        assert body[0]["id"] == "job_1"
        assert body[0]["status"] == "running"
        assert "42% done" in body[0]["status_message"]

    def test_get_job(self, client):
        training_jobs["job_1"] = _make_job("job_1", "completed")

        resp = client.get("/training/jobs/job_1")

        assert resp.status_code == 200
        assert resp.json()["status"] == "completed"

    def test_get_job_not_found(self, client):
        resp = client.get("/training/jobs/missing")

        assert resp.status_code == 404

    def test_stop_running_job(self, client):
        training_jobs["job_1"] = _make_job("job_1", "running")

        resp = client.post("/training/jobs/job_1/stop")

        assert resp.status_code == 200
        assert resp.json() == {"status": "stopping", "job_id": "job_1"}
        assert training_jobs["job_1"]["status"] == "stopping"

    def test_stop_non_running_job(self, client):
        training_jobs["job_1"] = _make_job("job_1", "completed")

        resp = client.post("/training/jobs/job_1/stop")

        assert resp.status_code == 400

    def test_summary(self, client):
        training_jobs["job_1"] = _make_job("job_1", "completed", checkpoint="ckpt.pt")

        resp = client.get("/training/jobs/job_1/summary")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert "trained test-model" in body["summary"]

    def test_delete_job(self, client):
        training_jobs["job_1"] = _make_job("job_1", "completed")

        resp = client.delete("/training/jobs/job_1")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "deleted"
        assert "job_1" not in training_jobs

    def test_purge_terminal_jobs(self, client):
        training_jobs["job_1"] = _make_job("job_1", "completed")
        training_jobs["job_2"] = _make_job("job_2", "running")

        resp = client.post("/training/jobs/purge")

        assert resp.status_code == 200
        body = resp.json()
        assert body["purged"] == 1
        assert "job_2" in training_jobs

    def test_purge_rejects_non_terminal_status(self, client):
        training_jobs["job_1"] = _make_job("job_1", "running")

        resp = client.post("/training/jobs/purge?status=running")

        assert resp.status_code == 400

    def test_export_completed_job(self, client, tmp_path):
        checkpoint = tmp_path / "ckpt.pt"
        checkpoint.write_bytes(b"checkpoint-bytes")
        training_jobs["job_1"] = _make_job("job_1", "completed", checkpoint=str(checkpoint))

        resp = client.get("/training/export/job_1")

        assert resp.status_code == 200
        assert resp.content == b"checkpoint-bytes"

    def test_export_incomplete_job(self, client):
        training_jobs["job_1"] = _make_job("job_1", "running")

        resp = client.get("/training/export/job_1")

        assert resp.status_code == 400

    def test_export_missing_job(self, client):
        resp = client.get("/training/export/missing")

        assert resp.status_code == 404

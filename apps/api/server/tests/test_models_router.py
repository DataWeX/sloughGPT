from infrastructure.exception_handlers import register_app_error_handler

"""
Tests for models router — list, current, hf, cache-usage, export-formats.

Only registers the models router to avoid pulling in heavy dependencies.
"""

import asyncio
import json
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers.models import ModelsRouter
from routers.models import router as models_router

app = FastAPI()
register_app_error_handler(app)
app.include_router(models_router)
client = TestClient(app)


def _data(resp):
    """Unwrap the success_response() envelope."""
    body = resp.json()
    return body.get("data", body)


@pytest.fixture(scope="session")
def fake_cache_dir():
    """Create a temp HF cache directory with mock blobs for cache-usage test."""
    tmp = Path(tempfile.mkdtemp())
    blob_dir = tmp / "models--gpt2" / "blobs"
    blob_dir.mkdir(parents=True, exist_ok=True)
    blob_file = blob_dir / "abc123"
    blob_file.write_text("x" * 1024 * 1024)  # 1 MB blob
    yield tmp
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


# ── Fixtures ───────────────────────────────────────────────────────────────

SAMPLE_CURRENT_MODEL = {
    "model_id": "gpt2",
    "device": "cpu",
    "parameters": 124_000_000,
    "vocab_size": 50257,
    "loaded_at": "2025-01-01T00:00:00",
}

SAMPLE_HF_MODELS = [
    {"model_id": "gpt2", "parameters": 124_000_000, "vocab_size": 50257},
    {"model_id": "gpt2-medium", "parameters": 355_000_000, "vocab_size": 50257},
    {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "parameters": 500_000_000, "vocab_size": 151936},
    {"model_id": "gpt2-large", "parameters": 774_000_000, "vocab_size": 50257},
]


@pytest.fixture(autouse=True)
def mock_controller():
    ctrl = MagicMock()
    ctrl.get_current_model.return_value = SAMPLE_CURRENT_MODEL
    ctrl.list_hf_models.return_value = SAMPLE_HF_MODELS
    ctrl.get_cache_usage.return_value = {
        "total_bytes": 2_500_000_000,
        "total_gb": 2.5,
        "model_count": 3,
        "cache_dir": "/home/user/.cache/huggingface/hub",
    }

    with patch("routers.models.get_models_controller", return_value=ctrl):
        # No QueryCache anymore (PR #91): GET /models is a live view, so
        # there is no per-test cache to clear.
        yield ctrl


# ── GET /models ────────────────────────────────────────────────────────────


class TestListModels:
    def test_list_includes_loaded_model(self, mock_controller):
        resp = client.get("/models")
        assert resp.status_code == 200
        data = _data(resp)
        assert len(data) == 4  # 1 loaded + 3 unique HF models (gpt2 deduped)
        loaded = [m for m in data if m["status"] == "loaded"]
        assert len(loaded) == 1
        assert loaded[0]["model_id"] == "gpt2"

    def test_list_includes_hf_models(self, mock_controller):
        resp = client.get("/models")
        data = _data(resp)
        available = [m for m in data if m["status"] == "available"]
        assert len(available) == 3  # gpt2-medium, Qwen, gpt2-large
        ids = {m["model_id"] for m in available}
        assert "gpt2-medium" in ids
        assert "Qwen/Qwen2.5-0.5B-Instruct" in ids

    def test_list_no_loaded_model(self, mock_controller):
        mock_controller.get_current_model.return_value = None
        resp = client.get("/models")
        data = _data(resp)
        assert len(data) == 4  # all 4 HF models (none loaded)
        assert all(m["status"] == "available" for m in data)

    def test_list_model_has_description(self, mock_controller):
        resp = client.get("/models")
        data = _data(resp)
        for m in data:
            assert "description" in m
            assert len(m["description"]) > 5

    def test_list_loaded_model_has_vocab_size(self, mock_controller):
        resp = client.get("/models")
        data = _data(resp)
        loaded = [m for m in data if m["status"] == "loaded"][0]
        assert loaded["vocab_size"] == 50257

    def test_list_non_integral_parameters_coerced_to_int(self, mock_controller):
        """Regression: HF Hub num_parameters can be a fractional float; int field
        must not raise ValidationError (int_from_float) → 422 fields=1."""
        mock_controller.list_hf_models.return_value = [
            {"model_id": "gpt2-xl", "parameters": 1558000000.5, "vocab_size": 50257.0},
        ]
        resp = client.get("/models")
        assert resp.status_code == 200
        data = _data(resp)
        m = [x for x in data if x["model_id"] == "gpt2-xl"][0]
        assert m["parameters"] == 1558000000
        assert isinstance(m["parameters"], int)
        assert m["vocab_size"] == 50257

    def test_list_none_parameters_coerced_to_int(self, mock_controller):
        """Regression: None parameters must not raise int_type validation error."""
        mock_controller.list_hf_models.return_value = [
            {"model_id": "gpt2-medium", "parameters": None, "vocab_size": None},
        ]
        resp = client.get("/models")
        assert resp.status_code == 200
        data = _data(resp)
        m = [x for x in data if x["model_id"] == "gpt2-medium"][0]
        assert m["parameters"] == 0
        assert m["vocab_size"] == 0

    def test_list_string_parameters_coerced_to_int(self, mock_controller):
        """Regression: string parameters must not crash _describe_model (< int)."""
        mock_controller.list_hf_models.return_value = [
            {"model_id": "gpt2-xl", "parameters": "1558000000", "vocab_size": "50257"},
        ]
        resp = client.get("/models")
        assert resp.status_code == 200
        data = _data(resp)
        m = [x for x in data if x["model_id"] == "gpt2-xl"][0]
        assert m["parameters"] == 1558000000
        assert isinstance(m["parameters"], int)
        assert m["vocab_size"] == 50257
        assert len(m["description"]) > 5


# ── GET /models/current ────────────────────────────────────────────────────


class TestCurrentModel:
    def test_current_returns_loaded(self, mock_controller):
        resp = client.get("/models/current")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["model_id"] == "gpt2"

    def test_current_none_loaded(self, mock_controller):
        mock_controller.get_current_model.return_value = None
        resp = client.get("/models/current")
        assert resp.status_code == 404


# ── GET /models/hf ─────────────────────────────────────────────────────────


class TestHFModels:
    def test_hf_returns_all(self, mock_controller):
        resp = client.get("/models/hf")
        assert resp.status_code == 200
        data = _data(resp)
        assert isinstance(data, list)
        assert len(data) >= 4

    def test_hf_with_query(self, mock_controller):
        client.get("/models/hf?q=gpt2")
        mock_controller.list_hf_models.assert_called_once()

    def test_hf_model_has_cached_flag(self, mock_controller):
        resp = client.get("/models/hf")
        data = _data(resp)
        for m in data:
            assert "cached" in m


# ── GET /models/cache-usage ────────────────────────────────────────────────


class TestCacheUsage:
    def test_cache_usage(self, mock_controller, fake_cache_dir):
        with patch("routers.models._hf_cache_dir", fake_cache_dir):
            resp = client.get("/models/cache-usage")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["model_count"] == 1
        assert data["total_bytes"] >= 1_000_000

    def test_cache_usage_structure(self, mock_controller, fake_cache_dir):
        with patch("routers.models._hf_cache_dir", fake_cache_dir):
            resp = client.get("/models/cache-usage")
        data = _data(resp)
        assert "total_bytes" in data
        assert "cache_dir" in data

    def test_cache_usage_empty(self, mock_controller):
        fake_empty = tempfile.mkdtemp()
        with patch("routers.models._hf_cache_dir", Path(fake_empty)):
            resp = client.get("/models/cache-usage")
        data = _data(resp)
        assert data["model_count"] == 0
        assert data["total_bytes"] == 0


# ── GET /models/export/formats ────────────────────────────────────────────


class TestExportFormats:
    def test_export_formats(self, mock_controller):
        resp = client.get("/models/export/formats")
        assert resp.status_code == 200
        data = _data(resp)
        assert isinstance(data, dict)
        assert "gguf_q4_k_m" in data
        assert len(data) >= 1

    def test_export_formats_has_descriptions(self, mock_controller):
        resp = client.get("/models/export/formats")
        data = _data(resp)
        for key, desc in data.items():
            assert isinstance(key, str)
            assert isinstance(desc, str)
            assert len(desc) > 5


# ── POST /models/load ───────────────────────────────────────────────────────


class TestLoadModel:
    LOADED = {
        "status": "loaded",
        "model_id": "gpt2",
        "type": "slonet",
        "device": "cpu",
        "loaded_at": "2025-01-01T00:00:00",
    }

    def test_load_returns_envelope_with_real_data(self, mock_controller):
        mock_controller.load_model.return_value = self.LOADED
        resp = client.post("/models/load", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        body = resp.json()
        # Envelope must be preserved — the controller result must NOT be
        # stripped by response_model (regression for Bug A).
        assert body["status"] == "success"
        data = _data(resp)
        assert data["model_id"] == "gpt2"
        assert data["status"] == "loaded"
        assert data["type"] == "slonet"
        assert data["device"] == "cpu"
        assert data["loaded_at"] == "2025-01-01T00:00:00"

    def test_load_preserves_controller_error(self, mock_controller):
        mock_controller.load_model.return_value = {"status": "error", "error": "boom"}
        resp = client.post("/models/load", json={"model_id": "gpt2"})
        body = resp.json()
        assert body["error"] == "boom"
        assert body["code"] == "E_DOMAIN"

    def test_load_records_load_event_on_success(self, mock_controller):
        mock_controller.load_model.return_value = self.LOADED
        ss = MagicMock()
        with patch("domain.infrastructure.server_state.get_server_state", return_value=ss):
            resp = client.post("/models/load", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        ss.record_model_event.assert_called_once_with("load", "gpt2", "device=cpu")

    def test_load_event_records_requested_device_when_result_has_none(self, mock_controller):
        loaded = dict(self.LOADED)
        loaded["device"] = None
        mock_controller.load_model.return_value = loaded
        ss = MagicMock()
        with patch("domain.infrastructure.server_state.get_server_state", return_value=ss):
            resp = client.post("/models/load", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        ss.record_model_event.assert_called_once_with("load", "gpt2", "device=auto")

    def test_load_records_error_event_on_failure(self, mock_controller):
        mock_controller.load_model.return_value = {"status": "error", "error": "boom"}
        ss = MagicMock()
        with patch("domain.infrastructure.server_state.get_server_state", return_value=ss):
            resp = client.post("/models/load", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        ss.record_model_event.assert_called_once_with("error", "gpt2", "boom")

    def test_load_calls_controller_with_args(self, mock_controller):
        mock_controller.load_model.return_value = self.LOADED
        client.post("/models/load", json={"model_id": "gpt2", "device": "cpu", "quantize": "q8"})
        mock_controller.load_model.assert_called_once_with("gpt2", "cpu", "q8")


# ── POST /models/unload ─────────────────────────────────────────────────────


class TestUnloadModel:
    def test_unload_records_event_with_model_id(self, mock_controller):
        mock_controller.active_model_id.return_value = "Qwen/Qwen2.5-0.5B-Instruct"
        ss = MagicMock()
        with patch("domain.infrastructure.server_state.get_server_state", return_value=ss):
            resp = client.post("/models/unload")
        assert resp.status_code == 200
        ss.record_model_event.assert_called_once_with("unload", "Qwen/Qwen2.5-0.5B-Instruct")

    def test_unload_falls_back_to_unknown_when_no_active_model(self, mock_controller):
        mock_controller.active_model_id.return_value = None
        ss = MagicMock()
        with patch("domain.infrastructure.server_state.get_server_state", return_value=ss):
            resp = client.post("/models/unload")
        assert resp.status_code == 200
        ss.record_model_event.assert_called_once_with("unload", "unknown")


# ── GET/POST /models/process-guard ────────────────────────────────────────


class TestProcessGuard:
    def test_get_returns_status(self, mock_controller):
        mock_controller.get_process_guard_status.return_value = {
            "enabled": False,
            "active": False,
            "model_id": None,
            "health": None,
        }
        resp = client.get("/models/process-guard")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["enabled"] is False
        assert data["active"] is False

    def test_get_when_enabled_and_active(self, mock_controller):
        mock_controller.get_process_guard_status.return_value = {
            "enabled": True,
            "active": True,
            "model_id": "gpt2",
            "health": {"alive": True, "memory_mb": 512, "restarts": 0},
        }
        resp = client.get("/models/process-guard")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["enabled"] is True
        assert data["active"] is True
        assert data["model_id"] == "gpt2"

    def test_enable_calls_controller(self, mock_controller):
        mock_controller.set_process_guard_enabled.return_value = {
            "enabled": True,
            "active": False,
            "model_id": "gpt2",
            "health": None,
        }
        resp = client.post("/models/process-guard", json={"enabled": True})
        assert resp.status_code == 200
        mock_controller.set_process_guard_enabled.assert_called_once_with(True)
        data = _data(resp)
        assert data["enabled"] is True

    def test_disable_calls_controller(self, mock_controller):
        mock_controller.set_process_guard_enabled.return_value = {
            "enabled": False,
            "active": False,
            "model_id": None,
            "health": None,
        }
        resp = client.post("/models/process-guard", json={"enabled": False})
        assert resp.status_code == 200
        mock_controller.set_process_guard_enabled.assert_called_once_with(False)

    def test_rejects_non_boolean(self, mock_controller):
        resp = client.post("/models/process-guard", json={"enabled": [1, 2, 3]})
        assert resp.status_code == 422


# ── serve_model_file ────────────────────────────────────────────────────────


class TestServeModelFile:
    def test_returns_404_when_file_not_found(self):
        """Returns 404 when the file doesn't exist in cache."""
        with patch("routers.models.get_backend") as mock_get:
            mock_backend = MagicMock()
            mock_backend.supports_compressed_serve.return_value = True
            mock_backend.serve_compressed.return_value = None
            mock_get.return_value = mock_backend

            resp = client.get("/models/file/nonexistent/model.bin")
            assert resp.status_code == 404

    def test_returns_501_when_compression_not_supported(self):
        """Returns 501 when backend doesn't support compressed serving."""
        with patch("routers.models.get_backend") as mock_get:
            mock_backend = MagicMock()
            mock_backend.supports_compressed_serve.return_value = False
            mock_get.return_value = mock_backend

            resp = client.get("/models/file/gpt2/model.bin")
            assert resp.status_code == 501

    def test_serves_compressed_file(self):
        """Returns compressed file stream when backend supports it."""
        import gzip

        original_data = b"X" * 1024
        compressed_data = gzip.compress(original_data)

        def mock_iterator():
            yield compressed_data

        with patch("routers.models.get_backend") as mock_get:
            mock_backend = MagicMock()
            mock_backend.supports_compressed_serve.return_value = True
            mock_backend.serve_compressed.return_value = {
                "iterator": mock_iterator(),
                "headers": {"Content-Encoding": "gzip"},
                "size": len(compressed_data),
            }
            mock_get.return_value = mock_backend

            resp = client.get("/models/file/gpt2/model.bin")
            assert resp.status_code == 200
            # TestClient auto-decompresses gzip, so content should be original data
            assert resp.content == original_data


# ── External server management ──────────────────────────────────────────────


class TestExternalServers:
    def test_list_empty(self):
        """List servers returns empty when none registered."""
        ModelsRouter._external_servers.clear()
        resp = client.get("/models/external/servers")
        assert resp.status_code == 200
        data = _data(resp)
        assert data == {}

    def test_register_and_list(self):
        """Register a server and verify it appears in list."""
        ModelsRouter._external_servers.clear()
        resp = client.post(
            "/models/external/servers",
            json={
                "name": "lab-server",
                "url": "http://192.168.1.100:8000",
                "compressed": True,
            },
        )
        assert resp.status_code == 200
        data = _data(resp)
        assert data["name"] == "lab-server"

        resp = client.get("/models/external/servers")
        assert resp.status_code == 200
        data = _data(resp)
        assert "lab-server" in data
        assert data["lab-server"]["url"] == "http://192.168.1.100:8000"

    def test_remove_server(self):
        """Remove a registered server."""
        ModelsRouter._external_servers.clear()
        client.post(
            "/models/external/servers",
            json={
                "name": "temp",
                "url": "http://localhost:9000",
            },
        )
        resp = client.delete("/models/external/servers/temp")
        assert resp.status_code == 200

        resp = client.get("/models/external/servers")
        assert "temp" not in _data(resp)

    def test_remove_nonexistent_returns_404(self):
        """Removing non-existent server returns 404."""
        ModelsRouter._external_servers.clear()
        resp = client.delete("/models/external/servers/nope")
        assert resp.status_code == 404

    def test_list_external_models(self):
        """List models from external server."""
        ModelsRouter._external_servers.clear()
        client.post(
            "/models/external/servers",
            json={
                "name": "peer",
                "url": "http://localhost:8000",
            },
        )

        mock_models = [{"model_id": "llama-7b"}, {"model_id": "mistral-7b"}]
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(mock_models).encode()
            mock_resp.__enter__ = lambda s: s
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_open.return_value = mock_resp

            resp = client.get("/models/external/models?server=peer")
            assert resp.status_code == 200
            data = _data(resp)
            assert data["server"] == "peer"
            assert len(data["models"]) == 2

    def test_list_external_models_unknown_server(self):
        """List models from unknown server returns 404."""
        ModelsRouter._external_servers.clear()
        resp = client.get("/models/external/models?server=unknown")
        assert resp.status_code == 404

    def test_download_external_unknown_server(self):
        """Download from unknown server returns 404."""
        ModelsRouter._external_servers.clear()
        resp = client.post(
            "/models/external/download",
            json={
                "server": "unknown",
                "model_id": "model",
            },
        )
        assert resp.status_code == 404


# ── Backend management ──────────────────────────────────────────────────────


class TestBackendManagement:
    def test_list_backends(self):
        """List backends returns available backends."""
        resp = client.get("/models/backends")
        assert resp.status_code == 200
        data = _data(resp)
        assert "hf" in data
        assert "external" in data
        assert "HuggingFace Hub" in data["hf"]["description"]

    def test_get_active_backend(self):
        """Get active backend returns current backend type."""
        resp = client.get("/models/backends/active")
        assert resp.status_code == 200
        data = _data(resp)
        assert "type" in data
        assert "class" in data

    def test_set_active_backend_hf(self):
        """Switch to HF backend succeeds."""
        resp = client.post("/models/backends/active?backend_name=hf")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["type"] == "hf"

    def test_set_active_backend_unknown(self):
        """Switch to unknown backend returns 404."""
        resp = client.post("/models/backends/active?backend_name=unknown")
        assert resp.status_code == 404

    def test_set_active_backend_external_returns_400(self):
        """Switch to external backend returns 400 (requires server config)."""
        resp = client.post("/models/backends/active?backend_name=external")
        assert resp.status_code == 400


# ── Backend discovery ────────────────────────────────────────────────────────


class TestBackendDiscovery:
    def test_list_backends_includes_all_types(self):
        """List backends returns all backend types with capabilities."""
        resp = client.get("/models/backends")
        assert resp.status_code == 200
        data = _data(resp)
        assert "hf" in data
        assert "external" in data
        assert "git" in data
        assert "local" in data

    def test_list_backends_has_capabilities(self):
        """Each backend has capabilities."""
        resp = client.get("/models/backends")
        assert resp.status_code == 200
        data = _data(resp)
        for _name, info in data.items():
            assert "capabilities" in info
            caps = info["capabilities"]
            assert "compression" in caps
            assert "cancel" in caps

    def test_list_backends_active_flag(self):
        """One backend is marked active."""
        resp = client.get("/models/backends")
        assert resp.status_code == 200
        data = _data(resp)
        active_count = sum(1 for info in data.values() if info.get("active"))
        assert active_count == 1


# ── Download history ─────────────────────────────────────────────────────────


class TestDownloadHistory:
    def test_download_history_empty(self):
        """Download history returns empty list when no downloads."""
        resp = client.get("/models/history")
        assert resp.status_code == 200
        data = _data(resp)
        assert "history" in data
        assert isinstance(data["history"], list)

    def test_download_history_has_limit(self):
        """Download history respects limit parameter."""
        resp = client.get("/models/history?limit=5")
        assert resp.status_code == 200
        data = _data(resp)
        assert len(data["history"]) <= 5

    def test_download_history_structure(self):
        """Each history entry has expected fields."""
        resp = client.get("/models/history")
        assert resp.status_code == 200
        data = _data(resp)
        for entry in data["history"]:
            assert "detail" in entry
            assert "status" in entry


class TestModelsFacadeAbsorbsInferRegistry:
    """The models router serves the merged /infer + /registry routes (card 20261101_154054).

    infer.py and registry.py are folded into models.py: one module-level
    router exposes /models/*, /infer/* and /registry/* paths, and
    routers.infer / routers.registry no longer exist.
    """

    def test_models_router_serves_all_three_prefixes(self):
        facade = FastAPI()
        facade.include_router(models_router)
        paths = set(facade.openapi()["paths"])
        # models routes keep working
        assert {"/models", "/models/hf"} <= paths
        # merged infer routes
        assert {"/infer", "/infer/stream", "/infer/health"} <= paths
        # merged registry routes
        assert {"/registry/models", "/registry/best"} <= paths

    def test_infer_and_registry_modules_are_gone(self):
        import importlib.util

        assert importlib.util.find_spec("routers.infer") is None
        assert importlib.util.find_spec("routers.registry") is None


class TestExternalModelsLoopResponsiveness:
    async def test_hung_upstream_does_not_block_event_loop(self):
        """A hung external upstream must not stall the event loop.

        Regression (card 20261029_031406): list_external_models ran
        urllib.request.urlopen inline inside the async handler — a slow or
        hung upstream stalled EVERY coroutine on the loop (all routes, all
        SSE streams, health) for up to the socket timeout. The loop must keep
        serving other coroutines while the fetch is in flight.
        """
        ModelsRouter._external_servers.clear()
        client.post(
            "/models/external/servers",
            json={"name": "peer", "url": "http://localhost:8000"},
        )

        upstream_gate = threading.Event()

        def _hung_urlopen(req, timeout=None):
            # Upstream "hangs" until the test releases it (3s safety bound).
            upstream_gate.wait(timeout=3)
            resp = MagicMock()
            resp.read.return_value = json.dumps([{"model_id": "llama-7b"}]).encode()
            resp.__enter__ = lambda s: s
            resp.__exit__ = MagicMock(return_value=False)
            return resp

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as ac:
            with patch("urllib.request.urlopen", side_effect=_hung_urlopen):
                task = asyncio.create_task(ac.get("/models/external/models?server=peer"))
                # The request is now in flight against a hung upstream. While
                # it hangs, a concurrent coroutine on THIS loop must still be
                # serviced promptly.
                t0 = time.monotonic()
                await asyncio.sleep(0.1)
                loop_stayed_free_for = time.monotonic() - t0
                upstream_gate.set()  # upstream finally answers
                resp = await task

        assert resp.status_code == 200
        data = _data(resp)
        assert data["models"] == [{"model_id": "llama-7b"}]
        # RED: the handler blocks the loop inside urlopen, so the sleep above
        # only completes after the gate times out (~3s). GREEN: the fetch runs
        # off-loop (asyncio.to_thread) and the sleep completes in ~0.1s while
        # the fetch is still in flight.
        assert loop_stayed_free_for < 1.0


# ── Download management ────────────────────────────────────────────────────


class TestDownloadStart:
    def test_start_download_returns_started(self):
        """Start download returns 'started' message and creates background task."""
        mgr = MagicMock()
        mgr.is_cached.return_value = False
        mgr.is_downloading.return_value = False
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        data = _data(resp)
        assert data["model_id"] == "gpt2"
        assert resp.json()["message"] == "started"

    def test_start_download_already_cached(self):
        """Already cached model returns 'already_cached' without starting."""
        mgr = MagicMock()
        mgr.is_cached.return_value = True
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        assert resp.json()["message"] == "already_cached"

    def test_start_download_already_downloading(self):
        """Already downloading model returns 'already_downloading'."""
        mgr = MagicMock()
        mgr.is_cached.return_value = False
        mgr.is_downloading.return_value = True
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        assert resp.json()["message"] == "already_downloading"


class TestDownloadStatus:
    def test_get_download_status_returns_progress(self):
        """Get download status returns progress dict for known download."""
        mgr = MagicMock()
        mgr.get_progress.return_value = {
            "model_id": "gpt2",
            "status": "downloading",
            "progress": 50,
            "downloaded": 500_000_000,
            "total": 1_000_000_000,
        }
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.get("/models/download/gpt2")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["model_id"] == "gpt2"
        assert data["status"] == "downloading"
        assert data["progress"] == 50

    def test_get_download_status_not_found(self):
        """Unknown model returns 'not_found' with cached flag."""
        mgr = MagicMock()
        mgr.get_progress.return_value = None
        mgr.is_cached.return_value = False
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.get("/models/download/nonexistent")
        assert resp.status_code == 200
        data = _data(resp)
        assert resp.json()["message"] == "not_found"
        assert data["cached"] is False


class TestListDownloads:
    def test_list_downloads_returns_all(self):
        """List downloads returns dict of all active/recent downloads."""
        mgr = MagicMock()
        mgr.list_downloads.return_value = {
            "gpt2": {"status": "downloading", "progress": 50},
            "qwen": {"status": "complete", "progress": 100},
        }
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.get("/models/downloads")
        assert resp.status_code == 200
        data = _data(resp)
        assert "gpt2" in data
        assert "qwen" in data

    def test_list_downloads_empty(self):
        """List downloads returns empty dict when no downloads."""
        mgr = MagicMock()
        mgr.list_downloads.return_value = {}
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.get("/models/downloads")
        assert resp.status_code == 200
        data = _data(resp)
        assert data == {}


class TestCancelDownload:
    def test_cancel_download_returns_cancelled(self):
        """Cancel download returns 'cancelled' message."""
        mgr = MagicMock()
        mgr.cancel.return_value = True
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/gpt2/cancel")
        assert resp.status_code == 200
        assert resp.json()["message"] == "cancelled"
        mgr.cancel.assert_called_once_with("gpt2")

    def test_cancel_download_returns_not_found(self):
        """Cancel unknown download returns 'not_found'."""
        mgr = MagicMock()
        mgr.cancel.return_value = False
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/nonexistent/cancel")
        assert resp.status_code == 200
        assert resp.json()["message"] == "not_found"


class TestPauseDownload:
    def test_pause_download_returns_paused(self):
        """Pause download returns 'paused' message."""
        mgr = MagicMock()
        mgr.pause.return_value = True
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/gpt2/pause")
        assert resp.status_code == 200
        assert resp.json()["message"] == "paused"

    def test_pause_download_returns_not_found(self):
        """Pause unknown download returns 'not_found'."""
        mgr = MagicMock()
        mgr.pause.return_value = False
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/nonexistent/pause")
        assert resp.status_code == 200
        assert resp.json()["message"] == "not_found"


class TestResumeDownload:
    def test_resume_download_returns_resumed(self):
        """Resume download returns 'resumed' message."""
        mgr = MagicMock()
        mgr.resume.return_value = True
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/gpt2/resume")
        assert resp.status_code == 200
        assert resp.json()["message"] == "resumed"

    def test_resume_download_returns_not_found(self):
        """Resume unknown download returns 'not_found'."""
        mgr = MagicMock()
        mgr.resume.return_value = False
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/nonexistent/resume")
        assert resp.status_code == 200
        assert resp.json()["message"] == "not_found"


class TestVerifyDownload:
    def test_verify_download_returns_verified(self):
        """Verify download returns verified status with file info."""
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "gpt2"
            (cache_dir / "refs" / "main").mkdir(parents=True)
            with (
                patch("domain.infrastructure.hf_hub.get_cache_dir", return_value=cache_dir),
                patch("domain.infrastructure.hf_hub.verify_model", return_value=True),
                patch("domain.infrastructure.hf_hub.list_missing_files", return_value=[]),
                patch("domain.infrastructure.model_size.compute_model_size_gb", return_value=0.5),
                patch("domain.infrastructure.model_size.format_size_gb", return_value="512.0 MB"),
            ):
                resp = client.post("/models/download/gpt2/verify")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["status"] == "verified"
        assert data["verified"] is True
        assert data["missing_files_count"] == 0

    def test_verify_download_not_cached(self):
        """Verify returns not_cached when no refs/main exists."""
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "gpt2"
            cache_dir.mkdir()  # but no refs/main
            with patch("domain.infrastructure.hf_hub.get_cache_dir", return_value=cache_dir):
                resp = client.post("/models/download/gpt2/verify")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["status"] == "not_cached"


class TestRetryDownload:
    def test_retry_download_starts_fresh(self):
        """Retry download cleans up and restarts."""
        mgr = MagicMock()
        mgr.is_downloading.return_value = False
        with (
            patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr),
            patch(
                "domain.infrastructure.download_manager.is_download_complete", return_value=False
            ),
            patch("domain.infrastructure.download_manager.cleanup_incomplete"),
        ):
            resp = client.post("/models/download/gpt2/retry")
        assert resp.status_code == 200
        assert resp.json()["message"] == "started"

    def test_retry_download_already_downloading(self):
        """Retry when already downloading returns 'already_downloading'."""
        mgr = MagicMock()
        mgr.is_downloading.return_value = True
        with patch("domain.infrastructure.download_manager.get_download_manager", return_value=mgr):
            resp = client.post("/models/download/gpt2/retry")
        assert resp.status_code == 200
        assert resp.json()["message"] == "already_downloading"


# ── Quantize / dequantize / precision / visual-load ────────────────────────


class TestVisualModelLoad:
    def test_visual_model_load_with_dir(self):
        """Visual model load with model_dir calls ctrl.load_model_path."""
        mock_ctrl = MagicMock()
        mock_ctrl.load_model_path.return_value = {
            "status": "loaded",
            "model_id": "gpt2-finetuned",
            "type": "slonet",
            "device": "cpu",
        }
        with patch("routers.models.get_models_controller", return_value=mock_ctrl):
            resp = client.post(
                "/models/visual-load?model_dir=models/gpt2-finetuned",
            )
        assert resp.status_code == 200
        mock_ctrl.load_model_path.assert_called_once_with("models/gpt2-finetuned")

    def test_visual_model_load_with_id(self):
        """Visual model load with model_id calls ctrl.load_model."""
        mock_ctrl = MagicMock()
        mock_ctrl.load_model.return_value = {
            "status": "loaded",
            "model_id": "gpt2",
            "type": "slonet",
            "device": "cpu",
        }
        with patch("routers.models.get_models_controller", return_value=mock_ctrl):
            resp = client.post(
                "/models/visual-load?model_id=gpt2",
            )
        assert resp.status_code == 200
        mock_ctrl.load_model.assert_called_once_with("gpt2")

    def test_visual_model_load_no_args_returns_400(self):
        """Visual model load without model_dir or model_id returns 400."""
        resp = client.post("/models/visual-load")
        assert resp.status_code == 400


class TestQuantizeModel:
    def test_quantize_model_reports_result(self):
        """Quantize model returns quantization report."""
        mock_provider = MagicMock()
        mock_provider._model = MagicMock()
        mock_provider._model_path = "/tmp/model"
        mock_provider._quant_engine = None

        with patch("domain.models.get_provider", return_value=mock_provider):
            with patch("domain.infrastructure.quantization.walk_slo_linears", return_value={}):
                with patch("domain.infrastructure.quantization.Quantine") as mock_engine_class:
                    mock_engine = MagicMock()
                    mock_engine.summary.return_value = {"bits": 8}
                    mock_engine.error_report.return_value = {}
                    mock_engine_class.return_value = mock_engine
                    resp = client.post("/models/quantize", json={"bits": 8, "mode": "symmetric"})
        assert resp.status_code == 200
        data = _data(resp)
        assert data["quantized"] is True
        assert data["bits"] == 8
        assert data["mode"] == "symmetric"


class TestQuantizeModelNoModel:
    def test_quantize_no_model_returns_400(self):
        """Quantize with no model loaded returns 400."""
        with patch("domain.models.get_provider", return_value=None):
            resp = client.post("/models/quantize", json={"bits": 8, "mode": "symmetric"})
        assert resp.status_code == 400


class TestDequantizeModel:
    def test_dequantize_model_reports_result(self):
        """Dequantize model returns dequantization report."""
        mock_provider = MagicMock()
        mock_provider._model = MagicMock()
        mock_provider._quant_engine = None

        with patch("domain.models.get_provider", return_value=mock_provider):
            with patch(
                "domain.infrastructure.quantization.walk_slo_linears",
                return_value={"layer1": MagicMock()},
            ):
                resp = client.post("/models/dequantize")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["dequantized"] is True
        assert data["layers_reset"] == 1


class TestDequantizeModelNoModel:
    def test_dequantize_no_model_returns_400(self):
        """Dequantize with no model loaded returns 400."""
        with patch("domain.models.get_provider", return_value=None):
            resp = client.post("/models/dequantize")
        assert resp.status_code == 400


class TestSetPrecision:
    def test_set_precision_fp32(self):
        """Set precision to fp32."""
        resp = client.post("/models/precision", json={"mode": "fp32"})
        assert resp.status_code == 200
        data = _data(resp)
        assert "precision" in data
        assert "accelerator" in data
        assert "device_type" in data

    def test_set_precision_invalid_mode_returns_422(self):
        """Set precision with invalid mode returns 422."""
        resp = client.post("/models/precision", json={"mode": "invalid"})
        assert resp.status_code == 422


# ── /infer/* and /registry/* ────────────────────────────────────────────────


class TestInferGeneration:
    def test_infer_returns_generated_text(self):
        """POST /infer returns generated text from provider."""
        mock_provider = MagicMock()
        mock_provider.chat = AsyncMock(return_value="The quick brown fox")
        with patch("domain.models.get_provider", return_value=mock_provider):
            with patch("routers.inference._get_model_status", return_value={"ready": True}):
                with patch("domain.inference.get_response_cache", return_value=MagicMock()):
                    resp = client.post("/infer", json={"prompt": "Say hello"})
        assert resp.status_code == 200
        data = _data(resp)
        assert data["text"] == "The quick brown fox"
        assert data["tokens_generated"] >= 0
        mock_provider.chat.assert_called_once()

    def test_infer_no_model_returns_503(self):
        """POST /infer with no model ready returns 503."""
        with patch(
            "routers.inference._get_model_status",
            return_value={
                "ready": False,
                "reason": "no model",
                "code": "E_NO_MODEL",
                "status": 503,
            },
        ):
            resp = client.post("/infer", json={"prompt": "Say hello"})
        assert resp.status_code == 503


class TestInferStream:
    def test_infer_stream_no_model_returns_sse_error(self):
        """POST /infer/stream with no model returns SSE error event."""
        with patch(
            "routers.inference._get_model_status",
            return_value={
                "ready": False,
                "reason": "no model loaded",
                "code": "E_NO_MODEL",
                "status": 503,
            },
        ):
            resp = client.post("/infer/stream", json={"prompt": "Say hello"})
        assert resp.status_code == 200
        text = resp.text
        assert "E_NO_MODEL" in text or "no model loaded" in text


class TestInferEmbed:
    def test_infer_embed_no_model_ngram_fallback(self):
        """POST /infer/embed with no model falls back to n-gram."""
        with patch("routers.models._infer_instance._get_model_interface", return_value=None):
            resp = client.post("/infer/embed", json={"text": "hello world"})
        assert resp.status_code == 200
        data = _data(resp)
        assert "embedding" in data
        assert "dimensions" in data
        assert data["dimensions"] > 0
        assert data["model"] == "ngram-tfidf"

    def test_infer_embed_with_model(self):
        """POST /infer/embed with a model uses model.embed."""
        mock_model = MagicMock()
        mock_model.embed.return_value = [0.1, 0.2, 0.3]
        mock_model.model_id = "embed-model"
        with patch("routers.models._infer_instance._get_model_interface", return_value=mock_model):
            resp = client.post("/infer/embed", json={"text": "hello world"})
        assert resp.status_code == 200
        data = _data(resp)
        assert data["embedding"] == [0.1, 0.2, 0.3]
        assert data["dimensions"] == 3
        assert data["model"] == "embed-model"
        mock_model.embed.assert_called_once_with("hello world")


class TestInferTokenize:
    def test_infer_tokenize_no_model_byte_level(self):
        """POST /infer/tokenize with no model uses byte-level fallback."""
        with patch("routers.models._infer_instance._get_model_interface", return_value=None):
            resp = client.post("/infer/tokenize", json={"text": "ab"})
        assert resp.status_code == 200
        data = _data(resp)
        assert data["tokens"] == ["b97", "b98"]
        assert data["ids"] == [97, 98]
        assert data["count"] == 2


class TestInferDetokenize:
    def test_infer_detokenize_no_model_byte_level(self):
        """POST /infer/detokenize with no model uses byte-level fallback."""
        with patch("routers.models._infer_instance._get_model_interface", return_value=None):
            resp = client.post("/infer/detokenize", json={"ids": [97, 98]})
        assert resp.status_code == 200
        data = _data(resp)
        assert data["text"] == "ab"
        assert data["count"] == 2


class TestInferHealth:
    def test_infer_health_no_model(self):
        """GET /infer/health with no model returns no_model status."""
        with patch("routers.models._infer_instance._get_model_interface", return_value=None):
            resp = client.get("/infer/health")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["status"] == "no_model"
        assert data["model_loaded"] is False


class TestInferInfo:
    def test_infer_info_no_model_returns_error(self):
        """GET /infer/info with no model ready returns error."""
        with patch(
            "routers.inference._get_model_status",
            return_value={
                "ready": False,
                "reason": "no model",
                "code": "E_NO_MODEL",
                "status": 503,
            },
        ):
            resp = client.get("/infer/info")
        assert resp.status_code == 503


# ── Registry ────────────────────────────────────────────────────────────────


class TestRegistryList:
    def test_registry_list_models(self):
        """GET /registry/models lists registered models."""
        mock_reg = MagicMock()
        mock_reg.list_models.return_value = [
            {"model_id": "gpt2", "parameters": 124_000_000},
            {"model_id": "qwen", "parameters": 500_000_000},
        ]
        with patch(
            "domain.infrastructure.model_registry.get_model_registry", return_value=mock_reg
        ):
            resp = client.get("/registry/models")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["count"] == 2
        assert len(data["models"]) == 2

    def test_registry_list_models_empty(self):
        """GET /registry/models returns empty list."""
        mock_reg = MagicMock()
        mock_reg.list_models.return_value = []
        with patch(
            "domain.infrastructure.model_registry.get_model_registry", return_value=mock_reg
        ):
            resp = client.get("/registry/models")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["count"] == 0
        assert data["models"] == []


class TestRegistryGet:
    def test_registry_get_model_found(self):
        """GET /registry/models/{id} returns model details."""
        mock_reg = MagicMock()
        mock_reg.list_models.return_value = [
            {"model_id": "gpt2", "parameters": 124_000_000},
        ]
        with patch(
            "domain.infrastructure.model_registry.get_model_registry", return_value=mock_reg
        ):
            resp = client.get("/registry/models/gpt2")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["model_id"] == "gpt2"

    def test_registry_get_model_not_found(self):
        """GET /registry/models/{id} unknown returns 404."""
        mock_reg = MagicMock()
        mock_reg.list_models.return_value = []
        with patch(
            "domain.infrastructure.model_registry.get_model_registry", return_value=mock_reg
        ):
            resp = client.get("/registry/models/nonexistent")
        assert resp.status_code == 404


class TestRegistryBest:
    def test_registry_best_model(self):
        """GET /registry/best returns health summary."""
        mock_reg = MagicMock()
        mock_reg.health_summary.return_value = {"best_model": "gpt2", "score": 0.95}
        with patch(
            "domain.infrastructure.model_registry.get_model_registry", return_value=mock_reg
        ):
            resp = client.get("/registry/best")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["best_model"] == "gpt2"


class TestRegistryStats:
    def test_registry_stats(self):
        """GET /registry/stats returns health summary."""
        mock_reg = MagicMock()
        mock_reg.health_summary.return_value = {"total_models": 3, "healthy": 2}
        with patch(
            "domain.infrastructure.model_registry.get_model_registry", return_value=mock_reg
        ):
            resp = client.get("/registry/stats")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["total_models"] == 3


class TestRegistryArtifacts:
    def test_registry_artifacts_list(self):
        """GET /registry/artifacts lists artifacts."""
        with patch(
            "domain.infrastructure.artifact_registry.list_artifacts",
            return_value=[{"id": "a1"}, {"id": "a2"}],
        ):
            resp = client.get("/registry/artifacts")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["count"] == 2
        assert len(data["artifacts"]) == 2

    def test_registry_artifacts_unknown_kind_400(self):
        """GET /registry/artifacts with unknown kind returns 400."""
        resp = client.get("/registry/artifacts?kind=bogus")
        assert resp.status_code == 400


class TestRegistryVerify:
    def test_registry_verify(self):
        """GET /registry/verify returns integrity report."""
        with patch(
            "domain.infrastructure.artifact_registry.verify",
            return_value={"summary": {"ok": 5, "bad": 0}},
        ):
            resp = client.get("/registry/verify")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["summary"]["ok"] == 5

    def test_registry_verify_unknown_kind_400(self):
        """GET /registry/verify with unknown kind returns 400."""
        resp = client.get("/registry/verify?kind=bogus")
        assert resp.status_code == 400


# ── Remaining untested handlers ─────────────────────────────────────────────


class TestGetModelLogs:
    def test_get_model_logs_returns_logs(self):
        """GET /models/logs returns request logs from state logger."""
        mock_logger = MagicMock()
        mock_logger.get_logs.return_value = [{"model": "gpt2", "ts": 1}]
        mock_logger.get_stats.return_value = {"count": 1}
        with patch("state.model_request_logger", mock_logger):
            resp = client.get("/models/logs?limit=10")
        assert resp.status_code == 200
        data = _data(resp)
        assert len(data) == 1
        assert data[0]["model"] == "gpt2"

    def test_get_model_logs_no_logger_returns_empty(self):
        """GET /models/logs with no logger returns empty."""
        with patch("state.model_request_logger", None):
            resp = client.get("/models/logs")
        assert resp.status_code == 200
        data = _data(resp)
        assert data == []


class TestExportModel:
    def test_export_no_model_returns_404(self):
        """POST /models/export with no model returns 404."""
        resp = client.post("/models/export", json={"output_path": "/tmp/out.sou", "format": "sou"})
        assert resp.status_code == 404

    def test_export_with_model_returns_exported(self):
        """POST /models/export with model calls do_export."""
        import state as _state

        mock_model = MagicMock()
        original = _state.model
        _state.model = mock_model
        try:
            with patch("state.model_type", "slonet"):
                with patch("state.tokenizer", None):
                    with patch(
                        "domain.training.export_model", return_value=["/tmp/out.sou"]
                    ) as mock_do_export:
                        resp = client.post(
                            "/models/export",
                            json={
                                "output_path": "/tmp/out.sou",
                                "format": "sou",
                                "include_tokenizer": False,
                            },
                        )
        finally:
            _state.model = original
        assert resp.status_code == 200
        data = _data(resp)
        assert data["format"] == "sou"
        assert data["files"] == ["/tmp/out.sou"]
        assert resp.json()["message"] == "exported"
        mock_do_export.assert_called_once()


class TestDownloadHistory:
    def test_download_history_returns_entries(self):
        """GET /models/history returns parsed history entries."""
        mock_buffer = MagicMock()
        mock_buffer.recent.return_value = [
            {"category": "DOWNLOAD", "message": "gpt2 download complete", "ts": 100},
            {"category": "DOWNLOAD", "message": "qwen download failed", "ts": 200},
            {"category": "OTHER", "message": "something else", "ts": 300},
        ]
        with patch("domain.infrastructure.event_buffer.get_event_buffer", return_value=mock_buffer):
            resp = client.get("/models/history?limit=10")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["total"] == 2
        assert len(data["history"]) == 2
        assert data["history"][0]["status"] == "failed"
        assert data["history"][1]["status"] == "completed"


class TestListBackends:
    def test_list_backends_returns_all(self):
        """GET /models/backends lists download backends."""
        resp = client.get("/models/backends")
        assert resp.status_code == 200
        data = _data(resp)
        assert "hf" in data
        assert "external" in data
        assert "git" in data
        assert "local" in data


class TestGetActiveBackend:
    def test_get_active_backend_returns_backend(self):
        """GET /models/backends/active returns active backend."""
        resp = client.get("/models/backends/active")
        assert resp.status_code == 200
        data = _data(resp)
        assert "type" in data
        assert "class" in data


class TestGetCatalog:
    def test_get_catalog_returns_all(self):
        """GET /models/catalog returns catalog entries."""
        mock_catalog = MagicMock()
        mock_catalog.list_all.return_value = [{"model_id": "gpt2"}, {"model_id": "qwen"}]
        with patch(
            "domain.infrastructure.model_catalog.get_model_catalog", return_value=mock_catalog
        ):
            resp = client.get("/models/catalog")
        assert resp.status_code == 200
        data = _data(resp)
        assert len(data) == 2


class TestGetCatalogStats:
    def test_get_catalog_stats(self):
        """GET /models/catalog/stats returns stats."""
        mock_catalog = MagicMock()
        mock_catalog.stats.return_value = {"total": 5, "converted": 2}
        with patch(
            "domain.infrastructure.model_catalog.get_model_catalog", return_value=mock_catalog
        ):
            resp = client.get("/models/catalog/stats")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["total"] == 5


class TestGetConversionStatus:
    def test_get_conversion_status_all(self):
        """GET /models/conversion-status returns active conversions."""
        mock_tracker = MagicMock()
        mock_tracker.get_active.return_value = {"gpt2": {"stage": "done"}}
        with patch(
            "domain.infrastructure.conversion_tracker.get_tracker", return_value=mock_tracker
        ):
            resp = client.get("/models/conversion-status")
        assert resp.status_code == 200
        data = _data(resp)
        assert data == {"gpt2": {"stage": "done"}}

    def test_get_conversion_status_specific_idle(self):
        """GET /models/conversion-status?model_id=unknown returns idle."""
        mock_tracker = MagicMock()
        mock_tracker.get.return_value = None
        with patch(
            "domain.infrastructure.conversion_tracker.get_tracker", return_value=mock_tracker
        ):
            resp = client.get("/models/conversion-status?model_id=unknown")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["stage"] == "idle"
        assert data["progress"] == 0


class TestGetEngineStatus:
    def test_get_engine_status_disabled(self):
        """GET /models/engine/status returns disabled when no engine."""
        resp = client.get("/models/engine/status")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["enabled"] is False
        assert data["alive"] is False


class TestReloadEngine:
    def test_reload_engine_no_engine_returns_error(self):
        """POST /models/engine/reload with no engine returns error in data."""
        resp = client.post("/models/engine/reload", json={"model_id": "gpt2"})
        assert resp.status_code == 200
        data = _data(resp)
        assert "error" in data
        assert data["error"] == "Inference engine not active"


class TestDebugProviders:
    def test_debug_providers_returns_provider_info(self):
        """GET /models/debug/providers returns provider chain status."""
        with patch("state.model", None):
            with patch("state.model_type", None):
                with patch("state.tokenizer", None):
                    with patch("state.provider", None):
                        with patch("domain.models.list_providers", return_value=[]):
                            with patch("startup_progress.STARTUP_PHASE", {"phase": "ready"}):
                                resp = client.get("/models/debug/providers")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["providers"] == {}
        assert data["startup_phase"] == "ready"


class TestMemoryCleanup:
    def test_memory_cleanup_returns_result(self):
        """POST /models/memory-cleanup returns cleanup result."""
        mock_monitor = MagicMock()
        mock_monitor.force_cleanup.return_value = {"freed_mb": 100}
        mock_monitor.stats.return_value = {"level": "NORMAL"}
        with patch(
            "domain.infrastructure.memory_pressure.get_memory_pressure_monitor",
            return_value=mock_monitor,
        ):
            resp = client.post("/models/memory-cleanup")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["cleanup"]["freed_mb"] == 100
        assert data["stats"]["level"] == "NORMAL"


class TestMemoryPressure:
    def test_memory_pressure_returns_stats(self):
        """GET /models/memory-pressure returns monitor stats."""
        mock_monitor = MagicMock()
        mock_monitor.stats.return_value = {"level": "NORMAL", "thresholds": {}}
        with patch(
            "domain.infrastructure.memory_pressure.get_memory_pressure_monitor",
            return_value=mock_monitor,
        ):
            resp = client.get("/models/memory-pressure")
        assert resp.status_code == 200
        data = _data(resp)
        assert data["level"] == "NORMAL"

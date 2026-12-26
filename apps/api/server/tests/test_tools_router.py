"""Tests for the Tools API router."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def patch_tools_engine():
    """Replace the module-level _tools_engine singleton for every test."""
    engine = MagicMock()

    engine.list_tools.return_value = [
        {"id": "writing", "name": "Writing Assistant", "description": "Help you write"},
        {"id": "translate", "name": "Translate", "description": "Translate text"},
    ]
    engine.execute = AsyncMock(
        return_value=MagicMock(success=True, output="Rendered output for testing.", error=None)
    )

    with (
        patch("apps.api.server.routers.tools._tools_engine", engine),
        patch("apps.api.server.routers.tools.require_auth_if_enabled", return_value=None),
    ):
        yield engine


@pytest.fixture
def mock_cancel_manager():
    mgr = MagicMock()
    mgr.register.return_value = "op-123"
    return mgr


@pytest.fixture
def client(patch_tools_engine, mock_cancel_manager):
    from infrastructure.exception_handlers import register_app_error_handler

    from apps.api.server.routers.tools import ToolsRouter

    with patch(
        "apps.api.server.routers.tools.get_cancel_manager", return_value=mock_cancel_manager
    ):
        router_obj = ToolsRouter()
        app = FastAPI()
        register_app_error_handler(app)
        app.include_router(router_obj.router)
        yield TestClient(app)


class TestToolsList:
    """Tests for GET /tools."""

    def test_list_tools_returns_200(self, client):
        res = client.get("/tools")
        assert res.status_code == 200

    def test_list_tools_returns_data_envelope(self, client):
        res = client.get("/tools")
        data = res.json()
        assert "data" in data
        assert "tools" in data["data"]

    def test_list_tools_returns_two_tools(self, client, patch_tools_engine):
        res = client.get("/tools")
        tools = res.json()["data"]["tools"]
        assert len(tools) == 2

    def test_list_tools_contains_writing(self, client):
        res = client.get("/tools")
        ids = [t["id"] for t in res.json()["data"]["tools"]]
        assert "writing" in ids

    def test_list_tools_contains_translate(self, client):
        res = client.get("/tools")
        ids = [t["id"] for t in res.json()["data"]["tools"]]
        assert "translate" in ids

    def test_list_tools_calls_engine(self, client, patch_tools_engine):
        client.get("/tools")
        patch_tools_engine.list_tools.assert_called_once()


class TestToolsGenerate:
    """Tests for POST /tools/{tool_id}/generate."""

    def test_generate_returns_200(self, client):
        res = client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        assert res.status_code == 200

    def test_generate_returns_sse(self, client):
        res = client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        assert "text/event-stream" in res.headers["content-type"]

    def test_generate_unknown_tool_returns_error(self, client):
        res = client.post("/tools/nonexistent/generate", json={"payload": {}})
        assert res.status_code == 200
        body = res.text
        assert "E_VAL_REQUEST" in body

    def test_generate_calls_execute(self, client, patch_tools_engine):
        client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        patch_tools_engine.execute.assert_called_once_with("writing", {"text": "hello"})

    def test_generate_respects_custom_max_tokens(self, client):
        res = client.post(
            "/tools/writing/generate", json={"payload": {"text": "hello"}, "max_tokens": 200}
        )
        assert res.status_code == 200

    def test_generate_default_temperature(self, client):
        res = client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        assert res.status_code == 200

    def test_generate_respects_custom_temperature(self, client):
        res = client.post(
            "/tools/writing/generate", json={"payload": {"text": "hello"}, "temperature": 1.5}
        )
        assert res.status_code == 200

    def test_generate_with_empty_payload(self, client):
        res = client.post("/tools/translate/generate", json={"payload": {}})
        assert res.status_code == 200

    def test_generate_execution_error(self, client, patch_tools_engine):
        patch_tools_engine.execute = AsyncMock(
            return_value=MagicMock(success=False, error="No provider available")
        )
        res = client.post("/tools/writing/generate", json={"payload": {"text": "hi"}})
        body = res.text
        assert "E_VAL_REQUEST" in body

    def test_generate_exception(self, client, patch_tools_engine):
        patch_tools_engine.execute = AsyncMock(side_effect=ValueError("bad payload"))
        res = client.post("/tools/writing/generate", json={"payload": {"bad": True}})
        body = res.text
        assert "E_VAL_REQUEST" in body

    def test_generate_stream_contains_token(self, client):
        res = client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        lines = [ln for ln in res.text.split("\n") if ln.startswith("data: ") and '"token"' in ln]
        assert len(lines) >= 1

    def test_generate_stream_ends_with_done(self, client):
        res = client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        assert '"status": "complete"' in res.text

    def test_generate_registers_cancel_op(self, client, mock_cancel_manager):
        client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        mock_cancel_manager.register.assert_called_once()
        args = mock_cancel_manager.register.call_args
        assert "tools:writing" in args.args

    def test_generate_starts_cancel_op(self, client, mock_cancel_manager):
        client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        mock_cancel_manager.start.assert_called_once_with("op-123")

    def test_generate_finishes_cancel_op(self, client, mock_cancel_manager):
        client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        mock_cancel_manager.finish.assert_called_once_with("op-123")

    def test_generate_stream_error_unknown_tool(self, client):
        res = client.post("/tools/nope/generate", json={"payload": {}})
        assert "E_VAL_REQUEST" in res.text

    def test_generate_calls_execute_with_payload(self, client, patch_tools_engine):
        client.post("/tools/writing/generate", json={"payload": {"text": "hello"}})
        patch_tools_engine.execute.assert_called_once_with("writing", {"text": "hello"})

"""Tests for the tools API router (routers/tools.py).

Covers: list_tools, generate_tool (success, unknown tool, no provider, execution error).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

_server_dir = str(Path(__file__).resolve().parents[2] / "apps" / "api" / "server")
if _server_dir not in sys.path:
    sys.path.insert(0, _server_dir)

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _mock_tools_engine():
    engine = MagicMock()
    engine.list_tools.return_value = [
        {
            "id": "write",
            "name": "Write",
            "description": "Help me write",
            "category": "creative",
            "fields": [],
            "max_tokens": 500,
        },
        {
            "id": "translate",
            "name": "Translate",
            "description": "Translate text",
            "category": "utility",
            "fields": [],
            "max_tokens": 300,
        },
    ]
    return engine


def _app():
    from routers.tools import ToolsRouter

    app = FastAPI()
    app.include_router(ToolsRouter().router)
    from infrastructure.exception_handlers import register_all_handlers

    register_all_handlers(app)
    return app


class TestListTools:
    @patch("routers.tools._tools_engine")
    def test_list_tools(self, mock_engine):
        mock_engine.list_tools.return_value = _mock_tools_engine().list_tools()
        client = TestClient(_app())
        resp = client.get("/tools")
        assert resp.status_code == 200
        tools = resp.json()["data"]["tools"]
        assert len(tools) == 2
        assert tools[0]["id"] == "write"


class TestGenerateTool:
    @patch("routers.tools._tools_engine")
    def test_generate_unknown_tool(self, mock_engine):
        mock_engine.execute = AsyncMock(
            return_value=MagicMock(success=False, error="Unknown tool: nonexistent")
        )
        client = TestClient(_app())
        resp = client.post(
            "/tools/nonexistent/generate",
            json={"payload": {}},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/event-stream; charset=utf-8"
        lines = resp.text.strip().split("\n")
        data_lines = [l for l in lines if l.startswith("data:")]
        assert len(data_lines) >= 1
        last = json.loads(data_lines[-1].removeprefix("data: ").strip())
        assert last["status"] == "error"

    @patch("routers.tools._tools_engine")
    def test_generate_execution_error(self, mock_engine):
        mock_engine.execute = AsyncMock(
            return_value=MagicMock(success=False, error="No provider available — load a model first")
        )
        client = TestClient(_app())
        resp = client.post(
            "/tools/write/generate",
            json={"payload": {}},
        )
        assert resp.status_code == 200
        lines = resp.text.strip().split("\n")
        data_lines = [l for l in lines if l.startswith("data:")]
        last = json.loads(data_lines[-1].removeprefix("data: ").strip())
        assert last["status"] == "error"

    @patch("routers.tools._tools_engine")
    def test_generate_exception(self, mock_engine):
        mock_engine.execute = AsyncMagicMock(side_effect=ValueError("bad payload"))
        client = TestClient(_app())
        resp = client.post(
            "/tools/write/generate",
            json={"payload": {"bad": True}},
        )
        assert resp.status_code == 200
        lines = resp.text.strip().split("\n")
        data_lines = [l for l in lines if l.startswith("data:")]
        last = json.loads(data_lines[-1].removeprefix("data: ").strip())
        assert last["status"] == "error"

    @patch("routers.tools.get_cancel_manager")
    @patch("routers.tools._tools_engine")
    def test_generate_success(self, mock_engine, mock_cancel):
        mock_engine.execute = AsyncMagicMock(
            return_value=MagicMock(success=True, output="Hello World", error=None)
        )

        mgr = MagicMock()
        mgr.register.return_value = "op-1"
        mock_cancel.return_value = mgr

        client = TestClient(_app())
        resp = client.post(
            "/tools/write/generate",
            json={"payload": {"topic": "AI"}},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/event-stream; charset=utf-8"
        lines = resp.text.strip().split("\n")
        data_lines = [l for l in lines if l.startswith("data:")]
        tokens = [json.loads(l.removeprefix("data: ").strip()) for l in data_lines if "token" in l]
        assert len(tokens) >= 1
        # Output delivered as a single token
        assert tokens[0].get("token") == "Hello World"

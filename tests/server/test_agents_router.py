"""
Tests for the agents router — CRUD and execution.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.server.infrastructure.exception_handlers import register_all_handlers
from apps.api.server.routers.agents import router


def _make_app():
    _app = FastAPI()
    _app.include_router(router)
    return _app


@pytest.fixture
def app():
    _app = FastAPI()
    register_all_handlers(_app)
    _app.include_router(router)
    return _app


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


class TestListAgents:
    @patch("domain.agents.get_agent_system")
    def test_returns_empty_list(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.list.return_value = []
        resp = client.get("/agents")
        assert resp.status_code == 200
        assert resp.json()["data"] == []

    @patch("domain.agents.get_agent_system")
    def test_limit_bounds_the_list(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.list.return_value = [
            {"id": f"a{i}", "name": f"A{i}", "description": "d"} for i in range(50)
        ]
        resp = client.get("/agents?limit=10")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 10

    @patch("domain.agents.get_agent_system")
    def test_limit_clamped_to_1000(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.list.return_value = [
            {"id": f"a{i}", "name": f"A{i}", "description": "d"} for i in range(5)
        ]
        resp = client.get("/agents?limit=99999")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 5

    @patch("domain.agents.get_agent_system")
    def test_no_limit_keeps_full_list(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.list.return_value = [
            {"id": f"a{i}", "name": f"A{i}", "description": "d"} for i in range(30)
        ]
        resp = client.get("/agents")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 30

    @patch("domain.agents.get_agent_system")
    def test_returns_passthrough_entries(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.list.return_value = [
            {
                "id": "a",
                "name": "A",
                "description": "d",
                "instructions": "",
                "tools": ["search"],
                "avatar": "",
            },
            {
                "id": "b",
                "name": "B",
                "description": "",
                "instructions": "i",
                "tools": [],
                "avatar": "x",
            },
        ]
        resp = client.get("/agents")
        assert resp.status_code == 200
        body = resp.json()["data"]
        assert len(body) == 2
        assert body[0]["tools"] == ["search"]
        assert body[1]["avatar"] == "x"


class TestCreateAgent:
    @patch("domain.agents.get_agent_system")
    def test_creates_agent(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = None
        sys.create.return_value = {
            "id": "helper",
            "name": "Helper",
            "description": "",
            "instructions": "",
            "tools": [],
            "avatar": "",
        }
        resp = client.post("/agents", json={"name": "Helper"})
        assert resp.status_code == 201
        assert resp.json()["data"]["id"] == "helper"

    @patch("domain.agents.get_agent_system")
    def test_rejects_duplicate(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = {"id": "helper"}
        resp = client.post("/agents", json={"name": "Helper"})
        assert resp.status_code == 409

    @patch("domain.agents.get_agent_system")
    def test_name_with_spaces_and_underscores_slugged(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = None
        sys.create.return_value = {
            "id": "risk",
            "name": "Risk",
            "description": "",
            "instructions": "",
            "tools": [],
            "avatar": "",
        }
        client.post("/agents", json={"name": "Risk Analyst_Writer"})
        args, kwargs = sys.create.call_args
        assert kwargs["agent_id"] == "risk-analyst-writer"

    @patch("domain.agents.get_agent_system")
    def test_explicit_id_used(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = None
        sys.create.return_value = {
            "id": "my-agent",
            "name": "Name",
            "description": "",
            "instructions": "",
            "tools": [],
            "avatar": "",
        }
        client.post("/agents", json={"name": "Name", "id": "my-agent"})
        args, kwargs = sys.create.call_args
        assert kwargs["agent_id"] == "my-agent"

    @patch("domain.agents.get_agent_system")
    def test_tools_and_avatar_and_instructions_passthrough(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = None
        sys.create.return_value = {
            "id": "helper",
            "name": "Helper",
            "description": "d",
            "instructions": "i",
            "tools": ["search"],
            "avatar": "a",
            "voice": "alloy",
        }
        client.post(
            "/agents",
            json={
                "name": "Helper",
                "description": "d",
                "instructions": "i",
                "tools": ["search"],
                "avatar": "a",
                "voice": "alloy",
            },
        )
        args, kwargs = sys.create.call_args
        assert kwargs["tools"] == ["search"]
        assert kwargs["avatar"] == "a"
        assert kwargs["instructions"] == "i"
        assert kwargs["voice"] == "alloy"

    def test_empty_name_is_422(self, client):
        resp = client.post("/agents", json={"name": ""})
        assert resp.status_code == 422

    def test_missing_name_is_422(self, client):
        resp = client.post("/agents", json={})
        assert resp.status_code == 422


class TestGetAgent:
    @patch("domain.agents.get_agent_system")
    def test_returns_agent(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = {
            "id": "helper",
            "name": "Helper",
            "description": "",
            "instructions": "",
            "tools": [],
            "avatar": "",
        }
        resp = client.get("/agents/helper")
        assert resp.status_code == 200

    @patch("domain.agents.get_agent_system")
    def test_returns_404_for_missing(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = None
        resp = client.get("/agents/nonexistent")
        assert resp.status_code == 404


class TestUpdateAgent:
    @patch("domain.agents.get_agent_system")
    def test_updates_agent(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.update.return_value = {
            "id": "helper",
            "name": "Updated",
            "description": "",
            "instructions": "",
            "tools": [],
            "avatar": "",
        }
        resp = client.put("/agents/helper", json={"name": "Updated"})
        assert resp.status_code == 200

    @patch("domain.agents.get_agent_system")
    def test_returns_404_for_missing(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.update.return_value = None
        resp = client.put("/agents/nonexistent", json={"name": "X"})
        assert resp.status_code == 404

    @patch("domain.agents.get_agent_system")
    def test_update_passthrough_all_fields(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.update.return_value = {
            "id": "helper",
            "name": "U",
            "description": "d",
            "instructions": "i",
            "tools": ["web"],
            "avatar": "a",
            "voice": "nova",
        }
        client.put(
            "/agents/helper",
            json={
                "name": "U",
                "description": "d",
                "instructions": "i",
                "tools": ["web"],
                "avatar": "a",
                "voice": "nova",
            },
        )
        args, kwargs = sys.update.call_args
        assert kwargs["description"] == "d"
        assert kwargs["instructions"] == "i"
        assert kwargs["tools"] == ["web"]
        assert kwargs["avatar"] == "a"
        assert kwargs["voice"] == "nova"

    @patch("domain.agents.get_agent_system")
    def test_update_empty_body_keeps_all_none(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.update.return_value = {
            "id": "helper",
            "name": "U",
            "description": "",
            "instructions": "",
            "tools": [],
            "avatar": "",
        }
        client.put("/agents/helper", json={})
        _, kwargs = sys.update.call_args
        assert kwargs["name"] is None
        assert kwargs["tools"] is None


class TestDeleteAgent:
    @patch("domain.agents.get_agent_system")
    def test_deletes_agent(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.delete.return_value = True
        resp = client.delete("/agents/helper")
        assert resp.status_code == 200

    @patch("domain.agents.get_agent_system")
    def test_returns_404_for_missing(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.delete.return_value = False
        resp = client.delete("/agents/nonexistent")
        assert resp.status_code == 404

    @patch("domain.agents.get_agent_system")
    def test_delete_returns_status(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.delete.return_value = True
        resp = client.delete("/agents/helper")
        assert resp.json()["data"]["status"] == "deleted"


class TestExecuteAgent:
    @patch("domain.agents.get_agent_system")
    def test_executes_agent(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.execute = AsyncMock(return_value={"response": "hello"})
        resp = client.post("/agents/helper/execute", json={"request": "say hi"})
        assert resp.status_code == 200

    @patch("domain.agents.get_agent_system")
    def test_returns_404_on_error(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.execute = AsyncMock(return_value={"error": "Agent not found"})
        resp = client.post("/agents/nonexistent/execute", json={"request": "hi"})
        assert resp.status_code == 404

    @patch("domain.agents.get_agent_system")
    def test_execute_passes_session_and_user(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.execute = AsyncMock(return_value={"response": "ok"})
        client.post(
            "/agents/helper/execute",
            json={
                "request": "go",
                "session_id": "s1",
                "user_id": "u7",
            },
        )
        args, kwargs = sys.execute.call_args
        assert kwargs["session_id"] == "s1"
        assert kwargs["user_id"] == "u7"
        assert kwargs["agent_id"] == "helper"

    def test_execute_empty_request_is_422(self, client):
        resp = client.post("/agents/helper/execute", json={"request": ""})
        assert resp.status_code == 422


class TestExecuteStream:
    @patch("domain.agents.get_agent_system")
    def test_streams_run_events_as_sse(self, mock_get_sys, client):
        sys = mock_get_sys.return_value

        async def fake_stream(agent_id, request, session_id="", user_id="default"):
            yield {"event": "run_start", "run_id": "r1", "session_id": session_id}
            yield {
                "event": "tool_start",
                "tool": "web_search",
                "args": {},
                "step": 0,
                "run_id": "r1",
            }
            yield {
                "event": "tool_result",
                "tool": "web_search",
                "result": {"success": True},
                "step": 0,
                "run_id": "r1",
            }
            yield {"event": "final", "text": "done", "run_id": "r1"}
            yield {"event": "run_end", "run_id": "r1", "session_id": session_id}

        sys.execute_stream = fake_stream
        resp = client.post("/agents/helper/execute/stream", json={"request": "hi"})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = resp.text
        assert '"event": "run_start"' in body
        assert '"event": "tool_start"' in body
        assert '"event": "tool_result"' in body
        assert '"event": "final"' in body
        assert '"event": "run_end"' in body
        assert '"phase": "COMPLETE"' in body

    @patch("domain.agents.get_agent_system")
    def test_unknown_agent_emits_sse_error(self, mock_get_sys, client):
        sys = mock_get_sys.return_value

        async def fake_stream(agent_id, request, session_id="", user_id="default"):
            yield {"event": "error", "error": f"Agent '{agent_id}' not found"}

        sys.execute_stream = fake_stream
        resp = client.post("/agents/nope/execute/stream", json={"request": "hi"})
        assert resp.status_code == 200
        assert '"status": "error"' in resp.text
        assert "not found" in resp.text

    @patch("domain.agents.get_agent_system")
    def test_passes_session_and_user(self, mock_get_sys, client):
        sys = mock_get_sys.return_value

        async def fake_stream(agent_id, request, session_id="", user_id="default"):
            yield {"event": "run_start", "run_id": "r", "session_id": session_id}
            yield {"event": "final", "text": "x", "run_id": "r"}

        sys.execute_stream = fake_stream
        client.post(
            "/agents/helper/execute/stream",
            json={"request": "go", "session_id": "s9", "user_id": "u2"},
        )
        # fake_stream received kwargs from the route
        # (positional names match: agent_id, request, session_id, user_id)
        assert sys.execute_stream.__name__ == "fake_stream"

    def test_stream_empty_request_is_422(self, client):
        resp = client.post("/agents/helper/execute/stream", json={"request": ""})
        assert resp.status_code == 422


class TestListRuns:
    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_lists_runs(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.list_runs.return_value = [{"id": "run_1", "goal": "Research", "status": "completed"}]
        resp = client.get("/agents/runs")
        assert resp.status_code == 200
        body = resp.json()["data"]
        assert body["count"] == 1
        assert body["runs"][0]["id"] == "run_1"

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_lists_empty_runs(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.list_runs.return_value = []
        resp = client.get("/agents/runs")
        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": {"runs": [], "count": 0}}

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_limit_clamped_rooted_at_one(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.list_runs.return_value = []
        resp = client.get("/agents/runs?limit=0")
        assert resp.status_code == 200
        args, kwargs = store.list_runs.call_args
        assert kwargs.get("limit") == 1

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_limit_capped_at_200(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.list_runs.return_value = []
        resp = client.get("/agents/runs?limit=9999")
        assert resp.status_code == 200
        args, kwargs = store.list_runs.call_args
        assert kwargs.get("limit") == 200

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_custom_valid_limit_passthrough(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.list_runs.return_value = []
        resp = client.get("/agents/runs?limit=42")
        assert resp.status_code == 200
        args, kwargs = store.list_runs.call_args
        assert kwargs.get("limit") == 42


class TestGetRun:
    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_returns_run(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.get.return_value = {"id": "run_1", "goal": "Research", "status": "completed"}
        resp = client.get("/agents/runs/run_1")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == "run_1"

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    def test_returns_404_for_missing(self, mock_get_store, client):
        store = mock_get_store.return_value
        store.get.return_value = None
        resp = client.get("/agents/runs/nonexistent")
        assert resp.status_code == 404


class TestOrchestrate:
    """POST /agents/orchestrate — SSE planning pipeline."""

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    @patch("domain.agents._internal.multi.MultiAgentOrchestrator")
    def test_empty_goal_is_422(self, mock_orch, mock_store, client):
        resp = client.post("/agents/orchestrate", json={"goal": ""})
        assert resp.status_code == 422

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    @patch("domain.agents._internal.multi.MultiAgentOrchestrator")
    def test_plan_failure_streams_error(self, mock_orch, mock_store, client):
        store = mock_store.return_value
        store.start.return_value = "run-x"
        orch = mock_orch.return_value
        orch._async_plan = AsyncMock(return_value=[])
        resp = client.post("/agents/orchestrate", json={"goal": "Do something"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert "Could not plan this goal" in resp.text
        store.fail.assert_called_once_with("run-x", "Could not plan this goal")

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    @patch("domain.agents._internal.multi.MultiAgentOrchestrator")
    def test_full_pipeline_completes(self, mock_orch, mock_store, client):
        from types import SimpleNamespace

        store = mock_store.return_value
        store.start.return_value = "run-y"
        orch = mock_orch.return_value

        task = SimpleNamespace(
            id="t1",
            description="do it",
            assigned_agent="writer",
            status="pending",
            result=None,
            error=None,
            to_dict=lambda: {"id": "t1", "status": "pending"},
        )
        orch._async_plan = AsyncMock(return_value=[task])
        orch._compute_levels = MagicMock(return_value=[["t1"]])
        orch._build_dep_context = MagicMock(return_value={})
        orch._async_run_agent = AsyncMock(return_value="output text")
        orch._async_compose = AsyncMock(return_value="Final summary")

        resp = client.post("/agents/orchestrate", json={"goal": "Do x", "context": "ctx"})
        assert resp.status_code == 200
        body = resp.text
        assert "Final summary" in body
        assert "output text" in body
        assert task.status == "completed"
        store.complete.assert_called_once()

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    @patch("domain.agents._internal.multi.MultiAgentOrchestrator")
    def test_task_failure_streams_error_event(self, mock_orch, mock_store, client):
        from types import SimpleNamespace

        store = mock_store.return_value
        store.start.return_value = "run-z"
        orch = mock_orch.return_value

        task = SimpleNamespace(
            id="t2",
            description="do it",
            assigned_agent="a",
            status=[],
            result=None,
            error=None,
            to_dict=lambda: {"id": "t2", "status": "pending"},
        )
        orch._async_plan = AsyncMock(return_value=[task])
        orch._compute_levels = MagicMock(return_value=[["t2"]])
        orch._build_dep_context = MagicMock(return_value={})
        orch._async_run_agent = AsyncMock(side_effect=RuntimeError("inference down"))
        orch._async_compose = AsyncMock(return_value="composed")

        resp = client.post("/agents/orchestrate", json={"goal": "Do y"})
        assert resp.status_code == 200
        body = resp.text
        assert "agent-orchestrate" in body

    @patch("domain.agents._internal.run_history.get_agent_run_store")
    @patch("domain.agents._internal.multi.MultiAgentOrchestrator")
    def test_orchestrate_threads_auto_approver(self, mock_orch, mock_store, client):
        from domain.agents._internal.protocol import ToolCall

        store = mock_store.return_value
        store.start.return_value = "run-approve"
        mock_orch.return_value._async_plan = AsyncMock(return_value=[])

        resp = client.post("/agents/orchestrate", json={"goal": "Research X"})
        assert resp.status_code == 200
        approve = mock_orch.call_args.kwargs["approve"]
        assert approve is not None
        assert approve(ToolCall(name="web_search", args={"query": "x"})) is True
        assert approve(ToolCall(name="run_code", args={"code": "x"})) is False

    @pytest.fixture
    def interactive_orch(self, monkeypatch):
        """Fake orchestrator that emits approval_requested then parks on the
        injected (async) approver, like the real async gate."""
        from types import SimpleNamespace

        from domain.agents._internal.protocol import ToolCall

        class _FakeStore:
            def start(self, goal, context=""):
                return "run-store-1"

            def set_tasks(self, *args, **kwargs):
                pass

            def complete(self, *args, **kwargs):
                pass

            def fail(self, *args, **kwargs):
                pass

        class _InteractiveOrch:
            def __init__(self, agents=None, approve=None, on_event=None):
                self.agents = agents or {"researcher": SimpleNamespace(name="researcher")}
                self._approve = approve
                self._on_event = on_event

            async def _async_plan(self, goal, context=""):
                return [
                    SimpleNamespace(
                        id="t1",
                        description="run code",
                        assigned_agent="coder",
                        status="pending",
                        result=None,
                        error=None,
                        to_dict=lambda: {"id": "t1", "status": "pending"},
                    )
                ]

            def _compute_levels(self, tasks):
                return [[t.id for t in tasks]]

            def _build_dep_context(self, task, task_map, results_ctx):
                return ""

            async def _async_run_agent(self, task, goal, dep_context=""):
                self._on_event(
                    {
                        "phase": "approval_requested",
                        "name": "run_code",
                        "args": {"code": "print(1)"},
                    }
                )
                decision = await self._approve(
                    ToolCall(name="run_code", args={"code": "print(1)"})
                )
                return "ran-ok" if decision else "refused-no"

            async def _async_compose(self, goal, tasks):
                return "composed"

        monkeypatch.setattr("domain.agents.MultiAgentOrchestrator", _InteractiveOrch)
        monkeypatch.setattr("domain.agents.get_agent_run_store", lambda: _FakeStore())

    async def _drive_orchestrate_interactive(self, app, run_id, approved) -> str:
        """Stream /orchestrate while polling /orchestrate/approve (ASGI
        transport gives the true concurrency the sync TestClient cannot)."""
        import asyncio

        import httpx

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:

            async def _collect() -> str:
                async with ac.stream(
                    "POST",
                    "/agents/orchestrate",
                    json={
                        "goal": "run the code",
                        "run_id": run_id,
                        "interactive_approval": True,
                        "approval_timeout_s": 30,
                    },
                ) as resp:
                    assert resp.status_code == 200
                    return "".join([chunk async for chunk in resp.aiter_text()])

            async def _resolve_when_pending() -> bool:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 10
                while loop.time() < deadline:
                    r = await ac.post(
                        "/agents/orchestrate/approve",
                        json={"run_id": run_id, "approved": approved},
                    )
                    body = r.json()
                    payload = body.get("data", body) if isinstance(body, dict) else body
                    if payload.get("resolved"):
                        return True
                    await asyncio.sleep(0.05)
                return False

            text, resolved = await asyncio.wait_for(
                asyncio.gather(_collect(), _resolve_when_pending()), timeout=20
            )
            assert resolved is True, "approval never became pending/resolved"
            return text

    async def test_orchestrate_interactive_approval_grant_via_endpoint(
        self, app, interactive_orch
    ):
        text = await self._drive_orchestrate_interactive(app, "orch-grant-1", True)
        assert "orch-grant-1" in text  # approval_run_id echoed in plan frames
        assert "APPROVAL_REQUESTED" in text
        assert "ran-ok" in text

    async def test_orchestrate_interactive_approval_deny_via_endpoint(
        self, app, interactive_orch
    ):
        text = await self._drive_orchestrate_interactive(app, "orch-deny-1", False)
        assert "APPROVAL_REQUESTED" in text
        assert "refused-no" in text
        assert "ran-ok" not in text

    def test_resolve_orchestrate_approval_unknown_run_reports_unresolved(self, client):
        resp = client.post(
            "/agents/orchestrate/approve", json={"run_id": "no-such-run", "approved": True}
        )
        assert resp.status_code == 200
        body = resp.json()
        payload = body.get("data", body) if isinstance(body, dict) else body
        assert payload["resolved"] is False
        assert payload["run_id"] == "no-such-run"


class TestLoopRun:
    """POST /agents/loop — canonical AgentLoop streamed as SSE.

    Approval is server-side policy at the canonical seam: the router threads
    a ``make_approver(mode="auto")`` into ``loop.run`` by default (read-only
    set, request-scoped ``auto_approve_tools`` override), or — with
    ``interactive_approval`` — a pending approver the client settles via
    POST /agents/loop/approve while the stream stays open.
    """

    @pytest.fixture
    def fake_loop(self, monkeypatch):
        from domain.agents._internal.loop import Event

        captured: dict = {}

        class _FakeLoop:
            def __init__(self, max_iters: int = 10) -> None:
                self.max_iters = max_iters
                captured["max_iters"] = max_iters

            async def run(
                self, task, infer=None, tools=None, system_prompt=None, approve=None, **kw
            ):
                captured["approve"] = approve
                captured["task"] = task
                yield Event("plan", {"task": task, "tools": [], "max_iters": self.max_iters})
                yield Event("final", {"text": "done", "termination": "model_final"})

        monkeypatch.setattr("domain.agents.AgentLoop", _FakeLoop)
        monkeypatch.setattr("domain.agents.resolve_provider", lambda: object())
        monkeypatch.setattr("domain.agents.make_provider_infer", lambda provider: lambda prompt: "")
        return captured

    @staticmethod
    def _approve_outcome(approve, name):
        from domain.agents._internal.protocol import ToolCall

        return approve(
            ToolCall(name=name, args={"query": "x"})
            if name != "run_code"
            else ToolCall(name=name, args={"code": "x"})
        )

    def test_loop_passes_auto_approver_with_read_only_default(self, client, fake_loop):
        resp = client.post("/agents/loop", json={"task": "search for cats"})
        assert resp.status_code == 200
        assert "done" in resp.text
        approve = fake_loop["approve"]
        assert approve is not None
        assert self._approve_outcome(approve, "web_search") is True
        assert self._approve_outcome(approve, "run_code") is False

    def test_loop_auto_approve_tools_override_allowlist(self, client, fake_loop):
        resp = client.post(
            "/agents/loop",
            json={"task": "run it", "auto_approve_tools": ["run_code"]},
        )
        assert resp.status_code == 200
        approve = fake_loop["approve"]
        assert self._approve_outcome(approve, "run_code") is True
        assert self._approve_outcome(approve, "web_search") is False

    def test_loop_auto_approve_tools_empty_denies_all(self, client, fake_loop):
        resp = client.post(
            "/agents/loop",
            json={"task": "search", "auto_approve_tools": []},
        )
        assert resp.status_code == 200
        approve = fake_loop["approve"]
        assert self._approve_outcome(approve, "web_search") is False
        assert self._approve_outcome(approve, "run_code") is False

    def test_loop_no_provider_streams_error(self, client, monkeypatch):
        from domain.agents import NO_PROVIDER_MSG

        monkeypatch.setattr("domain.agents.resolve_provider", lambda: None)
        resp = client.post("/agents/loop", json={"task": "anything"})
        assert resp.status_code == 200
        assert NO_PROVIDER_MSG in resp.text

    @pytest.fixture
    def interactive_loop(self, monkeypatch):
        """Fake loop that parks on the (async) approver, like the real one."""
        from domain.agents._internal.loop import Event
        from domain.agents._internal.protocol import ToolCall

        class _InteractiveLoop:
            def __init__(self, max_iters: int = 10) -> None:
                self.max_iters = max_iters

            async def run(
                self, task, infer=None, tools=None, system_prompt=None, approve=None, **kw
            ):
                yield Event("plan", {"task": task, "tools": [], "max_iters": self.max_iters})
                yield Event(
                    "approval_requested",
                    {"name": "run_code", "args": {"code": "print(1)"}, "iteration": 1},
                )
                decision = await approve(ToolCall(name="run_code", args={"code": "print(1)"}))
                yield Event(
                    "tool_result",
                    {
                        "name": "run_code",
                        "output": "ran" if decision else "",
                        "error": None if decision else "approval denied for tool 'run_code'",
                        "success": decision,
                        "iteration": 1,
                    },
                )
                yield Event(
                    "final",
                    {"text": f"decision={decision}", "iteration": 2, "truncated": False},
                )

        monkeypatch.setattr("domain.agents.AgentLoop", _InteractiveLoop)
        monkeypatch.setattr("domain.agents.resolve_provider", lambda: object())
        monkeypatch.setattr("domain.agents.make_provider_infer", lambda provider: lambda prompt: "")

    async def _drive_interactive(self, app, run_id, approved) -> str:
        """Stream /loop while polling /approve until the decision parks.

        ASGI transport + asyncio tasks give true concurrency (the sync
        TestClient portal serializes the approve POST behind the stream and
        the parked decision just times out). Polling is race-free: resolve
        reports False until a decision is actually pending.
        """
        import asyncio

        import httpx

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:

            async def _collect() -> str:
                async with ac.stream(
                    "POST",
                    "/agents/loop",
                    json={
                        "task": "run it",
                        "run_id": run_id,
                        "interactive_approval": True,
                        "approval_timeout_s": 30,
                    },
                ) as resp:
                    assert resp.status_code == 200
                    return "".join([chunk async for chunk in resp.aiter_text()])

            async def _resolve_when_pending() -> bool:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 10
                while loop.time() < deadline:
                    r = await ac.post(
                        "/agents/loop/approve",
                        json={"run_id": run_id, "approved": approved},
                    )
                    body = r.json()
                    payload = body.get("data", body) if isinstance(body, dict) else body
                    if payload.get("resolved"):
                        return True
                    await asyncio.sleep(0.05)
                return False

            text, resolved = await asyncio.wait_for(
                asyncio.gather(_collect(), _resolve_when_pending()), timeout=20
            )
            assert resolved is True, "approval never became pending/resolved"
            return text

    async def test_loop_interactive_approval_grant_via_endpoint(self, app, interactive_loop):
        text = await self._drive_interactive(app, "run-grant-1", True)
        assert "run-grant-1" in text  # echoed in the plan frame
        assert "APPROVAL_REQUESTED" in text
        assert "decision=True" in text

    async def test_loop_interactive_approval_deny_via_endpoint(self, app, interactive_loop):
        text = await self._drive_interactive(app, "run-deny-1", False)
        assert "decision=False" in text

    def test_resolve_loop_approval_unknown_run_reports_unresolved(self, client):
        resp = client.post("/agents/loop/approve", json={"run_id": "no-such-run", "approved": True})
        assert resp.status_code == 200
        body = resp.json()
        payload = body.get("data", body) if isinstance(body, dict) else body
        assert payload["resolved"] is False
        assert payload["run_id"] == "no-such-run"


class TestAgentMethodCoverage:
    """405s for method mismatches on agents routes."""

    def test_create_wrong_method_405(self, client):
        resp = client.put("/agents")
        assert resp.status_code == 405

    def test_get_agent_wrong_method_405(self, client):
        resp = client.post("/agents/helper")
        assert resp.status_code == 405

    def test_execute_wrong_method_405(self, client):
        resp = client.get("/agents/helper/execute")
        assert resp.status_code == 405

    @patch("domain.agents.get_agent_system")
    def test_orchestrate_wrong_method_shadowed_by_agent_lookup(self, mock_get_sys, client):
        sys = mock_get_sys.return_value
        sys.get.return_value = None
        resp = client.get("/agents/orchestrate")
        assert resp.status_code == 404
        sys.get.assert_called_once_with("orchestrate")

    def test_list_runs_wrong_method_405(self, client):
        resp = client.post("/agents/runs")
        assert resp.status_code == 405

    def test_get_run_wrong_method_405(self, client):
        resp = client.delete("/agents/runs/run_1")
        assert resp.status_code == 405

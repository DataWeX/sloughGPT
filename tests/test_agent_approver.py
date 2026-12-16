"""Approval policy tests — the requires_approval seam (card 20261101_093957).

``web_search``/``run_code`` refuse without an approver (fail-closed at
``ToolRegistry.execute``). These tests pin the policy factory's three modes
and its wiring into the multi-agent orchestrator's tool execution: auto
(read-only set) lets ``web_search`` through and keeps ``run_code`` denied,
interactive prompts for the rest, deny refuses all — and no approver at all
reproduces the old silent refusal.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from domain.agents import (
    CODING_AUTO_TOOLS,
    CODING_TOOLS,
    READ_ONLY_AUTO_TOOLS,
    AgentLoop,
    PendingApprovals,
    make_approver,
    make_pending_approver,
)
from domain.agents._internal.multi import MultiAgentOrchestrator
from domain.agents._internal.protocol import ToolCall
from domain.agents._internal.tools import ToolParam, ToolRegistry, ToolSpec


def _call(name: str, **args) -> ToolCall:
    return ToolCall(name=name, args=args or {"query": "x"})


# ── Policy units ────────────────────────────────────────────────────────


def test_auto_default_allows_read_only_denies_execution():
    approve = make_approver(mode="auto")
    assert approve(_call("web_search")) is True
    assert approve(_call("run_code", code="print(1)")) is False


def test_auto_explicit_allowlist_replaces_default():
    approve = make_approver(mode="auto", auto_tools={"run_code"})
    assert approve(_call("run_code", code="print(1)")) is True
    assert approve(_call("web_search")) is False


def test_auto_empty_allowlist_denies_everything():
    approve = make_approver(mode="auto", auto_tools=set())
    assert approve(_call("web_search")) is False


def test_auto_all_approves_every_approval_tool():
    approve = make_approver(mode="auto", auto_all=True)
    assert approve(_call("web_search")) is True
    assert approve(_call("run_code", code="print(1)")) is True


def test_interactive_auto_allows_read_only_without_prompting():
    prompted: list[ToolCall] = []

    def prompt(call: ToolCall) -> bool:
        prompted.append(call)
        return False

    approve = make_approver(mode="interactive", prompt=prompt)
    assert approve(_call("web_search")) is True
    assert prompted == [], "read-only tool must not prompt"


def test_interactive_prompts_for_the_rest_and_obeys_the_answer():
    seen: list[ToolCall] = []
    approve = make_approver(
        mode="interactive",
        prompt=lambda call: seen.append(call) or True,
    )
    call = _call("run_code", code="print(1)")
    assert approve(call) is True
    assert seen == [call]

    deny = make_approver(mode="interactive", prompt=lambda call: False)
    assert deny(call) is False


def test_interactive_without_prompt_fails_closed():
    approve = make_approver(mode="interactive")
    assert approve(_call("run_code", code="print(1)")) is False
    # ...but the read-only auto-allow still applies without a prompt.
    assert approve(_call("web_search")) is True


def test_deny_refuses_even_read_only_tools():
    approve = make_approver(mode="deny")
    assert approve(_call("web_search")) is False


def test_default_mode_is_deny():
    assert make_approver()(_call("web_search")) is False


def test_read_only_auto_tools_derived_from_registry():
    # The auto set is derived from the specs' own side_effect classes —
    # a hand-kept list that drifted from the registry would fail here.
    assert READ_ONLY_AUTO_TOOLS == ToolRegistry().gated_read_tools()
    assert READ_ONLY_AUTO_TOOLS == frozenset({"web_search"})


def test_workspace_writes_are_gated_by_default():
    approve = make_approver(mode="auto")
    assert approve(_call("workspace_write", path="x", content="y")) is False
    assert approve(_call("workspace_scaffold", template="static")) is False
    # A coding run may widen auto-approval only by explicit caller choice.
    coding = make_approver(mode="auto", auto_tools=CODING_TOOLS)
    assert coding(_call("workspace_write", path="x", content="y")) is True


def test_coding_profile_classification():
    registry = ToolRegistry()
    for name in CODING_TOOLS:
        assert registry.get(name) is not None, name
    for name in ("workspace_write", "workspace_scaffold", "run_code"):
        spec = registry.get(name)
        assert spec is not None
        assert spec.requires_approval and spec.side_effect in {"write", "execute"}
    file_read = registry.get("file_read")
    assert file_read is not None and file_read.side_effect == "read"
    assert CODING_AUTO_TOOLS == CODING_TOOLS & READ_ONLY_AUTO_TOOLS


def test_decisions_are_audit_logged_without_arg_values(caplog):
    approve = make_approver(mode="auto")
    with caplog.at_level(logging.INFO, logger="slo.agents.approver"):
        approve(_call("run_code", code="SECRET_PAYLOAD"))
    assert "run_code" in caplog.text
    assert "denied" in caplog.text
    assert "SECRET_PAYLOAD" not in caplog.text, "arg values must never reach the audit log"


# ── Multi-agent wiring ──────────────────────────────────────────────────


class _FakeSpec:
    def __init__(self, requires_approval: bool):
        self.requires_approval = requires_approval


class _FakeResult:
    success = True
    output = "tool output"


class _FakeRegistry:
    """Minimal registry double: one approval tool, one plain tool."""

    def __init__(self):
        self.executed: list[tuple[str, object]] = []

    def get(self, name: str):
        if name in ("web_search", "run_code"):
            return _FakeSpec(requires_approval=True)
        return _FakeSpec(requires_approval=False)

    def detect_tool_intent(self, text: str):
        return ("web_search", {"query": text, "num_results": 3})

    async def execute(self, name: str, args: dict, approve=None):
        self.executed.append((name, approve))
        return _FakeResult()


@pytest.fixture
def fake_registry(monkeypatch):
    registry = _FakeRegistry()
    monkeypatch.setattr("domain.agents._internal.tools.get_tool_registry", lambda: registry)
    return registry


def test_multi_auto_approver_lets_web_search_execute(fake_registry):
    orch = MultiAgentOrchestrator(approve=make_approver(mode="auto"))
    assert orch._try_execute_tool("transformers", ["web_search"]) == "tool output"
    [(name, approve)] = fake_registry.executed
    assert name == "web_search"
    assert approve is not None, "granted approval must be declared to execute()"


def test_multi_without_approver_refuses_approval_tools(fake_registry):
    orch = MultiAgentOrchestrator()
    assert orch._try_execute_tool("transformers", ["web_search"]) is None
    assert fake_registry.executed == []


def test_multi_deny_approver_refuses(fake_registry):
    orch = MultiAgentOrchestrator(approve=make_approver(mode="deny"))
    assert orch._try_execute_tool("transformers", ["web_search"]) is None
    assert fake_registry.executed == []


async def test_multi_async_auto_approver_lets_web_search_execute(fake_registry):
    orch = MultiAgentOrchestrator(approve=make_approver(mode="interactive", prompt=lambda c: True))
    result = await orch._async_try_execute_tool("transformers", ["web_search"])
    assert result == "tool output"
    [(name, approve)] = fake_registry.executed
    assert name == "web_search"
    assert approve is not None


async def test_multi_async_without_approver_refuses(fake_registry):
    orch = MultiAgentOrchestrator()
    assert await orch._async_try_execute_tool("transformers", ["web_search"]) is None
    assert fake_registry.executed == []


async def test_multi_async_pending_approver_grants_after_event(fake_registry):
    # Core interactive path: approval_requested is emitted BEFORE the parked
    # decision resolves; a grant then executes exactly once.
    pending = PendingApprovals()
    events: list[dict] = []
    orch = MultiAgentOrchestrator(
        approve=make_pending_approver(pending, "orch-1", timeout_s=5, serialize=True),
        on_event=events.append,
    )
    # run_code (not the auto-granted read-only set) so the decision parks.
    fake_registry.detect_tool_intent = lambda text: ("run_code", {"code": text})
    drive = asyncio.create_task(orch._async_try_execute_tool("transformers", ["run_code"]))
    await _await_pending(pending, "orch-1")
    assert events == [
        {"phase": "approval_requested", "name": "run_code", "args": {"code": "transformers"}}
    ]
    assert pending.resolve("orch-1", True) is True
    assert await asyncio.wait_for(drive, 5) == "tool output"
    [(name, approve)] = fake_registry.executed
    assert name == "run_code" and approve is not None


async def test_multi_async_pending_approver_deny_refuses(fake_registry):
    pending = PendingApprovals()
    orch = MultiAgentOrchestrator(
        approve=make_pending_approver(pending, "orch-1", timeout_s=5, serialize=True),
    )
    fake_registry.detect_tool_intent = lambda text: ("run_code", {"code": text})
    drive = asyncio.create_task(orch._async_try_execute_tool("transformers", ["run_code"]))
    await _await_pending(pending, "orch-1")
    assert pending.resolve("orch-1", False) is True
    assert await asyncio.wait_for(drive, 5) is None
    assert fake_registry.executed == []


async def test_multi_async_pending_decisions_serialize(fake_registry):
    # Level tasks run concurrently (asyncio.gather): two approval calls must
    # queue for the human's decision (serialize lock) instead of cancelling
    # each other's run_id future.
    pending = PendingApprovals()
    events: list[dict] = []
    orch = MultiAgentOrchestrator(
        approve=make_pending_approver(pending, "orch-1", timeout_s=5, serialize=True),
        on_event=events.append,
    )
    fake_registry.detect_tool_intent = lambda text: ("run_code", {"code": text})
    first = asyncio.create_task(orch._async_try_execute_tool("one", ["run_code"]))
    second = asyncio.create_task(orch._async_try_execute_tool("two", ["run_code"]))
    await _await_pending(pending, "orch-1")
    assert pending.resolve("orch-1", True) is True
    assert await asyncio.wait_for(first, 5) == "tool output"

    await _await_pending(pending, "orch-1")
    assert pending.resolve("orch-1", False) is True
    assert await asyncio.wait_for(second, 5) is None
    assert len(fake_registry.executed) == 1
    assert len([e for e in events if e["phase"] == "approval_requested"]) == 2


def test_multi_sync_gate_fails_closed_on_async_approver(fake_registry):
    # A coroutine decision must never be truthily waved through on the sync
    # path (the pre-existing bug shape): refuse, execute nothing.
    pending = PendingApprovals()
    orch = MultiAgentOrchestrator(approve=make_pending_approver(pending, "orch-1", timeout_s=5))
    assert orch._try_execute_tool("transformers", ["web_search"]) is None
    assert fake_registry.executed == []


# ── Pending approvals (one-way stream bridge) ───────────────────────────


async def _unused_execute(**kwargs):
    return {}


def _approval_spec(name: str, param: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"fake {name}",
        parameters=[ToolParam(param, "string", param, required=True)],
        execute=_unused_execute,
        requires_approval=True,
    )


class _LoopResult:
    def __init__(self, output: str = "tool output", error: str | None = None):
        self.output = output
        self.error = error


class _LoopRegistry:
    """Minimal ToolRegistry double for AgentLoop.run (list/get/execute)."""

    def __init__(self, specs):
        self._specs = {s.name: s for s in specs}
        self.executed: list[tuple[str, dict, object]] = []

    def list_tools(self):
        return [{"name": name} for name in self._specs]

    def get(self, name: str):
        return self._specs.get(name)

    async def execute(self, name: str, args: dict, approve=None):
        self.executed.append((name, args, approve))
        return _LoopResult()


async def _drive(registry, approve, planner):
    async def _infer(messages, specs):
        return "All done."

    return [
        ev
        async for ev in AgentLoop().run(
            "do the thing", infer=_infer, tools=registry, approve=approve, planner=planner
        )
    ]


async def _await_pending(pending: PendingApprovals, run_id: str) -> None:
    for _ in range(200):
        if pending.is_pending(run_id):
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"approval for {run_id} never became pending")


def _planner_for(call: ToolCall):
    async def planner(task: str):
        return [call]

    return planner


async def test_pending_grant_lets_tool_execute_after_request_frame():
    pending = PendingApprovals()
    registry = _LoopRegistry([_approval_spec("run_code", "code")])
    approve = make_pending_approver(pending, "run-1", timeout_s=5)
    planner = _planner_for(_call("run_code", code="print(1)"))

    drive = asyncio.create_task(_drive(registry, approve, planner))
    await _await_pending(pending, "run-1")
    assert pending.resolve("run-1", True) is True
    events = await asyncio.wait_for(drive, 5)

    kinds = [e.kind for e in events]
    assert kinds.index("approval_requested") < kinds.index("tool_result")
    requested = events[kinds.index("approval_requested")]
    assert requested.payload["name"] == "run_code"
    assert requested.payload["args"] == {"code": "print(1)"}
    assert [name for name, _args, _approve in registry.executed] == ["run_code"]
    assert events[-1].kind == "final"


async def test_pending_deny_refuses_tool_with_approval_denied_error():
    pending = PendingApprovals()
    registry = _LoopRegistry([_approval_spec("run_code", "code")])
    approve = make_pending_approver(pending, "run-1", timeout_s=5)
    planner = _planner_for(_call("run_code", code="print(1)"))

    drive = asyncio.create_task(_drive(registry, approve, planner))
    await _await_pending(pending, "run-1")
    assert pending.resolve("run-1", False) is True
    events = await asyncio.wait_for(drive, 5)

    result = next(e for e in events if e.kind == "tool_result")
    assert result.payload["error"].startswith("approval denied")
    assert registry.executed == []


async def test_pending_timeout_denies_fail_closed():
    pending = PendingApprovals()
    registry = _LoopRegistry([_approval_spec("run_code", "code")])
    approve = make_pending_approver(pending, "run-1", timeout_s=0.05)
    planner = _planner_for(_call("run_code", code="print(1)"))

    events = await _drive(registry, approve, planner)

    result = next(e for e in events if e.kind == "tool_result")
    assert result.payload["error"].startswith("approval denied")
    assert registry.executed == []
    assert pending.is_pending("run-1") is False


async def test_pending_auto_allows_read_only_set_without_waiting():
    pending = PendingApprovals()
    registry = _LoopRegistry([_approval_spec("web_search", "query")])
    approve = make_pending_approver(pending, "run-1", timeout_s=5)
    planner = _planner_for(_call("web_search", query="cats"))

    events = await _drive(registry, approve, planner)

    kinds = [e.kind for e in events]
    # Frame-first semantics: the request frame precedes the (instant) grant.
    assert kinds.index("approval_requested") < kinds.index("tool_result")
    assert [name for name, _args, _approve in registry.executed] == ["web_search"]
    assert pending.is_pending("run-1") is False


async def test_sync_approver_still_gates_through_loop():
    registry = _LoopRegistry([_approval_spec("run_code", "code")])
    planner = _planner_for(_call("run_code", code="print(1)"))

    events = await _drive(registry, make_approver(mode="deny"), planner)

    kinds = [e.kind for e in events]
    assert "approval_requested" in kinds
    result = next(e for e in events if e.kind == "tool_result")
    assert result.payload["error"].startswith("approval denied")
    assert registry.executed == []


async def test_pending_resolve_without_waiter_is_false():
    pending = PendingApprovals()
    assert pending.resolve("no-such-run", True) is False
    assert pending.is_pending("no-such-run") is False

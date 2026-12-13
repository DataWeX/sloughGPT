"""Approval policy tests — the requires_approval seam (card 20261101_093957).

``web_search``/``run_code`` refuse without an approver (fail-closed at
``ToolRegistry.execute``). These tests pin the policy factory's three modes
and its wiring into the multi-agent orchestrator's tool execution: auto
(read-only set) lets ``web_search`` through and keeps ``run_code`` denied,
interactive prompts for the rest, deny refuses all — and no approver at all
reproduces the old silent refusal.
"""

from __future__ import annotations

import logging

import pytest

from domain.agents import make_approver
from domain.agents._internal.multi import MultiAgentOrchestrator
from domain.agents._internal.protocol import ToolCall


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

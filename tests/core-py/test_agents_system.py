"""Tests for domain.agents._internal.system — AgentSystem CRUD."""

import asyncio

import pytest

import domain.agents._internal.system as _mod
from domain.agents._internal.system import AgentSystem


@pytest.fixture(autouse=True)
def _reset_and_event_loop():
    """Reset singleton and ensure event loop exists for each test."""
    _mod._default_system = None
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    yield
    _mod._default_system = None


class TestAgentSystem:
    def test_list_has_defaults(self):
        sys = AgentSystem()
        agents = sys.list()
        assert len(agents) >= 1

    def test_builtin_agents_declare_only_valid_capabilities(self):
        """Formalization gate (card 20261204_001052): a built-in agent must never
        declare a tool that silently vanishes at load. 'memory' is now a real
        capability; 'terminal' was never one and is gone from coder.

        Agents may declare ToolCapability tools (core path) or ToolRegistry
        tools (model path) — both are valid and handled by _uses_registry_tools.
        """
        from domain.agents._internal.agents import ToolCapability
        from domain.agents._internal.tools import get_tool_registry

        known_caps = {c.value for c in ToolCapability}
        known_registry = {t["name"] for t in get_tool_registry().list_tools()}
        known = known_caps | known_registry

        sys = AgentSystem()
        for agent in sys.list():
            tools = agent.get("tools", [])
            bad = [t for t in tools if t not in known]
            assert not bad, (
                f"agent '{agent.get('id')}' declares unknown tools "
                f"{bad} — not in ToolCapability or ToolRegistry"
            )

    def test_get_existing(self):
        sys = AgentSystem()
        agents = sys.list()
        first_id = agents[0]["id"]
        agent = sys.get(first_id)
        assert agent is not None
        assert agent["id"] == first_id

    def test_get_nonexistent(self):
        sys = AgentSystem()
        assert sys.get("nonexistent_xyz") is None

    def test_create_and_get(self):
        sys = AgentSystem()
        result = sys.create("test_agent_1", "Test Agent", "A test agent")
        assert result["name"] == "Test Agent"
        fetched = sys.get("test_agent_1")
        assert fetched is not None
        assert fetched["description"] == "A test agent"

    def test_create_default_tools(self):
        sys = AgentSystem()
        result = sys.create("test_agent_2", "Test Agent 2", "desc")
        assert result["tools"] == ["memory"]

    def test_update(self):
        sys = AgentSystem()
        sys.create("test_agent_3", "Old Name", "old desc")
        updated = sys.update("test_agent_3", name="New Name")
        assert updated is not None
        assert updated["name"] == "New Name"

    def test_update_nonexistent(self):
        sys = AgentSystem()
        assert sys.update("nonexistent_xyz", name="x") is None

    def test_voice_round_trip(self):
        """voice threads create -> store -> get -> update (phase-1 passthrough)."""
        sys = AgentSystem()
        sys.create("test_agent_voice", "Voice Agent", "desc", voice="alloy")
        fetched = sys.get("test_agent_voice")
        assert fetched is not None
        assert fetched["voice"] == "alloy"
        updated = sys.update("test_agent_voice", voice="nova")
        assert updated is not None
        assert updated["voice"] == "nova"

    def test_voice_defaults_to_empty(self):
        sys = AgentSystem()
        result = sys.create("test_agent_novoice", "No Voice", "desc")
        assert result["voice"] == ""

    def test_delete(self):
        sys = AgentSystem()
        sys.create("test_agent_del", "Delete Me", "desc")
        assert sys.delete("test_agent_del") is True
        assert sys.get("test_agent_del") is None

    def test_get_instructions(self):
        sys = AgentSystem()
        sys.create("test_agent_inst", "Inst Agent", "desc", instructions="Be helpful.")
        instr = sys.get_instructions("test_agent_inst")
        assert "helpful" in instr

    def test_get_instructions_nonexistent(self):
        sys = AgentSystem()
        assert sys.get_instructions("nonexistent_xyz") == ""

"""
Unified specification for the agentic system.

One place for all types: tools, intents, agents, calls, events.
Typed, extensible, importable everywhere.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


# ── Core types ──────────────────────────────────────────────────────────

@dataclass
class ToolParam:
    name: str
    type: str  # "string" | "number" | "boolean" | "array" | "object"
    required: bool = False
    description: str = ""
    default: Any = None


@dataclass
class ToolSpec:
    """A verb-convention tool registered in ToolRegistry."""
    name: str          # e.g. "operate.health", "compute.test", "model.search"
    description: str
    params: list[ToolParam] = field(default_factory=list)
    auth_scope: str = "operator"
    requires_approval: bool = False


@dataclass
class IntentSpec:
    """Maps natural-language request to ToolRegistry tool(s)."""
    name: str          # e.g. "health", "search", "lint"
    description: str
    tools: list[str]   # ordered tool names; first match wins
    params: list[ToolParam] = field(default_factory=list)

    def matches(self, request: str) -> bool:
        return self.name.lower() in request.lower()

    def extract_args(self, request: str) -> dict[str, Any]:
        args: dict[str, Any] = {}
        json_match = re.search(r"\{[^}]+\}", request)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, dict):
                    args = dict(parsed)
            except Exception:
                pass
        for param in self.params:
            if param.name not in args and param.default is not None:
                args[param.name] = param.default
        return args


@dataclass
class AgentSpec:
    """Agent definition — type + capability subset."""
    name: str
    description: str
    tools: list[str]   # verb-convention tool names from ToolRegistry
    avatar: str
    inference_tier: str = "main"
    instructions: str = ""


# ── Call & event metadata ──────────────────────────────────────────────

@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    step: int
    run_id: str | None = None


@dataclass
class AgentEvent:
    event: str           # run_start | tool_start | tool_result | final | error | run_end | context
    run_id: str | None = None
    session_id: str | None = None
    step: int | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    text: str | None = None
    error: str | None = None
    context_chars: int | None = None   # chars sent to model this turn (token proxy)
    context_budget: int | None = None  # max chars before model path halts


# ── Default specs ──────────────────────────────────────────────────────

# Tools (subset of ToolRegistry — the ones agents can call)
TOOLS: dict[str, ToolSpec] = {
    "operate.health": ToolSpec(
        name="operate.health",
        description="Run system health check",
        params=[ToolParam("include_gpu", "boolean", required=False, default=True)],
        auth_scope="operator",
    ),
    "operate.services": ToolSpec(
        name="operate.services",
        description="Check service status",
        params=[],
        auth_scope="operator",
    ),
    "operate.deploy": ToolSpec(
        name="operate.deploy",
        description="Deploy a service",
        params=[
            ToolParam("service", "string", required=True),
            ToolParam("image", "string", required=False, default=""),
            ToolParam("method", "string", required=False, default="docker"),
        ],
        auth_scope="operator",
    ),
    "operate.diagnose": ToolSpec(
        name="operate.diagnose",
        description="Analyze a failure",
        params=[ToolParam("error_text", "string", required=True)],
        auth_scope="operator",
    ),
    "compute.test": ToolSpec(
        name="compute.test",
        description="Run tests",
        params=[
            ToolParam("paths", "array", required=False, default=[]),
            ToolParam("fast_only", "boolean", required=False, default=True),
        ],
        auth_scope="operator",
    ),
    "compute.lint": ToolSpec(
        name="compute.lint",
        description="Run linting",
        params=[
            ToolParam("paths", "array", required=False, default=[]),
            ToolParam("fix", "boolean", required=False, default=False),
        ],
        auth_scope="operator",
    ),
    "compute.scaffold": ToolSpec(
        name="compute.scaffold",
        description="Scaffold workspace",
        params=[
            ToolParam("name", "string", required=True),
            ToolParam("template", "string", required=True),
        ],
        auth_scope="operator",
    ),
    "model.search": ToolSpec(
        name="model.search",
        description="Search the codebase",
        params=[ToolParam("query", "string", required=True)],
    ),
    "model.recall": ToolSpec(
        name="model.recall",
        description="Retrieve from memory",
        params=[ToolParam("query", "string", required=True)],
    ),
    "model.qa": ToolSpec(
        name="model.qa",
        description="File Q&A",
        params=[ToolParam("query", "string", required=True)],
    ),
    "model.context": ToolSpec(
        name="model.context",
        description="Get codebase context",
        params=[ToolParam("query", "string", required=True)],
    ),
}

# Intents (core path utility backend — matches request to tool)
INTENTS: list[IntentSpec] = [
    IntentSpec(
        name="health",
        description="Run system health check",
        tools=["operate.health"],
        params=[ToolParam("include_gpu", "boolean", required=False, default=True)],
    ),
    IntentSpec(
        name="services",
        description="Check service status",
        tools=["operate.services"],
        params=[],
    ),
    IntentSpec(
        name="test",
        description="Run tests",
        tools=["compute.test"],
        params=[
            ToolParam("paths", "array", required=False, default=[]),
            ToolParam("fast_only", "boolean", required=False, default=True),
        ],
    ),
    IntentSpec(
        name="deploy",
        description="Deploy a service",
        tools=["operate.deploy"],
        params=[
            ToolParam("service", "string", required=True),
            ToolParam("image", "string", required=False, default=""),
            ToolParam("method", "string", required=False, default="docker"),
        ],
    ),
    IntentSpec(
        name="diagnose",
        description="Analyze a failure",
        tools=["operate.diagnose"],
        params=[ToolParam("error_text", "string", required=True)],
    ),
    IntentSpec(
        name="search",
        description="Search the codebase",
        tools=["model.search"],
        params=[ToolParam("query", "string", required=True)],
    ),
    IntentSpec(
        name="recall",
        description="Retrieve from memory",
        tools=["model.recall"],
        params=[ToolParam("query", "string", required=True)],
    ),
    IntentSpec(
        name="qa",
        description="File Q&A",
        tools=["model.qa"],
        params=[ToolParam("query", "string", required=True)],
    ),
    IntentSpec(
        name="context",
        description="Get codebase context",
        tools=["model.context"],
        params=[ToolParam("query", "string", required=True)],
    ),
    IntentSpec(
        name="scaffold",
        description="Scaffold workspace",
        tools=["compute.scaffold"],
        params=[
            ToolParam("name", "string", required=True),
            ToolParam("template", "string", required=True),
        ],
    ),
    IntentSpec(
        name="lint",
        description="Run linting",
        tools=["compute.lint"],
        params=[
            ToolParam("paths", "array", required=False, default=[]),
            ToolParam("fix", "boolean", required=False, default=False),
        ],
    ),
]

# Agents (3 types — capability subsets)
AGENTS: dict[str, AgentSpec] = {
    "operator": AgentSpec(
        name="Operator",
        description="Utility and system operations",
        tools=[
            "operate.health", "compute.test", "operate.deploy",
            "compute.routines", "compute.schedule", "compute.run_routine",
            "compute.dispatch", "compute.list", "compute.cancel",
            "compute.status", "compute.run",
        ],
        avatar="O",
        inference_tier="fast",
        instructions=(
            "You are an operator agent. Your job is to run system health checks, "
            "tests, deployments, routines, and task queue operations. Use the "
            "available tools to execute commands and report results clearly. "
            "Never make up results — always run the actual tools."
        ),
    ),
    "engineer": AgentSpec(
        name="Engineer",
        description="Code tasks",
        tools=[
            "compute.scaffold", "compute.write", "compute.lint",
            "operate.diagnose", "model.search",
        ],
        avatar="E",
        instructions=(
            "You are an engineer agent. Your job is scaffold workspaces, write "
            "files, run lint, analyze failures, and search the codebase. Use the "
            "available tools to execute commands and report results clearly."
        ),
    ),
    "researcher": AgentSpec(
        name="Researcher",
        description="Search and analysis",
        tools=[
            "model.search", "model.recall", "model.qa", "model.context",
        ],
        avatar="R",
        instructions=(
            "You are a research assistant. Your job is web search, knowledge "
            "retrieval, file Q&A, and codebase search. Use the available tools "
            "to find accurate, well-sourced information."
        ),
    ),
}


def match_intent(request: str) -> IntentSpec | None:
    """Find the first intent whose name appears in the request (longest first)."""
    request_lower = request.lower()
    for intent in sorted(INTENTS, key=lambda i: -len(i.name)):
        if intent.name in request_lower:
            return intent
    return None


def list_intents() -> list[str]:
    return [i.name for i in INTENTS]

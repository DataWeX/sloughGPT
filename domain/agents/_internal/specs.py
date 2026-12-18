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


# ── Per-session context management ───────────────────────────────────────

@dataclass
class SessionContext:
    """Manages model context for one session across multiple turns.

    Instead of sending the full conversation history to the model every turn
    (which grows unboundedly and is all tokenized), SessionContext maintains
    per-session state and selects what to send each turn within a char budget
    (rough token proxy, ~4 chars/token). Older turns are compressed into
    summaries; the most recent turns are kept verbatim.

    Always kept verbatim:
        - system instructions
        - current user request
        - most recent tool results (within budget)
    """
    session_id: str
    max_chars: int = 8000
    reserve_chars: int = 1500  # headroom for model's response + new tool results

    # Full session history (not sent directly, source for compression)
    turns: list[dict] = field(default_factory=list)   # {role, content, name, step}
    summaries: list[str] = field(default_factory=list)  # compressed summaries of old turns

    def chars(self, text: str) -> int:
        return len(text)

    def add_turn(self, role: str, content: str, name: str | None = None, step: int | None = None) -> None:
        """Append a turn to session history."""
        self.turns.append({
            "role": role,
            "content": content,
            "name": name,
            "step": step,
        })

    def summarize_turn(self, turn: dict) -> str:
        """Compress a single turn into a short summary string."""
        role = turn["role"]
        content = turn["content"] or ""
        name = turn.get("name")
        if role == "tool":
            # Tool result: keep tool name + first 120 chars of output
            truncated = content[:120] + ("…" if len(content) > 120 else "")
            return f"tool {name or '?'}: {truncated}"
        if role == "assistant":
            # Assistant turn: keep first 200 chars of reasoning
            truncated = content[:200] + ("…" if len(content) > 200 else "")
            return f"assistant: {truncated}"
        if role == "user":
            return f"user: {content[:200]}"
        return f"{role}: {content[:100]}"

    def compress(self) -> None:
        """Compress turns older than the most recent 3 into summaries.

        Keeps verbatim: system instructions, user request, last 3 turns.
        Everything older becomes a one-line summary.
        """
        if len(self.turns) <= 3:
            return
        # Separate system/instruction turns (never compress)
        non_compressible = [t for t in self.turns if t["role"] == "system"]
        compressible = [t for t in self.turns if t["role"] != "system"]

        if len(compressible) <= 3:
            return

        # Summarize all but the last 3 compressible turns
        to_summarize = compressible[:-3]
        kept = compressible[-3:]

        summary_parts = [self.summarize_turn(t) for t in to_summarize]
        if summary_parts:
            self.summaries.append(" | ".join(summary_parts))

        self.turns = non_compressible + kept

    def messages(self, instructions: str, user_request: str) -> list[dict]:
        """Build the message list to send to the model this turn.

        Selects from session state within max_chars budget:
            1. system instructions (always)
            2. user request (always)
            3. recent summaries (compressed old context)
            4. recent verbatim turns (newest first, until budget)
        """
        msgs: list[dict] = []

        # 1. System instructions (always first)
        if instructions:
            msgs.append({"role": "system", "content": instructions})

        # 2. Current user request
        msgs.append({"role": "user", "content": user_request})

        used = sum(len(m.get("content", "")) for m in msgs)
        budget = self.max_chars - self.reserve_chars

        # 3. Summaries (oldest first, newest last — most recent context closest to model)
        summary_texts = list(self.summaries)
        summary_texts.reverse()
        for summary in summary_texts:
            if used + len(summary) + 40 > budget:  # +40 for role wrapper overhead
                break
            msgs.append({"role": "system", "content": f"[context] {summary}"})
            used += len(summary) + 40

        # 4. Recent verbatim turns (newest first)
        for turn in reversed(self.turns):
            content = turn.get("content", "")
            role = turn["role"]
            name = turn.get("name")
            entry: dict = {"role": role, "content": content}
            if name:
                entry["name"] = name
            entry_len = len(content) + 40
            if used + entry_len > budget:
                continue  # skip this turn, try older ones (they're smaller)
            msgs.append(entry)
            used += entry_len

        return msgs

    def context_chars(self, instructions: str, user_request: str) -> int:
        """Estimate chars that would be sent to the model this turn."""
        return sum(len(m.get("content", "")) for m in self.messages(instructions, user_request))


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
    "general": AgentSpec(
        name="General",
        description="General purpose assistant",
        tools=[
            "operate.health", "compute.test",
        ],
        avatar="G",
        inference_tier="fast",
        instructions=(
            "You are a general assistant. Your job is to help with everyday "
            "tasks — run system health checks, run tests, and answer questions. "
            "Use the available tools to execute commands and report results "
            "clearly. Never make up results — always run the actual tools."
        ),
    ),
    "coder": AgentSpec(
        name="Coder",
        description="Code tasks and knowledge work",
        tools=[
            "compute.scaffold", "compute.write", "compute.lint",
            "operate.diagnose", "model.search",
            "model.recall", "model.qa", "model.context",
        ],
        avatar="C",
        instructions=(
            "You are a coder agent. Your job is scaffold workspaces, write "
            "files, run lint, analyze failures, search the codebase, and answer "
            "file Q&A. Use the available tools to execute commands and report "
            "results clearly. Never make up results — always run the actual tools."
        ),
    ),
    "researcher": AgentSpec(
        name="Researcher",
        description="Search and analysis",
        tools=[
            "model.search", "model.recall", "model.qa", "model.context",
        ],
        avatar="R",
        inference_tier="main",
        instructions=(
            "You are a researcher agent. Your job is web search, knowledge "
            "retrieval, file Q&A, and codebase context. Use the available tools "
            "to find accurate, well-sourced information. Never make up results "
            "— always run the actual tools."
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

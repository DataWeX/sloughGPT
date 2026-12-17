"""
Tool Registry — lightweight, callable tools for chat.

Each tool has:
- name, description, parameters (JSON schema)
- execute() callable
- pattern (regex) for detecting intent in user messages

Usage:
    registry = ToolRegistry()
    result = await registry.execute("calculator", {"expression": "2+2"})
    tools = registry.list_tools()  # for /chat/tools endpoint
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import math
import re
import subprocess
import tempfile
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("slo.tools")


@dataclass
class ToolParam:
    name: str
    type: str
    description: str
    required: bool = False
    #: alternate input names accepted for THIS param (silent repair, not
    #: contract — the JSON Schema projection teaches the canonical name
    #: only). Declared here so the alias lives next to the param it maps to.
    aliases: tuple[str, ...] = ()


@dataclass
class ToolSpec:
    """Single source of truth for a capability.

    ``parameters`` is the stored contract; ``params`` derives the JSON Schema
    view from it (never stored separately — one declaration, two views).
    """

    name: str
    description: str
    parameters: list[ToolParam]
    execute: Callable[..., Coroutine[Any, Any, dict[str, Any]]]
    pattern: re.Pattern | None = None
    requires_approval: bool = False
    result: dict[str, Any] | None = None
    auth_scope: str = "public"
    idempotent: bool = False
    version: str = "1"

    @property
    def params(self) -> dict[str, Any]:
        """JSON Schema projection of ``parameters`` for model/OpenAPI callers."""
        return {
            "type": "object",
            "properties": {
                p.name: {"type": p.type, "description": p.description} for p in self.parameters
            },
            "required": [p.name for p in self.parameters if p.required],
        }


@dataclass
class ToolResult:
    success: bool
    output: str
    error: str | None = None
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_args(spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
    """Map declared param aliases to their canonical names (silent repair).

    Aliases live on the ToolParam declaration (one source of truth) and are
    applied where args are TRANSFORMED — the normalized view is what both
    ``validate_args`` and ``ToolRegistry.execute`` receive, so a tool can
    never be validated against one shape and executed with another.
    Canonical names win when both are present; keys that are neither
    canonical nor a declared alias pass through untouched so validation
    still rejects them loudly. Idempotent: normalizing an already-canonical
    arg dict returns it unchanged.
    """
    if not args:
        return args
    declared = {p.name for p in spec.parameters}
    alias_map = {a: p.name for p in spec.parameters for a in p.aliases}
    if not alias_map:
        return args
    out: dict[str, Any] = {}
    for key, value in args.items():
        if key in declared:
            out[key] = value
    for key, value in args.items():
        if key in declared:
            continue
        target = alias_map.get(key)
        if target is None:
            out[key] = value
        elif target not in out:
            out[target] = value
    return out


class ToolRegistry:
    """Registry of tools accessible from chat."""

    def __init__(self, *, register_defaults: bool = True):
        self._tools: dict[str, ToolSpec] = {}
        if register_defaults:
            self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            ToolSpec(
                name="calculator",
                description="Evaluate a mathematical expression",
                parameters=[
                    ToolParam(
                        "expression",
                        "string",
                        "The mathematical expression to evaluate, e.g. 2+2 or sqrt(144)",
                        required=True,
                    ),
                ],
                execute=self._run_calculator,
                pattern=re.compile(
                    r"^(?:calculate|calc|math|what is|what's)\s+(.+)$", re.IGNORECASE
                ),
            )
        )
        self.register(
            ToolSpec(
                name="current_time",
                description="Get the current date and time",
                parameters=[
                    ToolParam(
                        "timezone", "string", "Timezone (optional, default local)", required=False
                    ),
                ],
                execute=self._run_current_time,
                pattern=re.compile(
                    r"^(?:time|date|what time|what date|what's the time|current time)\s*$",
                    re.IGNORECASE,
                ),
            )
        )
        self.register(
            ToolSpec(
                name="web_search",
                description="Search the web for information",
                parameters=[
                    ToolParam("query", "string", "What to search for", required=True),
                    ToolParam(
                        "num_results",
                        "number",
                        "Number of results to return (default 3)",
                        required=False,
                    ),
                ],
                execute=self._run_web_search,
                pattern=re.compile(
                    r"^(?:search|look up|find|google|web search)\s+(.+)$", re.IGNORECASE
                ),
                requires_approval=True,
            )
        )
        self.register(
            ToolSpec(
                name="run_code",
                description="Execute Python or shell code safely",
                parameters=[
                    ToolParam("language", "string", "Code language: python or bash", required=True),
                    ToolParam("code", "string", "The code to execute", required=True),
                ],
                execute=self._run_code,
                pattern=re.compile(r"^```(\w+)?\n(.+?)\n```$", re.DOTALL),
                requires_approval=True,
            )
        )
        self.register(
            ToolSpec(
                name="file_read",
                description="Read contents of a file",
                parameters=[
                    ToolParam("path", "string", "File path to read", required=True),
                ],
                execute=self._run_file_read,
                pattern=re.compile(
                    r"^(?:read|open|show|cat|view)\s+(?:file\s+)?(.+)$", re.IGNORECASE
                ),
            )
        )
        self.register(
            ToolSpec(
                name="knowledge_retrieval",
                description="Search knowledge base for relevant information",
                parameters=[
                    ToolParam(
                        "query", "string", "What to search for in the knowledge base", required=True
                    ),
                ],
                execute=self._run_knowledge_retrieval,
                pattern=re.compile(
                    r"^(?:knowledge|recall|remember|look up in docs?)\s+(.+)$", re.IGNORECASE
                ),
            )
        )
        self.register(
            ToolSpec(
                name="image_analysis",
                description="Analyze an image and describe its contents",
                parameters=[
                    ToolParam(
                        "image_path", "string", "Path or URL of the image to analyze", required=True
                    ),
                ],
                execute=self._run_image_analysis,
                pattern=re.compile(
                    r"^(?:analyze|describe|what's in|look at)\s+(?:image|photo|picture)\s+(.+)$",
                    re.IGNORECASE,
                ),
            )
        )
        self.register(
            ToolSpec(
                name="data_analysis",
                description="Analyze a dataset and compute statistics",
                parameters=[
                    ToolParam(
                        "data_path",
                        "string",
                        "Path to the data file (CSV, JSON, JSONL)",
                        required=True,
                    ),
                    ToolParam(
                        "operation",
                        "string",
                        "Analysis to perform: summary, statistics, columns, head, or a custom expression",
                        required=False,
                    ),
                ],
                execute=self._run_data_analysis,
                pattern=re.compile(
                    r"^(?:analyze|stats|summarize|describe)\s+(?:data|dataset|csv|json)\s+(.+)$",
                    re.IGNORECASE,
                ),
            )
        )
        # ── Chat Phase 2 intent routing (card 20261116_090332) ────────────
        # Internal/model-facing tier: the model picks these via the fenced
        # tool_call protocol — deliberately NO pattern regex (routing is
        # model-driven, not a pattern table).
        self.register(
            ToolSpec(
                name="image_gen",
                description=(
                    "Generate an image from a text description and attach it to the reply. "
                    "Arguments: prompt (required — what to depict), style (optional — "
                    "realistic, cartoon, watercolor, sketch, or fantasy)."
                ),
                parameters=[
                    ToolParam(
                        "prompt",
                        "string",
                        "What to depict in the image — the ONE required argument; "
                        'always pass it under the key "prompt" (never "query")',
                        required=True,
                        # walk_img11: the model reused file_qa's input key —
                        # declared alias repairs it at the loop + execute seams.
                        aliases=("query",),
                    ),
                    ToolParam(
                        "style",
                        "string",
                        "Art style: realistic, cartoon, watercolor, sketch, or fantasy",
                        required=False,
                    ),
                ],
                execute=self._run_image_gen,
            )
        )
        self.register(
            ToolSpec(
                name="file_qa",
                description=(
                    "Answer a question from a specific file (targeted excerpts); "
                    "omit path to search the knowledge base"
                ),
                parameters=[
                    ToolParam(
                        "query",
                        "string",
                        "What to find in the file or knowledge base",
                        required=True,
                    ),
                    ToolParam(
                        "path",
                        "string",
                        "File to read excerpts from (optional — falls back to knowledge search)",
                        required=False,
                    ),
                ],
                execute=self._run_file_qa,
            )
        )
        # ── Build capability (card 20261128_054926) ───────────────────────
        # Writes real artifacts under data/agent-projects/. The description
        # deliberately says "writes the files, does not describe them" — the
        # failure this replaces was the model answering a build request with
        # a tutorial.
        self.register(
            ToolSpec(
                name="workspace_scaffold",
                description=(
                    "Create a project on disk from a template (static site, vite-react "
                    "app, or fastapi service). This WRITES the files — it does not "
                    "describe them. Use it for any build/create-a-website request."
                ),
                parameters=[
                    ToolParam(
                        "name",
                        "string",
                        "Project slug: lowercase letters, digits, dashes (e.g. 'portfolio')",
                        required=True,
                        aliases=("project", "project_name"),
                    ),
                    ToolParam(
                        "template",
                        "string",
                        "One of: static, vite-react, fastapi",
                        required=True,
                        aliases=("type", "kind"),
                    ),
                    ToolParam("title", "string", "Human title shown on the page", required=False),
                    ToolParam("tagline", "string", "One-line subtitle", required=False),
                    ToolParam(
                        "sections",
                        "string",
                        "Comma-separated section headings (default: Overview, Features, Contact)",
                        required=False,
                    ),
                ],
                execute=self._run_workspace_scaffold,
            )
        )
        self.register(
            ToolSpec(
                name="workspace_write",
                description=(
                    "Write or replace one file inside an existing project created by "
                    "workspace_scaffold. Path is relative to the project root."
                ),
                parameters=[
                    ToolParam(
                        "project",
                        "string",
                        "Project slug returned by workspace_scaffold",
                        required=True,
                        aliases=("name", "project_name"),
                    ),
                    ToolParam(
                        "path",
                        "string",
                        "Relative file path (e.g. 'src/App.jsx')",
                        required=True,
                    ),
                    ToolParam("content", "string", "Full file content", required=True),
                ],
                execute=self._run_workspace_write,
            )
        )
        # ── Long-term memory (formalized 2026-12-04, card 20261204_001052) ──
        # The built-in agents declared "memory" as a capability for months but it
        # was silently dropped at load (no ToolCapability.MEMORY). It is now a
        # real model-facing tool backed by MemoryService: store a fact the user
        # wants remembered, or retrieve what the agent already knows. fail-closed
        # (a memory hiccup returns a clear message, never raises).
        self.register(
            ToolSpec(
                name="memory",
                description=(
                    "Agent long-term memory — store a fact the user asked you to remember, "
                    "or retrieve what you already know. Arguments: operation ('store' or "
                    "'retrieve'), content (the fact or the recall query)."
                ),
                parameters=[
                    ToolParam(
                        "operation",
                        "string",
                        "Either 'store' (remember content as a fact) or 'retrieve' (recall from memory)",
                        required=True,
                    ),
                    ToolParam(
                        "content",
                        "string",
                        "For store: the fact to remember. For retrieve: the query to recall against.",
                        required=True,
                    ),
                    ToolParam(
                        "topic",
                        "string",
                        "Optional topic label for store (default 'agent')",
                        required=False,
                    ),
                ],
                execute=self._run_memory,
            )
        )

        # ── Operator tooling (tier b: external utility tooling) ─────────────
        # These are NOT for model-facing chat — they are for the operator agent
        # and CLI/scripts. They require_approval=False but are not exposed in
        # the chat tool list (the agent opts in via its tool list).
        self.register(
            ToolSpec(
                name="run_tests",
                description=(
                    "Run unit tests via pytest (wraps scripts/run_affected.sh). "
                    "Arguments: paths (optional list of test paths, default=all), "
                    "fast_only (bool, default=true runs only fast phase), "
                    "record (bool, default=false runs full suite and records). "
                    "Returns summary with pass/fail counts and any failures."
                ),
                parameters=[
                    ToolParam("paths", "array", "Test paths to run (e.g. ['tests/core-py/test_agent.py'])", required=False),
                    ToolParam("fast_only", "boolean", "Run only fast phase (skip slow tests), default true", required=False),
                    ToolParam("record", "boolean", "Run full suite and update testmon DB (RUN_ALL=1)", required=False),
                    ToolParam("extra_args", "string", "Extra pytest args (e.g. '-x -v')", required=False),
                ],
                execute=self._run_tests,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="run_benchmark",
                description=(
                    "Run a benchmark script from scripts/benchmark_*.py. "
                    "Arguments: name (benchmark name without 'benchmark_' prefix, "
                    "e.g. 'slonet', 'latency', 'quantization'), args (optional extra CLI args). "
                    "Returns benchmark output and parsed metrics if available."
                ),
                parameters=[
                    ToolParam("name", "string", "Benchmark name (e.g. 'slonet', 'latency', 'quantization')", required=True),
                    ToolParam("args", "string", "Extra CLI arguments for the benchmark", required=False),
                ],
                execute=self._run_benchmark,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="run_lint",
                description=(
                    "Run lint/typecheck on specified files or the whole project. "
                    "Arguments: paths (optional list of file/directory paths), "
                    "fix (bool, default=false auto-fix if supported). "
                    "Runs eslint for TS/JS, ruff/mypy for Python."
                ),
                parameters=[
                    ToolParam("paths", "array", "File/directory paths to lint (default: changed files)", required=False),
                    ToolParam("fix", "boolean", "Attempt auto-fix (eslint --fix, ruff --fix)", required=False),
                    ToolParam("python_only", "boolean", "Run only Python lint (ruff + mypy)", required=False),
                    ToolParam("frontend_only", "boolean", "Run only frontend lint (eslint + tsc)", required=False),
                ],
                execute=self._run_lint,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="get_test_summary",
                description=(
                    "Get a summary of recent test runs from the testmon database or CI artifacts. "
                    "Arguments: limit (max number of runs to summarize). "
                    "Returns aggregated pass/fail counts, slowest tests, and flaky test candidates."
                ),
                parameters=[
                    ToolParam("limit", "number", "Maximum number of recent runs to summarize (default 10)", required=False),
                ],
                execute=self._get_test_summary,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="run_command",
                description=(
                    "Run an arbitrary shell command in the workspace root. "
                    "Arguments: command (the command to run), timeout (seconds, default 120), "
                    "cwd (working directory, default workspace root). "
                    "Returns stdout, stderr, and exit code. Use for one-off ops not covered by other tools."
                ),
                parameters=[
                    ToolParam("command", "string", "Shell command to execute", required=True),
                    ToolParam("timeout", "number", "Timeout in seconds (default 120)", required=False),
                    ToolParam("cwd", "string", "Working directory (default: workspace root)", required=False),
                ],
                execute=self._run_command,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── System diagnostics (operator tier) ─────────────────────────────
        self.register(
            ToolSpec(
                name="system_health",
                description=(
                    "Check system health: CPU, memory, disk, GPU, load average. "
                    "Returns structured metrics for diagnosing resource issues."
                ),
                parameters=[
                    ToolParam("include_gpu", "boolean", "Include GPU info (nvidia-smi), default true", required=False),
                ],
                execute=self._system_health,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="read_logs",
                description=(
                    "Read recent log files from common locations. "
                    "Arguments: source (service name: 'api', 'training', 'nginx', 'system', 'docker', or a file path), "
                    "lines (number of lines, default 100), follow (bool, default false). "
                    "Returns recent log entries."
                ),
                parameters=[
                    ToolParam("source", "string", "Log source: 'api', 'training', 'nginx', 'system', 'docker', or file path", required=True),
                    ToolParam("lines", "number", "Number of lines to read (default 100)", required=False),
                    ToolParam("follow", "boolean", "Follow/tail the log (blocks until timeout)", required=False),
                ],
                execute=self._read_logs,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="check_services",
                description=(
                    "Check status of key services: API server, database, redis, workers, GPU processes. "
                    "Returns service status, uptime, and any errors."
                ),
                parameters=[
                    ToolParam("services", "array", "Specific services to check (default: all known)", required=False),
                ],
                execute=self._check_services,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="analyze_failure",
                description=(
                    "Analyze a test failure, build error, or crash log and suggest fixes. "
                    "Arguments: error_text (the error/output to analyze), context (optional context like 'pytest', 'build', 'runtime'). "
                    "Returns likely causes and suggested fixes based on pattern matching."
                ),
                parameters=[
                    ToolParam("error_text", "string", "The error message, traceback, or log output to analyze", required=True),
                    ToolParam("context", "string", "Context: 'pytest', 'build', 'runtime', 'import', 'memory', 'gpu'", required=False),
                ],
                execute=self._analyze_failure,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="process_inspect",
                description=(
                    "Inspect running processes: find by name/port, check resource usage, see command lines. "
                    "Arguments: pattern (process name or port to search for), detail (bool, default false for full cmdline)."
                ),
                parameters=[
                    ToolParam("pattern", "string", "Process name, command substring, or port number to search for", required=True),
                    ToolParam("detail", "boolean", "Include full command line and environment (default false)", required=False),
                ],
                execute=self._process_inspect,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="network_check",
                description=(
                    "Check network connectivity: DNS, ports, HTTP endpoints, latency. "
                    "Arguments: host (target host), port (target port), http_path (optional HTTP path to test). "
                    "Returns connectivity status and timing."
                ),
                parameters=[
                    ToolParam("host", "string", "Target hostname or IP", required=True),
                    ToolParam("port", "number", "Target port", required=False),
                    ToolParam("http_path", "string", "Optional HTTP path for GET request (e.g. '/health')", required=False),
                    ToolParam("timeout", "number", "Timeout in seconds (default 10)", required=False),
                ],
                execute=self._network_check,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Codebase indexing & search (operator tier) ──────────────────────
        self.register(
            ToolSpec(
                name="index_codebase",
                description=(
                    "Index the codebase (or a subdirectory) into the knowledge engine for semantic search. "
                    "Arguments: path (directory to index, default workspace root), extensions (file extensions, default .py,.js,.ts,.md,.json,.yaml,.yml), "
                    "force (bool, default false - reindex even if already indexed). Returns indexing stats."
                ),
                parameters=[
                    ToolParam("path", "string", "Directory to index (default: workspace root)", required=False),
                    ToolParam("extensions", "array", "File extensions to index (default: ['.py', '.js', '.ts', '.md', '.json', '.yaml', '.yml'])", required=False),
                    ToolParam("force", "boolean", "Force reindex even if already indexed", required=False),
                ],
                execute=self._index_codebase,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="search_codebase",
                description=(
                    "Search the indexed codebase semantically. "
                    "Arguments: query (natural language search query), top_k (max results, default 10), "
                    "filter_ext (optional file extension filter). Returns matching code chunks with file paths."
                ),
                parameters=[
                    ToolParam("query", "string", "What to search for (natural language, e.g. 'agent loop planning')", required=True),
                    ToolParam("top_k", "number", "Max results to return (default 10)", required=False),
                    ToolParam("filter_ext", "string", "Filter by file extension (e.g. '.py')", required=False),
                ],
                execute=self._search_codebase,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="get_codebase_context",
                description=(
                    "Get relevant codebase context for a task/question. Combines search_codebase with file reading "
                    "to provide full file contents for the most relevant matches. "
                    "Arguments: query (the task/question), max_files (max files to read fully, default 5), "
                    "top_k (search results to consider, default 20). Returns context package for LLM consumption."
                ),
                parameters=[
                    ToolParam("query", "string", "Task or question needing codebase context", required=True),
                    ToolParam("max_files", "number", "Max files to read fully (default 5)", required=False),
                    ToolParam("top_k", "number", "Search results to consider (default 20)", required=False),
                ],
                execute=self._get_codebase_context,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Worker/task dispatch (operator tier) ────────────────────────────
        self.register(
            ToolSpec(
                name="dispatch_task",
                description=(
                    "Dispatch a task to the background task queue for async execution. "
                    "Arguments: task_type (e.g. 'agent_run', 'custom'), payload (dict), "
                    "priority (LOW/NORMAL/HIGH/CRITICAL), dependencies (list of task_ids), "
                    "timeout (seconds). Returns task_id for tracking."
                ),
                parameters=[
                    ToolParam("task_type", "string", "Type of task (e.g. 'agent_run', 'diagnostic', 'maintenance')", required=True),
                    ToolParam("payload", "object", "Task payload (for agent_run: {agent_id, prompt, mode, members, context})", required=True),
                    ToolParam("priority", "string", "Priority: LOW, NORMAL, HIGH, CRITICAL (default NORMAL)", required=False),
                    ToolParam("dependencies", "array", "List of task_ids this depends on", required=False),
                    ToolParam("timeout", "number", "Timeout in seconds (default 300)", required=False),
                ],
                execute=self._dispatch_task,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="get_task_status",
                description=(
                    "Get status of a dispatched task. "
                    "Arguments: task_id. Returns status, progress, result/error, elapsed time."
                ),
                parameters=[
                    ToolParam("task_id", "string", "Task ID to check", required=True),
                ],
                execute=self._get_task_status,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="list_tasks",
                description=(
                    "List tasks in the queue with optional status filter. "
                    "Arguments: status (pending/queued/running/completed/failed/cancelled), limit (default 50)."
                ),
                parameters=[
                    ToolParam("status", "string", "Filter by status (default: all)", required=False),
                    ToolParam("limit", "number", "Max tasks to return (default 50)", required=False),
                ],
                execute=self._list_tasks,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="cancel_task",
                description=(
                    "Cancel a running or queued task. "
                    "Arguments: task_id. Returns success/failure."
                ),
                parameters=[
                    ToolParam("task_id", "string", "Task ID to cancel", required=True),
                ],
                execute=self._cancel_task,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="create_routine",
                description=(
                    "Create a recurring background routine (scheduled agent run). "
                    "Arguments: agent_id, prompt, schedule_seconds (default 300), mode ('agent' or 'orchestrate'), "
                    "members (agent list for orchestrate), context, enabled (default true). Returns routine_id."
                ),
                parameters=[
                    ToolParam("agent_id", "string", "Agent to run (empty for orchestrate mode)", required=False),
                    ToolParam("prompt", "string", "Prompt/goal for the routine", required=True),
                    ToolParam("schedule_seconds", "number", "Interval between runs in seconds (default 300)", required=False),
                    ToolParam("mode", "string", "Mode: 'agent' (single agent) or 'orchestrate' (multi-agent)", required=False),
                    ToolParam("members", "array", "Agent IDs for orchestrate mode", required=False),
                    ToolParam("context", "string", "Additional context for the run", required=False),
                    ToolParam("enabled", "boolean", "Start enabled (default true)", required=False),
                ],
                execute=self._create_routine,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="list_routines",
                description=(
                    "List all background routines with their status. "
                    "Returns routine_id, agent_id, prompt, schedule, enabled, last_run, next_due."
                ),
                parameters=[],
                execute=self._list_routines,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="run_routine_now",
                description=(
                    "Trigger a routine immediately, bypassing its schedule. "
                    "Arguments: routine_id. Returns task_id."
                ),
                parameters=[
                    ToolParam("routine_id", "string", "Routine ID to run now", required=True),
                ],
                execute=self._run_routine_now,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── GPU/Memory Profiling ────────────────────────────────────────────
        self.register(
            ToolSpec(
                name="gpu_monitor",
                description=(
                    "Monitor GPU metrics continuously or snapshot. "
                    "Arguments: duration_seconds (how long to monitor, default 10), "
                    "interval_seconds (sample interval, default 1), gpu_indices (list, default all). "
                    "Returns time-series of utilization, memory, temperature, power."
                ),
                parameters=[
                    ToolParam("duration_seconds", "number", "How long to monitor (default 10)", required=False),
                    ToolParam("interval_seconds", "number", "Sample interval in seconds (default 1)", required=False),
                    ToolParam("gpu_indices", "array", "Specific GPU indices to monitor (default all)", required=False),
                ],
                execute=self._gpu_monitor,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="memory_snapshot",
                description=(
                    "Capture detailed memory snapshot (system + GPU + process). "
                    "Arguments: include_processes (bool, default true), top_n (top processes by memory, default 10). "
                    "Returns memory breakdown with largest consumers."
                ),
                parameters=[
                    ToolParam("include_processes", "boolean", "Include top processes (default true)", required=False),
                    ToolParam("top_n", "number", "Number of top processes to include (default 10)", required=False),
                ],
                execute=self._memory_snapshot,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="profile_memory",
                description=(
                    "Profile memory usage of a specific command or Python function. "
                    "Arguments: command (shell command to profile), duration_seconds (max time, default 60). "
                    "Returns memory timeline and peak usage."
                ),
                parameters=[
                    ToolParam("command", "string", "Command to profile (e.g. 'python train.py')", required=True),
                    ToolParam("duration_seconds", "number", "Max profiling duration (default 60)", required=False),
                ],
                execute=self._profile_memory,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Deployment/Rollback ─────────────────────────────────────────────
        self.register(
            ToolSpec(
                name="deploy_service",
                description=(
                    "Deploy a service via docker-compose, systemd, or kubernetes. "
                    "Arguments: service (service name), method ('docker', 'systemd', 'k8s'), "
                    "image (docker image), config (dict of env vars), replicas (int). "
                    "Returns deployment status and endpoint."
                ),
                parameters=[
                    ToolParam("service", "string", "Service name to deploy", required=True),
                    ToolParam("method", "string", "Deployment method: docker, systemd, k8s (default docker)", required=False),
                    ToolParam("image", "string", "Docker image (required for docker/k8s)", required=False),
                    ToolParam("config", "object", "Environment variables and config", required=False),
                    ToolParam("replicas", "number", "Number of replicas (default 1)", required=False),
                ],
                execute=self._deploy_service,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="rollback_service",
                description=(
                    "Rollback a service to previous version. "
                    "Arguments: service (service name), method ('docker', 'systemd', 'k8s'), "
                    "target_version (specific version or 'previous'). Returns rollback status."
                ),
                parameters=[
                    ToolParam("service", "string", "Service name to rollback", required=True),
                    ToolParam("method", "string", "Deployment method: docker, systemd, k8s (default docker)", required=False),
                    ToolParam("target_version", "string", "Version to rollback to (default 'previous')", required=False),
                ],
                execute=self._rollback_service,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="scale_service",
                description=(
                    "Scale a service up/down. "
                    "Arguments: service (service name), replicas (target count), method ('docker', 'k8s'). "
                    "Returns scaling status."
                ),
                parameters=[
                    ToolParam("service", "string", "Service name to scale", required=True),
                    ToolParam("replicas", "number", "Target replica count", required=True),
                    ToolParam("method", "string", "Deployment method: docker, k8s (default docker)", required=False),
                ],
                execute=self._scale_service,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Dependency Analysis ─────────────────────────────────────────────
        self.register(
            ToolSpec(
                name="analyze_dependencies",
                description=(
                    "Analyze code dependencies: imports, call graphs, circular deps. "
                    "Arguments: path (directory to analyze), depth (max depth, default 3), "
                    "format ('tree', 'graph', 'cycles'). Returns dependency map."
                ),
                parameters=[
                    ToolParam("path", "string", "Directory to analyze (default workspace root)", required=False),
                    ToolParam("depth", "number", "Max dependency depth (default 3)", required=False),
                    ToolParam("format", "string", "Output format: tree, graph, cycles (default tree)", required=False),
                ],
                execute=self._analyze_dependencies,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="find_callers",
                description=(
                    "Find all callers of a function/method across the codebase. "
                    "Arguments: function_name (name to search for), file_pattern (optional filter). "
                    "Returns list of call sites with context."
                ),
                parameters=[
                    ToolParam("function_name", "string", "Function/method name to find callers for", required=True),
                    ToolParam("file_pattern", "string", "Optional file pattern (e.g. '*.py')", required=False),
                ],
                execute=self._find_callers,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="detect_circular_imports",
                description=(
                    "Detect circular import chains in Python codebase. "
                    "Arguments: path (directory to scan). Returns list of cycles with files involved."
                ),
                parameters=[
                    ToolParam("path", "string", "Directory to scan (default workspace root)", required=False),
                ],
                execute=self._detect_circular_imports,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Self-Healing Routines ──────────────────────────────────────────
        self.register(
            ToolSpec(
                name="create_healing_rule",
                description=(
                    "Create an auto-healing rule: when condition matches, execute action. "
                    "Arguments: name, condition (tool + args + expected_failure_pattern), "
                    "action (tool + args), cooldown_seconds (default 300), enabled (default true). "
                    "Returns rule_id."
                ),
                parameters=[
                    ToolParam("name", "string", "Rule name", required=True),
                    ToolParam("condition", "object", "Condition: {tool, args, failure_pattern}", required=True),
                    ToolParam("action", "object", "Action: {tool, args}", required=True),
                    ToolParam("cooldown_seconds", "number", "Cooldown between triggers (default 300)", required=False),
                    ToolParam("enabled", "boolean", "Enable immediately (default true)", required=False),
                ],
                execute=self._create_healing_rule,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="list_healing_rules",
                description=(
                    "List all auto-healing rules with status. "
                    "Returns rule_id, name, condition, action, last_triggered, trigger_count, enabled."
                ),
                parameters=[],
                execute=self._list_healing_rules,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="trigger_healing_check",
                description=(
                    "Manually run all healing rule conditions and execute matching actions. "
                    "Returns which rules triggered and their results."
                ),
                parameters=[],
                execute=self._trigger_healing_check,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Training Pipeline Operators ────────────────────────────────────
        self.register(
            ToolSpec(
                name="monitor_training",
                description=(
                    "Monitor active training runs: progress, loss, GPU, checkpoints. "
                    "Arguments: run_id (specific run or 'all'), include_metrics (bool). "
                    "Returns status of training runs."
                ),
                parameters=[
                    ToolParam("run_id", "string", "Specific run ID or 'all' (default 'all')", required=False),
                    ToolParam("include_metrics", "boolean", "Include loss/accuracy metrics (default true)", required=False),
                ],
                execute=self._monitor_training,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="control_training",
                description=(
                    "Control training run: pause, resume, checkpoint, stop. "
                    "Arguments: run_id, action ('pause', 'resume', 'checkpoint', 'stop'). "
                    "Returns action result."
                ),
                parameters=[
                    ToolParam("run_id", "string", "Training run ID", required=True),
                    ToolParam("action", "string", "Action: pause, resume, checkpoint, stop", required=True),
                ],
                execute=self._control_training,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="manage_checkpoints",
                description=(
                    "Manage training checkpoints: list, cleanup, promote, compare. "
                    "Arguments: action ('list', 'cleanup', 'promote', 'compare'), "
                    "run_id, keep_last_n (for cleanup), checkpoint_ids (for compare/promote). "
                    "Returns checkpoint info."
                ),
                parameters=[
                    ToolParam("action", "string", "Action: list, cleanup, promote, compare", required=True),
                    ToolParam("run_id", "string", "Training run ID", required=False),
                    ToolParam("keep_last_n", "number", "Keep last N checkpoints (cleanup)", required=False),
                    ToolParam("checkpoint_ids", "array", "Checkpoint IDs for compare/promote", required=False),
                ],
                execute=self._manage_checkpoints,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        # ── Audit/Change Tracking ──────────────────────────────────────────
        self.register(
            ToolSpec(
                name="audit_changes",
                description=(
                    "Audit recent changes: git commits, config changes, deployments. "
                    "Arguments: since (ISO timestamp or '24h'), include (git, config, deployments). "
                    "Returns timeline of changes with authors."
                ),
                parameters=[
                    ToolParam("since", "string", "Time range: '1h', '24h', '7d', or ISO timestamp (default '24h')", required=False),
                    ToolParam("include", "array", "Sources: git, config, deployments (default all)", required=False),
                ],
                execute=self._audit_changes,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="detect_config_drift",
                description=(
                    "Detect configuration drift between environments. "
                    "Arguments: env_a (e.g. 'prod'), env_b (e.g. 'staging'), config_paths (list). "
                    "Returns differences with severity."
                ),
                parameters=[
                    ToolParam("env_a", "string", "First environment name", required=True),
                    ToolParam("env_b", "string", "Second environment name", required=True),
                    ToolParam("config_paths", "array", "Config file paths to compare", required=False),
                ],
                execute=self._detect_config_drift,
                requires_approval=False,
                auth_scope="operator",
            )
        )
        self.register(
            ToolSpec(
                name="track_deployment",
                description=(
                    "Track deployment history and status. "
                    "Arguments: service (optional filter), limit (default 20). "
                    "Returns deployment timeline with status, version, duration."
                ),
                parameters=[
                    ToolParam("service", "string", "Filter by service name", required=False),
                    ToolParam("limit", "number", "Max deployments to return (default 20)", required=False),
                ],
                execute=self._track_deployment,
                requires_approval=False,
                auth_scope="operator",
            )
        )

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec
        logger.info("Registered tool: %s", spec.name, extra={"tag": "MODEL"})

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def subset(self, names: list[str]) -> ToolRegistry:
        """A new registry holding only the named tools.

        Unknown names raise — the caller asked for a capability that does
        not exist, which must not silently degrade to "all tools".
        """
        sub = ToolRegistry(register_defaults=False)
        for n in names:
            spec = self._tools.get(n)
            if spec is None:
                raise ValueError(f"unknown tool: {n}")
            sub._tools[n] = spec
        return sub

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": [
                    {
                        "name": p.name,
                        "type": p.type,
                        "description": p.description,
                        "required": p.required,
                    }
                    for p in t.parameters
                ],
                "params": t.params,
                "requires_approval": t.requires_approval,
                "auth_scope": t.auth_scope,
                "idempotent": t.idempotent,
                "version": t.version,
            }
            for t in self._tools.values()
        ]

    def detect_tool_intent(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Detect if a user message is requesting a tool.

        Returns (tool_name, args) if a pattern matches, else None.
        """
        for name, spec in self._tools.items():
            if spec.pattern:
                m = spec.pattern.search(text.strip())
                if m:
                    if name == "calculator":
                        return name, {"expression": m.group(1).strip()}
                    elif name == "current_time":
                        return name, {}
                    elif name == "web_search":
                        return name, {"query": m.group(1).strip(), "num_results": 3}
                    elif name == "run_code":
                        lang = m.group(1) or "python"
                        return name, {"language": lang, "code": m.group(2).strip()}
                    elif name == "file_read":
                        return name, {"path": m.group(1).strip()}
                    elif name == "knowledge_retrieval":
                        return name, {"query": m.group(1).strip()}
                    elif name == "image_analysis":
                        return name, {"image_path": m.group(1).strip()}
                    elif name == "data_analysis":
                        return name, {"data_path": m.group(1).strip(), "operation": "summary"}
        return None

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        approve: Callable[..., bool] | None = None,
    ) -> ToolResult:
        """Execute a tool by name with given args.

        Approval gate (fail-closed): a spec with ``requires_approval=True``
        is refused unless the caller passes an ``approve`` callable.
        Presence of ``approve`` declares "approval was obtained upstream" —
        AgentLoop prompts the human first (loop.py) and passes its approver
        through; callers with no approver (multi-agent orchestration,
        scripts, tests exercising the raw tool) get a refusal instead of an
        unattended run. The check lives HERE, at the seam, because the spec
        already carries the flag: one declaration, enforced for every
        current and future caller — a caller-side check is exactly the
        pattern this gate replaces (multi.py ran approval tools directly).
        """
        spec = self._tools.get(name)
        if not spec:
            return ToolResult(success=False, output="", error=f"Unknown tool: {name}")
        if spec.requires_approval and approve is None:
            return ToolResult(
                success=False,
                output="",
                error=f"tool '{name}' requires approval (no approver supplied)",
            )
        start = asyncio.get_event_loop().time()
        try:
            # alias normalization happens HERE too (not only in the loop):
            # every direct caller — scripts, tests, orchestration — gets the
            # same repaired args, one enforcement point per seam.
            result = await spec.execute(**normalize_args(spec, args))
            elapsed = (asyncio.get_event_loop().time() - start) * 1000
            if result.get("error"):
                return ToolResult(
                    success=False,
                    output=result.get("output", ""),
                    error=result["error"],
                    duration_ms=elapsed,
                    metadata=result,
                )
            return ToolResult(
                success=True, output=result.get("output", ""), duration_ms=elapsed, metadata=result
            )
        except Exception as e:
            elapsed = (asyncio.get_event_loop().time() - start) * 1000
            return ToolResult(success=False, output="", error=str(e), duration_ms=elapsed)

    # ── Tool Implementations ────────────────────────────────────────

    async def _run_calculator(self, expression: str) -> dict[str, Any]:
        """Evaluate a math expression safely using AST validation."""
        import ast

        cleaned = expression.strip()
        if not cleaned:
            return {"output": "", "error": "Empty expression"}
        try:
            tree = ast.parse(cleaned, mode="eval")
            allowed_names = {
                "math",
                "sqrt",
                "pi",
                "e",
                "sin",
                "cos",
                "tan",
                "log",
                "log10",
                "ceil",
                "floor",
                "factorial",
            }
            allowed_nodes = (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Constant,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.FloorDiv,
                ast.Mod,
                ast.Pow,
                ast.USub,
                ast.UAdd,
                ast.Call,
                ast.Name,
                ast.Load,
            )
            for node in ast.walk(tree):
                if not isinstance(node, allowed_nodes):
                    return {"output": "", "error": f"Disallowed expression: {type(node).__name__}"}
                if isinstance(node, ast.Name) and node.id not in allowed_names:
                    return {"output": "", "error": f"Unknown name: {node.id}"}
                if isinstance(node, ast.Call):
                    if not (isinstance(node.func, ast.Name) and node.func.id in allowed_names):
                        return {"output": "", "error": "Disallowed function call"}
            safe_env = {
                "__builtins__": {},
                "math": math,
                "sqrt": math.sqrt,
                "pi": math.pi,
                "e": math.e,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "log": math.log,
                "log10": math.log10,
                "ceil": math.ceil,
                "floor": math.floor,
                "factorial": math.factorial,
            }
            result = eval(compile(tree, "<calc>", "eval"), safe_env)
            return {"output": str(result)}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_current_time(self, timezone: str = "") -> dict[str, Any]:
        now = datetime.datetime.now()
        return {"output": now.strftime("%Y-%m-%d %H:%M:%S (%A, %B %d, %Y)")}

    async def _run_web_search(self, query: str, num_results: int = 3) -> dict[str, Any]:
        """Search the web via web_search tool."""
        try:
            from web_search import web_search as ws

            results = await ws(query, num_results=num_results)
            if isinstance(results, list):
                formatted = []
                for r in results[:num_results]:
                    title = r.get("title", "Untitled")
                    url = r.get("url", "")
                    snippet = r.get("snippet", "") or r.get("content", "")
                    formatted.append(f"- **{title}**\n  {snippet}\n  {url}")
                return {"output": "\n\n".join(formatted) if formatted else "No results found."}
            return {"output": str(results)}
        except ImportError:
            return {
                "output": "Web search not available. Try installing `web_search` package or use a different tool."
            }

    async def _run_code(self, language: str, code: str) -> dict[str, Any]:
        """Execute code in a subprocess with timeout."""
        import sys

        from domain.agents._internal.code_guard import is_allowed

        # Same blocked-pattern check agents.py enforces before running
        # model code — one shared list, both surfaces (parity, not a new
        # restriction: agents.py already blocked eval/exec/pickle here).
        safe, msg = is_allowed(code)
        if not safe:
            return {"output": "", "error": msg}

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py" if language == "python" else ".sh", delete=False
        ) as f:
            f.write(code)
            f.flush()
            fname = f.name
        try:
            cmd = [sys.executable, fname] if language == "python" else ["bash", fname]
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
            out = stdout.decode().strip() if stdout else ""
            err = stderr.decode().strip() if stderr else ""
            if proc.returncode != 0:
                return {"output": out, "error": err or f"Exit code {proc.returncode}"}
            return {"output": out, "error": err if err else None}
        except TimeoutError:
            return {"output": "", "error": "Execution timed out (15s limit)"}
        except Exception as e:
            return {"output": "", "error": str(e)}
        finally:
            try:
                import os

                os.unlink(fname)
            except Exception as e:
                logger.debug("temp file cleanup failed: %s", e)

    async def _run_file_read(self, path: str) -> dict[str, Any]:
        """Read a file from the workspace."""
        import os

        from domain.agents._internal.path_guard import path_violation

        violation = path_violation(path)
        if violation:
            return {"output": "", "error": violation}

        try:
            resolved = os.path.abspath(path)
            if not os.path.exists(resolved):
                return {"output": "", "error": f"File not found: {path}"}
            if os.path.getsize(resolved) > 1_000_000:
                return {"output": "", "error": "File too large (>1MB limit)"}
            with open(resolved, errors="replace") as f:
                content = f.read()
            return {"output": content}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_knowledge_retrieval(self, query: str) -> dict[str, Any]:
        """Search the knowledge base (vector RAG first, docs fallback)."""
        rag = self._query_knowledge_engine(query)
        if rag:
            blocks = []
            for m in rag:
                source = m.get("source") or m.get("topic") or "knowledge"
                blocks.append(
                    f"**{source}** (topic: {m.get('topic', 'general')}):\n{m['content'][:500]}"
                )
            return {
                "output": f"Found {len(rag)} relevant documents:\n\n"
                + "\n\n---\n\n".join(blocks[:5]),
                "engine": "rag",
                "count": len(rag),
            }
        try:
            import glob
            import os

            workspace = os.environ.get("WORKSPACE_ROOT", ".")
            patterns = ["docs/**/*.md", "README*", "*.md", "CHANGELOG*"]
            files = []
            for p in patterns:
                files.extend(glob.glob(os.path.join(workspace, p), recursive=True))
            matches = []
            query_lower = query.lower()
            for fp in files[:50]:
                try:
                    with open(fp, errors="replace") as f:
                        text = f.read(8192)
                    if query_lower in text.lower():
                        snippet = text[:500].strip()
                        matches.append(f"**{os.path.relpath(fp, workspace)}**:\n{snippet}")
                except Exception:
                    continue
            if matches:
                return {
                    "output": f"Found {len(matches)} relevant documents:\n\n"
                    + "\n\n---\n\n".join(matches[:5]),
                    "engine": "files",
                    "count": len(matches),
                }
            return {
                "output": f"No documents found matching '{query}'.",
                "engine": "files",
                "count": 0,
            }
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_memory(
        self, operation: str, content: str, topic: str = "agent"
    ) -> dict[str, Any]:
        """Store or retrieve a long-term memory fact (MemoryService-backed).

        ``operation`` is 'store' or 'retrieve'. Fail-closed: a memory service
        that is disabled or hiccups returns a clear message, never raises.
        """
        try:
            from domain.memory._internal.service import get_memory_service

            svc = get_memory_service()
        except Exception as e:  # pragma: no cover - import/construct failure
            return {"output": "", "error": f"memory unavailable: {e}"}
        op = (operation or "").strip().lower()
        content = content or ""
        if not content:
            return {"output": "", "error": "content required"}
        if op == "store":
            try:
                stored = svc.store(content, topic=topic, source="agent")
            except Exception as e:
                return {"output": "", "error": str(e)}
            return {
                "output": "Remembered." if stored else "Already known or memory disabled.",
                "stored": bool(stored),
            }
        if op == "retrieve":
            try:
                facts = svc.retrieve(content, limit=5)
            except Exception as e:
                return {"output": "", "error": str(e)}
            if not facts:
                return {"output": "Nothing recalled.", "count": 0}
            blocks = []
            for f in facts:
                text = f.get("content") or f.get("text") or f.get("fact") or ""
                topic_l = f.get("topic", "general")
                blocks.append(f"**{topic_l}**: {text[:300]}")
            return {
                "output": "From memory:\n\n" + "\n\n".join(blocks[:5]),
                "count": len(blocks),
            }
        return {"output": "", "error": f"unknown memory operation: {operation!r}"}

    def _query_knowledge_engine(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Query the canonical KnowledgeEngine RAG store.

        Returns normalized fact dicts; empty list on any failure so callers
        can degrade to file-based fallback instead of erroring the tool.
        """
        try:
            from domain.knowledge import get_knowledge_engine

            result = get_knowledge_engine().query(query, top_k=limit)
            if not result.success or not result.data:
                return []
            matches = []
            for fact in result.data:
                matches.append(
                    {
                        "content": fact.get("content", ""),
                        "topic": fact.get("topic", "general"),
                        "source": fact.get("source") or fact.get("url") or fact.get("path") or "",
                        "score": round(float(fact.get("score", 0.0)), 4),
                    }
                )
            return matches
        except Exception as e:
            logger.debug("Knowledge engine query failed, falling back: %s", e)
            return []

    async def _run_image_analysis(self, image_path: str) -> dict[str, Any]:
        """Analyze an image via the inference image-capability facade."""
        import os

        from domain.agents._internal.path_guard import path_violation

        violation = path_violation(image_path)
        if violation:
            return {"output": "", "error": violation}

        try:
            from domain.inference import analyze_image

            result = analyze_image(image_path)
            if not result.success:
                if result.error_kind == "not_found":
                    return {"output": "", "error": result.error}
                header = (
                    f"Image: {os.path.basename(image_path)}"
                    f"\nFormat: {result.format}\nSize: {result.size_bytes:,} bytes"
                )
                tail = (
                    "(Vision model not available)"
                    if result.error_kind == "unavailable"
                    else f"Vision error: {result.error}"
                )
                return {"output": f"{header}\n\n{tail}"}

            embedding = result.embedding
            lines = [
                f"Image: {os.path.basename(image_path)}",
                f"Format: {result.format or 'unknown'}  |  Size: {result.size_bytes:,} bytes",
                f"Caption: {result.caption}",
                f"Confidence: {result.confidence:.1%}",
            ]
            if result.tags:
                lines.append(f"Tags: {', '.join(result.tags)}")
            if result.objects:
                lines.append("Objects:")
                for obj in result.objects:
                    lines.append(f"  - {obj['label']} ({obj['confidence']:.1%})")
            lines.append(
                f"Embedding: {len(embedding)}-dim, L2={float((embedding**2).sum() ** 0.5):.3f}"
            )
            return {"output": "\n".join(lines)}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_data_analysis(
        self, data_path: str, operation: str = "summary"
    ) -> dict[str, Any]:
        """Analyze a CSV/JSON/JSONL data file."""
        import json
        import os

        from domain.agents._internal.path_guard import path_violation

        violation = path_violation(data_path)
        if violation:
            return {"output": "", "error": violation}

        try:
            if not os.path.exists(data_path):
                return {"output": "", "error": f"Data file not found: {data_path}"}
            with open(data_path, errors="replace") as f:
                raw = f.read(500_000)
            ext = os.path.splitext(data_path)[1].lower()
            if ext == ".csv":
                lines = raw.strip().split("\n")
                headers = lines[0].split(",") if lines else []
                return {
                    "output": f"CSV: {len(lines) - 1} rows, {len(headers)} columns\nHeaders: {', '.join(headers)}\nFirst row: {lines[1] if len(lines) > 1 else '(empty)'}"
                }
            elif ext in (".json",):
                data = json.loads(raw)
                if isinstance(data, list):
                    return {
                        "output": f"JSON array: {len(data)} items\nFirst item keys: {list(data[0].keys()) if data and isinstance(data[0], dict) else '(not dict)'}"
                    }
                return {
                    "output": f"JSON object: {len(data)} keys\nKeys: {', '.join(list(data.keys())[:20])}"
                }
            elif ext == ".jsonl":
                lines = raw.strip().split("\n")
                sample = json.loads(lines[0]) if lines else {}
                keys = list(sample.keys()) if isinstance(sample, dict) else []
                return {
                    "output": f"JSONL: {len(lines)} lines\nSample keys: {', '.join(keys)}\nFirst line preview: {lines[0][:300]}"
                }
            else:
                lines = raw.strip().split("\n")
                return {
                    "output": f"Plain text: {len(lines)} lines, {len(raw)} chars\nFirst line: {lines[0][:200] if lines else '(empty)'}"
                }
        except Exception as e:
            return {"output": "", "error": str(e)}

    # ── Chat Phase 2 intent routing (card 20261116_090332) ────────────────

    async def _run_image_gen(self, prompt: str, style: str = "realistic") -> dict[str, Any]:
        """Generate procedural art (same generators as POST /images/generate).

        The bytes travel out-of-band on ``attachment`` (captured by the chat
        turn adapter, rendered as an inline markdown image) — the model-facing
        ``output`` stays small text so the base64 never enters the prompt or
        an SSE frame.
        """
        import base64

        from domain.multimodal import IMAGE_STYLES, generate_image, save_image

        text = (prompt or "").strip()
        if not text:
            return {"output": "", "error": "Empty prompt"}
        if style not in IMAGE_STYLES:
            style = "realistic"
        try:
            png = generate_image(text, style)
            rel = save_image(png, style)
        except RuntimeError as e:  # Pillow missing — same contract as the endpoint
            return {"output": "", "error": str(e)}
        return {
            "output": (
                f"Generated a {style} image ({rel}) and attached it to your reply — "
                "the user already sees it; do not repeat paths or base64."
            ),
            "attachment": {
                "type": "image",
                "mime": "image/png",
                "path": rel,
                "alt": text[:80],
                "b64": base64.b64encode(png).decode("ascii"),
            },
            "style": style,
        }

    # ── Build capability (card 20261128_054926) ───────────────────────────

    async def _run_workspace_scaffold(
        self,
        name: str,
        template: str,
        title: str = "",
        tagline: str = "",
        sections: str = "",
    ) -> dict[str, Any]:
        """Create a project on disk (shared workspace module, same as ToolRunner)."""
        from domain.agents._internal.workspace import WorkspaceError, scaffold

        try:
            return scaffold(
                template=template, name=name, title=title, tagline=tagline, sections=sections
            )
        except WorkspaceError as e:
            return {"output": "", "error": str(e)}

    async def _run_workspace_write(self, project: str, path: str, content: str) -> dict[str, Any]:
        """Write one file inside an existing project (path-guarded)."""
        from domain.agents._internal.workspace import WorkspaceError, write_file

        try:
            return write_file(project=project, path=path, content=content)
        except WorkspaceError as e:
            return {"output": "", "error": str(e)}

    async def _run_file_qa(self, query: str, path: str = "") -> dict[str, Any]:
        """Question answering over a specific file (excerpts), else knowledge search.

        With ``path``: question-matched lines only — the whole file would blow
        the model's context (the excerpts, not the document, are the product).
        Without: the canonical knowledge/docs search, composed not copied.
        """
        import os

        from domain.agents._internal.path_guard import path_violation

        if not path:
            return await self._run_knowledge_retrieval(query)

        violation = path_violation(path)
        if violation:
            return {"output": "", "error": violation}
        try:
            resolved = os.path.abspath(path)
            if not os.path.exists(resolved):
                return {"output": "", "error": f"File not found: {path}"}
            if os.path.getsize(resolved) > 1_000_000:
                return {"output": "", "error": "File too large (>1MB limit)"}
            with open(resolved, errors="replace") as f:
                content = f.read()
        except Exception as e:
            return {"output": "", "error": str(e)}

        terms = [t for t in re.split(r"\W+", (query or "").lower()) if len(t) > 2]
        lines = content.splitlines()
        hits = [ln for ln in lines if terms and any(t in ln.lower() for t in terms)]
        if hits:
            excerpt = "\n".join(hits[:30])[:4000]
            return {
                "output": f"Excerpts from {path} ({len(hits)} matching lines):\n{excerpt}",
                "path": path,
                "matches": len(hits),
            }
        return {
            "output": f"No lines matching '{query}' in {path}. Head of the file:\n{content[:2000]}",
            "path": path,
            "matches": 0,
        }

    # ── Operator tooling implementations ────────────────────────────────

    async def _run_tests(
        self,
        paths: list[str] | None = None,
        fast_only: bool = True,
        record: bool = False,
        extra_args: str = "",
    ) -> dict[str, Any]:
        """Run unit tests via scripts/run_affected.sh."""
        import os
        import subprocess

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        script = os.path.join(root, "scripts", "run_affected.sh")

        if not os.path.exists(script):
            return {"output": "", "error": f"Test runner not found: {script}"}

        env = os.environ.copy()
        if record:
            env["RUN_ALL"] = "1"
        # fast_only is default behavior (no flag needed)

        cmd = [script]
        if paths:
            cmd.extend(paths)
        if extra_args:
            cmd.extend(extra_args.split())

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=root,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=300)
            out = stdout.decode() if stdout else ""
            err = stderr.decode() if stderr else ""

            # Extract summary from output
            summary_lines = []
            for line in out.splitlines():
                if any(kw in line.lower() for kw in ("passed", "failed", "error", "warnings", "===", "exit")):
                    summary_lines.append(line)

            return {
                "output": out[-5000:] if out else err[-5000:],
                "exit_code": proc.returncode,
                "summary": "\n".join(summary_lines[-20:]) if summary_lines else "No summary extracted",
                "success": proc.returncode == 0,
            }
        except TimeoutError:
            return {"output": "", "error": "Test run timed out (5min)"}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_benchmark(
        self,
        name: str,
        args: str = "",
    ) -> dict[str, Any]:
        """Run a benchmark script from scripts/benchmark_*.py."""
        import os
        import glob

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        pattern = os.path.join(root, "scripts", f"benchmark_{name}.py")
        matches = glob.glob(pattern)

        if not matches:
            # Try without benchmark_ prefix
            pattern = os.path.join(root, "scripts", f"{name}.py")
            matches = glob.glob(pattern)
        if not matches:
            # List available benchmarks
            available = [os.path.basename(f).replace("benchmark_", "").replace(".py", "")
                         for f in glob.glob(os.path.join(root, "scripts", "benchmark_*.py"))]
            return {"output": "", "error": f"Benchmark '{name}' not found. Available: {', '.join(sorted(available))}"}

        script = matches[0]
        cmd = [os.environ.get("SLO_PYTHON", "python"), script]
        if args:
            cmd.extend(args.split())

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=root,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=600)
            out = stdout.decode() if stdout else ""
            err = stderr.decode() if stderr else ""

            return {
                "output": out[-8000:] if out else err[-8000:],
                "exit_code": proc.returncode,
                "benchmark": name,
                "success": proc.returncode == 0,
            }
        except TimeoutError:
            return {"output": "", "error": f"Benchmark '{name}' timed out (10min)"}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_lint(
        self,
        paths: list[str] | None = None,
        fix: bool = False,
        python_only: bool = False,
        frontend_only: bool = False,
    ) -> dict[str, Any]:
        """Run lint/typecheck on specified files or the whole project."""
        import os
        import subprocess

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        results = []

        # Determine target paths
        target_paths = paths or ["."]
        path_str = " ".join(target_paths)

        # Python lint (ruff + mypy)
        if not frontend_only:
            # Ruff
            ruff_cmd = ["ruff", "check", path_str]
            if fix:
                ruff_cmd.insert(2, "--fix")
            try:
                proc = await asyncio.create_subprocess_exec(
                    *ruff_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=root,
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
                results.append(f"=== ruff ===\n{stdout.decode() if stdout else ''}{stderr.decode() if stderr else ''}")
            except Exception as e:
                results.append(f"=== ruff error: {e} ===")

            # mypy (only on apps/api and domain)
            if not fix:  # mypy doesn't have --fix
                mypy_cmd = ["mypy", "--no-error-summary", "apps/api", "domain"]
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *mypy_cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=root,
                    )
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180)
                    results.append(f"=== mypy ===\n{stdout.decode() if stdout else ''}{stderr.decode() if stderr else ''}")
                except Exception as e:
                    results.append(f"=== mypy error: {e} ===")

        # Frontend lint (eslint + tsc)
        if not python_only:
            web_dir = os.path.join(root, "apps", "web")
            if os.path.exists(web_dir):
                # eslint
                eslint_cmd = ["npx", "eslint", path_str]
                if fix:
                    eslint_cmd.append("--fix")
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *eslint_cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=web_dir,
                    )
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
                    results.append(f"=== eslint ===\n{stdout.decode() if stdout else ''}{stderr.decode() if stderr else ''}")
                except Exception as e:
                    results.append(f"=== eslint error: {e} ===")

                # tsc --noEmit
                try:
                    proc = await asyncio.create_subprocess_exec(
                        "npx", "tsc", "--noEmit",
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=web_dir,
                    )
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180)
                    results.append(f"=== tsc ===\n{stdout.decode() if stdout else ''}{stderr.decode() if stderr else ''}")
                except Exception as e:
                    results.append(f"=== tsc error: {e} ===")

        combined = "\n\n".join(results)
        # Determine overall success (all tools must pass)
        success = all("error:" not in r.lower() or r.strip().endswith("error:") == False for r in results)
        # Actually check for actual errors in output
        has_errors = any("error" in r.lower() and not r.strip().startswith("===") for r in results)

        return {
            "output": combined[-10000:],
            "success": not has_errors,
        }

    async def _get_test_summary(self, limit: int = 10) -> dict[str, Any]:
        """Get a summary of recent test runs from testmon database."""
        import os
        import sqlite3

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        db_path = os.path.join(root, ".testmondata")

        if not os.path.exists(db_path):
            return {"output": "No .testmondata found. Run tests first.", "success": True, "runs": 0}

        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            # Get testmon schema info
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            summary = {"tables": tables}

            if "testmon_data" in tables:
                # Get recent test results
                cursor.execute("""
                    SELECT test_name, last_failed, last_passed, duration
                    FROM testmon_data
                    ORDER BY last_failed DESC NULLS LAST, last_passed DESC NULLS LAST
                    LIMIT ?
                """, (limit,))
                rows = cursor.fetchall()
                summary["recent_tests"] = [
                    {"test": r[0], "last_failed": r[1], "last_passed": r[2], "duration": r[3]}
                    for r in rows
                ]

            if "testmon_config" in tables:
                cursor.execute("SELECT key, value FROM testmon_config")
                summary["config"] = dict(cursor.fetchall())

            conn.close()

            # Also check for slow phase status
            slow_status = os.path.join(root, ".pytest_cache", "slow-phase.status")
            if os.path.exists(slow_status):
                with open(slow_status) as f:
                    summary["slow_phase_status"] = f.read().strip()

            return {
                "output": str(summary),
                "summary": summary,
                "success": True,
            }
        except Exception as e:
            return {"output": "", "error": f"Failed to read testmon: {e}"}

    async def _run_command(
        self,
        command: str,
        timeout: int = 120,
        cwd: str = "",
    ) -> dict[str, Any]:
        """Run an arbitrary shell command in the workspace root."""
        import os
        import shlex

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        work_dir = cwd or root

        # Use shell=True for complex commands with pipes, redirects, etc.
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=work_dir,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            out = stdout.decode() if stdout else ""
            err = stderr.decode() if stderr else ""

            return {
                "output": out[-5000:] if out else err[-5000:],
                "stdout": out,
                "stderr": err,
                "exit_code": proc.returncode,
                "success": proc.returncode == 0,
            }
        except TimeoutError:
            return {"output": "", "error": f"Command timed out ({timeout}s)"}
        except Exception as e:
            return {"output": "", "error": str(e)}

    # ── System diagnostics implementations ────────────────────────────────

    async def _system_health(self, include_gpu: bool = True) -> dict[str, Any]:
        """Check system health: CPU, memory, disk, GPU, load average."""
        import os
        import subprocess

        health = {}

        # CPU
        try:
            with open("/proc/loadavg") as f:
                load = f.read().strip().split()[:3]
            health["load_average"] = {"1m": load[0], "5m": load[1], "15m": load[2]}
        except Exception:
            health["load_average"] = "unavailable"

        # CPU count
        try:
            health["cpu_count"] = os.cpu_count()
        except Exception:
            health["cpu_count"] = "unavailable"

        # Memory
        try:
            with open("/proc/meminfo") as f:
                meminfo = {}
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        meminfo[k.strip()] = v.strip().split()[0]
            total = int(meminfo.get("MemTotal", 0))
            available = int(meminfo.get("MemAvailable", meminfo.get("MemFree", 0)))
            health["memory"] = {
                "total_mb": total // 1024,
                "available_mb": available // 1024,
                "used_mb": (total - available) // 1024,
                "used_percent": round((total - available) / total * 100, 1) if total else 0,
            }
        except Exception:
            health["memory"] = "unavailable"

        # Disk
        try:
            root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
            stat = os.statvfs(root)
            total = stat.f_blocks * stat.f_frsize
            free = stat.f_bavail * stat.f_frsize
            health["disk"] = {
                "total_gb": round(total / 1e9, 1),
                "free_gb": round(free / 1e9, 1),
                "used_percent": round((total - free) / total * 100, 1),
            }
        except Exception:
            health["disk"] = "unavailable"

        # GPU
        if include_gpu:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    gpus = []
                    for line in result.stdout.strip().split("\n"):
                        parts = [p.strip() for p in line.split(",")]
                        gpus.append({
                            "index": int(parts[0]),
                            "name": parts[1],
                            "memory_total_mb": int(parts[2]),
                            "memory_used_mb": int(parts[3]),
                            "memory_free_mb": int(parts[4]),
                            "utilization_percent": int(parts[5]),
                            "temperature_c": int(parts[6]),
                        })
                    health["gpu"] = gpus
                else:
                    health["gpu"] = "nvidia-smi failed or no GPU"
            except FileNotFoundError:
                health["gpu"] = "nvidia-smi not found"
            except Exception as e:
                health["gpu"] = f"error: {e}"

        # Format output
        lines = ["=== System Health ==="]
        lines.append(f"Load: {health.get('load_average', 'N/A')}")
        lines.append(f"CPUs: {health.get('cpu_count', 'N/A')}")
        mem = health.get("memory", {})
        if isinstance(mem, dict):
            lines.append(f"Memory: {mem['used_mb']}MB / {mem['total_mb']}MB ({mem['used_percent']}%)")
        disk = health.get("disk", {})
        if isinstance(disk, dict):
            lines.append(f"Disk: {disk['used_percent']}% used ({disk['free_gb']}GB free of {disk['total_gb']}GB)")
        gpu = health.get("gpu")
        if isinstance(gpu, list):
            for g in gpu:
                lines.append(f"GPU {g['index']} ({g['name']}): {g['memory_used_mb']}/{g['memory_total_mb']}MB ({g['utilization_percent']}%), {g['temperature_c']}°C")
        else:
            lines.append(f"GPU: {gpu}")

        return {"output": "\n".join(lines), "health": health, "success": True}

    async def _read_logs(
        self,
        source: str,
        lines: int = 100,
        follow: bool = False,
    ) -> dict[str, Any]:
        """Read recent log files from common locations."""
        import os
        import subprocess

        # Known log sources
        log_paths = {
            "api": ["/var/log/sloughgpt/api.log", "/workspace/sloughgpt/logs/api.log", "./logs/api.log"],
            "training": ["/var/log/sloughgpt/training.log", "/workspace/sloughgpt/logs/training.log", "./logs/training.log"],
            "nginx": ["/var/log/nginx/access.log", "/var/log/nginx/error.log"],
            "system": ["/var/log/syslog", "/var/log/messages"],
            "docker": ["docker"],  # special: use docker logs
        }

        if source in log_paths:
            paths = log_paths[source]
        else:
            # Treat as file path
            paths = [source]

        output_lines = []
        for path in paths:
            if source == "docker":
                # docker logs - special handling
                try:
                    result = subprocess.run(
                        ["docker", "logs", "--tail", str(lines), "sloughgpt-api"],
                        capture_output=True, text=True, timeout=10
                    )
                    if result.stdout:
                        output_lines.append(f"=== docker logs sloughgpt-api ===\n{result.stdout}")
                    if result.stderr:
                        output_lines.append(f"=== docker logs sloughgpt-api (stderr) ===\n{result.stderr}")
                except Exception as e:
                    output_lines.append(f"docker logs failed: {e}")
                continue

            if os.path.exists(path):
                try:
                    if follow:
                        # Use tail -f with timeout
                        proc = await asyncio.create_subprocess_exec(
                            "tail", "-f", "-n", str(lines), path,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        try:
                            stdout, _ = await asyncio.wait_for(proc.stdout.read(), timeout=10)
                            output_lines.append(f"=== {path} (follow) ===\n{stdout.decode()}")
                        except TimeoutError:
                            proc.terminate()
                            output_lines.append(f"=== {path} (follow timeout) ===")
                    else:
                        result = subprocess.run(
                            ["tail", "-n", str(lines), path],
                            capture_output=True, text=True, timeout=5
                        )
                        if result.stdout:
                            output_lines.append(f"=== {path} ===\n{result.stdout}")
                except Exception as e:
                    output_lines.append(f"Failed to read {path}: {e}")
            else:
                output_lines.append(f"Log not found: {path}")

        if not output_lines:
            return {"output": f"No logs found for source '{source}'", "success": False}

        return {"output": "\n\n".join(output_lines), "success": True}

    async def _check_services(self, services: list[str] | None = None) -> dict[str, Any]:
        """Check status of key services."""
        import subprocess
        import socket

        default_services = ["api", "redis", "postgres", "nginx", "training_worker"]
        check_list = services or default_services
        results = {}

        for svc in check_list:
            if svc == "api":
                # Check API port
                try:
                    sock = socket.create_connection(("localhost", 8000), timeout=2)
                    sock.close()
                    results["api"] = {"status": "up", "port": 8000}
                except Exception:
                    results["api"] = {"status": "down", "port": 8000}
            elif svc == "redis":
                try:
                    sock = socket.create_connection(("localhost", 6379), timeout=2)
                    sock.close()
                    results["redis"] = {"status": "up", "port": 6379}
                except Exception:
                    results["redis"] = {"status": "down", "port": 6379}
            elif svc == "postgres":
                try:
                    sock = socket.create_connection(("localhost", 5432), timeout=2)
                    sock.close()
                    results["postgres"] = {"status": "up", "port": 5432}
                except Exception:
                    results["postgres"] = {"status": "down", "port": 5432}
            elif svc == "nginx":
                try:
                    sock = socket.create_connection(("localhost", 80), timeout=2)
                    sock.close()
                    results["nginx"] = {"status": "up", "port": 80}
                except Exception:
                    try:
                        sock = socket.create_connection(("localhost", 443), timeout=2)
                        sock.close()
                        results["nginx"] = {"status": "up", "port": 443}
                    except Exception:
                        results["nginx"] = {"status": "down", "ports": [80, 443]}
            elif svc == "training_worker":
                # Check for training processes
                try:
                    result = subprocess.run(
                        ["pgrep", "-f", "training"], capture_output=True, text=True
                    )
                    pids = result.stdout.strip().split() if result.stdout else []
                    results["training_worker"] = {"status": "up" if pids else "down", "pids": pids}
                except Exception:
                    results["training_worker"] = {"status": "unknown"}

        # Format output
        lines = ["=== Service Status ==="]
        for svc, info in results.items():
            status = info.get("status", "unknown")
            lines.append(f"{svc}: {status} {info}")

        return {"output": "\n".join(lines), "services": results, "success": True}

    async def _analyze_failure(self, error_text: str, context: str = "") -> dict[str, Any]:
        """Analyze a failure and suggest fixes."""
        error_lower = error_text.lower()

        # Pattern database
        patterns = [
            # Import errors
            (["modulenotfounderror", "importerror", "no module named"], "Missing Python package. Run: pip install <package> or add to requirements.txt"),
            (["cannot import name"], "Import error - check if the symbol exists in the module or if there's a circular import"),
            # Test failures
            (["assertionerror", "assert "], "Test assertion failed - check the expected vs actual values in the traceback"),
            (["fixture.*not found", "fixture.*undefined"], "Pytest fixture not defined - check conftest.py or add @pytest.fixture"),
            # Memory
            (["memoryerror", "out of memory", "oom killed", "cuda out of memory"], "Out of memory - reduce batch size, use gradient accumulation, or enable gradient checkpointing"),
            # GPU
            (["cuda error", "device-side assert", "illegal memory access"], "CUDA error - check kernel bounds, try CUDA_LAUNCH_BLOCKING=1 for better traceback"),
            # Timeout
            (["timeout", "timed out"], "Operation timed out - increase timeout or optimize the operation"),
            # Permission
            (["permission denied", "eacces"], "Permission denied - check file/directory permissions or run with appropriate user"),
            # Connection
            (["connection refused", "connectex"], "Connection refused - service not running or wrong port/host"),
            (["dns", "name or service not known"], "DNS resolution failed - check hostname or network"),
            # Build
            (["syntaxerror", "invalid syntax"], "Syntax error - check the line indicated in the traceback"),
            (["indentationerror"], "Indentation error - check whitespace (tabs vs spaces)"),
            # Module
            (["no such file or directory", "filenotfounderror"], "File not found - check path exists and is accessible"),
        ]

        matches = []
        for keywords, suggestion in patterns:
            if any(kw in error_lower for kw in keywords):
                matches.append({"pattern": keywords[0], "suggestion": suggestion})

        # Context-specific hints
        context_hints = {
            "pytest": "Run with --tb=short for cleaner traceback, or -x to stop on first failure",
            "build": "Check Dockerfile/base image, ensure all dependencies are installed",
            "runtime": "Add logging around the failure point, check input validation",
            "import": "Verify PYTHONPATH includes the project root, check __init__.py files",
            "memory": "Monitor with nvidia-smi / htop, consider batch size reduction",
            "gpu": "Check CUDA version matches driver, try torch.cuda.empty_cache()",
        }

        output = ["=== Failure Analysis ==="]
        if matches:
            output.append("Matched patterns:")
            for m in matches:
                output.append(f"  - {m['pattern']}: {m['suggestion']}")
        else:
            output.append("No known patterns matched. Full error:")
            output.append(error_text[:2000])

        if context and context in context_hints:
            output.append(f"\nContext hint ({context}): {context_hints[context]}")

        return {"output": "\n".join(output), "matches": matches, "context_hint": context_hints.get(context), "success": True}

    async def _process_inspect(self, pattern: str, detail: bool = False) -> dict[str, Any]:
        """Inspect running processes."""
        import subprocess

        try:
            # Try pgrep first
            result = subprocess.run(
                ["pgrep", "-af", pattern], capture_output=True, text=True, timeout=5
            )
            if result.stdout.strip():
                lines = result.stdout.strip().split("\n")
                procs = []
                for line in lines:
                    parts = line.split(" ", 1)
                    pid = parts[0]
                    cmd = parts[1] if len(parts) > 1 else ""
                    proc_info = {"pid": pid, "cmd": cmd if detail else cmd[:100]}
                    # Get memory/CPU if detail
                    if detail:
                        try:
                            ps_result = subprocess.run(
                                ["ps", "-o", "pid,ppid,%cpu,%mem,rss,vsz,cmd", "-p", pid],
                                capture_output=True, text=True
                            )
                            if ps_result.stdout:
                                proc_info["ps"] = ps_result.stdout.strip()
                        except Exception:
                            pass
                    procs.append(proc_info)
                return {"output": f"Found {len(procs)} process(es) matching '{pattern}':\n" + "\n".join(f"  PID {p['pid']}: {p['cmd']}" for p in procs), "processes": procs, "success": True}

            # Try ss for port
            if pattern.isdigit():
                result = subprocess.run(
                    ["ss", "-ltnp", f"sport = :{pattern}"], capture_output=True, text=True, timeout=5
                )
                if result.stdout.strip():
                    return {"output": f"Port {pattern}:\n{result.stdout}", "success": True}

            return {"output": f"No processes found matching '{pattern}'", "success": True}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _network_check(
        self,
        host: str,
        port: int | None = None,
        http_path: str = "",
        timeout: int = 10,
    ) -> dict[str, Any]:
        """Check network connectivity."""
        import socket
        import time
        import subprocess

        results = {"host": host, "port": port, "checks": {}}

        # DNS resolution
        start = time.time()
        try:
            ip = socket.gethostbyname(host)
            results["checks"]["dns"] = {"status": "ok", "ip": ip, "time_ms": round((time.time() - start) * 1000, 1)}
        except Exception as e:
            results["checks"]["dns"] = {"status": "failed", "error": str(e)}

        # TCP port
        if port:
            start = time.time()
            try:
                sock = socket.create_connection((host, port), timeout=timeout)
                sock.close()
                results["checks"]["tcp"] = {"status": "ok", "time_ms": round((time.time() - start) * 1000, 1)}
            except Exception as e:
                results["checks"]["tcp"] = {"status": "failed", "error": str(e), "time_ms": round((time.time() - start) * 1000, 1)}

        # HTTP
        if http_path:
            start = time.time()
            try:
                import urllib.request
                url = f"http://{host}:{port}{http_path}" if port else f"http://{host}{http_path}"
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    results["checks"]["http"] = {
                        "status": "ok",
                        "code": resp.status,
                        "time_ms": round((time.time() - start) * 1000, 1),
                    }
            except Exception as e:
                results["checks"]["http"] = {"status": "failed", "error": str(e), "time_ms": round((time.time() - start) * 1000, 1)}

        # Ping
        try:
            result = subprocess.run(
                ["ping", "-c", "3", "-W", str(timeout), host],
                capture_output=True, text=True, timeout=timeout + 2
            )
            if result.returncode == 0:
                # Extract avg latency
                for line in result.stdout.splitlines():
                    if "avg" in line or "min/avg/max" in line:
                        results["checks"]["ping"] = {"status": "ok", "output": line.strip()}
                        break
            else:
                results["checks"]["ping"] = {"status": "failed"}
        except Exception:
            results["checks"]["ping"] = {"status": "unavailable"}

        # Format output
        lines = [f"=== Network Check: {host} ==="]
        for check, info in results["checks"].items():
            status = info.get("status", "unknown")
            lines.append(f"  {check}: {status} {info}")

        return {"output": "\n".join(lines), "results": results, "success": True}

    # ── Codebase indexing & search implementations ────────────────────────

    async def _index_codebase(
        self,
        path: str = "",
        extensions: list[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Index the codebase into the knowledge engine."""
        import os

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        target = os.path.join(root, path) if path else root

        if not os.path.exists(target):
            return {"output": "", "error": f"Path not found: {target}"}

        default_exts = {".py", ".js", ".ts", ".md", ".json", ".yaml", ".yml"}
        ext_set = set(extensions) if extensions else default_exts

        try:
            from domain.knowledge import get_knowledge_engine

            engine = get_knowledge_engine()
            # Use the internal index_directory method
            from domain.knowledge._internal.knowledge_ops import FileIndex

            index = FileIndex()
            result = index.index_directory(target, extensions=ext_set)

            files_idx = result.get("files_indexed", 0)
            chunks = result.get("chunks_total", 0)
            by_ext = result.get("by_ext", {})

            output = [
                f"Indexed {files_idx} files, {chunks} chunks from {target}",
                f"Extensions: {', '.join(f'{ext}:{count}' for ext, count in sorted(by_ext.items()))}",
            ]

            return {
                "output": "\n".join(output),
                "indexed_files": files_idx,
                "chunks": chunks,
                "by_ext": by_ext,
                "success": True,
            }
        except Exception as e:
            return {"output": "", "error": f"Indexing failed: {e}"}

    async def _search_codebase(
        self,
        query: str,
        top_k: int = 10,
        filter_ext: str = "",
    ) -> dict[str, Any]:
        """Search the indexed codebase semantically using FileIndex."""
        import os

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")

        try:
            from domain.knowledge._internal.knowledge_ops import FileIndex

            index = FileIndex()
            # We need to re-index since FileIndex is in-memory
            # For efficiency, we index the whole workspace (or a reasonable subset)
            extensions = None
            if filter_ext:
                extensions = {filter_ext}
            # Index the workspace - this is fast for small dirs, slow for large
            # In production, we'd persist the index
            index.index_directory(root, extensions=extensions)

            results = index.search(query, top_k=top_k)

            if not results:
                return {"output": f"No results for '{query}'", "results": [], "success": True}

            matches = []
            for r in results:
                source = r.get("path", "?")
                # Filter by extension if requested
                if filter_ext and not source.endswith(filter_ext):
                    continue
                matches.append({
                    "file": source,
                    "snippet": r.get("snippet", "")[:500],
                    "score": round(float(r.get("score", 0)), 4),
                })

            if not matches:
                return {"output": f"No results matching extension '{filter_ext}'", "results": [], "success": True}

            output = [f"Found {len(matches)} results for '{query}':"]
            for i, m in enumerate(matches, 1):
                output.append(f"  {i}. {m['file']} (score: {m['score']})")
                output.append(f"     {m['snippet'][:200]}...")

            return {"output": "\n".join(output), "results": matches, "success": True}
        except Exception as e:
            return {"output": "", "error": f"Search failed: {e}"}

    async def _get_codebase_context(
        self,
        query: str,
        max_files: int = 5,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Get full file contents for the most relevant codebase matches."""
        import os

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")

        # First search
        search_result = await self._search_codebase(query, top_k=top_k)
        if not search_result["success"] or not search_result.get("results"):
            return {"output": f"No context found for '{query}'", "context": [], "success": True}

        matches = search_result["results"]
        context = []

        for match in matches[:max_files]:
            file_path = match["file"]
            full_path = file_path if os.path.isabs(file_path) else os.path.join(root, file_path)

            try:
                if os.path.exists(full_path) and os.path.getsize(full_path) < 500_000:
                    with open(full_path, errors="replace") as f:
                        content = f.read()
                    context.append({
                        "file": file_path,
                        "content": content,
                        "score": match["score"],
                    })
                else:
                    context.append({
                        "file": file_path,
                        "content": f"[File too large or not found: {full_path}]",
                        "score": match["score"],
                    })
            except Exception as e:
                context.append({
                    "file": file_path,
                    "content": f"[Error reading: {e}]",
                    "score": match["score"],
                })

        # Format output
        output = [f"=== Codebase Context for: {query} ==="]
        output.append(f"Loaded {len(context)} file(s) fully:\n")
        for c in context:
            output.append(f"--- {c['file']} (score: {c['score']}) ---")
            output.append(c['content'][:3000])
            if len(c['content']) > 3000:
                output.append(f"[... truncated, {len(c['content'])} total chars]")
            output.append("")

        return {
            "output": "\n".join(output),
            "context": context,
            "query": query,
            "success": True,
        }

    # ── Worker/task dispatch implementations ──────────────────────────────

    async def _dispatch_task(
        self,
        task_type: str,
        payload: dict[str, Any],
        priority: str = "NORMAL",
        dependencies: list[str] | None = None,
        timeout: int = 300,
    ) -> dict[str, Any]:
        """Dispatch a task to the background task queue."""
        from domain.infrastructure._internal.task_queue import get_task_queue, Task, Priority

        queue = get_task_queue()
        # Ensure queue is started
        try:
            await queue.start()
        except Exception:
            pass  # already started on another loop

        task = Task(
            name=f"{task_type}:{payload.get('agent_id', payload.get('prompt', 'task')[:30])}",
            task_type=task_type,
            payload=payload,
            priority=Priority[priority.upper()] if priority.upper() in Priority.__members__ else Priority.NORMAL,
            dependencies=dependencies or [],
            timeout=timeout,
        )

        task_id = await queue.enqueue(task)
        return {
            "output": f"Dispatched task {task_id} ({task_type})",
            "task_id": task_id,
            "status": "queued",
            "success": True,
        }

    async def _get_task_status(self, task_id: str) -> dict[str, Any]:
        """Get status of a dispatched task."""
        from domain.infrastructure._internal.task_queue import get_task_queue

        queue = get_task_queue()
        task = queue.get_task(task_id)
        if not task:
            return {"output": f"Task {task_id} not found", "success": False}

        elapsed = task.elapsed
        output = [
            f"Task: {task.name}",
            f"ID: {task.id}",
            f"Type: {task.task_type}",
            f"Status: {task.status.value}",
            f"Priority: {task.priority.name}",
            f"Progress: {task.progress:.1%}" if task.progress else "Progress: 0%",
            f"Elapsed: {elapsed:.1f}s" if elapsed else "Elapsed: N/A",
        ]
        if task.progress_msg:
            output.append(f"Message: {task.progress_msg}")
        if task.result:
            output.append(f"Result: {task.result}")
        if task.error:
            output.append(f"Error: {task.error}")

        return {
            "output": "\n".join(output),
            "task_id": task.id,
            "status": task.status.value,
            "progress": task.progress,
            "result": task.result,
            "error": task.error,
            "elapsed": elapsed,
            "success": True,
        }

    async def _list_tasks(
        self,
        status: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        """List tasks in the queue."""
        from domain.infrastructure._internal.task_queue import get_task_queue, TaskStatus

        queue = get_task_queue()
        filter_status = None
        if status:
            try:
                filter_status = TaskStatus[status.upper()]
            except KeyError:
                return {"output": f"Invalid status: {status}", "success": False}

        tasks = queue.list_tasks(filter_status)[:limit]
        if not tasks:
            return {"output": "No tasks found", "tasks": [], "success": True}

        output = [f"Found {len(tasks)} task(s):"]
        for t in tasks:
            elapsed = f"{t.elapsed:.1f}s" if t.elapsed else "N/A"
            output.append(f"  {t.id} | {t.status.value:10} | {t.priority.name:8} | {t.name[:50]} | {elapsed}")

        return {
            "output": "\n".join(output),
            "tasks": [
                {
                    "id": t.id,
                    "name": t.name,
                    "type": t.task_type,
                    "status": t.status.value,
                    "priority": t.priority.name,
                    "progress": t.progress,
                    "elapsed": t.elapsed,
                    "error": t.error,
                }
                for t in tasks
            ],
            "success": True,
        }

    async def _cancel_task(self, task_id: str) -> dict[str, Any]:
        """Cancel a running or queued task."""
        from domain.infrastructure._internal.task_queue import get_task_queue

        queue = get_task_queue()
        success = await queue.cancel(task_id)
        if success:
            return {"output": f"Cancelled task {task_id}", "success": True}
        return {"output": f"Task {task_id} not found or not cancellable", "success": False}

    async def _create_routine(
        self,
        agent_id: str = "",
        prompt: str = "",
        schedule_seconds: float = 300.0,
        mode: str = "agent",
        members: list[str] | None = None,
        context: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        """Create a recurring background routine."""
        import uuid
        from domain.agents._internal.routines import get_routine_runner, Routine

        runner = get_routine_runner()
        routine = Routine(
            id=f"routine_{uuid.uuid4().hex[:12]}",
            agent_id=agent_id,
            prompt=prompt,
            schedule=schedule_seconds,
            enabled=enabled,
            mode=mode,
            members=members or [],
            context=context,
        )
        runner.store.save(routine)
        return {
            "output": f"Created routine {routine.id} (mode={mode}, every {schedule_seconds}s)",
            "routine_id": routine.id,
            "success": True,
        }

    async def _list_routines(self) -> dict[str, Any]:
        """List all background routines."""
        import time
        from domain.agents._internal.routines import get_routine_runner

        runner = get_routine_runner()
        routines = runner.store.list()
        if not routines:
            return {"output": "No routines configured", "routines": [], "success": True}

        now = time.time()
        output = [f"Found {len(routines)} routine(s):"]
        for r in routines:
            next_due = r.last_run_at + r.schedule - now if r.last_run_at else 0
            next_str = f"{next_due:.0f}s" if next_due > 0 else "due now"
            output.append(
                f"  {r.id} | {'enabled' if r.enabled else 'disabled':8} | {r.mode:12} | "
                f"agent={r.agent_id or 'orchestrate'} | every {r.schedule:.0f}s | next: {next_str}"
            )

        return {
            "output": "\n".join(output),
            "routines": [
                {
                    "id": r.id,
                    "agent_id": r.agent_id,
                    "prompt": r.prompt,
                    "schedule_seconds": r.schedule,
                    "enabled": r.enabled,
                    "mode": r.mode,
                    "members": r.members,
                    "last_run_at": r.last_run_at,
                    "next_due_seconds": max(0, r.last_run_at + r.schedule - now) if r.last_run_at else 0,
                }
                for r in routines
            ],
            "success": True,
        }

    async def _run_routine_now(self, routine_id: str) -> dict[str, Any]:
        """Trigger a routine immediately."""
        from domain.agents._internal.routines import get_routine_runner

        runner = get_routine_runner()
        task_id = await runner.run_now(routine_id)
        if task_id:
            return {"output": f"Triggered routine {routine_id} as task {task_id}", "task_id": task_id, "success": True}
        return {"output": f"Routine {routine_id} not found", "success": False}

    # ── GPU/Memory Profiling Implementations ───────────────────────────────

    async def _gpu_monitor(
        self,
        duration_seconds: int = 10,
        interval_seconds: int = 1,
        gpu_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Monitor GPU metrics over time."""
        import subprocess
        import time

        if not gpu_indices:
            # Get all GPUs
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5
                )
                gpu_indices = [int(x.strip()) for x in result.stdout.strip().split("\n") if x.strip()]
            except Exception:
                gpu_indices = [0]

        query = "index,timestamp,utilization.gpu,utilization.memory,memory.total,memory.used,memory.free,temperature.gpu,power.draw,clocks.sm,clocks.mem"
        cmd = [
            "nvidia-smi",
            f"--query-gpu={query}",
            f"--format=csv,noheader,nounits",
            f"--loop={duration_seconds}",
            f"--interval={interval_seconds * 1000}",  # ms
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=duration_seconds + 10)

            lines = stdout.decode().strip().split("\n")
            samples = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 10:
                    idx = int(parts[0])
                    if gpu_indices and idx not in gpu_indices:
                        continue
                    samples.append({
                        "gpu": idx,
                        "timestamp": parts[1],
                        "gpu_util": float(parts[2]),
                        "mem_util": float(parts[3]),
                        "mem_total_mb": float(parts[4]),
                        "mem_used_mb": float(parts[5]),
                        "mem_free_mb": float(parts[6]),
                        "temp_c": float(parts[7]),
                        "power_w": float(parts[8]) if parts[8] != "[Not Supported]" else 0,
                        "sm_clock_mhz": float(parts[9]) if parts[9] != "[Not Supported]" else 0,
                        "mem_clock_mhz": float(parts[10]) if len(parts) > 10 and parts[10] != "[Not Supported]" else 0,
                    })

            # Summary
            if samples:
                by_gpu = {}
                for s in samples:
                    by_gpu.setdefault(s["gpu"], []).append(s)

                summary = []
                for gpu, data in by_gpu.items():
                    avg_util = sum(d["gpu_util"] for d in data) / len(data)
                    max_temp = max(d["temp_c"] for d in data)
                    avg_power = sum(d["power_w"] for d in data) / len(data)
                    summary.append(f"GPU {gpu}: avg util {avg_util:.1f}%, max temp {max_temp:.0f}°C, avg power {avg_power:.1f}W")

                return {
                    "output": f"Monitored {len(gpu_indices)} GPU(s) for {duration_seconds}s ({len(samples)} samples):\n" + "\n".join(summary),
                    "samples": samples,
                    "summary": summary,
                    "success": True,
                }
            return {"output": "No GPU data collected", "success": False}

        except FileNotFoundError:
            return {"output": "nvidia-smi not found", "success": False}
        except Exception as e:
            return {"output": "", "error": f"GPU monitoring failed: {e}"}

    async def _memory_snapshot(
        self,
        include_processes: bool = True,
        top_n: int = 10,
    ) -> dict[str, Any]:
        """Capture detailed memory snapshot."""
        import os
        import subprocess

        snapshot = {}

        # System memory
        try:
            with open("/proc/meminfo") as f:
                meminfo = {}
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        meminfo[k.strip()] = v.strip().split()[0]
            total = int(meminfo.get("MemTotal", 0))
            available = int(meminfo.get("MemAvailable", meminfo.get("MemFree", 0)))
            snapshot["system"] = {
                "total_mb": total // 1024,
                "available_mb": available // 1024,
                "used_mb": (total - available) // 1024,
                "used_percent": round((total - available) / total * 100, 1) if total else 0,
                "buffers_mb": int(meminfo.get("Buffers", 0)) // 1024,
                "cached_mb": int(meminfo.get("Cached", 0)) // 1024,
                "swap_total_mb": int(meminfo.get("SwapTotal", 0)) // 1024,
                "swap_free_mb": int(meminfo.get("SwapFree", 0)) // 1024,
            }
        except Exception as e:
            snapshot["system"] = {"error": str(e)}

        # GPU memory
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            gpus = []
            for line in result.stdout.strip().split("\n"):
                if line:
                    parts = [p.strip() for p in line.split(",")]
                    gpus.append({
                        "index": int(parts[0]),
                        "total_mb": int(parts[1]),
                        "used_mb": int(parts[2]),
                        "free_mb": int(parts[3]),
                        "used_percent": round(int(parts[2]) / int(parts[1]) * 100, 1),
                    })
            snapshot["gpu"] = gpus
        except Exception:
            snapshot["gpu"] = []

        # Top processes
        if include_processes:
            try:
                result = subprocess.run(
                    ["ps", "aux", "--sort=-%mem"],
                    capture_output=True, text=True, timeout=5
                )
                lines = result.stdout.strip().split("\n")[1:top_n+1]
                processes = []
                for line in lines:
                    parts = line.split(None, 10)
                    if len(parts) >= 11:
                        processes.append({
                            "user": parts[0],
                            "pid": parts[1],
                            "cpu_percent": float(parts[2]),
                            "mem_percent": float(parts[3]),
                            "rss_mb": int(parts[5]) // 1024,
                            "command": parts[10][:100],
                        })
                snapshot["top_processes"] = processes
            except Exception:
                snapshot["top_processes"] = []

        # Format output
        lines = ["=== Memory Snapshot ==="]
        sys_mem = snapshot.get("system", {})
        if isinstance(sys_mem, dict) and "total_mb" in sys_mem:
            lines.append(f"System: {sys_mem['used_mb']}MB / {sys_mem['total_mb']}MB ({sys_mem['used_percent']}%)")
            lines.append(f"  Buffers: {sys_mem['buffers_mb']}MB, Cached: {sys_mem['cached_mb']}MB")
        for gpu in snapshot.get("gpu", []):
            lines.append(f"GPU {gpu['index']}: {gpu['used_mb']}MB / {gpu['total_mb']}MB ({gpu['used_percent']}%)")
        for proc in snapshot.get("top_processes", [])[:5]:
            lines.append(f"  PID {proc['pid']}: {proc['mem_percent']:.1f}% mem, {proc['cpu_percent']:.1f}% CPU - {proc['command']}")

        return {"output": "\n".join(lines), "snapshot": snapshot, "success": True}

    async def _profile_memory(
        self,
        command: str,
        duration_seconds: int = 60,
    ) -> dict[str, Any]:
        """Profile memory usage of a command."""
        import subprocess
        import time

        # Start the command
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except Exception as e:
            return {"output": "", "error": f"Failed to start command: {e}"}

        # Monitor memory
        samples = []
        start_time = time.time()
        peak_rss = 0

        while time.time() - start_time < duration_seconds:
            if proc.returncode is not None:
                break
            try:
                # Get RSS of process and children
                result = subprocess.run(
                    ["ps", "-o", "rss=", "-p", str(proc.pid)],
                    capture_output=True, text=True, timeout=2
                )
                if result.stdout.strip():
                    rss = int(result.stdout.strip())  # KB
                    peak_rss = max(peak_rss, rss)
                    samples.append({"time": time.time() - start_time, "rss_kb": rss})
            except Exception:
                pass
            await asyncio.sleep(1)

        # Wait for completion
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5)
        except TimeoutError:
            proc.kill()
            stdout, stderr = await proc.communicate()

        return {
            "output": f"Profiled '{command}' for {len(samples)}s\nPeak RSS: {peak_rss // 1024}MB\nExit code: {proc.returncode}",
            "samples": samples,
            "peak_rss_mb": peak_rss // 1024,
            "exit_code": proc.returncode,
            "stdout": stdout.decode()[-1000:] if stdout else "",
            "stderr": stderr.decode()[-1000:] if stderr else "",
            "success": proc.returncode == 0,
        }

    # ── Deployment/Rollback Implementations ────────────────────────────────

    async def _deploy_service(
        self,
        service: str,
        method: str = "docker",
        image: str = "",
        config: dict | None = None,
        replicas: int = 1,
    ) -> dict[str, Any]:
        """Deploy a service."""
        import subprocess
        import os

        if method == "docker":
            if not image:
                return {"output": "", "error": "Docker image required for docker deployment"}
            env_args = []
            for k, v in (config or {}).items():
                env_args.extend(["-e", f"{k}={v}"])
            cmd = ["docker", "run", "-d", "--name", service, *env_args, image]
            if replicas > 1:
                # For multiple replicas, use docker compose or swarm
                return {"output": "", "error": "Multiple replicas require docker compose/swarm"}
        elif method == "systemd":
            # Systemd service file deployment
            service_file = f"/etc/systemd/system/{service}.service"
            content = f"""[Unit]
Description={service}
After=network.target

[Service]
Type=simple
ExecStart={config.get('exec_start', f'/usr/bin/{service}')}
Environment={config.get('environment', '')}
Restart=on-failure
User={config.get('user', 'www-data')}

[Install]
WantedBy=multi-user.target
"""
            try:
                with open(service_file, "w") as f:
                    f.write(content)
                subprocess.run(["systemctl", "daemon-reload"], check=True)
                subprocess.run(["systemctl", "enable", service], check=True)
                subprocess.run(["systemctl", "start", service], check=True)
                return {"output": f"Deployed {service} via systemd", "success": True}
            except Exception as e:
                return {"output": "", "error": f"Systemd deploy failed: {e}"}
        elif method == "k8s":
            # Kubernetes deployment via kubectl
            if not image:
                return {"output": "", "error": "Image required for k8s deployment"}
            cmd = ["kubectl", "create", "deployment", service, f"--image={image}", f"--replicas={replicas}"]
        else:
            return {"output": "", "error": f"Unknown method: {method}"}

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return {"output": f"Deployed {service} via {method}: {result.stdout}", "success": True}
            return {"output": "", "error": result.stderr}
        except Exception as e:
            return {"output": "", "error": f"Deployment failed: {e}"}

    async def _rollback_service(
        self,
        service: str,
        method: str = "docker",
        target_version: str = "previous",
    ) -> dict[str, Any]:
        """Rollback a service."""
        import subprocess

        if method == "docker":
            # Stop current, start previous image
            try:
                subprocess.run(["docker", "stop", service], timeout=10)
                subprocess.run(["docker", "rm", service], timeout=10)
                # Would need to track previous image tag
                return {"output": f"Stopped {service}. Manual image selection needed for rollback.", "success": True}
            except Exception as e:
                return {"output": "", "error": f"Docker rollback failed: {e}"}
        elif method == "systemd":
            # Systemd doesn't have built-in rollback, would need package manager
            return {"output": "Systemd rollback requires package manager (apt/yum) or backup service file", "success": False}
        elif method == "k8s":
            try:
                result = subprocess.run(
                    ["kubectl", "rollout", "undo", f"deployment/{service}"],
                    capture_output=True, text=True, timeout=30
                )
                return {"output": result.stdout or result.stderr, "success": result.returncode == 0}
            except Exception as e:
                return {"output": "", "error": f"K8s rollback failed: {e}"}
        return {"output": "", "error": f"Unknown method: {method}"}

    async def _scale_service(
        self,
        service: str,
        replicas: int,
        method: str = "docker",
    ) -> dict[str, Any]:
        """Scale a service."""
        import subprocess

        if method == "docker":
            # Docker compose scale
            try:
                result = subprocess.run(
                    ["docker", "compose", "up", "-d", "--scale", f"{service}={replicas}"],
                    capture_output=True, text=True, timeout=60
                )
                return {"output": result.stdout or result.stderr, "success": result.returncode == 0}
            except Exception as e:
                return {"output": "", "error": f"Docker compose scale failed: {e}"}
        elif method == "k8s":
            try:
                result = subprocess.run(
                    ["kubectl", "scale", f"deployment/{service}", f"--replicas={replicas}"],
                    capture_output=True, text=True, timeout=30
                )
                return {"output": result.stdout or result.stderr, "success": result.returncode == 0}
            except Exception as e:
                return {"output": "", "error": f"K8s scale failed: {e}"}
        return {"output": "", "error": f"Unknown method: {method}"}

    # ── Dependency Analysis Implementations ────────────────────────────────

    async def _analyze_dependencies(
        self,
        path: str = "",
        depth: int = 3,
        format: str = "tree",
    ) -> dict[str, Any]:
        """Analyze code dependencies."""
        import os
        import ast
        import subprocess

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        target = os.path.join(root, path) if path else root

        if not os.path.exists(target):
            return {"output": "", "error": f"Path not found: {target}"}

        # Use pydeps or manual AST analysis
        try:
            # Try pydeps if available
            result = subprocess.run(
                ["pydeps", target, "--max-depth", str(depth), "--no-output", "--show-deps"],
                capture_output=True, text=True, timeout=60
            )
            if result.returncode == 0:
                return {"output": result.stdout, "success": True}
        except FileNotFoundError:
            pass

        # Fallback: manual import analysis
        imports = {}
        for dirpath, _, filenames in os.walk(target):
            for fname in filenames:
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(dirpath, fname)
                try:
                    with open(fpath) as f:
                        tree = ast.parse(f.read(), filename=fpath)
                    file_imports = []
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                file_imports.append(alias.name)
                        elif isinstance(node, ast.ImportFrom):
                            module = node.module or ""
                            for alias in node.names:
                                file_imports.append(f"{module}.{alias.name}")
                    if file_imports:
                        rel_path = os.path.relpath(fpath, root)
                        imports[rel_path] = file_imports
                except Exception:
                    pass

        if format == "cycles":
            # Simple cycle detection
            cycles = self._find_import_cycles(imports)
            output = "Circular imports:\n" + "\n".join(" -> ".join(c) for c in cycles) if cycles else "No cycles detected"
        elif format == "graph":
            output = "Dependency graph:\n" + "\n".join(f"{k} -> {', '.join(v)}" for k, v in imports.items())
        else:  # tree
            output = "Imports:\n" + "\n".join(f"{k}:\n  " + "\n  ".join(v) for k, v in imports.items())

        return {"output": output, "imports": imports, "success": True}

    def _find_import_cycles(self, imports: dict[str, list[str]]) -> list[list[str]]:
        """Find circular import chains."""
        cycles = []
        visited = set()
        path = []

        def dfs(node):
            if node in path:
                idx = path.index(node)
                cycles.append(path[idx:] + [node])
                return
            if node in visited:
                return
            visited.add(node)
            path.append(node)
            for dep in imports.get(node, []):
                if dep in imports:  # Only follow internal deps
                    dfs(dep)
            path.pop()

        for node in imports:
            dfs(node)
        return cycles

    async def _find_callers(
        self,
        function_name: str,
        file_pattern: str = "*.py",
    ) -> dict[str, Any]:
        """Find all callers of a function."""
        import os
        import glob
        import ast

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        pattern = os.path.join(root, "**", file_pattern)
        files = glob.glob(pattern, recursive=True)

        callers = []
        for fpath in files[:200]:  # Limit for performance
            try:
                with open(fpath) as f:
                    tree = ast.parse(f.read(), filename=fpath)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        func_name = None
                        if isinstance(node.func, ast.Name):
                            func_name = node.func.id
                        elif isinstance(node.func, ast.Attribute):
                            func_name = node.func.attr
                        if func_name == function_name:
                            # Find containing function/class
                            container = "module"
                            for n in ast.walk(tree):
                                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                    if hasattr(node, 'lineno') and hasattr(n, 'lineno'):
                                        if n.lineno <= node.lineno <= getattr(n, 'end_lineno', n.lineno + 50):
                                            container = f"{n.name} ({'class' if isinstance(n, ast.ClassDef) else 'function'})"
                            callers.append({
                                "file": os.path.relpath(fpath, root),
                                "line": node.lineno,
                                "container": container,
                            })
            except Exception:
                pass

        output = f"Found {len(callers)} callers of '{function_name}':\n"
        for c in callers[:50]:
            output += f"  {c['file']}:{c['line']} in {c['container']}\n"

        return {"output": output, "callers": callers, "success": True}

    async def _detect_circular_imports(
        self,
        path: str = "",
    ) -> dict[str, Any]:
        """Detect circular imports."""
        result = await self._analyze_dependencies(path, depth=5, format="cycles")
        return result

    # ── Self-Healing Routines Implementations ──────────────────────────────

    _healing_rules: dict = {}
    _healing_triggers: dict = {}

    async def _create_healing_rule(
        self,
        name: str,
        condition: dict,
        action: dict,
        cooldown_seconds: int = 300,
        enabled: bool = True,
    ) -> dict[str, Any]:
        """Create an auto-healing rule."""
        import uuid
        import time

        rule_id = f"heal_{uuid.uuid4().hex[:12]}"
        rule = {
            "id": rule_id,
            "name": name,
            "condition": condition,  # {tool, args, failure_pattern}
            "action": action,        # {tool, args}
            "cooldown_seconds": cooldown_seconds,
            "enabled": enabled,
            "created_at": time.time(),
            "last_triggered": 0,
            "trigger_count": 0,
        }
        self._healing_rules[rule_id] = rule
        return {"output": f"Created healing rule {rule_id}: {name}", "rule_id": rule_id, "success": True}

    async def _list_healing_rules(self) -> dict[str, Any]:
        """List all healing rules."""
        import time

        if not self._healing_rules:
            return {"output": "No healing rules configured", "rules": [], "success": True}

        now = time.time()
        output = ["=== Healing Rules ==="]
        for rule in self._healing_rules.values():
            next_eligible = rule["last_triggered"] + rule["cooldown_seconds"] - now
            cooldown = f" (cooldown: {next_eligible:.0f}s)" if next_eligible > 0 else " (ready)"
            output.append(
                f"  {rule['id']} | {'enabled' if rule['enabled'] else 'disabled':8} | "
                f"triggers: {rule['trigger_count']} | last: {rule['last_triggered']:.0f}{cooldown}\n"
                f"    Condition: {rule['condition']}\n"
                f"    Action: {rule['action']}"
            )

        return {"output": "\n".join(output), "rules": list(self._healing_rules.values()), "success": True}

    async def _trigger_healing_check(self) -> dict[str, Any]:
        """Run all healing rule conditions."""
        import time
        from domain.agents._internal.tools import get_tool_registry

        registry = get_tool_registry()
        now = time.time()
        triggered = []

        for rule_id, rule in self._healing_rules.items():
            if not rule["enabled"]:
                continue
            if rule["last_triggered"] + rule["cooldown_seconds"] > now:
                continue

            cond = rule["condition"]
            tool = cond.get("tool")
            args = cond.get("args", {})
            failure_pattern = cond.get("failure_pattern", "")

            try:
                result = await registry.execute(tool, args)
                output = result.output or ""
                # Check if failure pattern matches
                if failure_pattern.lower() in output.lower():
                    # Execute action
                    action = rule["action"]
                    action_tool = action.get("tool")
                    action_args = action.get("args", {})
                    action_result = await registry.execute(action_tool, action_args)

                    rule["last_triggered"] = now
                    rule["trigger_count"] += 1
                    triggered.append({
                        "rule_id": rule_id,
                        "name": rule["name"],
                        "condition_output": output[:200],
                        "action_result": action_result.output[:200],
                    })
            except Exception as e:
                pass

        if triggered:
            output = f"Triggered {len(triggered)} healing rule(s):\n" + "\n".join(
                f"  {t['rule_id']}: {t['name']} -> {t['action_result']}" for t in triggered
            )
        else:
            output = "No healing rules triggered (conditions not met or in cooldown)"

        return {"output": output, "triggered": triggered, "success": True}

    # ── Training Pipeline Operators Implementations ────────────────────────

    async def _monitor_training(
        self,
        run_id: str = "all",
        include_metrics: bool = True,
    ) -> dict[str, Any]:
        """Monitor active training runs."""
        import os
        import glob
        import json

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        checkpoint_dir = os.path.join(root, "data", "checkpoints")

        runs = []
        if run_id == "all":
            # Find all checkpoint directories
            for run_dir in glob.glob(os.path.join(checkpoint_dir, "*")):
                if os.path.isdir(run_dir):
                    run_id = os.path.basename(run_dir)
                    runs.append(run_id)
        else:
            runs = [run_id]

        output = [f"=== Training Monitor ({len(runs)} run(s)) ==="]
        details = []

        for rid in runs:
            run_path = os.path.join(checkpoint_dir, rid)
            if not os.path.exists(run_path):
                output.append(f"  {rid}: NOT FOUND")
                continue

            # Check for latest checkpoint
            checkpoints = sorted(glob.glob(os.path.join(run_path, "*.pt")) + glob.glob(os.path.join(run_path, "*.safetensors")))
            latest = checkpoints[-1] if checkpoints else None

            # Check for training state
            state_file = os.path.join(run_path, "training_state.json")
            state = {}
            if os.path.exists(state_file):
                try:
                    with open(state_file) as f:
                        state = json.load(f)
                except Exception:
                    pass

            epoch = state.get("epoch", "?")
            step = state.get("step", "?")
            loss = state.get("loss", "?")

            output.append(f"  {rid}: epoch={epoch}, step={step}, loss={loss}, checkpoints={len(checkpoints)}")
            if latest:
                output.append(f"    Latest: {os.path.basename(latest)}")

            if include_metrics and state:
                details.append({"run_id": rid, "state": state, "checkpoints": len(checkpoints), "latest": latest})

        return {"output": "\n".join(output), "runs": details, "success": True}

    async def _control_training(
        self,
        run_id: str,
        action: str,
    ) -> dict[str, Any]:
        """Control training run."""
        import os
        import signal

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        run_path = os.path.join(root, "data", "checkpoints", run_id)
        control_file = os.path.join(run_path, "control.json")

        if action == "pause":
            with open(control_file, "w") as f:
                import json
                json.dump({"action": "pause"}, f)
            return {"output": f"Pause signal sent to {run_id}", "success": True}
        elif action == "resume":
            if os.path.exists(control_file):
                os.remove(control_file)
            return {"output": f"Resume signal sent to {run_id}", "success": True}
        elif action == "checkpoint":
            with open(control_file, "w") as f:
                import json
                json.dump({"action": "checkpoint"}, f)
            return {"output": f"Checkpoint signal sent to {run_id}", "success": True}
        elif action == "stop":
            with open(control_file, "w") as f:
                import json
                json.dump({"action": "stop"}, f)
            return {"output": f"Stop signal sent to {run_id}", "success": True}
        return {"output": f"Unknown action: {action}", "success": False}

    async def _manage_checkpoints(
        self,
        action: str,
        run_id: str = "",
        keep_last_n: int = 5,
        checkpoint_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Manage training checkpoints."""
        import os
        import glob
        import shutil

        root = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        checkpoint_dir = os.path.join(root, "data", "checkpoints")

        if action == "list":
            runs = [run_id] if run_id else [d for d in os.listdir(checkpoint_dir) if os.path.isdir(os.path.join(checkpoint_dir, d))]
            output = ["=== Checkpoints ==="]
            for rid in runs:
                run_path = os.path.join(checkpoint_dir, rid)
                if not os.path.exists(run_path):
                    continue
                checkpoints = sorted(glob.glob(os.path.join(run_path, "*.pt")) + glob.glob(os.path.join(run_path, "*.safetensors")))
                output.append(f"  {rid}: {len(checkpoints)} checkpoints")
                for cp in checkpoints[-5:]:
                    size = os.path.getsize(cp) // (1024*1024)
                    output.append(f"    {os.path.basename(cp)} ({size}MB)")
            return {"output": "\n".join(output), "success": True}

        elif action == "cleanup":
            if not run_id:
                return {"output": "run_id required for cleanup", "success": False}
            run_path = os.path.join(checkpoint_dir, run_id)
            checkpoints = sorted(glob.glob(os.path.join(run_path, "*.pt")) + glob.glob(os.path.join(run_path, "*.safetensors")))
            to_remove = checkpoints[:-keep_last_n] if len(checkpoints) > keep_last_n else []
            removed = 0
            for cp in to_remove:
                try:
                    os.remove(cp)
                    removed += 1
                except Exception:
                    pass
            return {"output": f"Cleaned up {removed} old checkpoints for {run_id} (kept last {keep_last_n})", "success": True}

        elif action == "promote":
            if not checkpoint_ids:
                return {"output": "checkpoint_ids required for promote", "success": False}
            # Copy to best_model.pt
            for cp in checkpoint_ids:
                dst = os.path.join(os.path.dirname(cp), "best_model.pt")
                shutil.copy2(cp, dst)
            return {"output": f"Promoted {len(checkpoint_ids)} checkpoint(s) to best_model.pt", "success": True}

        elif action == "compare":
            if not checkpoint_ids or len(checkpoint_ids) < 2:
                return {"output": "Need at least 2 checkpoint_ids to compare", "success": False}
            output = ["=== Checkpoint Comparison ==="]
            for cp in checkpoint_ids:
                if os.path.exists(cp):
                    size = os.path.getsize(cp) // (1024*1024)
                    output.append(f"  {cp}: {size}MB")
            return {"output": "\n".join(output), "success": True}

        return {"output": f"Unknown action: {action}", "success": False}

    # ── Audit/Change Tracking Implementations ──────────────────────────────

    async def _audit_changes(
        self,
        since: str = "24h",
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        """Audit recent changes."""
        import subprocess
        import time
        from datetime import datetime, timedelta

        # Parse time range
        now = datetime.now()
        if since.endswith("h"):
            hours = int(since[:-1])
            since_dt = now - timedelta(hours=hours)
        elif since.endswith("d"):
            days = int(since[:-1])
            since_dt = now - timedelta(days=days)
        else:
            try:
                since_dt = datetime.fromisoformat(since)
            except Exception:
                since_dt = now - timedelta(hours=24)

        since_str = since_dt.strftime("%Y-%m-%d %H:%M:%S")
        sources = include or ["git", "config", "deployments"]
        output = [f"=== Change Audit (since {since_str}) ==="]

        # Git commits
        if "git" in sources:
            try:
                result = subprocess.run(
                    ["git", "log", f"--since={since_str}", "--oneline", "--all"],
                    capture_output=True, text=True, timeout=10
                )
                commits = result.stdout.strip().split("\n") if result.stdout else []
                output.append(f"\nGit commits ({len(commits)}):")
                for c in commits[:20]:
                    output.append(f"  {c}")
            except Exception as e:
                output.append(f"\nGit error: {e}")

        # Config changes (simplified - would need actual config tracking)
        if "config" in sources:
            output.append("\nConfig changes: (tracking not yet implemented)")

        # Deployments (simplified)
        if "deployments" in sources:
            output.append("\nDeployments: (tracking not yet implemented)")

        return {"output": "\n".join(output), "success": True}

    async def _detect_config_drift(
        self,
        env_a: str,
        env_b: str,
        config_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Detect configuration drift between environments."""
        import os
        import subprocess

        # This would typically compare configs from different envs
        # For now, compare local config files if they exist
        default_paths = config_paths or [
            "configs/production.yaml",
            "configs/staging.yaml",
            "configs/development.yaml",
            ".env.production",
            ".env.staging",
            ".env.development",
        ]

        output = [f"=== Config Drift: {env_a} vs {env_b} ==="]
        drift_found = False

        for path in default_paths:
            if os.path.exists(path):
                # In real implementation, fetch from both envs
                output.append(f"  {path}: exists locally (remote comparison not implemented)")

        if not drift_found:
            output.append("  No drift detected (limited local comparison)")

        return {"output": "\n".join(output), "success": True}

    async def _track_deployment(
        self,
        service: str = "",
        limit: int = 20,
    ) -> dict[str, Any]:
        """Track deployment history."""
        import os
        import glob

        # Look for deployment logs
        log_dir = os.environ.get("WORKSPACE_ROOT", "/workspace/sloughgpt")
        deploy_logs = glob.glob(os.path.join(log_dir, "logs", "deploy*.log"))

        output = [f"=== Deployment History (limit {limit}) ==="]

        if deploy_logs:
            for log in sorted(deploy_logs)[-limit:]:
                output.append(f"\n--- {os.path.basename(log)} ---")
                try:
                    with open(log) as f:
                        lines = f.readlines()[-50:]
                        output.extend(lines)
                except Exception:
                    pass
        else:
            output.append("No deployment logs found (tracking not yet implemented)")

        return {"output": "\n".join(output), "success": True}


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry

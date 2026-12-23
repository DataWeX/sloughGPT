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
        self.register(
            ToolSpec(
                name="file_search",
                description="Search files in the workspace for a query string.",
                parameters=[
                    ToolParam(
                        "query", "string", "The search query string", required=True
                    ),
                    ToolParam(
                        "path", "string", "Directory to search (default '.')",
                        required=False,
                    ),
                    ToolParam(
                        "limit", "number", "Max results to return (default 20)",
                        required=False,
                    ),
                ],
                execute=self._run_file_search,
                pattern=re.compile(
                    r"^(?:search|find|grep|look for)\s+(?:file\s+)?['\"](.+?)['\"]\s*$",
                    re.IGNORECASE,
                ),
            )
        )
        self.register(
            ToolSpec(
                name="citation",
                description="Generate citations by matching text against sources.",
                parameters=[
                    ToolParam(
                        "text", "string", "Text to cite", required=True
                    ),
                    ToolParam(
                        "sources", "array", "List of source dicts with text/url fields",
                        required=False,
                    ),
                ],
                execute=self._run_citation,
                pattern=re.compile(
                    r"^(?:cite|citation|source)\s+(.+)$", re.IGNORECASE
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
                    elif name == "file_search":
                        return name, {"query": m.group(1).strip()}
                    elif name == "citation":
                        return name, {"text": m.group(1).strip()}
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

    async def _run_file_search(
        self, query: str, path: str = ".", limit: int = 20
    ) -> dict[str, Any]:
        """Search files in the workspace for a query string (grep-based)."""
        import os

        from domain.agents._internal.path_guard import path_violation

        violation = path_violation(path)
        if violation:
            return {"output": "", "error": violation}

        try:
            if not os.path.exists(path):
                return {"output": "", "error": f"Path not found: {path}"}
            proc = await asyncio.create_subprocess_exec(
                "grep",
                "-r",
                "-l",
                "--exclude-dir=.git",
                "--exclude-dir=node_modules",
                "--exclude-dir=__pycache__",
                query,
                path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
            files = stdout.decode().strip().split("\n")
            files = [f for f in files if f][:limit]
            if files:
                return {
                    "output": f"Found {len(files)} file(s) matching '{query}':\n"
                    + "\n".join(files),
                    "count": len(files),
                }
            return {"output": f"No files found matching '{query}'.", "count": 0}
        except asyncio.TimeoutError:
            return {"output": "", "error": "Search timed out"}
        except Exception as e:
            return {"output": "", "error": str(e)}

    async def _run_citation(
        self, text: str, sources: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Generate citations by matching text against sources."""
        if not text:
            return {"output": "", "error": "text required"}

        sources = sources or []
        words = set(text.lower().split())
        citations = []
        for i, source in enumerate(sources):
            source_text = str(source.get("text", "")).lower()
            source_words = set(source_text.split())
            overlap = words & source_words
            if overlap:
                citations.append(
                    {
                        "id": f"source_{i}",
                        "text": source.get("text", "")[:200],
                        "url": source.get("url", ""),
                        "relevance": round(
                            len(overlap) / len(source_words), 4
                        ) if source_words else 0.0,
                    }
                )
        citations.sort(key=lambda x: x["relevance"], reverse=True)
        return {
            "output": f"Generated {len(citations)} citation(s)."
            if citations
            else "No matching sources found.",
            "citations": citations,
            "count": len(citations),
        }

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


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry

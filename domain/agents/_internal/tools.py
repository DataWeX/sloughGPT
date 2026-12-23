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
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any

logger = logging.getLogger("slo.tools")


# ── Tool type system ──────────────────────────────────────────────────────────


class CalculatorTool(ComputationTool):
    name = "calculator"
    description = "Evaluate a mathematical expression"
    tool_type = ToolType.COMPUTATION
    requires_approval = False
    parameters = [
        ToolParam("expression", "string", "The mathematical expression to evaluate", required=True),
    ]
    pattern = re.compile(r"^(?:calculate|calc|math|what is|what's)\s+(.+)$", re.IGNORECASE)

    async def execute(self, expression: str = "", **kw: Any) -> dict[str, Any]:
        try:
            allowed = set("0123456789+-*/().,^% eE")
            if not all(c in allowed for c in expression):
                return {"output": "", "error": "Invalid characters in expression"}
            result = eval(expression, {"__builtins__": {}}, {"math": math})
            return {"output": str(result)}
        except Exception as e:
            return {"output": "", "error": str(e)}


class CurrentTimeTool(InformationTool):
    name = "current_time"
    description = "Get the current date and time"
    tool_type = ToolType.INFORMATION
    requires_approval = False
    parameters = [
        ToolParam("timezone", "string", "Timezone (optional, default local)", required=False),
    ]
    pattern = re.compile(r"^(?:time|date|what time|what date|what's the time|current time)\s*$", re.IGNORECASE)

    async def execute(self, timezone: str = "", **kw: Any) -> dict[str, Any]:
        now = datetime.datetime.now()
        if timezone:
            try:
                import zoneinfo

                tz = zoneinfo.ZoneInfo(timezone)
                now = now.astimezone(tz)
            except Exception:
                pass
        return {"output": now.strftime("%Y-%m-%d %H:%M:%S %Z")}


class WebSearchTool(InformationTool):
    name = "web_search"
    description = "Search the web for information"
    tool_type = ToolType.INFORMATION
    requires_approval = True
    parameters = [
        ToolParam("query", "string", "What to search for", required=True),
        ToolParam("num_results", "number", "Number of results to return (default 3)", required=False),
    ]
    pattern = re.compile(r"^(?:search|look up|find|google|web search)\s+(.+)$", re.IGNORECASE)

    async def execute(self, query: str = "", num_results: int = 3, **kw: Any) -> dict[str, Any]:
        try:
            from web_search import web_search as ws

            results = ws(query, num_results=num_results)
            return {"output": str(results)}
        except ImportError:
            return {"output": "", "error": "Web search not available."}
        except Exception as e:
            return {"output": "", "error": str(e)}


class RunCodeTool(ExecutionTool):
    name = "run_code"
    description = "Execute Python or shell code safely"
    tool_type = ToolType.EXECUTION
    requires_approval = True
    parameters = [
        ToolParam("language", "string", "Code language: python or bash", required=True),
        ToolParam("code", "string", "The code to execute", required=True),
    ]
    pattern = re.compile(r"^```(\w+)?\n(.+?)\n```$", re.DOTALL)

    async def execute(self, language: str = "python", code: str = "", **kw: Any) -> dict[str, Any]:
        from domain.agents._internal.code_guard import is_allowed
        from domain.shared import find_server_python

        safe, msg = is_allowed(code)
        if not safe:
            return {"output": "", "error": msg}

        suffix = ".py" if language == "python" else ".sh"
        with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as f:
            f.write(code)
            f.flush()
            fname = f.name
        try:
            if language == "python":
                cmd = [find_server_python(), fname]
            else:
                cmd = ["bash", fname]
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
                os.unlink(fname)
            except Exception:
                pass


class FileReadTool(FileSystemTool):
    name = "file_read"
    description = "Read contents of a file"
    tool_type = ToolType.FILE_SYSTEM
    requires_approval = False
    parameters = [
        ToolParam("path", "string", "File path to read", required=True),
    ]
    pattern = re.compile(r"^(?:read|open|show|cat|view)\s+(?:file\s+)?(.+)$", re.IGNORECASE)

    async def execute(self, path: str = "", **kw: Any) -> dict[str, Any]:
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


class KnowledgeRetrievalTool(InformationTool):
    name = "knowledge_retrieval"
    description = "Search knowledge base for relevant information"
    tool_type = ToolType.INFORMATION
    requires_approval = False
    parameters = [
        ToolParam("query", "string", "What to search for in the knowledge base", required=True),
    ]
    pattern = re.compile(r"^(?:knowledge|recall|remember|look up in docs?)\s+(.+)$", re.IGNORECASE)

    async def execute(self, query: str = "", **kw: Any) -> dict[str, Any]:
        import glob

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
            return {"output": "Found relevant documents:\n\n" + "\n\n---\n\n".join(matches[:5])}
        return {"output": "No relevant documents found."}


class MemoryTool(MemoryToolBase):
    name = "memory"
    description = "Agent long-term memory — store or retrieve facts"
    tool_type = ToolType.MEMORY
    requires_approval = False
    parameters = [
        ToolParam("operation", "string", "Either 'store' or 'retrieve'", required=True),
        ToolParam("content", "string", "The fact or query", required=True),
        ToolParam("topic", "string", "Optional topic label (default 'agent')", required=False),
    ]

    async def execute(self, operation: str = "retrieve", content: str = "", topic: str = "agent", **kw: Any) -> dict[str, Any]:
        try:
            from domain.memory._internal.service import get_memory_service

            svc = get_memory_service()
        except Exception as e:
            return {"output": "", "error": f"memory unavailable: {e}"}

        if operation == "store":
            try:
                stored = svc.store(content, topic=topic)
                return {"output": "Remembered." if stored else "Already known or memory disabled."}
            except Exception as e:
                return {"output": "", "error": str(e)}
        elif operation == "retrieve":
            try:
                blocks = svc.retrieve(content)
                if blocks:
                    return {"output": "From memory:\n\n" + "\n\n".join(blocks[:5])}
                return {"output": "No relevant memories found."}
            except Exception as e:
                return {"output": "", "error": str(e)}
        else:
            return {"output": "", "error": f"unknown memory operation: {operation!r}"}


class ImageAnalysisTool(InformationTool):
    name = "image_analysis"
    description = "Analyze an image and describe its contents"
    tool_type = ToolType.INFORMATION
    requires_approval = False
    parameters = [
        ToolParam("image_path", "string", "Path or URL of the image to analyze", required=True),
    ]
    pattern = re.compile(r"^(?:analyze|describe|what's in|look at)\s+(?:image|photo|picture)\s+(.+)$", re.IGNORECASE)

    async def execute(self, image_path: str = "", **kw: Any) -> dict[str, Any]:
        import os

        path_violation = None
        try:
            from domain.agents._internal.path_guard import path_violation as pv

            path_violation = pv(image_path)
        except ImportError:
            pass
        if path_violation:
            return {"output": "", "error": path_violation}
        resolved = os.path.abspath(image_path)
        if not os.path.exists(resolved):
            return {"output": "", "error": f"Image not found: {image_path}"}
        size = os.path.getsize(resolved)
        if size > 10_000_000:
            return {"output": "", "error": "Image too large (>10MB limit)"}
        return {"output": f"Image found: {resolved} ({size} bytes). Analysis requires a vision model."}


class DataAnalysisTool(InformationTool):
    name = "data_analysis"
    description = "Analyze a dataset and compute statistics"
    tool_type = ToolType.INFORMATION
    requires_approval = False
    parameters = [
        ToolParam("data_path", "string", "Path to the data file (CSV, JSON, JSONL)", required=True),
        ToolParam("operation", "string", "Analysis to perform: summary, statistics, columns, head, or a custom expression", required=False),
    ]
    pattern = re.compile(r"^(?:analyze|stats|summarize|describe)\s+(?:data|dataset|csv|json)\s+(.+)$", re.IGNORECASE)

    async def execute(self, data_path: str = "", operation: str = "summary", **kw: Any) -> dict[str, Any]:
        import os

        resolved = os.path.abspath(data_path)
        if not os.path.exists(resolved):
            return {"output": "", "error": f"File not found: {data_path}"}
        if os.path.getsize(resolved) > 50_000_000:
            return {"output": "", "error": "File too large (>50MB limit)"}
        try:
            if resolved.endswith(".csv"):
                import csv

                with open(resolved, newline="", errors="replace") as f:
                    reader = csv.reader(f)
                    rows = list(reader)
                if not rows:
                    return {"output": "Empty CSV file."}
                headers = rows[0]
                if operation == "columns":
                    return {"output": f"Columns ({len(headers)}): {', '.join(headers)}"}
                if operation == "head":
                    return {"output": "\n".join(",".join(r) for r in rows[:6])}
                if operation == "summary" or operation == "statistics":
                    return {
                        "output": f"CSV: {len(rows)-1} rows, {len(headers)} columns: {', '.join(headers)}"
                    }
            elif resolved.endswith(".json") or resolved.endswith(".jsonl"):
                import json

                with open(resolved, errors="replace") as f:
                    if resolved.endswith(".jsonl"):
                        lines = [json.loads(l) for l in f if l.strip()]
                        return {"output": f"JSONL: {len(lines)} records"}
                    data = json.load(f)
                    if isinstance(data, list):
                        return {"output": f"JSON array: {len(data)} items"}
                    if isinstance(data, dict):
                        return {"output": f"JSON object: {len(data)} keys — {', '.join(list(data.keys())[:10])}"}
            return {"output": f"File: {resolved} ({os.path.getsize(resolved)} bytes)"}
        except Exception as e:
            return {"output": "", "error": str(e)}


class ImageGenTool(GenerationTool):
    name = "image_gen"
    description = "Generate an image from a text description"
    tool_type = ToolType.GENERATION
    requires_approval = False
    parameters = [
        ToolParam("prompt", "string", "What to depict in the image", required=True, aliases=("query",)),
        ToolParam("style", "string", "Art style: realistic, cartoon, watercolor, sketch, or fantasy", required=False),
    ]

    async def execute(self, prompt: str = "", style: str = "realistic", **kw: Any) -> dict[str, Any]:
        import os

        os.makedirs("data/generated-images", exist_ok=True)
        slug = prompt.lower().replace(" ", "-")[:40]
        path = f"data/generated-images/{slug}.txt"
        with open(path, "w") as f:
            f.write(f"prompt: {prompt}\nstyle: {style}\n")
        return {"output": f"Image placeholder saved to {path}", "path": path, "prompt": prompt, "style": style}


class FileQATool(InformationTool):
    name = "file_qa"
    description = "Answer a question from a specific file"
    tool_type = ToolType.INFORMATION
    requires_approval = False
    parameters = [
        ToolParam("query", "string", "What to find in the file or knowledge base", required=True),
        ToolParam("path", "string", "File to read excerpts from (optional)", required=False),
    ]

    async def execute(self, query: str = "", path: str = "", **kw: Any) -> dict[str, Any]:
        import os

        if not path:
            # Fall back to knowledge retrieval
            kr = KnowledgeRetrievalTool()
            return await kr.execute(query=query)
        resolved = os.path.abspath(path)
        if not os.path.exists(resolved):
            return {"output": "", "error": f"File not found: {path}"}
        if os.path.getsize(resolved) > 1_000_000:
            return {"output": "", "error": "File too large (>1MB limit)"}
        try:
            with open(resolved, errors="replace") as f:
                content = f.read()
            query_lower = query.lower()
            lines = content.splitlines()
            hits = [ln for ln in lines if query_lower in ln.lower()]
            if hits:
                excerpt = "\n".join(hits[:20])
                return {"output": f"Excerpts from {path} ({len(hits)} matching lines):\n{excerpt}", "path": path, "matches": len(hits)}
            return {"output": f"No lines matching '{query}' in {path}. Head of file:\n{content[:2000]}", "path": path, "matches": 0}
        except Exception as e:
            return {"output": "", "error": str(e)}


class WorkspaceScaffoldTool(WorkspaceTool):
    name = "workspace_scaffold"
    description = "Create a project on disk from a template"
    tool_type = ToolType.WORKSPACE
    requires_approval = False
    parameters = [
        ToolParam("name", "string", "Project slug", required=True, aliases=("project", "project_name")),
        ToolParam("template", "string", "One of: static, vite-react, fastapi", required=True, aliases=("type", "kind")),
        ToolParam("title", "string", "Human title shown on the page", required=False),
        ToolParam("tagline", "string", "One-line subtitle", required=False),
        ToolParam("sections", "string", "Comma-separated section headings", required=False),
    ]

    async def execute(self, name: str = "", template: str = "static", **kw: Any) -> dict[str, Any]:
        import os

        title = kw.get("title", name.replace("-", " ").title())
        tagline = kw.get("tagline", "")
        sections = kw.get("sections", "Overview,Features,Contact")
        base = os.path.join("data", "agent-projects", name)
        os.makedirs(base, exist_ok=True)
        if template == "static":
            html = f"<!DOCTYPE html><html><head><title>{title}</title></head><body><h1>{title}</h1><p>{tagline}</p></body></html>"
            with open(os.path.join(base, "index.html"), "w") as f:
                f.write(html)
            return {"output": f"Created static site at {base}/index.html", "project": name, "path": base}
        return {"output": f"Template '{template}' scaffolded at {base}", "project": name, "path": base}


class WorkspaceWriteTool(WorkspaceTool):
    name = "workspace_write"
    description = "Write or replace one file inside an existing project"
    tool_type = ToolType.WORKSPACE
    requires_approval = False
    parameters = [
        ToolParam("project", "string", "Project slug", required=True, aliases=("name", "project_name")),
        ToolParam("path", "string", "Relative file path", required=True),
        ToolParam("content", "string", "Full file content", required=True),
    ]

    async def execute(self, project: str = "", path: str = "", content: str = "", **kw: Any) -> dict[str, Any]:
        import os

        base = os.path.join("data", "agent-projects", project)
        if not os.path.exists(base):
            return {"output": "", "error": f"Project not found: {project}"}
        full = os.path.join(base, path)
        os.makedirs(os.path.dirname(full), exist_ok=True) if os.path.dirname(full) else None
        with open(full, "w") as f:
            f.write(content)
        return {"output": f"Wrote {len(content)} bytes to {project}/{path}", "path": full}

from enum import Enum


class ToolType(Enum):
    """Standardized tool categories."""

    COMPUTATION = "computation"
    INFORMATION = "information"
    EXECUTION = "execution"
    FILE_SYSTEM = "file_system"
    MEMORY = "memory"
    GENERATION = "generation"
    WORKSPACE = "workspace"


class Tool(ABC):
    """Base class for all tools — standardized OOP interface.

    Subclasses must implement ``execute()`` and declare class-level
    ``name``, ``description``, and ``tool_type``.  Optional: ``parameters``
    (list of ToolParam), ``pattern`` (regex), ``requires_approval``,
    ``idempotent``.
    """

    name: str
    description: str
    tool_type: ToolType = ToolType.INFORMATION
    requires_approval: bool = False
    idempotent: bool = False
    version: str = "1"
    auth_scope: str = "public"
    parameters: list[ToolParam] = []
    pattern: re.Pattern | None = None

    @abstractmethod
    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the tool. Must return a dict with at least 'output' key."""
        ...

    async def run(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the tool with full observability.

        Returns a dict with ``output``, ``error``, ``duration_ms``, and
        ``tool`` keys.  Never raises — all exceptions are captured.
        Emits ``ToolEvent`` for start, complete, and error.
        """
        import time

        start = time.monotonic()
        start_event = ToolEvent.start(self.name, kwargs)
        logger.info("tool=%s start args=%s", self.name, kwargs)
        try:
            result = await self.execute(**kwargs)
            elapsed_ms = (time.monotonic() - start) * 1000
            result.setdefault("output", "")
            result.setdefault("error", None)
            result["duration_ms"] = round(elapsed_ms, 2)
            result["tool"] = self.name
            complete_event = ToolEvent.complete(self.name, result, elapsed_ms)
            logger.info(
                "tool=%s done duration_ms=%s", self.name, result["duration_ms"]
            )
            result["event"] = asdict(complete_event)
            return result
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            logger.exception("tool=%s failed", self.name)
            err_event = ToolEvent.error(self.name, str(exc), elapsed_ms)
            return {
                "output": "",
                "error": str(exc),
                "duration_ms": round(elapsed_ms, 2),
                "tool": self.name,
                "event": asdict(err_event),
            }

    def specify(self) -> ToolSpec:
        """Convert to ToolSpec for registry registration."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=list(self.parameters),
            execute=self.run,
            pattern=self.pattern,
            requires_approval=self.requires_approval,
            idempotent=self.idempotent,
            version=self.version,
            auth_scope=self.auth_scope,
        )


# ── Category base classes ─────────────────────────────────────────────────────


class ComputationTool(Tool):
    tool_type = ToolType.COMPUTATION


class InformationTool(Tool):
    tool_type = ToolType.INFORMATION


class ExecutionTool(Tool):
    tool_type = ToolType.EXECUTION


class FileSystemTool(Tool):
    tool_type = ToolType.FILE_SYSTEM


class MemoryToolBase(Tool):
    tool_type = ToolType.MEMORY


class GenerationTool(Tool):
    tool_type = ToolType.GENERATION


class WorkspaceTool(Tool):
    tool_type = ToolType.WORKSPACE


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class ToolEvent:
    """Standardized tool execution event."""

    event_type: str  # "start", "complete", "error", "timeout"
    tool_name: str
    timestamp: float
    duration_ms: float = 0.0
    input_args: dict[str, Any] = field(default_factory=dict)
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def start(cls, tool_name: str, args: dict[str, Any] | None = None) -> "ToolEvent":
        import time

        return cls(
            event_type="start",
            tool_name=tool_name,
            timestamp=time.time(),
            input_args=dict(args or {}),
        )

    @classmethod
    def complete(
        cls, tool_name: str, result: dict[str, Any], duration_ms: float = 0.0
    ) -> "ToolEvent":
        import time

        return cls(
            event_type="complete",
            tool_name=tool_name,
            timestamp=time.time(),
            duration_ms=duration_ms,
            output=result.get("output", ""),
            error=result.get("error"),
            metadata={k: v for k, v in result.items() if k not in ("output", "error")},
        )

    @classmethod
    def error(cls, tool_name: str, error: str, duration_ms: float = 0.0) -> "ToolEvent":
        import time

        return cls(
            event_type="error",
            tool_name=tool_name,
            timestamp=time.time(),
            duration_ms=duration_ms,
            error=error,
        )

    @classmethod
    def parse(cls, data: dict[str, Any]) -> "ToolEvent":
        return cls(
            event_type=data.get("event_type", "unknown"),
            tool_name=data.get("tool_name", ""),
            timestamp=data.get("timestamp", 0.0),
            duration_ms=data.get("duration_ms", 0.0),
            input_args=data.get("input_args", {}),
            output=data.get("output", ""),
            error=data.get("error"),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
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
        self.versions = ToolVersionRegistry()
        if register_defaults:
            self._register_defaults()
            for tool_cls in _ALL_TOOL_CLASSES:
                self.versions.register(tool_cls())

    @property
    def tools(self) -> Mapping[str, ToolSpec]:
        """Read-only view of registered tools."""
        return MappingProxyType(self._tools)

    def _register_defaults(self) -> None:
        tools = [
            CalculatorTool(),
            CurrentTimeTool(),
            WebSearchTool(),
            RunCodeTool(),
            FileReadTool(),
            KnowledgeRetrievalTool(),
            MemoryTool(),
            ImageAnalysisTool(),
            DataAnalysisTool(),
            ImageGenTool(),
            FileQATool(),
            WorkspaceScaffoldTool(),
            WorkspaceWriteTool(),
        ]
        for tool in tools:
            self.register(tool.specify())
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


@dataclass(frozen=True)
class ToolModel:
    """Serializable model of a tool — for storage, transport, and UI."""

    name: str
    description: str
    tool_type: str
    requires_approval: bool = False
    idempotent: bool = False
    version: str = "1"
    auth_scope: str = "public"
    parameters: tuple[dict[str, Any], ...] = ()

    @classmethod
    def build_tool(cls, tool: Tool) -> "ToolModel":
        return cls(
            name=tool.name,
            description=tool.description,
            tool_type=tool.tool_type.value,
            requires_approval=tool.requires_approval,
            idempotent=tool.idempotent,
            version=tool.version,
            auth_scope=tool.auth_scope,
            parameters=tuple(
                {"name": p.name, "type": p.type, "description": p.description, "required": p.required}
                for p in tool.parameters
            ),
        )

    @classmethod
    def build_spec(cls, spec: ToolSpec) -> "ToolModel":
        return cls(
            name=spec.name,
            description=spec.description,
            tool_type="information",
            requires_approval=spec.requires_approval,
            idempotent=spec.idempotent,
            version=spec.version,
            auth_scope=spec.auth_scope,
            parameters=tuple(
                {"name": p.name, "type": p.type, "description": p.description, "required": p.required}
                for p in spec.parameters
            ),
        )


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


# ── Agentic tool instances ────────────────────────────────────────────────────


class ToolInstance:
    """A runtime instance of a tool, bound to an agent context.

    Wraps a ``Tool`` class with per-agent configuration, allowing the same
    tool to be extended and passed between agents without sharing mutable
    state.
    """

    def __init__(self, tool: Tool, config: dict[str, Any] | None = None):
        self.tool = tool
        self.config = dict(config or {})
        self._extensions: list[Callable[[dict[str, Any]], dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return self.tool.name

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Run the tool with config merged into kwargs, then apply extensions."""
        merged = {**self.config, **kwargs}
        result = await self.tool.run(**merged)
        for ext in self._extensions:
            result = ext(result)
        return result

    def extend(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> "ToolInstance":
        """Add a post-processing extension. Returns self for chaining."""
        self._extensions.append(fn)
        return self

    def specify(self) -> ToolSpec:
        return self.tool.specify()
class ToolFactory:
    """Factory for creating tool instances for agentic environments."""

    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or get_tool_registry()
        self._cache: dict[str, ToolInstance] = {}

    def create(self, name: str, config: dict[str, Any] | None = None) -> ToolInstance | None:
        """Create a tool instance by name from the registry."""
        if name in self._cache and not config:
            return self._cache[name]
        spec = self.registry.get(name)
        if spec is None:
            return None
        for cls in _ALL_TOOL_CLASSES:
            if cls.name == name:
                inst = ToolInstance(cls(), config)
                if not config:
                    self._cache[name] = inst
                return inst
        return None

    def create_all(self, config: dict[str, Any] | None = None) -> list[ToolInstance]:
        """Create instances of all registered tools."""
        return [ToolInstance(cls(), config) for cls in _ALL_TOOL_CLASSES]

    def create_for_agent(self, tool_names: list[str], config: dict[str, Any] | None = None) -> list[ToolInstance]:
        """Create tool instances for a specific agent's toolset."""
        instances = []
        for name in tool_names:
            inst = self.create(name, config)
            if inst is not None:
                instances.append(inst)
        return instances

    def clear_cache(self) -> None:
        """Clear the instance cache."""
        self._cache.clear()

class AgentToolset:
    """A collection of tool instances bound to an agent."""

    def __init__(self, tools: list[ToolInstance] | None = None):
        self._tools: dict[str, ToolInstance] = {}
        for t in (tools or []):
            self._tools[t.name] = t

    def add(self, tool: ToolInstance) -> "AgentToolset":
        self._tools[tool.name] = tool
        return self

    def get(self, name: str) -> ToolInstance | None:
        return self._tools.get(name)

    def all(self) -> list[ToolInstance]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def merge(self, other: "AgentToolset") -> "AgentToolset":
        """Merge another toolset into this one (other takes precedence)."""
        merged = AgentToolset(list(self._tools.values()))
        for t in other.all():
            merged.add(t)
        return merged

    def specify_all(self) -> list[ToolSpec]:
        return [t.specify() for t in self.all()]


# ── Core engineering ──────────────────────────────────────────────────────────


class ToolEngine:
    """Core execution engine for tools.

    Manages rate limiting, concurrency, execution history, and health
    monitoring.  All tool execution in agentic environments should go
    through this engine.
    """

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        max_concurrent: int = 4,
        rate_limit_per_minute: int = 60,
    ):
        self.registry = registry or get_tool_registry()
        self.max_concurrent = max_concurrent
        self.rate_limit_per_minute = rate_limit_per_minute
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._executed_count = 0
        self._last_reset = 0.0
        self._history: list[ToolEvent] = []
        self._errors: list[ToolEvent] = []
        self.metrics = ToolMetrics()

    async def execute(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        approve: Callable[..., bool] | None = None,
    ) -> ToolResult:
        """Execute a tool through the engine with full observability."""
        import time

        if not self._check_rate_limit():
            return ToolResult(success=False, output="", error="Rate limit exceeded")

        async with self._semaphore:
            result = await self.registry.execute(name, args or {}, approve=approve)
            # Track history and metrics
            elapsed = getattr(result, "duration_ms", 0.0)
            self.metrics.record(name, elapsed, result.success)
            metadata = getattr(result, "metadata", None) or {}
            if isinstance(metadata, dict) and "event" in metadata:
                event = ToolEvent.parse(metadata["event"])
                self._history.append(event)
                if not result.success:
                    self._errors.append(event)
            return result

    def _check_rate_limit(self) -> bool:
        import time

        now = time.monotonic()
        if now - self._last_reset > 60:
            self._executed_count = 0
            self._last_reset = now
        if self._executed_count >= self.rate_limit_per_minute:
            return False
        self._executed_count += 1
        return True

    def history(self, limit: int = 50) -> list[ToolEvent]:
        """Return recent execution events."""
        return self._history[-limit:]

    def errors(self, limit: int = 50) -> list[ToolEvent]:
        """Return recent error events."""
        return self._errors[-limit:]

    def stats(self) -> dict[str, Any]:
        """Return engine statistics."""
        return {
            "total_executions": len(self._history),
            "total_errors": len(self._errors),
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "max_concurrent": self.max_concurrent,
            "executed_this_minute": self._executed_count,
        }

    def clear_history(self) -> None:
        """Clear execution history."""
        self._history.clear()
        self._errors.clear()


# ── Tool versioning ───────────────────────────────────────────────────────────


class ToolVersion:
    """Tracks tool version and migration history."""

    def __init__(self, name: str, version: str, changelog: str = ""):
        self.name = name
        self.version = version
        self.changelog = changelog
        self._migrations: list[tuple[str, str, Callable[[dict], dict]]] = []

    def add_migration(self, from_ver: str, to_ver: str, fn: Callable[[dict], dict]) -> None:
        """Register a migration function between versions."""
        self._migrations.append((from_ver, to_ver, fn))

    def migrate(self, data: dict[str, Any], from_ver: str, to_ver: str) -> dict[str, Any]:
        """Migrate data from one version to another."""
        result = dict(data)
        for fv, tv, fn in self._migrations:
            if fv == from_ver and tv == to_ver:
                result = fn(result)
        return result

    def is_compatible(self, other_version: str) -> bool:
        """Check if this version is compatible with another."""
        self_parts = self.version.split(".")
        other_parts = other_version.split(".")
        # Major version must match
        return self_parts[0] == other_parts[0] if self_parts and other_parts else False


class ToolVersionRegistry:
    """Registry for tool version tracking."""

    def __init__(self):
        self._versions: dict[str, ToolVersion] = {}

    def register(self, tool: Tool) -> None:
        self._versions[tool.name] = ToolVersion(tool.name, tool.version)

    def get(self, name: str) -> ToolVersion | None:
        return self._versions.get(name)

    def all(self) -> list[ToolVersion]:
        return list(self._versions.values())


# ── Tool metrics ──────────────────────────────────────────────────────────────


class ToolMetrics:
    """Prometheus-style metrics for tool usage."""

    def __init__(self):
        self._counters: dict[str, int] = {}
        self._latencies: dict[str, list[float]] = {}
        self._errors: dict[str, int] = {}

    def record(self, tool_name: str, duration_ms: float, success: bool) -> None:
        """Record a tool execution metric."""
        self._counters[tool_name] = self._counters.get(tool_name, 0) + 1
        self._latencies.setdefault(tool_name, []).append(duration_ms)
        if not success:
            self._errors[tool_name] = self._errors.get(tool_name, 0) + 1

    def counter(self, tool_name: str) -> int:
        return self._counters.get(tool_name, 0)

    def error_count(self, tool_name: str) -> int:
        return self._errors.get(tool_name, 0)

    def avg_latency(self, tool_name: str) -> float:
        lats = self._latencies.get(tool_name, [])
        return sum(lats) / len(lats) if lats else 0.0

    def p99_latency(self, tool_name: str) -> float:
        lats = sorted(self._latencies.get(tool_name, []))
        if not lats:
            return 0.0
        idx = int(len(lats) * 0.99)
        return lats[min(idx, len(lats) - 1)]

    def summary(self) -> dict[str, Any]:
        return {
            name: {
                "count": self.counter(name),
                "errors": self.error_count(name),
                "avg_latency_ms": round(self.avg_latency(name), 2),
                "p99_latency_ms": round(self.p99_latency(name), 2),
            }
            for name in self._counters
        }

    def reset(self) -> None:
        self._counters.clear()
        self._latencies.clear()
        self._errors.clear()


# List of all tool classes for factory lookup
_ALL_TOOL_CLASSES = [
    CalculatorTool,
    CurrentTimeTool,
    WebSearchTool,
    RunCodeTool,
    FileReadTool,
    KnowledgeRetrievalTool,
    MemoryTool,
    ImageAnalysisTool,
    DataAnalysisTool,
    ImageGenTool,
    FileQATool,
    WorkspaceScaffoldTool,
    WorkspaceWriteTool,
]

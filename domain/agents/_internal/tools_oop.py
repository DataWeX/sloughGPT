"""OOP Tool implementations — standardized Tool subclasses."""

from __future__ import annotations

import asyncio
import datetime
import logging
import math
import os
import re
import subprocess
import tempfile
from typing import Any

from domain.agents._internal.tool_base import Tool

logger = logging.getLogger("slo.tools")


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate a mathematical expression"
    requires_approval = False

    async def execute(self, expression: str = "", **kw: Any) -> dict[str, Any]:
        try:
            allowed = set("0123456789+-*/().,^% eE")
            if not all(c in allowed for c in expression):
                return {"output": "", "error": "Invalid characters in expression"}
            result = eval(expression, {"__builtins__": {}}, {"math": math})
            return {"output": str(result)}
        except Exception as e:
            return {"output": "", "error": str(e)}


class CurrentTimeTool(Tool):
    name = "current_time"
    description = "Get the current date and time"
    requires_approval = False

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


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web for information"
    requires_approval = True

    async def execute(self, query: str = "", num_results: int = 3, **kw: Any) -> dict[str, Any]:
        try:
            from web_search import web_search as ws

            results = ws(query, num_results=num_results)
            return {"output": str(results)}
        except ImportError:
            return {"output": "", "error": "Web search not available. Try installing `web_search` package."}
        except Exception as e:
            return {"output": "", "error": str(e)}


class RunCodeTool(Tool):
    name = "run_code"
    description = "Execute Python or shell code safely"
    requires_approval = True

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


class FileReadTool(Tool):
    name = "file_read"
    description = "Read contents of a file"
    requires_approval = False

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


class KnowledgeRetrievalTool(Tool):
    name = "knowledge_retrieval"
    description = "Search knowledge base for relevant information"
    requires_approval = False

    async def execute(self, query: str = "", **kw: Any) -> dict[str, Any]:
        # RAG first, docs fallback
        try:
            rag = self._query_knowledge_engine(query)
            if rag:
                blocks = []
                for m in rag:
                    source = m.get("source") or m.get("topic") or "knowledge"
                    blocks.append(f"**{source}** (topic: {m.get('topic', 'general')}):\n{m['content'][:500]}")
                return {"output": f"Found {len(rag)} relevant documents:\n\n" + "\n\n---\n\n".join(blocks[:5]), "engine": "rag", "count": len(rag)}
        except Exception:
            pass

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

    def _query_knowledge_engine(self, query: str) -> list:
        return []


class MemoryTool(Tool):
    name = "memory"
    description = "Agent long-term memory — store or retrieve facts"
    requires_approval = False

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


class ImageAnalysisTool(Tool):
    name = "image_analysis"
    description = "Analyze an image and describe its contents"
    requires_approval = False

    async def execute(self, image_path: str = "", **kw: Any) -> dict[str, Any]:
        return {"output": f"Image analysis not yet implemented for: {image_path}"}


class DataAnalysisTool(Tool):
    name = "data_analysis"
    description = "Analyze a dataset and compute statistics"
    requires_approval = False

    async def execute(self, data_path: str = "", operation: str = "summary", **kw: Any) -> dict[str, Any]:
        return {"output": f"Data analysis ({operation}) not yet implemented for: {data_path}"}


class ImageGenTool(Tool):
    name = "image_gen"
    description = "Generate an image from a text description"
    requires_approval = False

    async def execute(self, prompt: str = "", style: str = "realistic", **kw: Any) -> dict[str, Any]:
        return {"output": f"Image generation not yet implemented for: {prompt}"}


class FileQATool(Tool):
    name = "file_qa"
    description = "Answer a question from a specific file"
    requires_approval = False

    async def execute(self, query: str = "", path: str = "", **kw: Any) -> dict[str, Any]:
        return {"output": f"File QA not yet implemented for: {query} in {path}"}


class WorkspaceScaffoldTool(Tool):
    name = "workspace_scaffold"
    description = "Create a project on disk from a template"
    requires_approval = False

    async def execute(self, name: str = "", template: str = "static", **kw: Any) -> dict[str, Any]:
        return {"output": f"Workspace scaffold not yet implemented for: {name} ({template})"}


class WorkspaceWriteTool(Tool):
    name = "workspace_write"
    description = "Write or replace one file inside an existing project"
    requires_approval = False

    async def execute(self, project: str = "", path: str = "", content: str = "", **kw: Any) -> dict[str, Any]:
        return {"output": f"Workspace write not yet implemented for: {project}/{path}"}


# Registry of all tool instances
ALL_TOOLS = [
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

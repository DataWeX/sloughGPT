"""
AgentLoop — interactive agent loop for the shell REPL.

Adapter onto the canonical ``domain.agents`` loop
(:class:`domain.agents._internal.loop.AgentLoop`): this class owns only the
REPL seam — prompt rendering for the sync ``generate_fn``, the y/n/quit
approval prompt, the shell tool implementations, and terminal display.
Decode (canonical fenced ``tool_call`` blocks), argument validation,
iteration bounds and event sequencing are the canonical loop's — this file
previously carried its own copy of all of them (own JSON scraping, own
approval flow, own executor), which is the duplication the canonical loop
exists to retire.

Behaviour preserved at the REPL seam: same tools, same approval prompts
(read/search auto-approved; run/write/edit prompt; ``quit`` aborts the run),
same ``answer``-tool final, same max-iterations outcome and display strings.
One deliberate change: a reply that is not a tool call is a final answer,
never executed as a shell command (the old copy's fallback).

Usage:
    loop = AgentLoop(repl, generate_fn)
    loop.run("fix the bug in main.py")
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import aclosing
from typing import Any

from domain.agents._internal.loop import AgentLoop as _CanonicalLoop
from domain.agents._internal.protocol import ToolCall
from domain.agents._internal.tools import ToolParam, ToolRegistry, ToolSpec

logger = logging.getLogger("slo.shell.agent")

# Tool definitions the LLM can plan to use
SHELL_TOOLS = [
    {
        "name": "run_command",
        "description": "Execute a shell command and return its output",
        "parameters": {
            "command": "The shell command to execute",
            "explanation": "Why this command is needed",
        },
    },
    {
        "name": "read_file",
        "description": "Read a file's contents",
        "parameters": {
            "path": "File path to read",
            "explanation": "Why this file needs to be read",
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file (creates or overwrites)",
        "parameters": {
            "path": "File path to write",
            "content": "Content to write",
            "explanation": "Why this file needs to be written",
        },
    },
    {
        "name": "edit_file",
        "description": "Replace a section in a file",
        "parameters": {
            "path": "File path to edit",
            "old_text": "Text to find and replace",
            "new_text": "Replacement text",
            "explanation": "Why this edit is needed",
        },
    },
    {
        "name": "search_code",
        "description": "Search for patterns in the codebase",
        "parameters": {
            "pattern": "Regex pattern to search for",
            "path": "Directory to search in (default: current)",
            "explanation": "What we're looking for",
        },
    },
    {
        "name": "answer",
        "description": "Final answer — task is complete",
        "parameters": {
            "message": "The final answer or summary",
        },
    },
]

TOOL_SCHEMAS = json.dumps(SHELL_TOOLS, indent=2)

SYSTEM_PROMPT = """You are an AI coding agent running in a shell. You can execute commands, read/write files, and search code.

You have access to these tools:
{tools}

RULES:
1. Think step-by-step about what needs to be done.
2. Use tools one at a time, as a single fenced tool_call block per reply.
3. After each tool result, decide the next step.
4. When the task is complete, use the "answer" tool.
5. Always explain what you're doing and why.
6. For destructive operations (rm, overwrite, etc.), be explicit.
7. If unsure, ask the user for clarification using "answer".

Respond with EXACTLY ONE fenced tool call per turn:
```tool_call
{"name": "tool_name", "args": {"key": "value"}}
```

Or for final answer:
```tool_call
{"name": "answer", "args": {"message": "your summary"}}
```
"""

# Tools that stop for approval before executing; everything else
# (read_file, search_code, answer) auto-approves — the shell loop's
# long-standing safe list, now declared where the canonical loop reads it.
_APPROVAL_TOOLS = {"run_command", "write_file", "edit_file"}


class _AbortRun(Exception):
    """Operator typed quit (or EOF) at an approval prompt — end the run."""


class _PlanFailed(Exception):
    """generate_fn raised or returned nothing — no plan could be fetched."""


class AgentLoop:
    """Interactive agent loop with tool approval, over the canonical loop.

    ``generate_fn`` maps a rendered prompt string to the model's reply
    (sync, as the REPL has always provided it); the adapter renders the
    canonical loop's messages back into that single prompt string.
    """

    def __init__(
        self,
        repl: Any,
        generate_fn: Callable[[str], str],
        max_iterations: int = 15,
        auto_approve: bool = False,
    ):
        self.repl = repl
        self.generate_fn = generate_fn
        self.max_iterations = max_iterations
        self.auto_approve = auto_approve
        self._tools = self._build_registry()
        # Decision of the approval currently in flight, read by the driver
        # when the tool_result lands (canonical loop is strictly serial).
        self._last_decision: bool | None = None

    # ── Canonical-loop seam ──────────────────────────────────────────

    def _build_registry(self) -> ToolRegistry:
        """Shell tools as canonical ToolSpecs over the existing executors."""
        registry = ToolRegistry(register_defaults=False)
        for tool in SHELL_TOOLS:
            name = tool["name"]
            parameters = [
                ToolParam(
                    param,
                    "string",
                    description,
                    required=param != "explanation",
                )
                for param, description in tool["parameters"].items()
            ]
            registry.register(
                ToolSpec(
                    name=name,
                    description=tool["description"],
                    parameters=parameters,
                    execute=self._answer_tool if name == "answer" else self._tool_execute(name),
                    requires_approval=name in _APPROVAL_TOOLS,
                )
            )
        return registry

    def _tool_execute(self, name: str) -> Callable[..., Any]:
        async def execute(**kwargs: Any) -> dict[str, Any]:
            result = self._execute_tool(name, kwargs)
            if result.get("success"):
                return {"output": result.get("output", "")}
            error = result.get("error")
            if error is None and "exit_code" in result:
                error = f"command exited with code {result['exit_code']}"
            return {"output": result.get("output", ""), "error": error or str(result)}

        return execute

    async def _answer_tool(self, message: str = "", **_kwargs: Any) -> dict[str, Any]:
        return {"output": message}

    async def _infer(self, messages: list[dict[str, Any]], specs: list[ToolSpec]) -> str:
        """Canonical InferFn over the sync generate_fn (prompt = joined messages)."""
        parts = []
        for message in messages:
            if message.get("role") == "tool":
                parts.append(f"Tool result:\n{message.get('content', '')}")
            else:
                parts.append(str(message.get("content", "")))
        try:
            response = self.generate_fn("\n".join(parts))
        except Exception as e:
            logger.warning("LLM generation failed: %s", e)
            raise _PlanFailed from e
        if not response:
            raise _PlanFailed("empty response")
        return response

    def _approve(self, call: ToolCall) -> bool:
        """Approval prompt. Returns the decision; ``quit``/EOF abort the run
        (the canonical approver is boolean-only, so abort rides an exception
        the driver catches — the old tri-state, same UX)."""
        if self.auto_approve:
            self._last_decision = True
            return True
        try:
            self.repl.io.write(f"  {_C_YELLOW}Approve?{_C_RESET} [y/n/quit]: ", end="")
            answer = self.repl.io.read("").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise _AbortRun from None
        if answer in ("quit", "q", "abort"):
            raise _AbortRun
        self._last_decision = answer in ("y", "yes", "ok", "approve")
        return self._last_decision

    # ── Run ──────────────────────────────────────────────────────────

    def run(self, user_request: str) -> str:
        """Run the agent loop. Returns the final answer."""
        self._last_decision = None
        system = SYSTEM_PROMPT.replace("{tools}", TOOL_SCHEMAS)

        self.repl._print(f"\n  {_C_BOLD}Agent loop started{_C_RESET}")
        self.repl._print(f"  Request: {user_request}")
        self.repl._print(f"  Max iterations: {self.max_iterations}")
        self.repl._print(
            f"  Type {_C_YELLOW}yes{_C_RESET} to approve, {_C_YELLOW}no{_C_RESET} to skip, {_C_YELLOW}quit{_C_RESET} to abort\n"
        )

        try:
            return asyncio.run(self._drive(user_request, system))
        except _AbortRun:
            self.repl._print(f"  {_C_DIM}Agent aborted by user{_C_RESET}")
            return ""
        except _PlanFailed:
            self.repl._print(f"  {_C_RED}Failed to get plan from LLM{_C_RESET}")
            return ""

    async def _drive(self, user_request: str, system: str) -> str:
        """Consume canonical events as REPL display; return the final answer."""
        loop = _CanonicalLoop(max_iters=self.max_iterations)
        decode_failed = False
        last_iteration = 0
        async with aclosing(
            loop.run(
                user_request,
                infer=self._infer,
                tools=self._tools,
                system_prompt=system,
                approve=self._approve,
            )
        ) as events:
            async for ev in events:
                payload = ev.payload
                if ev.kind == "tool_call":
                    iteration = payload.get("iteration", 0)
                    if iteration >= 1 and iteration != last_iteration:
                        last_iteration = iteration
                        self.repl._print(
                            f"  {_C_DIM}── iteration {iteration}/{self.max_iterations} ──{_C_RESET}"
                        )
                    self._last_decision = None
                    self._show_plan(payload["name"], payload.get("args", {}))
                elif ev.kind == "tool_result":
                    if payload["name"] == "answer":
                        final_answer = payload.get("output") or "Done."
                        self.repl._print(f"\n  {_C_GREEN}Agent complete{_C_RESET}")
                        self.repl._print(f"  {final_answer}\n")
                        return final_answer
                    if self._last_decision is False:
                        self.repl._print(f"  {_C_DIM}Skipped{_C_RESET}")
                    else:
                        self._show_output(payload.get("output") or payload.get("error") or "")
                    self.repl._print("")
                elif ev.kind == "error":
                    if payload.get("stage") == "decode":
                        decode_failed = True
                        self.repl._print(f"  {_C_RED}Failed to get plan from LLM{_C_RESET}")
                    else:
                        logger.warning("agent loop error event: %s", payload)
                elif ev.kind == "final":
                    if decode_failed:
                        return ""
                    if payload.get("truncated"):
                        self.repl._print(f"  {_C_YELLOW}Max iterations reached{_C_RESET}")
                        return "Max iterations reached."
                    final_answer = (payload.get("text") or "").strip() or "Done."
                    self.repl._print(f"\n  {_C_GREEN}Agent complete{_C_RESET}")
                    self.repl._print(f"  {final_answer}\n")
                    return final_answer
        return ""

    def _show_output(self, output: str) -> None:
        """Display a tool result, truncating long output (head/tail)."""
        if not output:
            return
        lines = output.strip().split("\n")
        if len(lines) > 30:
            truncated = (
                "\n".join(lines[:15])
                + f"\n  {_C_DIM}... ({len(lines) - 30} lines omitted) ...{_C_RESET}\n"
                + "\n".join(lines[-15:])
            )
            self.repl._print(f"  Output ({len(lines)} lines):\n{truncated}")
        else:
            self.repl._print(f"  Output:\n{output}")

    def _show_plan(self, tool: str, args: dict) -> None:
        """Display the planned action."""
        color = _C_YELLOW if tool in ("write_file", "edit_file") else _C_CYAN
        self.repl._print(f"  {color}Plan: {tool}{_C_RESET}")

        if tool == "run_command":
            self.repl._print(f"    Command: {args.get('command', '?')}")
        elif tool == "read_file":
            self.repl._print(f"    File: {args.get('path', '?')}")
        elif tool == "write_file":
            path = args.get("path", "?")
            content = args.get("content", "")
            lines = content.count("\n") + 1
            self.repl._print(f"    File: {path} ({lines} lines)")
        elif tool == "edit_file":
            self.repl._print(f"    File: {args.get('path', '?')}")
            old = args.get("old_text", "")[:60]
            new = args.get("new_text", "")[:60]
            self.repl._print(f"    Find:    {old}...")
            self.repl._print(f"    Replace: {new}...")
        elif tool == "search_code":
            self.repl._print(f"    Pattern: {args.get('pattern', '?')}")
            self.repl._print(f"    Path:    {args.get('path', '.')}")

    def _execute_tool(self, tool: str, args: dict) -> dict:
        """Execute a tool and return the result."""
        try:
            if tool == "run_command":
                return self._exec_command(args.get("command", ""))
            elif tool == "read_file":
                return self._exec_read_file(args.get("path", ""))
            elif tool == "write_file":
                return self._exec_write_file(args.get("path", ""), args.get("content", ""))
            elif tool == "edit_file":
                return self._exec_edit_file(
                    args.get("path", ""),
                    args.get("old_text", ""),
                    args.get("new_text", ""),
                )
            elif tool == "search_code":
                return self._exec_search(args.get("pattern", ""), args.get("path", "."))
            else:
                return {"success": False, "error": f"Unknown tool: {tool}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _exec_command(self, command: str) -> dict:
        """Execute a shell command via the REPL."""
        if not command.strip():
            return {"success": False, "error": "Empty command"}

        # Use the REPL's execute for proper capture
        output, exit_code = self.repl.execute(command)
        return {
            "success": exit_code == 0,
            "output": output,
            "exit_code": exit_code,
        }

    def _exec_read_file(self, path: str) -> dict:
        """Read a file."""
        from pathlib import Path

        p = Path(path).expanduser()
        if not p.exists():
            return {"success": False, "error": f"File not found: {path}"}
        if not p.is_file():
            return {"success": False, "error": f"Not a file: {path}"}
        if p.stat().st_size > 1_000_000:
            return {"success": False, "error": f"File too large ({p.stat().st_size} bytes)"}
        content = p.read_text(errors="replace")
        return {"success": True, "output": content}

    def _exec_write_file(self, path: str, content: str) -> dict:
        """Write content to a file."""
        from pathlib import Path

        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        lines = content.count("\n") + 1
        return {"success": True, "output": f"Wrote {lines} lines to {path}"}

    def _exec_edit_file(self, path: str, old_text: str, new_text: str) -> dict:
        """Replace text in a file."""
        from pathlib import Path

        p = Path(path).expanduser()
        if not p.exists():
            return {"success": False, "error": f"File not found: {path}"}
        content = p.read_text(errors="replace")
        if old_text not in content:
            return {"success": False, "error": f"Text not found in {path}"}
        count = content.count(old_text)
        new_content = content.replace(old_text, new_text)
        p.write_text(new_content)
        return {"success": True, "output": f"Replaced {count} occurrence(s) in {path}"}

    def _exec_search(self, pattern: str, path: str) -> dict:
        """Search for patterns in files."""
        import subprocess

        try:
            result = subprocess.run(
                [
                    "grep",
                    "-rn",
                    "--include=*.py",
                    "--include=*.ts",
                    "--include=*.tsx",
                    "--include=*.js",
                    "--include=*.jsx",
                    "--include=*.md",
                    pattern,
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = result.stdout
            if not output:
                return {"success": True, "output": "No matches found"}
            lines = output.strip().split("\n")
            if len(lines) > 50:
                output = "\n".join(lines[:50]) + f"\n... ({len(lines) - 50} more matches)"
            return {"success": True, "output": output}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Search timed out"}
        except Exception as e:
            return {"success": False, "error": str(e)}


# Color constants (local to avoid circular import with repl.py)
import os as _os

_NO_COLOR = _os.environ.get("NO_COLOR")
if _NO_COLOR:
    _C_CYAN = _C_GREEN = _C_RED = _C_YELLOW = _C_DIM = _C_BOLD = _C_RESET = ""
else:
    _C_CYAN = "\033[36m"
    _C_GREEN = "\033[32m"
    _C_RED = "\033[31m"
    _C_YELLOW = "\033[33m"
    _C_DIM = "\033[2m"
    _C_BOLD = "\033[1m"
    _C_RESET = "\033[0m"

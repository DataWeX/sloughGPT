"""
Multi-agent system — specialized agents collaborating on a goal.

Parallel-aware orchestration:
  1. Orchestrator receives a goal
  2. LLM plans subtasks with dependency info
  3. Tasks grouped by dependency level (independent → parallel)
  4. Each level's tasks run in parallel via ThreadPoolExecutor
  5. Sequential levels feed context forward
  6. Final response composed and returned

Usage:
    from domain.agents._internal.multi import MultiAgentOrchestrator, get_orchestrator

    orch = get_orchestrator()
    result = orch.execute("research transformers and write a summary")
    print(result["response"])
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from domain.shell._internal.commands import ShellCommands

logger = logging.getLogger("slo.agents.multi")


# ── Agent definitions ─────────────────────────────────────────────────


@dataclass
class SpecializedAgent:
    """A specialized agent with a role and system prompt."""

    name: str
    role: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "description": self.system_prompt[:80] + "...",
        }


DEFAULT_AGENTS: dict[str, SpecializedAgent] = {
    "researcher": SpecializedAgent(
        name="Researcher",
        role="research and gather information",
        system_prompt=(
            "You are a research agent. Your job is to find information, "
            "analyze it, and present clear findings. Be thorough and cite "
            "key facts. Output structured notes, not a finished article."
        ),
        tools=["web_search", "memory"],
    ),
    "writer": SpecializedAgent(
        name="Writer",
        role="write and compose content",
        system_prompt=(
            "You are a writing agent. Your job is to take research notes "
            "and turn them into clear, well-structured content. Write in "
            "a professional tone suitable for the given audience."
        ),
        tools=["memory"],
    ),
    "coder": SpecializedAgent(
        name="Coder",
        role="write and analyze code",
        system_prompt=(
            "You are a coding agent. Your job is to write, review, and "
            "explain code. Output working code with brief explanations. "
            "Prefer Python unless told otherwise."
        ),
        tools=["code_execution", "file_search"],
    ),
    "critic": SpecializedAgent(
        name="Critic",
        role="review and improve work",
        system_prompt=(
            "You are a critic agent. Your job is to review work from "
            "other agents, identify gaps, suggest improvements, and "
            "flag errors. Be constructive and specific."
        ),
        tools=["memory"],
    ),
}


# ── Task model ────────────────────────────────────────────────────────


class TaskStatus:
    PENDING = "pending"
    LIVE = "live"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentTask:
    """A subtask assigned to a specific agent."""

    id: str
    description: str
    assigned_agent: str
    context: str = ""
    result: str = ""
    status: str = TaskStatus.PENDING
    error: str = ""
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "agent": self.assigned_agent,
            "status": self.status,
            "result_preview": self.result[:100] if self.result else "",
            "depends_on": self.depends_on,
        }


# ── Multi-agent orchestrator ──────────────────────────────────────────


class MultiAgentOrchestrator:
    """Orchestrates multiple specialized agents to accomplish a goal.

    Tasks without dependencies run in parallel; dependent tasks wait
    for their upstream results before executing. This reduces total
    wall-clock time for goals that decompose into independent subtasks.
    """

    def __init__(
        self,
        agents: dict[str, SpecializedAgent] | None = None,
        approve: Callable[..., bool] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.agents = agents or dict(DEFAULT_AGENTS)
        self._cmds = ShellCommands
        # Approval policy for requires_approval tools (web_search, run_code):
        # None = fail-closed refusal, exactly as before this seam existed.
        # Callers with a human (REPL) or a policy (headless routines, API)
        # pass make_approver(...) / make_pending_approver(...) — see
        # domain.agents._internal.approver. Async (pending) approvers are
        # honored on the async path only; the sync gate fails closed on them.
        self._approve = approve
        # Transport event sink (approval_requested frames), invoked
        # synchronously BEFORE each approval decision — the same
        # frame-first rule as AgentLoop._run_call. Per-instance state: a
        # streaming caller builds a FRESH orchestrator per run (never share
        # the singleton across concurrent streams).
        self._on_event = on_event
        self._load_custom_agents()

    def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception as exc:  # a broken sink must not break the gate
            logger.debug("orchestrator event sink failed: %s", exc)

    def _load_custom_agents(self):
        """Load custom agents from ~/.config/sloughgpt/custom_agents.json."""
        try:
            import json
            from pathlib import Path

            agents_file = Path.home() / ".config" / "sloughgpt" / "custom_agents.json"
            if agents_file.exists():
                custom = json.loads(agents_file.read_text())
                for key, data in custom.items():
                    if key not in self.agents:
                        self.agents[key] = SpecializedAgent(
                            name=data["name"],
                            role=data["role"],
                            system_prompt=data["system_prompt"],
                            tools=data.get("tools", ["memory"]),
                        )
        except Exception as e:
            logger.debug("custom agents file load failed: %s", e)

    def list_agents(self) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self.agents.values()]

    def get_agent(self, name: str) -> SpecializedAgent | None:
        return self.agents.get(name)

    def execute(self, goal: str, context: str = "") -> dict[str, Any]:
        """Execute a goal using parallel-aware multi-agent orchestration.

        Steps:
          1. Plan subtasks with dependency info (LLM)
          2. Group tasks into parallel batches by dependency level
          3. Run each batch in parallel via ThreadPoolExecutor
          4. Pass context from dependencies forward
          5. Compose final response from all results
        """
        tasks = self._plan(goal, context)
        if not tasks:
            return {"response": "Could not plan this goal.", "tasks": []}

        task_map = {t.id: t for t in tasks}
        levels = self._compute_levels(tasks)
        results_ctx: dict[str, str] = {}

        for level_idx, task_ids in enumerate(levels):
            logger.info(
                "Executing level %d (%d tasks in parallel)",
                level_idx,
                len(task_ids),
                extra={"tag": "MODEL"},
            )
            with ThreadPoolExecutor(max_workers=len(task_ids)) as pool:
                future_map = {}
                for tid in task_ids:
                    task = task_map[tid]
                    task.status = TaskStatus.LIVE
                    dep_context = self._build_dep_context(task, task_map, results_ctx)
                    future = pool.submit(self._run_agent, task, goal, dep_context)
                    future_map[future] = task

                for future in as_completed(future_map):
                    task = future_map[future]
                    try:
                        result = future.result()
                        task.result = result
                        task.status = TaskStatus.COMPLETED
                        results_ctx[task.id] = result
                    except Exception as e:
                        error = str(e)
                        task.error = error
                        task.status = TaskStatus.FAILED
                        results_ctx[task.id] = f"[error: {error}]"

        final = self._compose(goal, tasks)
        return {"response": final, "tasks": [t.to_dict() for t in tasks]}

    async def async_execute(self, goal: str, context: str = "") -> dict[str, Any]:
        """Async version of execute — uses asyncio.gather instead of ThreadPoolExecutor.

        Inference calls cross the async seam via ``asyncio.to_thread`` (see
        ``_async_generate``); no ``httpx.AsyncClient`` is involved.
        Tasks within a dependency level run concurrently via asyncio.gather.
        """
        tasks = await self._async_plan(goal, context)
        if not tasks:
            return {"response": "Could not plan this goal.", "tasks": []}

        task_map = {t.id: t for t in tasks}
        levels = self._compute_levels(tasks)
        results_ctx: dict[str, str] = {}

        for level_idx, task_ids in enumerate(levels):
            logger.info(
                "Executing level %d (%d tasks in parallel via asyncio)",
                level_idx,
                len(task_ids),
                extra={"tag": "MODEL"},
            )

            async def run_task(tid: str) -> None:
                task = task_map[tid]
                task.status = TaskStatus.LIVE
                dep_context = self._build_dep_context(task, task_map, results_ctx)
                try:
                    result = await self._async_run_agent(task, goal, dep_context)
                    task.result = result
                    task.status = TaskStatus.COMPLETED
                    results_ctx[tid] = result
                except Exception as e:
                    error = str(e)
                    task.error = error
                    task.status = TaskStatus.FAILED
                    results_ctx[tid] = f"[error: {error}]"

            await asyncio.gather(*[run_task(tid) for tid in task_ids], return_exceptions=True)

        final = await self._async_compose(goal, tasks)
        return {"response": final, "tasks": [t.to_dict() for t in tasks]}

    def _plan(self, goal: str, context: str) -> list[AgentTask]:
        """Use LLM to plan subtasks with dependency info."""
        agent_names = ", ".join(self.agents.keys())
        prompt = (
            f"Goal: {goal}\n"
            f"Available agents: {agent_names}\n"
            f"Break this goal into 1-4 subtasks. "
            f"Tasks that can run in parallel go in the same level "
            f"(depends_on is empty for independent tasks). "
            f"Tasks that depend on earlier results set depends_on.\n"
            f"Format: JSON array of "
            f"{{'id': str, 'description': str, 'agent': str, "
            f"'depends_on': list[str]}}\n"
            f"Return ONLY the JSON, no other text."
        )
        resp = self._generate(prompt)

        try:
            plan = json.loads(resp)
            if not isinstance(plan, list):
                plan = [plan]
        except (json.JSONDecodeError, TypeError):
            match = re.search(r"\[.*?\]", resp, re.DOTALL)
            if match:
                try:
                    plan = json.loads(match.group())
                except json.JSONDecodeError:
                    return self._simple_plan(goal)
            else:
                return self._simple_plan(goal)

        tasks = []
        for i, item in enumerate(plan):
            agent_name = item.get("agent", "researcher")
            if agent_name not in self.agents:
                agent_name = "researcher"
            deps = item.get("depends_on") or []
            if isinstance(deps, str):
                deps = [deps]
            tasks.append(
                AgentTask(
                    id=item.get("id", str(i + 1)),
                    description=item.get("description", item.get("task", f"Step {i + 1}")),
                    assigned_agent=agent_name,
                    depends_on=[d for d in deps if d],
                )
            )
        return tasks or self._simple_plan(goal)

    def _simple_plan(self, goal: str) -> list[AgentTask]:
        """Fallback plan when LLM fails — independent research + write."""
        return [
            AgentTask(
                id="1", description=f"Research: {goal}", assigned_agent="researcher", depends_on=[]
            ),
            AgentTask(
                id="2",
                description="Write: synthesize findings",
                assigned_agent="writer",
                depends_on=["1"],
            ),
        ]

    def _compute_levels(self, tasks: list[AgentTask]) -> list[list[str]]:
        """Topological sort into parallel levels by dependency.

        Returns [[level_0_ids], [level_1_ids], ...] where each level's
        tasks have no remaining unmet dependencies.
        """
        remaining: set[str] = {t.id for t in tasks}
        completed: set[str] = set()
        task_map = {t.id: t for t in tasks}
        levels: list[list[str]] = []

        while remaining:
            level = [
                tid
                for tid in remaining
                if all(dep in completed for dep in task_map[tid].depends_on)
            ]
            if not level:
                # Circular or broken dependency — run remaining anyway
                level = list(remaining)
            levels.append(level)
            for tid in level:
                completed.add(tid)
                remaining.discard(tid)

        return levels

    def _build_dep_context(
        self,
        task: AgentTask,
        task_map: dict[str, AgentTask],
        results_ctx: dict[str, str],
    ) -> str:
        """Build context string from completed dependencies."""
        parts = []
        for dep_id in task.depends_on:
            dep_task = task_map.get(dep_id)
            if dep_task and dep_id in results_ctx:
                name = dep_task.assigned_agent
                parts.append(f"[{name} ({dep_task.description})]\n{results_ctx[dep_id]}")
        return "\n\n".join(parts)

    def _run_agent(self, task: AgentTask, goal: str, dep_context: str) -> str:
        """Run a single agent on its task."""
        agent = self.agents.get(task.assigned_agent)
        if not agent:
            return f"[No agent '{task.assigned_agent}' available]"

        prev = f"Dependency context:\n{dep_context}" if dep_context else ""
        prompt = (
            f"{agent.system_prompt}\n\n"
            f"Goal: {goal}\n"
            f"Your task: {task.description}\n"
            f"Available tools: {', '.join(agent.tools) if agent.tools else 'none'}\n"
            f"{prev}\n"
            f"Output your work below:"
        )
        result = self._generate(prompt, max_tokens=300)
        result = result.strip()

        # Try executing a tool if detected in the output
        tool_result = self._try_execute_tool(result, agent.tools)
        if tool_result:
            result = f"{result}\n\n[Tool output]: {tool_result}"

        return result

    def _compose(self, goal: str, tasks: list[AgentTask]) -> str:
        """Compose final output from all task results."""
        completed = [t for t in tasks if t.status == TaskStatus.COMPLETED]
        if not completed:
            return "All agents failed."

        lines = [f"# Result: {goal}", ""]
        for t in completed:
            agent = self.agents.get(t.assigned_agent)
            name = agent.name if agent else t.assigned_agent
            lines.append(f"## {name}: {t.description}")
            lines.append(t.result)
            lines.append("")

        summary_prompt = (
            f"Synthesize the following agent outputs into a cohesive response "
            f"for the user's goal: {goal}\n\n" + "\n".join(lines) + "\n\nFinal response:"
        )
        summary = self._generate(summary_prompt, max_tokens=400)
        return summary.strip()

    def _generate(self, prompt: str, max_tokens: int = 200) -> str:
        """Generate text via inference API (sync)."""
        result = self._cmds.generate(prompt, max_tokens=max_tokens)
        if isinstance(result, dict) and "text" in result:
            return result["text"]
        if isinstance(result, dict) and "error" in result:
            return f"[LLM error: {result['error']}]"
        return str(result)

    async def _async_generate(self, prompt: str, max_tokens: int = 200) -> str:
        """Generate text via inference API (async — non-blocking).

        Rides the ONE sync contract (``ShellCommands.generate``) across the
        async seam with ``asyncio.to_thread`` — the pattern ``agents.py``
        already uses for ``_inference_fn``. ``ShellCommands`` has no
        ``generate_async``: adding one would be a second ladder for a single
        call site, and in local mode ``_api_post`` dispatches in-process
        anyway (``local_api.dispatch_post``), so this is a function call
        crossing threads, not a transport crossing.
        """
        result = await asyncio.to_thread(self._cmds.generate, prompt, max_tokens=max_tokens)
        if isinstance(result, dict) and "text" in result:
            return result["text"]
        if isinstance(result, dict) and "error" in result:
            return f"[LLM error: {result['error']}]"
        return str(result)

    def _gate_approval(
        self, registry: Any, tool_name: str, args: dict[str, Any]
    ) -> tuple[bool, Callable[..., bool] | None]:
        """Decide approval for one detected intent (mirrors loop._run_call).

        Returns ``(False, None)`` to refuse the call; otherwise ``(True,
        approve)`` where ``approve`` is the callable to pass to ``execute()``
        as the approval-obtained-upstream declaration (``None`` when the tool
        needs none). Without an installed approver, approval-requiring tools
        refuse — the pre-seam behavior, now policy-driven instead of bare.
        """
        from .protocol import ToolCall

        spec = registry.get(tool_name)
        if spec is None or not spec.requires_approval:
            return True, None
        if self._approve is None:
            return False, None
        # Frame-first: the transport learns a decision is pending BEFORE the
        # approver (possibly a human prompt, possibly a parked future) runs.
        self._emit({"phase": "approval_requested", "name": tool_name, "args": args})
        decision = self._approve(ToolCall(name=tool_name, args=args))
        if inspect.isawaitable(decision):
            # Async approver on the sync path: never truthily waved through
            # (a coroutine object is truthy!) — close it and fail closed.
            # Pending approvers belong to the async gate below.
            if inspect.iscoroutine(decision):
                decision.close()
            return False, None
        if not decision:
            return False, None
        return True, self._approve

    async def _gate_approval_async(
        self, registry: Any, tool_name: str, args: dict[str, Any]
    ) -> tuple[bool, Callable[..., bool] | None]:
        """Async twin of ``_gate_approval``: awaits awaitable approvers.

        This is the gate the one-way-stream transports use: the emitted
        ``approval_requested`` event precedes the (possibly parked) pending
        decision, exactly like ``AgentLoop._run_call``. Sync approvers keep
        working unchanged (their bool decision is used as-is).
        """
        from .protocol import ToolCall

        spec = registry.get(tool_name)
        if spec is None or not spec.requires_approval:
            return True, None
        if self._approve is None:
            return False, None
        self._emit({"phase": "approval_requested", "name": tool_name, "args": args})
        decision = self._approve(ToolCall(name=tool_name, args=args))
        if inspect.isawaitable(decision):
            decision = await decision
        if not decision:
            return False, None
        return True, self._approve

    def _try_execute_tool(self, text: str, agent_tools: list[str]) -> str | None:
        """Detect and execute a tool from agent output text. Returns result or None."""
        from .tools import get_tool_registry

        registry = get_tool_registry()
        intent = registry.detect_tool_intent(text)
        if not intent:
            return None
        tool_name, args = intent
        if tool_name not in agent_tools:
            return None
        granted, approve_arg = self._gate_approval(registry, tool_name, args)
        if not granted:
            return None
        import asyncio

        # get_running_loop raises RuntimeError when no loop runs in this
        # thread — the normal case for the sync path, not an error.
        has_running_loop = True
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            has_running_loop = False
        if has_running_loop:
            return None  # already on a running loop — the sync path cannot block it
        # Fresh loop per call: the ambient current loop may be closed by an
        # earlier async test/run (get_event_loop would hand back the dead
        # loop and every execute would silently fail closed to None).
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(registry.execute(tool_name, args, approve=approve_arg))
        except Exception:
            return None
        finally:
            loop.close()
        if result.success:
            return result.output
        return None

    async def _async_try_execute_tool(self, text: str, agent_tools: list[str]) -> str | None:
        """Async detect and execute a tool from agent output text."""
        from .tools import get_tool_registry

        registry = get_tool_registry()
        intent = registry.detect_tool_intent(text)
        if not intent:
            return None
        tool_name, args = intent
        if tool_name not in agent_tools:
            return None
        granted, approve_arg = await self._gate_approval_async(registry, tool_name, args)
        if not granted:
            return None
        try:
            result = await registry.execute(tool_name, args, approve=approve_arg)
        except Exception:
            return None
        if result.success:
            return result.output
        return None

    async def _async_plan(self, goal: str, context: str) -> list[AgentTask]:
        """Async plan subtasks — same as _plan but non-blocking."""
        agent_names = ", ".join(self.agents.keys())
        prompt = (
            f"Goal: {goal}\n"
            f"Available agents: {agent_names}\n"
            f"Break this goal into 1-4 subtasks. "
            f"Tasks that can run in parallel go in the same level "
            f"(depends_on is empty for independent tasks). "
            f"Tasks that depend on earlier results set depends_on.\n"
            f"Format: JSON array of "
            f"{{'id': str, 'description': str, 'agent': str, "
            f"'depends_on': list[str]}}\n"
            f"Return ONLY the JSON, no other text."
        )
        resp = await self._async_generate(prompt)

        try:
            plan = json.loads(resp)
            if not isinstance(plan, list):
                plan = [plan]
        except (json.JSONDecodeError, TypeError):
            match = re.search(r"\[.*?\]", resp, re.DOTALL)
            if match:
                try:
                    plan = json.loads(match.group())
                except json.JSONDecodeError:
                    return self._simple_plan(goal)
            else:
                return self._simple_plan(goal)

        tasks = []
        for i, item in enumerate(plan):
            agent_name = item.get("agent", "researcher")
            if agent_name not in self.agents:
                agent_name = "researcher"
            deps = item.get("depends_on") or []
            if isinstance(deps, str):
                deps = [deps]
            tasks.append(
                AgentTask(
                    id=item.get("id", str(i + 1)),
                    description=item.get("description", item.get("task", f"Step {i + 1}")),
                    assigned_agent=agent_name,
                    depends_on=[d for d in deps if d],
                )
            )
        return tasks or self._simple_plan(goal)

    async def _async_run_agent(self, task: AgentTask, goal: str, dep_context: str) -> str:
        """Async run a single agent — same as _run_agent but non-blocking."""
        agent = self.agents.get(task.assigned_agent)
        if not agent:
            return f"[No agent '{task.assigned_agent}' available]"

        prev = f"Dependency context:\n{dep_context}" if dep_context else ""
        prompt = (
            f"{agent.system_prompt}\n\n"
            f"Goal: {goal}\n"
            f"Your task: {task.description}\n"
            f"Available tools: {', '.join(agent.tools) if agent.tools else 'none'}\n"
            f"{prev}\n"
            f"Output your work below:"
        )
        result = await self._async_generate(prompt, max_tokens=300)
        result = result.strip()

        # Try executing a tool if detected in the output
        tool_result = await self._async_try_execute_tool(result, agent.tools)
        if tool_result:
            result = f"{result}\n\n[Tool output]: {tool_result}"

        return result

    async def _async_compose(self, goal: str, tasks: list[AgentTask]) -> str:
        """Async compose final output — same as _compose but non-blocking."""
        completed = [t for t in tasks if t.status == TaskStatus.COMPLETED]
        if not completed:
            return "All agents failed."

        lines = [f"# Result: {goal}", ""]
        for t in completed:
            agent = self.agents.get(t.assigned_agent)
            name = agent.name if agent else t.assigned_agent
            lines.append(f"## {name}: {t.description}")
            lines.append(t.result)
            lines.append("")

        summary_prompt = (
            f"Synthesize the following agent outputs into a cohesive response "
            f"for the user's goal: {goal}\n\n" + "\n".join(lines) + "\n\nFinal response:"
        )
        summary = await self._async_generate(summary_prompt, max_tokens=400)
        return summary.strip()


# ── Singleton ─────────────────────────────────────────────────────────

_orchestrator: MultiAgentOrchestrator | None = None


def get_orchestrator(approve: Callable[..., bool] | None = None) -> MultiAgentOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = MultiAgentOrchestrator(approve=approve)
    elif approve is not None:
        # A caller with a live human (the REPL) re-points the shared
        # orchestrator at its approver; headless callers pass nothing and
        # keep whatever policy the process installed.
        _orchestrator._approve = approve
    return _orchestrator


def reset_orchestrator() -> None:
    global _orchestrator
    _orchestrator = None

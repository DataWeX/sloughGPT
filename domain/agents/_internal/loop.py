"""Canonical agent loop — ToolSpec-driven, event-emitting, headless.

One loop to replace the four copies (domain ``Agent`` one-shot plan, shell
``AgentLoop``, ``ProviderRouter`` marker rounds, orchestrator single tool
attempt). Sync core: no I/O of its own — every external touch is a caller-
supplied callable (``infer``) or the injected :class:`ToolRegistry`. The only
``async`` is the tool seam, because ``ToolSpec.execute`` is a coroutine by
contract; consumers bridge with ``asyncio.run`` (CLI/REPL) or iterate natively
(SSE adapter).

Usage:
    async for event in AgentLoop().run(task, infer=my_infer, tools=registry):
        ...

Events: ``plan`` (once, start of run), ``tool_call``, ``approval_requested``
(before an approval-requiring call executes — the decision may still be
pending when a consumer sees it), ``tool_result``, ``final`` (terminal —
includes the truncated-on-max-iters case), ``error``
(decode/validation failures; the run still terminates with ``final``).
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from domain.agents._internal.protocol import ProtocolError, ToolCall, decode
from domain.agents._internal.tools import ToolRegistry, ToolSpec, normalize_args

InferFn = Callable[[list[dict[str, Any]], list[ToolSpec]], Awaitable[str]]
#: Approval decision — synchronous for terminal/CLI approvers, awaitable for
#: the pending-approval bridge (``approver.make_pending_approver``) whose
#: decision arrives from another request while the stream stays open.
ApproveFn = Callable[[ToolCall], bool | Awaitable[bool]]
#: Optional planner — given the task, returns an initial list of tool calls to
#: attempt before the model round (sub-goal decomposition / explicit planning,
#: the G1 seam). ``None`` = no plan, loop behaves exactly as today.
PlannerFn = Callable[[str], Awaitable[list[ToolCall] | None]]

#: param.type -> acceptable python types for the basic pre-exec check
_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


@dataclass(frozen=True)
class Event:
    kind: str  # plan | tool_call | approval_requested | tool_result | final | error
    payload: dict[str, Any] = field(default_factory=dict)


def validate_args(spec: ToolSpec, args: dict[str, Any]) -> list[str]:
    """Validate ``args`` against the spec's stored ``parameters`` contract.

    Returns a list of human-readable problems (empty = valid). Mirrors the
    HTTP-route validation that ``create_router`` derives from the same
    descriptor — but at the loop seam, where it was missing.
    """
    problems: list[str] = []
    declared = {p.name: p for p in spec.parameters}
    for p in spec.parameters:
        if p.required and p.name not in args:
            problems.append(f"missing required parameter '{p.name}'")
    for key, value in args.items():
        p = declared.get(key)
        if p is None:
            problems.append(f"unknown parameter '{key}'")
            continue
        expected = _TYPE_MAP.get(p.type)
        if expected and not isinstance(value, expected):
            problems.append(f"parameter '{key}' must be {p.type}")
    return problems


class AgentLoop:
    """Drive a model + tool registry to a final answer, yielding events."""

    def __init__(self, max_iters: int = 10) -> None:
        if max_iters < 1:
            raise ValueError("max_iters must be >= 1")
        self.max_iters = max_iters

    async def run(
        self,
        task: str,
        infer: InferFn,
        tools: ToolRegistry,
        *,
        system_prompt: str | None = None,
        approve: ApproveFn | None = None,
        messages: list[dict[str, Any]] | None = None,
        planner: PlannerFn | None = None,
    ) -> AsyncIterator[Event]:
        """Drive the loop. ``task`` names the run (plan event); pass ``messages``
        to seed full conversation history (the chat turn path) — omitted, the
        loop builds the classic [system?] + [user task] pair. ``planner`` is an
        optional G1 seam: it yields an initial plan of tool calls executed
        before the first model round (sub-goal decomposition); ``None`` = the
        loop behaves exactly as today."""
        specs = [tools.get(t["name"]) for t in tools.list_tools()]
        specs = [s for s in specs if s is not None]
        if messages is not None:
            messages = [dict(m) for m in messages]
        else:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": task})
        yield Event(
            "plan", {"task": task, "tools": [s.name for s in specs], "max_iters": self.max_iters}
        )

        # G1 planning seam: run the planner's initial plan (sub-goals) before
        # the model round. Results append to messages so the model sees them.
        tool_names = {s.name for s in specs}
        if planner is not None:
            plan_calls = await planner(task) or []
            for call in plan_calls:
                if call.name not in tool_names:
                    yield Event(
                        "error",
                        {
                            "stage": "plan",
                            "message": f"planner returned unknown tool '{call.name}'",
                        },
                    )
                    continue
                yield Event("tool_call", {"name": call.name, "args": call.args, "iteration": 0})
                holder: dict[str, Any] = {}
                async for ev in self._forward_call(call, tools, approve, 0, holder):
                    yield ev
                result_text = holder["result"]
                yield Event(
                    "tool_result",
                    {
                        "name": call.name,
                        "output": result_text["output"],
                        "error": result_text["error"],
                        "success": result_text["error"] is None,
                        "iteration": 0,
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "content": result_text["output"] or result_text["error"] or "",
                    }
                )

        last_text = ""
        for iteration in range(1, self.max_iters + 1):
            text = await infer(messages, specs)
            last_text = text
            try:
                calls, residual = decode(text, tool_names=tool_names)
            except ProtocolError as e:
                yield Event("error", {"stage": "decode", "iteration": iteration, "message": str(e)})
                yield Event("final", {"text": text, "iteration": iteration, "truncated": False})
                return

            if not calls:
                yield Event(
                    "final", {"text": residual or text, "iteration": iteration, "truncated": False}
                )
                return

            messages.append({"role": "assistant", "content": text})
            for call in calls:
                yield Event(
                    "tool_call", {"name": call.name, "args": call.args, "iteration": iteration}
                )
                holder = {}
                async for ev in self._forward_call(call, tools, approve, iteration, holder):
                    yield ev
                result_text = holder["result"]
                yield Event(
                    "tool_result",
                    {
                        "name": call.name,
                        "output": result_text["output"],
                        "error": result_text["error"],
                        "success": result_text["error"] is None,
                        "iteration": iteration,
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "content": result_text["output"] or result_text["error"] or "",
                    }
                )

        yield Event("final", {"text": last_text, "iteration": self.max_iters, "truncated": True})

    async def _forward_call(
        self,
        call: ToolCall,
        tools: ToolRegistry,
        approve: ApproveFn | None,
        iteration: int,
        holder: dict[str, Any],
    ) -> AsyncIterator[Event]:
        """Stream ``_run_call``'s events live — an approval frame must reach
        the consumer while the decision is still pending, so the result
        rides back in ``holder`` (an async generator cannot return it)."""
        async for ev in self._run_call(call, tools, approve, iteration, holder):
            yield ev

    async def _run_call(
        self,
        call: ToolCall,
        tools: ToolRegistry,
        approve: ApproveFn | None,
        iteration: int,
        holder: dict[str, Any],
    ) -> AsyncIterator[None]:
        spec = tools.get(call.name)
        if spec is None:
            holder["result"] = {"output": "", "error": f"Unknown tool: {call.name}"}
            return
        # normalize BEFORE validate — the same repaired args reach both
        # validate_args and the execute seam (never validated against one
        # shape and executed with another).
        args = normalize_args(spec, call.args)
        problems = validate_args(spec, args)
        if problems:
            holder["result"] = {
                "output": "",
                "error": f"invalid args for '{call.name}': {'; '.join(problems)}",
            }
            return
        if spec.requires_approval:
            if approve is None:
                holder["result"] = {
                    "output": "",
                    "error": f"tool '{call.name}' requires approval (no approver supplied)",
                }
                return
            # Frame first, decision second: a pending (async) approver is
            # still awaiting the human when the consumer sees this event.
            # Auto-granting approvers decide immediately after — same frame,
            # no waiting state for the consumer to clear up.
            yield Event(
                "approval_requested",
                {"name": call.name, "args": args, "iteration": iteration},
            )
            decision = approve(call)
            if inspect.isawaitable(decision):
                decision = await decision
            if not decision:
                holder["result"] = {
                    "output": "",
                    "error": f"approval denied for tool '{call.name}'",
                }
                return
        # approver passed through: loop already gated on it above — the
        # seam gate in ToolRegistry.execute sees a declared approver and
        # lets the run through; callers without one are refused there.
        result = await tools.execute(call.name, args, approve=approve)
        holder["result"] = {"output": result.output, "error": result.error}

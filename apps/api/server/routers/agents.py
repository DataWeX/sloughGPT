"""
Agents Router - Full CRUD for AI agent definitions with execution and orchestration.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from infrastructure.auth import require_auth_if_enabled
from pydantic import BaseModel, Field
from schemas.common import (
    classify_and_raise,
    endpoint,
    raise_error,
    safe_audit_log,
    success_response,
)

from domain.infrastructure.sse_envelope import sse_complete, sse_error, sse_event

logger = logging.getLogger("slo.routers.agents")


class AgentOut(BaseModel):
    id: str
    name: str
    description: str
    instructions: str = ""
    tools: list[str] = []
    avatar: str = ""
    voice: str = ""


class AgentCreate(BaseModel):
    id: str = ""
    name: str = Field(..., min_length=1)
    description: str = ""
    instructions: str = ""
    tools: list[str] = []
    avatar: str = ""
    voice: str = Field(default="", max_length=100)


class AgentUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    instructions: str | None = Field(default=None, max_length=50000)
    tools: list[str] | None = None
    avatar: str | None = Field(default=None, max_length=500)
    voice: str | None = Field(default=None, max_length=100)


class ExecuteRequest(BaseModel):
    request: str = Field(..., min_length=1)
    session_id: str = ""
    user_id: str = "default"


class OrchestrateRequest(BaseModel):
    goal: str = Field(..., min_length=1, description="The goal for multi-agent orchestration")
    context: str = Field(default="", description="Additional context for the orchestrator")
    agent_ids: list[str] = Field(
        default_factory=list, description="Specific agent IDs to use (empty = all agents)"
    )
    auto_approve_tools: list[str] | None = Field(
        default=None,
        description=(
            "Approval-requiring tools to auto-approve server-side. "
            "Omitted = read-only set (web_search); [] = approve none "
            "(run_code is never in the default set)."
        ),
    )
    interactive_approval: bool = Field(
        default=False,
        description=(
            "Park non-auto approval decisions as pending (APPROVAL_REQUESTED "
            "frame) for the client to settle via POST /agents/orchestrate/approve "
            "while the stream stays open. Decisions serialize: concurrent level "
            "tasks queue for one decision at a time. Omitted = server-side auto policy."
        ),
    )
    approval_timeout_s: float = Field(
        default=120.0,
        ge=5,
        le=300,
        description="Fail-closed deny when no interactive decision arrives in time.",
    )
    run_id: str | None = Field(
        default=None,
        description=(
            "Correlation id for approval resolution; server-generated when "
            "omitted and echoed as approval_run_id in the plan frames."
        ),
    )


class LoopRunRequest(BaseModel):
    task: str = Field(..., min_length=1, description="The task for the agent loop to drive")
    system_prompt: str = Field(default="", description="Optional system prompt override")
    max_iters: int = Field(default=10, ge=1, le=50, description="Max tool-call iterations")
    tools: list[str] = Field(
        default_factory=list, description="Tool names to expose (empty = all defaults)"
    )
    auto_approve_tools: list[str] | None = Field(
        default=None,
        description=(
            "Approval-requiring tools to auto-approve server-side. "
            "Omitted = read-only set (web_search); [] = approve none "
            "(run_code is never in the default set)."
        ),
    )
    interactive_approval: bool = Field(
        default=False,
        description=(
            "Park non-auto approval decisions as pending (approval_requested "
            "frame) for the client to settle via POST /agents/loop/approve "
            "while the stream stays open. Omitted = server-side auto policy."
        ),
    )
    approval_timeout_s: float = Field(
        default=120.0,
        ge=5,
        le=300,
        description="Fail-closed deny when no interactive decision arrives in time.",
    )
    run_id: str | None = Field(
        default=None,
        description=(
            "Correlation id for approval resolution; server-generated when "
            "omitted and echoed in the plan frame either way."
        ),
    )


class LoopApproveRequest(BaseModel):
    run_id: str = Field(..., min_length=1, description="Run whose pending approval to settle")
    approved: bool = Field(..., description="True grants the parked tool call; False denies it")


class AgentsRouter:
    """Router for AI agent CRUD, execution and orchestration."""

    def __init__(self):
        self.router = APIRouter(prefix="/agents", tags=["agents"])
        from domain.agents import PendingApprovals

        # Parked interactive-approval decisions for in-flight /loop and
        # /orchestrate runs, settled by POST /loop/approve and
        # POST /orchestrate/approve (see the resolve handlers below).
        self._pending_approvals = PendingApprovals()
        self._register_routes()

    def _register_routes(self):
        self.router.add_api_route("", self.list_agents, methods=["GET"])
        self.router.add_api_route("", self.create_agent, methods=["POST"], status_code=201)
        self.router.add_api_route("/runs", self.list_runs, methods=["GET"])
        self.router.add_api_route("/runs/{run_id}", self.get_run, methods=["GET"])
        self.router.add_api_route("/{agent_id}", self.get_agent, methods=["GET"])
        self.router.add_api_route("/{agent_id}", self.update_agent, methods=["PUT"])
        self.router.add_api_route("/{agent_id}", self.delete_agent, methods=["DELETE"])
        self.router.add_api_route("/{agent_id}/execute", self.execute_agent, methods=["POST"])
        self.router.add_api_route(
            "/{agent_id}/execute/stream",
            self.execute_agent_stream,
            methods=["POST"],
            response_model=None,
        )
        self.router.add_api_route(
            "/orchestrate", self.orchestrate_agents, methods=["POST"], response_model=None
        )
        self.router.add_api_route("/loop", self.run_loop, methods=["POST"], response_model=None)
        self.router.add_api_route("/loop/approve", self.resolve_loop_approval, methods=["POST"])
        self.router.add_api_route(
            "/orchestrate/approve", self.resolve_orchestrate_approval, methods=["POST"]
        )

    def _get_system(self):
        """Get the agent system singleton."""
        from domain.agents import get_agent_system

        return get_agent_system()

    @endpoint("agents.list_agents")
    async def list_agents(self, limit: int | None = None) -> dict:
        """List agents stored in the agent system.

        Optional ``limit`` (1..1000) bounds the payload — the live store has
        accumulated hundreds of entries and the full dump is a production
        hazard. Omitted = full list (backward compatible).
        """
        system = self._get_system()
        agents = await asyncio.to_thread(system.list)
        if limit is not None:
            clamped = max(1, min(int(limit), 1000))
            agents = agents[:clamped]
        return success_response(data=[AgentOut(**a).model_dump() for a in agents])

    @endpoint("agents.create_agent")
    async def create_agent(
        self, req: AgentCreate, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """Create a new agent with the given name, description, tools, and instructions.

            Args:
                req: AgentCreate with name (required), description, instructions,
                    tools list, and avatar. If id is empty, a slug is derived from
                    the name.

            Returns:
                AgentOut with the created agent's data.

            Side effects:
                Persists the agent to the agent system store.
                Logs an audit entry for agent creation.
                Raises 409 if an agent with the same ID already exists.
            """
            agent_id = req.id or req.name.lower().replace(" ", "-").replace("_", "-")[:32]
            system = self._get_system()
            existing = await asyncio.to_thread(system.get, agent_id)
            if existing:
                raise_error("Agent ID already exists", "E_INFRA_BUSY", status_code=409)
            result = await asyncio.to_thread(
                system.create,
                agent_id=agent_id,
                name=req.name,
                description=req.description,
                instructions=req.instructions,
                tools=req.tools,
                avatar=req.avatar,
                voice=req.voice,
            )
            safe_audit_log(
                "agent.create", resource=agent_id, detail=req.name, tools=list(req.tools or [])
            )
            return success_response(data=AgentOut(**result).model_dump())

        except Exception as e:
            classify_and_raise(e, source="agents.create_agent")

    @endpoint("agents.get_agent")
    async def get_agent(self, agent_id: str) -> dict:
        """Get a specific agent by ID."""
        result = self._get_system().get(agent_id)
        if result is None:
            raise_error("Agent not found", "E_NOT_FOUND", status_code=404)
        return success_response(data=AgentOut(**result).model_dump())

    @endpoint("agents.update_agent")
    async def update_agent(
        self, agent_id: str, req: AgentUpdate, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """Update an existing agent by ID with partial field changes."""
        try:
            system = self._get_system()
            result = await asyncio.to_thread(
                system.update,
                agent_id=agent_id,
                name=req.name,
                description=req.description,
                instructions=req.instructions,
                tools=req.tools,
                avatar=req.avatar,
                voice=req.voice,
            )
            if result is None:
                raise_error("Agent not found", "E_NOT_FOUND", status_code=404)
            safe_audit_log("agent.update", resource=agent_id)
            return success_response(data=AgentOut(**result).model_dump())
        except Exception as e:
            classify_and_raise(e, source="agents.update")

    @endpoint("agents.delete_agent")
    async def delete_agent(
        self, agent_id: str, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """Delete an agent by its unique identifier."""
        try:
            if not await asyncio.to_thread(self._get_system().delete, agent_id):
                raise_error("Agent not found", "E_NOT_FOUND", status_code=404)
            safe_audit_log("agent.delete", resource=agent_id)
            return success_response(data={"status": "deleted"})
        except Exception as e:
            classify_and_raise(e, source="agents.delete")

    @endpoint("agents.execute_agent")
    async def execute_agent(
        self, agent_id: str, req: ExecuteRequest, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """Execute an agent on a user request."""
        try:
            result = await self._get_system().execute(
                agent_id=agent_id,
                request=req.request,
                session_id=req.session_id,
                user_id=req.user_id,
            )
            if "error" in result:
                raise_error(result["error"], "E_NOT_FOUND", status_code=404)
            safe_audit_log(
                "agent.execute",
                resource=agent_id,
                user_id=req.user_id or "",
                session_id=req.session_id or "",
            )
            return result
        except Exception as e:
            classify_and_raise(e, source="agents.execute")

    @endpoint("agents.execute_agent_stream")
    async def execute_agent_stream(
        self,
        agent_id: str,
        req: ExecuteRequest,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> AsyncGenerator[str, None]:
        """Stream one agent run over SSE: run_start → tool steps → final → run_end.

        Same loop as ``execute_agent`` (dict), projected as events — the
        contract descriptor names it, the SSE framing matches orchestrate.
        """
        system = self._get_system()
        safe_audit_log(
            "agent.execute.stream",
            resource=agent_id,
            user_id=req.user_id or "",
            session_id=req.session_id or "",
        )
        phases = {
            "run_start": ("START", "working"),
            "tool_start": ("TOOL_CALL", "working"),
            "tool_result": ("TOOL_RESULT", "working"),
            "final": ("FINAL", "working"),
            "run_end": ("COMPLETE", "complete"),
            "error": ("ERROR", "error"),
        }

        async def event_stream() -> AsyncGenerator[str, None]:
            try:
                async for ev in system.execute_stream(
                    agent_id=agent_id,
                    request=req.request,
                    session_id=req.session_id,
                    user_id=req.user_id,
                ):
                    if await request.is_disconnected():
                        return
                    kind = str(ev.get("event", "step"))
                    phase, status = phases.get(kind, (kind.upper(), "working"))
                    if kind == "error":
                        yield sse_error("agent", phase, str(ev.get("error", "unknown")))
                        return
                    yield sse_event(stream="agent", phase=phase, status=status, data=ev)
                yield sse_complete(stream="agent", data={"agent_id": agent_id})
            except Exception as e:
                logger.warning("Agent stream failed: %s", e, extra={"tag": "AGENT"})
                yield sse_error("agent", "ERROR", str(e))

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # ── Orchestration ─────────────────────────────────────────────────────

    @endpoint("agents.orchestrate_agents")
    async def orchestrate_agents(
        self,
        req: OrchestrateRequest,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> AsyncGenerator[str, None]:
        try:
            """Orchestrate multiple agents on a goal with SSE streaming.

            Streams plan → per-level task execution → composition → complete.
            Uses async HTTP for non-blocking inference calls.
            """
            from domain.agents import (
                MultiAgentOrchestrator,
                get_agent_run_store,
                make_approver,
                make_pending_approver,
            )

            store = get_agent_run_store()

            async def event_stream() -> AsyncGenerator[str, None]:
                """event_stream."""
                run_id = None
                try:
                    # Approval policy at the same canonical seam as /loop.
                    # Default: server-side auto mode, request-scoped allowlist
                    # (read-only default; decisions audit-logged downstream).
                    # Interactive: non-auto tools park as pending decisions —
                    # the orchestrator emits approval_requested (drained onto
                    # this stream below) and awaits, serialized one decision
                    # at a time, while the stream stays open; the client
                    # settles via POST /orchestrate/approve. A FRESH
                    # orchestrator per run carries the sink/approver state.
                    approval_run_id = req.run_id or uuid.uuid4().hex
                    if req.interactive_approval:
                        approve = make_pending_approver(
                            self._pending_approvals,
                            approval_run_id,
                            timeout_s=req.approval_timeout_s,
                            auto_tools=req.auto_approve_tools,
                            serialize=True,
                        )
                    else:
                        approve = make_approver(mode="auto", auto_tools=req.auto_approve_tools)
                    # Sync sink (the async gate calls it in-loop): approval
                    # events queue here and are yielded as APPROVAL_REQUESTED
                    # frames while the level's tasks keep running.
                    approval_events: asyncio.Queue = asyncio.Queue()

                    def _approval_frame(approval_ev: dict) -> str:
                        return sse_event(
                            stream="agent-orchestrate",
                            phase="APPROVAL_REQUESTED",
                            status="working",
                            data={
                                "name": approval_ev.get("name"),
                                "args": approval_ev.get("args"),
                                "run_id": approval_run_id,
                            },
                            message=f"Approval requested: {approval_ev.get('name')}",
                        )

                    orch = MultiAgentOrchestrator(
                        approve=approve, on_event=approval_events.put_nowait
                    )
                    # Filter agents if specific IDs provided
                    if req.agent_ids:
                        filtered = {
                            k: v
                            for k, v in orch.agents.items()
                            if k in req.agent_ids or v.name in req.agent_ids
                        }
                        if filtered:
                            orch = MultiAgentOrchestrator(
                                agents=filtered,
                                approve=approve,
                                on_event=approval_events.put_nowait,
                            )
                    run_id = store.start(req.goal, req.context or "")
                    safe_audit_log("agent.orchestrate", resource=run_id, detail=req.goal[:200])
                    yield sse_event(
                        stream="agent-orchestrate",
                        phase="PLAN",
                        status="working",
                        data={
                            "goal": req.goal,
                            "run_id": run_id,
                            "approval_run_id": approval_run_id,
                        },
                        message="Planning orchestration...",
                    )

                    if await request.is_disconnected():
                        return

                    # Plan
                    tasks = await orch._async_plan(req.goal, req.context or "")
                    if not tasks:
                        store.fail(run_id, "Could not plan this goal")
                        yield sse_event(
                            stream="agent-orchestrate",
                            phase="PLAN",
                            status="error",
                            data={"error": "Could not plan this goal"},
                            message="Planning failed",
                        )
                        return

                    task_dicts = [t.to_dict() for t in tasks]
                    store.set_tasks(run_id, task_dicts)
                    yield sse_event(
                        stream="agent-orchestrate",
                        phase="PLAN",
                        status="success",
                        data={
                            "tasks": task_dicts,
                            "task_count": len(tasks),
                            "run_id": run_id,
                            "approval_run_id": approval_run_id,
                        },
                        message=f"Planned {len(tasks)} subtasks",
                    )

                    if await request.is_disconnected():
                        return

                    # Execute level by level via async orchestrator
                    task_map = {t.id: t for t in tasks}
                    levels = orch._compute_levels(tasks)
                    results_ctx: dict = {}

                    yield sse_event(
                        stream="agent-orchestrate",
                        phase="EXECUTE",
                        status="working",
                        data={"levels": len(levels)},
                        message="Starting execution",
                    )

                    for level_idx, task_ids in enumerate(levels):
                        if await request.is_disconnected():
                            return

                        yield sse_event(
                            stream="agent-orchestrate",
                            phase="EXECUTE",
                            status="working",
                            data={"level": level_idx, "tasks": task_ids},
                            message=f"Executing level {level_idx + 1}/{len(levels)} ({len(task_ids)} tasks)",
                        )

                        async def run_and_yield(tid: str) -> dict:
                            """run_and_yield."""
                            task = task_map[tid]
                            task.status = "live"
                            dep_context = orch._build_dep_context(task, task_map, results_ctx)
                            try:
                                result = await orch._async_run_agent(task, req.goal, dep_context)
                                task.result = result
                                task.status = "completed"
                                results_ctx[task.id] = result
                                store.set_tasks(run_id, [t.to_dict() for t in tasks])
                                return sse_event(
                                    stream="agent-orchestrate",
                                    phase="EXECUTE",
                                    status="success",
                                    data={
                                        "task_id": task.id,
                                        "agent": task.assigned_agent,
                                        "description": task.description,
                                        "result_preview": result[:200],
                                    },
                                    message=f"Completed: {task.description}",
                                )
                            except Exception as e:
                                error = str(e)
                                task.error = error
                                task.status = "failed"
                                results_ctx[task.id] = f"[error: {error}]"
                                store.set_tasks(run_id, [t.to_dict() for t in tasks])
                                return sse_event(
                                    stream="agent-orchestrate",
                                    phase="EXECUTE",
                                    status="error",
                                    data={
                                        "task_id": task.id,
                                        "agent": task.assigned_agent,
                                        "description": task.description,
                                        "error": error,
                                    },
                                    message=f"Failed: {task.description}",
                                )

                        # Run the level concurrently while draining approval
                        # events onto the stream: an interactive decision
                        # parks its task, and the APPROVAL_REQUESTED frame
                        # must reach the client NOW for it to settle.
                        async def _run_level() -> list:
                            return await asyncio.gather(
                                *[run_and_yield(tid) for tid in task_ids],
                                return_exceptions=True,
                            )

                        gather_task = asyncio.create_task(_run_level())
                        while not gather_task.done():
                            try:
                                approval_ev = await asyncio.wait_for(
                                    approval_events.get(), timeout=0.1
                                )
                            except TimeoutError:
                                if await request.is_disconnected():
                                    gather_task.cancel()
                                    return
                                continue
                            yield _approval_frame(approval_ev)
                        events = gather_task.result()
                        while not approval_events.empty():
                            yield _approval_frame(approval_events.get_nowait())
                        for ev in events:
                            if isinstance(ev, str):
                                yield ev
                            elif isinstance(ev, Exception):
                                logger.warning("Task exception: %s", ev, extra={"tag": "MODEL"})

                        if await request.is_disconnected():
                            return

                    # Compose
                    yield sse_event(
                        stream="agent-orchestrate",
                        phase="COMPOSE",
                        status="working",
                        message="Composing final response...",
                    )

                    final = await orch._async_compose(req.goal, tasks)

                    store.complete(
                        run_id,
                        response=final,
                        tasks=[t.to_dict() for t in tasks],
                    )

                    yield sse_complete(
                        stream="agent-orchestrate",
                        phase="COMPLETE",
                        data={
                            "response": final,
                            "tasks": [t.to_dict() for t in tasks],
                            "completed": sum(1 for t in tasks if t.status == "completed"),
                            "failed": sum(1 for t in tasks if t.status == "failed"),
                            "run_id": run_id,
                        },
                        message="Orchestration complete",
                    )

                except Exception as e:
                    logger.exception("Orchestration error", extra={"tag": "MODEL"})
                    if run_id:
                        store.fail(run_id, str(e))
                    yield sse_error(
                        stream="agent-orchestrate",
                        phase="ERROR",
                        error=str(e),
                        code="E_INFRA_GENERATION",
                        http_status=500,
                    )

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # ── Run history ─────────────────────────────────────────────────────

        except Exception as e:
            classify_and_raise(e, source="agents.orchestrate_agents")

    @endpoint("agents.run_loop")
    async def run_loop(
        self,
        req: LoopRunRequest,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> StreamingResponse:
        """Drive the canonical AgentLoop over the live provider, streamed as SSE.

        Streams ``plan`` → ``tool_call``/``tool_result`` pairs → ``final``
        (or ``error``) as ``agent-loop`` frames. The model is the registered
        provider (autoloaded Qwen/SmolLM/SloNet) wrapped by
        ``make_provider_infer`` — the same loop the CLI/REPL drive, no
        parallel implementation.
        """
        from domain.agents import (
            NO_PROVIDER_MSG,
            AgentLoop,
            get_tool_registry,
            make_approver,
            make_pending_approver,
            make_provider_infer,
            resolve_provider,
        )

        async def event_stream() -> AsyncGenerator[str, None]:
            """event_stream."""
            try:
                if resolve_provider() is None:
                    yield sse_error(
                        stream="agent-loop",
                        phase="ERROR",
                        error=NO_PROVIDER_MSG,
                        code="E_MODEL_NOT_READY",
                        http_status=503,
                    )
                    return

                registry = get_tool_registry()
                if req.tools:
                    try:
                        registry = registry.subset(req.tools)
                    except ValueError as e:
                        yield sse_error(
                            stream="agent-loop",
                            phase="ERROR",
                            error=str(e),
                            code="E_INVALID_REQUEST",
                            http_status=400,
                        )
                        return

                infer = make_provider_infer(resolve_provider())
                loop = AgentLoop(max_iters=req.max_iters)
                safe_audit_log("agent.loop", detail=req.task[:200])

                # Approval policy at the canonical seam. Default: server-side
                # auto mode, request-scoped allowlist (read-only default;
                # decisions audit-logged downstream). Interactive: non-auto
                # tools park as pending decisions — the loop emits
                # approval_requested and awaits while this stream stays
                # open; the client settles via POST /loop/approve.
                run_id = req.run_id or uuid.uuid4().hex
                if req.interactive_approval:
                    approve = make_pending_approver(
                        self._pending_approvals,
                        run_id,
                        timeout_s=req.approval_timeout_s,
                        auto_tools=req.auto_approve_tools,
                    )
                else:
                    approve = make_approver(mode="auto", auto_tools=req.auto_approve_tools)
                async for ev in loop.run(
                    req.task,
                    infer=infer,
                    tools=registry,
                    system_prompt=req.system_prompt or None,
                    approve=approve,
                ):
                    if await request.is_disconnected():
                        return
                    if ev.kind == "final":
                        yield sse_complete(
                            stream="agent-loop",
                            phase="FINAL",
                            data=ev.payload,
                            message="Loop complete",
                        )
                    elif ev.kind == "error":
                        yield sse_event(
                            stream="agent-loop",
                            phase="ERROR",
                            status="error",
                            data=ev.payload,
                            message=ev.payload.get("message", "loop error"),
                        )
                    else:
                        name = ev.payload.get("name")
                        data = ev.payload
                        if ev.kind == "plan":
                            # Surface the run id up front so the client can
                            # settle parked approvals against this run.
                            data = {**data, "run_id": run_id}
                        yield sse_event(
                            stream="agent-loop",
                            phase=ev.kind.upper(),
                            status="working",
                            data=data,
                            message=f"{ev.kind}: {name}" if name else ev.kind,
                        )
            except Exception as e:
                logger.exception("Agent loop error", extra={"tag": "MODEL"})
                yield sse_error(
                    stream="agent-loop",
                    phase="ERROR",
                    error=str(e),
                    code="E_INFRA_GENERATION",
                    http_status=500,
                )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @endpoint("agents.resolve_loop_approval")
    async def resolve_loop_approval(
        self,
        req: LoopApproveRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Settle one parked interactive-approval decision for a loop run.

        ``resolved`` is False when no decision is pending for the run (it
        already timed out, was settled, or never existed) — the stream's
        fail-closed timeout remains the authority on the outcome then.
        """
        resolved = self._pending_approvals.resolve(req.run_id, req.approved)
        return success_response(
            data={"run_id": req.run_id, "approved": req.approved, "resolved": resolved}
        )

    @endpoint("agents.resolve_orchestrate_approval")
    async def resolve_orchestrate_approval(
        self,
        req: LoopApproveRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Settle one parked interactive-approval decision for an orchestrate run.

        Same store and contract as ``/loop/approve`` (one pending decision
        at a time per run — the orchestrator serializes). ``resolved`` is
        False when no decision is pending for the run (it already timed
        out, was settled, or never existed) — the stream's fail-closed
        timeout remains the authority on the outcome then.
        """
        resolved = self._pending_approvals.resolve(req.run_id, req.approved)
        return success_response(
            data={"run_id": req.run_id, "approved": req.approved, "resolved": resolved}
        )

    @endpoint("agents.list_runs")
    async def list_runs(self, limit: int = 20) -> dict:
        """List orchestration run history, newest first."""
        from domain.agents import get_agent_run_store

        runs = await asyncio.to_thread(
            get_agent_run_store().list_runs, limit=max(1, min(int(limit), 200))
        )
        return success_response(data={"runs": runs, "count": len(runs)})

    @endpoint("agents.get_run")
    async def get_run(self, run_id: str) -> dict:
        """Return a single orchestration run record."""
        from domain.agents import get_agent_run_store

        record = await asyncio.to_thread(get_agent_run_store().get, run_id)
        if record is None:
            raise_error("Run not found", "E_NOT_FOUND", status_code=404)
        return success_response(data=record)


router = AgentsRouter().router

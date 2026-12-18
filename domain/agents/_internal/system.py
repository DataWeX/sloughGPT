"""
Agent System - CRUD management for agent definitions.
"""

from __future__ import annotations

import asyncio
import builtins
import logging
import os
from typing import Any

from domain.agents._internal.agents import Agent, AgentConfig, ToolCapability, get_agent
from domain.agents._internal.specs import (
    AGENTS, match_intent, INTENTS, AgentEvent,
)
from domain.infrastructure._internal.repository import FileRepository, JsonSerializer
from domain.shared import find_repo_root

logger = logging.getLogger("slo.agents")

AGENTS_DIR = os.path.join(find_repo_root(__file__), "data", "agents")

_agent_repo = FileRepository[dict](
    directory=AGENTS_DIR,
    serializer=JsonSerializer(dict),
    key_suffix=".txt",
    text_mode=True,
)
_agent_repo.enable_cache(ttl_seconds=5.0)

_API_BASE = "http://localhost:8000"


DEFAULT_AGENTS: dict[str, dict[str, Any]] = {
    aid: {
        "name": spec.name,
        "description": spec.description,
        "instructions": spec.instructions,
        "tools": spec.tools,
        "avatar": spec.avatar,
        "inference_tier": spec.inference_tier,
    }
    for aid, spec in AGENTS.items()
}


def _default_inference_fn(prompt: str, max_tokens: int = 200) -> dict[str, Any]:
    """Default inference function calling the local API."""
    try:
        import requests

        r = requests.post(
            f"{_API_BASE}/inference/generate",
            json={
                "prompt": prompt,
                "max_new_tokens": max_tokens,
                "temperature": 0.7,
            },
            # Planning/synthesis prompts run on a contended box; 30s was
            # starving real runs (live demo hit it under load).
            timeout=60,
        )
        if r.status_code == 200:
            return r.json()
        return {"error": f"HTTP {r.status_code}"}
    except Exception as e:
        return {"error": str(e)}


def _fast_tier_fn(base_fn: Any) -> Any:
    """Wrap an inference fn with a cache-first fast path.

    A repeated prompt is served from the shared :class:`ResponseCache`
    without calling the model at all; a miss calls through and stores the
    answer. Keys are built the same way the rest of the cache builds them,
    so a model generation bump invalidates these entries too.
    """
    from domain.inference._internal.response_cache import ResponseCache, get_response_cache

    cache = get_response_cache()

    def fast_inference(prompt: str, max_tokens: int = 200) -> dict[str, Any]:
        key = ResponseCache.build_key(
            [{"role": "user", "content": str(prompt)}],
            model="agent-fast-tier",
            temperature=0.0,
            max_tokens=int(max_tokens),
            system_prompt="",
        )
        hit = cache.get(key)
        if hit is not None:
            return {"text": hit, "cached": True}
        response = base_fn(prompt, max_tokens)
        if isinstance(response, dict):
            text = str(response.get("text", "") or "")
            if text:
                cache.put(key, text, model="agent-fast-tier", prompt_for_semantic=str(prompt))
        return response

    return fast_inference


class AgentSystem:
    """
    Manages agent definitions with file-based persistence.
    """

    def __init__(self):
        self._agent = get_agent()
        self._agent.set_inference_fn(_default_inference_fn)
        self._load_defaults()

    def _load_defaults(self):
        """Seed the repo with the built-in default agents.

        Formalization (card 20261204_001052): code ``DEFAULT_AGENTS`` is the
        source of truth for the built-in set. A stored copy that drifted from
        code (e.g. a tool that was never a real capability, like the old
        ``terminal`` on coder) is reconciled here so an agent definition never
        silently ships fewer tools than it declares. User edits to *valid*
        tools and other fields are preserved — only truly invalid tool names
        are pruned (not in ToolCapability AND not in ToolRegistry).
        """
        from domain.agents._internal.agents import ToolCapability
        from domain.agents._internal.tools import get_tool_registry

        known_caps = {c.value for c in ToolCapability}
        registry = get_tool_registry()
        known_registry = {t["name"] for t in registry.list_tools()}
        known = known_caps | known_registry  # Both tier a and tier b tools are valid

        for aid, data in DEFAULT_AGENTS.items():
            stored = _agent_repo.get(aid)
            if stored is None:
                _agent_repo.save(aid, data)
                continue
            declared = stored.get("tools", [])
            bad = [t for t in declared if t not in known]
            if bad:
                cleaned = dict(stored)
                cleaned["tools"] = [t for t in declared if t in known]
                logger.warning(
                    "Reconciled built-in agent %s: dropped unknown tools %s",
                    aid,
                    ", ".join(bad),
                    extra={"tag": "AGENT"},
                )
                _agent_repo.save(aid, cleaned)

    def _save(self, agent_id: str, data: dict):
        _agent_repo.save(agent_id, data)

    def _load(self, agent_id: str) -> dict | None:
        return _agent_repo.get(agent_id)

    def list(self) -> builtins.list[dict]:
        agents = []
        for sid in _agent_repo.keys():
            data = _agent_repo.get(sid)
            if data:
                agents.append({"id": sid, **data})
        return agents

    def get(self, agent_id: str) -> dict | None:
        data = _agent_repo.get(agent_id)
        if data is None:
            return None
        return {"id": agent_id, **data}

    def get_instructions(self, agent_id: str) -> str:
        """Get the system instructions for an agent (for chat injection)."""
        data = _agent_repo.get(agent_id)
        if data is None:
            return ""
        return data.get("instructions", "")

    def create(
        self,
        agent_id: str,
        name: str,
        description: str,
        instructions: str = "",
        tools: builtins.list[str] | None = None,
        avatar: str = "",
        inference_tier: str = "main",
        voice: str = "",
    ) -> dict:
        data = {
            "name": name,
            "description": description,
            "instructions": instructions or f"You are a {name} assistant.",
            "tools": tools or ["memory"],
            "avatar": avatar or name[0] if name else "A",
            "inference_tier": inference_tier if inference_tier in ("fast", "main") else "main",
            "voice": voice,
        }
        _agent_repo.save(agent_id, data)
        logger.info("Created agent: %s", agent_id, extra={"tag": "MODEL"})
        return {"id": agent_id, **data}

    def update(self, agent_id: str, **kwargs) -> dict | None:
        data = _agent_repo.get(agent_id)
        if data is None:
            return None
        for key, value in kwargs.items():
            if value is not None and key in (
                "name",
                "description",
                "instructions",
                "tools",
                "avatar",
                "inference_tier",
                "voice",
            ):
                if key == "inference_tier" and value not in ("fast", "main"):
                    continue
                data[key] = value
        _agent_repo.save(agent_id, data)
        logger.info("Updated agent: %s", agent_id, extra={"tag": "MODEL"})
        return {"id": agent_id, **data}

    def delete(self, agent_id: str) -> bool:
        return _agent_repo.delete(agent_id)

    def _fresh_agent(self, agent_id: str) -> Agent | None:
        """Build a per-call Agent from stored config (thread-safe, no shared state)."""
        agent_data = self.get(agent_id)
        if agent_data is None:
            return None
        tool_names = agent_data.get("tools", [])
        known = {c.value for c in ToolCapability}
        tools = [ToolCapability(t) for t in tool_names if t in known]
        # A dropped name used to vanish without a trace (default agents carry
        # "memory"/"terminal", which are not capabilities yet) — say so once
        # per construction instead of silently shrinking the agent's powers.
        dropped = [t for t in tool_names if t not in known]
        if dropped:
            logger.warning(
                "Agent %s declares unknown tools (dropped): %s",
                agent_id,
                ", ".join(dropped),
                extra={"tag": "AGENT"},
            )
        tier = agent_data.get("inference_tier", "main")
        if tier not in ("fast", "main"):
            tier = "main"
        config = AgentConfig(
            tools=tools,
            instructions=agent_data.get("instructions", ""),
            inference_tier=tier,
            voice=agent_data.get("voice", ""),
        )
        inference_fn = self._agent._inference_fn
        # Tier is resolved HERE, once per construction: the run loop never
        # branches on it. Fast agents get a cache-first wrapper so repeated
        # prompts are served without touching the slow model.
        if tier == "fast" and inference_fn is not None:
            inference_fn = _fast_tier_fn(inference_fn)
        return Agent(config=config, inference_fn=inference_fn)

    def _fresh_agent_with_registry(self, agent_id: str):
        """Build an agent using ToolRegistry (for operator-tier tools not in ToolCapability).

        Returns an object with execute/execute_stream methods compatible with Agent.
        Supports two paths:
        - Model path (provider available): AgentLoop.run() with make_provider_infer()
          — real provider infrastructure (SloNetChatProvider, NativeTransformerProvider,
          etc.) drives agentic tool-calling.
        - Core path (no provider): direct tool execution via ToolRegistry.execute()
          — utility backend, no model required.
        """
        agent_data = self.get(agent_id)
        if agent_data is None:
            return None

        from domain.agents._internal.loop import AgentLoop
        from domain.agents._internal.tools import get_tool_registry

        # Get all tool names from config
        tool_names = agent_data.get("tools", [])

        # Get ToolRegistry and subset to the agent's tools
        registry = get_tool_registry()
        try:
            registry = registry.subset(tool_names)
        except ValueError as e:
            logger.warning("Agent %s has unknown tools: %s", agent_id, e)
            # Filter to only known tools
            known_tools = {t["name"] for t in registry.list_tools()}
            valid_tools = [t for t in tool_names if t in known_tools]
            if not valid_tools:
                return None
            registry = registry.subset(valid_tools)

        # Build inference function: real provider first, HTTP fallback, None = core path
        # make_provider_infer() bridges registered providers (SloNetChatProvider,
        # NativeTransformerProvider, etc.) to AgentLoop's InferFn seam — async,
        # returns str, injects tool contract + re-attributes tool results.
        provider_infer = None
        try:
            from domain.agents._internal.provider_infer import make_provider_infer
            provider_infer = make_provider_infer()
        except (LookupError, Exception):
            provider_infer = None

        # HTTP fallback: _default_inference_fn is sync and returns a dict;
        # wrap it into the same async InferFn signature (messages, specs) -> str.
        http_infer = None
        if self._agent._inference_fn is not None:
            from domain.agents._internal.provider_infer import render_tool_contract

            async def http_infer(messages, specs):
                tool_contract = render_tool_contract(specs)
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
                full_prompt = f"{tool_contract}\n\n{prompt}" if tool_contract else prompt
                result = await asyncio.to_thread(self._agent._inference_fn, full_prompt)
                return result.get("text", "") if isinstance(result, dict) else str(result)

        inference_fn = provider_infer or http_infer
        tier = agent_data.get("inference_tier", "main")
        # _fast_tier_fn wraps the old sync (prompt, max_tokens) -> dict
        # signature. provider_infer and http_infer use the InferFn seam
        # (messages, specs) -> str — incompatible with _fast_tier_fn.
        # Only apply fast-tier caching to the old sync inference fn.
        if (
            tier == "fast"
            and inference_fn is not None
            and not asyncio.iscoroutinefunction(inference_fn)
        ):
            inference_fn = _fast_tier_fn(inference_fn)

        # Only create the loop wrapper if inference exists; None means core path
        infer_fn = None
        if inference_fn is not None:
            async def infer_fn(messages, specs):
                return await inference_fn(messages, specs)

        max_iters = 10
        loop = AgentLoop(max_iters=max_iters)

        class RegistryAgent:
            """Agent wrapper: AgentLoop + ToolRegistry with Core fallback.

            When ``infer_fn`` is None, executes tools directly via
            ToolRegistry.execute() — no model required for core tasks.
            When ``infer_fn`` is set, delegates to AgentLoop.run() with
            make_provider_infer() — real provider drives agentic tool-calling.
            """

            def __init__(self, loop, infer_fn, registry, instructions, agent_id):
                self._loop = loop
                self._infer_fn = infer_fn
                self._registry = registry
                self._instructions = instructions
                self._agent_id = agent_id

            # ── Core path: direct tool execution via typed intents ──

            async def _direct_execute(self, request: str) -> dict[str, Any]:
                """Execute a tool directly from the request text (utility backend).

                Resolves an IntentSpec from INTENTS, extracts typed args,
                validates the tool exists in ToolRegistry, then calls
                ToolRegistry.execute() once. No reasoning, no model —
                just dispatch against a typed intent spec.
                """
                from domain.agents._internal.specs import match_intent, INTENTS

                intent = match_intent(request)
                if intent is None:
                    available = ", ".join(i.name for i in INTENTS)
                    return {
                        "output": "",
                        "error": f"No matching intent in request. Available intents: {available}",
                        "success": False,
                        "tool": None,
                    }

                tool_name = intent.tools[0]
                args = intent.extract_args(request)

                # Validate the tool exists in the registry before dispatching
                if self._registry.get(tool_name) is None:
                    return {
                        "output": "",
                        "error": f"Tool '{tool_name}' not registered in ToolRegistry",
                        "success": False,
                        "tool": tool_name,
                        "intent": intent.name,
                    }

                try:
                    result = await self._registry.execute(tool_name, args, approve=lambda c: True)
                except Exception as e:
                    result = type('obj', (object,), {'output': '', 'error': str(e)})()

                return {
                    "output": result.output or "",
                    "error": result.error or None,
                    "success": result.error is None,
                    "tool": tool_name,
                    "intent": intent.name,
                }

            def _event_to_dict(self, ev, session_id: str) -> dict[str, Any]:
                """Convert AgentLoop Event to the event dict shape used by execute()."""
                kind = ev.kind
                p = ev.payload
                if kind == "plan":
                    return {"event": "run_start", "session_id": session_id, "run_id": None}
                if kind == "tool_call":
                    return {
                        "event": "tool_start",
                        "tool": p.get("name"),
                        "args": p.get("args"),
                        "step": p.get("iteration"),
                        "run_id": None,
                        "session_id": session_id,
                    }
                if kind == "tool_result":
                    return {
                        "event": "tool_result",
                        "tool": p.get("name"),
                        "result": {
                            "output": p.get("output", ""),
                            "error": p.get("error"),
                            "success": p.get("success", True),
                        },
                        "step": p.get("iteration"),
                        "run_id": None,
                        "session_id": session_id,
                    }
                if kind == "final":
                    return {
                        "event": "final",
                        "text": p.get("text", ""),
                        "run_id": None,
                        "session_id": session_id,
                    }
                if kind == "error":
                    return {
                        "event": "error",
                        "error": p.get("message", str(p)),
                        "run_id": None,
                        "session_id": session_id,
                    }
                return {"event": kind, "payload": p, "run_id": None, "session_id": session_id}

            async def execute_stream(self, request, session_id="", user_id="default"):
                # Core path: direct execution, no model needed
                if self._infer_fn is None:
                    from domain.agents._internal.run_history import get_agent_run_store
                    from dataclasses import asdict

                    store = None
                    run_id = None
                    try:
                        store = get_agent_run_store()
                        run_id = store.start(request, session_id)
                    except Exception as e:
                        logger.debug("Run persistence unavailable: %s", e, extra={"tag": "AGENT"})
                        store = None

                    yield asdict(AgentEvent("run_start", run_id=run_id, session_id=session_id))

                    result = await self._direct_execute(request)

                    if result.get("error") and not result.get("output"):
                        yield asdict(AgentEvent("error", run_id=run_id, error=result["error"]))
                    else:
                        yield asdict(AgentEvent(
                            "tool_result", run_id=run_id,
                            tool=result.get("tool", "unknown"),
                            result={
                                "output": result.get("output", ""),
                                "error": result.get("error"),
                                "success": result.get("success", True),
                            },
                        ))
                        yield asdict(AgentEvent(
                            "final", run_id=run_id,
                            text=result.get("output", "") or result.get("error", "completed"),
                        ))

                    if store is not None and run_id is not None:
                        try:
                            store.complete(run_id, response=result.get("output", ""))
                        except Exception:
                            pass

                    yield asdict(AgentEvent("run_end", run_id=run_id, session_id=session_id))
                    return

                # Model path: AgentLoop.run() with real provider-backed infer_fn
                from domain.agents._internal.run_history import get_agent_run_store
                from dataclasses import asdict

                store = None
                run_id = None
                try:
                    store = get_agent_run_store()
                    run_id = store.start(request, session_id)
                except Exception as e:
                    logger.debug("Run persistence unavailable: %s", e, extra={"tag": "AGENT"})
                    store = None

                yield asdict(AgentEvent("run_start", run_id=run_id, session_id=session_id))

                try:
                    async for ev in self._loop.run(
                        task=request,
                        infer=self._infer_fn,
                        tools=self._registry,
                        system_prompt=self._instructions,
                        approve=lambda c: True,
                    ):
                        event = self._event_to_dict(ev, session_id)
                        event["run_id"] = run_id
                        yield event

                        # Persist tool results to run store
                        if store is not None and run_id is not None and ev.kind == "tool_result":
                            try:
                                store.append_log(
                                    run_id,
                                    f"step {ev.payload.get('iteration', 0)}: "
                                    f"{ev.payload.get('name')} -> "
                                    f"{(ev.payload.get('output') or '')[:180]}",
                                )
                            except Exception:
                                pass

                    if store is not None and run_id is not None:
                        try:
                            store.complete(run_id, response="")
                        except Exception:
                            pass
                except Exception as e:
                    if store is not None and run_id is not None:
                        try:
                            store.fail(run_id, str(e))
                        except Exception:
                            pass
                    yield asdict(AgentEvent("error", run_id=run_id, error=str(e)))
                    raise
                yield asdict(AgentEvent("run_end", run_id=run_id, session_id=session_id))

            async def execute(self, request, session_id="", user_id="default"):
                # Collect from execute_stream (stream is the default path)
                tools_used = []
                response = ""
                async for event in self.execute_stream(request, session_id, user_id):
                    kind = event.get("event")
                    if kind == "tool_result":
                        tools_used.append({"tool": event["tool"], "result": event["result"]})
                    elif kind == "final":
                        response = event.get("text", "")
                    elif kind == "error":
                        raise RuntimeError(event.get("error", "agent run failed"))
                if not response:
                    response = "No response generated"
                return {
                    "response": response,
                    "tools_used": tools_used,
                    "session_id": session_id,
                }

        return RegistryAgent(loop, infer_fn, registry, agent_data.get("instructions", ""), agent_id)

    def _uses_registry_tools(self, agent_id: str) -> bool:
        """Check if agent has tools only available in ToolRegistry (not ToolCapability)."""
        agent_data = self.get(agent_id)
        if agent_data is None:
            return False
        tool_names = set(agent_data.get("tools", []))
        known = {c.value for c in ToolCapability}
        # If any tool is not in ToolCapability, use registry path
        return any(t not in known for t in tool_names)

    async def execute(
        self, agent_id: str, request: str, session_id: str = "", user_id: str = "default"
    ) -> dict:
        """Execute an agent on a user request."""
        if self._uses_registry_tools(agent_id):
            fresh_agent = self._fresh_agent_with_registry(agent_id)
        else:
            fresh_agent = self._fresh_agent(agent_id)
        if fresh_agent is None:
            return {"error": f"Agent '{agent_id}' not found", "success": False}
        return await fresh_agent.execute(request, session_id, user_id)

    async def execute_stream(
        self, agent_id: str, request: str, session_id: str = "", user_id: str = "default"
    ):
        """Yield run events for one agent execution (same loop, SSE view)."""
        if self._uses_registry_tools(agent_id):
            fresh_agent = self._fresh_agent_with_registry(agent_id)
        else:
            fresh_agent = self._fresh_agent(agent_id)
        if fresh_agent is None:
            yield {"event": "error", "error": f"Agent '{agent_id}' not found"}
            return
        async for event in fresh_agent.execute_stream(request, session_id, user_id):
            yield event


_default_system: AgentSystem | None = None


def get_agent_system() -> AgentSystem:
    global _default_system
    if _default_system is None:
        _default_system = AgentSystem()
    return _default_system

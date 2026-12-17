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
    "operator": {
        "name": "Operator",
        "description": "Utility and system operations",
        "instructions": (
            "You are an operator agent. Your job is to run system health checks, "
            "tests, deployments, routines, and task queue operations. Use the "
            "available tools to execute commands and report results clearly. "
            "Never make up results — always run the actual tools."
        ),
        "tools": [
            "operate.health",
            "compute.test",
            "operate.deploy",
            "compute.routines",
            "compute.schedule",
            "compute.run_routine",
            "compute.dispatch",
            "compute.list",
            "compute.cancel",
            "compute.status",
            "compute.run",
        ],
        "avatar": "O",
        "inference_tier": "fast",
    },
    "engineer": {
        "name": "Engineer",
        "description": "Code tasks",
        "instructions": (
            "You are an engineer agent. Your job is scaffold workspaces, write "
            "files, run lint, analyze failures, and search the codebase. Use the "
            "available tools to execute commands and report results clearly."
        ),
        "tools": [
            "compute.scaffold",
            "compute.write",
            "compute.lint",
            "operate.diagnose",
            "model.search",
        ],
        "avatar": "E",
    },
    "researcher": {
        "name": "Researcher",
        "description": "Search and analysis",
        "instructions": (
            "You are a research assistant. Your job is web search, knowledge "
            "retrieval, file Q&A, and codebase search. Use the available tools "
            "to find accurate, well-sourced information."
        ),
        "tools": [
            "model.search",
            "model.recall",
            "model.qa",
            "model.context",
        ],
        "avatar": "R",
    },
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
        - Model path (infer_fn available): AgentLoop plans tool calls via LLM
        - Core path (no infer_fn): direct tool execution via ToolRegistry.execute()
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

        # Build inference function (optional — core path works without it)
        inference_fn = self._agent._inference_fn
        tier = agent_data.get("inference_tier", "main")
        if tier == "fast" and inference_fn is not None:
            inference_fn = _fast_tier_fn(inference_fn)

        # Wrap inference_fn to match AgentLoop's InferFn signature (model path only)
        # Only create the closure if inference_fn exists; None means core path
        infer_fn = None
        if inference_fn is not None:
            async def infer_fn(messages, specs):
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
                from domain.agents._internal.provider_infer import render_tool_contract
                tool_contract = render_tool_contract(specs)
                full_prompt = f"{tool_contract}\n\n{prompt}"
                result = await asyncio.to_thread(inference_fn, full_prompt)
                return result.get("text", "") if isinstance(result, dict) else str(result)

        max_iters = 10
        loop = AgentLoop(max_iters=max_iters)

        class RegistryAgent:
            """Agent wrapper: AgentLoop + ToolRegistry with Core fallback.

            When ``infer_fn`` is None, executes tools directly via
            ToolRegistry.execute() — no model required for core tasks.
            """

            def __init__(self, loop, infer_fn, registry, instructions, agent_id):
                self._loop = loop
                self._infer_fn = infer_fn
                self._registry = registry
                self._instructions = instructions
                self._agent_id = agent_id

            # ── Core path: agentic loop (reason → act → observe → iterate) ──

            INTENT_PLANS: dict[str, dict] = {
                "health": {
                    "primary": "operate.health",
                    "fallback": "operate.diagnose",
                    "fail_keywords": ["down", "error", "failed", "unhealthy", "critical"],
                },
                "services": {
                    "primary": "operate.services",
                    "fallback": "operate.diagnose",
                    "fail_keywords": ["down", "error", "failed"],
                },
                "test": {
                    "primary": "compute.test",
                    "fallback": "operate.diagnose",
                    "fail_keywords": ["fail", "error", "failed", "no seed"],
                },
                "deploy": {
                    "primary": "operate.deploy",
                    "fallback": "operate.rollback",
                    "fail_keywords": ["fail", "error", "failed", "down"],
                },
                "diagnose": {
                    "primary": "operate.diagnose",
                    "fallback": None,
                    "fail_keywords": ["error", "failed"],
                },
                "search": {
                    "primary": "model.search",
                    "fallback": None,
                    "fail_keywords": ["error", "failed", "no results"],
                },
                "recall": {
                    "primary": "model.recall",
                    "fallback": None,
                    "fail_keywords": ["error", "failed", "nothing"],
                },
                "qa": {
                    "primary": "model.qa",
                    "fallback": None,
                    "fail_keywords": ["error", "failed", "no answer"],
                },
                "context": {
                    "primary": "model.context",
                    "fallback": None,
                    "fail_keywords": ["error", "failed", "no context"],
                },
                "scaffold": {
                    "primary": "compute.scaffold",
                    "fallback": None,
                    "fail_keywords": ["fail", "error", "failed"],
                },
                "write": {
                    "primary": "compute.write",
                    "fallback": None,
                    "fail_keywords": ["fail", "error", "failed"],
                },
                "lint": {
                    "primary": "compute.lint",
                    "fallback": None,
                    "fail_keywords": ["fail", "error", "failed", "lint error"],
                },
                "run": {
                    "primary": "compute.run",
                    "fallback": None,
                    "fail_keywords": ["fail", "error", "failed", "command not found"],
                },
                "routines": {
                    "primary": "compute.routines",
                    "fallback": None,
                    "fail_keywords": ["fail", "error", "failed"],
                },
            }

            def _detect_intent(self, request: str) -> str | None:
                """Match request text to an intent keyword."""
                request_lower = request.lower()
                for keyword in self.INTENT_PLANS:
                    if keyword in request_lower:
                        return keyword
                return None

            def _is_successful(self, intent: str, result: dict) -> bool:
                """Evaluate whether a tool result satisfies the intent goal."""
                plan = self.INTENT_PLANS.get(intent, {})
                fail_keywords = plan.get("fail_keywords", [])
                output = (result.get("output", "") or "").lower()
                error = (result.get("error", "") or "").lower()
                if result.get("error"):
                    return False
                for kw in fail_keywords:
                    if kw in output or kw in error:
                        return False
                return True

            async def _agentic_loop(self, request: str) -> dict[str, Any]:
                """Agentic core loop: perceive goal → select tool → act → observe → iterate.

                No model required. Reasoning is intent-driven: detect the goal,
                execute the primary tool, observe the result, and if it fails,
                try the fallback tool. Repeats up to a budget.
                """
                import re
                import json

                tool_specs = self._registry.list_tools()
                tool_map = {t["name"]: t for t in tool_specs}

                intent = self._detect_intent(request)
                if not intent:
                    available = ", ".join(t["name"] for t in tool_specs)
                    return {
                        "output": "",
                        "error": f"No clear intent in request. Available intents: {', '.join(self.INTENT_PLANS.keys())}. Tools: {available}",
                        "success": False,
                        "tool": None,
                        "steps": [],
                    }

                plan = self.INTENT_PLANS[intent]
                budget = 5
                steps: list[dict] = []
                tried: set[str] = set()

                for step in range(budget):
                    # ── Reason: pick next tool ─────────────────────────────
                    tool_name = None
                    if step == 0:
                        tool_name = plan["primary"]
                    else:
                        # On retry, use fallback if not yet tried
                        fallback = plan.get("fallback")
                        if fallback and fallback not in tried:
                            tool_name = fallback

                    if not tool_name or tool_name in tried:
                        break

                    tried.add(tool_name)

                    # ── Act: extract args and execute ──────────────────────
                    args = {}
                    json_match = re.search(r'\{[^}]+\}', request)
                    if json_match:
                        try:
                            args = json.loads(json_match.group())
                        except Exception:
                            pass

                    try:
                        result = await self._registry.execute(tool_name, args, approve=lambda c: True)
                    except Exception as e:
                        result = type('obj', (object,), {'output': '', 'error': str(e)})()

                    step_result = {
                        "step": step,
                        "tool": tool_name,
                        "output": result.output or "",
                        "error": result.error or None,
                        "success": result.error is None,
                    }
                    steps.append(step_result)

                    # ── Observe: is the goal met? ─────────────────────────
                    if self._is_successful(intent, step_result):
                        return {
                            "output": result.output or "",
                            "error": None,
                            "success": True,
                            "tool": tool_name,
                            "steps": steps,
                            "intent": intent,
                        }

                    # ── If failed and no more options, stop ───────────────
                    # (fallback already considered above; if we're here, either
                    #  no fallback exists or it was already tried)

                # Budget exhausted or all options tried without success
                last = steps[-1] if steps else {}
                return {
                    "output": last.get("output", ""),
                    "error": last.get("error") or "Goal not met within budget",
                    "success": False,
                    "tool": last.get("tool"),
                    "steps": steps,
                    "intent": intent,
                }

            async def _direct_execute(self, request: str) -> dict[str, Any]:
                """Backward-compatible wrapper: runs the agentic loop and returns a flat result."""
                loop_result = await self._agentic_loop(request)
                return {
                    "output": loop_result.get("output", ""),
                    "error": loop_result.get("error"),
                    "success": loop_result.get("success", False),
                    "tool": loop_result.get("tool", "unknown"),
                }

            async def execute(self, request, session_id="", user_id="default"):
                # Core path: if no model, run agentic loop
                if self._infer_fn is None:
                    loop_result = await self._agentic_loop(request)
                    return {
                        "response": loop_result.get("output", loop_result.get("error", "completed")),
                        "tools_used": [
                            {"tool": s["tool"], "result": {
                                "output": s.get("output", ""),
                                "error": s.get("error"),
                                "success": s.get("success", False),
                            }} for s in loop_result.get("steps", [])
                        ],
                        "session_id": session_id,
                        "intent": loop_result.get("intent"),
                    }

                # Model path: AgentLoop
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

            async def execute_stream(self, request, session_id="", user_id="default"):
                # Core path: agentic loop, no model needed
                if self._infer_fn is None:
                    from domain.agents._internal.run_history import get_agent_run_store

                    store = None
                    run_id = None
                    try:
                        store = get_agent_run_store()
                        run_id = store.start(request, session_id)
                    except Exception as e:
                        logger.debug("Run persistence unavailable: %s", e, extra={"tag": "AGENT"})
                        store = None

                    yield {"event": "run_start", "run_id": run_id, "session_id": session_id}

                    loop_result = await self._agentic_loop(request)

                    for s in loop_result.get("steps", []):
                        yield {
                            "event": "tool_result",
                            "tool": s["tool"],
                            "result": {
                                "output": s.get("output", ""),
                                "error": s.get("error"),
                                "success": s.get("success", False),
                            },
                            "step": s.get("step", 0),
                            "run_id": run_id,
                        }

                    if loop_result.get("error") and not loop_result.get("output"):
                        yield {"event": "error", "error": loop_result["error"], "run_id": run_id}
                    else:
                        yield {
                            "event": "final",
                            "text": loop_result.get("output", "") or loop_result.get("error", "completed"),
                            "run_id": run_id,
                        }

                    if store is not None and run_id is not None:
                        try:
                            store.complete(run_id, response=loop_result.get("output", ""))
                        except Exception:
                            pass

                    yield {"event": "run_end", "run_id": run_id, "session_id": session_id}
                    return

                # Model path: AgentLoop
                from domain.agents._internal.run_history import get_agent_run_store

                store = None
                run_id = None
                try:
                    store = get_agent_run_store()
                    run_id = store.start(request, session_id)
                except Exception as e:
                    logger.debug("Run persistence unavailable: %s", e, extra={"tag": "AGENT"})
                    store = None

                yield {"event": "run_start", "run_id": run_id, "session_id": session_id}

                messages = []
                if self._instructions:
                    messages.append({"role": "system", "content": self._instructions})
                messages.append({"role": "user", "content": request})

                specs = [self._registry.get(t["name"]) for t in self._registry.list_tools()]
                specs = [s for s in specs if s is not None]

                observations = []
                tool_results = []
                final_text = ""
                budget = max(1, 10)

                try:
                    for step in range(budget):
                        text = await self._infer_fn(messages, specs)
                        # Try to parse tool calls from response
                        from domain.agents._internal.protocol import decode, ToolCall
                        tool_names = {s.name for s in specs}
                        try:
                            calls, residual = decode(text, tool_names=tool_names)
                        except Exception as e:
                            yield {"event": "error", "error": str(e), "run_id": run_id}
                            return

                        if not calls:
                            final_text = residual or text
                            break

                        messages.append({"role": "assistant", "content": text})

                        for call in calls:
                            yield {
                                "event": "tool_start",
                                "tool": call.name,
                                "args": call.args,
                                "step": step,
                                "run_id": run_id,
                            }
                            try:
                                result = await self._registry.execute(call.name, call.args, approve=lambda c: True)
                            except Exception as e:
                                result = type('obj', (object,), {'output': '', 'error': str(e)})()

                            summary = result.output if result.output else (result.error or "completed")
                            observations.append({"tool": call.name, "args": call.args, "summary": summary})
                            tool_results.append({"tool": call.name, "result": {"output": result.output, "error": result.error, "success": result.error is None}})

                            if store is not None and run_id is not None:
                                try:
                                    store.append_log(run_id, f"step {step}: {call.name} -> {summary[:180]}")
                                except Exception:
                                    pass

                            yield {
                                "event": "tool_result",
                                "tool": call.name,
                                "result": {"output": result.output, "error": result.error, "success": result.error is None},
                                "step": step,
                                "run_id": run_id,
                            }

                            messages.append({
                                "role": "tool",
                                "name": call.name,
                                "content": result.output or result.error or "",
                            })

                    final_text = final_text or "Task completed"
                    yield {"event": "final", "text": final_text, "run_id": run_id}
                except Exception as e:
                    if store is not None and run_id is not None:
                        try:
                            store.fail(run_id, str(e))
                        except Exception:
                            pass
                    yield {"event": "error", "error": str(e), "run_id": run_id}
                    raise
                else:
                    if store is not None and run_id is not None:
                        try:
                            store.complete(run_id, response=final_text)
                        except Exception:
                            pass
                yield {"event": "run_end", "run_id": run_id, "session_id": session_id}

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

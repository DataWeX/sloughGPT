"""Generate engine port — the chat surface's read interface to the engine.

Home: ``domain/generate`` — the CCGT domain owning everything the model does
to turn a prompt into a response (engine, model ops, stack, plus inference as
one module among them). This file lives at ``domain/generate/engine.py``.

Dependency direction (the whole point of this module):

    routers/chat.py      ──imports──▶  this port
    routers/inference.py ──registers─▶ this port

Neither router imports the other. This is the generate *capability*, so it
lives alongside its adapter (routers/inference.py is the domain's
model-facing implementation). It stays app-import-free: no pydantic, no
FastAPI — the wire contracts live in ``schemas`` and the transport (SSE
framing) lives at the edge; both translate at the boundary, never into the core.

The contract is stream-only. ``stream`` is *the* engine method — it yields
raw tokens, then a final ``TurnResult`` carrying the details. There is no
separate non-streaming backend and no ``stream: bool`` mode: streaming is not a
choice, it is how the model emits tokens. A non-streaming surface is simply a
fold of this stream performed at the edge (collect the tokens, return the last
``TurnResult``).
"""

from __future__ import annotations

import asyncio
import copy
import datetime
import logging
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Collection
from dataclasses import dataclass, field
from typing import Any, Awaitable, Protocol, runtime_checkable

from domain.feedback import SAFE_BAND
from domain.infrastructure._internal.errors import AppError, ErrorCode

from ._internal.turn_callbacks import TurnCallbacks

logger = logging.getLogger("slo.inference.engine")

# Image-markdown attach suffix stripped from token text before counting and
# memory ingest — the raw base64 blob must never reach either (cards
# 20261205_073413). Compiled once; the old code built it per turn.
_ATTACH_MD = re.compile(r"\n\n!\[[^\]]*\]\(data:image/[^)]*\)")

# The rung-2 tool contract: an empty registry (no defaults) used when the
# pinned tool protocol overflows the window. Built lazily so importing the
# engine never pulls in domain.agents at import time (cycle guard).
_NO_TOOL_CONTRACT: Any = None


def _get_no_tool_contract() -> Any:
    global _NO_TOOL_CONTRACT
    if _NO_TOOL_CONTRACT is None:
        from domain.agents import ToolRegistry

        _NO_TOOL_CONTRACT = ToolRegistry(register_defaults=False)
    return _NO_TOOL_CONTRACT


@dataclass(slots=True)
class TurnRequest:
    """Model inputs, domain-native (no wire coupling).

    The edge (routers) translates its pydantic ``ChatRequest`` into this.
    """

    messages: list[dict]
    model: str = "qwen2.5-0.5b-instruct"
    temperature: float = 0.7
    max_tokens: int = 128
    top_p: float = 0.85
    top_k: int = 40
    repetition_penalty: float = 1.15
    session_id: str = "default"
    user_id: str = "default"
    system_prompt: str | None = None
    knowledge: list[str] | None = None
    images: list[str] | None = None
    agent_id: str | None = None
    use_context_core: bool = True
    use_rag: bool = True
    use_consciousness: bool = False
    """Run the consciousness reflection pipeline for this turn.

    OFF by default (card 20261114_092948). When ON, the narrative rides the
    volatile tail — attached to the last user turn, framed as advisory
    context — instead of prepending as a SYSTEM message ahead of the
    persona, where the 0.5B model answered it ("Self-Reflection Context:
    you have processed N experiences…") instead of the user's message
    (probe-proven live 2026-11-14). Tail placement keeps the prompt head
    byte-identical (cross-turn KV reuse) and stops the head-of-prompt
    hijack — strong questions ("What is 2+2?") answer cleanly with the
    narrative present. Residual (8-variant probe, same day): open questions
    on a tiny model can still latch in-context narrative regardless of
    position/framing, so default-OFF is the safety boundary, not the
    placement. Quick probes (QuickActions "Test model") keep setting it
    false explicitly.
    """
    cancel_event: threading.Event | None = None
    """Cooperative cancellation for this turn.

    Created by whoever owns the cancellation registry (chat's manager) and
    delivered with the request; the engine hands it straight to the provider's
    token loop, which polls ``is_set()``. Cancel is part of the generation
    contract — a stream that cannot be stopped is not a complete one — so it
    travels with the turn rather than being resolved inside the engine. The
    engine never imports the registry; it only reads the flag.
    """
    regenerate: bool = False
    """This turn re-runs an already-recorded turn (POST /chat/{id}/regenerate).

    Generation-side stages all run — readiness gates, context/RAG
    enrichment, the agentic loop — so a re-run answers exactly like a
    fresh turn. The COUNTING-side post-gen is skipped: conversation
    capture, response tracking, metrics and auto-memory ingest already
    recorded the original turn, and one conversation event must not be
    counted twice (audit gap G2's rule applied to the re-run; card
    20261120_150317). Server-set only — never a wire field: the
    regenerate route takes no body.
    """
    model_fields_set: set[str] = field(default_factory=set)


@dataclass(slots=True)
class TurnEvent:
    """Out-of-band turn event — the engine pushes these BETWEEN tokens.

    Edges project them as they arrive (the chat SSE surface renders
    ``kind="tool"`` as ``phase: TOOL`` frames); ``fold`` deliberately ignores
    them — a folding caller gets tokens + the final ``TurnResult``, never a
    crash on the new yieldable. Carries lifecycle data only (small strings) —
    attachments stay in-process and never ride this type to a client.
    """

    kind: str = "tool"
    data: dict = field(default_factory=dict)


@dataclass(slots=True)
class TurnResult:
    """Everything the engine pushes out for one turn — the "details" the chat
    surface reads off the output (values the old handler computed and
    discarded)."""

    text: str
    session_id: str
    done: bool = True
    model: str | None = None
    usage: dict = field(default_factory=dict)
    elapsed_ms: float | None = None
    finish_reason: str | None = None
    tokens: list[str] = field(default_factory=list)
    consciousness: dict | None = None
    """Reflection result to surface as a CONSCIOUSNESS SSE event, if any."""
    memory: dict | None = None
    """Auto-memory outcome (stored/fact/facts) to surface as MEMORY, if any."""


@runtime_checkable
class ChatEngine(Protocol):
    """The generate engine's public seam.

    ``stream`` is the single engine method: it yields raw tokens (and
    ``TurnEvent`` out-of-band events), then a final ``TurnResult``.
    Non-streaming surfaces fold this stream at the edge.
    """

    def stream(self, req: TurnRequest) -> AsyncIterator[TurnResult | TurnEvent | str]: ...


def fold(stream: AsyncIterator[TurnResult | str]) -> Awaitable[TurnResult]:
    """Collect a token stream into its final ``TurnResult``.

    This is *the* non-streaming path — not a second backend, just a fold of
    ``stream``. Edges that need a complete response (e.g. the mobile BFF's
    offline sync) call this; nothing here runs the model independently.
    """

    async def _collect() -> TurnResult:
        result: TurnResult | None = None
        async for item in stream:
            if isinstance(item, TurnResult):
                result = item
        if result is None:
            raise RuntimeError("engine stream ended without a final TurnResult")
        return result

    return _collect()


_engine: ChatEngine | None = None


def register_chat_engine(engine: ChatEngine) -> None:
    """Register the inference-backed engine (once, at boot)."""
    global _engine
    _engine = engine


def get_chat_engine() -> ChatEngine:
    """Return the registered engine (raises if unwired)."""
    if _engine is None:
        raise RuntimeError(
            "No chat engine registered. routers.inference must register one at boot."
        )
    return _engine


# ═══════════════════════════════════════════════════════════════════════════════
# Pure generation helpers (moved out of the inference router so the engine
# owns the full generate pipeline). These have no router/App coupling.
# ═══════════════════════════════════════════════════════════════════════════════


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    return max(1, len(text) // 4)


_RAG_CONTEXT_MAX_CHARS = 2000


def _build_rag_block(
    rag_result: dict[str, Any], max_chars: int = _RAG_CONTEXT_MAX_CHARS
) -> str | None:
    """Build the RAG system block, capped to the prompt budget.

    Returns None when there is nothing to inject (zero results).
    """
    if rag_result.get("num_results", 0) <= 0:
        return None
    results = rag_result.get("results") or []
    if results:
        per = max(120, max_chars // len(results))
        parts: list[str] = []
        for r in results:
            c = (r.get("content") or "").strip()
            if not c:
                continue
            if len(c) > per:
                c = c[:per].rstrip() + " [...]"
            parts.append(c)
        ctx = "\n\n".join(parts)
    else:
        ctx = rag_result.get("context", "") or ""
        if len(ctx) > max_chars:
            ctx = ctx[:max_chars].rstrip() + "\n[...]"
    if not ctx:
        return None
    return f"[KNOWLEDGE BASE - Retrieved {rag_result['num_results']} relevant passages]\n\n{ctx}"


def _trim_messages_to_budget(
    messages: list[dict[str, Any]], max_context: int, max_new_tokens: int
) -> list[dict[str, Any]]:
    """Trim oldest non-system messages to fit within context budget.

    Budget = max_context - max_new_tokens (reserved for generation).
    Preserves system messages, trims oldest user/assistant pairs first.
    """
    budget = max_context - max_new_tokens
    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]

    system_tokens = sum(_estimate_tokens(m.get("content", "")) for m in system_msgs)
    remaining = budget - system_tokens

    if remaining <= 0:
        return system_msgs

    kept: list[dict[str, Any]] = []
    total = 0
    for msg in reversed(non_system):
        msg_tokens = _estimate_tokens(msg.get("content", ""))
        if total + msg_tokens > remaining:
            break
        kept.append(msg)
        total += msg_tokens

    kept.reverse()
    return system_msgs + kept


def _append_volatile_context(messages: list[dict[str, Any]], block: str) -> list[dict[str, Any]]:
    """Attach per-turn context to the LAST user turn instead of the prefix.

    Context used to be folded into the system prompt and inserted at index 0,
    which means the token prefix changed on every request. That silently
    defeats cross-turn KV reuse. Retrieval results, learned facts and RAG
    blocks are all per-turn by nature, so they belong at the tail: the head
    stays byte-identical per session and the facts still reach the model in
    the same request.

    Mutates and returns ``messages``. Handles both string content and the
    multi-part list content used for image requests.
    """
    if not block:
        return messages
    if not messages:
        return messages
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, list):
        content.append({"type": "text", "text": block})
    elif isinstance(content, str):
        last["content"] = content + "\n\n" + block
    else:
        last["content"] = str(content) + "\n\n" + block
    return messages


# Meta-weight nudge (feedback-driven sampling adjustments). Disabled by
# default; gated on SLO_META_WEIGHT_NUDGE.
_META_WEIGHT_NUDGE_ENV = "SLO_META_WEIGHT_NUDGE"
_META_WEIGHT_NUDGE_DEFAULT = "0"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _meta_weight_nudge_enabled() -> bool:
    """Whether feedback may still move sampling parameters."""
    return (
        os.environ.get(_META_WEIGHT_NUDGE_ENV, _META_WEIGHT_NUDGE_DEFAULT).strip().lower()
        in _TRUTHY
    )


_META_WEIGHT_CACHE: dict[str, tuple[float, dict]] = {}
_META_WEIGHT_CACHE_TTL = 5.0
_META_WEIGHT_CACHE_LOCK = threading.Lock()

# SCHEMA bounds only — what the wire accepts. Nudged values are clamped here
# so a feedback-derived adjustment can never push a defaulted param outside
# the schema the request itself is validated against.
_SCHEMA_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0.0, 500.0),
    "repetition_penalty": (0.5, 2.0),
}


def _apply_meta_weights(
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    user_message: str,
    user_id: str = "default",
    explicit: Collection[str] = (),
) -> dict:
    """Apply feedback-driven meta-weight adjustments to generation parameters.

    Returns a dict of parameters to pass to the provider. Non-explicit
    params that feedback moved are clamped into ``domain.feedback.SAFE_BAND``
    before the schema clamp.
    """
    import time

    requested = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
    }

    if not _meta_weight_nudge_enabled():
        return dict(requested)
    cache_key = f"{user_id}:{hash(user_message)}"
    now = time.monotonic()

    nudge: dict[str, float] | None = None
    with _META_WEIGHT_CACHE_LOCK:
        cached = _META_WEIGHT_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < _META_WEIGHT_CACHE_TTL:
            nudge = cached[1]

    if nudge is None:
        try:
            from domain.feedback import get_meta_weight_manager

            manager = get_meta_weight_manager()
            adj = manager.get_adjustment(
                user_message=user_message,
                k=5,
                user_id=user_id,
            )
            neutral = manager.neutral_weights
            nudge = {
                "temperature": adj.temperature - neutral.temperature,
                "top_p": adj.top_p - neutral.top_p,
                "top_k": adj.top_k - neutral.top_k,
                "repetition_penalty": adj.repetition_penalty - neutral.repetition_penalty,
            }
            if adj.temperature > 1.2 or adj.top_k < 10:
                logger.warning(
                    "Meta-weight adjustment produced extreme values: temp=%.2f top_k=%d user=%s",
                    adj.temperature,
                    adj.top_k,
                    user_id,
                    extra={
                        "tag": "INF",
                        "context": {
                            "temperature": adj.temperature,
                            "top_k": adj.top_k,
                            "user_id": user_id,
                        },
                    },
                )
            with _META_WEIGHT_CACHE_LOCK:
                _META_WEIGHT_CACHE[cache_key] = (now, nudge)
                if len(_META_WEIGHT_CACHE) > 1000:
                    logger.info(
                        "Meta-weight cache overflow, clearing %d entries",
                        len(_META_WEIGHT_CACHE),
                    )
                    _META_WEIGHT_CACHE.clear()
        except Exception as e:
            logger.debug("Meta-weight adjustment failed: %s", e)
            nudge = {}

    merged: dict[str, float] = {}
    for param, value in requested.items():
        if param in explicit:
            merged[param] = value
            continue
        n = nudge.get(param, 0)
        nudged = value + n
        if n:
            lo_b, hi_b = SAFE_BAND[param]
            nudged = min(max(nudged, lo_b), hi_b) if lo_b <= value <= hi_b else value
        lo, hi = _SCHEMA_BOUNDS[param]
        nudged = min(max(nudged, lo), hi)
        if param == "top_k":
            nudged = int(round(nudged))
        merged[param] = nudged
    return merged


def _enrich_knowledge(user_msg: str, auto_search: bool = True, max_facts: int = 5) -> dict:
    """Search learned knowledge + optionally live web search. Returns {facts, source, topics}."""
    try:
        from domain.learner import enrich_with_knowledge

        return enrich_with_knowledge(user_msg, auto_search=auto_search, max_facts=max_facts)
    except Exception as e:
        logger.warning(
            "Knowledge enrichment failed: %s",
            e,
            extra={"tag": "INF", "context": {"error": str(e)}},
        )
        return {"facts": [], "source": "error", "topics": [], "error": str(e)}


async def _apply_consciousness_reflection(messages: list, corr_id: str) -> list:
    """CONSCIOUSNESS_PROC — attach the reflection narrative as tail context.

    Pulls ``engine.reflect(apply=False)`` (propose-only: never commits belief
    deltas) and hands the narrative to ConsciousnessProcessor, which attaches
    it to the LAST user turn — after the question, framed as context. Advisory
    by design: a disabled engine, an empty narrative, or ANY failure skips
    injection and returns messages unchanged.
    """
    try:
        from domain.core import get_consciousness

        ce = get_consciousness()
        if not ce.config.is_enabled():
            return messages
        narrative = ce.reflect(apply=False).narrative
        if not (narrative or "").strip():
            return messages
        from domain.models import ConsciousnessProcessor, apply_processors

        return await apply_processors(messages, [ConsciousnessProcessor(narrative=narrative)])
    except Exception as e:
        logger.debug(
            "CHAT_PIPELINE corr=%s step=CONSCIOUSNESS_PROC skip error=%s",
            corr_id,
            e,
            extra={
                "tag": "CHAT",
                "context": {
                    "corr": corr_id,
                    "step": "CONSCIOUSNESS_PROC",
                    "result": "SKIP",
                    "error": str(e),
                },
            },
        )
        return messages


async def _build_context_frame(
    ctx_core: Any,
    session_id: str,
    user_msg: str,
    corr_id: str,
) -> tuple[Any, dict]:
    """Build context frame from ContextCore. Returns (frame, context_info)."""
    from domain.memory import get_memory_service

    context_info: dict = {}
    frame = None

    has_facts = True
    try:
        has_facts = get_memory_service().stats().get("total_facts", 0) > 0
    except Exception as e:
        logger.debug("Knowledge memory check failed: %s", e)

    ctx_core.set_session_id(session_id)
    if has_facts:
        ctx_core.add_message("user", user_msg)
    try:
        frame = await asyncio.wait_for(
            ctx_core.build_context_frame(
                include_rag=has_facts,
                include_memory=has_facts,
                query=user_msg,
            ),
            timeout=5.0,
        )
    except TimeoutError:
        logger.warning("CHAT_PIPELINE corr=%s step=CONTEXTCORE_BUILD timeout=5.0s", corr_id)
        frame = None

    if frame is not None:
        context_info = {
            "layers": [l.layer_type for l in frame.layers],
            "total_tokens": frame.total_tokens,
            "max_tokens": frame.max_tokens,
            "system_extra_chars": len(frame.system_extra),
        }

    return frame, context_info


def _consciousness_post_process(user_msg: str, full_response: str) -> dict[str, Any]:
    """Level-gated consciousness post-processing for one chat response.

    Returns {"narrative": str, "level": int}; empty narrative means nothing
    to surface. Best-effort: any failure disables the event for this turn.
    """
    try:
        from domain.core import get_consciousness

        _ce = get_consciousness()
        if not _ce.config.is_enabled():
            return {"narrative": "", "level": 0}
        narrative = _ce.process(user_msg or "", full_response)
        _ce.save()
        return {"narrative": narrative or "", "level": _ce.config.level}
    except Exception as e:
        logger.debug("Consciousness post-processing skipped: %s", e)
        return {"narrative": "", "level": 0}


# ═══════════════════════════════════════════════════════════════════════════════
# InferenceEngine — concrete ChatEngine implementation backed by a
# ModelProvider. Owns the full generate pipeline; the API layer only calls
# stream() / fold(stream()).
#
# Router-specific concerns (model-status gate, memory pressure, session
# scope, context core, post-gen tasks, token counting, circuit breaker) are
# injected as callbacks so the domain stays free of app/state imports.
# ═══════════════════════════════════════════════════════════════════════════════


class InferenceEngine:
    """Generate engine backed by a ``ModelProvider``.

    Implements ``ChatEngine.stream``: yields raw tokens then a final
    ``TurnResult``. The generation pipeline (gates, context/RAG enrichment,
    the provider call, post-gen tasks, ``TurnResult`` construction) lives
    here on the engine side. The API/router layer only calls ``stream()`` or
    ``fold(stream())``.

    Args:
        get_provider: Callable returning the current ``ModelProvider`` (or
            None when no model is loaded). Resolved lazily per turn so the
            provider can be loaded after engine construction.
        get_model_status: Optional gate returning
            ``{"ready": bool, "reason", "code", "status"}``. When not ready,
            the turn is rejected before any provider call.
        check_memory_pressure: Optional callback returning an error message
            (or None) when system memory is critically low.
        resolve_turn_scope: Optional callback resolving this conversation's
            AppScope; its layers feed the meta-weight explicit flags.
        get_context_core: Optional callback returning the ContextCore (or
            None). Used for the memory/rag context frame.
        run_post_gen_tasks: Optional callback firing fire-and-forget
            background work after generation (metrics, capture, tracking,
            learner ingest, …). Receives the post-gen kwargs.
        count_tokens: Optional callback counting tokens for a text.
        get_model_type: Optional callback returning the active model type.
        check_circuit_breaker: Optional callback(provider) that raises when
            the provider's circuit breaker is open.
        tool_registry: Optional callback returning the tool registry for the
            round trip (rung 0). Defaults to the process-default registry
            resolved at call time; injecting it keeps the tool round-trip an
            explicit contract point instead of a global lookup inside the loop.
        callbacks: Optional prebuilt :class:`TurnCallbacks`. Pass either this
            or the individual keyword arguments above (not both); the bundle
            is the typed contract for the twelve axes.
    """

    def __init__(
        self,
        get_provider: Callable[[], Any] | None = None,
        *,
        callbacks: TurnCallbacks | None = None,
        get_model_status: Callable[[], dict[str, Any]] | None = None,
        check_memory_pressure: Callable[[], str | None] | None = None,
        resolve_turn_scope: Callable[[str, TurnRequest], frozenset[str]] | None = None,
        get_context_core: Callable[[], Any] | None = None,
        run_post_gen_tasks: Callable[..., dict[str, Any]] | None = None,
        count_tokens: Callable[[str], int] | None = None,
        get_model_type: Callable[[], str | None] | None = None,
        check_circuit_breaker: Callable[[Any], None] | None = None,
        max_context_length: int | None = None,
        enrich_knowledge: Callable[..., dict[str, Any]] | None = None,
        build_context_frame: Callable[..., Any] | None = None,
        apply_consciousness_reflection: Callable[..., Any] | None = None,
        get_rag_service: Callable[[], Any] | None = None,
        is_rag_service_ready: Callable[[], bool] | None = None,
        get_memory_service: Callable[[], Any] | None = None,
        tool_registry: Callable[[], Any] | None = None,
        post_gen_extra: tuple[Any, ...] = (),
    ) -> None:
        if callbacks is None:
            callbacks = TurnCallbacks(
                get_provider=get_provider,
                get_model_status=get_model_status,
                check_memory_pressure=check_memory_pressure,
                resolve_turn_scope=resolve_turn_scope,
                get_context_core=get_context_core,
                run_post_gen_tasks=run_post_gen_tasks,
                count_tokens=count_tokens,
                get_model_type=get_model_type,
                check_circuit_breaker=check_circuit_breaker,
                enrich_knowledge=enrich_knowledge,
                build_context_frame=build_context_frame,
                apply_consciousness_reflection=apply_consciousness_reflection,
                get_rag_service=get_rag_service,
                is_rag_service_ready=is_rag_service_ready,
                get_memory_service=get_memory_service,
                tool_registry=tool_registry,
                post_gen_extra=post_gen_extra,
            )
        else:
            if get_provider is not None or post_gen_extra != ():
                raise ValueError(
                    "pass either callbacks= or the individual keyword arguments, not both"
                )
            if any(
                value is not None
                for value in (
                    get_model_status,
                    check_memory_pressure,
                    resolve_turn_scope,
                    get_context_core,
                    run_post_gen_tasks,
                    count_tokens,
                    get_model_type,
                    check_circuit_breaker,
                    enrich_knowledge,
                    build_context_frame,
                    apply_consciousness_reflection,
                    get_rag_service,
                    is_rag_service_ready,
                    get_memory_service,
                    tool_registry,
                )
            ):
                raise ValueError(
                    "pass either callbacks= or the individual keyword arguments, not both"
                )

        # The bundle is the single source; the private attributes below are
        # its resolved view so the rest of the engine reads one shape.
        self._callbacks = callbacks
        self._get_provider = callbacks.get_provider
        self._get_model_status = callbacks.get_model_status
        self._check_memory_pressure = callbacks.check_memory_pressure
        self._resolve_turn_scope = callbacks.resolve_turn_scope
        self._get_context_core = callbacks.get_context_core
        self._run_post_gen_tasks = callbacks.run_post_gen_tasks
        self._count_tokens = callbacks.count_tokens
        self._get_model_type = callbacks.get_model_type
        self._check_circuit_breaker = callbacks.check_circuit_breaker
        self._max_context_length = max_context_length
        self._enrich_knowledge = callbacks.enrich_knowledge or _enrich_knowledge
        self._build_context_frame = callbacks.build_context_frame or _build_context_frame
        self._apply_consciousness_reflection = (
            callbacks.apply_consciousness_reflection or _apply_consciousness_reflection
        )
        self._get_rag_service = callbacks.get_rag_service
        self._is_rag_service_ready = callbacks.is_rag_service_ready or (lambda: False)
        self._get_memory_service = callbacks.get_memory_service
        self._tool_registry = callbacks.tool_registry
        self._post_gen_extra = callbacks.post_gen_extra

    # ── public seam ──

    def _tools_for_rung(self, rung: int) -> Any:
        """Tool contract for an overflow rung: rung 0 uses the injected (or
        process-default) registry; rung 1+ the empty contract. Resolved per
        attempt so a registry swap mid-turn is observed, not frozen at
        construction."""
        if rung > 0:
            return _get_no_tool_contract()
        if self._tool_registry is not None:
            try:
                return self._tool_registry()
            except Exception as e:
                logger.warning(
                    "Tool registry lookup failed; falling back to the default registry: %s",
                    e,
                )
        from domain.agents import get_tool_registry

        return get_tool_registry()

    def _pack_response(
        self,
        *,
        text_augmented: str,
        tokens: int,
        collected: list[str],
        model: str,
        session_id: str,
        elapsed: float,
        consciousness: dict[str, Any] | None,
        memory: dict[str, Any] | None,
    ) -> TurnResult:
        """The single response-packing boundary.

        Everything the provider/tool loop produced (tokens incl. any
        kernel-appended image markdown, token count, consciousness narrative,
        memory ingest) is assembled here into the one structured ``TurnResult``
        the edge reads — so the output shape has one owner.
        """
        return TurnResult(
            text=text_augmented,
            session_id=session_id,
            done=True,
            model=model,
            usage={"completion_tokens": tokens, "total_tokens": tokens},
            elapsed_ms=elapsed,
            finish_reason="stop",
            tokens=collected,
            consciousness=consciousness,
            memory=memory,
        )

    async def stream(self, req: TurnRequest) -> AsyncIterator[Any]:
        """The single engine method: yield raw tokens, then the final ``TurnResult``.

        Streaming is baked in — there is no non-streaming backend and no
        ``stream: bool`` toggle. ``stream()`` owns the whole generate
        round-trip: context/RAG assembly, the provider call, the tool/function
        loop (agentic_stream — model call → execute → re-inject → repeat), and
        the single response packing at the end (``_pack_response``). Edges fold
        this stream when they need a complete response.
        """
        _chat_t0 = time.monotonic()
        _chat_start_dt = datetime.datetime.now()

        # GATES — reject fast before any provider call.
        if self._get_model_status is not None:
            ms = self._get_model_status()
            if not ms.get("ready"):
                raise AppError(
                    message=ms.get("reason", "Model not ready"),
                    code=ms.get("code", "E_INFRA_REGISTRY"),
                    http_status=ms.get("status", 503),
                )

        if self._check_memory_pressure is not None:
            mem_err = self._check_memory_pressure()
            if mem_err:
                raise AppError(message=mem_err, code="E_MEMORY_PRESSURE", http_status=503)

        provider = self._get_provider()
        if self._check_circuit_breaker is not None and provider is not None:
            try:
                self._check_circuit_breaker(provider)
            except AppError:
                raise
            except Exception as e:  # pragma: no cover — defensive
                logger.debug("Circuit breaker check failed: %s", e)

        user_msg = ""
        messages = [dict(m) for m in req.messages]
        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content")
                user_msg = content if isinstance(content, str) else str(content)
                break
        if not user_msg:
            raise AppError(message="No user message", code="E_BAD_REQUEST", http_status=400)

        session_id = req.session_id or "default"
        scope_applied = frozenset()
        if self._resolve_turn_scope is not None:
            try:
                scope_applied = self._resolve_turn_scope(session_id, req)
            except Exception as e:
                logger.warning("Turn scope resolution failed; using default scope: %s", e)
                scope_applied = frozenset()

        system_prompt = req.system_prompt or ""

        if req.images:
            content_parts = [{"type": "text", "text": user_msg}]
            for img_data in req.images:
                content_parts.append({"type": "image_url", "image_url": {"url": img_data}})
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    messages[i]["content"] = content_parts
                    break

        if req.agent_id:
            try:
                from domain.agents import get_agent_system

                agent_sys = get_agent_system()
                agent_instructions = agent_sys.get_instructions(req.agent_id)
                if agent_instructions:
                    system_prompt = (
                        f"{system_prompt}\n\n[AGENT: {req.agent_id}]\n{agent_instructions}"
                        if system_prompt
                        else f"[AGENT: {req.agent_id}]\n{agent_instructions}"
                    )
            except Exception:
                logger.warning(
                    "Failed to inject agent instructions", exc_info=True, extra={"tag": "INF"}
                )

        # Context frame — memory/rag layers via ContextCore.
        frame = None
        if req.use_context_core and self._get_context_core is not None:
            try:
                ctx_core = self._get_context_core()
                if ctx_core is not None:
                    frame, _ = await self._build_context_frame(
                        ctx_core, session_id, user_msg, corr_id="stream"
                    )
            except Exception as e:
                logger.debug("Context frame build failed: %s", e)

        frame_context = []
        if frame:
            for layer in frame.layers:
                if layer.layer_type in ("memory", "rag") and layer.content:
                    frame_context.append(layer.content)

        if frame and frame.system_extra:
            system_prompt = (
                f"{system_prompt}\n{frame.system_extra}" if system_prompt else frame.system_extra
            )

        # Knowledge enrichment — only when the frame carried no memory/rag content.
        knowledge_retrieved = []
        if req.use_context_core and not frame_context:
            try:
                enrichment = await asyncio.wait_for(
                    asyncio.to_thread(self._enrich_knowledge, user_msg, False, 5), timeout=10.0
                )
                if enrichment.get("facts"):
                    knowledge_retrieved = enrichment["facts"]
            except Exception as e:
                logger.debug("Knowledge enrichment failed: %s", e)

        volatile_blocks: list[str] = []

        all_knowledge = knowledge_retrieved + frame_context + (req.knowledge or [])
        if all_knowledge:
            k_text = "\n".join(f"- {k}" for k in all_knowledge)
            volatile_blocks.append(f"Use the following context to answer:\n{k_text}")

        # Production RAG — retrieve relevant context from ingested documents.
        if req.use_rag:
            try:
                if self._is_rag_service_ready():
                    rag_svc = await asyncio.wait_for(
                        asyncio.to_thread(self._get_rag_service), timeout=10.0
                    )
                    if rag_svc.stats().get("total_chunks", 0) > 0:
                        rag_result = await asyncio.wait_for(
                            asyncio.to_thread(rag_svc.query, user_msg, 5), timeout=15.0
                        )
                        rag_block = _build_rag_block(rag_result)
                        if rag_block is not None:
                            volatile_blocks.append(rag_block)
            except Exception as e:
                logger.debug("RAG query skipped: %s", e)

        # CONSCIOUSNESS_PROC — advisory reflection narrative (volatile tail).
        if req.use_consciousness:
            try:
                messages = await self._apply_consciousness_reflection(messages, "-")
            except Exception as e:
                logger.warning("Consciousness reflection failed; continuing: %s", e)

        gen_params = _apply_meta_weights(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            user_message=user_msg,
            user_id=req.user_id or "default",
            explicit=req.model_fields_set | scope_applied,
        )

        base_messages = copy.deepcopy(messages)

        messages = _append_volatile_context(messages, "\n\n".join(volatile_blocks))
        if self._max_context_length is not None:
            messages = _trim_messages_to_budget(messages, self._max_context_length, req.max_tokens)

        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + messages
            base_messages = [{"role": "system", "content": system_prompt}] + base_messages

        if provider is None:
            raise AppError(message="Model not loaded", code="E_INFRA_REGISTRY", http_status=503)

        if self._get_model_type is not None:
            try:
                model = self._get_model_type() or req.model
            except Exception as e:
                logger.warning("Model type lookup failed; using requested model: %s", e)
                model = req.model
        else:
            model = req.model

        def _round_stream(prepared: list) -> AsyncIterator[str]:
            return provider.chat_stream(
                prepared,
                max_tokens=req.max_tokens,
                cancel_event=req.cancel_event,
                session_id=session_id,
                **gen_params,
            )

        collected: list[str] = []
        yielded_any = False
        rung = 0

        # Degradation ladder (cards 20261205_073413 / 20261205_074010): the
        # provider holds the tokenizer and is the only honest counter. When
        # its verdict is "prompt too long" and NOTHING has been yielded yet,
        # drop what cannot fit and ask again — rung 0 drops the tool contract,
        # rung 1 the volatile context tail, rung 2 propagates (the pinned
        # question itself does not fit). Each rung fails before a forward pass,
        # so a retry costs no generation; after any yield the turn never
        # replays.
        while True:
            tools = self._tools_for_rung(rung)
            attempt = base_messages if rung >= 2 else messages
            try:
                from domain.agents import agentic_stream

                async for item in agentic_stream(attempt, tools=tools, stream_fn=_round_stream):
                    if isinstance(item, dict):
                        yielded_any = True
                        yield TurnEvent(
                            kind=str(item.get("kind", "tool")),
                            data=item.get("data") or {},
                        )
                    elif item:
                        yielded_any = True
                        collected.append(item)
                        yield item
                break
            except Exception as e:
                if (
                    not isinstance(e, AppError)
                    or e.code != ErrorCode.E_PROMPT_TOO_LONG
                    or yielded_any
                    or rung >= 2
                ):
                    logger.error("chat stream failed: %s", e, exc_info=True)
                    raise
                dropped = "the tool contract" if rung == 0 else "the volatile context block"
                logger.warning("prompt overflow — retrying without %s: %s", dropped, e)
                rung += 1

        text_augmented = "".join(collected)
        text = _ATTACH_MD.sub("", text_augmented)
        elapsed = round((time.monotonic() - _chat_t0) * 1000, 1)

        tokens = 0
        if self._count_tokens is not None:
            try:
                tokens = self._count_tokens(text)
            except Exception as e:
                logger.debug("Token count failed: %s", e)

        _post_gen: dict[str, Any] = {}
        if not req.regenerate and self._run_post_gen_tasks is not None:
            try:
                ctx_core = (
                    self._get_context_core()
                    if req.use_context_core and self._get_context_core is not None
                    else None
                )
                _post_gen = self._run_post_gen_tasks(
                    text_augmented,
                    user_msg or "",
                    session_id,
                    _chat_start_dt,
                    req,
                    ctx_core,
                    *self._post_gen_extra,
                    corr_id="stream",
                )
            except Exception as e:
                logger.warning("Post-gen tasks failed: %s", e)

        _memory: dict | None = None
        if not req.regenerate:
            try:
                if self._get_memory_service is not None:
                    _memory_facts = await self._get_memory_service().remember_facts_async(
                        user_msg or "", text
                    )
                    if _memory_facts:
                        _memory = {"stored": True, "fact": _memory_facts[0], "facts": _memory_facts}
            except Exception as e:
                logger.debug("Auto-memory remember failed: %s", e)

        consciousness = (
            {
                "level": _post_gen.get("level", 0),
                "self_insight": _post_gen.get("narrative", ""),
            }
            if _post_gen.get("narrative")
            else None
        )

        yield self._pack_response(
            text_augmented=text_augmented,
            tokens=tokens,
            collected=collected,
            model=model,
            session_id=session_id,
            elapsed=elapsed,
            consciousness=consciousness,
            memory=_memory,
        )

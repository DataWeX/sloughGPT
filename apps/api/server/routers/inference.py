"""
Inference Router - Chat and text generation endpoints
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Collection
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, StreamingResponse
from infrastructure.auth import require_auth_if_enabled
from infrastructure.chat_response_cache import chunk_replay as _chunk_replay
from infrastructure.contract import REGISTRY, RouteEntry
from infrastructure.inference_metrics import count_tokens, record
from infrastructure.sse_fallback import sse_error, sse_event, sse_token
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from schemas.common import classify_and_raise, raise_error, safe_audit_log, success_response

from config import ServerConfig
from config import gen_config as _gen_config
from domain.agents import (
    ToolParam,
    ToolRegistry,
    ToolSpec,
    agentic_stream,
    get_agent_system,
    get_tool_registry,
)
from domain.cognition import get_rag_service
from domain.feedback import SAFE_BAND, get_response_tracker
from domain.infrastructure import AppError, ErrorCode
from domain.infrastructure.cancel_manager import OpType, get_cancel_manager
from domain.infrastructure.conversation_log import capture
from domain.infrastructure.request_coalescer import get_coalescer
from domain.learner import extract_and_store, get_learner
from domain.memory import get_memory_service
from domain.models import ConsciousnessProcessor, apply_processors, get_provider
from domain.settings import get_settings

logger = logging.getLogger("slo.inference")

cfg = ServerConfig.from_env()
import asyncio
import datetime
import sys as _sys
import uuid

# Ensure server parent dir is on path for host_metrics import (used in /info)
_server_parent = str(Path(__file__).parent.parent)
if _server_parent not in _sys.path:
    _sys.path.insert(0, _server_parent)


def _model_ready() -> bool:
    """True when a model is actually materialized and ready for inference.

    Checks multiple sources because different load paths store the model
    in different locations:
    1. ``state.model`` — set by eager-load paths.
    2. ``state.provider._model`` — set when eager load materializes weights.
    3. Core ``ServerState.model.get()`` — set by the lazy-guard path.
    4. ``state.provider`` is not None — lazy-guard provider delegates to subprocess.
    """
    import state as server_state

    if server_state.model is not None:
        return True
    provider = server_state.provider
    if provider is not None and getattr(provider, "_model", None) is not None:
        return True
    # Lazy-guard path: provider lives in the core ServerState singleton
    # but state.__dict__["model"] stays None.
    from domain.infrastructure.server_state import get_server_state

    core_model = get_server_state().model.get()
    if core_model is not None:
        return True
    # Lazy-guard: provider is set but model is in subprocess — can still serve
    if provider is not None:
        return True
    return False


def _get_model_status() -> dict:
    """Return a structured model status with ready flag, reason, and error code.

    Returns one of:
      {"ready": True}
      {"ready": False, "reason": "...", "code": "...", "status": 503}
    """
    if _model_ready():
        return {"ready": True}

    from startup_progress import MODEL_LOAD_STATE, STARTUP_PHASE

    from config import ServerConfig

    cfg = ServerConfig.from_env()
    phase = STARTUP_PHASE.get("phase", "unknown")
    raw = getattr(cfg, "autoload_model", "") or ""
    autoload_disabled = not raw or raw.lower() in ("false", "0", "none", "no", "off", "disable")

    if autoload_disabled:
        model_name = getattr(cfg, "default_model", "") or "none"
        return {
            "ready": False,
            "reason": f"No model loaded. Autoload is disabled. Set SLO_AUTOLOAD_MODEL={model_name} to enable.",
            "code": "E_NO_MODEL",
            "status": 503,
        }

    # Terminal: the load already ended in failure. Report the real cause —
    # "still loading" would be a lie for a load that stopped long ago.
    if MODEL_LOAD_STATE.get("status") == "failed":
        return {
            "ready": False,
            "reason": MODEL_LOAD_STATE.get("error") or "Model load failed — no model is available.",
            "code": "E_MODEL_LOAD_FAILED",
            "status": 503,
        }

    if phase != "ready":
        msg = STARTUP_PHASE.get("message", "Starting...")
        step = STARTUP_PHASE.get("step", 0)
        total = STARTUP_PHASE.get("total", 9)
        return {
            "ready": False,
            "reason": f"Server starting — {msg} (step {step}/{total})",
            "code": "E_STARTING",
            "status": 503,
        }

    # Phase is ready but model isn't materialized — still loading in background
    return {
        "ready": False,
        "reason": "Model still loading — please wait.",
        "code": "E_MODEL_LOADING",
        "status": 503,
    }


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    return max(1, len(text) // 4)


# Budget for the injected RAG block (card cad8ccf0). Measured 2026-10-24:
# query(prompt, 5) returned 15,228 chars (~4k tokens) from 3-4KB chunks; an
# uncut dump makes prefill alone exceed the 120s generation timeout (0 tokens
# streamed). ~2000 chars ≈ 500 tokens keeps first-token ~20s worst-case
# (8.7s measured @196 tok; prefill attention scales ~quadratically).
_RAG_CONTEXT_MAX_CHARS = 2000

# Empty registry for the overflow ladder's degraded rungs (cards
# 20261205_073413 / 20261205_074010): ``render_tool_contract([])`` returns
# "" by contract — no tools, no contract, no prompt pollution — so passing
# this keeps ONE agentic code path while the contract vanishes from the
# system message.
_NO_TOOL_CONTRACT = ToolRegistry(register_defaults=False)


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
        # Budget is split evenly across passages: ragsvc chunks are ~3KB, so a
        # single global slice would keep only the first passage and starve the
        # rest. Splitting preserves retrieval diversity (all ranks visible).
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
    defeats cross-turn KV reuse — ``_resolve_kv_state`` and ``PrefixCache``
    both match on prefix tokens, so a changing head re-prefills the whole
    prompt (measured: 43.0 s cold vs 1.26 s warm on a 482-token prompt).

    Retrieval results, learned facts and RAG blocks are all per-turn by
    nature, so they belong at the tail: the head stays byte-identical per
    session and the facts still reach the model in the same request.

    Mutates and returns ``messages``. Handles both string content and the
    multi-part list content used for image requests.
    """
    if not block:
        return messages

    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") != "user":
            continue
        content = messages[i].get("content")
        if isinstance(content, list):
            content.append({"type": "text", "text": block})
        else:
            base = content if isinstance(content, str) else str(content or "")
            messages[i]["content"] = f"{base}\n\n{block}" if base.strip() else block
        return messages
    return messages


_memory_pressure_cache: str | None = None
_memory_pressure_cache_ts: float = 0.0
_memory_pressure_lock = threading.Lock()


def _check_memory_pressure() -> str | None:
    """Return an error message if system memory is critically low, else None.

    Delegates to MemoryPressureMonitor (the single source of truth for
    pressure thresholds and cleanup). Caches the result for 2 seconds
    to avoid repeated monitor checks during burst requests.
    """
    global _memory_pressure_cache, _memory_pressure_cache_ts
    now = time.time()
    with _memory_pressure_lock:
        if _memory_pressure_cache is not None and now - _memory_pressure_cache_ts < 2.0:
            return _memory_pressure_cache if _memory_pressure_cache else None
    try:
        from domain.infrastructure.memory_pressure import (
            PressureLevel,
            get_memory_pressure_monitor,
        )

        monitor = get_memory_pressure_monitor()
        level = monitor.check()
        if level == PressureLevel.EMERGENCY:
            # Report the sample that TRIGGERED the classification, never a
            # fresh one. Re-reading psutil here printed "System memory at 56%"
            # at 10:50:19 for a refusal classified on a 96.1% sample at
            # 10:49:10 — a message that contradicted the very block it
            # explained (journal, 2026-11-01).
            reading = monitor.last_reading or {}
            percent = reading.get("percent")
            if percent is None:
                import psutil

                percent = psutil.virtual_memory().percent
            result = (
                f"System memory at {percent:.0f}% — too low for safe inference. "
                "Free some memory and retry."
            )
            with _memory_pressure_lock:
                _memory_pressure_cache = result
                _memory_pressure_cache_ts = now
            return result
    except ImportError:
        logger.debug("Memory pressure module not available")
    except Exception as exc:
        logger.warning("Memory pressure check failed: %s", exc)
    with _memory_pressure_lock:
        _memory_pressure_cache = ""
        _memory_pressure_cache_ts = now
    return None


class CreateSessionRequest(BaseModel):
    """Schema for creating a new chat session."""

    session_id: str | None = None
    name: str | None = Field(None, max_length=200)
    model: str | None = None


class AppScopeDelta(BaseModel):
    """Per-conversation configuration delta — the mini-app's own settings.

    Pydantic twin of ``domain.inference.app_scope.AppScope`` (the frozen
    domain value object; ``tests/test_app_scope.py`` pins field parity
    between the two). Persisted wholesale on the session record under
    ``scope`` via ``PUT /chat/sessions/{id}``; ``None`` on any field means
    "unset — inherit the layer below" (presence-based, never value-based).
    Bounds mirror ``ChatRequest`` so a delta can never hold a value the wire
    would reject.
    """

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    repetition_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=2048)
    system_prompt: str | None = Field(default=None, max_length=100000)
    knowledge: list[str] | None = Field(default=None, max_length=100)
    use_context_core: bool | None = None
    use_rag: bool | None = None


class UpsertSessionRequest(BaseModel):
    """Schema for updating session metadata."""

    name: str | None = Field(None, max_length=200)
    archived: bool | None = None
    starred: bool | None = None
    pinned: bool | None = None
    scope: AppScopeDelta | None = None
    """Conversation AppScope delta — replaces the stored delta wholesale."""


class BranchSessionRequest(BaseModel):
    """Schema for branching a session at a message index.

    Server-side messages carry no ids (`MessageData` is role+content), so the
    branch point is the position in the ordered list.
    """

    from_index: int
    name: str | None = Field(None, max_length=200)


class SessionModel(BaseModel):
    """One row of GET /chat/sessions — the session-metadata index contract.

    Single source of truth for the wire shape of a session row: the
    ``chat.sessions.list`` descriptor's ``result`` schema and the generated TS
    ``SessionMeta`` interface both derive from this model
    (``scripts/gen_ts_contracts.py``). Mirrors
    ``InferenceRouter._build_session_metadata_index`` output — exactly these
    keys, always present. ``extra="allow"`` so indexed rows may grow
    without breaking consumers.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    created_at: str
    updated_at: str
    message_count: int
    scope: AppScopeDelta | None = None
    """This conversation's AppScope delta (``None`` = inherits global only)."""


# Chat-surface wire contracts now live in a neutral home (schemas/chat) so the
# chat router no longer imports this router. Re-exported here for backwards
# compatibility with existing importers (mobile BFF, tests).
from schemas.chat import (  # noqa: E402
    ChatControlRequest,
    ChatRequest,
    ChatResponse,
    Message,
)

from domain.inference.app_scope import (  # noqa: E402
    apply_scope,
    resolve_scope,
)
from domain.inference.engine import (  # noqa: E402
    TurnEvent,
    TurnRequest,
    TurnResult,
    fold,
    register_chat_engine,
)

# The kernel-appended image markdown (agentic_stream's attachment append:
# ``\n\n![alt](data:image/…;base64,…)``) rides the token stream so cache and
# history keep the image. Memory/ingest must not see the blob, so the clean
# pre-append text is this pattern stripped off the collected stream.
_ATTACH_MD = re.compile(r"\n\n!\[[^\]]*\]\(data:image/[^)]*\)")

# In-memory store for pending control requests per session
_chat_control_store: dict[str, dict] = {}
_chat_control_lock = threading.Lock()
_CHAT_CONTROL_TTL = 300  # 5 minutes


async def _apply_consciousness_reflection(messages: list, corr_id: str) -> list:
    """CONSCIOUSNESS_PROC — attach the reflection narrative as tail context.

    Pulls ``engine.reflect(apply=False)`` (propose-only: never commits belief
    deltas) and hands the narrative to ConsciousnessProcessor, which attaches
    it to the LAST user turn — after the question, framed as context. It used
    to prepend as a system message, where it outranked the question and the
    0.5B model answered the narrative instead of the user (card
    20261114_092948). Advisory by design: a disabled engine, an empty
    narrative, or ANY failure skips injection and returns messages unchanged
    (try/except skip — chat never errors on reflection).
    """
    try:
        from domain.core import get_consciousness

        ce = get_consciousness()
        if not ce.config.is_enabled():
            return messages
        narrative = ce.reflect(apply=False).narrative
        if not (narrative or "").strip():
            return messages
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


def get_chat_control(session_id: str) -> dict | None:
    """Get and consume pending control for a session."""
    with _chat_control_lock:
        entry = _chat_control_store.pop(session_id, None)
        if entry and time.time() - entry.get("_ts", 0) > _CHAT_CONTROL_TTL:
            return None
        return entry


def set_chat_control(session_id: str, control: dict) -> None:
    """Set pending control for a session."""
    import time as _time

    with _chat_control_lock:
        control["_ts"] = _time.time()
        _chat_control_store[session_id] = control
        # Evict expired entries
        if len(_chat_control_store) > 100:
            now = _time.time()
            expired = [
                k
                for k, v in _chat_control_store.items()
                if now - v.get("_ts", 0) > _CHAT_CONTROL_TTL
            ]
            for k in expired:
                del _chat_control_store[k]


class ContextInspectorResponse(BaseModel):
    system_prompt: str
    session_messages: list[dict]
    working_memory: list[dict]
    semantic_keys: list[str]
    episodic_count: int
    sensory_buffer_size: int
    last_frame: dict | None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=50000)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.85, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=500)
    repetition_penalty: float = Field(default=1.15, ge=0.5, le=2.0)
    model: str = "qwen2.5-0.5b-instruct"
    response_format: str | None = Field(default=None, description='"text" or "json"')


class GenerateResponse(BaseModel):
    text: str
    model: str
    tokens_generated: int = 0


# ── Pure module-level helpers (no instance state) ──


def _count_tokens(text: str, server_state) -> int:
    """Count real tokens — thin delegate to the shared recording seam."""
    return count_tokens(text, state=server_state)


def _extract_user_message(messages: list[Message]) -> str | None:
    """Extract the last user message from conversation."""
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content or None
    return None


_META_WEIGHT_CACHE: dict[str, tuple[float, dict]] = {}
_META_WEIGHT_CACHE_TTL = 5.0  # seconds
_META_WEIGHT_CACHE_LOCK = threading.Lock()

# SCHEMA bounds only — what the wire accepts (GenerateRequest Field
# constraints: :temperature ge=0 le=2, :top_p ge=0 le=1, :top_k ge=0 le=500,
# :repetition_penalty ge=0.5 le=2). Nudged values are clamped here so a
# feedback-derived adjustment can never push a defaulted param outside the
# schema the request itself is validated against (drift-gated by
# tests/test_meta_weights_clamp.py).
#
# This is NOT the generation-safety bound (card 20261101_182428): schema
# validity and generation safety are different facts written twice at one
# seam. rep 0.5 is schema-valid and actively REWARDS repetition — safety
# lives in ONE place, ``domain.feedback.SAFE_BAND``, applied to every
# feedback-moved value in the merge loop below (cache hit or not).
_SCHEMA_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0.0, 500.0),
    "repetition_penalty": (0.5, 2.0),
}


# Feedback must steer *context*, not sampling. `domain/context` owns that:
# TraitWeightsConfig is clamped to [0,1] by construction and its managers
# render prompt text, which is readable and reversible per request. This
# sampler-side nudge duplicates that responsibility one layer down, where an
# unbounded integrator turned 473 thumbs-up into `repetition_penalty 0.8` —
# a value that REWARDS already-emitted tokens, so a finished answer replayed
# until `max_tokens` (card 20261102_001621). Off by default; set
# SLO_META_WEIGHT_NUDGE=1 to restore the old behaviour while the context path
# is measured.
_META_WEIGHT_NUDGE_ENV = "SLO_META_WEIGHT_NUDGE"
_META_WEIGHT_NUDGE_DEFAULT = "0"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _meta_weight_nudge_enabled() -> bool:
    """Whether feedback may still move sampling parameters."""
    return (
        os.environ.get(_META_WEIGHT_NUDGE_ENV, _META_WEIGHT_NUDGE_DEFAULT).strip().lower()
        in _TRUTHY
    )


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

    Looks up similar past messages in the feedback database and derives a
    *nudge* -- the distance from the neutral baseline -- for temperature,
    top_p, top_k and repetition_penalty. Nudges are cached for 5 seconds to
    avoid repeated similarity searches.

    `explicit` names the parameters the caller actually sent (pydantic request
    models pass `model_fields_set`). Those pass through verbatim: a
    server-side heuristic may only move parameters the caller left at their
    default, because an explicitly-set value is user intent and outranks a
    derived one.

    Returns a dict of parameters to pass to the provider. Non-explicit
    params that feedback moved are clamped into ``domain.feedback.SAFE_BAND``
    (the one generation-safe bounds authority, card 20261101_182428) before
    the schema clamp — so a cache-hit or unbanded nudge can never restore
    the repetition-loop hazard the band exists to prevent.

    Disabled by default: ``SLO_META_WEIGHT_NUDGE=0`` returns the caller's
    parameters untouched. Feedback steering belongs to the context stack
    (``domain/context`` trait weights -> ``ContextCore`` -> prompt), where the
    space is bounded [0,1] and the effect is readable text rather than a
    sampler corner every request inherits. Set the env var to ``1`` to restore
    the sampler-side nudge for A/B measurement.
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

    # The cache holds the NUDGE, never the merged result. The nudge depends
    # only on the message and user, while the merge depends on which fields
    # THIS request set explicitly -- caching merged output would leak one
    # request's explicit set into another's.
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
                    safe_audit_log(
                        "inference.meta_weight_cache_clear",
                        resource="meta_weight_cache",
                        detail=f"entries_cleared={len(_META_WEIGHT_CACHE)}",
                    )
                    _META_WEIGHT_CACHE.clear()
        except Exception as e:
            logger.debug("Meta-weight adjustment failed: %s", e)
            nudge = {}  # no signal -- the request's own values stand

    merged: dict[str, float] = {}
    for param, value in requested.items():
        if param in explicit:
            # Explicit user intent: pydantic already validated it against the
            # request schema — pass through verbatim.
            merged[param] = value
            continue
        n = nudge.get(param, 0)
        nudged = value + n
        if n:
            # Generation safety at the USE seam (card 20261101_182428): the
            # band must hold for every path a nudge can arrive on — a cache
            # hit, a mock, an unbanded producer — not just inside
            # get_adjustment(). Two rules:
            #   base inside the band  -> the merged value is clamped into it;
            #   base outside the band -> the caller (scope/global config)
            #     chose a value feedback may not touch: feedback ABSTAINS
            #     rather than dragging a user-configured value around.
            # n == 0 (no feedback signal) never bands: a silent feedback
            # layer must not clamp user configuration at all.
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
            "Knowledge enrichment failed: %s", e, extra={"tag": "INF", "context": {"error": str(e)}}
        )
        return {"facts": [], "source": "error", "topics": [], "error": str(e)}


async def _build_context_frame(
    ctx_core: Any,
    session_id: str,
    user_msg: str,
    corr_id: str,
) -> tuple[Any, dict]:
    """Build context frame from ContextCore. Returns (frame, context_info)."""
    context_info: dict = {}
    frame = None

    # Retrieval *layers* need facts; the frame itself does not. Trait-weight
    # steering rides the same frame (``ContextFrame.system_extra``), so
    # skipping the build whenever the knowledge store was empty is exactly how
    # feedback -> prompt stayed decorative: on a fresh install the store has
    # zero facts, so ``_apply_managers`` never ran. Build the frame every turn
    # and switch only the expensive layers off.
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
        logger.warning(
            "CHAT_PIPELINE corr=%s step=CONTEXTCORE_BUILD timeout=5.0s",
            corr_id,
        )
        frame = None

    if frame is not None:
        context_info = {
            "layers": [l.layer_type for l in frame.layers],
            "total_tokens": frame.total_tokens,
            "max_tokens": frame.max_tokens,
            "system_extra_chars": len(frame.system_extra),
        }

    return frame, context_info


# ── In-memory session search index ──────────────────────────────────────────


# SessionSearchIndex was extracted to domain/search/session_index.py so
# the system-wide search SessionsAdapter shares this same index — one
# cache over the session corpus, not two. Legacy contract unchanged:
# _search_sessions_sync below still backs GET /chat/sessions/search.
from domain.search.session_index import get_session_index  # noqa: E402

_session_search_index = get_session_index()


def _search_sessions_sync(q: str, limit: int) -> list:
    """Full-text search across session files using in-memory index."""
    return _session_search_index.search(q, limit)


# ── FileRepository-backed session store ──
from domain.infrastructure.repository import FileRepository, Serializer


class _SessionDictSerializer(Serializer[dict]):
    """JSON serializer for session dict data."""

    _REQUIRED_KEYS = {"id", "messages"}

    def serialize(self, obj: dict) -> dict:
        if not isinstance(obj, dict):
            raise ValueError(f"Session must be a dict, got {type(obj).__name__}")
        result = dict(obj)
        if "id" not in result:
            result["id"] = str(uuid.uuid4())
        if "messages" not in result:
            result["messages"] = []
        return result

    def deserialize(self, data: dict) -> dict:
        if not isinstance(data, dict):
            raise ValueError(f"Session data must be a dict, got {type(data).__name__}")
        result = dict(data)
        if "id" not in result:
            result["id"] = str(uuid.uuid4())
        if "messages" not in result:
            result["messages"] = []
        return result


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


def _run_post_gen_tasks(
    full_response: str,
    user_msg: str,
    session_id: str,
    start_time: datetime.datetime,
    req: TurnRequest,
    ctx_core: Any,
    bg_tasks_lock: Any,
    bg_tasks: Any,
    bg_tasks_discard: Any,
    corr_id: str,
) -> dict[str, Any]:
    """Launch fire-and-forget background tasks after chat generation completes.

    Returns the consciousness post-process result for the caller to surface
    as a CONSCIOUSNESS SSE event.
    """
    import state as _pgs_state

    from domain.cognition import get_rag_service as _pgs_rag

    duration_ms = int((datetime.datetime.now() - start_time).total_seconds() * 1000)
    tokens = count_tokens(full_response, state=_pgs_state)

    def _track(task_name):
        def _cb(fut):
            try:
                fut.result()
            except Exception as e:
                logger.debug("Post-gen task %s failed: %s", task_name, e)

        return _cb

    # RAG verification
    if req.use_rag and full_response.strip():
        try:
            rag_svc = _pgs_rag()
            if rag_svc.stats().get("total_chunks", 0) > 0:
                t = asyncio.create_task(
                    asyncio.to_thread(rag_svc.verify_and_ground, full_response, user_msg or "")
                )
                with bg_tasks_lock:
                    bg_tasks.add(t)
                t.add_done_callback(bg_tasks_discard)
        except Exception as e:
            logger.debug("RAG verification skipped: %s", e)

    # Conversation capture
    try:
        t = asyncio.create_task(
            asyncio.to_thread(
                capture,
                user_msg or "",
                full_response,
                model=_pgs_state.model_type or req.model,
                tokens_generated=tokens,
                elapsed_ms=duration_ms,
                temperature=req.temperature,
                meta={"session_id": session_id},
            )
        )
        with bg_tasks_lock:
            bg_tasks.add(t)
        t.add_done_callback(bg_tasks_discard)
    except Exception as e:
        logger.warning("Failed to capture conversation: %s", e)

    # Response tracking
    try:
        tracker = get_response_tracker()
        t = asyncio.create_task(
            asyncio.to_thread(
                tracker.log,
                user_message=user_msg or "",
                assistant_response=full_response,
                model=req.model,
                config={"temperature": req.temperature, "max_tokens": req.max_tokens},
                session_id=session_id,
                user_id=req.user_id or "default",
                tokens_generated=tokens,
                duration_ms=duration_ms,
                has_images=bool(req.images),
            )
        )
        with bg_tasks_lock:
            bg_tasks.add(t)
        t.add_done_callback(bg_tasks_discard)
    except Exception as e:
        logger.warning("ResponseTracker.log failed: %s", e)

    # Inference metrics — whole-turn clock: the chat handler does not plumb
    # the decode window this far (clock rule, card 20261119_132133).
    record(
        tokens=tokens,
        elapsed_ms=duration_ms,
        model=_pgs_state.model_type or req.model,
    )

    # ContextCore response
    if ctx_core and req.use_context_core:
        try:
            ctx_core.add_response(full_response, model=req.model)
        except Exception as e:
            logger.warning("ContextCore.add_response failed: %s", e)

    # Continual learner ingest
    try:
        t = asyncio.create_task(
            asyncio.to_thread(get_learner().ingest_conversation, [(user_msg, full_response)])
        )
        with bg_tasks_lock:
            bg_tasks.add(t)
        t.add_done_callback(bg_tasks_discard)
    except Exception as e:
        logger.warning("Continual learner ingest failed: %s", e)

    # Entity extraction
    try:
        t = asyncio.create_task(extract_and_store(user_msg or "", full_response))
        with bg_tasks_lock:
            bg_tasks.add(t)
        t.add_done_callback(bg_tasks_discard)
    except Exception as e:
        logger.warning("Entity extraction failed: %s", e)

    # Consciousness post-processing (narrative surfaced by the caller).
    # Same use_consciousness gate as the pre-gen narrative: a bare probe must
    # not ingest its exchange into the episode store nor surface a reflection.
    if not req.use_consciousness:
        return {"narrative": "", "level": 0}
    return _consciousness_post_process(user_msg, full_response)


class InferenceRouter:
    """OOP-style router for inference, chat, sessions, and context endpoints."""

    def __init__(self):
        self.router = APIRouter(prefix="", tags=["inference"])

        self._BG_TASKS: set = set()
        self._bg_tasks_lock = threading.Lock()

        _SESSIONS_DIR = Path(__file__).parent.parent.parent.parent / "data" / "chat_sessions"
        self._SESSIONS_DIR = _SESSIONS_DIR

        _VOICE_DIR = Path(__file__).parent.parent.parent.parent / "data" / "voice_messages"
        self._VOICE_DIR = _VOICE_DIR

        self._dirs_created = False

        self._session_repo = FileRepository[dict](
            directory=str(self._SESSIONS_DIR),
            serializer=_SessionDictSerializer(),
            key_suffix=".json",
        )

        self._session_cache: list | None = None
        self._session_cache_ts: float = 0
        self._session_cache_ttl = 5.0

        # The metadata index is a full rescan of every session JSON header
        # (~1900 files = 0.13-0.21s measured), so it gets its own longer
        # TTL: fresh-enough for the sessions list, cheap enough not to show
        # up in the /bootstrap fan-out every 5s. Writes still invalidate it
        # (see the `_session_metadata_cache = None` call sites), so freshness
        # after create/delete/rename stays event-driven, not timer-driven.
        self._session_metadata_ttl = 60.0
        self._session_metadata_cache: list | None = None
        self._session_metadata_cache_ts: float = 0

        self._session_memory_cache: dict[str, dict] = {}
        self._SESSION_CACHE_MAX = 500
        self._session_deleted: set[str] = set()
        self._session_dirty: set[str] = set()

        self._context_core = None
        self._vector_store_ref = None

        self._background_flush_task: asyncio.Task | None = None

        self._register_routes()

    def _bg_tasks_lock_discard(self, task: asyncio.Task) -> None:
        """Thread-safe discard callback for background tasks."""
        with self._bg_tasks_lock:
            self._BG_TASKS.discard(task)

    def _ensure_dirs(self):
        """Create session/voice directories on first access (lazy)."""
        if self._dirs_created:
            return
        self._SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        self._VOICE_DIR.mkdir(parents=True, exist_ok=True)
        self._dirs_created = True

    # ── Internal helpers ──

    def _session_cache_put(self, session_id: str, data: dict) -> None:
        if (
            len(self._session_memory_cache) >= self._SESSION_CACHE_MAX
            and session_id not in self._session_memory_cache
        ):
            oldest = next(iter(self._session_memory_cache))
            del self._session_memory_cache[oldest]
        self._session_memory_cache[session_id] = data

    def _get_context_core(self):
        if self._context_core is None:
            try:
                from domain.infrastructure.context_core import get_context_core

                self._context_core = get_context_core()
            except ImportError:
                return None
            # Connect the trait-weight steering path (feedback -> trait
            # weights -> managers -> ContextCore). It was designed and never
            # wired: set_managers() had only test callers, so the frame
            # carried no steering while a duplicate sampler-side integrator
            # did run (card 20261103_071231). Fail-open — context steering is
            # an enhancement, never a precondition for inference.
            try:
                from domain.context import ensure_managers

                attached = ensure_managers(self._context_core)
                if attached:
                    logger.info(
                        "ContextCore managers attached: %s",
                        ",".join(sorted(attached)),
                        extra={"tag": "INF"},
                    )
            except Exception as e:
                logger.warning("Context manager wiring failed: %s", e)
        if (
            self._context_core
            and self._vector_store_ref
            and self._context_core._vector_store is None
        ):
            try:
                from domain.inference import simple_embed

                self._context_core.set_vector_store(self._vector_store_ref, simple_embed)
            except Exception as e:
                logger.warning("Vector store connection failed: %s", e)
        return self._context_core

    def set_vector_store_ref(self, store) -> dict:
        """set_vector_store_ref."""
        self._vector_store_ref = store
        return {"status": "ok"}

    def _load_session_from_disk(self, session_id: str) -> dict:
        data = self._session_repo.get(session_id)
        if data is not None:
            return data
        return {
            "id": session_id,
            "messages": [],
            "created_at": datetime.datetime.now().isoformat(),
            "updated_at": datetime.datetime.now().isoformat(),
        }

    def _get_session(self, session_id: str) -> dict:
        self._start_background_flush()
        if session_id in self._session_memory_cache:
            return self._session_memory_cache[session_id]
        data = self._load_session_from_disk(session_id)
        self._session_cache_put(session_id, data)
        return data

    def _save_session(self, session_id: str, data: dict) -> None:
        self._session_cache = None
        # New/updated sessions must show up in /chat/sessions immediately;
        # the metadata index reads files, so invalidate it with the cache.
        self._session_metadata_cache = None
        data["updated_at"] = datetime.datetime.now().isoformat()
        self._session_cache_put(session_id, data)
        self._session_dirty.add(session_id)

    async def _flush_session_to_disk(self, session_id: str) -> None:
        data = self._session_memory_cache.get(session_id)
        if data is None:
            self._session_dirty.discard(session_id)
            return
        data_copy = json.loads(json.dumps(data))
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._session_repo.save, session_id, data_copy)
            self._session_dirty.discard(session_id)
        except Exception as exc:
            logger.warning(
                "Disk write failed for session %s: %s — will retry on next flush",
                session_id,
                exc,
                extra={"tag": "REQ"},
            )

    async def flush_dirty_sessions(self) -> int:
        try:
            """flush_dirty_sessions."""
            dirty = list(self._session_dirty)
            if not dirty:
                return 0
            await asyncio.gather(
                *[self._flush_session_to_disk(sid) for sid in dirty], return_exceptions=True
            )
            return len(dirty)

        except Exception as e:
            classify_and_raise(e, source="inference.flush_dirty_sessions")

    def _start_background_flush(self) -> None:
        if self._background_flush_task is not None and not self._background_flush_task.done():
            return

        async def _flush_loop():
            while True:
                await asyncio.sleep(10)
                try:
                    await self.flush_dirty_sessions()
                except Exception as e:
                    logger.warning("Background session flush failed: %s", e)

        try:
            self._background_flush_task = asyncio.create_task(_flush_loop())
        except RuntimeError as e:
            logger.warning("Failed to start background session flush: %s", e, extra={"tag": "REQ"})

    @staticmethod
    def _derive_session_name(messages: list, fallback: str) -> str:
        """Derive a session title from the first message line.

        One deliberate rule for every listing surface: the FIRST message's
        first line (the user-authored topic), truncated to 60 chars — not the
        conversation tail. The frontend sanitizes whatever arrives; direct
        API consumers (mobile) read this shape as-is.
        """
        if messages:
            first = str(messages[0].get("content") or "").split("\n")[0][:60].strip()
            if first:
                return first
        return fallback

    def _build_session_metadata_index(self) -> list:
        """Build a lightweight metadata index without loading full message content.

        Reads only the first 4KB of each file to extract id, name, updated_at,
        created_at, and message_count. Falls back to full read if partial parse fails.
        """
        self._ensure_dirs()
        now = time.time()
        if (
            self._session_metadata_cache is not None
            and now - self._session_metadata_cache_ts < self._session_metadata_ttl
        ):
            return self._session_metadata_cache

        metadata = []
        for sdir in [self._SESSIONS_DIR, self._SESSIONS_DIR.parent / "conversations"]:
            if not sdir.is_dir():
                continue
            for f in sdir.glob("*.json"):
                try:
                    with open(f) as fh:
                        raw = fh.read(4096)
                    if not raw.strip():
                        continue
                    # Partial-header fast path; >4KB sessions truncate the
                    # prefix, so fall back to a full read (the docstring's
                    # promised fallback) instead of silently dropping the
                    # session from the listing.
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        with open(f) as fh:
                            raw = fh.read()
                        if not raw.strip():
                            continue
                        data = json.loads(raw)
                    # session_id first: _SessionDictSerializer injects a random
                    # "id" when absent, which would diverge from the filename
                    # (the canonical repo key _build_session_cache exposes).
                    sid = data.get("session_id") or f.stem
                    messages = data.get("messages", [])
                    name = data.get("name") or self._derive_session_name(messages, sid)
                    msg_count = len(messages)
                    metadata.append(
                        {
                            "id": sid,
                            "name": name,
                            "created_at": data.get("created_at") or "",
                            "updated_at": data.get("updated_at", "") or data.get("created_at", ""),
                            "message_count": msg_count,
                            "scope": data.get("scope"),
                        }
                    )
                except (json.JSONDecodeError, OSError):
                    continue

        metadata.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        self._session_metadata_cache = metadata
        self._session_metadata_cache_ts = now
        return metadata

    def _build_session_cache(self) -> list:
        now = time.time()
        if (
            self._session_cache is not None
            and now - self._session_cache_ts < self._session_cache_ttl
        ):
            return self._session_cache
        sessions = []
        for sid in self._session_repo.keys():
            data = self._session_repo.get(sid)
            if data is None:
                continue
            data["id"] = sid
            data.pop("session_id", None)
            if not data.get("name"):
                data["name"] = self._derive_session_name(data.get("messages", []), sid)
            if not data.get("updated_at"):
                data["updated_at"] = data.get("created_at") or datetime.datetime.now().isoformat()
            sessions.append(data)
        sessions.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        self._session_cache = sessions
        self._session_cache_ts = now
        return sessions

    # ── Route handlers ──

    async def generate(
        self, req: GenerateRequest, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> GenerateResponse:
        """generate."""

        import state as _gen_state

        ms = _get_model_status()
        if not ms["ready"]:
            raise_error(
                ms["reason"],
                ms["code"],
                status_code=ms["status"],
            )

        mem_err = _check_memory_pressure()
        if mem_err:
            raise_error(mem_err, "E_MEMORY_PRESSURE", status_code=503)

        provider = get_provider("default")
        if provider is None:
            raise_error(
                "No provider available — load a model first", "E_INFRA_REGISTRY", status_code=503
            )

        prompt_text = req.prompt
        if req.response_format == "json":
            prompt_text = (
                f"{req.prompt}\n\n"
                "Respond ONLY with valid JSON. No markdown, no explanation, no code fences."
            )
        provider_messages = [{"role": "user", "content": prompt_text}]

        # Cognitive reasoning context injection from SloEngine
        try:
            import state as _gen_state2

            soul_engine = _gen_state2.soul_engine
            if soul_engine and soul_engine._soul:
                reasoning_text = soul_engine._build_reasoning_chain_text(req.prompt)
                if reasoning_text.strip():
                    provider_messages.insert(0, {"role": "system", "content": reasoning_text})
        except Exception:
            pass

        try:
            _t0 = time.monotonic()
            gen_params = _apply_meta_weights(
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                user_message=req.prompt,
                explicit=req.model_fields_set,
            )

            import state as _gen_state

            _coalescer = get_coalescer()
            _coalesce_key = _coalescer.hash(
                provider_messages, gen_params, req.max_new_tokens, _gen_state.model_type
            )
            existing = await _coalescer.start(_coalesce_key)
            if existing is not None:
                await existing.event.wait()
                if existing.error is not None:
                    raise existing.error
                result = existing.result
                tokens = _count_tokens(result, _gen_state)
                actual_model = _gen_state.model_type or req.model
                return GenerateResponse(text=result, model=actual_model, tokens_generated=tokens)

            result = await provider.chat(
                provider_messages,
                max_tokens=req.max_new_tokens,
                **gen_params,
            )
            logger.debug(
                "generate handler",
                extra={
                    "tag": "INFO",
                    "context": {
                        "provider": getattr(provider, "_text_name", type(provider).__name__),
                        "elapsed_ms": round((time.monotonic() - _t0) * 1000, 1),
                        "result": str(result)[:80],
                    },
                },
            )
            tokens = _count_tokens(result, _gen_state)
            actual_model = _gen_state.model_type or req.model
            record(
                tokens=tokens,
                elapsed_ms=round((time.monotonic() - _t0) * 1000, 1),
                model=actual_model,
            )
            try:
                capture(
                    req.prompt,
                    result,
                    model=actual_model,
                    tokens_generated=tokens,
                    elapsed_ms=(time.monotonic() - _t0) * 1000,
                    temperature=gen_params["temperature"],
                )
            except Exception as e:
                logger.warning("Failed to capture conversation: %s", e)
            await _coalescer.complete(_coalesce_key, result)
            return GenerateResponse(text=result, model=actual_model, tokens_generated=tokens)
        except Exception as e:
            try:
                await _coalescer.complete_error(_coalesce_key, e)
            except Exception as coalescer_err:
                logger.debug("Coalescer error cleanup failed: %s", coalescer_err)
            logger.warning("Generate failed: %s", e, extra={"tag": "INF"})
            classify_and_raise(e, source="generate")

    async def generate_stream(
        self,
        req: GenerateRequest,
        request: Request,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> StreamingResponse:
        """generate_stream."""
        import state as _stream_state

        ms = _get_model_status()
        if not ms["ready"]:

            async def error_stream() -> AsyncIterator[str]:
                """error_stream."""
                yield sse_error(
                    "generate",
                    "IDLE",
                    ms["reason"],
                    code=ms["code"],
                    http_status=ms["status"],
                )

            return StreamingResponse(error_stream(), media_type="text/event-stream")

        mem_err = _check_memory_pressure()
        if mem_err:

            async def oom_stream() -> AsyncIterator[str]:
                yield sse_error(
                    "generate", "IDLE", mem_err, code="E_MEMORY_PRESSURE", http_status=503
                )

            return StreamingResponse(oom_stream(), media_type="text/event-stream")

        async def generate() -> AsyncIterator[str]:
            """generate."""
            _gen_corr_id = f"gen-{int(time.time() * 1000) % 100000}"

            provider = get_provider("default")
            if provider is None:
                yield sse_error(
                    "generate",
                    "IDLE",
                    "No provider available — load a model first",
                    code="E_INFRA_REGISTRY",
                    http_status=503,
                )
                return

            cancel_event = threading.Event()
            _mgr = get_cancel_manager()
            _op_id = _mgr.register(
                OpType.INFERENCE,
                f"generate:{req.prompt[:40]}",
                cancel_fn=lambda: cancel_event.set(),
            )
            _mgr.start(_op_id)

            prompt_text = req.prompt
            if req.response_format == "json":
                prompt_text = (
                    f"{req.prompt}\n\n"
                    "Respond ONLY with valid JSON. No markdown, no explanation, no code fences."
                )
            provider_messages = [{"role": "user", "content": prompt_text}]

            # Cognitive reasoning context injection from SloEngine
            try:
                soul_engine = _stream_state.soul_engine
                if soul_engine and soul_engine._soul:
                    reasoning_text = soul_engine._build_reasoning_chain_text(req.prompt)
                    if reasoning_text.strip():
                        provider_messages.insert(0, {"role": "system", "content": reasoning_text})
            except Exception:
                pass

            start = datetime.datetime.now()
            token_count = 0
            collected = []
            _token_gen_start = time.time()
            _max_token_wait_s = cfg.generate_timeout
            _heartbeat_interval_s = 10.0
            _last_heartbeat = time.time()
            _batch: list[str] = []
            _batch_start = time.time()
            _BATCH_MAX = 5
            _BATCH_INTERVAL_S = 0.005
            _token_count = 0
            _decode_start: float | None = None
            gen_params = _apply_meta_weights(
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                user_message=req.prompt,
                explicit=req.model_fields_set,
            )

            _coalescer = get_coalescer()
            _coalesce_key = _coalescer.hash(
                provider_messages, gen_params, req.max_new_tokens, _stream_state.model_type
            )
            _cache_lookup_t0 = time.monotonic()
            existing = await _coalescer.start(_coalesce_key)
            if existing is not None:
                await existing.event.wait()
                if existing.error is not None:
                    yield sse_error(
                        "generate",
                        "ERROR",
                        str(existing.error),
                        code="E_INFRA_GENERATION",
                        http_status=500,
                    )
                    return
                cached = existing.result or ""
                for chunk in _chunk_replay(cached):
                    yield sse_token("generate", chunk)
                _mgr.finish(_op_id)
                _hit_tokens = count_tokens(cached, state=_stream_state)
                # Cache hit: counted honestly, flagged cached so PR 1's window
                # excludes it — a replay performs no decode work.
                record(
                    tokens=_hit_tokens,
                    elapsed_ms=(time.monotonic() - _cache_lookup_t0) * 1000,
                    model=_stream_state.model_type or req.model,
                    cached=True,
                )
                yield sse_token(
                    "generate",
                    "",
                    done=True,
                    meta={"tokens": _hit_tokens, "cached": True},
                )
                return

            try:
                async for token in provider.chat_stream(
                    provider_messages,
                    max_tokens=req.max_new_tokens,
                    cancel_event=cancel_event,
                    **gen_params,
                ):
                    if cancel_event.is_set() or await request.is_disconnected():
                        cancel_event.set()
                        logger.info(
                            "Client disconnected from generate stream", extra={"tag": "INF"}
                        )
                        _mgr.finish(_op_id)
                        return
                    if token:
                        if _token_count == 0:
                            _decode_start = time.monotonic()
                            _first_token_ms = (time.time() - _token_gen_start) * 1000
                            logger.info(
                                "GEN_FIRST_TOKEN corr=%s after=%.1fms",
                                _gen_corr_id,
                                _first_token_ms,
                                extra={
                                    "tag": "INF",
                                    "context": {
                                        "corr": _gen_corr_id,
                                        "elapsed_ms": round(_first_token_ms, 1),
                                    },
                                },
                            )
                        _token_gen_start = time.time()
                        token_count += 1
                        _token_count += 1
                        collected.append(token)
                        _batch.append(token)
                        if (
                            _token_count == 1
                            or len(_batch) >= _BATCH_MAX
                            or (time.time() - _batch_start) >= _BATCH_INTERVAL_S
                        ):
                            yield sse_token("generate", "".join(_batch))
                            _batch = []
                            _batch_start = time.time()
                    else:
                        now = time.time()
                        if now - _last_heartbeat >= _heartbeat_interval_s:
                            yield ": heartbeat\n\n"
                            _last_heartbeat = now
                    elapsed_since_token = time.time() - _token_gen_start
                    if elapsed_since_token > _max_token_wait_s:
                        logger.warning(
                            "Generate stream stalled for %.1fs (limit=%.1fs) corr=%s",
                            elapsed_since_token,
                            _max_token_wait_s,
                            _gen_corr_id,
                            extra={
                                "tag": "INF",
                                "context": {
                                    "corr": _gen_corr_id,
                                    "elapsed_s": round(elapsed_since_token, 1),
                                    "limit_s": _max_token_wait_s,
                                },
                            },
                        )
                        cancel_event.set()
                        _mgr.finish(_op_id, "timeout")
                        yield sse_error(
                            "generate",
                            "TIMEOUT",
                            f"Generation stalled for {elapsed_since_token:.0f}s",
                            code="MODEL_TIMEOUT",
                            http_status=504,
                        )
                        return
                if _batch:
                    yield sse_token("generate", "".join(_batch))
                    _batch = []
            except Exception as e:
                try:
                    await _coalescer.complete_error(_coalesce_key, e)
                except Exception as coalescer_err:
                    logger.debug("Coalescer error cleanup failed: %s", coalescer_err)
                _mgr.finish(_op_id, str(e))
                logger.warning("Generate stream failed: %s", e, extra={"tag": "INF"})
                err_code = (
                    "E_MEMORY_PRESSURE"
                    if isinstance(e, RuntimeError) and "memory" in str(e).lower()
                    else "E_INFRA_GENERATION"
                )
                http_status = 503 if err_code == "E_MEMORY_PRESSURE" else 500
                yield sse_error("generate", "ERROR", str(e), code=err_code, http_status=http_status)
            elapsed = (datetime.datetime.now() - start).total_seconds() * 1000
            record(
                tokens=count_tokens("".join(collected), state=_stream_state),
                # Decode window: first token -> last (0 when nothing decoded).
                elapsed_ms=(time.monotonic() - _decode_start) * 1000
                if _decode_start is not None
                else 0.0,
                model=_stream_state.model_type or req.model,
            )
            try:
                capture(
                    req.prompt,
                    "".join(collected),
                    model=_stream_state.model_type or req.model,
                    tokens_generated=token_count,
                    elapsed_ms=elapsed,
                    temperature=gen_params["temperature"],
                )
            except Exception as e:
                logger.warning("Failed to capture conversation: %s", e)
            full_response = "".join(collected)
            await _coalescer.complete(_coalesce_key, full_response)
            _mgr.finish(_op_id)
            yield sse_token(
                "generate",
                "",
                done=True,
                meta={"tokens": token_count, "elapsed_ms": round(elapsed, 1)},
            )

        return StreamingResponse(generate(), media_type="text/event-stream")

    async def ws_generate(self, websocket: WebSocket) -> None:
        """WebSocket endpoint for real-time token streaming.

        Protocol:
          1. Client connects and sends auth message: {"api_key": "..."} or {"token": "..."}
          2. Server responds: {"status": "authenticated"} or {"status": "error", "error": "..."}
          3. Client sends generate requests: {"prompt": "...", "max_tokens": 100, "temperature": 0.8}
          4. Server streams tokens: {"token": "..."}
          5. Server sends completion: {"done": true, "status": "done", "text": "...full text"}
          6. Server sends error: {"status": "error", "error": "..."}
        """
        await websocket.accept()

        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            msg = json.loads(raw)
        except (TimeoutError, json.JSONDecodeError) as e:
            try:
                await websocket.send_json(
                    {"status": "error", "error": f"Invalid auth message: {e}"}
                )
            except Exception:
                pass
            await websocket.close()
            return

        api_key = msg.get("api_key") or msg.get("token")
        if not api_key:
            try:
                await websocket.send_json({"status": "error", "error": "Missing api_key or token"})
            except Exception:
                pass
            await websocket.close()
            return

        import os as _ws_os

        auth_required = _ws_os.environ.get("SLO_AUTH_REQUIRED", "false").lower() in (
            "true",
            "1",
            "yes",
        )

        if auth_required:
            from infrastructure.auth import get_jwt_auth

            jwt_auth = get_jwt_auth()
            try:
                jwt_auth.verify_token(api_key)
            except Exception:
                try:
                    await websocket.send_json({"status": "error", "error": "Invalid token"})
                except Exception:
                    pass
                await websocket.close()
                return
        else:
            from routers.settings import ApiKeyManager

            try:
                _key_mgr = ApiKeyManager()
                if not _key_mgr.validate(api_key):
                    try:
                        await websocket.send_json({"status": "error", "error": "Invalid API key"})
                    except Exception:
                        pass
                    await websocket.close()
                    return
            except Exception as e:
                logger.debug("API key validation skipped (manager unavailable): %s", e)

        try:
            await websocket.send_json({"status": "authenticated"})
        except Exception:
            return

        logger.info("WebSocket /ws/generate connected", extra={"tag": "INF"})

        while True:
            try:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
            except WebSocketDisconnect:
                logger.info("WebSocket /ws/generate disconnected", extra={"tag": "INF"})
                return
            except json.JSONDecodeError as e:
                try:
                    await websocket.send_json({"status": "error", "error": f"Invalid JSON: {e}"})
                except Exception:
                    return
                continue

            if msg.get("type") == "ping":
                try:
                    await websocket.send_json({"type": "pong"})
                except Exception:
                    return
                continue

            prompt = msg.get("prompt")
            if not prompt:
                try:
                    await websocket.send_json({"status": "error", "error": "Missing prompt field"})
                except Exception:
                    return
                continue

            max_tokens = msg.get("max_tokens", 256)
            temperature = msg.get("temperature", 0.7)
            top_p = msg.get("top_p", 0.85)
            top_k = msg.get("top_k", 40)
            repetition_penalty = msg.get("repetition_penalty", 1.15)

            import state as _ws_gen_state

            ms = _get_model_status()
            if not ms["ready"]:
                try:
                    await websocket.send_json(
                        {
                            "status": "error",
                            "error": ms["reason"],
                            "code": ms["code"],
                        }
                    )
                except Exception:
                    return
                continue

            mem_err = _check_memory_pressure()
            if mem_err:
                try:
                    await websocket.send_json({"status": "error", "error": mem_err})
                except Exception:
                    return
                continue

            provider = get_provider("default")
            if provider is None:
                try:
                    await websocket.send_json(
                        {
                            "status": "error",
                            "error": "No provider available — load a model first",
                        }
                    )
                except Exception:
                    return
                continue

            provider_messages = [{"role": "user", "content": prompt}]
            # A WebSocket frame carries no pydantic model, so a parameter is
            # "explicit" exactly when the client included it in the frame.
            _ws_explicit = {
                k for k in ("temperature", "top_p", "top_k", "repetition_penalty") if k in msg
            }
            gen_params = _apply_meta_weights(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                user_message=prompt,
                explicit=_ws_explicit,
            )

            collected: list[str] = []
            _ws_decode_start: float | None = None
            try:
                async for token in provider.chat_stream(
                    provider_messages,
                    max_tokens=max_tokens,
                    **gen_params,
                ):
                    if token:
                        if _ws_decode_start is None:
                            _ws_decode_start = time.monotonic()
                        collected.append(token)
                        try:
                            await websocket.send_json({"token": token})
                        except Exception:
                            logger.info(
                                "WebSocket client disconnected during stream", extra={"tag": "INF"}
                            )
                            return

                full_text = "".join(collected)
                try:
                    await websocket.send_json(
                        {
                            "done": True,
                            "status": "done",
                            "text": full_text,
                        }
                    )
                except Exception:
                    return

                token_count = _count_tokens(full_text, _ws_gen_state)
                actual_model = _ws_gen_state.model_type or msg.get("model", "default")
                record(
                    tokens=token_count,
                    # Decode window: first token -> last (0 when nothing decoded).
                    elapsed_ms=(time.monotonic() - _ws_decode_start) * 1000
                    if _ws_decode_start is not None
                    else 0.0,
                    model=actual_model,
                )
                try:
                    capture(
                        prompt,
                        full_text,
                        model=actual_model,
                        tokens_generated=token_count,
                        temperature=gen_params["temperature"],
                    )
                except Exception as e:
                    logger.warning("Failed to capture conversation: %s", e)

            except Exception as e:
                logger.warning("WebSocket generate failed: %s", e, extra={"tag": "INF"})
                try:
                    await websocket.send_json({"status": "error", "error": str(e)})
                except Exception:
                    return

    async def get_info(self) -> dict:
        try:
            """get_info."""
            import state as server_state
            from host_metrics import sample_host_metrics_async

            data = {
                "api_version": "1.0.0",
                "model": {
                    "type": server_state.model_type,
                    "loaded": server_state.model is not None or server_state.provider is not None,
                },
            }

            mrl = server_state.model_request_logger
            if mrl is not None:
                data["model"]["request_stats"] = mrl.get_stats()

            host = await sample_host_metrics_async()
            if host is not None:
                data["host"] = host

            cp = server_state.checkpoint
            if cp:
                data["model"].update(
                    {
                        "vocab_size": len(cp.get("stoi", {})) if isinstance(cp, dict) else 0,
                        "chars": len(cp.get("chars", [])) if isinstance(cp, dict) else 0,
                    }
                )

            se = server_state.soul_engine
            if se is not None and getattr(se, "is_loaded", False):
                data["soul_engine"] = se.get_stats()

            return data

        except Exception as e:
            classify_and_raise(e, source="inference.get_info")

    async def get_info_soul(self) -> dict:
        try:
            """get_info_soul."""
            import state as server_state

            cs = server_state.current_soul
            if not cs:
                return success_response(data={})
            soul_info = {}
            try:
                soul_info["soul"] = {
                    "name": cs.name if hasattr(cs, "name") else "",
                    "description": cs.description if hasattr(cs, "description") else "",
                    "integrity_hash": getattr(cs, "integrity_hash", ""),
                    "born_at": getattr(cs, "born_at", ""),
                    "tags": getattr(cs, "tags", []),
                    "certifications": getattr(cs, "certifications", []),
                }
            except Exception as e:
                logger.debug("Failed to build soul info: %s", e)
            return success_response(data=soul_info)

        except Exception as e:
            classify_and_raise(e, source="inference.get_info_soul")

    async def root(self) -> dict:
        try:
            """root — formal default response for GET /.

            Lists only endpoints actually registered by the inference router.
            """
            import state as server_state

            soul_name = None
            if server_state.soul_engine is not None and getattr(
                server_state.soul_engine, "slo", None
            ):
                soul_name = server_state.soul_engine.slo.name
            elif server_state.current_soul and hasattr(server_state.current_soul, "name"):
                soul_name = server_state.current_soul.name
            return success_response(
                data={
                    "name": "SloughGPT API",
                    "version": "1.0.0",
                    "status": "running",
                    "model": server_state.model_type,
                    "soul_loaded": soul_name,
                    "soul_engine_active": server_state.soul_engine is not None
                    and getattr(server_state.soul_engine, "is_loaded", False),
                    "endpoints": {
                        "inference": {
                            "generate": "/inference/generate (POST)",
                            "generate_stream": "/inference/generate/stream (POST)",
                            "generate_ws": "/ws/generate (WebSocket)",
                        },
                        "info": {
                            "info": "/info (GET)",
                            "info_soul": "/info/soul (GET)",
                        },
                        "chat": {
                            "tools": "/chat/tools (GET)",
                            "control": "/chat/control (POST)",
                            "sessions": "/chat/sessions (GET|POST)",
                            "session_current": "/chat/sessions/current (GET)",
                            "session_by_id": "/chat/sessions/{session_id} (GET|PUT|DELETE)",
                            "session_branch": "/chat/sessions/{session_id}/branch (POST)",
                            "session_lineage": "/chat/sessions/{session_id}/lineage (GET)",
                            "session_search": "/chat/sessions/search (GET)",
                            "suggestions": "/chat/suggestions (GET)",
                            "voice": "/chat/voice/{session_id} (POST)",
                            "voice_audio": "/chat/audio/{session_id}/{message_id} (GET)",
                        },
                        "context": {
                            "inspect": "/context/inspect (GET)",
                            "fact": "/context/fact (POST)",
                            "facts": "/context/facts (GET)",
                            "reset": "/context/reset (POST)",
                        },
                        "operations": {
                            "list": "/operations (GET)",
                            "cancel": "/cancel/{op_id} (POST)",
                            "cancel_all": "/cancel-all (POST)",
                            "purge": "/operations/purge (POST)",
                        },
                        "providers": "/providers (GET)",
                        "soul": {
                            "list": "/souls (GET)",
                            "switch": "/souls/switch (POST)",
                        },
                        "models": "/models (GET)",
                        "datasets": "/datasets (GET)",
                        "health": "/health (GET)",
                    },
                }
            )
        except Exception as e:
            classify_and_raise(e, source="inference.root")

    async def list_chat_tools(self) -> dict:
        try:
            """list_chat_tools."""
            try:
                return success_response(data={"tools": get_tool_registry().list_tools()})
            except Exception as e:
                logger.warning("Failed to list tools: %s", e, extra={"tag": "INF"})
                return success_response(data={"tools": []})

        except Exception as e:
            classify_and_raise(e, source="inference.list_chat_tools")

    async def inspect_context(self) -> dict:
        try:
            """inspect_context."""
            ctx_core = self._get_context_core()
            if not ctx_core:
                raise_error("ContextCore not available", "E_INFRA_STARTUP")
            return ctx_core.get_context_inspector()

        except Exception as e:
            classify_and_raise(e, source="inference.inspect_context")

    async def store_fact(
        self, key: str, value: str, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """store_fact."""
            ctx_core = self._get_context_core()
            if not ctx_core:
                raise_error("ContextCore not available", "E_INFRA_STARTUP")
            ctx_core.store_fact(key, value)
            return success_response(data={"stored": key})

        except Exception as e:
            classify_and_raise(e, source="inference.store_fact")

    async def get_facts(self, query: str = "") -> dict:
        try:
            """get_facts."""
            ctx_core = self._get_context_core()
            if not ctx_core:
                raise_error("ContextCore not available", "E_INFRA_STARTUP")
            if query:
                return success_response(data={"facts": ctx_core.search_semantic(query)})
            return success_response(
                data={"facts": [{"key": k, **v} for k, v in ctx_core.semantic_memory.items()]}
            )

        except Exception as e:
            classify_and_raise(e, source="inference.get_facts")

    async def reset_context(
        self, all: bool = False, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """reset_context."""
            self._context_core = None
            ctx_core = self._get_context_core()
            if not ctx_core:
                raise_error("ContextCore not available", "E_INFRA_STARTUP")
            if all:
                ctx_core.reset_all()
                safe_audit_log("inference.reset_context", resource="context", detail="scope=all")
            else:
                ctx_core.reset_session()
                safe_audit_log(
                    "inference.reset_context", resource="context", detail="scope=session"
                )
            return success_response(data={"reset": "session" if not all else "all"})

        except Exception as e:
            classify_and_raise(e, source="inference.reset_context")

    def _resolve_turn_scope(self, session_id: str, req: TurnRequest) -> frozenset[str]:
        """Resolve this conversation's AppScope over global settings; apply to ``req``.

        The turn seam: the below-turn layers are loaded here (conversation
        delta from the session record, global defaults from
        ``domain.settings``), while resolution itself stays the pure
        ``resolve_scope``. Applied in place on ``req`` — transport fields only
        where the wire left them unset (``apply_scope``), plus the additive
        ``system_prompt``/``knowledge`` composition.

        Returns the conversation-won field names: the caller passes them to
        ``_apply_meta_weights`` alongside ``model_fields_set`` so a
        server-side heuristic may not move a value the user deliberately
        scoped to this conversation.
        """
        session = self._get_session(session_id)
        raw = session.get("scope")
        delta: dict[str, Any] | None = None
        if isinstance(raw, dict):
            try:
                # Re-validate on read: the session file is a trust boundary
                # (hand-edited / foreign-version data). Corrupt or out-of-
                # bounds deltas fail safe — inherit the layers below.
                delta = AppScopeDelta.model_validate(raw).model_dump(exclude_none=True)
            except ValidationError:
                logger.debug("Dropping invalid scope delta on session %s", session_id)
        scope = resolve_scope(
            conversation=delta,
            global_settings=get_settings().settings.generation,
        )
        applied = apply_scope(req, scope, conversation=delta)
        if scope.system_prompt:
            req.system_prompt = (
                f"{req.system_prompt}\n\n{scope.system_prompt}"
                if req.system_prompt
                else scope.system_prompt
            )
        if scope.knowledge:
            req.knowledge = [*scope.knowledge, *(req.knowledge or [])]
        return applied

    async def stream_turn(self, req: TurnRequest) -> AsyncIterator[TurnResult | str]:
        """The single inference method: yield raw tokens, then the final ``TurnResult``.

        Streaming is baked in — there is no non-streaming backend and no
        ``stream: bool`` toggle. Edges fold this stream when they need a
        complete response (the mobile BFF), or frame the tokens as they arrive
        (POST /chat, the web client).

        Yields:
            ``str`` raw tokens as they are generated, then a final
            ``TurnResult`` carrying the details (model, usage, timing,
            finish_reason, and the full token list).
        """
        _chat_t0 = time.monotonic()
        _chat_start_dt = datetime.datetime.now()
        import state as _chat_state

        # GATES — reject fast before any provider call.
        ms = _get_model_status()
        if not ms["ready"]:
            raise_error(ms["reason"], ms["code"], status_code=ms["status"])

        mem_err = _check_memory_pressure()
        if mem_err:
            raise_error(mem_err, "E_MEMORY_PRESSURE", status_code=503)

        try:
            _router = get_provider("default")
            _server = getattr(_router, "_server", None)
            if _server is not None:
                _cb = getattr(_server, "_circuit_breaker", None)
                if _cb is not None and _cb.state.value == "open":
                    raise_error(
                        "Model is degraded — circuit breaker open. Please wait or reload the model.",
                        "E_BAD_REQUEST",
                        status_code=503,
                    )
        except AppError as e:
            classify_and_raise(e, source="inference.chat")
        except Exception as e:
            logger.debug("Circuit breaker check failed: %s", e)

        user_msg = ""
        messages = [dict(m) for m in req.messages]
        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content")
                user_msg = content if isinstance(content, str) else str(content)
                break
        if not user_msg:
            raise_error("No user message", "E_BAD_REQUEST", status_code=400)

        # Instance seam: resolve this conversation's AppScope (delta over
        # global defaults) once, before anything reads the transport fields.
        session_id = req.session_id or "default"
        scope_applied = self._resolve_turn_scope(session_id, req)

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

        # Context frame — memory/rag layers via ContextCore, gated on the wire
        # flag first (use_context_core was previously honored only by the
        # non-streaming chat(); stream_turn ignored it — card 20261112_140010),
        # then on the memory service holding at least one fact (the gate travels
        # with the frame builder: empty memory means skip the frame entirely).
        frame = None
        if req.use_context_core:
            try:
                frame, _context_info = await _build_context_frame(
                    self._get_context_core(), session_id, user_msg, corr_id="stream"
                )
            except Exception as e:
                logger.debug("Context frame build failed: %s", e)

        frame_context = []
        if frame:
            for layer in frame.layers:
                if layer.layer_type in ("memory", "rag") and layer.content:
                    frame_context.append(layer.content)

        # Trait-weight steering goes in the STABLE HEAD, not the volatile tail.
        # It is derived from the user's feedback profile, so it changes only
        # when feedback changes — which keeps the token prefix reusable while
        # still letting feedback reach the prompt (the one authority: trait
        # weights -> managers -> frame -> here).
        if frame and frame.system_extra:
            system_prompt = (
                f"{system_prompt}\n{frame.system_extra}" if system_prompt else frame.system_extra
            )

        # Knowledge enrichment — only when the frame carried no memory/rag
        # layer content; facts learned live feed the prompt otherwise. Shares
        # the use_context_core gate: with context off there is no frame to
        # fall back from, and a bare probe must not pull learned facts either.
        knowledge_retrieved = []
        if req.use_context_core and not frame_context:
            try:
                enrichment = await asyncio.wait_for(
                    asyncio.to_thread(_enrich_knowledge, user_msg, False, 5), timeout=10.0
                )
                if enrichment.get("facts"):
                    knowledge_retrieved = enrichment["facts"]
            except Exception as e:
                logger.debug("Knowledge enrichment failed: %s", e)

        # Per-turn context accumulates here and rides the LAST user turn (see
        # _append_volatile_context) — never the system prompt, which is the
        # token prefix every cross-turn KV reuse matches on.
        volatile_blocks: list[str] = []

        all_knowledge = knowledge_retrieved + frame_context + (req.knowledge or [])
        if all_knowledge:
            k_text = "\n".join(f"- {k}" for k in all_knowledge)
            volatile_blocks.append(f"Use the following context to answer:\n{k_text}")

        # Production RAG — retrieve relevant context from ingested documents
        # and attach it to the volatile tail (gated on req.use_rag).
        if req.use_rag:
            try:
                from domain.cognition import is_rag_service_ready

                if is_rag_service_ready():
                    rag_svc = await asyncio.wait_for(
                        asyncio.to_thread(get_rag_service), timeout=10.0
                    )
                    if rag_svc.stats().get("total_chunks", 0) > 0:
                        rag_result = await asyncio.wait_for(
                            asyncio.to_thread(rag_svc.query, user_msg, 5), timeout=15.0
                        )
                        rag_block = _build_rag_block(rag_result)
                        if rag_block is not None:
                            logger.info(
                                "RAG context injected: %d chars (budget %d)",
                                len(rag_block),
                                _RAG_CONTEXT_MAX_CHARS,
                            )
                            volatile_blocks.append(rag_block)
            except Exception as e:
                logger.debug("RAG query skipped: %s", e)

        # CONSCIOUSNESS_PROC — advisory reflection narrative (ported from
        # main's chat-pipeline wiring onto the stream_turn restructure).
        # Gated on the wire flag: a bare probe (QuickActions "Test model",
        # use_consciousness=false) must not receive the reflection narrative
        # at all (card 20261112_140010). When ON it rides the volatile tail —
        # ConsciousnessProcessor attaches it to the last user turn, framed as
        # context, the same placement class as the RAG/knowledge blocks below
        # — never the system head, where the 0.5B model answered it instead
        # of the user (card 20261114_092948).
        if req.use_consciousness:
            messages = await _apply_consciousness_reflection(messages, "-")

        gen_params = _apply_meta_weights(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            user_message=user_msg,
            user_id=req.user_id or "default",
            explicit=req.model_fields_set | scope_applied,
        )
        # Snapshot BEFORE the volatile tail rides the last user turn: the
        # overflow ladder's last rung strips that tail again when it — not
        # the question — is what blows the window (cards 20261205_073413 /
        # 20261205_074010). Deep-copy the content: _append_volatile_context
        # appends to multi-part list content IN PLACE, which a shallow dict
        # copy would share with the snapshot.
        base_messages = copy.deepcopy(messages)

        # Attach per-turn context to the last user turn BEFORE the budget trim,
        # so the trimmer counts those tokens instead of the block arriving
        # after the budget was already spent.
        messages = _append_volatile_context(messages, "\n\n".join(volatile_blocks))
        messages = _trim_messages_to_budget(
            messages, _gen_config.max_context_length, req.max_tokens
        )

        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + messages
            base_messages = [{"role": "system", "content": system_prompt}] + base_messages

        provider = get_provider("default")
        if provider is None:
            raise_error("Model not loaded", "E_INFRA_REGISTRY", status_code=503)

        model = _chat_state.model_type or req.model

        # ONE provider round, params bound right here: agentic_stream drives
        # the loop (fenced tool protocol — model-driven intent routing, card
        # 20261116_090332) and calls this closure once per round with the
        # contract-injected messages. The turn's stop flag rides every round:
        # minted by whoever owns the registry (chat's manager) and delivered
        # with the request. The provider polls is_set() each token, so a
        # cancel fired mid-stream stops generation here. None only when the
        # caller has no registry.
        def _round_stream(prepared: list) -> AsyncIterator[str]:
            return provider.chat_stream(
                prepared,
                max_tokens=req.max_tokens,
                cancel_event=req.cancel_event,
                session_id=session_id,
                **gen_params,
            )

        collected: list[str] = []
        # Degradation ladder (cards 20261205_073413 / 20261205_074010): the
        # provider holds the tokenizer and is the only honest counter — the
        # seam's own budgets assume ~4 chars/token, wrong by ~4x on a char
        # tokenizer. When its verdict is "prompt too long" and NOTHING has
        # been yielded yet, drop what cannot fit and ask again:
        #   rung 0 -> 1: no tool contract (2128 chars of protocol on a char
        #                 tokenizer — larger than the window itself)
        #   rung 1 -> 2: no volatile context tail (RAG/knowledge block)
        #   rung 2:      propagate — the pinned question itself does not fit
        # Each rung fails BEFORE a forward pass (the provider raises in
        # _build_prompt), so a retry costs no generation. After any yield the
        # turn must never replay — propagate instead.
        yielded_any = False
        rung = 0
        while True:
            tools = get_tool_registry() if rung == 0 else _NO_TOOL_CONTRACT
            attempt = base_messages if rung >= 2 else messages
            try:
                async for item in agentic_stream(attempt, tools=tools, stream_fn=_round_stream):
                    if isinstance(item, dict):
                        # Loop tool events ride out-of-band BETWEEN tokens; edges
                        # project them (chat maps them to phase: TOOL frames).
                        # Never tokens — the raw fence stays in-process.
                        yielded_any = True
                        yield TurnEvent(
                            kind=str(item.get("kind", "tool")), data=item.get("data") or {}
                        )
                    elif item:
                        yielded_any = True
                        collected.append(item)
                        yield item
                break
            except Exception as e:
                # PromptTooLongError is an AppError whose code is the public
                # identity (E_PROMPT_TOO_LONG) — the layer rule keeps routers
                # off domain._internal, so the ladder keys on that code, not
                # the concrete class.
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

        # Augmented = tokens as streamed, INCLUDING the kernel-appended image
        # markdown (chat's cache is built from these tokens and TurnResult.text
        # is what history stores — a reload must keep the image). Clean =
        # pre-append text, for token counting and memory ingest, which must
        # never see the base64 blob.
        text_augmented = "".join(collected)
        text = _ATTACH_MD.sub("", text_augmented)
        elapsed = round((time.monotonic() - _chat_t0) * 1000, 1)
        try:
            tokens = _count_tokens(text, _chat_state)
        except Exception as e:
            logger.debug("Token count failed: %s", e)

        # One task set, one call site: _run_post_gen_tasks performs the
        # metrics record and the conversation capture that used to live
        # inline here, alongside RAG verification, response tracking,
        # continual-learning ingest, entity extraction, and consciousness
        # post-processing. Retaining the inline copies would double-count
        # every turn (audit gap G2's rule, applied to the single path the
        # stream-first architecture left).
        _post_gen: dict[str, Any] = {}
        # Re-run (TurnRequest.regenerate): the generation side above all ran,
        # but the counting side already recorded the ORIGINAL turn — capture,
        # response tracking, metrics, continual-learning ingest and
        # reflection must not count one conversation event twice (audit gap
        # G2's rule applied to the re-run; card 20261120_150317).
        if not req.regenerate:
            try:
                _post_gen = _run_post_gen_tasks(
                    text_augmented,
                    user_msg or "",
                    session_id,
                    _chat_start_dt,
                    req,
                    # Resolve only when the turn opted into the context stack:
                    # first resolution wires ContextCore (incl. its consciousness
                    # engine) — a bare probe must not drag that in (quick-test
                    # card). None changes nothing downstream: add_response is
                    # gated on req.use_context_core anyway.
                    self._get_context_core() if req.use_context_core else None,
                    self._bg_tasks_lock,
                    self._BG_TASKS,
                    self._bg_tasks_lock_discard,
                    corr_id="stream",
                )
            except Exception as e:
                logger.warning("Post-gen tasks failed: %s", e)
        if _post_gen.get("narrative"):
            logger.info(
                "Chat reflection recorded (level=%s)",
                _post_gen["level"],
                extra={"tag": "INF"},
            )

        _memory: dict | None = None
        if not req.regenerate:  # counting side — the original turn already ingested
            try:
                _memory_facts = await get_memory_service().remember_facts_async(
                    user_msg or "", text
                )
                if _memory_facts:
                    _memory = {"stored": True, "fact": _memory_facts[0], "facts": _memory_facts}
            except Exception as e:
                logger.debug("Auto-memory remember failed: %s", e)

        # Sideband frames the chat edge forwards verbatim before close:
        # the consciousness reflection surfaced by post-gen, then the
        # auto-memory store step (main's chat_stream wiring, re-seamed
        # onto TurnResult — stream_turn yields tokens, not SSE frames).
        _sideband_events: list[str] = []
        if _post_gen.get("narrative"):
            _sideband_events.append(
                sse_event(
                    "chat",
                    "CONSCIOUSNESS",
                    "complete",
                    data={
                        "level": _post_gen["level"],
                        "self_insight": _post_gen["narrative"],
                    },
                    message="Reflection updated",
                )
            )

        _memory_stored = False
        _memory_fact = None
        _memory_facts: list[str] = []
        if not req.regenerate:  # ditto: no MEMORY sideband on a re-run
            try:
                _memory_facts = await get_memory_service().remember_facts_async(
                    user_msg or "", text
                )
                _memory_stored = len(_memory_facts) > 0
                if _memory_stored:
                    _memory_fact = _memory_facts[0]
            except Exception as e:
                logger.debug("Auto-memory remember failed: %s", e)

        if _memory_stored:
            _sideband_events.append(
                sse_event(
                    "chat",
                    "MEMORY",
                    "success",
                    data={"stored": True, "fact": _memory_fact, "facts": _memory_facts},
                    message="New fact remembered",
                )
            )

        yield TurnResult(
            text=text_augmented,
            session_id=session_id,
            done=True,
            model=model,
            usage={"completion_tokens": tokens, "total_tokens": tokens},
            elapsed_ms=elapsed,
            finish_reason="stop",
            tokens=collected,
            consciousness=(
                {
                    "level": _post_gen.get("level", 0),
                    "self_insight": _post_gen.get("narrative", ""),
                }
                if _post_gen.get("narrative")
                else None
            ),
            memory=_memory,
        )

    async def chat(
        self, req: ChatRequest, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> ChatResponse:
        """POST /chat — a fold of the engine's raw-token stream."""
        turn = await fold(self.stream_turn(req.to_turn()))
        return ChatResponse(
            message=turn.text,
            session_id=turn.session_id,
            done=turn.done,
            model=turn.model,
            usage=turn.usage,
            elapsed_ms=turn.elapsed_ms,
            finish_reason=turn.finish_reason,
        )

    async def send_voice_message(
        self,
        session_id: str,
        file: UploadFile = File(...),
        duration_ms: int = Form(0),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """send_voice_message."""
        self._ensure_dirs()
        if not file.content_type or not file.content_type.startswith("audio/"):
            raise_error("Only audio files accepted", "E_BAD_REQUEST", status_code=400)

        msg_id = str(uuid.uuid4())
        session_msg_dir = (self._VOICE_DIR / session_id).resolve()
        if not str(session_msg_dir).startswith(str(self._VOICE_DIR.resolve())):
            raise_error("Invalid session ID", "E_BAD_REQUEST", status_code=400)
        await asyncio.to_thread(session_msg_dir.mkdir, parents=True, exist_ok=True)
        ext = Path(file.filename or "audio.m4a").suffix or ".m4a"
        audio_path = session_msg_dir / f"{msg_id}{ext}"

        content = await file.read()
        await asyncio.to_thread(audio_path.write_bytes, content)

        session_data = self._get_session(session_id)
        session_data.setdefault("messages", []).append(
            {
                "role": "user",
                "content": "[Voice Message]",
                "audio_path": f"{session_id}/{msg_id}{ext}",
                "audio_duration_ms": duration_ms,
                "timestamp": datetime.datetime.now().isoformat(),
                "_voice": True,
            }
        )
        self._save_session(session_id, session_data)

        return success_response(
            data={
                "message_id": msg_id,
                "audio_path": f"{session_id}/{msg_id}{ext}",
                "session_id": session_id,
            }
        )

    async def get_voice_audio(self, session_id: str, message_id: str) -> dict:
        try:
            """get_voice_audio."""
            self._ensure_dirs()
            base = self._VOICE_DIR.resolve()
            audio_path = (self._VOICE_DIR / session_id / message_id).resolve()
            if not str(audio_path).startswith(str(base)):
                raise_error("Invalid path", "E_AUTH_FORBIDDEN", status_code=403)

            def _resolve():
                if audio_path.exists():
                    return audio_path
                for ext in [".m4a", ".wav", ".mp3", ".ogg", ".webm"]:
                    candidate = audio_path.parent / f"{audio_path.stem}{ext}"
                    if candidate.exists():
                        return candidate
                return None

            resolved = await asyncio.to_thread(_resolve)
            if resolved is None:
                raise_error("Audio not found", "E_NOT_FOUND", status_code=404)
            return FileResponse(str(resolved), media_type="audio/m4a")

        except Exception as e:
            classify_and_raise(e, source="inference.get_voice_audio")

    async def list_sessions(
        self,
        archived: bool | None = None,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            """list_sessions."""
            sessions = await asyncio.to_thread(self._build_session_metadata_index)
            if archived is not None:
                sessions = [s for s in sessions if s.get("archived", False) == archived]
            # Filter by user_id if auth is enabled
            if auth_user:
                user_id = auth_user.get("sub", "")
                if user_id:
                    sessions = [s for s in sessions if s.get("user_id", "") == user_id]
            return success_response(data=sessions)

        except Exception as e:
            classify_and_raise(e, source="inference.list_sessions")

    async def search_sessions(
        self,
        q: str = "",
        limit: int = 20,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            """search_sessions."""
            if not q.strip():
                return success_response(data=[], meta={"query": q, "total": 0})
            results = await asyncio.to_thread(_search_sessions_sync, q, limit)
            # Filter by user_id if auth is enabled
            if auth_user:
                user_id = auth_user.get("sub", "")
                if user_id:
                    results = [s for s in results if s.get("user_id", "") == user_id]
            return success_response(data=results, meta={"query": q, "total": len(results)})

        except Exception as e:
            classify_and_raise(e, source="inference.search_sessions")

    async def get_current_session(self, auth_user: dict = Depends(require_auth_if_enabled)) -> dict:
        try:
            """get_current_session."""
            sessions = await asyncio.to_thread(self._build_session_cache)
            if auth_user:
                user_id = auth_user.get("sub", "")
                if user_id:
                    sessions = [s for s in sessions if s.get("user_id", "") == user_id]
            if not sessions:
                return success_response(data=None)
            return success_response(data=sessions[0])

        except Exception as e:
            classify_and_raise(e, source="inference.get_current_session")

    async def upsert_session(
        self,
        session_id: str,
        req: UpsertSessionRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            """upsert_session."""
            existing = self._get_session(session_id)
            update_data = req.model_dump(exclude_none=True)
            for key, value in update_data.items():
                existing[key] = value
            self._save_session(session_id, existing)
            await self._flush_session_to_disk(session_id)
            return success_response(data={"session_id": session_id}, message="saved")

        except Exception as e:
            classify_and_raise(e, source="inference.upsert_session")

    async def create_session(
        self, req: CreateSessionRequest, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """create_session."""
        try:
            session_id = req.session_id or str(uuid.uuid4())
            session_data = req.model_dump(exclude_none=True)
            session_data["session_id"] = session_id
            # Attach user_id from auth
            if auth_user:
                session_data["user_id"] = auth_user.get("sub", "")
            self._save_session(session_id, session_data)
            await self._flush_session_to_disk(session_id)
            safe_audit_log("inference.session_create", resource=session_id)
            return success_response(data={"session_id": session_id}, message="created")
        except Exception as exc:
            logger.warning("Create session failed: %s", exc, extra={"tag": "INF"})
            classify_and_raise(exc, source="create_session")

    async def get_session(
        self, session_id: str, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """get_session."""
            data = self._get_session(session_id)
            if not data.get("messages"):
                raise_error("Session not found", "E_NOT_FOUND", status_code=404)
            # Verify user owns this session when auth is enabled
            if auth_user:
                user_id = auth_user.get("sub", "")
                if user_id and data.get("user_id", "") != user_id:
                    raise_error("Session not found", "E_NOT_FOUND", status_code=404)
            return success_response(data=data)

        except Exception as e:
            classify_and_raise(e, source="inference.get_session")

    async def delete_session(
        self, session_id: str, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """delete_session."""
            # Verify user owns this session when auth is enabled
            if auth_user:
                data = self._get_session(session_id)
                user_id = auth_user.get("sub", "")
                if user_id and data.get("user_id", "") != user_id:
                    raise_error("Session not found", "E_NOT_FOUND", status_code=404)
            if self._session_repo.delete(session_id):
                self._session_memory_cache.pop(session_id, None)
                self._session_cache = None
                self._session_metadata_cache = None
                self._session_dirty.discard(session_id)
                self._session_deleted.add(session_id)
                if len(self._session_deleted) > 1000:
                    self._session_deleted = set(list(self._session_deleted)[-500:])
                self._clear_session_kv(session_id)
                safe_audit_log("inference.session_delete", resource=session_id)
                return success_response(data={"session_id": session_id}, message="deleted")
            raise_error("Session not found", "E_NOT_FOUND", status_code=404)

        except Exception as e:
            classify_and_raise(e, source="inference.delete_session")

    async def branch_session(
        self,
        session_id: str,
        req: BranchSessionRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Create a new session from messages[:from_index + 1] of a source.

        The prefix lands in both projections the source session uses: the
        drawer file (name/lineage/message preview) and the context store that
        `GET /session/{id}/messages` (mobile loadSession) reads.
        """
        try:
            source_file = self._session_repo.get(session_id)
            if source_file is None:
                raise_error("Session not found", "E_NOT_FOUND", status_code=404)
            if auth_user:
                user_id = auth_user.get("sub", "")
                if user_id and source_file.get("user_id", "") != user_id:
                    raise_error("Session not found", "E_NOT_FOUND", status_code=404)

            from domain.infrastructure.session_core import SessionCore

            history = SessionCore.get_messages(session_id) or source_file.get("messages") or []
            if not history:
                raise_error("No messages to branch from", "E_BAD_REQUEST", status_code=400)
            if req.from_index < 0 or req.from_index >= len(history):
                raise_error(
                    f"from_index {req.from_index} out of range (0..{len(history) - 1})",
                    "E_BAD_REQUEST",
                    status_code=400,
                )

            prefix = history[: req.from_index + 1]
            new_id = str(uuid.uuid4())
            new_data = {
                "id": new_id,
                "session_id": new_id,
                "name": req.name or f"{source_file.get('name') or session_id} (Branch)",
                "parent_session_id": session_id,
                "branch_from_index": req.from_index,
                "messages": json.loads(json.dumps(prefix)),
                "created_at": datetime.datetime.now().isoformat(),
            }
            if auth_user:
                new_data["user_id"] = auth_user.get("sub", "")

            self._save_session(new_id, new_data)
            SessionCore.store_context(new_id, prefix)
            await self._flush_session_to_disk(new_id)
            safe_audit_log("inference.session_branch", resource=new_id)
            return success_response(
                data={
                    "session_id": new_id,
                    "branched_from": session_id,
                    "from_index": req.from_index,
                },
                message="branched",
            )

        except Exception as e:
            classify_and_raise(e, source="inference.branch_session")

    async def get_session_lineage(
        self, session_id: str, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """Walk the parent chain of a session (nearest parent first)."""
        try:
            data = self._session_repo.get(session_id)
            if data is None:
                raise_error("Session not found", "E_NOT_FOUND", status_code=404)
            if auth_user:
                user_id = auth_user.get("sub", "")
                if user_id and data.get("user_id", "") != user_id:
                    raise_error("Session not found", "E_NOT_FOUND", status_code=404)

            ancestors: list[dict] = []
            parent = data.get("parent_session_id")
            seen = {session_id}
            depth = 0
            while parent and parent not in seen and depth < 50:
                seen.add(parent)
                pdata = self._session_repo.get(parent)
                if pdata is None:
                    break
                ancestors.append(
                    {
                        "session_id": parent,
                        "parent_session_id": pdata.get("parent_session_id"),
                        "branch_from_index": pdata.get("branch_from_index"),
                        "name": pdata.get("name") or parent,
                    }
                )
                parent = pdata.get("parent_session_id")
                depth += 1

            return success_response(
                data={
                    "session_id": session_id,
                    "parent_session_id": data.get("parent_session_id"),
                    "branch_from_index": data.get("branch_from_index"),
                    "ancestors": ancestors,
                }
            )

        except Exception as e:
            classify_and_raise(e, source="inference.get_session_lineage")

    def _clear_session_kv(self, session_id: str):
        """Drop cross-turn KV state for a deleted session.

        The KV cache is keyed by session_id inside the SloNet provider; a
        deleted session's cached keys/values would otherwise persist until
        TTL eviction and risk stale-context reuse if the id is recycled.
        """
        try:
            provider = get_provider("slonet-native")
            if provider is None:
                provider = get_provider("slonet")
            if provider is not None and hasattr(provider, "clear_session"):
                provider.clear_session(session_id)
        except Exception as exc:
            logger.warning(
                "Failed to clear KV state for session %s: %s", session_id, exc, extra={"tag": "KV"}
            )

    async def chat_suggestions(self, auth_user: dict = Depends(require_auth_if_enabled)) -> dict:
        try:
            """chat_suggestions."""
            return success_response(
                data=[
                    {"text": "What can you help me with?", "icon": "chat"},
                    {"text": "Tell me about yourself", "icon": "user"},
                    {"text": "Write a short poem", "icon": "pen"},
                    {"text": "Explain quantum computing simply", "icon": "atom"},
                    {"text": "Help me debug my code", "icon": "bug"},
                    {"text": "Summarize a topic for me", "icon": "document"},
                ]
            )

        except Exception as e:
            classify_and_raise(e, source="inference.chat_suggestions")

    async def list_model_providers(self) -> dict:
        try:
            """list_model_providers."""
            from domain.models import get_provider, list_providers

            result = {}
            for name in list_providers():
                provider = get_provider(name)
                if provider is not None:
                    try:
                        caps = provider.capabilities
                        # A provider is a plugin, and this handler already
                        # isolates one that misbehaves: the guard below
                        # degrades it to {"error": ...} rather than failing
                        # the whole listing. That isolation never reached this
                        # value. A metadata field holding a datetime, an engine
                        # handle, or any other non-JSON type is perfectly
                        # well-formed here, and only fails later, in the
                        # response encoder, outside the guard — which is why
                        # `GET /providers` answered 500 E_SERIALIZATION while
                        # this method raised nothing, and why the default log
                        # level recorded no cause at all. Coercing with
                        # `default=str` is what the SSE routers already do.
                        #
                        # `metadata` is declared a @property on the Provider
                        # protocol, but ct_provider / slonet_provider /
                        # slonet_server implement it as a plain METHOD while
                        # api_provider / router / slo_transformer use @property.
                        # Reading it property-style on a plain-method provider
                        # puts a bound method in the payload; `default=str` then
                        # coerces it to the useless
                        # "<bound method ... at 0x...>" repr. Normalise the read
                        # first so the real dict is what gets serialised, then
                        # let `default=str` catch genuinely non-JSON values
                        # inside it. Callers are split the same way, so accept
                        # both forms here rather than churning every call site.
                        meta = provider.metadata
                        if callable(meta):
                            meta = meta()
                        result[name] = json.loads(
                            json.dumps(
                                {
                                    "model_id": provider.model_id,
                                    "capabilities": {
                                        "chat": caps.chat,
                                        "streaming": caps.streaming,
                                        "embedding": caps.embedding,
                                        "vision": caps.vision,
                                    },
                                    "metadata": meta,
                                },
                                default=str,
                            )
                        )
                    except Exception as exc:
                        logger.warning(
                            "Provider '%s' capability query failed: %s",
                            name,
                            exc,
                            extra={"tag": "INF"},
                        )
                        result[name] = {"model_id": str(provider), "error": str(exc)}
                else:
                    result[name] = {"error": "provider not found"}
            return success_response(data=result)

        # ── Operations (CancelManager) ──

        except Exception as e:
            classify_and_raise(e, source="inference.list_model_providers")

    async def list_operations(self, type: str | None = None) -> dict:
        try:
            """List all tracked operations (active + recently finished).

            Args:
                type: Optional filter by operation type (training, inference, download, etc.)

            Returns:
                Dict with 'operations' list and 'counts' by status.
            """

            mgr = get_cancel_manager()
            op_type = OpType(type) if type else None
            all_ops = mgr.list_all(op_type=op_type)
            return success_response(
                data={
                    "operations": [op.to_dict() for op in all_ops],
                    "counts": mgr.count(op_type=op_type),
                }
            )

        except Exception as e:
            classify_and_raise(e, source="inference.list_operations")

    async def cancel_operation(
        self, op_id: str, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """Cancel a single operation by ID.

            Args:
                op_id: The operation ID to cancel.

            Returns:
                Dict with cancel result.
            """

            mgr = get_cancel_manager()
            found = mgr.get(op_id)
            if not found:
                raise_error("Operation not found", "E_NOT_FOUND", status_code=404)
            if mgr.cancel(op_id):
                safe_audit_log("inference.operation_cancel", resource=op_id)
                return success_response(data=found.to_dict(), message="cancelled")
            raise_error(
                f"Cannot cancel operation in '{found.status.value}' state",
                "E_CANCEL_FAILED",
                status_code=409,
            )

        except Exception as e:
            classify_and_raise(e, source="inference.cancel_operation")

    async def cancel_all_operations(
        self, type: str | None = None, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """Cancel all active operations, optionally filtered by type.

            Args:
                type: Optional filter by operation type.

            Returns:
                Dict with list of cancelled operation IDs.
            """

            mgr = get_cancel_manager()
            op_type = OpType(type) if type else None
            cancelled = mgr.cancel_all(op_type=op_type)
            safe_audit_log(
                "inference.operation_cancel_all",
                detail=f"count={len(cancelled)} type={type or 'all'}",
            )
            return success_response(data={"cancelled": cancelled, "count": len(cancelled)})

        except Exception as e:
            classify_and_raise(e, source="inference.cancel_all_operations")

    async def purge_operations(
        self, max_age_s: float = 3600.0, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        try:
            """Remove finished operations older than max_age_s."""
            import time as _time

            _t0 = _time.monotonic()
            removed = get_cancel_manager().purge(max_age_s=max_age_s)
            _elapsed_ms = (_time.monotonic() - _t0) * 1000
            safe_audit_log(
                "inference.purge_operations",
                detail=f"removed={removed} max_age={max_age_s}s elapsed={_elapsed_ms:.0f}ms",
            )
            return success_response(data={"purged": removed, "elapsed_ms": round(_elapsed_ms, 1)})

        # ── Route registration ──

        except Exception as e:
            classify_and_raise(e, source="inference.purge_operations")

    async def chat_control(
        self, req: ChatControlRequest, auth_user: dict = Depends(require_auth_if_enabled)
    ) -> dict:
        """chat_control - Send control messages to active chat streams.

        Actions:
        - cancel: Cancel the active stream for this session
        - approve: Approve/deny a tool execution
        - context: Inject additional context into the stream
        """
        try:
            session_id = req.session_id

            if req.action == "cancel":
                # Find and cancel active inference operations for this session
                mgr = get_cancel_manager()
                active = mgr.list_active(op_type=OpType.INFERENCE)
                cancelled = False
                for op in active:
                    if session_id in op.get("label", ""):
                        mgr.cancel(op["id"])
                        cancelled = True
                        logger.info(
                            "Cancelled chat stream for session %s", session_id, extra={"tag": "INF"}
                        )
                        break
                if not cancelled:
                    logger.debug("No active stream found for session %s", session_id)
                return success_response(data={"cancelled": cancelled, "session_id": session_id})

            elif req.action == "approve":
                # Store approval for the streaming endpoint to pick up
                set_chat_control(
                    session_id,
                    {
                        "action": "approve",
                        "tool_name": req.tool_name,
                        "approved": req.approved if req.approved is not None else True,
                    },
                )
                logger.info(
                    "Stored tool approval for session %s: %s=%s",
                    session_id,
                    req.tool_name,
                    req.approved,
                )
                return success_response(data={"stored": True, "session_id": session_id})

            elif req.action == "context":
                # Store context injection for the streaming endpoint to pick up
                set_chat_control(
                    session_id,
                    {
                        "action": "context",
                        "context": req.context,
                    },
                )
                logger.info("Stored context injection for session %s", session_id)
                return success_response(data={"stored": True, "session_id": session_id})

            raise_error(f"Unknown action: {req.action}", code="E_BAD_REQUEST", status_code=400)

        except Exception as e:
            classify_and_raise(e, source="inference.chat_control")

    def _register_routes(self):
        r = self.router
        r.add_api_route(
            "/inference/generate", self.generate, methods=["POST"], response_model=GenerateResponse
        )
        r.add_api_route("/inference/generate/stream", self.generate_stream, methods=["POST"])
        r.add_api_route("/info", self.get_info, methods=["GET"])
        r.add_api_route("/info/soul", self.get_info_soul, methods=["GET"])
        r.add_api_route("/", self.root, methods=["GET"])
        r.add_api_route("/chat/tools", self.list_chat_tools, methods=["GET"])
        r.add_api_route("/chat/control", self.chat_control, methods=["POST"])
        r.add_api_route("/context/inspect", self.inspect_context, methods=["GET"])
        r.add_api_route("/context/fact", self.store_fact, methods=["POST"])
        r.add_api_route("/context/facts", self.get_facts, methods=["GET"])
        r.add_api_route("/context/reset", self.reset_context, methods=["POST"])
        r.add_api_route("/chat/voice/{session_id}", self.send_voice_message, methods=["POST"])
        r.add_api_route(
            "/chat/audio/{session_id}/{message_id}", self.get_voice_audio, methods=["GET"]
        )
        r.add_api_route("/chat/sessions", self.list_sessions, methods=["GET"])
        r.add_api_route("/chat/sessions/search", self.search_sessions, methods=["GET"])
        r.add_api_route("/chat/sessions/current", self.get_current_session, methods=["GET"])
        r.add_api_route("/chat/sessions/{session_id}", self.upsert_session, methods=["PUT"])
        r.add_api_route("/chat/sessions", self.create_session, methods=["POST"])
        r.add_api_route("/chat/sessions/{session_id}", self.get_session, methods=["GET"])
        r.add_api_route("/chat/sessions/{session_id}", self.delete_session, methods=["DELETE"])
        r.add_api_route("/chat/sessions/{session_id}/branch", self.branch_session, methods=["POST"])
        r.add_api_route(
            "/chat/sessions/{session_id}/lineage",
            self.get_session_lineage,
            methods=["GET"],
        )
        r.add_api_route("/chat/suggestions", self.chat_suggestions, methods=["GET"])
        r.add_api_route("/providers", self.list_model_providers, methods=["GET"])
        r.add_api_route("/operations", self.list_operations, methods=["GET"])
        r.add_api_route("/cancel/{op_id}", self.cancel_operation, methods=["POST"])
        r.add_api_route("/cancel-all", self.cancel_all_operations, methods=["POST"])
        r.add_api_route("/operations/purge", self.purge_operations, methods=["POST"])
        r.add_api_websocket_route("/ws/generate", self.ws_generate)


_instance = InferenceRouter()
router = _instance.router


# ── Descriptor for GET /chat/sessions ───────────────────────────────────────
# The route above is grandfathered (hand-built, counted in the hand-built
# baseline); this descriptor is its contract declaration — the single source of
# truth for the session-metadata index wire shape. The frontend derives its
# ``Conversation``/``SessionMeta`` types from the generated artifact of this
# descriptor (scripts/gen_ts_contracts.py), not from hand-written interfaces.

SESSIONS_SPEC = ToolSpec(
    name="chat.sessions.list",
    description=(
        "Session-metadata index for the chat sidebar: one row per session with "
        "id/name/timestamps/message_count (SessionModel wire shape)."
    ),
    parameters=[
        ToolParam(
            name="archived",
            type="boolean",
            description="Include archived sessions (default excludes them)",
        ),
    ],
    execute=_instance.list_sessions,
    auth_scope="authenticated",
    idempotent=True,
    result={"type": "array", "items": SessionModel.model_json_schema()},
    version="1",
)


def _register_sessions_spec(spec: ToolSpec, method: str, path: str) -> None:
    operation_id = REGISTRY.claim_operation_id(f"{spec.name}.{method.lower()}", method, path)
    REGISTRY.register(
        RouteEntry(
            name=spec.name,
            version=spec.version,
            auth_scope=spec.auth_scope,
            idempotent=spec.idempotent,
            description=spec.description,
            method=method,
            path=path,
            operation_id=operation_id,
            module=__name__,
            params=spec.params,
            result=spec.result,
        )
    )


_register_sessions_spec(SESSIONS_SPEC, "GET", "/chat/sessions")


# ── Descriptor for PUT /chat/sessions/{session_id} ──────────────────────────
# Same grandfathering as above: the route is hand-built (baseline untouched);
# this descriptor declares its contract, including the ``scope`` field that
# persists a conversation's AppScope delta — the mini-app instance config
# resolved at the turn seam (``InferenceRouter._resolve_turn_scope``).

SESSIONS_UPDATE_SPEC = ToolSpec(
    name="chat.sessions.update",
    description=(
        "Update session metadata (name/archived/starred/pinned) and/or replace "
        "the conversation's AppScope delta (scope: model settings, system "
        "prompt, knowledge, context toggles) — the per-conversation config "
        "resolved over global defaults on each turn."
    ),
    parameters=[
        ToolParam(
            name="name",
            type="string",
            description="New session name",
        ),
        ToolParam(
            name="archived",
            type="boolean",
            description="Archive/unarchive the session",
        ),
        ToolParam(
            name="starred",
            type="boolean",
            description="Star/unstar the session",
        ),
        ToolParam(
            name="pinned",
            type="boolean",
            description="Pin/unpin the session",
        ),
        ToolParam(
            name="scope",
            type="object",
            description=(
                "AppScope delta for this conversation — replaces the stored "
                "delta wholesale (omit to leave it unchanged)"
            ),
        ),
    ],
    execute=_instance.upsert_session,
    auth_scope="authenticated",
    idempotent=True,
    result={
        "type": "object",
        "properties": {"session_id": {"type": "string"}},
        "required": ["session_id"],
    },
    version="1",
)

_register_sessions_spec(SESSIONS_UPDATE_SPEC, "PUT", "/chat/sessions/{session_id}")


class _GenerationEngine:
    """Inference-backed implementation of the engine port.

    Registered into ``domain.inference.engine`` so the chat surface reads the
    engine's output through the port instead of importing this router. The one
    method is ``stream``: a raw-token generator that yields tokens then the final
    ``TurnResult``. There is no separate non-streaming backend — surfaces that
    need a complete response fold this stream at the edge.
    """

    async def stream(self, req: TurnRequest):
        async for item in _instance.stream_turn(req):
            yield item


register_chat_engine(_GenerationEngine())


def set_vector_store_ref(ref) -> dict:
    """set_vector_store_ref."""
    return _instance.set_vector_store_ref(ref)


def flush_dirty_sessions() -> dict:
    """flush_dirty_sessions."""
    return _instance.flush_dirty_sessions()


def build_session_metadata_index() -> list:
    """Public facade over the inference router's session-metadata index.

    Lets the mobile BFF reuse the shared chat-session read-model without
    reaching into router internals (shared-core contract: translate at the
    edge, never into the core).
    """
    return _instance._build_session_metadata_index()


async def handle_chat(req: ChatRequest) -> ChatResponse:
    """Public facade over the shared chat handler.

    Used by in-process consumers (mobile BFF offline sync) so they ride the
    same chat kernel the web client calls over HTTP, instead of reaching
    into router internals.
    """
    return await _instance.chat(req)

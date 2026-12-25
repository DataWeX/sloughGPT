"""Typed callback contract for ``InferenceEngine`` turns.

The engine owns the generate pipeline; router/app concerns are injected as
callbacks so the domain stays free of app/state imports. This module is the
single declaration of that surface: one bundle, one payload per axis, one
failure mode per axis, one construction point.

Axes and failure modes
----------------------
provider           get_provider                                 reject (no model)
gates              get_model_status, check_memory_pressure      reject
scope              resolve_turn_scope                           log-and-continue
frame              get_context_core, build_context_frame        log-and-continue
enrich             enrich_knowledge                             log-and-continue
consciousness      apply_consciousness_reflection               log-and-continue
post-gen           run_post_gen_tasks                           log-and-continue
token count        count_tokens                                 log-and-continue (0)
model type         get_model_type                               log-and-continue (req.model)
circuit breaker    check_circuit_breaker                        reject on AppError, log otherwise
RAG/memory         get_rag_service, is_rag_service_ready,
                   get_memory_service                           log-and-continue
tool registry      tool_registry                                fall back to default

Gates and the circuit breaker reject the turn (they decide whether a turn may
run). The tool registry is structural, not a datapoint: if the injected
registry lookup fails the engine falls back to the process-default registry
and logs, so a broken observability seam cannot take generation down. Every
other callback is advisory: its failure is logged and the turn continues with
a documented neutral value (empty scope/frame/facts, no narrative, 0 tokens,
the requested model id, no memory). This is the fail-open-except-gates
policy, per axis — not a blanket try/except around the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

# A callback that must be awaitable by the engine (frame build, reflection).
AwaitableCallback = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class TurnCallbacks:
    """The full injection surface for one ``InferenceEngine``.

    Every field is optional except ``get_provider``. Callbacks resolve at call
    time (the engine stores the callable, not its result), so the router can
    keep them as lambdas that read mutable app state and stay patchable by
    tests.

    Payload / timing / failure mode per field is documented on the axis table
    above and in each field docstring; the engine invokes them at the points
    in ``InferenceEngine.stream``.
    """

    #: Returns the current provider (or None). Called once per turn before the
    #: circuit-breaker check; None means "no model loaded" and is a reject.
    get_provider: Callable[[], Any]

    #: Gate: returns ``{"ready": bool, "reason", "code", "status"}``. Reject
    #: when not ready, before any provider call.
    get_model_status: Callable[[], dict[str, Any]] | None = None

    #: Gate: returns an error message (or None) when memory is critically low.
    #: Reject with a 503 when it returns a string.
    check_memory_pressure: Callable[[], str | None] | None = None

    #: Resolves this conversation's AppScope; its layers feed meta-weight
    #: explicit flags. Fail-open: an exception yields an empty scope.
    resolve_turn_scope: Callable[[str, Any], frozenset[str]] | None = None

    #: Returns the ContextCore (or None). Used for the memory/RAG frame.
    get_context_core: Callable[[], Any] | None = None

    #: Awaitable frame builder: (ctx_core, session_id, user_msg, corr_id=...)
    #: -> (frame, info). Fail-open: an exception yields no frame.
    build_context_frame: AwaitableCallback | None = None

    #: Sync knowledge enrichment: (user_msg, use_cache, limit) -> dict with
    #: "facts". Fail-open: an exception yields no facts.
    enrich_knowledge: Callable[..., dict[str, Any]] | None = None

    #: Awaitable consciousness reflection: (messages, corr_id) -> messages.
    #: Fail-open: an exception leaves the messages unchanged.
    apply_consciousness_reflection: AwaitableCallback | None = None

    #: Sync post-gen tasks: (text, user_msg, session_id, started_at, req,
    #: ctx_core, *post_gen_extra, corr_id=...) -> dict. Fail-open: an
    #: exception yields an empty dict (no metrics/capture/learner ingest).
    run_post_gen_tasks: Callable[..., dict[str, Any]] | None = None

    #: Sync token counter: (text) -> int. Fail-open: an exception yields 0.
    count_tokens: Callable[[str], int] | None = None

    #: Returns the active model type, or None to fall back to req.model.
    #: Fail-open: an exception yields req.model.
    get_model_type: Callable[[], str | None] | None = None

    #: Circuit-breaker probe: (provider) -> None, or raises AppError when the
    #: breaker is open. AppError rejects the turn; any other exception is
    #: logged and does not reject (a broken probe is not an open breaker).
    check_circuit_breaker: Callable[[Any], None] | None = None

    #: Returns the RAG service (or None). Read inside the RAG block.
    get_rag_service: Callable[[], Any] | None = None

    #: Returns whether the RAG service is ready/available. Fail-open: an
    #: exception yields False (RAG skipped for this turn).
    is_rag_service_ready: Callable[[], bool] | None = None

    #: Returns the memory service (or None); its async remember_facts_async
    #: stores facts. Fail-open: an exception yields no memory entry.
    get_memory_service: Callable[[], Any] | None = None

    #: Returns the tool registry for the agentic round trip (rung 0).
    #: Structural: a failure falls back to the process-default registry and
    #: logs rather than rejecting the turn.
    tool_registry: Callable[[], Any] | None = None

    #: Extra positional args appended to run_post_gen_tasks after ctx_core.
    post_gen_extra: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if not callable(self.get_provider):
            raise ValueError("TurnCallbacks.get_provider must be callable")
        if not isinstance(self.post_gen_extra, tuple):
            raise ValueError("TurnCallbacks.post_gen_extra must be a tuple")
        for name in (
            "get_model_status",
            "check_memory_pressure",
            "resolve_turn_scope",
            "get_context_core",
            "build_context_frame",
            "enrich_knowledge",
            "apply_consciousness_reflection",
            "run_post_gen_tasks",
            "count_tokens",
            "get_model_type",
            "check_circuit_breaker",
            "get_rag_service",
            "is_rag_service_ready",
            "get_memory_service",
            "tool_registry",
        ):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise ValueError(f"TurnCallbacks.{name} must be callable or None")


#: Axis name -> (fields, failure mode). Used by tests and ops to assert the
#: full surface is wired and that no axis is silently missing.
AXES: dict[str, tuple[tuple[str, ...], str]] = {
    "provider": (("get_provider",), "reject"),
    "gates": (("get_model_status", "check_memory_pressure"), "reject"),
    "scope": (("resolve_turn_scope",), "log_and_continue"),
    "frame": (("get_context_core", "build_context_frame"), "log_and_continue"),
    "enrich": (("enrich_knowledge",), "log_and_continue"),
    "consciousness": (("apply_consciousness_reflection",), "log_and_continue"),
    "post_gen": (("run_post_gen_tasks",), "log_and_continue"),
    "token_count": (("count_tokens",), "log_and_continue"),
    "model_type": (("get_model_type",), "log_and_continue"),
    "circuit_breaker": (("check_circuit_breaker",), "reject_app_error"),
    "rag_memory": (
        ("get_rag_service", "is_rag_service_ready", "get_memory_service"),
        "log_and_continue",
    ),
    "tool_registry": (("tool_registry",), "fallback"),
}


def all_axes() -> tuple[str, ...]:
    """Return the axis names in a stable order (docs/tests use this)."""
    return tuple(AXES)

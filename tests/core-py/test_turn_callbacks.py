"""TurnCallbacks: the typed contract around InferenceEngine's twelve axes.

Proves the bundle is the single construction surface, that every axis fires
at its documented point in a real turn, and that the per-axis failure modes
hold (gates/circuit-breaker reject; observational callbacks are fail-open;
the tool registry falls back).
"""

from __future__ import annotations

import dataclasses
import types

import pytest

from domain.agents._internal.tools import ToolRegistry
from domain.generate._internal.turn_callbacks import AXES, TurnCallbacks
from domain.generate.engine import InferenceEngine, TurnRequest
from domain.infrastructure._internal.errors import AppError


class RecordingToolRegistry(ToolRegistry):
    """Real registry with a counting ``list_tools`` — proves the injected one is used."""

    def __init__(self):
        super().__init__(register_defaults=False)
        self.list_calls = 0

    def list_tools(self):
        self.list_calls += 1
        return super().list_tools()


class FakeProvider:
    def __init__(self, tokens=("hello", " world")):
        self.tokens = list(tokens)
        self.calls = 0

    async def chat_stream(self, messages, **kwargs):
        self.calls += 1
        for token in self.tokens:
            yield token


class FakeMemory:
    def __init__(self):
        self.calls = []

    async def remember_facts_async(self, user_msg, text):
        self.calls.append((user_msg, text))
        return ["fact-1"]


class FakeRAG:
    def __init__(self, chunks=0):
        self.chunks = chunks
        self.queries = 0

    def stats(self):
        return {"total_chunks": self.chunks}

    def query(self, *args, **kwargs):
        self.queries += 1
        return []


def _request(**overrides):
    base = {
        "messages": [{"role": "user", "content": "hi"}],
        "use_rag": False,
    }
    base.update(overrides)
    return TurnRequest(**base)


async def _collect(engine, req):
    out = []
    async for item in engine.stream(req):
        out.append(item)
    return out


async def _result(engine, req):
    items = await _collect(engine, req)
    final = items[-1]
    assert hasattr(final, "text")
    return final


def _bundle(events, **overrides):
    """A bundle whose every observational callback records itself."""
    provider = FakeProvider()
    memory = FakeMemory()
    rag = FakeRAG()
    frame = types.SimpleNamespace(layers=[], system_extra="")
    ctx = object()
    sentinel_registry = RecordingToolRegistry()

    def rec(name):
        def fn(*args, **kwargs):
            events.append((name, args, kwargs))
            return None

        return fn

    def provider_fn():
        events.append(("get_provider", (), {}))
        return provider

    def status_fn():
        events.append(("get_model_status", (), {}))
        return {"ready": True}

    def memory_fn():
        events.append(("check_memory_pressure", (), {}))
        return None

    def breaker_fn(prov):
        events.append(("check_circuit_breaker", (prov,), {}))

    def scope_fn(session_id, req):
        events.append(("resolve_turn_scope", (session_id, req), {}))
        return frozenset({"temperature"})

    def ctx_fn():
        events.append(("get_context_core", (), {}))
        return ctx

    async def frame_fn(core, session_id, user_msg, corr_id=None):
        events.append(("build_context_frame", (core, session_id, user_msg), {"corr_id": corr_id}))
        return frame, {}

    def enrich_fn(user_msg, use_cache, limit):
        events.append(("enrich_knowledge", (user_msg, use_cache, limit), {}))
        return {"facts": []}

    async def refl_fn(messages, corr_id):
        events.append(("apply_consciousness_reflection", (messages, corr_id), {}))
        return messages

    def type_fn():
        events.append(("get_model_type", (), {}))
        return "fake-model"

    def tools_fn():
        events.append(("tool_registry", (), {}))
        return sentinel_registry

    def count_fn(text):
        events.append(("count_tokens", (text,), {}))
        return 7

    def post_gen_fn(text, user_msg, session_id, started_at, req, ctx_core, *extra, corr_id=None):
        events.append(
            (
                "run_post_gen_tasks",
                (text, user_msg, session_id, started_at, req, ctx_core),
                {"corr_id": corr_id, "extra": extra},
            )
        )
        return {}

    def memory_service_fn():
        events.append(("get_memory_service", (), {}))
        return memory

    def ready_fn():
        events.append(("is_rag_service_ready", (), {}))
        return False

    def rag_fn():
        events.append(("get_rag_service", (), {}))
        return rag

    fields = dict(
        get_provider=provider_fn,
        get_model_status=status_fn,
        check_memory_pressure=memory_fn,
        check_circuit_breaker=breaker_fn,
        resolve_turn_scope=scope_fn,
        get_context_core=ctx_fn,
        build_context_frame=frame_fn,
        enrich_knowledge=enrich_fn,
        apply_consciousness_reflection=refl_fn,
        get_model_type=type_fn,
        tool_registry=tools_fn,
        count_tokens=count_fn,
        run_post_gen_tasks=post_gen_fn,
        get_memory_service=memory_service_fn,
        is_rag_service_ready=ready_fn,
        get_rag_service=rag_fn,
    )
    fields.update(overrides)
    return TurnCallbacks(**fields), provider, memory, rag, sentinel_registry


def test_axes_cover_every_field_exactly_once():
    fields = {f.name for f in dataclasses.fields(TurnCallbacks)}
    referenced = {name for names, _ in AXES.values() for name in names}
    assert referenced == fields - {"post_gen_extra"}
    assert set(AXES) == {
        "provider",
        "gates",
        "scope",
        "frame",
        "enrich",
        "consciousness",
        "post_gen",
        "token_count",
        "model_type",
        "circuit_breaker",
        "rag_memory",
        "tool_registry",
    }


def test_legacy_kwargs_build_the_same_bundle():
    provider = lambda: None  # noqa: E731
    status = lambda: {"ready": True}  # noqa: E731
    engine = InferenceEngine(get_provider=provider, get_model_status=status)
    assert isinstance(engine._callbacks, TurnCallbacks)
    assert engine._callbacks.get_provider is provider
    assert engine._callbacks.get_model_status is status
    assert engine._get_provider is provider


def test_bundle_and_kwargs_are_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        InferenceEngine(
            callbacks=TurnCallbacks(get_provider=lambda: None),
            get_model_status=lambda: {"ready": True},
        )
    with pytest.raises(ValueError, match="not both"):
        InferenceEngine(
            callbacks=TurnCallbacks(get_provider=lambda: None),
            post_gen_extra=(1,),
        )


def test_bundle_requires_a_callable_provider():
    with pytest.raises(ValueError, match="get_provider"):
        TurnCallbacks(get_provider=None)  # type: ignore[arg-type]


def test_bundle_rejects_non_callable_optional():
    with pytest.raises(ValueError, match="count_tokens"):
        TurnCallbacks(get_provider=lambda: None, count_tokens="nope")  # type: ignore[arg-type]


def test_max_context_length_kept_with_bundle():
    engine = InferenceEngine(
        callbacks=TurnCallbacks(get_provider=lambda: None),
        max_context_length=128,
    )
    assert engine._max_context_length == 128


async def test_every_axis_fires_at_its_documented_point():
    events: list[tuple] = []
    callbacks, provider, memory, rag, sentinel = _bundle(events)
    engine = InferenceEngine(callbacks=callbacks)

    req = _request(use_rag=True, use_consciousness=True)
    result = await _result(engine, req)

    names = [name for name, _, _ in events]
    assert names == [
        "get_model_status",
        "check_memory_pressure",
        "get_provider",
        "check_circuit_breaker",
        "resolve_turn_scope",
        "get_context_core",
        "build_context_frame",
        "enrich_knowledge",
        "is_rag_service_ready",
        "apply_consciousness_reflection",
        "get_model_type",
        "tool_registry",
        "count_tokens",
        "get_context_core",
        "run_post_gen_tasks",
        "get_memory_service",
    ]
    # Payloads: gate/scope/frame/enrich see the real turn values.
    assert events[4][1][0] == req.session_id
    assert events[4][1][1] is req
    assert events[6][1][0] is not None
    assert events[7][1] == ("hi", False, 5)
    assert events[10][0] == "get_model_type"
    assert events[12][1][0] == "hello world"
    assert events[14][1][1] == "hi"
    assert events[14][1][2] == req.session_id
    assert events[14][2]["corr_id"] == "stream"
    assert events[15][0] == "get_memory_service"

    assert result.text == "hello world"
    assert result.model == "fake-model"
    assert result.usage == {"completion_tokens": 7, "total_tokens": 7}
    assert provider.calls == 1
    assert rag.queries == 0  # not ready → no query, but readiness fired
    assert "get_rag_service" not in names
    assert result.memory == {"stored": True, "fact": "fact-1", "facts": ["fact-1"]}
    assert sentinel.list_calls > 0  # injected registry, not the default


async def test_rag_service_is_fetched_when_ready():
    events: list[tuple] = []
    callbacks, provider, memory, rag, sentinel = _bundle(events, is_rag_service_ready=lambda: True)
    engine = InferenceEngine(callbacks=callbacks)

    req = _request(use_rag=True)
    result = await _result(engine, req)

    assert "get_rag_service" in [name for name, _, _ in events]
    assert rag.queries == 0  # zero chunks → no query, but the service was fetched
    assert result.text == "hello world"


async def test_observational_failures_are_fail_open():
    async def boom(*args, **kwargs):
        raise RuntimeError("boom")

    def sync_boom(*args, **kwargs):
        raise RuntimeError("boom")

    callbacks = TurnCallbacks(
        get_provider=lambda: FakeProvider(),
        resolve_turn_scope=sync_boom,
        build_context_frame=boom,
        enrich_knowledge=sync_boom,
        apply_consciousness_reflection=boom,
        count_tokens=sync_boom,
        run_post_gen_tasks=sync_boom,
        get_memory_service=sync_boom,
        get_model_type=sync_boom,
        tool_registry=sync_boom,
        is_rag_service_ready=lambda: True,
        get_rag_service=sync_boom,
    )
    engine = InferenceEngine(callbacks=callbacks)

    req = _request(use_rag=True, use_consciousness=True)
    result = await _result(engine, req)

    assert result.text == "hello world"
    assert result.model == req.model  # model-type fallback
    assert result.usage["completion_tokens"] == 0  # count-token fallback
    assert result.memory is None
    assert result.consciousness is None


@pytest.mark.parametrize(
    "overrides,match",
    [
        (
            {
                "get_model_status": lambda: {
                    "ready": False,
                    "reason": "not loaded",
                    "code": "E_NOT_READY",
                    "status": 503,
                }
            },
            "not loaded",
        ),
        ({"check_memory_pressure": lambda: "low memory"}, "low memory"),
    ],
)
async def test_gates_reject_the_turn(overrides, match):
    callbacks = TurnCallbacks(get_provider=lambda: FakeProvider(), **overrides)
    engine = InferenceEngine(callbacks=callbacks)
    with pytest.raises(AppError, match=match):
        await _result(engine, _request())


async def test_circuit_breaker_apperror_rejects():
    def breaker(provider):
        raise AppError(message="breaker open", code="E_BREAKER", http_status=503)

    engine = InferenceEngine(
        callbacks=TurnCallbacks(get_provider=lambda: FakeProvider(), check_circuit_breaker=breaker)
    )
    with pytest.raises(AppError, match="breaker open"):
        await _result(engine, _request())

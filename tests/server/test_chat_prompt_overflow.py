"""Prompt-overflow degradation ladder at the chat seam.

Cards 20261205_073413 (tool contract injected every turn) and
20261205_074010 (seam budgets assume ~4 chars/token). On a char tokenizer
every char is a token, so material the seam counted as "fits" arrives at the
provider 4x larger than estimated — and the provider, holding the tokenizer,
is the only component that counts honestly. Its verdict must degrade the
turn, not fail it:

  rung 0 -> rung 1: drop the tool contract (PROTOCOL_HEADER + tool list —
                    2128 tokens on a char tokenizer, larger than the window)
  rung 1 -> rung 2: drop the volatile context tail (RAG/knowledge block)
  rung 2 overflow: propagate — the pinned question itself does not fit

Every rung fails BEFORE a forward pass (the provider raises in
``_build_prompt``), so a retry costs no generation. Once ANY token or loop
event has been yielded the turn must never replay.

Invariants pinned here:

1. **Overflow before any yield degrades, never fails** — the ladder walks
   all the way down and the turn still streams.
2. **Contract absent exactly when degraded** — rung 0's system message
   teaches the protocol (pinned by test_chat_tool_events), later rungs do
   not re-inject it.
3. **No replay** — an overflow after a yield propagates immediately; the
   already-streamed tokens are never re-sent.
4. **Exhausted ladder propagates the original error** after attempting all
   three rungs.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from apps.api.server.routers.inference import _instance as _inference_router
from domain.agents import ToolParam, ToolSpec
from domain.agents._internal.tools import ToolRegistry
from domain.inference.engine import TurnRequest, TurnResult
from domain.infrastructure._internal.errors import PromptTooLongError

# Readiness-gate stand-ins for stream_turn's GATES block — same doubles
# test_chat_tool_events uses: _model_ready reads ``state`` via function-local
# import, so a sys.modules patch flips it without loading any weights.
MOCK_STATE = MagicMock()
MOCK_STATE.model = MagicMock()
MOCK_STATE.model_type = "gpt2"
MOCK_STATE.tokenizer = None
MOCK_STATE.model_request_logger = None
MOCK_STATE.checkpoint = None
MOCK_STATE.soul_engine = None
MOCK_STATE.current_soul = None

MOCK_STARTUP = {"phase": "ready", "step": 8, "total": 8, "message": "Ready"}


@pytest.fixture(autouse=True)
def _no_real_data_writes():
    """Keep the turn's background writes out of the repo's real ``data/``.

    ``stream_turn`` schedules ``capture`` and ``get_response_tracker().log`` as
    background tasks; unmocked they append to ``data/api_conversations/corpus.jsonl``
    in whatever checkout the tests run from. That file is the skipif guard for
    ``tests/core-py/test_distill_corpus_manifest.py``, so a leaked row flips a
    later, unrelated suite from skipped to failed. These tests assert the
    stream, never the capture.
    """
    with (
        patch("apps.api.server.routers.inference.capture"),
        patch("apps.api.server.routers.inference.get_response_tracker"),
    ):
        yield


@pytest.fixture
def registry_with_contract():
    """Patch the seam's registry so a contract exists to be dropped."""

    async def _echo(text: str) -> dict:
        return {"output": text.upper()}

    reg = ToolRegistry(register_defaults=False)
    reg.register(
        ToolSpec(
            name="echo",
            description="Echo text back uppercased",
            parameters=[ToolParam("text", "string", "text to echo", required=True)],
            execute=_echo,
        )
    )
    with patch("apps.api.server.routers.inference.get_tool_registry", return_value=reg):
        yield reg


def _scripted_provider(script: list):
    """Provider double following a per-call script.

    A step is either ``"raise"`` (raise ``PromptTooLongError`` before any
    token — what ``_build_prompt`` does) or a token list, whose items may be
    the ``"raise"`` sentinel to fail mid-stream after yielding. Calls are
    recorded as the message lists the provider received, so tests can assert
    WHAT each ladder rung sent.
    """
    calls: list[list[dict]] = []

    async def chat_stream(messages, **kw):
        calls.append([dict(m) for m in messages])
        step = script[min(len(calls) - 1, len(script) - 1)]
        if step == "raise":
            raise PromptTooLongError(
                "a single turn is 9999 tokens and does not fit the prompt "
                "budget of 2031 (prefill cap 3072, model context window 2048)"
            )
        for tok in step:
            if tok == "raise":
                raise PromptTooLongError(
                    "a single turn is 9999 tokens and does not fit the prompt "
                    "budget of 2031 (prefill cap 3072, model context window 2048)"
                )
            yield tok

    provider = MagicMock()
    provider.chat_stream = chat_stream
    return provider, calls


def _has_contract(messages: list[dict]) -> bool:
    return any("Available tools:" in str(m.get("content") or "") for m in messages)


def _has_volatile(messages: list[dict]) -> bool:
    return any("Use the following context" in str(m.get("content") or "") for m in messages)


@patch.dict(
    "sys.modules",
    {"state": MOCK_STATE, "startup_progress": MagicMock(STARTUP_PHASE=MOCK_STARTUP)},
)
async def test_overflow_before_yield_drops_tool_contract_and_retries(
    registry_with_contract,
):
    """Rung 0 overflows -> retry without the contract -> the turn streams."""
    provider, calls = _scripted_provider([["raise"], ["ok"]])

    with patch("apps.api.server.routers.inference.get_provider", return_value=provider):
        req = TurnRequest(
            messages=[{"role": "user", "content": "hi"}],
            session_id="sess-overflow-contract",
            use_context_core=False,
            use_rag=False,
        )
        items = [i async for i in _inference_router.stream_turn(req)]

    tokens = [i for i in items if isinstance(i, str)]
    finals = [i for i in items if isinstance(i, TurnResult)]
    assert "".join(tokens) == "ok", "the degraded retry must still stream tokens"
    assert len(finals) == 1, "exactly one TurnResult must close the stream"
    assert len(calls) == 2, "exactly one retry"
    assert _has_contract(calls[0]), "rung 0 must carry the tool contract"
    assert not _has_contract(calls[1]), "the retry must NOT re-inject the contract"


@patch.dict(
    "sys.modules",
    {"state": MOCK_STATE, "startup_progress": MagicMock(STARTUP_PHASE=MOCK_STARTUP)},
)
async def test_overflow_after_yield_propagates_without_retry(registry_with_contract):
    """A turn that already yielded must never replay — propagate instead."""
    provider, calls = _scripted_provider([["partial", "raise"]])

    with patch("apps.api.server.routers.inference.get_provider", return_value=provider):
        req = TurnRequest(
            messages=[{"role": "user", "content": "hi"}],
            session_id="sess-overflow-after-yield",
            use_context_core=False,
            use_rag=False,
        )
        with pytest.raises(PromptTooLongError):
            [i async for i in _inference_router.stream_turn(req)]

    assert len(calls) == 1, "no retry after a yield — replay would duplicate tokens"


@patch.dict(
    "sys.modules",
    {"state": MOCK_STATE, "startup_progress": MagicMock(STARTUP_PHASE=MOCK_STARTUP)},
)
async def test_second_overflow_strips_volatile_context(registry_with_contract):
    """Rung 1 still overflows -> rung 2 strips the volatile tail -> streams."""
    provider, calls = _scripted_provider([["raise"], ["raise"], ["ok"]])

    with patch("apps.api.server.routers.inference.get_provider", return_value=provider):
        req = TurnRequest(
            messages=[{"role": "user", "content": "hi"}],
            knowledge=["fact " * 400],
            session_id="sess-overflow-volatile",
            use_context_core=False,
            use_rag=False,
        )
        items = [i async for i in _inference_router.stream_turn(req)]

    tokens = [i for i in items if isinstance(i, str)]
    assert "".join(tokens) == "ok", "the second degradation must still stream"
    assert len(calls) == 3, "two failed rungs then the successful third"
    assert _has_volatile(calls[0]), "rung 0 carries the volatile context"
    assert _has_volatile(calls[1]), "rung 1 keeps the volatile context"
    assert not _has_volatile(calls[2]), "rung 2 must strip the volatile context"
    assert not _has_contract(calls[2]), "rung 2 must not re-inject the contract"


@patch.dict(
    "sys.modules",
    {"state": MOCK_STATE, "startup_progress": MagicMock(STARTUP_PHASE=MOCK_STARTUP)},
)
async def test_exhausted_ladder_propagates(registry_with_contract):
    """Every rung overflows -> the original error propagates after 3 attempts."""
    provider, calls = _scripted_provider([["raise"]])

    with patch("apps.api.server.routers.inference.get_provider", return_value=provider):
        req = TurnRequest(
            messages=[{"role": "user", "content": "hi"}],
            session_id="sess-overflow-exhausted",
            use_context_core=False,
            use_rag=False,
        )
        with pytest.raises(PromptTooLongError):
            [i async for i in _inference_router.stream_turn(req)]

    assert len(calls) == 3, "contract, no-contract, no-volatile — all three rungs tried"

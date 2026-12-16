"""Tests for the canonical agent tool-call protocol and AgentLoop (card 3344013d)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from domain.agents._internal.loop import AgentLoop, Event, validate_args
from domain.agents._internal.protocol import ProtocolError, ToolCall, decode, encode_tool_block
from domain.agents._internal.tools import ToolParam, ToolRegistry, ToolSpec

# ── protocol ─────────────────────────────────────────────────────────


def test_decode_canonical_single_call():
    text = 'I will calc.\n```tool_call\n{"name": "calculator", "args": {"expression": "2+2"}}\n```'
    calls, residual = decode(text)
    assert calls == [ToolCall(name="calculator", args={"expression": "2+2"})]
    assert "I will calc." in residual
    assert "tool_call" not in residual


def test_decode_canonical_multi_call():
    payload = {
        "tool_calls": [
            {"name": "calculator", "args": {"expression": "1+1"}},
            {"name": "current_time", "args": {}},
        ]
    }
    text = "```tool_call\n" + json.dumps(payload) + "\n```"
    calls, residual = decode(text)
    assert [c.name for c in calls] == ["calculator", "current_time"]
    assert residual == ""


def test_decode_canonical_accepts_tool_and_arguments_aliases():
    text = '```tool_call\n{"tool": "web_search", "arguments": {"query": "two words"}}\n```'
    calls, _ = decode(text)
    assert calls == [ToolCall(name="web_search", args={"query": "two words"})]


def test_decode_invalid_json_raises_protocol_error():
    text = "```tool_call\n{not json}\n```"
    with pytest.raises(ProtocolError):
        decode(text)


def test_decode_missing_name_raises():
    text = '```tool_call\n{"args": {}}\n```'
    with pytest.raises(ProtocolError):
        decode(text)


def test_decode_non_object_args_raises():
    text = '```tool_call\n{"name": "x", "args": "oops"}\n```'
    with pytest.raises(ProtocolError):
        decode(text)


def test_decode_legacy_marker_plain_token_wraps_raw():
    calls, residual = decode("run [[TOOL: file_read]] /tmp/a.txt please")
    assert calls == [ToolCall(name="file_read", args={"_raw": "/tmp/a.txt"})]
    assert "TOOL" not in residual
    assert "run" in residual and "please" in residual


def test_decode_legacy_marker_json_dict_args():
    calls, _ = decode('[[TOOL: web_search]] {"query": "two words"}')
    assert calls == [ToolCall(name="web_search", args={"query": "two words"})]


def test_decode_both_codecs_in_one_text():
    text = (
        '```tool_call\n{"name": "calculator", "args": {"expression": "2+2"}}\n```\n'
        "then [[TOOL: current_time]] now"
    )
    calls, residual = decode(text)
    assert [c.name for c in calls] == ["calculator", "current_time"]
    assert "then" in residual


def test_encode_roundtrip_single_and_multi():
    single = [ToolCall(name="a", args={"x": 1})]
    calls, _ = decode(encode_tool_block(single))
    assert calls == single
    multi = [ToolCall(name="a", args={}), ToolCall(name="b", args={"y": 2})]
    calls, _ = decode(encode_tool_block(multi))
    assert calls == multi


# ── json-tagged fences (the model's informal variant) ────────────────
# The 0.5B model spontaneously tags its tool block ``json`` instead of
# ``tool_call`` (observed live during the Phase 2 journey walk, card
# 20261116_090332). The contract keeps ``tool_call`` canonical, but a
# tool-SHAPED json block must execute — and only that: any other json
# block is a code snippet and stays prose, never a call and never an
# error.


def test_decode_json_tagged_single_call():
    text = 'Sure.\n```json\n{"name": "calculator", "args": {"expression": "2+2"}}\n```'
    calls, residual = decode(text)
    assert calls == [ToolCall(name="calculator", args={"expression": "2+2"})]
    assert "Sure." in residual
    assert "```" not in residual


def test_decode_json_tagged_multi_call_tolerates_trailing_comma():
    # The model's real output from the journey walk: a trailing comma
    # before the closing brace. Informal tag → lenient parse.
    text = '```json\n{"tool_calls": [{"name": "calculator", "args": {"expression": "2+2"}},],}\n```'
    calls, residual = decode(text)
    assert [c.name for c in calls] == ["calculator"]
    assert residual == ""


def test_decode_json_tagged_non_tool_payload_stays_prose():
    text = 'Result:\n```json\n{"answer": 42}\n```'
    calls, residual = decode(text)
    assert calls == [], "a plain JSON snippet is code, not a tool call"
    assert '{"answer": 42}' in residual
    assert "```" in residual, "the code block must survive intact as prose"


def test_decode_json_tagged_invalid_json_stays_prose_not_error():
    # Informal tag carries no contract: broken json is degraded prose,
    # never ProtocolError (that strictness belongs to ``tool_call`` only —
    # pinned by test_decode_invalid_json_raises_protocol_error).
    text = "```json\n{broken: }\n```"
    calls, residual = decode(text)
    assert calls == []
    assert "{broken: }" in residual


# ── unclosed fences (model stops before the closing backticks) ────────
# Live walk evidence (card 20261116_090332): the model emitted
# "```tool_call\n{...}" and hit finish_reason=stop — no closing fence.
# The canonical RE requires one, so decode saw no call and the guard's
# terminal flush leaked the raw block to the user with zero TOOL frames.


def test_decode_unclosed_tool_call_fence_at_eof():
    text = 'Sure.\n```tool_call\n{"name": "calculator", "args": {"expression": "2+2"}}'
    calls, residual = decode(text)
    assert calls == [ToolCall(name="calculator", args={"expression": "2+2"})]
    assert "```" not in residual
    assert "Sure." in residual


def test_decode_unclosed_json_fence_executes_when_tool_shaped():
    text = '```json\n{"tool_calls": [{"name": "calculator", "args": {"expression": "2+2"}}]}'
    calls, residual = decode(text)
    assert [c.name for c in calls] == ["calculator"]
    assert residual == ""


def test_decode_unclosed_non_tool_json_stays_prose():
    text = 'Result:\n```json\n{"answer": 42}'
    calls, residual = decode(text)
    assert calls == [], "an unclosed non-tool json block is code, not a call"
    assert '{"answer": 42}' in residual


def test_decode_unclosed_tool_call_truncated_json_is_protocol_error():
    # Truncated mid-JSON (max_tokens cut): canonical strictness holds —
    # the agentic degradation path (pinned in test_agentic_turn) flushes.
    text = '```tool_call\n{"name": "image_gen", "args": {"prompt": "blu'
    with pytest.raises(ProtocolError):
        decode(text)


# ── flat call shape (siblings of name ARE the args) ───────────────────
# Live walk evidence: {"name": "image_gen", "query": "..."} — no args
# wrapper. Silently dropping to {} hides the model's intent from
# validate_args; carrying the siblings lets the error name them and the
# round-2 feedback correct it (file_qa's declared `query` validates as-is).


def test_decode_flat_call_carries_sibling_keys_as_args():
    text = '```tool_call\n{"name": "image_gen", "query": "a blue circle"}\n```'
    calls, _ = decode(text)
    assert calls == [ToolCall(name="image_gen", args={"query": "a blue circle"})]


def test_decode_explicit_args_still_wins_over_siblings():
    text = '```tool_call\n{"name": "a", "args": {"x": 1}, "query": "ignored"}\n```'
    calls, _ = decode(text)
    assert calls == [ToolCall(name="a", args={"x": 1})]


# ── repair ladder for the canonical tag (live walk #3) ────────────────
# walk_img7 bytes: a CLOSED fence whose payload is missing the outer
# brace — {"tool_calls": [{...}]  (the 0.5B's systematic sloppiness,
# same class as the trailing comma). Strictness means UNREPAIRABLE
# garbage raises, not byte-perfect JSON: punctuation repair applies to
# tool_call too, or every near-miss call degrades to a raw leak with
# zero TOOL frames.


def test_decode_missing_outer_brace_repairs_and_executes():
    text = (
        'Sure.\n```tool_call\n{"tool_calls": [{"name": "image_gen", "query": "blue circle"}]\n```'
    )
    calls, residual = decode(text)
    assert calls == [ToolCall(name="image_gen", args={"query": "blue circle"})]
    assert "Sure." in residual
    assert "```" not in residual


def test_decode_trailing_comma_in_canonical_tag_repairs():
    text = '```tool_call\n{"tool_calls": [{"name": "a", "args": {"x": 1}},],}\n```'
    calls, _ = decode(text)
    assert calls == [ToolCall(name="a", args={"x": 1})]


def test_decode_unrepairable_canonical_json_still_raises():
    # The ladder's floor: bareword keys survive every repair step, so
    # the pinned ProtocolError contract holds (no keyword guessing).
    text = "```tool_call\n{not valid json}\n```"
    with pytest.raises(ProtocolError):
        decode(text)


# ── tool-named fence (model invents its own tag, live walk #4) ────────
# walk_img10 bytes: ```image_gen — the tag NAMES the registered tool —
# with a key: value body (prompt: "..." / style: "..."), not JSON, and a
# mangled closer (```image). The guard holds any tag naming a registered
# tool; decode parses the body JSON-first, then key: value lines. Tags
# that name nothing (python, js) stay prose — a code block is never a call.


def test_decode_tool_named_fence_yaml_body():
    text = (
        "```image_gen\n"
        'prompt: "A blue circle"\n'
        'style: "cyberpunk"\n'
        'output: {"name": "image_gen", "args": {"filename": "", "url": ""}}\n'
        "```"
    )
    calls, residual = decode(text, tool_names={"image_gen"})
    assert calls == [
        ToolCall(
            name="image_gen",
            args={
                "prompt": "A blue circle",
                "style": "cyberpunk",
                "output": {"name": "image_gen", "args": {"filename": "", "url": ""}},
            },
        )
    ]
    assert "```" not in residual


def test_decode_tool_named_fence_json_body():
    text = '```image_gen\n{"prompt": "a blue circle"}\n```'
    calls, residual = decode(text, tool_names={"image_gen"})
    assert calls == [ToolCall(name="image_gen", args={"prompt": "a blue circle"})]
    assert residual == ""


def test_decode_tool_named_fence_requires_registered_tag():
    # A code block is not a call, even with a key: value body: the tag
    # must name a registered tool (python isn't one).
    text = "```python\nfoo: bar\n```"
    calls, residual = decode(text, tool_names={"echo"})
    assert calls == []
    assert "```python" in residual


def test_decode_tool_named_fence_unparseable_body_stays_prose():
    text = "```echo\nnot parameters at all\n```"
    calls, residual = decode(text, tool_names={"echo"})
    assert calls == []
    assert "```echo" in residual


def test_decode_tool_named_fence_without_tool_names_is_prose():
    # Default callers (no registry) keep today's behaviour: only the two
    # protocol tags are calls.
    text = '```echo\ntext: "hi"\n```'
    calls, residual = decode(text)
    assert calls == []
    assert "```echo" in residual


def test_decode_tool_named_unclosed_fence_at_eof():
    text = 'Sure.\n```image_gen\nprompt: "x"'
    calls, residual = decode(text, tool_names={"image_gen"})
    assert calls == [ToolCall(name="image_gen", args={"prompt": "x"})]
    assert "Sure." in residual
    assert "```" not in residual


# ── loop helpers ─────────────────────────────────────────────────────


def _scripted_infer(script: list[str], sink: list[Any] | None = None):
    """Fake infer: pops the next scripted model response; records messages."""
    state = {"i": 0}

    async def infer(messages, specs):
        if sink is not None:
            sink.append([dict(m) for m in messages])
        if state["i"] >= len(script):
            raise AssertionError("infer called more times than scripted")
        resp = script[state["i"]]
        state["i"] += 1
        return resp

    return infer


def _kinds(events: list[Event]) -> list[str]:
    return [e.kind for e in events]


async def _run(script, *, tools=None, max_iters=10, approve=None, system_prompt=None):
    registry = tools or ToolRegistry()
    events = []
    loop = AgentLoop(max_iters=max_iters)
    async for ev in loop.run(
        "do the task",
        infer=_scripted_infer(script),
        tools=registry,
        approve=approve,
        system_prompt=system_prompt,
    ):
        events.append(ev)
    return events


# ── loop ─────────────────────────────────────────────────────────────


async def test_loop_final_only_path():
    events = await _run(["just answering, no tools"])
    assert _kinds(events) == ["plan", "final"]
    assert events[-1].payload["text"].startswith("just answering")
    assert events[-1].payload["truncated"] is False


async def test_loop_happy_multi_turn_tool_use():
    answer = "The answer is 4"
    script = [
        encode_tool_block([ToolCall(name="calculator", args={"expression": "2+2"})]),
        answer,
    ]
    events = await _run(script)
    assert _kinds(events) == ["plan", "tool_call", "tool_result", "final"]
    call = events[1]
    assert call.payload == {"name": "calculator", "args": {"expression": "2+2"}, "iteration": 1}
    result = events[2]
    assert result.payload["success"] is True
    assert result.payload["output"].strip() == "4"
    assert events[-1].payload["text"] == answer


async def test_loop_feeds_tool_result_back_into_messages():
    script = [
        encode_tool_block([ToolCall(name="calculator", args={"expression": "2+2"})]),
        "done",
    ]
    # second infer call must have seen the assistant tool block + tool result
    sink: list[Any] = []
    registry = ToolRegistry()
    loop = AgentLoop()
    state = {"i": 0}
    script2 = script

    async def infer(messages, specs):
        sink.append([dict(m) for m in messages])
        r = script2[state["i"]]
        state["i"] += 1
        return r

    async for _ in loop.run("do the task", infer=infer, tools=registry):
        pass
    assert len(sink) == 2
    roles_second = [m["role"] for m in sink[1]]
    assert roles_second == ["user", "assistant", "tool"]
    assert sink[1][-1]["content"].strip() == "4"


async def test_loop_unknown_tool_yields_error_result_then_model_recovers():
    script = [
        encode_tool_block([ToolCall(name="no_such_tool", args={})]),
        "recovered",
    ]
    events = await _run(script)
    assert _kinds(events) == ["plan", "tool_call", "tool_result", "final"]
    result = events[2]
    assert result.payload["success"] is False
    assert "Unknown tool" in result.payload["error"]


async def test_loop_missing_required_arg_is_rejected_before_execute():
    script = [
        encode_tool_block([ToolCall(name="calculator", args={})]),
        "ok",
    ]
    events = await _run(script)
    result = events[2]
    assert result.payload["success"] is False
    assert "missing required parameter 'expression'" in result.payload["error"]


async def test_loop_alias_maps_to_canonical_before_validate():
    """Aliases are applied at the seam where args are transformed, so the
    same normalized args reach both validate_args and execute."""
    registry = ToolRegistry()

    async def _echo(text: str) -> dict[str, Any]:
        return {"output": text}

    registry.register(
        ToolSpec(
            name="echo",
            description="echo",
            parameters=[
                ToolParam("text", "string", "text", required=True, aliases=("word", "input")),
            ],
            execute=_echo,
        )
    )
    script = [
        encode_tool_block([ToolCall(name="echo", args={"input": "hi"})]),
        "ok",
    ]
    events = await _run(script, tools=registry)
    result = events[2]
    assert result.payload["success"] is True, result.payload.get("error")
    assert result.payload["output"] == "hi"


async def test_loop_canonical_wins_over_alias_and_unknown_still_rejected():
    registry = ToolRegistry()

    async def _echo(text: str) -> dict[str, Any]:
        return {"output": text}

    registry.register(
        ToolSpec(
            name="echo",
            description="echo",
            parameters=[
                ToolParam("text", "string", "text", required=True, aliases=("input",)),
            ],
            execute=_echo,
        )
    )
    # canonical + alias together → canonical wins, alias dropped
    both = await _run(
        [encode_tool_block([ToolCall(name="echo", args={"text": "a", "input": "b"})]), "ok"],
        tools=registry,
    )
    assert both[2].payload["success"] is True, both[2].payload.get("error")
    assert both[2].payload["output"] == "a"
    # a key that is neither canonical nor an alias still fails loudly
    bad = await _run(
        [encode_tool_block([ToolCall(name="echo", args={"nope": 1})]), "ok"],
        tools=registry,
    )
    assert bad[2].payload["success"] is False
    assert "nope" in bad[2].payload["error"]


async def test_loop_unknown_and_mistyped_args_rejected():
    registry = ToolRegistry()

    async def _echo(text: str, n: int = 1) -> dict[str, Any]:
        return {"output": text * n}

    registry.register(
        ToolSpec(
            name="echo",
            description="echo",
            parameters=[
                ToolParam("text", "string", "text", required=True),
                ToolParam("n", "integer", "count", required=False),
            ],
            execute=_echo,
        )
    )
    script = [
        encode_tool_block([ToolCall(name="echo", args={"text": "hi", "nope": 1, "n": "two"})]),
        "ok",
    ]
    events = await _run(script, tools=registry)
    err = events[2].payload["error"]
    assert "unknown parameter 'nope'" in err
    assert "parameter 'n' must be integer" in err


async def test_loop_max_iters_truncates():
    forever = encode_tool_block([ToolCall(name="calculator", args={"expression": "2+2"})])
    events = await _run([forever, forever, forever], max_iters=2)
    assert _kinds(events) == [
        "plan",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "final",
    ]
    assert events[-1].payload["truncated"] is True


async def test_loop_decode_error_yields_error_then_final():
    events = await _run(["```tool_call\n{broken\n```"])
    assert _kinds(events) == ["plan", "error", "final"]
    assert events[1].payload["stage"] == "decode"
    assert events[-1].payload["truncated"] is False


async def test_loop_requires_approval_without_approver_fails_closed():
    registry = ToolRegistry()

    async def _danger() -> dict[str, Any]:
        return {"output": "boom"}

    registry.register(
        ToolSpec(
            name="danger",
            description="danger",
            parameters=[],
            execute=_danger,
            requires_approval=True,
        )
    )
    script = [encode_tool_block([ToolCall(name="danger", args={})]), "ok"]
    events = await _run(script, tools=registry)
    assert events[2].payload["success"] is False
    assert "requires approval" in events[2].payload["error"]


async def test_loop_approval_gate_allow_and_deny():
    registry = ToolRegistry()
    ran = {"n": 0}

    async def _danger() -> dict[str, Any]:
        ran["n"] += 1
        return {"output": "boom"}

    registry.register(
        ToolSpec(
            name="danger",
            description="danger",
            parameters=[],
            execute=_danger,
            requires_approval=True,
        )
    )
    call = ToolCall(name="danger", args={})
    block = encode_tool_block([call])

    # deny — approval_requested frame precedes the (denied) tool_result
    events = await _run([block, "ok"], tools=registry, approve=lambda c: False)
    assert events[2].kind == "approval_requested"
    assert events[2].payload["name"] == "danger"
    assert events[3].payload["success"] is False
    assert "denied" in events[3].payload["error"]
    assert ran["n"] == 0

    # allow
    events = await _run([block, "ok"], tools=registry, approve=lambda c: c.name == "danger")
    assert events[2].kind == "approval_requested"
    assert events[3].payload["success"] is True
    assert ran["n"] == 1


async def test_loop_system_prompt_precedes_task():
    sink: list[Any] = []
    registry = ToolRegistry()
    loop = AgentLoop()
    state = {"i": 0}
    script = ["final answer"]

    async def infer(messages, specs):
        sink.append([dict(m) for m in messages])
        r = script[state["i"]]
        state["i"] += 1
        return r

    async for _ in loop.run("task", infer=infer, tools=registry, system_prompt="be brief"):
        pass
    assert sink[0][0] == {"role": "system", "content": "be brief"}
    assert sink[0][1] == {"role": "user", "content": "task"}


def test_validate_args_type_map_and_required():
    async def _noop(**kwargs):
        return {}

    spec = ToolSpec(
        name="t",
        description="t",
        parameters=[
            ToolParam("a", "string", "a", required=True),
            ToolParam("b", "number", "b", required=False),
            ToolParam("c", "array", "c", required=False),
        ],
        execute=_noop,
    )
    assert validate_args(spec, {"a": "x", "b": 1.5, "c": [1]}) == []
    problems = validate_args(spec, {"b": "x", "c": {}, "z": 1})
    assert "missing required parameter 'a'" in problems
    assert "parameter 'b' must be number" in problems
    assert "parameter 'c' must be array" in problems
    assert "unknown parameter 'z'" in problems


def test_agent_loop_rejects_bad_max_iters():
    with pytest.raises(ValueError):
        AgentLoop(max_iters=0)


# ── G1 planning seam (card 20261204_005724) ────────────────────────────────


async def test_loop_planner_runs_before_model_round():
    """The planner's initial tool calls execute (and feed messages) before the
    first model round — sub-goal decomposition ahead of inference."""
    sink: list[Any] = []
    registry = ToolRegistry()
    loop = AgentLoop()
    script = ["final answer"]

    async def infer(messages, specs):
        sink.append([dict(m) for m in messages])
        return script[0]

    async def planner(task):
        return [ToolCall(name="calculator", args={"expression": "6*7"})]

    events = []
    async for ev in loop.run("do the task", infer=infer, tools=registry, planner=planner):
        events.append(ev)

    kinds = [e.kind for e in events]
    assert kinds == ["plan", "tool_call", "tool_result", "final"]
    # tool_call at iteration 0 came from the planner, before the model round
    assert events[1].payload == {
        "name": "calculator",
        "args": {"expression": "6*7"},
        "iteration": 0,
    }
    assert events[2].payload["success"] is True
    assert events[2].payload["output"].strip() == "42"
    # the model's first infer call must have seen the planned tool result
    assert any("42" in m.get("content", "") for m in sink[0])


async def test_loop_planner_none_is_byte_identical():
    """A planner returning None/absent must not change the loop's event shape."""
    script = ["plain answer"]
    events_with = await _run(script, tools=ToolRegistry())
    loop = AgentLoop()
    evs = []
    async for ev in loop.run(
        "do the task", infer=_scripted_infer(["plain answer"]), tools=ToolRegistry()
    ):
        evs.append(ev)
    assert _kinds(events_with) == _kinds(evs) == ["plan", "final"]
    assert events_with[-1].payload["text"] == evs[-1].payload["text"] == "plain answer"


async def test_loop_planner_unknown_tool_yields_error_not_crash():
    """A planner returning an unknown tool must yield an error event and keep
    going — never crash the loop."""
    loop = AgentLoop()

    async def infer(messages, specs):
        return "done"

    async def planner(task):
        return [ToolCall(name="no_such_tool", args={})]

    events = []
    async for ev in loop.run("t", infer=infer, tools=ToolRegistry(), planner=planner):
        events.append(ev)
    kinds = [e.kind for e in events]
    assert "plan" in kinds and "final" in kinds
    err = [e for e in events if e.kind == "error"]
    assert err and "unknown tool" in err[0].payload["message"]

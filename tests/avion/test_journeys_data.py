"""avion.journeys: the metadata interpreter (step data -> TaskSteps).

Journeys are declared as data (e.g. packages/journeys' flows.toml); avion
interprets them. These tests pin the dispatch: every documented op builds a
TaskStep with the expected name/optional flag, and an unknown op fails at
load time rather than mid-sweep.
"""

from __future__ import annotations

import pytest

from avion.journeys import build_steps


def test_build_steps_dispatches_all_ops():
    steps = build_steps(
        [
            {"op": "goto", "url": "/chat", "verify": "Chat"},
            {"op": "wait", "text": "Chat"},
            {"op": "click", "text": "Train"},
            {"op": "click", "text": "Next: Configure", "optional": True},
            {"op": "click_button", "name": "Plugins"},
            {"op": "fill", "selector": "#task", "text": "hello"},
            {"op": "send", "prompt": "hi there"},
            {"op": "any_text", "texts": ["Result", "No AI model is running yet."], "timeout": 90},
            {"op": "exists", "selector": "button[data-x]", "description": "widget present"},
            {"op": "upload", "path": "/tmp/report.txt"},
        ]
    )
    assert [s.name for s in steps] == [
        "goto /chat",
        "wait 'Chat'",
        "click 'Train'",
        "click 'Next: Configure'",
        "click button 'Plugins'",
        "fill #task",
        "send + assistant reply",
        "any of ('Result', 'No AI model is running yet.')",
        "exists: widget present",
        "upload report.txt",
    ]
    assert steps[3].optional is True
    assert all(s.optional is False for i, s in enumerate(steps) if i != 3)


def test_unknown_op_fails_loudly():
    with pytest.raises(ValueError, match="unknown journey step op: 'bogus'"):
        build_steps([{"op": "bogus"}])


def test_empty_data_builds_no_steps():
    assert build_steps([]) == []


def test_load_flows_parses_registry_metadata(tmp_path):
    path = tmp_path / "flows.toml"
    path.write_text(
        '[[flows]]\n'
        'id = "1-chat"\nlabel = "Chat"\nurl = "/chat"\n'
        'spec = "### 1. Chat That Remembers Me"\nowner = "web lane"\n'
        'tests = ["tests/test_example.py"]\n\n'
        '[[flows.steps]]\nop = "goto"\nurl = "/chat"\nverify = "Chat"\n\n'
        '[[flows]]\n'
        'id = "m1"\nlabel = "Mobile thing"\nurl = ""\n'
        'spec = "### Mobile: Thing"\nsurface = "mobile"\n',
        encoding="utf-8",
    )
    from avion.journeys import get_flow, load_flows

    flows = load_flows(path)
    assert [f.id for f in flows] == ["1-chat", "m1"]
    chat = get_flow(flows, "1-chat")
    assert chat.owner == "web lane"
    assert chat.tests == ("tests/test_example.py",)
    assert [s.name for s in chat.build()] == ["goto /chat"]
    assert get_flow(flows, "m1").build() == []  # mobile: no steps, no avion needed
    with pytest.raises(KeyError):
        get_flow(flows, "nope")


def test_journeys_main_list_needs_no_browser(tmp_path, capsys):
    path = tmp_path / "flows.toml"
    path.write_text(
        '[[flows]]\nid = "0-home"\nlabel = "Home"\nurl = "/"\n'
        'spec = "## Navigation & Layout (Plain English)"\n',
        encoding="utf-8",
    )
    from avion.journeys import journeys_main

    assert journeys_main(["--flows", str(path), "--list"]) == 0
    out = capsys.readouterr().out
    assert "0-home" in out and "Home" in out

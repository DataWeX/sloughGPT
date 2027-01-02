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

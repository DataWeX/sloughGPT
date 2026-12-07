"""Avion trajectory exporter — the avion → chat-sft bridge (card 20261106_104846)."""

from __future__ import annotations

import json

import pytest

from domain.training._internal.avion_trajectory_exporter import (
    CONTRACT_VERSION,
    build_corpus,
    extract_experiences,
    extract_skills,
    filter_records,
    read_experience_buffer,
    read_skill_library,
    write_jsonl,
)


def _action(kind: str, **params) -> dict:
    return {"action_type": kind, "params": params, "reasoning": "", "confidence": 1.0}


def _experience(task: str, action: dict, *, reward: float = 0.0, done: bool = False, **metadata):
    return {
        "task": task,
        "action": action,
        "reward": reward,
        "done": done,
        "metadata": metadata,
        "timestamp": 0.0,
    }


def _buffer() -> list[dict]:
    return [
        _experience("open settings", _action("mouse_click", x=1, y=2)),
        _experience("open settings", _action("done"), reward=1.0, done=True, success=True),
        _experience("delete account", _action("mouse_click", x=9, y=9), done=True, success=False),
        _experience("", _action("wait"), done=True, success=True),
    ]


def test_buffer_and_skills_round_trip_through_the_chat_sft_contract(tmp_path):
    buffer_path = tmp_path / "experiences.json"
    buffer_path.write_text(json.dumps(_buffer()), encoding="utf-8")
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "open-settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "open-settings",
                "description": "Open the settings panel",
                "actions": [_action("mouse_click", x=1, y=2), _action("done")],
                "source_task": "open settings",
                "uses": 3,
                "successes": 3,
                "failures": 0,
                "source_hash": "abc123",
                "created_at": 0.0,
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "trajectories.jsonl"
    stats = build_corpus(buffer_path=buffer_path, skills_dir=skills_dir, out_path=out)

    assert stats["kept"] == 2  # one successful episode + one proven skill
    assert stats["unsuccessful"] == 1
    assert stats["written"] == 2

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {row["source"] for row in rows} == {"avion"}
    assert {row["meta"]["contract"] for row in rows} == {CONTRACT_VERSION}
    assert {row["split"] for row in rows} <= {"train", "heldout"}

    # The adapter that owns the noun consumes the producer's output unchanged.
    from domain.training._internal.chat_sft_adapter import build

    batch = build(out, split=None)
    assert len(batch) == 2
    assert "Tool call: mouse_click" in batch[0]
    assert "User: Task: open settings" in batch[0]


def test_split_is_deterministic_across_runs(tmp_path):
    records = [
        {"id": f"avion-{i}-x", "source": "avion", "messages": [], "meta": {"contract": "c"}}
        for i in range(20)
    ]
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(records, first)
    write_jsonl(records, second)
    assert first.read_text() == second.read_text()


def test_failed_episode_is_dropped_unless_include_failures():
    candidates = extract_experiences(_buffer())
    kept, stats = filter_records(candidates, require_success=True)
    assert stats["unsuccessful"] == 1
    assert all(record["meta"]["success"] for record in kept)

    kept_all, _ = filter_records(candidates, require_success=False)
    assert len(kept_all) == len(kept) + 1


def test_verifier_verdict_beats_the_agents_done_flag():
    """``metadata.success`` is the oracle; ``done`` is only the agent's claim."""
    episodes = [
        _experience("t", _action("done"), done=True, success=False),
    ]
    (record,) = extract_experiences(episodes)
    assert record["meta"]["success"] is False


def test_task_change_starts_a_new_episode():
    episodes = [
        _experience("a", _action("mouse_click")),
        _experience("b", _action("mouse_click"), done=True, success=True),
    ]
    records = extract_experiences(episodes)
    assert [record["meta"]["task"] for record in records] == ["a", "b"]


def test_duplicate_trajectories_are_counted_not_kept():
    step = _experience("same", _action("done"), done=True, success=True)
    candidates = extract_experiences([step, dict(step)])
    kept, stats = filter_records(candidates)
    assert stats["duplicate"] == 1
    assert len(kept) == 1


def test_low_success_rate_skill_is_not_training_material():
    skills = [
        {
            "name": "flaky",
            "description": "flaky",
            "actions": [_action("done")],
            "uses": 5,
            "successes": 1,
            "failures": 4,
        }
    ]
    kept, stats = filter_records(extract_skills(skills))
    assert stats["low_success_rate"] == 1
    assert kept == []


def test_unproven_skill_is_kept_with_a_null_rate():
    skills = [{"name": "new", "description": "new", "actions": [_action("done")]}]
    kept, _ = filter_records(extract_skills(skills))
    assert len(kept) == 1
    assert kept[0]["meta"]["success_rate"] is None


def test_malformed_artifacts_fail_loud(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        read_experience_buffer(bad)

    not_a_dir = tmp_path / "nope"
    with pytest.raises(ValueError, match="not a directory"):
        read_skill_library(not_a_dir)


def test_build_corpus_needs_a_source(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        build_corpus(out_path=tmp_path / "x.jsonl")

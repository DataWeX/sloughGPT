"""Avion trajectory exporter — avion replay data → chat-sft JSONL (card 20261106_104846).

Avion already records what the agent tried and whether it worked
(``avion/ai/learning.py`` ``ExperienceBuffer``, ``avion/ai/skills.py``
``SkillLibrary``), but nothing carried those trajectories into training. This
module is that missing **producer** — not a new adapter task.

ADR-002 §1 makes the adapter the noun (``chat-sft``) and the source config, so
the emitted records use the reserved contract
(``{messages, source, split}``) and ``chat_sft_adapter.build`` consumes them
unchanged. No new task enters ``adapter_registry.KNOWN_TASKS``.

Boundary: this reads avion's **artifacts** (the public ``to_dict`` shapes),
never imports ``avion``. The coupling is the JSON contract — rung 3 of the
boundary ladder — so avion can move without breaking training and training can
move without breaking avion.

Provenance: every record stamps ``meta.contract``, the prompt/observation
contract version. That is a different fact from avion's ``source_hash`` /
trajectory hash: the contract says *what the model was asked*, the hash says
*what it did*.

Loss scope (deliberate): ``chat-sft`` v1 trains full coverage over the rendered
chat text. A loss mask over the answer span only is a property of the
``chat-sft`` adapter, not of this producer, and must land there (one seam, one
place) rather than being re-invented per source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .session_exporter import assign_split

#: Version of the prompt/observation contract the samples were produced under.
#: Bump when the rendering below changes shape; old corpora then stay
#: distinguishable instead of silently mixing two contracts.
CONTRACT_VERSION = "avion-cu/v1"

#: ``source`` stamped on every record — the chat-sft contract's provenance field.
SOURCE = "avion"

#: Skills whose measured replay rate is below this are not training material.
MIN_SKILL_SUCCESS_RATE = 0.5


def read_experience_buffer(path: str | Path) -> list[dict[str, Any]]:
    """Read an ``ExperienceBuffer.save()`` artifact.

    avion writes a JSON **list** of ``Experience.to_dict()`` records. A mapping
    or a non-object element is a broken artifact, not an empty one — fail loud.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: experience buffer must be a JSON list")
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: experience {index} is not an object")
    return data


def read_skill_library(directory: str | Path) -> list[dict[str, Any]]:
    """Read a ``SkillLibrary.save()`` directory (one ``<name>.json`` per skill)."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"{directory}: skill library is not a directory")
    skills: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"{path}: skill record is not an object")
        skills.append(record)
    return skills


def _action_call(action: dict[str, Any]) -> dict[str, Any]:
    """One avion ``Action.to_dict()`` → a chat-sft ``tool_calls`` entry.

    The function name is the action type and the arguments are its params, so
    what the model is trained to emit is exactly what ``Action.from_dict``
    accepts back — round-trip identical, not merely similar.
    """
    return {
        "function": {
            "name": str(action.get("action_type") or ""),
            "arguments": json.dumps(action.get("params") or {}, sort_keys=True, ensure_ascii=False),
        }
    }


def _observation(experience: dict[str, Any]) -> str:
    """The step's observation text, when the recorder captured one."""
    metadata = experience.get("metadata") or {}
    if isinstance(metadata, dict):
        text = str(metadata.get("observation") or "").strip()
        if text:
            return text
    return ""


def _episode_success(episode: list[dict[str, Any]]) -> bool:
    """Execution-guided outcome: a verifier verdict if recorded, else ``done``.

    ``metadata.success`` is avion's own oracle (``Verifier``/``FeedbackLoop``);
    ``done`` is the agent's claim. The oracle wins when present — "instead of
    trusting the model's DONE, check the world".
    """
    for experience in episode:
        metadata = experience.get("metadata") or {}
        if isinstance(metadata, dict) and "success" in metadata:
            return bool(metadata["success"])
    return any(bool(experience.get("done")) for experience in episode)


def _episode_task(episode: list[dict[str, Any]]) -> str:
    return str(episode[0].get("task") or "").strip()


def _group_episodes(experiences: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Consecutive same-task steps, cut at ``done`` (one episode per terminal)."""
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for experience in experiences:
        task = str(experience.get("task") or "").strip()
        if current and (task != _episode_task(current) or current[-1].get("done")):
            episodes.append(current)
            current = []
        current.append(experience)
    if current:
        episodes.append(current)
    return episodes


def extract_experiences(
    experiences: list[dict[str, Any]],
    *,
    contract: str = CONTRACT_VERSION,
) -> list[dict[str, Any]]:
    """Group recorded steps into one candidate record per episode.

    A record is ``Task: <task>`` followed by one assistant ``tool_calls``
    message per action — the same plan → tool_calls → observation shape
    ``session_exporter`` emits, so one adapter renders both.
    """
    candidates: list[dict[str, Any]] = []
    for index, episode in enumerate(_group_episodes(experiences)):
        task = _episode_task(episode)
        actions = [
            step["action"]
            for step in episode
            if isinstance(step.get("action"), dict) and step["action"].get("action_type")
        ]
        if not task or not actions:
            continue
        messages: list[dict[str, Any]] = [{"role": "user", "content": f"Task: {task}"}]
        for step in episode:
            action = step.get("action")
            if not isinstance(action, dict) or not action.get("action_type"):
                continue
            messages.append(
                {"role": "assistant", "content": "", "tool_calls": [_action_call(action)]}
            )
            observation = _observation(step)
            if observation:
                messages.append({"role": "tool", "content": observation})
        rewards = [float(step.get("reward") or 0.0) for step in episode]
        candidates.append(
            {
                "id": f"avion-{index}-{_slug(task)}",
                "source": SOURCE,
                "messages": messages,
                "meta": {
                    "contract": contract,
                    "task": task,
                    "steps": len(actions),
                    "reward": round(max(rewards, default=0.0), 4),
                    "success": _episode_success(episode),
                },
            }
        )
    return candidates


def extract_skills(
    skills: list[dict[str, Any]],
    *,
    contract: str = CONTRACT_VERSION,
) -> list[dict[str, Any]]:
    """Distilled skills → the same candidate shape (a proven action sequence)."""
    candidates: list[dict[str, Any]] = []
    for index, skill in enumerate(skills):
        actions = [
            action
            for action in skill.get("actions") or []
            if isinstance(action, dict) and action.get("action_type")
        ]
        name = str(skill.get("name") or "").strip()
        if not name or not actions:
            continue
        description = str(skill.get("description") or "").strip()
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"Task: {description or name}"}
        ]
        for action in actions:
            messages.append(
                {"role": "assistant", "content": "", "tool_calls": [_action_call(action)]}
            )
        uses = int(skill.get("uses") or 0)
        successes = int(skill.get("successes") or 0)
        failures = int(skill.get("failures") or 0)
        measured = successes + failures
        candidates.append(
            {
                "id": f"avion-skill-{index}-{_slug(name)}",
                "source": SOURCE,
                "messages": messages,
                "meta": {
                    "contract": contract,
                    "skill": name,
                    "source_task": str(skill.get("source_task") or ""),
                    "steps": len(actions),
                    "success_rate": round(successes / measured, 4) if measured else None,
                    "source_hash": str(skill.get("source_hash") or ""),
                    "uses": uses,
                },
            }
        )
    return candidates


def _slug(text: str) -> str:
    keep = [ch.lower() if ch.isalnum() else "-" for ch in text]
    return "".join(keep).strip("-")[:40] or "task"


def _fingerprint(messages: list[dict[str, Any]]) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False)


def filter_records(
    candidates: list[dict[str, Any]],
    *,
    min_reward: float = 0.0,
    require_success: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep trajectories worth training on; count every rejection reason.

    Distinct from ``session_exporter.filter_records``: a session turn is judged
    by its synthesis text, an avion episode by the oracle's verdict. Same
    discipline (never silently drop, never keep an unproven run), different
    evidence.
    """
    stats = {
        "total": 0,
        "no_action": 0,
        "unsuccessful": 0,
        "low_reward": 0,
        "low_success_rate": 0,
        "duplicate": 0,
        "kept": 0,
    }
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for record in candidates:
        stats["total"] += 1
        messages = record["messages"]
        if not any(message.get("tool_calls") for message in messages):
            stats["no_action"] += 1
            continue
        meta = record["meta"]
        # ``success`` is the episode oracle's verdict; skills carry a
        # ``success_rate`` instead (and an unproven skill has neither), so only
        # an explicit verdict may drop a record here.
        if require_success and meta.get("success") is False:
            stats["unsuccessful"] += 1
            continue
        if float(meta.get("reward") or 0.0) < min_reward:
            stats["low_reward"] += 1
            continue
        rate = meta.get("success_rate")
        if rate is not None and float(rate) < MIN_SKILL_SUCCESS_RATE:
            stats["low_success_rate"] += 1
            continue
        fingerprint = _fingerprint(messages)
        if fingerprint in seen:
            stats["duplicate"] += 1
            continue
        seen.add(fingerprint)
        stats["kept"] += 1
        kept.append(record)
    return kept, stats


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> int:
    """Write chat-sft JSONL with the deterministic split assigned per record."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            row = dict(record)
            row["split"] = assign_split(str(record["id"]))
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def build_corpus(
    *,
    buffer_path: str | Path | None = None,
    skills_dir: str | Path | None = None,
    out_path: str | Path,
    contract: str = CONTRACT_VERSION,
    min_reward: float = 0.0,
    require_success: bool = True,
) -> dict[str, Any]:
    """Buffer + skill library → one chat-sft JSONL. Returns the write stats."""
    if buffer_path is None and skills_dir is None:
        raise ValueError("need at least one of buffer_path / skills_dir")
    candidates: list[dict[str, Any]] = []
    if buffer_path is not None:
        candidates.extend(
            extract_experiences(read_experience_buffer(buffer_path), contract=contract)
        )
    if skills_dir is not None:
        candidates.extend(extract_skills(read_skill_library(skills_dir), contract=contract))
    kept, stats = filter_records(candidates, min_reward=min_reward, require_success=require_success)
    written = write_jsonl(kept, out_path)
    stats["written"] = written
    stats["out_path"] = str(out_path)
    stats["contract"] = contract
    return stats

"""OpenCode session capture: raw event store → training and context views.

Reads sessions through the documented OpenCode HTTP API — ``opencode api``
handles service discovery and authentication, so this is the SDK/session
read path, never a storage scrape.

Card 20261123_135823 built the training view (plan → tool_calls → observation
→ synthesis, ``filter_records`` discipline, chat-sft JSONL). Card
20261123_135115 adds the two-artifact capture the vision asked for:

- **raw** — ``normalize_session`` turns a full transcript into lossless events
  and ``append_raw_events`` stores them append-only (nothing discarded);
- **context** — ``build_context_view`` derives near-raw per-turn summaries for
  brainstorm retrieval;
- **training** — ``events_to_messages`` rebuilds the message stream so the
  existing ``extract_trajectories`` + ``filter_records`` path runs from the raw
  events, not a second fetch.

Both views are rebuildable from the raw store; only the raw store is canonical.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from hashlib import blake2b
from pathlib import Path

from domain.agents._internal.run_history import looks_like_refusal

# Curation caps (chars): session logs carry megabyte-scale reasoning and
# command output — training strings stay bounded, heads kept.
PLAN_MAX = 500
OBSERVATION_MAX = 2000
SYNTHESIS_MAX = 2000
HELDOUT_PERCENT = 16  # matches the seed's 63/12 train/heldout ratio

# Raw capture is lossless (no caps). The context view is a retrieval summary,
# so it bounds strings; commands/files keep a short preview and a bounded list.
CONTEXT_MAX = 4000
CONTEXT_LIST_MAX = 20
PREVIEW_MAX = 200


def api_get(path: str) -> dict:
    """One documented OpenCode API call (discovery/auth handled by the CLI)."""
    proc = subprocess.run(
        ["opencode", "api", "get", path],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"opencode api {path} failed: {proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout)


def list_sessions(*, api=api_get) -> list[dict]:
    """Every session the server knows, following the cursor to exhaustion.

    The server's cursor is ``{previous, next}`` (a bare string is also
    accepted); forward pagination rides ``next``.
    """
    items: list[dict] = []
    next_cursor: str | None = None
    seen_cursors: set[str] = set()
    while True:
        path = "/api/session" + (f"?cursor={next_cursor}" if next_cursor else "")
        page = api(path)
        items.extend(page.get("data", []))
        cursor = page.get("cursor")
        next_cursor = cursor.get("next") if isinstance(cursor, dict) else cursor
        if not next_cursor or next_cursor in seen_cursors:
            return items
        seen_cursors.add(str(next_cursor))


def export_session(session_id: str, *, api=api_get) -> list[dict]:
    """Full transcript in one export call (``{data: {info, messages}}``)."""
    payload = api(f"/api/experimental/session/{session_id}/export")
    return (payload.get("data") or {}).get("messages") or []


def _normalize_part(part: dict) -> dict:
    """One assistant part → a stable event part; unknown fields kept under meta."""
    ptype = str(part.get("type") or "")
    out: dict = {"type": ptype}
    if "text" in part:
        out["text"] = part["text"]
    if ptype == "tool":
        out["tool"] = {
            "name": str(part.get("name") or ""),
            "state": part.get("state") or {},
        }
        extra = {
            key: value
            for key, value in part.items()
            if key not in ("type", "text", "name", "state")
        }
    else:
        extra = {key: value for key, value in part.items() if key not in ("type", "text")}
    if extra:
        out["meta"] = extra
    return out


def _denormalize_part(part: dict) -> dict:
    """Inverse of ``_normalize_part`` for the fields the training extractor reads."""
    out: dict = {"type": part.get("type") or ""}
    if "text" in part:
        out["text"] = part["text"]
    tool = part.get("tool")
    if isinstance(tool, dict):
        out["name"] = tool.get("name") or ""
        out["state"] = tool.get("state") or {}
    out.update(part.get("meta") or {})
    return out


def normalize_session(session_id: str, messages: list[dict]) -> list[dict]:
    """Full transcript → append-only normalized events (nothing discarded).

    One event per message. Assistant parts become ``{type, text?, tool?, meta?}``
    and the tool block keeps ``name`` + the whole ``state`` verbatim, so both
    derived views (training and context) can be rebuilt from the raw store.
    """
    events: list[dict] = []
    for seq, message in enumerate(messages):
        kind = str(message.get("type") or "")
        event: dict = {
            "session_id": session_id,
            "seq": seq,
            "message_id": message.get("id"),
            "kind": kind,
        }
        if "text" in message:
            event["text"] = message["text"]
        if kind == "assistant":
            event["parts"] = [
                _normalize_part(part)
                for part in (message.get("content") or [])
                if isinstance(part, dict)
            ]
            meta = {
                key: value
                for key, value in message.items()
                if key not in ("type", "id", "text", "content")
            }
        else:
            # Non-assistant messages keep their content verbatim (a system
            # message's content is a string, not a part list).
            meta = {
                key: value for key, value in message.items() if key not in ("type", "id", "text")
            }
        if meta:
            event["meta"] = meta
        events.append(event)
    return events


def events_to_messages(events: list[dict]) -> list[dict]:
    """Rebuild the message stream from normalized events (training-view input)."""
    messages: list[dict] = []
    for event in events:
        message: dict = {"type": event.get("kind") or ""}
        if event.get("message_id") is not None:
            message["id"] = event["message_id"]
        if "text" in event:
            message["text"] = event["text"]
        if "parts" in event:
            message["content"] = [_denormalize_part(part) for part in event["parts"]]
        message.update(event.get("meta") or {})
        messages.append(message)
    return messages


def is_repo_session(info: dict, repo_dirs) -> bool:
    """True for sessions run inside this repo's checkout family.

    ``repo_dirs`` is one root or a sequence (main checkout + every worktree —
    session directories anchor at the main checkout or a worktree path, never
    at a ``.wt-*`` copy).
    """
    directory = (info.get("location") or {}).get("directory") or ""
    if not directory:
        return False
    if isinstance(repo_dirs, (str, Path)):
        roots = [str(repo_dirs)]
    else:
        roots = [str(root) for root in repo_dirs]
    roots = [root.rstrip("/") for root in roots if root]
    return any(directory == root or directory.startswith(root + "/") for root in roots)


def repo_roots() -> list[str]:
    """Main checkout + every worktree of this repo (deduped, main first)."""
    roots: list[str] = []
    common = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"], capture_output=True, text=True
    )
    if common.returncode == 0 and common.stdout.strip():
        git_dir = Path(common.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = Path.cwd() / git_dir
        roots.append(str(git_dir.resolve().parent))
    listing = subprocess.run(
        ["git", "worktree", "list", "--porcelain"], capture_output=True, text=True
    )
    if listing.returncode == 0:
        for line in listing.stdout.splitlines():
            if line.startswith("worktree "):
                roots.append(line.split(" ", 1)[1].strip())
    deduped: list[str] = []
    for root in roots:
        if root not in deduped:
            deduped.append(root)
    return deduped


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def extract_trajectories(session_id: str, messages: list[dict]) -> list[dict]:
    """Every user turn → one candidate record (``filter_records`` judges it).

    Non-conversational message types (idle/system/synthetic/compaction/…)
    are ignored; turns with no visible prompt are not candidates.
    """
    records: list[dict] = []
    turn_idx = 0
    prompt: str | None = None
    body: list[dict] = []

    def flush() -> None:
        nonlocal prompt, body, turn_idx
        if prompt is None:
            return
        records.append(
            {
                "id": f"session-{session_id}-{turn_idx}",
                "source": "session",
                "messages": [{"role": "user", "content": _truncate(prompt, SYNTHESIS_MAX)}] + body,
            }
        )
        turn_idx += 1
        prompt, body = None, []

    for message in messages:
        kind = message.get("type")
        if kind == "user":
            flush()
            text = str(message.get("text") or "").strip()
            prompt = text or None  # empty prompt = no visible turn
            body = []
        elif kind == "assistant" and prompt is not None:
            parts = message.get("content") or []
            plan = _truncate(
                " ".join(p.get("text", "") for p in parts if p.get("type") == "reasoning").strip(),
                PLAN_MAX,
            )
            texts = _truncate(
                " ".join(p.get("text", "") for p in parts if p.get("type") == "text").strip(),
                SYNTHESIS_MAX,
            )
            tools = [p for p in parts if p.get("type") == "tool"]
            if tools:
                if texts:
                    body.append({"role": "assistant", "content": texts})
                for index, tool in enumerate(tools):
                    state = tool.get("state") or {}
                    if state.get("status") not in ("completed", "error"):
                        continue  # partial states are not observations
                    observation = "\n".join(
                        str(part.get("text", ""))
                        for part in (state.get("content") or [])
                        if isinstance(part, dict) and part.get("type") == "text"
                    ) or str(state.get("error") or "")
                    body.append(
                        {
                            "role": "assistant",
                            "content": plan if index == 0 else "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": str(tool.get("name") or ""),
                                        "arguments": json.dumps(
                                            state.get("input") or {}, ensure_ascii=False
                                        ),
                                    }
                                }
                            ],
                        }
                    )
                    if observation.strip():
                        body.append(
                            {
                                "role": "tool",
                                "content": _truncate(observation, OBSERVATION_MAX),
                            }
                        )
            elif texts:
                body.append({"role": "assistant", "content": texts})
    flush()
    return records


def _is_degenerate(text: str) -> bool:
    """Poison guard: tiny answers and character-collapse loops (step-2 discipline)."""
    stripped = text.strip()
    if len(stripped) < 8:
        return True
    counts = Counter(stripped.lower())
    return max(counts.values()) / len(stripped) >= 0.9


def filter_records(candidates: list[dict]) -> tuple[list[dict], dict]:
    """Step-2 seed discipline: tool_calls required, no refusal/degenerate/dupes."""
    stats = {
        "total": 0,
        "no_tool": 0,
        "no_synthesis": 0,
        "refusal": 0,
        "degenerate": 0,
        "duplicate": 0,
        "kept": 0,
    }
    seen: set[str] = set()
    kept: list[dict] = []
    for record in candidates:
        stats["total"] += 1
        messages = record["messages"]
        if not any(message.get("tool_calls") for message in messages):
            stats["no_tool"] += 1
            continue
        last = messages[-1]
        synthesis = str(last.get("content") or "") if last.get("role") == "assistant" else ""
        if not synthesis.strip():
            stats["no_synthesis"] += 1
            continue
        if looks_like_refusal(synthesis):
            stats["refusal"] += 1
            continue
        if _is_degenerate(synthesis):
            stats["degenerate"] += 1
            continue
        fingerprint = blake2b(
            json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        if fingerprint in seen:
            stats["duplicate"] += 1
            continue
        seen.add(fingerprint)
        stats["kept"] += 1
        kept.append(record)
    return kept, stats


def assign_split(record_id: str) -> str:
    """Deterministic ~16% heldout split (content-independent, stable across runs)."""
    digest = blake2b(record_id.encode("utf-8"), digest_size=8).digest()
    return "heldout" if digest[0] % 100 < HELDOUT_PERCENT else "train"


def _preview(value: object) -> str:
    text = str(value or "").strip()
    return text if len(text) <= PREVIEW_MAX else text[:PREVIEW_MAX] + "…"


def build_context_view(events: list[dict], *, max_chars: int = CONTEXT_MAX) -> list[dict]:
    """Raw events → one near-raw summary per user turn (brainstorm retrieval).

    This is the context view, not the training view: prose, tool names,
    commands and touched files are kept for recall; the seed discipline
    (tool_calls required, refusal/degeneracy/dedupe) still applies only to
    ``filter_records`` on the training path.
    """
    turns: list[dict] = []
    current: dict | None = None

    def start(event: dict) -> dict:
        turn = {
            "session_id": event.get("session_id"),
            "turn": len(turns),
            "user": str(event.get("text") or "").strip(),
            "assistant": [],
            "tools": Counter(),
            "commands": [],
            "files": [],
        }
        turns.append(turn)
        return turn

    for event in events:
        kind = event.get("kind")
        if kind == "user":
            current = start(event)
        elif kind == "assistant" and current is not None:
            for part in event.get("parts") or []:
                ptype = part.get("type")
                if ptype == "text":
                    text = str(part.get("text") or "").strip()
                    if text:
                        current["assistant"].append(text)
                elif ptype == "tool":
                    tool = part.get("tool") or {}
                    state = tool.get("state") or {}
                    name = str(tool.get("name") or "")
                    if name:
                        current["tools"][name] += 1
                    tool_input = state.get("input") or {}
                    if isinstance(tool_input, dict):
                        command = tool_input.get("command")
                        if (
                            isinstance(command, str)
                            and command.strip()
                            and command not in current["commands"]
                            and len(current["commands"]) < CONTEXT_LIST_MAX
                        ):
                            current["commands"].append(_preview(command))
                        for key in ("filePath", "path"):
                            value = tool_input.get(key)
                            if (
                                isinstance(value, str)
                                and value.strip()
                                and value not in current["files"]
                                and len(current["files"]) < CONTEXT_LIST_MAX
                            ):
                                current["files"].append(value)

    records: list[dict] = []
    for turn in turns:
        assistant = "\n".join(turn["assistant"]).strip()
        if len(assistant) > max_chars:
            assistant = assistant[:max_chars] + "…"
        if not turn["user"] and not assistant and not turn["tools"]:
            continue  # nothing retrievable in this turn
        records.append(
            {
                "session_id": turn["session_id"],
                "turn": turn["turn"],
                "user": turn["user"],
                "assistant": assistant,
                "tools": dict(turn["tools"].most_common()),
                "commands": turn["commands"],
                "files": turn["files"],
            }
        )
    return records


def _event_key(event: dict) -> str:
    message_id = event.get("message_id")
    if message_id:
        return f"{event.get('session_id')}:{message_id}"
    return f"{event.get('session_id')}:seq:{event.get('seq')}"


def append_raw_events(path: Path | str, events: list[dict]) -> int:
    """Append unseen events to the raw store; return how many were added.

    Append-only by construction: the file is opened in ``"a"`` mode and never
    rewritten, so a re-run over the same sessions adds nothing. A torn tail
    line (an earlier crash) is skipped instead of blocking new captures.

    First capture wins for a given ``(session_id, message_id)``: a message
    captured mid-stream is not replaced. Run the capture after a session
    settles when the final form matters.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if target.exists():
        with target.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    seen.add(_event_key(json.loads(line)))
                except (ValueError, TypeError):
                    continue
    added = 0
    with target.open("a", encoding="utf-8") as handle:
        for event in events:
            key = _event_key(event)
            if key in seen:
                continue
            seen.add(key)
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            added += 1
    return added


def build_yield_report(
    *,
    sessions: int,
    messages: int,
    events: int,
    raw_added: int,
    training: dict,
    context: int,
) -> dict:
    """Honest capture yield: what was seen, what was kept, why the rest dropped."""
    return {
        "sessions": sessions,
        "messages": messages,
        "events": events,
        "raw_added": raw_added,
        "turns": training.get("total", 0),
        "training": dict(training),
        "context": context,
    }

#!/usr/bin/env python3
"""Session capture: raw events → training + context views.

Reads this repo's OpenCode sessions through the documented API (``opencode
api``) and writes three artifacts:

- raw events, append-only and lossless (default
  ``~/.local/state/sloughgpt/session-capture/raw-events.jsonl``; ~5 MB per
  session — budget disk before a full 40-session capture);
- the context view, one near-raw summary per turn (brainstorm retrieval);
- the training view, chat-sft adapter JSONL (``{messages, source, split}``).

Usage (project env, repo root):

    ./scripts/python scripts/export_session_trajectories.py
    ./scripts/python scripts/export_session_trajectories.py --limit 10
    ./scripts/python scripts/export_session_trajectories.py --no-capture
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from domain.training._internal.session_exporter import (
    append_raw_events,
    assign_split,
    build_context_view,
    build_yield_report,
    events_to_messages,
    export_session,
    extract_trajectories,
    filter_records,
    is_repo_session,
    list_sessions,
    normalize_session,
    repo_roots,
)

STATE_DIR = Path.home() / ".local" / "state" / "sloughgpt" / "session-capture"


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        default=None,
        help="session directory filter (default: this repo's checkout family — "
        "main worktree + every linked worktree)",
    )
    parser.add_argument(
        "--out",
        default=str(repo_root / "tests" / "fixtures" / "session_trajectories.jsonl"),
        help="output JSONL path (chat-sft adapter records)",
    )
    parser.add_argument(
        "--raw-out",
        default=str(STATE_DIR / "raw-events.jsonl"),
        help="append-only raw event store (lossless capture)",
    )
    parser.add_argument(
        "--context-out",
        default=str(STATE_DIR / "context.jsonl"),
        help="derived per-turn context view for brainstorm retrieval",
    )
    parser.add_argument(
        "--report",
        default=str(STATE_DIR / "yield.json"),
        help="yield report (what was seen, kept and dropped)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="capture at most N repo sessions (0 = all)",
    )
    parser.add_argument(
        "--no-capture",
        action="store_true",
        help="skip raw/context writes (training export only)",
    )
    args = parser.parse_args()

    session_filter = args.repo_dir or repo_roots()
    sessions = list_sessions()
    ours = [s for s in sessions if is_repo_session(s, session_filter)]
    if args.limit:
        ours = ours[: args.limit]
    print(f"sessions: {len(ours)} in repo of {len(sessions)} total")

    records: list[dict] = []
    context_records: list[dict] = []
    totals = {
        "total": 0,
        "no_tool": 0,
        "no_synthesis": 0,
        "refusal": 0,
        "degenerate": 0,
        "duplicate": 0,
        "kept": 0,
    }
    failures: list[tuple[str, str]] = []
    raw_added = 0
    message_count = 0
    event_count = 0
    for info in ours:
        session_id = str(info.get("id") or "")
        try:
            messages = export_session(session_id)
            events = normalize_session(session_id, messages)
            message_count += len(messages)
            event_count += len(events)
            if not args.no_capture:
                raw_added += append_raw_events(args.raw_out, events)
                context_records.extend(build_context_view(events))
            # The training view is rebuilt from the raw events, not the fetch —
            # one read path, and the raw store is provably sufficient.
            kept, stats = filter_records(
                extract_trajectories(session_id, events_to_messages(events))
            )
        except Exception as exc:  # one broken session must not fudge the report
            failures.append((session_id, str(exc)))
            continue
        for key in totals:
            totals[key] += stats[key]
        for record in kept:
            record["split"] = assign_split(record["id"])
            records.append(record)

    if failures:
        print(f"FAILED to export {len(failures)} session(s) — nothing written:")
        for session_id, error in failures:
            print(f"  {session_id}: {error}")
        return 1

    report = build_yield_report(
        sessions=len(ours),
        messages=message_count,
        events=event_count,
        raw_added=raw_added,
        training=totals,
        context=len(context_records),
    )

    records.sort(key=lambda r: r["id"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))

    if not args.no_capture:
        context_out = Path(args.context_out)
        context_out.parent.mkdir(parents=True, exist_ok=True)
        context_records.sort(key=lambda r: (str(r["session_id"]), r["turn"]))
        context_out.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in context_records)
        )
        report["raw_out"] = str(args.raw_out)
        report["context_out"] = str(context_out)

    report_out = Path(args.report)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    train = sum(1 for r in records if r["split"] == "train")
    heldout = len(records) - train
    print(f"candidates: {totals['total']} turns across {len(ours)} sessions")
    print(
        "dropped:   "
        + ", ".join(
            f"{key}={totals[key]}"
            for key in ("no_tool", "no_synthesis", "refusal", "degenerate", "duplicate")
        )
    )
    print(f"kept:      {len(records)} records (train={train}, heldout={heldout})")
    if not args.no_capture:
        print(f"raw:       +{raw_added} new events ({event_count} seen) -> {args.raw_out}")
        print(f"context:   {len(context_records)} turn summaries -> {args.context_out}")
    print(f"wrote:     {out} ({out.stat().st_size:,} bytes)")
    print(f"yield:     {report_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

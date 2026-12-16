#!/usr/bin/env python3
"""Benchmark — shell agent-loop overhead (adapter + canonical loop).

What it measures: wall time of ``domain.shell AgentLoop.run()`` over a
scripted 2-step task (``read_file`` → ``answer``) with a fake REPL and a
scripted ``generate_fn`` — loop/adapter overhead only, no model inference,
no terminal I/O. The scripted replies use the canonical fenced
``tool_call`` block with the legacy ``tool`` key, which both the old shell
parser and the canonical protocol decode accept — so the same benchmark
runs before and after the shell loop's migration onto the canonical
``domain.agents`` loop, and the delta is the migration's overhead.

Usage:
    ./scripts/python scripts/benchmark_agent_loop.py [--runs 200]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path


def _fence(name: str, args: dict) -> str:
    return "```tool_call\n" + json.dumps({"tool": name, "args": args}) + "\n```"


class _FakeIO:
    def write(self, text: str, end: str = "\n") -> None:
        pass

    def read(self, prompt: str = "") -> str:
        return "y"


class _FakeRepl:
    def __init__(self) -> None:
        self.io = _FakeIO()
        self.printed: list[str] = []

    def _print(self, text: str = "") -> None:
        self.printed.append(text)

    def execute(self, command: str):
        return ("ok", 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=200)
    ns = parser.parse_args()

    from domain.shell._internal.agent_loop import AgentLoop

    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "note.txt"
        target.write_text("benchmark payload\n" * 5)
        replies = iter(
            [
                _fence("read_file", {"path": str(target)}),
                _fence("answer", {"message": "read it"}),
            ]
            * ns.runs
        )

        def generate(prompt: str) -> str:
            return next(replies)

        repl = _FakeRepl()
        start = time.perf_counter()
        for _ in range(ns.runs):
            loop = AgentLoop(repl, generate, max_iterations=15)
            result = loop.run("read the note")
            assert result == "read it", f"unexpected result: {result!r}"
        elapsed = time.perf_counter() - start

    per_run_ms = elapsed / ns.runs * 1000
    print(f"agent-loop benchmark: {ns.runs} runs in {elapsed:.3f}s")
    print(f"per run: {per_run_ms:.3f} ms (2 scripted steps: read_file -> answer)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Replay buffer — append-only .txt records of observed seam I/O.

Records are plain text blocks, one per observed call, separated by `---`.
JSONL is intentionally off: human-readable, grep-able, dependency-free.
Evaluation happens at read time in evaluate.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ReplayRecord:
    """Single observed call at a domain seam."""

    ts: str
    op: str
    domain: str
    module: str
    input: Any
    output: Any
    latency_ms: float
    error: bool
    descriptor_version: str

    def to_txt(self) -> str:
        lines = [
            f"ts={self.ts}",
            f"op={self.op}",
            f"domain={self.domain}",
            f"module={self.module}",
            f"input: {self.input!r}",
            f"output: {self.output!r}",
            f"latency_ms: {self.latency_ms}",
            f"error: {self.error}",
            f"descriptor_version: {self.descriptor_version}",
            "---",
        ]
        return "\n".join(lines) + "\n"

    @classmethod
    def from_txt(cls, block: str) -> "ReplayRecord":
        fields: dict[str, Any] = {}
        for line in block.strip().splitlines():
            if line == "---":
                continue
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
        return cls(
            ts=fields["ts"],
            op=fields["op"],
            domain=fields["domain"],
            module=fields["module"],
            input=fields.get("input", ""),
            output=fields.get("output", ""),
            latency_ms=float(fields.get("latency_ms", "0")),
            error=fields.get("error", "false").lower() == "true",
            descriptor_version=fields.get("descriptor_version", "1"),
        )


class ReplayBuffer:
    """Append-only buffer of replay records as .txt files.

    One file per day: data/self_loop/replays/YYYYMMDD.txt
    """

    def __init__(self, base_dir: str | Path = "data/self_loop/replays") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, ts: str) -> Path:
        day = ts[:8]  # YYYYMMDD
        return self.base_dir / f"{day}.txt"

    def append(self, record: ReplayRecord) -> Path:
        path = self._path_for(record.ts)
        with open(path, "a", encoding="utf-8") as f:
            f.write(record.to_txt())
        return path

    def read_day(self, day: str) -> list[ReplayRecord]:
        """Read all records for a day (YYYYMMDD). Returns empty list if missing."""
        path = self.base_dir / f"{day}.txt"
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
        blocks = [b for b in text.split("---") if b.strip()]
        return [ReplayRecord.from_txt(b) for b in blocks]

    def read_all(self) -> list[ReplayRecord]:
        """Read all replay records across all days."""
        records: list[ReplayRecord] = []
        if not self.base_dir.exists():
            return records
        for path in sorted(self.base_dir.glob("*.txt")):
            day = path.stem
            records.extend(self.read_day(day))
        return records

#!/usr/bin/env python3
"""Avion trajectories → chat-sft JSONL (card 20261106_104846).

Reads avion's replay artifacts (an ``ExperienceBuffer`` JSON and/or a
``SkillLibrary`` directory) and writes the reserved ``chat-sft`` contract
(``{messages, source, split}``), so ``chat_sft_adapter.build`` trains on them
with no new adapter task and no avion import.

Usage (project env, repo root):

    ./scripts/python scripts/export_avion_trajectories.py \
        --buffer ~/.cache/sloughgpt/avion/experiences.json \
        --skills ~/.cache/sloughgpt/avion/skills \
        --out data/avion_trajectories/trajectories.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from domain.training._internal.avion_trajectory_exporter import (
    CONTRACT_VERSION,
    build_corpus,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--buffer", type=Path, default=None, help="ExperienceBuffer JSON artifact")
    parser.add_argument("--skills", type=Path, default=None, help="SkillLibrary directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/avion_trajectories/trajectories.jsonl"),
        help="chat-sft JSONL to write (default: data/avion_trajectories/trajectories.jsonl)",
    )
    parser.add_argument("--contract", default=CONTRACT_VERSION, help="prompt/observation contract")
    parser.add_argument(
        "--min-reward", type=float, default=0.0, help="drop episodes below this peak reward"
    )
    parser.add_argument(
        "--include-failures",
        action="store_true",
        help="keep unsuccessful episodes (default: execution-guided, successes only)",
    )
    args = parser.parse_args(argv)

    if args.buffer is None and args.skills is None:
        parser.error("give --buffer and/or --skills")

    stats = build_corpus(
        buffer_path=args.buffer,
        skills_dir=args.skills,
        out_path=args.out,
        contract=args.contract,
        min_reward=args.min_reward,
        require_success=not args.include_failures,
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0 if stats["written"] else 1


if __name__ == "__main__":
    sys.exit(main())

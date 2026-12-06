#!/usr/bin/env python3
"""Drive the Cave Game voxel world with the avion observe/act loop.

    ./scripts/python scripts/minecraft_agent_demo.py [--seed N] [--size N]

This is the headless half of the shell's ``cave_game`` (Minecraft iteration 1).
It prints the world, runs a deterministic policy that mines the block ahead and
places a marker, and shows the step log — no JVM, no browser, no model. Swap the
policy for a ``ModelPolicy`` (``avion.envs.policy.Policy``) to let a model play.
"""

from __future__ import annotations

import argparse
import sys

from avion.envs.policy import build_front_marker_policy, run_episode
from avion.envs.tools import build_tool_registry
from avion.envs.voxel import PLACED, VoxelWorld


def _bar(title: str) -> None:
    print(f"\n{title}\n" + "─" * max(len(title), 40))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0x5EED, help="terrain seed (default 0x5EED)")
    parser.add_argument("--size", type=int, default=32, help="world size (default 32)")
    args = parser.parse_args(argv)

    world = VoxelWorld(size=args.size, seed=args.seed)

    _bar("Cave Game — Minecraft iteration 1 (headless)")
    print(world.observe()["hud"])
    print("\nlegend: # wall   0..5 terrain   . air   P placed   ^>v< you")
    print(world.render_map())

    registry = build_tool_registry()
    _bar("Agent tools (avion ToolRegistry)")
    print(registry.describe())

    _bar("Run: make the block ahead a placed marker")
    result = run_episode(world, build_front_marker_policy())
    for line in result.log:
        print(f"  {line}")
    print(f"\nsteps={result.steps} success={result.success}")

    _bar("After")
    print(world.observe()["hud"])
    print(world.render_map())

    reached = result.success and world.front_block() == PLACED
    print("\nGOAL REACHED" if reached else "\nFAILED — see log above")
    return 0 if reached else 1


if __name__ == "__main__":
    sys.exit(main())

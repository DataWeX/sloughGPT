"""Example worlds for the agent harness — deterministic environments.

Nothing here is a product surface: these are headless sandboxes an agent can
drive with no browser, network, model, or display, so the observe/act loop can
be developed and tested against a world whose state is fully known. The first
one is :mod:`avion.envs.voxel`, the logical half of the repository's existing
``cave_game`` (Minecraft iteration 1) shell program.
"""

from __future__ import annotations

from .tools import TOOL_SPECS, build_tool_registry, dispatch, make_world_executor
from .voxel import (
    AIR,
    DIRECTIONS,
    PLACED,
    TERRAIN_MAX,
    WALL,
    VoxelWorld,
    block_name,
)

__all__ = [
    "AIR",
    "DIRECTIONS",
    "PLACED",
    "TERRAIN_MAX",
    "TOOL_SPECS",
    "WALL",
    "VoxelWorld",
    "block_name",
    "build_tool_registry",
    "dispatch",
    "make_world_executor",
]

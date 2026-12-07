"""Voxel sandbox tests — determinism, walls, mine/place, tool contract, policy.

Synthetic only: no browser, network, model, JVM, or display. These pin the
headless half of the shell's ``cave_game`` so an agent can rely on it.
"""

from __future__ import annotations

import asyncio

from avion.envs.policy import build_front_marker_policy, run_episode
from avion.envs.tools import TOOL_SPECS, build_tool_registry, dispatch, make_world_executor
from avion.envs.voxel import AIR, PLACED, WALL, VoxelWorld, block_name


def test_determinism_same_seed_same_world():
    a = VoxelWorld(seed=1234)
    b = VoxelWorld(seed=1234)
    assert a.grid == b.grid
    assert a.observe()["hud"] == b.observe()["hud"]


def test_different_seed_differs():
    assert VoxelWorld(seed=1).grid != VoxelWorld(seed=2).grid


def test_border_is_all_wall():
    world = VoxelWorld(size=16, seed=7)
    n = world.size
    for x in range(n):
        assert world.grid[0][x] == WALL
        assert world.grid[n - 1][x] == WALL
    for y in range(n):
        assert world.grid[y][0] == WALL
        assert world.grid[y][n - 1] == WALL


def test_start_is_interior_and_faces_north():
    world = VoxelWorld(size=32)
    assert (world.px, world.py) == (16, 16)
    assert world.facing == "N"
    assert world.grid[world.py][world.px] != WALL


def test_move_blocked_by_wall():
    world = VoxelWorld(size=8)
    world.set_player(1, 1, "W")  # the western neighbour is the border
    ok, message = world.move("forward")
    assert not ok and "wall" in message
    assert (world.px, world.py) == (1, 1)


def test_move_open_cell():
    world = VoxelWorld(size=8)
    world.set_player(3, 3, "E")
    ok, _ = world.move("forward")
    assert ok and (world.px, world.py) == (4, 3)


def test_turn_cycles_clockwise():
    world = VoxelWorld(size=8)
    for expected in ("E", "S", "W", "N"):
        world.turn("right")
        assert world.facing == expected
    world.turn("left")
    assert world.facing == "W"


def test_mine_then_place_round_trip():
    world = VoxelWorld(size=8, seed=3)
    world.set_player(4, 4, "N")
    assert world.front_block() not in (WALL, AIR)

    ok, _ = world.mine()
    assert ok and world.front_block() == AIR
    assert world.inventory == 1 and world.mined_total == 1

    again, message = world.mine()
    assert not again and "already air" in message

    placed, _ = world.place()
    assert placed and world.front_block() == PLACED
    assert world.inventory == 0 and world.placed_total == 1

    occupied, message = world.place()
    assert not occupied and "occupied" in message


def test_place_requires_inventory():
    world = VoxelWorld(size=8)
    world.set_player(4, 4, "N")
    fx, fy = world.front()
    world.grid[fy][fx] = AIR  # an empty cell, but nothing to place
    assert world.inventory == 0
    ok, message = world.place()
    assert not ok and "no blocks" in message


def test_observe_shape():
    obs = VoxelWorld(size=8).observe()
    for key in ("position", "facing", "target", "target_name", "inventory", "ascii", "hud"):
        assert key in obs
    assert "^" in obs["ascii"] or ">" in obs["ascii"] or "v" in obs["ascii"] or "<" in obs["ascii"]


def test_block_name():
    assert block_name(WALL) == "wall"
    assert block_name(AIR) == "air"
    assert block_name(PLACED) == "placed"
    assert block_name(3) == "terrain-3"


def test_tool_registry_names():
    registry = build_tool_registry()
    expected = ["mc_mine", "mc_move", "mc_observe", "mc_place", "mc_turn"]
    assert registry.names == expected
    assert {spec.name for spec in TOOL_SPECS} == set(expected)


def test_dispatch_observe_and_unknown():
    world = VoxelWorld(size=8)
    observed = dispatch(world, "mc_observe", {})
    assert observed["success"] and observed["result"]["facing"] == "N"

    unknown = dispatch(world, "mc_dance", {})
    assert not unknown["success"] and "unknown" in unknown["error"]


def test_executor_is_async_and_shares_dispatch():
    world = VoxelWorld(size=8)
    executor = make_world_executor(world)

    observed = asyncio.run(executor.run("mc_observe", {}))
    assert observed["success"] and observed["result"]["facing"] == "N"

    mined = asyncio.run(executor.run("mc_mine", {}))
    assert mined["success"] and world.mined_total == 1


def test_policy_reaches_goal():
    world = VoxelWorld(size=16, seed=9)
    result = run_episode(world, build_front_marker_policy())
    assert result.success
    assert world.front_block() == PLACED
    assert world.mined_total >= 1 and world.placed_total >= 1


def test_policy_turns_away_from_wall():
    world = VoxelWorld(size=8)
    world.set_player(1, 1, "W")  # facing the border; policy must turn first
    result = run_episode(world, build_front_marker_policy())
    assert result.success
    assert world.front_block() == PLACED


def test_policy_can_stop_immediately():
    world = VoxelWorld(size=8)
    result = run_episode(world, lambda _obs: None)
    assert result.success and result.steps == 0 and result.log == []


def test_policy_budget_exhaustion_is_failure():
    world = VoxelWorld(size=8)
    spinning = lambda _obs: ("mc_turn", {"direction": "right"})  # noqa: E731
    result = run_episode(world, spinning, max_steps=5)
    assert not result.success and result.steps == 5 and len(result.log) == 5

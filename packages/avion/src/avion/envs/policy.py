"""Policies and the observe -> decide -> act loop for the voxel sandbox.

A policy is a pure function from an observation to one action (or ``None`` to
stop). That is the whole contract, which is the point: the same loop drives a
scripted miner today and a language model tomorrow — a model is a policy that
happens to call the network, not a second loop.

The shipped policy is deliberately dumb (walk up to a block, mine it, place a
marker) so it is a *deterministic* regression test of the environment. The model
seam is the type, not a placeholder: pass any ``Policy`` to :func:`run_episode`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .tools import dispatch
from .voxel import AIR, PLACED, WALL, VoxelWorld

__all__ = [
    "Action",
    "EpisodeResult",
    "Observation",
    "Policy",
    "build_front_marker_policy",
    "run_episode",
]

Observation = dict[str, Any]
#: (tool name, arguments) — exactly what ``dispatch`` / the executor consumes.
Action = tuple[str, dict[str, Any]]
Policy = Callable[[Observation], Action | None]


@dataclass
class EpisodeResult:
    """Outcome of one policy run: did it stop at a goal, and what did it do."""

    success: bool
    steps: int
    log: list[str] = field(default_factory=list)


def run_episode(world: VoxelWorld, policy: Policy, *, max_steps: int = 64) -> EpisodeResult:
    """Drive ``world`` with ``policy`` until it returns ``None`` or hits the budget.

    Success means the policy declared the goal reached (returned ``None``), not
    merely "ran out of steps" — an exhausted budget is a failure with a log, so a
    flaky policy cannot masquerade as a finish.
    """
    log: list[str] = []
    for step in range(max_steps):
        action = policy(world.observe())
        if action is None:
            return EpisodeResult(success=True, steps=step, log=log)
        tool, args = action
        result = dispatch(world, tool, args)
        if result.get("success"):
            log.append(f"{step:02d} {tool} {args or ''} -> ok: {result.get('result')}")
        else:
            log.append(f"{step:02d} {tool} {args or ''} -> refused: {result.get('error')}")
    return EpisodeResult(success=False, steps=max_steps, log=log)


def build_front_marker_policy(*, target: int = PLACED) -> Policy:
    """A reactive policy: make the cell ahead equal ``target`` (default: placed).

    1. already the target -> stop (goal reached);
    2. solid ahead (terrain or a placed block) -> mine it;
    3. air ahead + a block in hand -> place it;
    4. wall ahead -> turn (the world border is never mineable).

    It exercises every primitive (turn/mine/place) and cannot loop forever on a
    normal interior start: mine turns terrain into air, place turns air back into
    a block, and the goal is the first of those transitions staying put.
    """

    def policy(obs: Observation) -> Action | None:
        front = int(obs["target"])
        if front == target:
            return None
        if front == WALL:
            return ("mc_turn", {"direction": "left"})
        if front == AIR:
            if int(obs["inventory"]) > 0:
                return ("mc_place", {})
            return ("mc_move", {"direction": "forward"})
        return ("mc_mine", {})

    return policy

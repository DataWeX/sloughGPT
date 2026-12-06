"""The voxel world projected as Avion tools — one dispatch, two surfaces.

Avion already has the injected-tool seam (``avion.ai.tools``): a product side
hands the agent a ``ToolExecutor`` and a ``ToolRegistry`` and never imports the
world. This module is that product side for the voxel sandbox — it declares the
actions once (:data:`TOOL_SPECS`) and expresses them twice:

* :func:`dispatch` — a plain synchronous call, used by the scripted policy loop
  and directly testable with no event loop;
* :func:`make_world_executor` — the same dispatch wrapped as an async
  ``ToolExecutor`` for ``avion.ai.agent.Agent``.

The single implementation is deliberate: two hand-written action tables for the
same five actions is exactly the drift the repo's descriptor rules exist to stop.
"""

from __future__ import annotations

from typing import Any

from avion.ai.tools import ToolExecutor, ToolRegistry, ToolSpec, make_executor

from .voxel import VoxelWorld

__all__ = [
    "TOOL_SPECS",
    "build_tool_registry",
    "dispatch",
    "make_world_executor",
]

#: The action vocabulary, declared once. Order is stable for prompts/reports.
TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="mc_observe",
        description="Look at the world: position, facing, the block ahead, inventory.",
    ),
    ToolSpec(
        name="mc_move",
        description="Step one cell relative to facing; walls block.",
        params={"direction": "forward|back|left|right"},
    ),
    ToolSpec(
        name="mc_turn",
        description="Rotate 90 degrees in place.",
        params={"direction": "left|right"},
    ),
    ToolSpec(
        name="mc_mine",
        description="Mine the block directly ahead into inventory.",
    ),
    ToolSpec(
        name="mc_place",
        description="Place a carried block into the empty cell ahead.",
    ),
)


def _envelope(ok: bool, message: str, observation: dict | None = None) -> dict[str, Any]:
    """Uniform result envelope: ``normalize_result`` reads success/error/result."""
    payload: dict[str, Any] = {"success": ok}
    if observation is not None:
        payload["result"] = observation
    payload["result" if ok else "error"] = message
    return payload


def dispatch(world: VoxelWorld, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one tool against ``world``. The single implementation of every action."""
    args = args or {}
    if tool == "mc_observe":
        return {"success": True, "result": world.observe()}
    if tool == "mc_move":
        ok, message = world.move(str(args.get("direction", "forward")))
        return _envelope(ok, message, world.observe() if ok else None)
    if tool == "mc_turn":
        ok, message = world.turn(str(args.get("direction", "left")))
        return _envelope(ok, message, world.observe() if ok else None)
    if tool == "mc_mine":
        ok, message = world.mine()
        return _envelope(ok, message, world.observe() if ok else None)
    if tool == "mc_place":
        ok, message = world.place()
        return _envelope(ok, message, world.observe() if ok else None)
    return {"success": False, "error": f"unknown voxel tool {tool!r}"}


def build_tool_registry() -> ToolRegistry:
    """The registry a model is shown — exactly the declared action vocabulary."""
    return ToolRegistry(list(TOOL_SPECS))


def make_world_executor(world: VoxelWorld) -> ToolExecutor:
    """Wrap :func:`dispatch` as the async executor ``avion.ai.agent.Agent`` expects."""

    async def run(tool: str, args: dict[str, Any]) -> Any:
        return dispatch(world, tool, args)

    return make_executor(run)

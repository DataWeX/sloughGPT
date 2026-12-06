"""Minecraft-iteration-1 voxel world — the headless half of ``cave_game``.

``domain/shell/_internal/vm_programs.py:2718`` already ships a real Cave Game:
a first-person raycaster in x86 assembly on the shell VM, playable with WASD and
mine/place. That program is the *visual* half — its state lives in a VGA
framebuffer and a keyboard buffer, which is perfect for a human and useless for
an agent. This module is the *logical* half: the same deterministic world on a
plain Python grid, with an ``observe -> act`` API a policy (or a model) can drive.

It mirrors ``cave_game`` on purpose so the two stay one world:

* deterministic **xorshift32** terrain, ``32x32``, border cells are walls;
* interior cells carry a terrain height ``0..5`` (the green shades in the asm);
* a player with a position and a facing, and ``move / turn / mine / place``.

Nothing here needs a model, a network, a JVM, or a display. A scripted policy
(``avion.envs.policy``) and a model are both *above* this seam, never inside it —
the same layering Avion already uses for browser environments.

Blocks are small integers so a state is trivially serialisable and diffable:

    WALL = -1   AIR = -2   PLACED = 6   terrain = 0..5
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "AIR",
    "PLACED",
    "TERRAIN_MAX",
    "WALL",
    "DIRECTIONS",
    "VoxelWorld",
    "block_name",
]

#: A border cell — never walkable, never mineable (it is the edge of the world).
WALL = -1
#: A cell that has been mined out, or that a block can be placed into.
AIR = -2
#: A block the player placed (vs. procedural terrain, which is ``0..5``).
PLACED = 6
#: Highest procedural terrain height.
TERRAIN_MAX = 5

#: Facing -> (dx, dy). Screen coordinates: north is up (negative y).
DIRECTIONS: dict[str, tuple[int, int]] = {
    "N": (0, -1),
    "E": (1, 0),
    "S": (0, 1),
    "W": (-1, 0),
}
#: Clockwise facing order, so left/right turns are one modular step.
_ORDER: tuple[str, ...] = ("N", "E", "S", "W")

_MARKER = {"N": "^", "E": ">", "S": "v", "W": "<"}


def block_name(value: int) -> str:
    """Human name for a block value (stable, used in observations and logs)."""
    if value == WALL:
        return "wall"
    if value == AIR:
        return "air"
    if value == PLACED:
        return "placed"
    return f"terrain-{value}"


def _xorshift32(state: int) -> int:
    """One xorshift32 step (Marsaglia) — the terrain PRNG, masked to 32 bits."""
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state & 0xFFFFFFFF


@dataclass
class VoxelWorld:
    """A deterministic ``size x size`` voxel world with one player.

    The world is immutable in shape (border always walls); only cells inside the
    border change, via :meth:`mine` and :meth:`place`. Every action returns
    ``(ok, message)`` so a caller never has to catch for an ordinary refusal
    ("that is a wall") — refusals are part of the environment's vocabulary.
    """

    size: int = 32
    seed: int = 0x5EED
    #: Player position and facing. Interior by construction of the constructor.
    px: int = field(default=0)
    py: int = field(default=0)
    facing: str = "N"
    #: Carried blocks and lifetime counters (what a policy can reason about).
    inventory: int = 0
    mined_total: int = 0
    placed_total: int = 0
    #: ``grid[y][x]`` -> block value.
    grid: list[list[int]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.size < 4:
            raise ValueError("size must be at least 4 (a border plus an interior)")
        self.grid = self._generate(self.size, self.seed)
        # Start in the middle of the interior, facing north (into the map).
        self.px = self.size // 2
        self.py = self.size // 2
        self.facing = "N"

    # -- terrain ------------------------------------------------------------
    @staticmethod
    def _generate(size: int, seed: int) -> list[list[int]]:
        """Procedural terrain: walls on the border, xorshift heights inside."""
        state = seed & 0xFFFFFFFF or 0x1
        grid: list[list[int]] = []
        for y in range(size):
            row: list[int] = []
            for x in range(size):
                if x == 0 or y == 0 or x == size - 1 or y == size - 1:
                    row.append(WALL)
                    continue
                state = _xorshift32(state)
                row.append(state % (TERRAIN_MAX + 1))
            grid.append(row)
        return grid

    # -- queries ------------------------------------------------------------
    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def front(self) -> tuple[int, int]:
        """Coordinates of the cell directly ahead of the player."""
        dx, dy = DIRECTIONS[self.facing]
        return self.px + dx, self.py + dy

    def front_block(self) -> int:
        """Block value directly ahead (``WALL`` when it would leave the world)."""
        x, y = self.front()
        if not self.in_bounds(x, y):
            return WALL
        return self.grid[y][x]

    def observe(self) -> dict:
        """The agent-facing snapshot: everything a policy needs to act."""
        fx, fy = self.front()
        block = self.front_block()
        return {
            "position": [self.px, self.py],
            "facing": self.facing,
            "front": [fx, fy],
            "target": block,
            "target_name": block_name(block),
            "inventory": self.inventory,
            "mined_total": self.mined_total,
            "placed_total": self.placed_total,
            "ascii": self.render_map(),
            "hud": self.render_hud(),
        }

    # -- actions ------------------------------------------------------------
    def set_player(self, x: int, y: int, facing: str | None = None) -> None:
        """Place the player (tests/demos). Refuses walls and out-of-bounds cells."""
        if not self.in_bounds(x, y) or self.grid[y][x] == WALL:
            raise ValueError(f"({x}, {y}) is a wall or outside the world")
        if facing is not None:
            if facing not in DIRECTIONS:
                raise ValueError(f"facing must be one of {tuple(DIRECTIONS)}")
            self.facing = facing
        self.px, self.py = x, y

    def turn(self, direction: str) -> tuple[bool, str]:
        """Rotate 90 degrees left or right."""
        if direction not in ("left", "right"):
            return False, "turn direction must be 'left' or 'right'"
        step = 1 if direction == "right" else -1
        self.facing = _ORDER[(_ORDER.index(self.facing) + step) % 4]
        return True, f"facing {self.facing}"

    def move(self, direction: str) -> tuple[bool, str]:
        """Step ``forward``/``back`` or strafe ``left``/``right`` (facing fixed)."""
        if direction == "forward":
            dx, dy = DIRECTIONS[self.facing]
        elif direction == "back":
            dx, dy = DIRECTIONS[self.facing]
            dx, dy = -dx, -dy
        elif direction == "left":
            dx, dy = DIRECTIONS[_ORDER[(_ORDER.index(self.facing) - 1) % 4]]
        elif direction == "right":
            dx, dy = DIRECTIONS[_ORDER[(_ORDER.index(self.facing) + 1) % 4]]
        else:
            return False, "move direction must be forward/back/left/right"
        nx, ny = self.px + dx, self.py + dy
        if not self.in_bounds(nx, ny) or self.grid[ny][nx] == WALL:
            return False, f"blocked by wall at ({nx}, {ny})"
        self.px, self.py = nx, ny
        return True, f"moved {direction} to ({self.px}, {self.py})"

    def mine(self) -> tuple[bool, str]:
        """Mine the block ahead into inventory."""
        block = self.front_block()
        if block == WALL:
            return False, "cannot mine the world border"
        if block == AIR:
            return False, "nothing to mine — the cell ahead is already air"
        fx, fy = self.front()
        self.grid[fy][fx] = AIR
        self.inventory += 1
        self.mined_total += 1
        return True, f"mined {block_name(block)} at ({fx}, {fy})"

    def place(self) -> tuple[bool, str]:
        """Place a carried block into the empty cell ahead."""
        block = self.front_block()
        if block == WALL:
            return False, "cannot place against the world border"
        if block != AIR:
            return False, f"cell ahead is occupied ({block_name(block)})"
        if self.inventory <= 0:
            return False, "no blocks in inventory — mine one first"
        fx, fy = self.front()
        self.grid[fy][fx] = PLACED
        self.inventory -= 1
        self.placed_total += 1
        return True, f"placed a block at ({fx}, {fy})"

    # -- rendering ----------------------------------------------------------
    def render_map(self) -> str:
        """Top-down ASCII map; the player is an arrow for its facing."""
        rows: list[str] = []
        for y in range(self.size):
            cells: list[str] = []
            for x in range(self.size):
                if (x, y) == (self.px, self.py):
                    cells.append(_MARKER[self.facing])
                    continue
                value = self.grid[y][x]
                if value == WALL:
                    cells.append("#")
                elif value == AIR:
                    cells.append(".")
                elif value == PLACED:
                    cells.append("P")
                else:
                    cells.append(str(value))
            rows.append("".join(cells))
        return "\n".join(rows)

    def render_hud(self) -> str:
        """One-line first-person HUD (the agent's compact state line)."""
        return (
            f"pos=({self.px},{self.py}) facing={self.facing} "
            f"ahead={block_name(self.front_block())} inv={self.inventory} "
            f"mined={self.mined_total} placed={self.placed_total}"
        )

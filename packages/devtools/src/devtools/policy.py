"""Policy for developer-environment tooling — declared in config, not in code.

Every value here used to be a Python constant inside the module that used it.
That is the wrong place for a policy: a decision like "``.wt-fbdrv`` is user
data and is never reaped" or "``.pytest_cache`` must not be shared" is a
judgement a human makes once and should be able to read and change without
reading a 400-line module. The module becomes a reader; the config is the
declaration.

The file is ``devtools.toml`` at the repository root. A missing file falls back
to :data:`DEFAULTS` so the tooling never dies on a fresh clone — but the
repository ships one, and the gate asserts it parses.

Nothing here imports the modules that consume it: policy is data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

CONFIG_NAME = "devtools.toml"

#: What the tooling assumes when a repository ships no config at all.
DEFAULTS: dict = {
    "worktree": {
        "protected": [".wt-fbdrv", ".wt-voice", "kanban-sync-wt"],
        "lane_prefix": "feat/",
    },
    "derived": {
        "shared": [".ruff_cache", ".turbo"],
        "lockfiles": ["package-lock.json", "pnpm-lock.yaml", "yarn.lock", "npm-shrinkwrap.json"],
        "max_depth": 2,
        "never_share": {},
    },
}


class PolicyError(RuntimeError):
    """The config exists but cannot be used. Never silently fall back."""


@dataclass(frozen=True)
class WorktreePolicy:
    """Which trees a rule may never touch, and what a lane branch looks like."""

    protected: tuple[str, ...]
    lane_prefix: str


@dataclass(frozen=True)
class DerivedPolicy:
    """What may be shared, what must never be, and what proves the sharing safe."""

    shared: tuple[str, ...]
    lockfiles: tuple[str, ...]
    max_depth: int
    #: path -> why it is deliberately not shared. Reasons are required: an
    #: unexplained exclusion reads as an oversight the next time someone edits.
    never_share: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Policy:
    worktree: WorktreePolicy
    derived: DerivedPolicy
    source: Path | None = None


def find_config(start: Path | str | None = None) -> Path | None:
    """The nearest ``devtools.toml``.

    Search order matters: an explicit ``start``, then the repository this
    package lives in, then the caller's cwd. The package's own location comes
    before cwd because the CLI is run from anywhere — ``sloughgpt tree`` in
    ``$HOME`` must still read the repository's policy, not silently fall back
    to defaults.
    """
    roots = [Path(start)] if start is not None else []
    roots.append(Path(__file__).resolve().parents[4])  # <repo>/packages/devtools/src/devtools
    roots.append(Path.cwd())
    for root in roots:
        for parent in [root.resolve(), *root.resolve().parents]:
            candidate = parent / CONFIG_NAME
            if candidate.is_file():
                return candidate
    return None


def _section(data: dict, name: str) -> dict:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise PolicyError(f"[{name}] must be a table, got {type(value).__name__}")
    return value


def load(start: Path | str | None = None) -> Policy:
    """Read the policy, falling back to :data:`DEFAULTS` when no file exists."""
    path = find_config(start)
    data = DEFAULTS
    if path is not None:
        try:
            with path.open("rb") as handle:
                data = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise PolicyError(f"{path} cannot be read: {exc}") from exc

    worktree = _section(data, "worktree")
    derived = _section(data, "derived")
    never = derived.get("never_share", {})
    if not isinstance(never, dict):
        raise PolicyError("[derived.never_share] must be a table of path = reason")

    return Policy(
        worktree=WorktreePolicy(
            protected=tuple(worktree.get("protected", DEFAULTS["worktree"]["protected"])),
            lane_prefix=str(worktree.get("lane_prefix", "feat/")),
        ),
        derived=DerivedPolicy(
            shared=tuple(derived.get("shared", DEFAULTS["derived"]["shared"])),
            lockfiles=tuple(derived.get("lockfiles", DEFAULTS["derived"]["lockfiles"])),
            max_depth=int(derived.get("max_depth", 2)),
            never_share={str(k): str(v) for k, v in never.items()},
        ),
        source=path,
    )

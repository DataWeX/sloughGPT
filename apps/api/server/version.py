"""
Centralized version information for SloughGPT.

All version constants live here. Import from this module rather than
hardcoding version strings elsewhere.

Includes per-feature version registry that maps backend routers to
their version numbers, matching the strui component versioning system.

Version state & change ledger:
    Every feature carries a lifecycle ``state`` (stable / beta /
    experimental / deprecated) plus ``releasedAt`` / ``updatedAt`` ISO
    dates. The registry is the *current* state; every version/state
    change is also appended to ``config/version_history.jsonl``
    (append-only — nothing is ever overwritten) via
    :func:`record_version_transition`, so version drift between this
    registry and ``packages/strui/src/versions.ts`` can be attributed
    after the fact. A parity gate
    (``tests/contract/test_version_registry_parity.py``) asserts the two
    registries agree on feature set, api, backend, state and dates.

    Dates on pre-ledger entries are the ledger introduction date
    (2026-12-16): they record when tracking began, not a claim about
    when the feature originally shipped.
"""

import importlib.metadata
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

APP_NAME = "SloughGPT"
API_VERSION = "1.0.0"

try:
    PKG_VERSION = importlib.metadata.version("sloughgpt")
except importlib.metadata.PackageNotFoundError:
    PKG_VERSION = "0.3.0"

try:
    import torch

    TORCH_VERSION = torch.__version__
except Exception:
    TORCH_VERSION = "unknown"

try:
    import pydantic

    PYDANTIC_VERSION = pydantic.__version__
except Exception:
    PYDANTIC_VERSION = "unknown"

# ── Per-feature version registry ────────────────────────────────────
# Maps feature domains to their backend router prefix and version.
# These correspond 1:1 with the strui FEATURE_VERSIONS manifest.
# Bump the version here when the backend feature changes; the frontend
# strui versions.ts should be updated to match, and the change recorded
# with record_version_transition() in the same change.

#: Lifecycle states a feature version can be in. Mirrors ``VersionState``
#: in packages/strui/src/versions.ts (parity-gated).
VERSION_STATES = ("stable", "beta", "experimental", "deprecated")

# Ledger introduction date: pre-ledger entries are stamped with the day
# state tracking began.
_LEDGER_INTRODUCED = "2026-12-16"

#: Append-only version/state change ledger (same pattern as
#: config/flag_history.jsonl for feature flags).
HISTORY_FILENAME = "version_history.jsonl"

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _entry(backend: str, api: str, state: str = "stable") -> dict:
    """One FEATURE_VERSIONS row (dates default to ledger introduction)."""
    return {
        "backend": backend,
        "api": api,
        "state": state,
        "releasedAt": _LEDGER_INTRODUCED,
        "updatedAt": _LEDGER_INTRODUCED,
    }


FEATURE_VERSIONS = {
    "core": _entry("/", "1.0.0"),
    "chat": _entry("/", "1.0.0"),
    "models": _entry("/models", "1.0.0"),
    "training": _entry("/training", "1.0.0"),
    "tools": _entry("/agents", "1.0.0"),
    "knowledge": _entry("/knowledge", "1.0.0"),
    "layout": _entry("/system", "1.0.0"),
    "health": _entry("/health", "1.0.0"),
    "feedback": _entry("/feedback", "1.0.0"),
    "datasets": _entry("/datasets", "1.0.0"),
    "souls": _entry("/souls", "1.0.0"),
    "memory": _entry("/memory", "1.0.0"),
    "multimodal": _entry("/multimodal", "1.0.0"),
    "vector": _entry("/vector", "1.0.0"),
    "security": _entry("/security", "1.0.0"),
    "vm": _entry("/vm", "1.0.0"),
    "shell": _entry("/shell", "1.0.0"),
    "infer": _entry("/infer", "1.0.0"),
    "tokenizer": _entry("/tokenizer", "1.0.0"),
    "benchmark": _entry("/benchmark", "1.0.0"),
    # Frontend-only entry (no backend router); kept in the manifest so
    # the strui ↔ backend parity gate covers the full feature set.
    "icons": _entry("", "0.0.0"),
}


def history_path(path: str | Path | None = None) -> Path:
    """Where the append-only version change ledger lives.

    Explicit ``path`` wins, then ``SLO_VERSION_HISTORY``, then
    ``config/version_history.jsonl`` at the repo root.
    """
    if path is not None:
        return Path(path)
    env = os.environ.get("SLO_VERSION_HISTORY")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "config" / HISTORY_FILENAME


def _append_entry(entry: dict, path: str | Path | None = None) -> dict:
    """Append one ledger line (sorted keys, like the flag ledger)."""
    entry = {**entry, "at": entry.get("at") or datetime.now(UTC).isoformat()}
    ledger = history_path(path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def record_version_transition(
    feature: str,
    *,
    to_api: str | None = None,
    to_state: str | None = None,
    source: str = "manual",
    reason: str = "",
    now: datetime | None = None,
    path: str | Path | None = None,
    initial: bool = False,
) -> dict:
    """Ledger a feature version/state change.

    Call this in the same change that edits ``FEATURE_VERSIONS`` above
    (and its strui mirror): the registry stays the current state, the
    ledger is the append-only audit trail of how it got there. This
    function does not mutate the in-memory registry.

    ``initial=True`` backfills a feature's registration entry
    (``from`` is null); it raises if the feature is already registered.

    Raises KeyError for an unknown feature, ValueError for a malformed
    semver/state or a no-change transition.
    """
    if feature not in FEATURE_VERSIONS:
        raise KeyError(f"Unknown feature: {feature}")
    current = FEATURE_VERSIONS[feature]
    api = to_api or current["api"]
    state = to_state or current["state"]
    if not _SEMVER_RE.match(api):
        raise ValueError(f"Version must be MAJOR.MINOR.PATCH: {api!r}")
    if state not in VERSION_STATES:
        raise ValueError(f"State must be one of {VERSION_STATES}: {state!r}")

    to_value = {"api": api, "state": state}
    if initial:
        if any(
            e.get("feature") == feature and e.get("kind") == "register"
            for e in read_version_history(path)
        ):
            raise ValueError(
                f"Feature {feature!r} already has a registration entry; "
                "record a normal transition instead"
            )
        from_value = None
        kind = "register"
    else:
        from_value = {"api": current["api"], "state": current["state"]}
        if from_value == to_value:
            raise ValueError(f"No version/state change for {feature!r}: already {to_value}")
        if api == current["api"]:
            kind = "state"
        elif state == current["state"]:
            kind = "version"
        else:
            kind = "version+state"

    entry: dict = {
        "feature": feature,
        "kind": kind,
        "from": from_value,
        "to": to_value,
        "source": source,
        "reason": reason,
    }
    if now is not None:
        entry["at"] = now.isoformat()
    return _append_entry(entry, path)


def read_version_history(
    path: str | Path | None = None, *, limit: int | None = None
) -> list[dict]:
    """Read the ledger back (malformed lines are skipped, never raises).

    With ``limit``, returns only the most recent ``limit`` entries.
    """
    ledger = history_path(path)
    if not ledger.exists():
        return []
    entries: list[dict] = []
    try:
        with ledger.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and "feature" in obj and "to" in obj:
                    entries.append(obj)
    except OSError:
        return []
    if limit is not None and limit >= 0:
        entries = entries[-limit:] if limit else []
    return entries


def version_info(transitions_path: str | Path | None = None) -> dict:
    """Return all version constants as a dict for API responses."""
    return {
        "app": APP_NAME,
        "api": API_VERSION,
        "package": PKG_VERSION,
        "torch": TORCH_VERSION,
        "pydantic": PYDANTIC_VERSION,
        "features": FEATURE_VERSIONS,
        # Recent ledger entries (oldest→newest, capped) so /health/detailed
        # consumers can show version history next to current state.
        "transitions": read_version_history(transitions_path, limit=50),
    }

"""Parity gate: scripts/run_ux_flows.py is a thin shim over avion.journeys.

The script once carried its own copy of the journey runner. That copy drifted
from the canonical ``packages/avion/src/avion/journeys.py`` and kept a browser double-start bug
(an eager default-chromium launch before the intended backend), which blocked a
journey run. The fix makes the script delegate to the one canonical runner; this
test pins that contract so the copy can never silently return.

Runs without a live stack — it checks the CLI/env contract and the delegation,
never launching a browser.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_SCRIPT = _REPO / "scripts" / "run_ux_flows.py"


def _script_source() -> str:
    return _SCRIPT.read_text(encoding="utf-8")


def test_script_delegates_to_canonical_runner():
    """The script imports journeys_main from avion.journeys — no private copy."""
    tree = ast.parse(_script_source())

    # It imports journeys_main from the canonical runner (avion.journeys).
    imported_from_runner = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "avion.journeys":
            if any(alias.name == "journeys_main" for alias in node.names):
                imported_from_runner = True
    assert imported_from_runner, (
        "run_ux_flows.py must import journeys_main from avion.journeys (one runner)"
    )

    # It must NOT re-define the runner's own machinery — those are the markers
    # of the duplicated copy this card retires.
    src = _script_source()
    assert "async def run(" not in src, (
        "run_ux_flows.py still defines its own async run() — it must delegate to avion.journeys"
    )
    assert "class Flow" not in src, (
        "run_ux_flows.py still defines its own Flow — it must use avion.journeys.Flow"
    )
    assert "async with Avion(" not in src, (
        "run_ux_flows.py still constructs Avion directly (the double-start bug) — delegate instead"
    )


def test_script_help_matches_documented_cli():
    """`--help` exits 0 and advertises the documented flags/env."""
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        cwd=str(_REPO),
        timeout=60,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}\n{proc.stdout}"
    out = proc.stdout
    for flag in ("--flow", "--list", "--strict-errors"):
        assert flag in out, f"documented flag {flag} missing from --help"


def test_documented_env_knobs_are_read_by_the_runner():
    """The env knobs the script documents are the ones avion.journeys reads."""
    runner_src = (
        _REPO / "packages" / "avion" / "src" / "avion" / "journeys.py"
    ).read_text(encoding="utf-8")
    for knob in ("SLO_WEB_URL", "SLO_API_URL", "SLO_JOURNEY_BROWSER"):
        assert knob in runner_src, f"{knob} is documented but not read by avion.journeys"
        assert knob in _script_source(), f"{knob} is documented by the script but not mentioned"


def test_script_list_runs_without_a_live_stack():
    """`--list` prints the flow registry and exits 0 (no browser, no server)."""
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--list"],
        capture_output=True,
        text=True,
        cwd=str(_REPO),
        timeout=60,
    )
    assert proc.returncode == 0, f"--list failed: {proc.stderr}\n{proc.stdout}"
    # The canonical registry lists flow ids like `0-home`, `1-chat`, ...
    assert "1-chat" in proc.stdout, f"--list did not print the flow registry:\n{proc.stdout}"

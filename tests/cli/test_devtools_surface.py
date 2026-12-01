"""Surface contract: developer commands live outside the product CLI.

Worktree lifecycle, checkout staleness and repo gates are developer-environment
tooling. They used to be advertised by the product CLI (``sloughgpt wt``,
``sloughgpt tree``, ``sloughgpt gates``) and hidden at import time when
``packages/devtools`` was absent — a hide, not a separation: a checkout still
carried them. The product CLI now registers none of them, and the developer
surface is the devtools entry point (``devtools wt|tree|gates`` /
``python -m devtools ...``).

``feeds`` was a client of ``/feeds/*`` routes that no longer exist anywhere in
``apps/api``; it is deleted, not relocated.

``dev`` is the one exception still in the product CLI: the dev-server loop is
being ported to ``devtools dev`` in a follow-up, so the command has not been
cut before its replacement exists.

The entry-point cases run in a subprocess because the answer is decided at
import time and at process start.
"""

import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLI_SRC = os.path.join(REPO, "apps", "cli", "src")
DEVTOOLS_SRC = os.path.join(REPO, "packages", "devtools", "src")

REMOVED = ("wt", "tree", "gates", "feeds")


def _product_cli():
    sys.path.insert(0, CLI_SRC)
    try:
        from apps.cli.src import cli as mod
    finally:
        sys.path.remove(CLI_SRC)
    return mod


def test_product_cli_never_advertises_developer_commands():
    """Not in a checkout, not in a wheel — the product surface carries none."""
    mod = _product_cli()
    present = sorted(name for name in REMOVED if name in mod.cli.commands or name in mod.cli.groups)
    assert present == [], f"developer commands leaked into the product CLI: {present}"


def test_product_cli_keeps_the_dev_loop_until_its_replacement_lands():
    """`dev` stays until `devtools dev` exists — the cut must not precede the port."""
    mod = _product_cli()
    assert "dev" in mod.cli.commands, "dev was cut before devtools dev replaced it"


def _devtools(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([DEVTOOLS_SRC, REPO])
    return subprocess.run(
        [sys.executable, "-m", "devtools", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )


def test_devtools_entry_point_carries_the_three_moved_commands():
    out = _devtools("--help")
    assert out.returncode == 0, out.stderr
    for command in ("wt", "tree", "gates"):
        assert command in out.stdout, f"devtools lost `{command}`:\n{out.stdout}"


def test_devtools_wt_keeps_its_subcommands():
    out = _devtools("wt", "--help")
    assert out.returncode == 0, out.stderr
    for sub in ("new", "ls", "done"):
        assert sub in out.stdout, f"devtools wt lost `{sub}`:\n{out.stdout}"


def test_devtools_tree_keeps_its_flags():
    out = _devtools("tree", "--help")
    assert out.returncode == 0, out.stderr
    for flag in ("--set", "--list", "--resolve"):
        assert flag in out.stdout, f"devtools tree lost `{flag}`:\n{out.stdout}"

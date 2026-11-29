"""Surface contract: developer commands exist only where developer tooling does.

``sloughgpt wt`` and ``sloughgpt tree`` are wired to ``packages/devtools``. In
this repository that package is present, so both commands are advertised. A
wheel install carries no ``packages/`` directory, and the honest product
surface there is neither command — not one that fails with an ImportError and
not one that exists only to apologise.

The wheel case runs in a subprocess because the answer is decided at import
time (the CLI pops the commands once, at module load).

Note the CLI is not click: ``core.framework`` keeps leaf commands in
``cli.commands`` and command *groups* in ``cli.groups``, so ``wt`` (a group)
and ``tree`` (a command) are asserted in different places.
"""

import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLI_SRC = os.path.join(REPO, "apps", "cli", "src")


def test_repository_checkout_advertises_dev_commands():
    sys.path.insert(0, CLI_SRC)
    try:
        from apps.cli.src import cli as mod
    finally:
        sys.path.remove(CLI_SRC)
    assert "wt" in mod.cli.groups, "the worktree group should be advertised from a checkout"
    assert "tree" in mod.cli.commands, "the tree command should be advertised from a checkout"


def test_wheel_install_hides_dev_commands():
    """With devtools unimportable, the product surface has no dev commands."""
    script = """
import sys
import importlib.abc

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "devtools" or name.startswith("devtools."):
            raise ImportError("no devtools in a wheel install")
        return None

sys.meta_path.insert(0, Block())
sys.path.insert(0, %r)
import cli
present = sorted(
    [c for c in ("tree",) if c in cli.cli.commands]
    + [g for g in ("wt",) if g in cli.cli.groups]
)
print(",".join(present))
""" % (CLI_SRC,)
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", f"dev commands leaked into a wheel surface: {out.stdout!r}"

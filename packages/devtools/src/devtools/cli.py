"""The devtools entry point — ``python -m devtools`` / ``devtools``.

Worktree lifecycle is developer-environment tooling, so it is not part of the
product CLI. It used to be advertised there as ``devtools wt`` and hidden at
import time when this package was absent; that is a hide, not a separation —
a checkout still carried the command. The product binary now registers no
``wt`` at all, and this entry point is the developer surface instead.

The command shape (flags, subcommands, exit codes) is the same one the product
group carried, so muscle memory and scripts keep working with the new prefix::

    devtools wt new 20261128_103632
    devtools wt ls
    devtools wt done --all

``packages/devtools`` is generic, standalone repo tooling (its own tiny
``devtools.log``; ``dependencies = []``); it reads a few product contracts
(the repo gates, the repo-root finder) to report on them, but the product
must never depend on it. Running the entry point from a checkout resolves the
repository root and puts it on ``sys.path`` so the product modules it reports
on are importable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

__all__ = ["build_parser", "main"]


def repo_root() -> Path | None:
    """The checkout this file belongs to, or ``None`` in a wheel install."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "domain").is_dir() and (candidate / "packages" / "devtools").is_dir():
            return candidate
    return None


def build_parser() -> argparse.ArgumentParser:
    """Declare the developer surface once — parser and help derive from it."""
    parser = argparse.ArgumentParser(
        prog="devtools",
        description="Developer-environment tooling: worktree lanes, not product features.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    wt = commands.add_parser(
        "wt",
        help="Worktree lifecycle: create a lane, list lanes, reap finished ones",
        description=(
            "Worktree lifecycle — one lane per card, reaped when the card closes. "
            "Creation claims; reaping releases. A tree with no card is a leak, "
            "not a workspace."
        ),
    )
    actions = wt.add_subparsers(dest="subcommand", required=True)

    new = actions.add_parser("new", help="Create the lane worktree for a card and claim it")
    new.add_argument("--card", default=None, help="Card id the lane belongs to")
    new.add_argument("--title", default=None, help="Lane title (default: the card's own title)")
    new.add_argument("--base", default=None, help="Base ref to branch from (default: origin/main)")
    new.add_argument("--root", default=None, help="Repository root (default: this checkout)")

    ls = actions.add_parser("ls", help="List every worktree with its lifecycle state")
    ls.add_argument("--root", default=None, help="Repository root (default: this checkout)")

    done = actions.add_parser("done", help="Reap a finished lane (card done, branch merged, clean)")
    done.add_argument("path", nargs="?", default=None)
    done.add_argument("--all", action="store_true", help="Reap every provably dead lane")
    done.add_argument(
        "--force", action="store_true", help="Override the gates (says so in the output)"
    )
    done.add_argument("--root", default=None, help="Repository root (default: this checkout)")

    tree = commands.add_parser(
        "tree",
        help="Which checkout the launcher runs, and how far behind it is",
        description=(
            "The launcher is tree-bound: `sloughgpt` runs `$TREE/cli.py`, so its "
            "symlink target is the code in effect. A stale target runs month-old "
            "code silently — that is what `--list` and `--set` surface and fix."
        ),
    )
    tree.add_argument(
        "--set", metavar="TARGET", default=None, help="Adopt a tree: 'latest' or a path"
    )
    tree.add_argument(
        "--list", dest="list", action="store_true", help="List every worktree and its staleness"
    )
    tree.add_argument(
        "--resolve", action="store_true", help="Print the tree path only (for scripts)"
    )

    gates = commands.add_parser(
        "gates",
        help="Run the repository's static invariant gates",
        description=(
            "Report on the repository's static invariants (command parity, domain "
            "baseline, router manifest) without running the test suite."
        ),
    )
    gates.add_argument(
        "--strict",
        action="store_true",
        help="Also fail on known (baselined) findings — debt the baseline tolerates",
    )

    return parser


def _report_gates(reports, *, strict: bool) -> int:
    """Print the gate report and return the exit code (one contract, two surfaces)."""
    failed = False
    for report in reports:
        known = f" ({len(report.known)} known)" if report.known else ""
        print(f"  {report.name}: {'ok' if report.ok else 'FAIL'}{known}")
        for finding in report.findings:
            print(f"    - {finding}")
        if strict:
            for item in report.known:
                print(f"    ~ {item}")
        if not report.ok or (strict and report.known):
            failed = True
    if failed:
        print("gates: FAILED" + (" (--strict)" if strict else ""))
        return 1
    print("gates: all green")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    root = repo_root()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))

    if args.command == "wt":
        from devtools.commands import cmd_wt

        return cmd_wt(args)

    if args.command == "tree":
        from devtools.tree_command import cmd_tree

        cmd_tree(args)
        return 0

    if args.command == "gates":
        from domain.gates import run_gates

        return _report_gates(run_gates(), strict=args.strict)

    return 2

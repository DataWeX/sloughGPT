"""The devtools entry point declares and dispatches the developer surface.

``wt`` used to be parsed by the product CLI; it is now parsed here. The parser
is declared once (``build_parser``) and both the help text and dispatch derive
from it, so a flag cannot be accepted-but-undocumented in the new home.

``gates`` is pinned by behaviour rather than by running the real gate set:
``_report_gates`` takes the reports as an argument, so the exit-code contract
(``--strict`` trips on known debt, plain mode does not) is tested without
coupling this suite to the repository's current baseline contents.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from devtools.cli import _report_gates, build_parser, repo_root


class _Report:
    def __init__(self, name="gate", ok=True, findings=(), known=()):
        self.name = name
        self.ok = ok
        self.findings = list(findings)
        self.known = list(known)


def test_repo_root_is_the_checkout():
    root = repo_root()
    assert root is not None
    assert (root / "domain").is_dir()
    assert (root / "packages" / "devtools").is_dir()


def test_wt_new_parses_its_card_and_base():
    args = build_parser().parse_args(["wt", "new", "--card", "20261201_104054", "--base", "main"])
    assert (args.command, args.subcommand) == ("wt", "new")
    assert args.card == "20261201_104054"
    assert args.base == "main"


def test_wt_done_parses_all_and_force():
    args = build_parser().parse_args(["wt", "done", "--all", "--force"])
    assert (args.command, args.subcommand) == ("wt", "done")
    assert args.all is True
    assert args.force is True


def test_tree_flags_keep_the_old_vocabulary():
    args = build_parser().parse_args(["tree", "--set", "latest"])
    assert args.set == "latest"
    args = build_parser().parse_args(["tree", "--list", "--resolve"])
    assert args.list is True
    assert args.resolve is True


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_gates_green_returns_zero(capsys):
    assert _report_gates([_Report(ok=True)], strict=False) == 0
    assert "gates: all green" in capsys.readouterr().out


def test_gates_failure_returns_one(capsys):
    code = _report_gates([_Report(ok=False, findings=["drift"])], strict=False)
    assert code == 1
    assert "drift" in capsys.readouterr().out


def test_strict_trips_on_known_debt(capsys):
    assert _report_gates([_Report(ok=True, known=["old gap"])], strict=False) == 0
    assert _report_gates([_Report(ok=True, known=["old gap"])], strict=True) == 1
    assert "old gap" in capsys.readouterr().out


def test_gates_is_not_in_the_product_cli():
    """The projection moved; the engine (`domain.gates`) did not."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "cli" / "src"))
    try:
        from apps.cli.src import cli as product

        assert "gates" not in product.cli.commands
    finally:
        sys.path.pop(0)


def test_parser_is_argparse_not_click():
    """The entry point must not drag the product CLI framework into devtools."""
    parser = build_parser()
    assert isinstance(parser, argparse.ArgumentParser)


def test_wt_ls_and_tree_render_without_raising():
    """The logging path must not crash.

    The command modules used to log through ``domain.logging.get_global()``,
    which returns the bare ``ConsoleLogger`` (no ``header``/``status``/
    ``success``) when nothing set a global — so ``devtools wt ls`` and
    ``devtools tree`` died with AttributeError on a real invocation while the
    suite stayed green. They now log through devtools' own generic
    ``devtools.log``. This smoke test drives the exact render path a real
    invocation does.
    """
    from devtools.commands import cmd_wt
    from devtools.tree_command import cmd_tree

    ls_args = build_parser().parse_args(["wt", "ls"])
    assert cmd_wt(ls_args) == 0

    tree_args = build_parser().parse_args(["tree", "--list"])
    assert cmd_tree(tree_args) is None

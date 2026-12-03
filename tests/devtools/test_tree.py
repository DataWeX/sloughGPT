"""Tests for core/tree.py — which checkout runs, and whether it is stale.

Every git fact here is built in ``tmp_path``: the resolver must be correct for
a checkout nobody is using, not for the one the test suite happens to sit in.
The two regressions this file exists for were both silent:

* ``find_repo_root``/``parents[N]`` off by one — the "tree" resolved to
  ``apps/`` and every later check failed against the wrong directory;
* ``git rev-parse --short --abbrev-ref HEAD`` printing *only* the branch, so
  the reported commit hash was really a branch name.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_HERE = os.path.dirname(__file__)
# devtools itself, and the CLI core the command wrappers use (parse_args).
sys.path.insert(0, os.path.join(_HERE, "..", "..", "packages", "devtools", "src"))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "apps", "cli", "src"))


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def make_checkout(root: Path, commits: int = 1, *, behind: int = 0) -> Path:
    """A minimal runnable checkout with ``commits`` commits and ``origin/main``.

    ``behind=N`` moves ``origin/main`` N commits ahead of ``HEAD`` (by resetting
    HEAD back), which is the stale-tree shape: local refs only, no fetch.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "cli.py").write_text("# launcher target\n", encoding="utf-8")
    (root / "sloughgpt").write_text("#!/bin/sh\n", encoding="utf-8")
    (root / "apps").mkdir(exist_ok=True)
    (root / "packages").mkdir(exist_ok=True)
    (root / "file.txt").write_text("0\n", encoding="utf-8")

    _git(root, "init", "-q")
    _git(root, "checkout", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")

    for i in range(commits):
        (root / "file.txt").write_text(f"{i}\n", encoding="utf-8")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", f"commit {i}")

    head = _git(root, "rev-parse", "HEAD")
    _git(root, "update-ref", "refs/remotes/origin/main", head)
    if behind:
        for i in range(behind):
            (root / "file.txt").write_text(f"origin {i}\n", encoding="utf-8")
            _git(root, "add", "-A")
            _git(root, "commit", "-q", "-m", f"origin {i}")
        origin = _git(root, "rev-parse", "HEAD")
        _git(root, "update-ref", "refs/remotes/origin/main", origin)
        _git(root, "reset", "-q", "--hard", head)
    return root


@pytest.fixture(autouse=True)
def _clear_notice_cache():
    """``stale_notice`` caches per process; a stale cache would mask a regression."""
    from devtools import tree

    tree._notice_cache.clear()
    tree._rollback_cache.clear()
    yield
    tree._notice_cache.clear()
    tree._rollback_cache.clear()


class TestRepositoryRoot:
    def test_package_tree_is_the_repo_root_not_apps(self):
        """The off-by-one guard: ``parents[3]`` is ``apps/``, the root is above."""
        from devtools import tree

        root = tree.package_tree()
        assert (root / "cli.py").is_file()
        assert (root / "apps").is_dir()
        assert (root / "packages").is_dir()
        assert not (root / "src").exists() or (root / "packages").is_dir()

    def test_looks_like_tree_requires_all_four_markers(self, tmp_path):
        from devtools import tree

        assert tree.looks_like_tree(make_checkout(tmp_path / "ok"))
        for marker in ("cli.py", "sloughgpt"):
            (tmp_path / "ok" / marker).unlink()
            assert not tree.looks_like_tree(tmp_path / "ok")
            (tmp_path / "ok" / marker).write_text("x", encoding="utf-8")
        assert not tree.looks_like_tree(tmp_path / "missing")


class TestResolveTree:
    def test_uses_slo_tree_when_it_names_a_checkout(self, tmp_path):
        from devtools import tree

        checkout = make_checkout(tmp_path / "chosen")
        assert tree.resolve_tree({"SLO_TREE": str(checkout)}) == checkout.resolve()

    def test_ignores_slo_tree_when_it_is_not_a_checkout(self, tmp_path):
        """A typo must not silently run some other directory."""
        from devtools import tree

        (tmp_path / "empty").mkdir()
        assert tree.resolve_tree({"SLO_TREE": str(tmp_path / "empty")}) == tree.package_tree()

    def test_falls_back_to_the_tree_running_this_code(self):
        from devtools import tree

        assert tree.resolve_tree({}) == tree.package_tree()


class TestTreeInfo:
    def test_head_is_a_hash_and_branch_is_a_branch(self, tmp_path):
        """`rev-parse --short --abbrev-ref HEAD` prints only the branch."""
        from devtools import tree

        root = make_checkout(tmp_path / "tree")
        info = tree.tree_info(root)
        assert info.head == _git(root, "rev-parse", "--short", "HEAD")
        assert info.branch == "main"
        assert info.head != info.branch

    def test_behind_and_ahead_come_from_origin_main(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "tree", commits=1, behind=3)
        info = tree.tree_info(root)
        assert (info.behind, info.ahead) == (3, 0)
        assert not info.current
        assert info.stale_reason() and "3 commit(s) behind" in info.stale_reason()

    def test_current_tree_has_no_stale_reason(self, tmp_path):
        from devtools import tree

        info = tree.tree_info(make_checkout(tmp_path / "tree"))
        assert (info.behind, info.ahead) == (0, 0)
        assert info.current
        assert info.stale_reason() is None

    def test_dirty_is_only_computed_when_asked(self, tmp_path):
        """The launch path skips `git status`: 96 ms on the real repo."""
        from devtools import tree

        root = make_checkout(tmp_path / "tree")
        assert tree.tree_info(root).dirty is None
        assert tree.tree_info(root, dirty=True).dirty is False
        (root / "file.txt").write_text("changed\n", encoding="utf-8")
        assert tree.tree_info(root, dirty=True).dirty is True


class TestSummaryAndNotice:
    def test_summary_line_says_where_what_and_how_far(self, tmp_path):
        from devtools import tree

        info = tree.tree_info(make_checkout(tmp_path / "tree", behind=2), dirty=True)
        line = tree.summary_line(info)
        assert "2 behind" in line
        assert "main @" in line

    def test_budget_keeps_status_and_name_before_branch(self):
        """A long lane name must not cost the status or the name.

        The banner used to slice the rendered line from the right; the status is
        last, so it vanished first — a stamp that named the checkout but never
        said whether it was stale. The budget order is status, name, branch.
        """
        from devtools import tree

        info = tree.TreeInfo(
            path=Path("/repo/.wt-a-rather-long-lane-name"),
            branch="feat/a-rather-long-branch-name",
            head="abc1234",
            behind=23,
            ahead=1,
        )
        for width in (60, 80, 120):
            line = tree.summary_line(info, path=False, max_width=width)
            assert len(line) <= width, (width, line)
            assert "23 behind" in line, (width, line)
            assert "1 ahead" in line, (width, line)
            if width >= 80:
                assert info.name in line, (width, line)

    def test_budget_never_hides_the_status_on_a_tiny_line(self):
        from devtools import tree

        info = tree.TreeInfo(
            path=Path("/x/a-very-long-checkout-name"),
            branch="feat/also-long",
            head="abc1234",
            behind=4,
            ahead=0,
        )
        line = tree.summary_line(info, path=False, max_width=12)
        assert len(line) <= 12
        assert "4 behind" in line

    def test_notice_names_the_fix(self, tmp_path):
        from devtools import tree

        info = tree.tree_info(make_checkout(tmp_path / "tree", behind=1))
        notice = tree.stale_notice(info, {})
        assert notice and "devtools tree --set latest" in notice

    def test_current_tree_is_silent(self, tmp_path):
        from devtools import tree

        info = tree.tree_info(make_checkout(tmp_path / "tree"))
        assert tree.stale_notice(info, {}) is None

    def test_env_switch_silences_the_notice(self, tmp_path):
        from devtools import tree

        info = tree.tree_info(make_checkout(tmp_path / "tree", behind=1))
        assert tree.stale_notice(info, {"SLO_NO_TREE_WARN": "1"}) is None


class TestMainCheckoutOf:
    """``main_checkout_of`` answers the dev server's question, not ``tree --set``'s."""

    def test_a_lane_resolves_to_the_primary(self, tmp_path):
        from devtools import tree

        repo = make_checkout(tmp_path / "repo")
        lane = tmp_path / "repo-lane"
        _git(repo, "worktree", "add", "-q", str(lane), "-b", "feat/lane", "main")

        assert tree.main_checkout_of(lane) == repo.resolve()

    def test_the_primary_resolves_to_none(self, tmp_path):
        from devtools import tree

        repo = make_checkout(tmp_path / "repo")
        assert tree.main_checkout_of(repo) is None

    def test_a_non_repository_resolves_to_none(self, tmp_path):
        from devtools import tree

        outside = tmp_path / "outside"
        outside.mkdir()
        assert tree.main_checkout_of(outside) is None

    def test_main_checkout_still_answers_from_inside_the_primary(self, tmp_path):
        from devtools import tree

        repo = make_checkout(tmp_path / "repo")
        assert tree.main_checkout(repo) == repo.resolve()


class TestLatestTree:
    def test_never_returns_a_behind_tree(self, tmp_path):
        from devtools import tree

        stale = tree.tree_info(make_checkout(tmp_path / "stale", behind=4), dirty=True)
        assert tree.latest_tree([stale]) is None

    def test_prefers_clean_main_then_newest(self, tmp_path):
        from devtools import tree

        lane = make_checkout(tmp_path / "lane")
        _git(lane, "checkout", "-q", "-b", "feat/x")
        lane_info = tree.tree_info(lane, dirty=True)
        main = make_checkout(tmp_path / "main")
        main_info = tree.tree_info(main, dirty=True)
        assert tree.latest_tree([lane_info, main_info]).path == main.resolve()

    def test_dirty_tree_is_not_adoptable(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "dirty")
        (root / "file.txt").write_text("uncommitted\n", encoding="utf-8")
        assert tree.latest_tree([tree.tree_info(root, dirty=True)]) is None

    def test_never_adopts_a_lane_worktree_over_the_main_checkout(self, tmp_path):
        """Two sessions on one checkout is the incident lane claims prevent.

        Dozens of clean lane worktrees live on this box; "latest worktree"
        must not mean "somebody else's".
        """
        from devtools import tree

        main = make_checkout(tmp_path / "main")
        lane = make_checkout(tmp_path / "lane")
        _git(lane, "checkout", "-q", "-b", "feat/lane")
        candidates = [
            tree.tree_info(lane, dirty=True),
            tree.tree_info(main, dirty=True),
        ]
        assert tree.latest_tree(candidates, primary=main).path == main.resolve()

    def test_returns_none_when_the_main_checkout_is_stale(self, tmp_path):
        from devtools import tree

        main = make_checkout(tmp_path / "main", behind=2)
        lane = make_checkout(tmp_path / "lane")
        assert (
            tree.latest_tree(
                [tree.tree_info(lane, dirty=True), tree.tree_info(main, dirty=True)],
                primary=main,
            )
            is None
        )


class TestAdoptedTree:
    def test_accepts_a_clean_current_checkout(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "good", behind=0)
        assert tree.adopted_tree(root, session="ses_me") == root.resolve()

    def test_rejects_a_tree_that_is_not_a_checkout(self, tmp_path):
        from devtools import tree

        (tmp_path / "nope").mkdir()
        with pytest.raises(ValueError, match="not a sloughgpt checkout"):
            tree.adopted_tree(tmp_path / "nope", session="ses_me")

    def test_rejects_a_behind_tree(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "stale", behind=2)
        with pytest.raises(ValueError, match="behind origin/main"):
            tree.adopted_tree(root, session="ses_me")

    def test_rejects_a_dirty_tree(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "dirty")
        (root / "file.txt").write_text("wip\n", encoding="utf-8")
        with pytest.raises(ValueError, match="uncommitted changes"):
            tree.adopted_tree(root, session="ses_me")

    def test_refuses_another_sessions_worktree(self, tmp_path, monkeypatch):
        """Two sessions on one checkout is the incident lane claims exist for."""
        from devtools import tree

        root = make_checkout(tmp_path / "theirs")
        monkeypatch.setattr(tree, "active_claims", lambda: {root.resolve(): "ses_other"})
        with pytest.raises(ValueError, match="claimed by another session"):
            tree.adopted_tree(root, session="ses_me")

    def test_allows_own_claimed_worktree(self, tmp_path, monkeypatch):
        from devtools import tree

        root = make_checkout(tmp_path / "mine")
        monkeypatch.setattr(tree, "active_claims", lambda: {root.resolve(): "ses_me"})
        assert tree.adopted_tree(root, session="ses_me") == root.resolve()


class TestRepointLauncher:
    def test_swaps_the_symlink_and_reports_old_and_new(self, tmp_path):
        from devtools import tree

        old = make_checkout(tmp_path / "old")
        new = make_checkout(tmp_path / "new")
        launcher = tmp_path / "bin" / "sloughgpt"
        launcher.parent.mkdir()
        os.symlink(old / "sloughgpt", launcher)

        was, now = tree.repoint_launcher(new, launcher)

        assert was == old.resolve()
        assert now == new
        assert launcher.is_symlink()
        assert Path(os.readlink(launcher)) == new / "sloughgpt"
        assert launcher.resolve() == (new / "sloughgpt").resolve()

    def test_refuses_a_regular_file_launcher(self, tmp_path):
        """A wrapper script is not ours to rewrite — say so instead of guessing."""
        from devtools import tree

        launcher = tmp_path / "sloughgpt"
        launcher.write_text("#!/bin/sh\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not a symlink"):
            tree.repoint_launcher(make_checkout(tmp_path / "new"), launcher)

    def test_missing_launcher_is_an_error_not_a_guess(self, tmp_path, monkeypatch):
        from devtools import tree

        monkeypatch.setattr(tree, "launcher_path", lambda: None)
        with pytest.raises(ValueError, match="not on PATH"):
            tree.repoint_launcher(make_checkout(tmp_path / "new"))


class TestAutoAdoptLatest:
    """Self-heal the shared launcher without stealing a session's tree."""

    def _setup(self, tmp_path, monkeypatch, *, behind=3, main_behind=0, dirty=False):
        from devtools import tree

        stale = make_checkout(tmp_path / "stale", behind=behind)
        main = make_checkout(tmp_path / "main", behind=main_behind)
        if dirty:
            (main / "file.txt").write_text("wip\n", encoding="utf-8")
        launcher = tmp_path / "bin" / "sloughgpt"
        launcher.parent.mkdir()
        os.symlink(stale / "sloughgpt", launcher)
        monkeypatch.setattr(tree, "resolve_tree", lambda env=None: stale)
        monkeypatch.setattr(tree, "main_checkout", lambda: main)
        monkeypatch.setattr(tree, "launcher_path", lambda: launcher)
        monkeypatch.setattr(tree, "active_claims", lambda: {})
        return tree, stale, main, launcher

    def test_repoints_a_stale_launcher_at_the_clean_main_checkout(self, tmp_path, monkeypatch):
        tree, stale, main, launcher = self._setup(tmp_path, monkeypatch)
        assert tree.auto_adopt_latest(env={}) == (stale.resolve(), main.resolve())
        assert Path(os.readlink(launcher)) == main / "sloughgpt"

    def test_explicit_slo_tree_wins(self, tmp_path, monkeypatch):
        tree, stale, _main, launcher = self._setup(tmp_path, monkeypatch)
        assert tree.auto_adopt_latest(env={"SLO_TREE": str(stale)}) is None
        assert Path(os.readlink(launcher)) == stale / "sloughgpt"

    def test_refuses_a_stale_tree_claimed_by_another_session(self, tmp_path, monkeypatch):
        tree, stale, _main, launcher = self._setup(tmp_path, monkeypatch)
        monkeypatch.setattr(tree, "active_claims", lambda: {stale.resolve(): "ses_other"})
        assert tree.auto_adopt_latest(env={}) is None
        assert Path(os.readlink(launcher)) == stale / "sloughgpt"

    def test_refuses_a_main_checkout_claimed_by_another_session(self, tmp_path, monkeypatch):
        tree, stale, main, launcher = self._setup(tmp_path, monkeypatch)
        monkeypatch.setattr(tree, "active_claims", lambda: {main.resolve(): "ses_other"})
        assert tree.auto_adopt_latest(env={}) is None
        assert Path(os.readlink(launcher)) == stale / "sloughgpt"

    def test_refuses_a_main_checkout_that_is_behind(self, tmp_path, monkeypatch):
        tree, stale, _main, launcher = self._setup(tmp_path, monkeypatch, main_behind=2)
        assert tree.auto_adopt_latest(env={}) is None
        assert Path(os.readlink(launcher)) == stale / "sloughgpt"

    def test_refuses_a_dirty_main_checkout(self, tmp_path, monkeypatch):
        tree, stale, _main, launcher = self._setup(tmp_path, monkeypatch, dirty=True)
        assert tree.auto_adopt_latest(env={}) is None
        assert Path(os.readlink(launcher)) == stale / "sloughgpt"

    def test_a_current_tree_needs_no_adoption(self, tmp_path, monkeypatch):
        tree, stale, main, launcher = self._setup(tmp_path, monkeypatch, behind=0)
        monkeypatch.setattr(tree, "resolve_tree", lambda env=None: main)
        assert tree.auto_adopt_latest(env={}) is None
        assert Path(os.readlink(launcher)) == stale / "sloughgpt"


class TestDescribeAll:
    def test_one_info_per_path(self, tmp_path):
        from devtools import tree

        paths = [make_checkout(tmp_path / f"t{i}") for i in range(3)]
        infos = tree.describe_all(paths, dirty=False)
        assert [info.path for info in infos] == [p.resolve() for p in paths]
        assert all(info.dirty is None for info in infos)


class TestRollbackDetection:
    """A worktree older than its own HEAD — the silent-revert signature.

    The incidents (2026-11-27/28): a concurrent session bulk-copied a stale
    checkout over the primary worktree, so every dirty file was an *ancestor*
    version of itself. ``git status`` calls that dirt; only comparing the
    on-disk blob to the path's own history can tell it apart from an edit.
    """

    def test_clean_tree_has_no_findings(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "clean", commits=3)

        assert tree.rollback_files(root) == []

    def test_file_restored_to_an_older_commit_is_flagged(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "rolled", commits=3)  # disk holds commit 2
        (root / "file.txt").write_text("0\n", encoding="utf-8")  # commit 0's blob

        findings = tree.rollback_files(root)

        assert [f.path for f in findings] == ["file.txt"]
        assert findings[0].blob

    def test_new_uncommitted_content_is_not_a_rollback(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "edited", commits=3)
        (root / "file.txt").write_text("content no commit ever held\n", encoding="utf-8")

        assert tree.rollback_files(root) == []

    def test_lane_file_reverted_to_origin_main_is_flagged(self, tmp_path):
        """Occurrence 3 (card 20261203_114042): a lane-branch file restored to
        *origin/main* content. That blob is not in the lane's HEAD history once
        the branch has diverged, so a HEAD-only comparison misses it."""
        from devtools import tree

        root = make_checkout(tmp_path / "lane", commits=3)  # main at commit 2
        _git(root, "checkout", "-q", "-b", "lane")  # fork off main
        # Advance origin/main one commit past HEAD (file.txt becomes "3\n").
        (root / "file.txt").write_text("3\n", encoding="utf-8")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "origin main move")
        origin = _git(root, "rev-parse", "HEAD")
        _git(root, "update-ref", "refs/remotes/origin/main", origin)
        # Back on the lane branch, HEAD at the fork point (commit 2).
        _git(root, "reset", "-q", "--hard", "HEAD~1")
        assert _git(root, "rev-parse", "--abbrev-ref", "HEAD") == "lane"

        # Restore file.txt to the origin/main blob ("3\n") — not in lane history.
        (root / "file.txt").write_text("3\n", encoding="utf-8")

        findings = tree.rollback_files(root)
        assert [f.path for f in findings] == ["file.txt"], "origin/main revert must be flagged"

    def test_tree_info_carries_findings_only_when_asked(self, tmp_path):
        from devtools import tree

        root = make_checkout(tmp_path / "info", commits=3)
        (root / "file.txt").write_text("0\n", encoding="utf-8")

        assert tree.tree_info(root).rolled_back == ()
        loud = tree.tree_info(root, dirty=True, rollback=True)
        assert [f.path for f in loud.rolled_back] == ["file.txt"]
        assert "OLDER than HEAD" in loud.rollback_reason()

    def test_notice_names_the_tree_the_file_and_the_fix(self, tmp_path, monkeypatch):
        from devtools import tree

        root = make_checkout(tmp_path / "notice", commits=3)
        (root / "file.txt").write_text("0\n", encoding="utf-8")
        monkeypatch.setattr(tree, "resolve_tree", lambda *a, **k: root)

        notice = tree.rollback_notice({"SLO_TREE": "", "SLO_NO_TREE_WARN": ""})

        assert "OLDER than HEAD" in notice
        assert "file.txt" in notice
        assert "git restore --source=HEAD --worktree" in notice

    def test_notice_is_silent_on_a_clean_tree(self, tmp_path, monkeypatch):
        from devtools import tree

        root = make_checkout(tmp_path / "silent", commits=2)
        monkeypatch.setattr(tree, "resolve_tree", lambda *a, **k: root)

        assert tree.rollback_notice({"SLO_TREE": "", "SLO_NO_TREE_WARN": ""}) is None

    def test_env_switch_silences_the_notice(self, tmp_path, monkeypatch):
        from devtools import tree

        root = make_checkout(tmp_path / "mute", commits=3)
        (root / "file.txt").write_text("0\n", encoding="utf-8")
        monkeypatch.setattr(tree, "resolve_tree", lambda *a, **k: root)

        assert tree.rollback_notice({"SLO_NO_TREE_WARN": "1"}) is None


class TestCliWiring:
    """The resolver is only useful if the command that reports it exists.

    The command moved out of the product CLI: `sloughgpt tree` is now
    `devtools tree`, parsed by the devtools entry point. The startup warning
    still lives in the product CLI (it fires for checkout users), so it keeps
    its own assertions below.
    """

    @pytest.fixture
    def cli_mod(self):
        from apps.cli.src import cli

        return cli

    def test_tree_command_is_registered(self):
        from devtools.cli import build_parser

        assert build_parser().parse_args(["tree"]).command == "tree"

    def test_tree_command_declares_its_switches(self):
        """The command's vocabulary is declared once, in the parser."""
        from devtools.cli import build_parser

        args = build_parser().parse_args(["tree", "--set", "latest", "--list", "--resolve"])
        assert (args.set, args.list, args.resolve) == ("latest", True, True)

    def test_check_asks_the_resolver_for_a_rollback_scan(self, cli_mod, monkeypatch):
        """`devtools tree` must report a worktree older than HEAD, not just staleness."""
        from devtools import tree
        from devtools import tree_command as tree_cmd

        seen: dict = {}

        def fake_info(path, **kwargs):
            seen.update(kwargs)
            return tree.TreeInfo(
                path=Path("/x"), branch="main", head="abc", behind=0, ahead=0, dirty=True
            )

        monkeypatch.setattr(tree_cmd.tree_mod, "tree_info", fake_info)
        monkeypatch.setattr(tree_cmd.tree_mod, "resolve_tree", lambda *a, **k: Path("/x"))

        class Args:
            resolve = False
            list = False
            set = None

        tree_cmd.cmd_tree(Args())

        assert seen.get("rollback") is True

    def test_list_asks_the_resolver_for_a_rollback_scan(self, monkeypatch):
        from devtools import tree_command as tree_cmd

        seen: dict = {}

        def fake_describe(**kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(tree_cmd.tree_mod, "describe_all", fake_describe)
        tree_cmd._print_list()

        assert seen.get("rollback") is True

    def test_resolve_prints_the_tree_for_scripts(self, capsys):
        from devtools import tree
        from devtools.cli import build_parser
        from devtools.tree_command import cmd_tree

        cmd_tree(build_parser().parse_args(["tree", "--resolve"]))

        assert capsys.readouterr().out.strip() == str(tree.resolve_tree())

    @pytest.fixture(autouse=True)
    def _no_auto_adopt(self, monkeypatch):
        """Startup wiring tests pin the warning channel, not the adoption gate."""
        from devtools import tree

        monkeypatch.setattr(tree, "auto_adopt_latest", lambda **kwargs: None)

    def test_repoint_is_reported_instead_of_the_stale_warning(self, cli_mod, monkeypatch, capsys):
        from devtools import tree

        monkeypatch.setattr(
            tree, "auto_adopt_latest", lambda **kwargs: (Path("/old"), Path("/new"))
        )
        warned: list[str] = []

        def boom(*args, **kwargs):
            warned.append("stale")
            return "! stale"

        monkeypatch.setattr(tree, "stale_notice", boom)
        cli_mod._warn_if_stale_tree([])
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "repointed" in captured.err
        assert "/old" in captured.err and "/new" in captured.err
        assert warned == []

    def test_stale_warning_goes_to_stderr_and_never_stdout(self, cli_mod, monkeypatch, capsys):
        """A warning must not corrupt piped stdout (`--json` consumers)."""
        from devtools import tree

        monkeypatch.setattr(tree, "stale_notice", lambda *a, **k: "! stale tree")
        monkeypatch.setattr(tree, "rollback_notice", lambda *a, **k: None)
        cli_mod._warn_if_stale_tree([])
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "stale tree" in captured.err

    def test_rollback_warning_goes_to_stderr_and_never_stdout(self, cli_mod, monkeypatch, capsys):
        """The silent-revert warning rides the same stderr-only channel."""
        from devtools import tree

        monkeypatch.setattr(tree, "stale_notice", lambda *a, **k: None)
        monkeypatch.setattr(tree, "rollback_notice", lambda *a, **k: "! rolled back")
        cli_mod._warn_if_stale_tree([])
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "rolled back" in captured.err

    @pytest.mark.parametrize(
        "argv",
        [
            ["--json"],
            ["--quiet"],
            ["--help"],
            ["--version"],
            ["tree"],
            ["tree", "--list"],
        ],
    )
    def test_stays_quiet_where_it_would_be_noise(self, cli_mod, monkeypatch, capsys, argv):
        from devtools import tree

        monkeypatch.setattr(tree, "stale_notice", lambda *a, **k: "! stale tree")
        cli_mod._warn_if_stale_tree(argv)
        assert capsys.readouterr().err == ""

    def test_a_broken_resolver_never_fails_a_command(self, cli_mod, monkeypatch, capsys):
        from devtools import tree

        def boom(*_a, **_k):
            raise RuntimeError("git exploded")

        monkeypatch.setattr(tree, "stale_notice", boom)
        cli_mod._warn_if_stale_tree([])  # must not raise
        assert capsys.readouterr().err == ""


class TestSetCommand:
    """`--set` is the only action with side effects, so it is pinned hardest."""

    def _args(self, **kwargs):
        class Args:
            pass

        args = Args()
        args.resolve = False
        args.list = False
        args.set = None
        for key, value in kwargs.items():
            setattr(args, key, value)
        return args

    def test_repoints_the_launcher_and_says_old_then_new(self, tmp_path, monkeypatch, capsys):
        from devtools import tree
        from devtools.tree_command import cmd_tree

        old = make_checkout(tmp_path / "old")
        new = make_checkout(tmp_path / "new")
        launcher = tmp_path / "bin" / "sloughgpt"
        launcher.parent.mkdir()
        os.symlink(old / "sloughgpt", launcher)
        monkeypatch.setattr(tree, "launcher_path", lambda: launcher)

        with pytest.raises(SystemExit) as exit_info:
            cmd_tree(self._args(set=str(new)))

        assert exit_info.value.code == 0
        assert launcher.resolve() == (new / "sloughgpt").resolve()

    def test_refusal_is_a_nonzero_exit_not_a_traceback(self, tmp_path, capsys):
        from devtools.tree_command import cmd_tree

        with pytest.raises(SystemExit) as exit_info:
            cmd_tree(self._args(set=str(tmp_path / "not-a-checkout")))

        assert exit_info.value.code == 1

    def test_latest_adopts_the_clean_current_main_checkout(self, tmp_path, monkeypatch):
        from devtools import tree
        from devtools.tree_command import cmd_tree

        good = make_checkout(tmp_path / "good")
        stale = make_checkout(tmp_path / "stale", behind=3)
        launcher = tmp_path / "bin" / "sloughgpt"
        launcher.parent.mkdir()
        os.symlink(stale / "sloughgpt", launcher)

        monkeypatch.setattr(tree, "launcher_path", lambda: launcher)
        monkeypatch.setattr(tree, "main_checkout", lambda *a, **k: good)
        monkeypatch.setattr(
            tree,
            "describe_all",
            lambda paths=None, **kw: [
                tree.tree_info(stale, dirty=True),
                tree.tree_info(good, dirty=True),
            ],
        )
        monkeypatch.setattr(tree, "active_claims", lambda: {})

        with pytest.raises(SystemExit) as exit_info:
            cmd_tree(self._args(set="latest"))

        assert exit_info.value.code == 0
        assert launcher.resolve() == (good / "sloughgpt").resolve()

    def test_latest_refuses_when_the_main_checkout_is_stale(self, tmp_path, monkeypatch):
        from devtools import tree
        from devtools.tree_command import cmd_tree

        stale = make_checkout(tmp_path / "stale", behind=3)
        lane = make_checkout(tmp_path / "lane")
        launcher = tmp_path / "bin" / "sloughgpt"
        launcher.parent.mkdir()
        os.symlink(stale / "sloughgpt", launcher)

        monkeypatch.setattr(tree, "launcher_path", lambda: launcher)
        monkeypatch.setattr(tree, "main_checkout", lambda *a, **k: stale)
        monkeypatch.setattr(
            tree,
            "describe_all",
            lambda paths=None, **kw: [
                tree.tree_info(stale, dirty=True),
                tree.tree_info(lane, dirty=True),
            ],
        )
        monkeypatch.setattr(tree, "active_claims", lambda: {})

        with pytest.raises(SystemExit) as exit_info:
            cmd_tree(self._args(set="latest"))

        assert exit_info.value.code == 1
        assert launcher.resolve() == (stale / "sloughgpt").resolve()

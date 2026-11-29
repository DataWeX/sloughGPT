"""Derived state — share node_modules and content-addressed caches, never copy.

Every repository is built in ``tmp_path``: the gates must hold for a repository
nobody is using, never for the checkout the suite happens to sit in.

The contract, and why each clause exists:

* a lane gets a symlink only when its governing lockfile hashes equal the
  primary's — a stale lockfile never silently shares another lane's modules;
* a lane that already has a real directory keeps it (nothing is replaced);
* a symlink pointing somewhere else keeps pointing there;
* ``.pytest_cache`` is never shared (mutable run state would leak ``--lf``
  results between lanes);
* the primary checkout is only ever read.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "packages", "devtools", "src")
)

from devtools import derived  # noqa: E402


def make_tree(root: Path, *, lockfile: str = "{}\n") -> Path:
    """A directory shaped like a checkout: a lockfile and a node_modules tree."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "package-lock.json").write_text(lockfile, encoding="utf-8")
    (root / "node_modules" / "left-pad").mkdir(parents=True)
    (root / "node_modules" / "left-pad" / "index.js").write_text("", encoding="utf-8")
    return root


def make_lane(parent: Path, *, lockfile: str = "{}\n") -> Path:
    """A sibling lane carrying only the lockfile (no installed modules).

    Sibling, never inside: a lane nested in the primary would make the
    "never touches the primary" assertion vacuous.
    """
    lane = parent / ".wt-lane"
    lane.mkdir()
    (lane / "package-lock.json").write_text(lockfile, encoding="utf-8")
    return lane


def by_rel(shares) -> dict:
    return {share.rel: share for share in shares}


class TestPlan:
    def test_matching_lockfile_plans_the_share(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)

        share = by_rel(derived.plan(lane, primary))["node_modules"]

        assert share.action == "pending"
        assert share.reason == ""

    def test_different_lockfile_refuses_to_share(self, tmp_path):
        primary = make_tree(tmp_path / "primary", lockfile='{"a": 1}\n')
        lane = make_lane(tmp_path, lockfile='{"a": 2}\n')

        share = by_rel(derived.plan(lane, primary))["node_modules"]

        assert share.action == "skipped"
        assert "lockfile differs" in share.reason
        # Both digests are in the message: a refusal must be diagnosable.
        assert derived.digest(primary / "package-lock.json") in share.reason

    def test_lane_without_a_lockfile_is_not_shared(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = tmp_path / "primary" / ".wt-lane"
        lane.mkdir()

        share = by_rel(derived.plan(lane, primary))["node_modules"]

        assert share.action == "skipped"
        assert "lane has no package-lock.json" in share.reason

    def test_primary_without_modules_is_not_shared(self, tmp_path):
        primary = tmp_path / "primary"
        primary.mkdir()
        (primary / "package-lock.json").write_text("{}\n", encoding="utf-8")
        lane = make_lane(tmp_path)

        share = by_rel(derived.plan(lane, primary))["node_modules"]

        assert share.action == "skipped"
        assert share.reason == "primary has none"

    def test_real_directory_in_the_lane_is_left_alone(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)
        (lane / "node_modules" / "own").mkdir(parents=True)

        share = by_rel(derived.plan(lane, primary))["node_modules"]

        assert share.action == "skipped"
        assert "real directory" in share.reason

    def test_symlink_elsewhere_is_not_rewritten(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        os.symlink(elsewhere, lane / "node_modules")

        share = by_rel(derived.plan(lane, primary))["node_modules"]

        assert share.action == "skipped"
        assert share.reason == "already links elsewhere"

    def test_existing_correct_symlink_reads_as_linked(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)
        os.symlink(primary / "node_modules", lane / "node_modules")

        assert by_rel(derived.plan(lane, primary))["node_modules"].action == "linked"

    def test_nested_node_modules_are_discovered_not_listed(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        nested = primary / "apps" / "web"
        (nested / "node_modules" / "x").mkdir(parents=True)
        lane = make_lane(tmp_path)
        (lane / "apps" / "web").mkdir(parents=True)
        (lane / "apps" / "web" / "package-lock.json").write_text("{}\n", encoding="utf-8")

        shares = by_rel(derived.plan(lane, primary))

        assert "apps/web/node_modules" in shares
        assert shares["apps/web/node_modules"].action == "pending"

    def test_node_modules_inside_node_modules_is_not_a_candidate(self, tmp_path):
        # Found by measuring the real repo: 40+ ``node_modules/<pkg>/node_modules``
        # entries were reported as separate shares, and they are already covered
        # by the enclosing tree.
        primary = make_tree(tmp_path / "primary")
        (primary / "node_modules" / "vite" / "node_modules" / "esbuild").mkdir(parents=True)
        lane = make_lane(tmp_path)

        rels = set(by_rel(derived.plan(lane, primary)))

        assert rels == {"node_modules", ".ruff_cache", ".turbo"}

    def test_caches_are_shared_without_a_lockfile_gate(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        (primary / ".ruff_cache").mkdir()
        (primary / ".turbo").mkdir()
        lane = make_lane(tmp_path, lockfile='{"different": true}\n')

        shares = by_rel(derived.plan(lane, primary))

        assert shares[".ruff_cache"].action == "pending"
        assert shares[".turbo"].action == "pending"

    def test_pytest_cache_is_never_shared(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        (primary / ".pytest_cache").mkdir()
        lane = make_lane(tmp_path)

        assert ".pytest_cache" not in by_rel(derived.plan(lane, primary))

    def test_plan_writes_nothing(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)

        derived.plan(lane, primary)

        assert list(lane.iterdir()) == [lane / "package-lock.json"]


class TestSeed:
    def test_seed_links_modules_and_caches(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        (primary / ".turbo").mkdir()
        lane = make_lane(tmp_path)

        shares = by_rel(derived.seed(lane, primary))

        assert shares["node_modules"].action == "linked"
        assert shares[".turbo"].action == "linked"
        assert (lane / "node_modules").is_symlink()
        assert (lane / "node_modules").resolve() == (primary / "node_modules").resolve()
        # The lane reads the real content through the link.
        assert (lane / "node_modules" / "left-pad" / "index.js").is_file()

    def test_seed_is_idempotent(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)

        derived.seed(lane, primary)
        second = by_rel(derived.seed(lane, primary))

        assert second["node_modules"].action == "linked"
        assert (lane / "node_modules").is_symlink()

    def test_seed_never_touches_the_primary(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        before = sorted(p.relative_to(primary).as_posix() for p in primary.rglob("*"))
        lane = make_lane(tmp_path)

        derived.seed(lane, primary)

        after = sorted(p.relative_to(primary).as_posix() for p in primary.rglob("*"))
        assert before == after
        assert not (primary / "node_modules").is_symlink()

    def test_seed_degrades_when_symlinks_are_unavailable(self, tmp_path, monkeypatch):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)

        def refuse(*_args, **_kwargs):
            raise OSError(1, "Operation not permitted")

        monkeypatch.setattr(derived.os, "symlink", refuse)

        shares = by_rel(derived.seed(lane, primary))

        assert shares["node_modules"].action == "skipped"
        assert "symlink unavailable" in shares["node_modules"].reason
        assert not (lane / "node_modules").exists()

    def test_seed_creates_missing_parent_dirs(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        nested = primary / "apps" / "web"
        (nested / "node_modules" / "x").mkdir(parents=True)
        lane = make_lane(tmp_path)

        derived.seed(lane, primary)

        assert (lane / "apps" / "web" / "node_modules").is_symlink()


class TestOwns:
    def test_own_copy_is_reported(self, tmp_path):
        tree = make_tree(tmp_path / "tree")

        assert derived.owns(tree) == ["node_modules"]

    def test_shared_copy_is_not_an_own_copy(self, tmp_path):
        primary = make_tree(tmp_path / "primary")
        lane = make_lane(tmp_path)
        os.symlink(primary / "node_modules", lane / "node_modules")

        assert derived.owns(lane) == []


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)


class TestCreateSeeds:
    """``wt new`` must never produce a lane with a second copy of node_modules."""

    def test_create_shares_derived_state(self, tmp_path):
        from devtools import worktree as wt_mod

        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@example.com")
        _git(repo, "config", "user.name", "t")
        _git(repo, "checkout", "-q", "-b", "main")
        (repo / "package-lock.json").write_text("{}\n", encoding="utf-8")
        (repo / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
        (repo / "node_modules" / "dep").mkdir(parents=True)
        (repo / "node_modules" / "dep" / "index.js").write_text("", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "base")
        _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

        path, _branch = wt_mod.create(
            "20260101_000000_card", "a lane", root=repo, session="ses_test", board_dir=tmp_path
        )

        assert (path / "node_modules").is_symlink()
        assert (path / "node_modules").resolve() == (repo / "node_modules").resolve()

    def test_seeded_links_are_not_untracked_noise(self, tmp_path):
        """A shared cache must not make every lane look dirty.

        Found by dogfooding: ``.gitignore`` had ``.ruff_cache/`` with a trailing
        slash, which matches a directory but not a symlink — so a seeded lane
        reported two untracked entries forever. The ignore file now carries both
        forms; this pins the outcome rather than the spelling.
        """
        from devtools import worktree as wt_mod

        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@example.com")
        _git(repo, "config", "user.name", "t")
        _git(repo, "checkout", "-q", "-b", "main")
        (repo / ".gitignore").write_text(".ruff_cache/\n.ruff_cache\nnode_modules/\n")
        (repo / ".ruff_cache" / "v").mkdir(parents=True)
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "base")
        _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

        path, _branch = wt_mod.create(
            "20260101_000001_card", "cache lane", root=repo, session="ses_test", board_dir=tmp_path
        )

        status = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
        assert status == "", f"seeded lane reports untracked entries: {status!r}"

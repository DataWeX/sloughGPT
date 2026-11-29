"""Boundary: VCS/developer-environment tooling lives in devtools, not the product.

The codebase is the core stack, the MLOps/AI-ML backend, the app surface, state
and engines. Git worktree lifecycle and derived-state sharing are *development*
concerns, so they live in ``packages/devtools``. Three things are asserted:

* **the core stack never imports devtools** — ``domain/`` may not; a fact about
  checkouts has to be passed in, not imported. The developer-facing CLI is the
  one allowed importer, and only the three files that wire its commands;
* **no new git subprocess calls appear in ``apps/``** — the existing ones are
  grandfathered in a shrink-only baseline, exactly like the page and command
  parity ratchets. Fixing one means deleting its entry, and a new one fails;
* **the policy is config, not constants** — ``devtools.toml`` parses and every
  exclusion carries its reason.

The baseline may only shrink. Adding an entry is an explicit, reviewed edit.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).resolve().parent / "devtools_boundary_baseline.json"

#: The only places the developer-facing CLI may wire itself to devtools.
#: Shrink-only in spirit: a new importer means a new product-side dependency.
CLI_WIRING = {
    "apps/cli/src/cli.py",
    "apps/cli/src/commands/tree.py",
    "apps/cli/src/commands/dev.py",
}


def _python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _imports_devtools(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "devtools" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "devtools":
                return True
    return False


def _calls_git(path: Path) -> bool:
    """Does this file hand a literal ``"git"`` to a subprocess?"""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, SyntaxError):
        return False
    has_subprocess = "subprocess" in source
    if not has_subprocess:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "git":
            return True
    return False


def _git_offenders() -> list[str]:
    return [
        path.relative_to(REPO).as_posix()
        for path in _python_files(REPO / "apps")
        if _calls_git(path)
    ]


class TestProductNeverImportsDevtools:
    def test_domain_does_not_import_devtools(self):
        offenders = [
            path.relative_to(REPO).as_posix()
            for path in _python_files(REPO / "domain")
            if _imports_devtools(path)
        ]
        assert offenders == [], (
            f"domain/ is the core stack and must not import developer tooling: {offenders}"
        )

    def test_only_the_cli_wiring_imports_devtools(self):
        offenders = {
            path.relative_to(REPO).as_posix()
            for path in _python_files(REPO / "apps")
            if _imports_devtools(path)
        }
        assert offenders <= CLI_WIRING, (
            "only the CLI's command wiring may import devtools; the rest of apps/ "
            f"is the product: {sorted(offenders - CLI_WIRING)}"
        )


class TestNoNewGitInApps:
    def test_offenders_match_the_baseline(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        current = _git_offenders()
        new = sorted(set(current) - set(baseline["files"]))
        assert new == [], (
            f"new git subprocess calls in apps/ — VCS lifecycle belongs in packages/devtools: {new}"
        )

    def test_baseline_may_only_shrink(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        current = set(_git_offenders())
        stale = sorted(set(baseline["files"]) - current)
        assert stale == [], (
            "these files no longer call git — delete them from "
            f"{BASELINE.name} so the ratchet keeps shrinking: {stale}"
        )


class TestMovedModulesLiveInDevtools:
    def test_vcs_modules_are_gone_from_apps(self):
        for rel in (
            "apps/cli/src/core/tree.py",
            "apps/cli/src/core/worktree.py",
            "apps/cli/src/core/derived.py",
            "apps/cli/src/commands/worktree.py",
        ):
            assert not (REPO / rel).exists(), f"{rel} belongs in packages/devtools"

    def test_devtools_owns_them(self):
        for rel in ("tree.py", "worktree.py", "derived.py", "policy.py"):
            assert (REPO / "packages" / "devtools" / "src" / "devtools" / rel).is_file()


class TestPolicyIsConfig:
    def test_repository_ships_a_config(self):
        assert (REPO / "devtools.toml").is_file(), "policy must be declared in devtools.toml"

    def test_never_share_entries_explain_themselves(self):
        from devtools import policy

        loaded = policy.load(REPO)
        assert loaded.source is not None
        assert loaded.derived.never_share, "the never-share set must be explicit"
        for path, reason in loaded.derived.never_share.items():
            assert reason.strip(), f"{path} is excluded with no reason"

    def test_protected_trees_are_declared(self):
        from devtools import policy

        protected = policy.load(REPO).worktree.protected
        assert ".wt-fbdrv" in protected and ".wt-voice" in protected
        assert "kanban-sync-wt" in protected

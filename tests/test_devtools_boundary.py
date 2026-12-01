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
    "apps/cli/src/cli.py",  # banner tree stamp (a read, not a command)
    "apps/cli/src/commands/dev.py",  # dev-server web-tree header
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


_SUBPROCESS_CALLS = frozenset({"run", "check_output", "call", "check_call", "Popen", "getoutput"})


def _git_command(node: ast.AST) -> bool:
    """Is this expression a command that starts with ``git``?

    Accepts ``["git", ...]``, ``("git", ...)`` and ``"git ..."`` — the three
    spellings a subprocess call actually takes. A bare ``"git"`` string that is
    not in command position is *not* one: a model-download backend named
    ``git`` is a product feature, not a VCS call.
    """
    if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
        first = node.elts[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value == "git" or first.value.startswith("git ")
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value == "git" or node.value.startswith("git ")
    return False


def _calls_git(path: Path) -> bool:
    """Does this file actually invoke git through a subprocess?

    Detection is by shape, not by substring. The first version of this gate
    asked only whether ``"subprocess"`` appeared anywhere in the source and
    whether any string constant equalled ``"git"`` — which flagged
    ``apps/api/server/routers/models.py``, a model-download router that has a
    backend *named* git and a docstring containing the word "subprocesses".
    A shrink-only ratchet must not grandfather an innocent file: a false
    positive there is permanent noise that teaches everyone to ignore the gate.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name not in _SUBPROCESS_CALLS:
            continue
        if not node.args:
            continue
        if _git_command(node.args[0]):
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


class TestGitDetectionIsByShape:
    """The detector must flag invocations, not vocabulary.

    The first version flagged any file containing the word ``subprocess`` and a
    string constant ``"git"`` — which caught a model-download router with a
    backend *named* git. A shrink-only ratchet cannot afford that: an innocent
    file parked in the baseline is permanent noise, and everyone learns to
    ignore the gate.
    """

    def _write(self, tmp_path, body: str):
        path = tmp_path / "sample.py"
        path.write_text(body, encoding="utf-8")
        return path

    def test_a_backend_named_git_is_not_an_offender(self, tmp_path):
        path = self._write(
            tmp_path,
            """
def describe():
    \"\"\"Spawn model downloads in subprocesses.\"\"\"
    backend = {"name": "git", "description": "Git repositories"}
    return backend
""",
        )
        assert _calls_git(path) is False

    def test_a_real_git_call_is_an_offender(self, tmp_path):
        path = self._write(
            tmp_path,
            """
import subprocess

def status():
    return subprocess.run(["git", "status"], capture_output=True)
""",
        )
        assert _calls_git(path) is True

    def test_a_shell_string_git_call_is_an_offender(self, tmp_path):
        path = self._write(
            tmp_path,
            """
import subprocess

def status():
    return subprocess.run("git status", shell=True)
""",
        )
        assert _calls_git(path) is True

    def test_the_models_router_is_not_an_offender(self):
        router = REPO / "apps" / "api" / "server" / "routers" / "models.py"
        assert router.is_file()
        assert _calls_git(router) is False, (
            "models.py names a download backend 'git'; it does not invoke git"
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

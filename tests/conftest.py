"""Pytest configuration: path bootstrap, CI shard hook, shared fixtures."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from pathlib import Path

import pytest

from tests import shard_split


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """CI sharding (card 20261107_112103): honour SLO_TEST_SHARD="k/n".

    Registered tryfirst so the slice happens before any other plugin's
    selection (marker filters etc. then apply to this shard's list — union
    of the shards is unchanged either way). Unset -> no-op: local runs,
    testmon closures and every non-CI suite collect exactly as before.
    A malformed spec is a usage error, not a silent full-suite run.
    """
    spec = shard_split.enabled()
    if spec is None:
        return
    try:
        items[:] = shard_split.apply(items, spec)
    except ValueError as e:
        raise pytest.UsageError(str(e)) from e


_REPO_ROOT = Path(__file__).resolve().parent.parent
# Add project sub-packages at high priority (position 0).
# _REPO_ROOT itself goes at the end to avoid shadowing sub-package modules.
for _p in (
    _REPO_ROOT / "packages" / "sdk-py",
    _REPO_ROOT / "apps" / "api" / "server",
    _REPO_ROOT / "apps" / "cli" / "src",
):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)
# Add repo root last — don't insert at front to avoid shadowing cli module.
_s_root = str(_REPO_ROOT)
if _s_root not in sys.path:
    sys.path.append(_s_root)


# ── One module object per server file (card 20261206_064934) ────────────────
# ``apps/api/server`` is on sys.path above because production imports the server
# as ``routers.*`` / ``infrastructure.*``. Some tests import the same file as
# ``apps.api.server.*`` instead, and Python then loads it TWICE: two module
# objects, two ``_instance`` singletons, two ``register_chat_engine`` calls.
# Whichever copy executes last owns the global chat engine, while a
# ``patch("apps.api.server.routers.inference.get_provider")`` patches the other
# copy — the turn reaches the real (empty) provider registry and dies at
# ``provider is None`` / "Model not loaded". That is how 11
# ``test_inference_router`` tests went red only in the full run: every one of
# them passes when the file runs alone because then only the patched copy
# exists. The short name is canonical — it is what the app itself imports —
# so the long name must alias it, never load a second copy.
_CANONICAL_PREFIX = "apps.api.server."


class _AliasLoader(importlib.abc.Loader):
    """Hand back an already-imported module instead of re-executing the file."""

    def __init__(self, module):
        self._module = module

    def create_module(self, spec):
        return self._module

    def exec_module(self, module):
        return None


class _CanonicalAliasFinder(importlib.abc.MetaPathFinder):
    """Resolve ``apps.api.server.X`` to the one canonical module ``X``."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_CANONICAL_PREFIX):
            return None
        short = fullname[len(_CANONICAL_PREFIX) :]
        if not short:
            return None
        module = sys.modules.get(short) or importlib.import_module(short)
        return importlib.util.spec_from_loader(fullname, _AliasLoader(module))


if not any(isinstance(_f, _CanonicalAliasFinder) for _f in sys.meta_path):
    sys.meta_path.insert(0, _CanonicalAliasFinder())


def build_test_app(*routers):
    """Build a FastAPI app with exception handlers registered.

    Usage::

        app = build_test_app(my_router)
        client = TestClient(app)

    This ensures raise_error() exceptions are properly caught and
    converted to JSON responses, matching production behavior.
    """
    from fastapi import FastAPI

    app = FastAPI()
    for r in routers:
        app.include_router(r)

    from infrastructure.exception_handlers import register_all_handlers

    register_all_handlers(app)

    return app


@pytest.fixture(autouse=True)
def _clear_chat_response_cache():
    """Isolate the session-keyed chat replay cache between tests.

    Module-level state (infrastructure.chat_response_cache): a completed
    turn in one test would otherwise be replayed into the next test's
    identical POST (card 8125c86e).
    """
    from infrastructure.chat_response_cache import _chat_response_cache

    _chat_response_cache.clear()
    yield
    _chat_response_cache.clear()


@pytest.fixture(autouse=True)
def _stop_infra_threads():
    """L3: stop leaked infra background threads after each test (root suite).

    The mirror of tests/core-py/conftest.py's fixture (aabe3dd09) — that
    conftest never loads for `tests/`, so the root suite leaked the same
    threads: the CI `test-root` job finished all tests in ~2.5 min, then
    hung at interpreter exit with `feedback-scheduler`/engine threads
    alive, holding the CI/CD concurrency group for hours (card
    20261102_025758). Only subsystems this test imported are touched.
    """
    yield
    workflow_mod = sys.modules.get("domain.feedback._internal.workflow")
    if workflow_mod is not None:
        stop_all = getattr(workflow_mod, "stop_all_workflows", None)
        if stop_all is not None:
            stop_all()
    faf_mod = sys.modules.get("domain.infrastructure._internal.fire_and_forget")
    if faf_mod is not None:
        reset = getattr(faf_mod, "reset_pool", None)
        if reset is not None:
            reset()
    idle_mod = sys.modules.get("domain.infrastructure._internal.idle_manager")
    if idle_mod is not None:
        stop_all = getattr(idle_mod, "stop_all_idle_managers", None)
        if stop_all is not None:
            stop_all()
    pugqeep_mod = sys.modules.get("domain.infrastructure._internal.pugqeep.engine")
    if pugqeep_mod is not None:
        stop_all = getattr(pugqeep_mod, "stop_all_pugqeep", None)
        if stop_all is not None:
            stop_all()


@pytest.fixture
def api_base_url() -> str:
    """Base URL for API tests."""
    return "http://localhost:8000"


@pytest.fixture
def test_user() -> dict:
    return {
        "username": "testuser",
        "email": "test@example.com",
        "password": "testpass123",
    }


@pytest.fixture
def test_model() -> str:
    return "gpt2"


@pytest.fixture
def test_dataset() -> str:
    return "wikitext-103"


@pytest.fixture
def test_training_config() -> dict:
    return {
        "name": "Test Training",
        "model": "gpt2",
        "dataset": "wikitext-103",
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 1e-5,
    }


class TestHelpers:
    @staticmethod
    def assert_response_success(response, status_code=200):
        assert response.status_code == status_code, (
            f"Expected {status_code}, got {response.status_code}"
        )

    @staticmethod
    def assert_has_keys(data: dict, keys: list):
        for key in keys:
            assert key in data, f"Missing key: {key}"


@pytest.fixture
def helpers() -> TestHelpers:
    return TestHelpers()


def pytest_sessionstart(session):
    try:
        from scripts.purge_stale_pyc import purge_stale_pyc

        purge_stale_pyc(apply=True)  # noqa: I001
    except Exception:
        pass  # bytecode purge is a guard, never a session-breaker

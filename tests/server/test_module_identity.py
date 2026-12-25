"""The server suite must hold ONE module object per source file.

Regression guard for card 20261206_064934. ``apps/api/server`` is on
``sys.path`` (production imports ``routers.*`` / ``infrastructure.*``) while
several tests import the same files as ``apps.api.server.*``. Without an
alias those are two module objects: two ``_instance`` singletons, two
``register_chat_engine`` calls, and a ``patch("apps.api.server.routers.
inference.get_provider")`` that lands on a copy the running router never
reads. The visible symptom was 11 ``test_inference_router`` tests going red
only in a full ``tests/server`` run — each one green when its file ran alone,
since then only the patched copy existed.

``tests/conftest.py`` installs the alias finder that keeps both names bound to
the canonical (short) module; these tests keep it honest.
"""

from __future__ import annotations

import importlib
import sys

CANONICAL_PREFIX = "apps.api.server."


def test_long_and_short_import_roots_are_the_same_module():
    # Long name FIRST: when the short module is not loaded yet, the finder must
    # import it (the canonical copy) rather than executing the file a second
    # time. That is the direction that used to create the duplicate.
    long_form = importlib.import_module("apps.api.server.routers.inference")
    short_form = importlib.import_module("routers.inference")

    assert long_form is short_form, (
        "apps.api.server.routers.inference is a second copy of routers/inference.py — "
        "a patch on one would not reach the other"
    )


def test_chat_engine_lives_in_the_module_tests_patch():
    """The engine the chat route uses must be the one patches target."""
    import routers.inference as inference

    from domain.generate.engine import get_chat_engine

    engine = get_chat_engine()
    assert engine is inference._instance._engine, (
        "the registered chat engine is not the router's engine — patches on "
        "the router would not reach the live pipeline"
    )
    # The engine's callbacks are lambdas defined in routers.inference, so
    # patching that module's globals reaches the live pipeline.
    assert engine._get_model_status.__globals__ is inference.__dict__, (
        "the registered chat engine belongs to a different copy of "
        "routers/inference.py than the canonical module"
    )


def test_no_server_module_has_two_identities():
    """Sweep: no non-package ``apps.api.server.X`` keeps a second object."""
    duplicated = [
        (name, short)
        for name, short in (
            (name, name[len(CANONICAL_PREFIX) :])
            for name in list(sys.modules)
            if name.startswith(CANONICAL_PREFIX)
        )
        if short
        and short in sys.modules
        and not hasattr(sys.modules[name], "__path__")
        and sys.modules[name] is not sys.modules[short]
    ]
    assert not duplicated, (
        "same file loaded under two module names (patch targets would only "
        f"reach one copy): {duplicated}"
    )

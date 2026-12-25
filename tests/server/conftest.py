"""Server-suite isolation: no test may write the checkout's real ``data/``.

``apps/api/server/routers/inference.py`` schedules ``capture`` and
``get_response_tracker().log`` as background work on every turn, so a server
test that drives one appends to ``<checkout>/data/api_conversations/corpus.jsonl``
and ``<checkout>/data/response_logs/`` unless those sinks are redirected.

Two reasons that must never happen (card 20261205_141522):

- ``data/api_conversations/corpus.jsonl`` is the skipif guard of
  ``tests/core-py/test_distill_corpus_manifest.py``, so a leaked row makes an
  unrelated suite order-dependent (red after a neighbour ran, green alone);
- the same corpus is a training source, so synthetic ``User: hi`` turns can
  enter the distillation data.

Why redirect the sinks instead of patching ``capture``/``get_response_tracker``
to no-ops at the router (the per-file pattern ``test_chat_prompt_overflow.py``
started with): a no-op hides the call, so a server test that asserts the turn's
capture/tracker interplay would silently assert against a stub. Redirecting
keeps the real functions and the real code path — only the output directory
moves — so behaviour stays observable and the leak is impossible.
"""

from __future__ import annotations

import importlib

import pytest


def _conversation_log_module():
    """The module that owns ``capture()``'s logger lookup.

    ``domain.infrastructure.conversation_log`` is a re-export shim; the real
    module-level ``_logger``/``get_conversation_logger`` live one level in.
    Imported by name, not read off the package: the package ``__init__`` does
    not import this submodule, so an attribute read depends on some other test
    having imported the router first (a file that does not would error at
    fixture setup — found while diagnosing card 20261206_064934).
    """
    return importlib.import_module("domain.infrastructure._internal.conversation_log")


def _response_tracker_module():
    """The module that owns ``get_response_tracker()``'s singleton."""
    return importlib.import_module("domain.feedback._internal.response_tracker")


@pytest.fixture(scope="session")
def _isolated_sinks(tmp_path_factory):
    """One tmp-backed logger + tracker for the whole server suite."""
    logger = _conversation_log_module().ConversationLogger(
        tmp_path_factory.mktemp("api_conversations")
    )
    tracker = _response_tracker_module().ResponseTracker(
        log_dir=str(tmp_path_factory.mktemp("response_logs"))
    )
    return logger, tracker


@pytest.fixture(autouse=True)
def no_real_data_writes(_isolated_sinks, monkeypatch):
    """Point both background sinks at the session's tmp dir, for every test."""
    logger, tracker = _isolated_sinks
    # ``capture()`` resolves the logger through this module global, so every
    # importer (the router holds a reference to ``capture``, not the accessor)
    # picks up the tmp logger.
    monkeypatch.setattr(_conversation_log_module(), "get_conversation_logger", lambda: logger)
    # ``get_response_tracker()`` returns this module global when set, so the
    # tmp tracker wins over the lazily created canonical one — and a test that
    # resets it gets the tmp instance back, because the global stays patched.
    monkeypatch.setattr(_response_tracker_module(), "_response_tracker", tracker)

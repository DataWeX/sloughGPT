"""Guard: the server suite never writes the checkout's real ``data/`` sinks.

``apps/api/server/routers/inference.py`` schedules ``capture`` (the conversation
corpus) and ``get_response_tracker().log`` (the response-log shards) as
background work, so every server test that drives a turn appends to
``<checkout>/data/api_conversations/corpus.jsonl``. That file is the skipif
guard of ``tests/core-py/test_distill_corpus_manifest.py``, so one leaked row
flips an unrelated suite from skipped to failed (~20 minutes of triage, card
20261205_141522), and the corpus is a training source, so synthetic
``User: hi`` / ``Assistant: ok`` turns can enter the distillation data.

``tests/server/conftest.py`` redirects both sinks to a tmp dir. This test is
the red-green proof that the redirect covers the real call sites: it calls the
same two entry points the router does and asserts the repo files are untouched.
"""

from __future__ import annotations

from pathlib import Path

from domain.feedback import get_response_tracker
from domain.infrastructure.conversation_log import capture

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS = REPO_ROOT / "data" / "api_conversations" / "corpus.jsonl"
RESPONSE_LOG_DIR = REPO_ROOT / "data" / "response_logs"


def _snapshot() -> tuple[bytes | None, list[str]]:
    """The observable state of both real sinks."""
    corpus = CORPUS.read_bytes() if CORPUS.exists() else None
    shards = sorted(p.name for p in RESPONSE_LOG_DIR.glob("*.jsonl"))
    return corpus, shards


def test_capture_and_tracker_leave_the_repo_sinks_untouched() -> None:
    before = _snapshot()

    # Exactly what the router schedules: one conversation capture and one
    # response-log write. Both must succeed (so the test cannot pass by the
    # sink being broken) while landing outside the checkout.
    assert capture("guard-prompt", "guard-response", model="guard-model") is not None
    get_response_tracker().log(
        user_message="guard-prompt",
        assistant_response="guard-response",
        model="guard-model",
        config={},
        session_id="guard-session",
        user_id="guard-user",
        tokens_generated=1,
        duration_ms=1.0,
    )

    assert _snapshot() == before

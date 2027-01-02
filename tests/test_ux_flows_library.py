"""Registry integrity + spec-linking for journeys.

Runs without a live stack — validates the declarative registry against
docs/UX_FLOWS.md so a renamed spec heading or dropped flow fails the suite.
The live sweep is `python -m avion journeys --flows packages/journeys/flows.toml`
(marked slow, only when
SLO_UX_LIVE=1).
"""

from __future__ import annotations

import os
import re
import tomllib
import urllib.request
from pathlib import Path

import pytest

from avion import AvionApp

_REPO = Path(__file__).resolve().parent.parent
_UX_FLOWS_MD = _REPO / "docs" / "UX_FLOWS.md"
_FLOWS_TOML = _REPO / "packages" / "journeys" / "flows.toml"

# Journeys are metadata (flows.toml); AvionApp interprets. Load once here.
_APP = AvionApp(flows_path=_FLOWS_TOML)
FLOWS = _APP.list_flows("web")
MOBILE_FLOWS = _APP.list_flows("mobile")
ALL_FLOWS = _APP.list_flows()


def get_flow(flow_id: str):
    # Web-only lookup (the registry-integrity semantics this module gates on).
    for flow in FLOWS:
        if flow.id == flow_id:
            return flow
    raise KeyError(flow_id)


def list_flows():
    return list(FLOWS)


def list_all_flows():
    return list(ALL_FLOWS)

# Copy that reaches the DOM through a shared component or a runtime string is
# allowed here by explicit, reviewed exception — the gate's default is "the
# flow waits on a literal that must exist somewhere in the web sources".
_DYNAMIC_TEXT_ALLOWLIST: set[str] = set()

_WEB_SOURCE_ROOTS = (_REPO / "apps" / "web", _REPO / "packages" / "strui" / "src")
_SKIP_DIRS = {
    "node_modules",
    ".next",
    "dist",
    "coverage",
    ".turbo",
    "__pycache__",
    "__tests__",
    "e2e",
    "cypress",
}


def _is_renderable_source(path: Path) -> bool:
    """Production UI source only — not the suites that assert on it."""
    if path.name.endswith((".d.ts",)):
        return False
    return not any(marker in path.name for marker in (".test.", ".spec.", ".stories."))


# Ratchet: web flows grandfathered without mapped tests. May only shrink.
# The tool-mode chat journeys (2-write … 11-wellness) were retired with the
# plain-composer change (b336a7955); 0-home, 1-chat, 7-talk, 12-training
# remain from that era, and 13-agents-loop joined with tests mapped. Of the
# grandfathered set, 1-chat has tests; 0-home/7-talk/12-training are unmapped.
_UNMAPPED_WEB_BASELINE = 3


def test_web_flows_registry():
    assert len(FLOWS) == 9
    assert len({f.id for f in FLOWS}) == 9, "flow ids must be unique"
    assert {f.id for f in FLOWS} == {
        "0-home",
        "1-chat",
        "7-talk",
        "12-training",
        "13-agents-loop",
        "14-kanban",
        "15-embeddings",
        "16-workspace",
        "17-plugins",
    }


def test_get_flow_lookup():
    assert get_flow("7-talk").label == "Talk Out Loud"
    with pytest.raises(KeyError):
        get_flow("does-not-exist")


def test_every_flow_links_to_an_existing_spec_heading():
    text = _UX_FLOWS_MD.read_text()
    for flow in ALL_FLOWS:
        assert flow.spec in text, f"{flow.id}: spec heading missing from UX_FLOWS.md: {flow.spec!r}"
        for feat in flow.features:
            assert feat in text, f"{flow.id}: feature heading missing from UX_FLOWS.md: {feat!r}"


def test_all_flow_ids_unique():
    assert len({f.id for f in ALL_FLOWS}) == len(ALL_FLOWS)


def test_mapped_impl_and_test_paths_exist():
    """Traceability: every listed implementation and test file must exist."""
    for flow in ALL_FLOWS:
        for path in flow.impl:
            assert (_REPO / path).is_file(), f"{flow.id}: impl path missing: {path}"
        for path in flow.tests:
            assert (_REPO / path).is_file(), f"{flow.id}: test path missing: {path}"


def test_mobile_flows_are_fully_mapped():
    """New (mobile) journeys must ship complete: features, impl, tests, owner."""
    assert MOBILE_FLOWS, "expected at least one mobile journey"
    for flow in MOBILE_FLOWS:
        assert flow.surface == "mobile"
        assert flow.features and flow.impl and flow.tests, f"{flow.id}: incomplete mapping"
        assert flow.owner, f"{flow.id}: no owner"


def test_web_unmapped_count_only_shrinks():
    unmapped = [f.id for f in FLOWS if not f.tests]
    assert len(unmapped) <= _UNMAPPED_WEB_BASELINE, (
        f"unmapped web flows grew past baseline: {unmapped}"
    )


def test_list_all_flows_preserves_registry_order():
    assert [f.id for f in list_all_flows()] == [f.id for f in ALL_FLOWS]


def test_flows_build_without_errors():
    for flow in FLOWS:
        steps = flow.build()
        assert steps, f"{flow.id} built zero steps"


def test_list_flows_preserves_registry_order():
    assert [f.id for f in list_flows()] == [f.id for f in FLOWS]


def _flow_text_assertions() -> set[str]:
    """Every literal a flow waits for, clicks, or verifies by text.

    Read from the flows.toml metadata — the same step data the live sweep
    interprets through avion, without building opaque closures.
    """
    data = tomllib.loads(_FLOWS_TOML.read_text(encoding="utf-8"))
    found: set[str] = set()
    for flow in data["flows"]:
        for step in flow.get("steps", []):
            op = step.get("op")
            if op in {"wait", "click"}:
                if text := step.get("text"):
                    found.add(text)
            elif op == "any_text":
                found.update(t for t in step.get("texts", []) if t)
            elif op == "goto":
                if text := step.get("verify"):
                    found.add(text)
            elif op == "click_button":
                if name := step.get("name"):
                    found.add(name)
            elif op == "exists":
                if selector := step.get("selector"):
                    found.update(re.findall(r'"([^"]+)"', selector))
    return found


def _web_source_haystack() -> str:
    chunks: list[str] = []
    for root in _WEB_SOURCE_ROOTS:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for filename in filenames:
                path = Path(dirpath) / filename
                if filename.endswith((".ts", ".tsx")) and _is_renderable_source(path):
                    chunks.append(path.read_text(errors="ignore"))
    return "\n".join(chunks)


def test_flow_text_assertions_are_rendered_by_web_sources():
    """A flow may only wait on copy the web app can actually render.

    Card 20261126_133503: ``wait '<label>'`` misses were abundantly flow drift,
    not app breakage — ``7-talk`` waited on "Speech recognition not supported"
    long after the engine gained server-transcription failover and stopped
    rendering that line. Nine more flows described tool-mode UI deleted on
    2026-11-16 and were retired (76ae88b37). This gate catches the next rename
    before a browser sweep pays for it.
    """
    assertions = _flow_text_assertions()
    assert assertions, "flows.toml parse found no text assertions — gate would pass vacuously"

    haystack = _web_source_haystack()
    assert haystack, "web source roots missing — gate would pass vacuously"

    missing = sorted(
        t for t in assertions if t not in haystack and t not in _DYNAMIC_TEXT_ALLOWLIST
    )
    assert not missing, (
        "journey steps assert on text absent from apps/web / packages/strui sources: "
        f"{missing}. Either fix the flow against the current UI or delete the flow."
    )


def _api_ok() -> bool:
    try:
        with urllib.request.urlopen(
            os.environ.get("SLO_API_URL", "http://localhost:8000") + "/health", timeout=3
        ):
            return True
    except Exception:
        return False


@pytest.mark.slow
def test_live_home_flow_smoke():
    """Single-flow live smoke — the full sweep is `python -m avion journeys ...`."""
    if os.environ.get("SLO_UX_LIVE") != "1":
        pytest.skip("set SLO_UX_LIVE=1 to run live journeys")
    if not _api_ok():
        pytest.skip("API not reachable")

    import asyncio

    # Fresh app at call time so the SLO_* env contract resolves now, not at
    # module import (module-level _APP above is only for registry gating).
    app = AvionApp(flows_path=_FLOWS_TOML)
    rc = asyncio.run(app.run_flows([get_flow("0-home")], headed=False, strict_errors=False))
    assert rc == 0, "home journey failed"

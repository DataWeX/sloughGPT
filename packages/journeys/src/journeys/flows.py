"""Loader for the UX_FLOWS journey registry — the journeys *are* metadata.

``flows.toml`` beside this module is the single source of truth: every
flow's identity, spec link, traceability (impl/tests/features/owner) and,
for web flows, its steps as declarative data. This module only parses that
file into :class:`Flow` objects and, on ``build()``, hands the step data to
avion's interpreter (``avion.journeys.build_steps``) — avion is the user
journey / usability testing package; this package holds SloughGPT's journey
definitions as data. To add or change a journey, edit ``flows.toml``.

Every flow links to its spec heading in docs/UX_FLOWS.md (``Flow.spec``) —
the registry-integrity tests in tests/test_ux_flows_library.py fail the
build if a spec heading is renamed or a flow loses its link. Web flows keep
the live browser sweep (``FLOWS``, ``build()`` steps); ``MOBILE_FLOWS`` are
in-code journeys (no device) with two evidence layers: jest suites against
mocked transports and, for the API legs, in-process vertical tests in
``tests/test_journeys_vertical.py`` (FastAPI TestClient → real handlers).
``scripts/journey_report.py`` prints the per-journey link + test status.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_FLOWS_TOML = Path(__file__).with_name("flows.toml")


@dataclass
class Flow:
    id: str
    label: str
    url: str
    spec: str
    build: Callable[[], list]
    surface: str = "web"  # "web" | "mobile"
    features: tuple[str, ...] = ()  # UX_FLOWS headings exercised
    impl: tuple[str, ...] = ()  # repo-relative implementation paths
    tests: tuple[str, ...] = ()  # repo-relative asserting test files
    owner: str = ""


def _load_flows() -> list[Flow]:
    """Parse flows.toml into Flow objects (file order = registry order)."""
    data = tomllib.loads(_FLOWS_TOML.read_text(encoding="utf-8"))
    flows: list[Flow] = []
    for raw in data["flows"]:
        step_data: list[dict[str, Any]] = raw.get("steps", [])

        def build(step_data: list[dict[str, Any]] = step_data) -> list:
            # Mobile flows carry no steps and must build without avion
            # importable; web steps interpret through avion's data API.
            if not step_data:
                return []
            from avion.journeys import build_steps

            return build_steps(step_data)

        surface = raw.get("surface", "web")
        if surface not in ("web", "mobile"):
            raise ValueError(f"flows.toml: {raw['id']}: unknown surface {surface!r}")
        flows.append(
            Flow(
                id=raw["id"],
                label=raw["label"],
                url=raw.get("url", ""),
                spec=raw["spec"],
                build=build,
                surface=surface,
                features=tuple(raw.get("features", ())),
                impl=tuple(raw.get("impl", ())),
                tests=tuple(raw.get("tests", ())),
                owner=raw.get("owner", ""),
            )
        )
    return flows


_ALL_FLOWS = _load_flows()
FLOWS: list[Flow] = [f for f in _ALL_FLOWS if f.surface == "web"]
MOBILE_FLOWS: list[Flow] = [f for f in _ALL_FLOWS if f.surface == "mobile"]
ALL_FLOWS: list[Flow] = list(_ALL_FLOWS)

_BY_ID = {f.id: f for f in FLOWS}
_ALL_BY_ID = {f.id: f for f in ALL_FLOWS}


def get_flow(flow_id: str) -> Flow:
    return _BY_ID[flow_id]


def get_any_flow(flow_id: str) -> Flow:
    return _ALL_BY_ID[flow_id]


def list_flows() -> list[Flow]:
    return list(FLOWS)


def list_all_flows() -> list[Flow]:
    return list(ALL_FLOWS)

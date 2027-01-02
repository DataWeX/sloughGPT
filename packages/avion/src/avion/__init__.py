"""Avion — user journey/usability testing package.

Session control (find, click, type, wait, report)::

    async with Avion(base_url="http://localhost:5175") as a:
        await a.goto("/chat")
        await a.click_text("Start Training")
        await a.fill(ElementLocator.css("input[name=q]"), "hello")

Journeys (metadata-defined flows from a flows.toml registry, run live)::

    app = AvionApp(flows_path="flows.toml")
    await app.run_flows()                # web flows -> JSON report

(Formerly voyager → arken; ``Arken``/``ArkenConfig`` remain as aliases.)
"""

from __future__ import annotations

from avion.ai.agent import Agent, AgentConfig, AgentResult
from avion.ai.models import Action, ActionType, validate_action
from avion.core.element import (
    Backend,
    Element,
    ElementFinder,
    ElementLocator,
    ElementNotFoundError,
    PageControls,
)
from avion.core.navigator import NavigationEntry, Navigator
from avion.core.session import Arken, ArkenConfig

# Canonical names (arken shim re-exports these).
Avion = Arken
AvionConfig = ArkenConfig
from avion.challenge import Challenge, detect_challenge
from avion.interact.primitives import (
    BoundingBox,
    Coordinate,
    InteractionChain,
    Keyboard,
    KeyModifier,
    Mouse,
    MouseButton,
)
from avion.sync import SyncRunner, get_default_runner

# Composed app interface for journey/usability testing: AvionApp bundles a
# flows.toml registry + runner config + the live sweep behind one object.
# The journeys engine functions are re-exported for programmatic callers.
from avion.app import AvionApp
from avion.journeys import Flow, RunnerConfig, build_steps, get_flow, load_flows, run_flows

__all__ = [
    "Action",
    "ActionType",
    "Agent",
    "AgentConfig",
    "AgentResult",
    "Arken",
    "ArkenConfig",
    "Avion",
    "AvionApp",
    "AvionConfig",
    "Backend",
    "BoundingBox",
    "Challenge",
    "Coordinate",
    "Element",
    "ElementFinder",
    "ElementLocator",
    "ElementNotFoundError",
    "Flow",
    "InteractionChain",
    "Keyboard",
    "KeyModifier",
    "Mouse",
    "MouseButton",
    "NavigationEntry",
    "Navigator",
    "PageControls",
    "RunnerConfig",
    "SyncRunner",
    "build_steps",
    "get_flow",
    "get_default_runner",
    "load_flows",
    "run_flows",
    "validate_action",
]

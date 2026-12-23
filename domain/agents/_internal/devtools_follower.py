"""
DevTools follower — backward-compatible re-export.

DevTools follower behavior is built into :class:`ComputerUseAgent` by
default (see ``computer_use.py``).  This module exists so existing
``from domain.agents._internal.devtools_follower import DevToolsFollower``
imports keep working.  ``DevToolsFollower`` IS ``ComputerUseAgent`` — there
is no separate browser instance and no separate DevTools log.
"""

from __future__ import annotations

from domain.agents._internal.computer_use import (  # noqa: F401
    ComputerUseAgent,
    DevToolsEntry,
    DevToolsFollower,
    DevToolsReport,
    FillResult,
    FollowerReport,
    NavigationResult,
    ClickResult,
    StepRecord,
    NetworkAnalytics,
    ConsoleAnalytics,
    StepPerformance,
    _PlaywrightBackend,
)

__all__ = [
    "ComputerUseAgent",
    "DevToolsFollower",
    "DevToolsEntry",
    "DevToolsReport",
    "FillResult",
    "FollowerReport",
    "NavigationResult",
    "ClickResult",
    "StepRecord",
    "NetworkAnalytics",
    "ConsoleAnalytics",
    "StepPerformance",
    "_PlaywrightBackend",
]

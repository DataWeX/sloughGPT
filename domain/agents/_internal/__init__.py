"""Agentic Infrastructure - Safe internal tool system.

Canonical implementation lives in :mod:`domain.agents._internal.agents`; this
package re-exports it so ``from domain.agents._internal import X`` and
``from domain.agents._internal.agents import X`` yield the exact same objects.
The lazy multi-agent imports are handled by ``agents.py.__getattr__``.
"""

from __future__ import annotations

from domain.agents._internal.agents import (  # noqa: F401
    Agent,
    AgentConfig,
    SecurityBoundary,
    SecurityConfig,
    ToolCapability,
    ToolDefinition,
    ToolExecutionContext,
    ToolRunner,
    get_agent,
    get_runner,
)

from domain.agents._internal.tools import (  # noqa: F401
    AgentToolset,
    Tool,
    ToolEngine,
    ToolEvent,
    ToolFactory,
    ToolInstance,
    ToolMetrics,
    ToolModel,
    ToolParam,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ToolType,
    ToolVersion,
    ToolVersionRegistry,
    get_tool_registry,
)

from domain.agents._internal.tool_framework import (  # noqa: F401
    ToolFramework,
    get_framework,
)

__all__ = [
    "Agent",
    "AgentConfig",
    "ToolRunner",
    "ToolCapability",
    "ToolDefinition",
    "ToolExecutionContext",
    "Tool",
    "ToolType",
    "ToolParam",
    "ToolSpec",
    "ToolResult",
    "ToolEvent",
    "ToolRegistry",
    "ToolModel",
    "ToolInstance",
    "ToolFactory",
    "AgentToolset",
    "ToolEngine",
    "ToolMetrics",
    "ToolVersion",
    "ToolVersionRegistry",
    "get_tool_registry",
    "init_tools",
    "ToolFramework",
    "get_framework",
    "SecurityConfig",
    "SecurityBoundary",
    "get_agent",
    "get_runner",
    "MultiAgentOrchestrator",  # noqa: F822
    "SpecializedAgent",  # noqa: F822
    "AgentTask",  # noqa: F822
    "TaskStatus",  # noqa: F822
    "get_orchestrator",  # noqa: F822
    "reset_orchestrator",  # noqa: F822
]


def init_tools() -> "ToolRegistry":
    """Initialize the tool system. Returns the registry."""
    from domain.agents._internal.tools import get_tool_registry

    return get_tool_registry()


def __getattr__(name: str):
    return getattr(__import__("domain.agents._internal.agents", fromlist=[name]), name)

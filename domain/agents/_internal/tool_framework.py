"""Tool framework — high-level API for building agentic tool systems."""

from __future__ import annotations

from typing import Any

from domain.agents._internal.tools import (
    AgentToolset,
    Tool,
    ToolEngine,
    ToolFactory,
    ToolRegistry,
    ToolType,
    get_tool_registry,
    init_tools,
)


class ToolFramework:
    """High-level framework wrapping the tool system.

    Provides a single entry point for creating agents, registering tools,
    and executing tool calls with full observability.
    """

    def __init__(self, registry: ToolRegistry | None = None):
        self.registry = registry or init_tools()
        self.factory = ToolFactory(self.registry)
        self.engine = ToolEngine(self.registry)

    def register(self, tool: Tool) -> None:
        """Register a new tool."""
        self.registry.register(tool.specify())

    def get(self, name: str) -> Tool | None:
        """Get a tool instance by name."""
        return self.factory.create(name)

    def toolset(self, names: list[str] | None = None, config: dict[str, Any] | None = None) -> AgentToolset:
        """Build a toolset for an agent."""
        if names:
            instances = self.factory.create_for_agent(names, config)
        else:
            instances = self.factory.create_all(config)
        return AgentToolset(instances)

    async def execute(self, name: str, args: dict[str, Any] | None = None, **kw: Any) -> Any:
        """Execute a tool through the engine."""
        return await self.engine.execute(name, args, **kw)

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self.registry.tools.keys())

    def stats(self) -> dict[str, Any]:
        """Return engine and registry statistics."""
        return {
            "tools": len(self.registry.tools),
            "engine": self.engine.stats(),
        }

    def by_type(self, tool_type: ToolType) -> list[str]:
        """List tool names filtered by type."""
        result = []
        for name, spec in self.registry.tools.items():
            # Find the tool class to check its type
            for cls in _ALL_TOOL_CLASSES:
                if cls.name == name and cls.tool_type == tool_type:
                    result.append(name)
        return result


# Lazy import to avoid circular
_ALL_TOOL_CLASSES = []


def _load_tool_classes():
    global _ALL_TOOL_CLASSES
    if _ALL_TOOL_CLASSES:
        return
    from domain.agents._internal.tools import (
        CalculatorTool,
        CurrentTimeTool,
        WebSearchTool,
        RunCodeTool,
        FileReadTool,
        KnowledgeRetrievalTool,
        MemoryTool,
        ImageAnalysisTool,
        DataAnalysisTool,
        ImageGenTool,
        FileQATool,
        WorkspaceScaffoldTool,
        WorkspaceWriteTool,
    )

    _ALL_TOOL_CLASSES = [
        CalculatorTool,
        CurrentTimeTool,
        WebSearchTool,
        RunCodeTool,
        FileReadTool,
        KnowledgeRetrievalTool,
        MemoryTool,
        ImageAnalysisTool,
        DataAnalysisTool,
        ImageGenTool,
        FileQATool,
        WorkspaceScaffoldTool,
        WorkspaceWriteTool,
    ]


_load_tool_classes()


# Singleton
_framework: ToolFramework | None = None


def get_framework() -> ToolFramework:
    global _framework
    if _framework is None:
        _framework = ToolFramework()
    return _framework
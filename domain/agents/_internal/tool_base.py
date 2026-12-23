"""Base Tool class — standardized OOP interface for all tools."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("slo.tools")


@dataclass(frozen=True)
class ToolContext:
    """Shared execution context passed to every tool."""

    registry: Any = None
    workspace_root: str = "."


class Tool(ABC):
    """Base class for all tools. Standardizes execute, validation, and logging."""

    name: str
    description: str
    requires_approval: bool = False
    idempotent: bool = False
    version: str = "1"
    auth_scope: str = "public"

    @abstractmethod
    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the tool with keyword arguments. Must return a dict."""
        ...

    async def run(self, **kwargs: Any) -> dict[str, Any]:
        """Wrapper around execute with logging and error handling."""
        logger.debug("tool=%s args=%s", self.name, kwargs)
        try:
            result = await self.execute(**kwargs)
            logger.debug("tool=%s result=%s", self.name, result)
            return result
        except Exception as exc:
            logger.exception("tool=%s failed", self.name)
            return {"output": "", "error": str(exc)}

    def to_spec(self) -> Any:
        """Convert to ToolSpec for registry registration. Override in subclass."""
        from domain.agents._internal.tools import ToolSpec

        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=[],
            execute=self.run,
            requires_approval=self.requires_approval,
            idempotent=self.idempotent,
            version=self.version,
            auth_scope=self.auth_scope,
        )

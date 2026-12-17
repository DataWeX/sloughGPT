"""
Typed intent specifications for the core (utility backend) path.

Hardcoded intents with types — extensible by registering new IntentSpecs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class IntentParam:
    name: str
    type: str  # "string" | "number" | "boolean" | "array" | "object"
    required: bool = False
    description: str = ""
    default: Any = None


@dataclass
class IntentSpec:
    name: str
    description: str
    tools: list[str]  # ordered tool names; first match wins
    params: list[IntentParam] = field(default_factory=list)

    def matches(self, request: str) -> bool:
        return self.name.lower() in request.lower()

    def extract_args(self, request: str) -> dict[str, Any]:
        args: dict[str, Any] = {}
        json_match = re.search(r"\{[^}]+\}", request)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, dict):
                    args = dict(parsed)
            except Exception:
                pass
        for param in self.params:
            if param.name not in args and param.default is not None:
                args[param.name] = param.default
        return args


class IntentRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, IntentSpec] = {}

    def register(self, spec: IntentSpec) -> None:
        self._specs[spec.name] = spec

    def match(self, request: str) -> IntentSpec | None:
        request_lower = request.lower()
        for spec in sorted(self._specs.values(), key=lambda s: -len(s.name)):
            if spec.matches(request_lower):
                return spec
        return None

    def list(self) -> list[IntentSpec]:
        return list(self._specs.values())


# ── Hardcoded intents (extensible via registry.register) ──────────────────

_default_registry = IntentRegistry()

_default_registry.register(
    IntentSpec(
        name="health",
        description="Run system health check",
        tools=["operate.health"],
        params=[IntentParam("include_gpu", "boolean", required=False, default=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="services",
        description="Check service status",
        tools=["operate.services"],
        params=[],
    )
)
_default_registry.register(
    IntentSpec(
        name="test",
        description="Run tests",
        tools=["compute.test"],
        params=[
            IntentParam("paths", "array", required=False, default=[]),
            IntentParam("fast_only", "boolean", required=False, default=True),
        ],
    )
)
_default_registry.register(
    IntentSpec(
        name="deploy",
        description="Deploy a service",
        tools=["operate.deploy"],
        params=[
            IntentParam("service", "string", required=True),
            IntentParam("image", "string", required=False, default=""),
            IntentParam("method", "string", required=False, default="docker"),
        ],
    )
)
_default_registry.register(
    IntentSpec(
        name="diagnose",
        description="Analyze a failure",
        tools=["operate.diagnose"],
        params=[IntentParam("error_text", "string", required=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="search",
        description="Search the codebase",
        tools=["model.search"],
        params=[IntentParam("query", "string", required=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="recall",
        description="Retrieve from memory",
        tools=["model.recall"],
        params=[IntentParam("query", "string", required=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="qa",
        description="File Q&A",
        tools=["model.qa"],
        params=[IntentParam("query", "string", required=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="context",
        description="Get codebase context",
        tools=["model.context"],
        params=[IntentParam("query", "string", required=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="scaffold",
        description="Scaffold workspace",
        tools=["compute.scaffold"],
        params=[
            IntentParam("name", "string", required=True),
            IntentParam("template", "string", required=True),
        ],
    )
)
_default_registry.register(
    IntentSpec(
        name="write",
        description="Write files",
        tools=["compute.write"],
        params=[
            IntentParam("project", "string", required=True),
            IntentParam("path", "string", required=True),
            IntentParam("content", "string", required=True),
        ],
    )
)
_default_registry.register(
    IntentSpec(
        name="lint",
        description="Run linting",
        tools=["compute.lint"],
        params=[
            IntentParam("paths", "array", required=False, default=[]),
            IntentParam("fix", "boolean", required=False, default=False),
        ],
    )
)
_default_registry.register(
    IntentSpec(
        name="run",
        description="Run a command",
        tools=["compute.run"],
        params=[IntentParam("command", "string", required=True)],
    )
)
_default_registry.register(
    IntentSpec(
        name="routines",
        description="List routines",
        tools=["compute.routines"],
        params=[],
    )
)

__all__ = ["IntentParam", "IntentSpec", "IntentRegistry", "default_registry"]

default_registry = _default_registry

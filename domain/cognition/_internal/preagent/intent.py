"""Intent descriptor — what a module wants.

A module declares its contract in one place. Preagent reads these
descriptors to evaluate actual behavior against declared intent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Intent:
    """Declared contract for a domain module.

    Attributes:
        domain: Owning domain (e.g. "agents", "training").
        module: Module path (e.g. "domain.agents._internal.tools").
        purpose: Human-readable statement of what the module wants to do.
        input_schema: JSON Schema for expected inputs.
        output_schema: JSON Schema for expected outputs.
        expected_behavior: Structured description of correct behavior.
        owning_tests: Test paths that verify this module.
        version: Descriptor version; changes re-evaluate permissions.
    """

    domain: str
    module: str
    purpose: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    expected_behavior: str
    owning_tests: list[str] = field(default_factory=list)
    version: str = "1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "module": self.module,
            "purpose": self.purpose,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "expected_behavior": self.expected_behavior,
            "owning_tests": self.owning_tests,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Intent":
        return cls(
            domain=data["domain"],
            module=data["module"],
            purpose=data["purpose"],
            input_schema=data.get("input_schema", {}),
            output_schema=data.get("output_schema", {}),
            expected_behavior=data.get("expected_behavior", ""),
            owning_tests=data.get("owning_tests", []),
            version=data.get("version", "1"),
        )

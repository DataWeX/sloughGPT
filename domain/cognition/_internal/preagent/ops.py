"""OpSpec + permission registry — centralized authorization for Preagent ops.

Every op carries auth_scope, requires_approval, idempotent, version.
Enforcement happens in registry.execute before any handler runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class OpType(str, Enum):
    OBSERVE = "observe"
    EVALUATE = "evaluate"
    SUGGEST = "suggest"
    APPLY = "apply"
    TRAIN = "train"
    ROLLBACK = "rollback"
    HEALTH = "health"
    CATER = "cater"


@dataclass(frozen=True)
class OpSpec:
    """Declared operation contract."""

    op_type: OpType
    auth_scope: str
    requires_approval: bool = False
    idempotent: bool = True
    version: str = "1"
    handler: Callable[..., Any] | None = None  # set at registration


class PermissionDenied(Exception):
    """Raised when a principal lacks scope for an op."""


class ApprovalRequired(Exception):
    """Raised when an op needs human escalation."""


class OpRegistry:
    """Central registry for Preagent ops.

    Preagent holds only read/evaluate/suggest/gate scopes by default.
    apply/train/rollback require human escalation.
    """

    DEFAULT_PRINCIPAL = "preagent_daemon"
    DAEMON_SCOPES = {"self_loop:read", "self_loop:evaluate", "self_loop:suggest", "self_loop:gate"}

    def __init__(self) -> None:
        self._ops: dict[str, OpSpec] = {}
        self._principal_scopes: dict[str, set[str]] = {
            self.DEFAULT_PRINCIPAL: set(self.DAEMON_SCOPES),
        }

    def register(self, name: str, spec: OpSpec) -> None:
        self._ops[name] = spec

    def grant_scope(self, principal: str, scope: str) -> None:
        self._principal_scopes.setdefault(principal, set()).add(scope)

    def revoke_scope(self, principal: str, scope: str) -> None:
        scopes = self._principal_scopes.get(principal, set())
        scopes.discard(scope)

    def has_scope(self, principal: str, scope: str) -> bool:
        return scope in self._principal_scopes.get(principal, set())

    def execute(
        self,
        name: str,
        principal: str = DEFAULT_PRINCIPAL,
        **kwargs: Any,
    ) -> Any:
        """Execute an op after permission check.

        Checks auth_scope against principal, then requires_approval escalation.
        """
        spec = self._ops.get(name)
        if spec is None:
            raise KeyError(f"unknown op: {name}")

        # Auth scope check
        if not self.has_scope(principal, spec.auth_scope):
            raise PermissionDenied(
                f"principal {principal} lacks scope {spec.auth_scope} for op {name}"
            )

        # Approval escalation for write ops
        if spec.requires_approval and principal == self.DEFAULT_PRINCIPAL:
            raise ApprovalRequired(
                f"op {name} requires human approval; daemon cannot self-apply"
            )

        if spec.handler is None:
            raise RuntimeError(f"op {name} has no handler registered")

        return spec.handler(**kwargs)


registry = OpRegistry()

# Default op specs
registry.register("observe", OpSpec(
    op_type=OpType.OBSERVE,
    auth_scope="self_loop:read",
    requires_approval=False,
    idempotent=True,
))
registry.register("evaluate", OpSpec(
    op_type=OpType.EVALUATE,
    auth_scope="self_loop:evaluate",
    requires_approval=False,
    idempotent=True,
))
registry.register("suggest", OpSpec(
    op_type=OpType.SUGGEST,
    auth_scope="self_loop:suggest",
    requires_approval=False,
    idempotent=True,
))
registry.register("apply", OpSpec(
    op_type=OpType.APPLY,
    auth_scope="self_loop:write",
    requires_approval=True,
    idempotent=False,
))
registry.register("train", OpSpec(
    op_type=OpType.TRAIN,
    auth_scope="self_loop:train",
    requires_approval=True,
    idempotent=False,
))
registry.register("rollback", OpSpec(
    op_type=OpType.ROLLBACK,
    auth_scope="self_loop:write",
    requires_approval=True,
    idempotent=False,
))
registry.register("health", OpSpec(
    op_type=OpType.HEALTH,
    auth_scope="self_loop:read",
    requires_approval=False,
    idempotent=True,
))
registry.register("cater", OpSpec(
    op_type=OpType.CATER,
    auth_scope="self_loop:suggest",
    requires_approval=False,
    idempotent=True,
))

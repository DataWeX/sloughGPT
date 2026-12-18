"""OpSpec + permission registry — centralized authorization for Preagent ops.

Every op carries auth_scope, requires_approval, idempotent, version.
Enforcement happens in registry.execute before any handler runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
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


@dataclass(frozen=True)
class PendingOp:
    """An op awaiting human approval."""

    op_id: str
    op_type: str  # apply | train | rollback
    module: str  # domain module the op targets
    diff: str  # proposed patch (unified diff text)
    rationale: str
    created_at: str
    approved: bool = False
    approved_by: str | None = None
    approved_at: str | None = None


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
        self._pending_ops: dict[str, PendingOp] = {}

    def register(self, name: str, spec: OpSpec) -> None:
        self._ops[name] = spec

    def grant_scope(self, principal: str, scope: str) -> None:
        self._principal_scopes.setdefault(principal, set()).add(scope)

    def revoke_scope(self, principal: str, scope: str) -> None:
        scopes = self._principal_scopes.get(principal, set())
        scopes.discard(scope)

    def has_scope(self, principal: str, scope: str) -> bool:
        return scope in self._principal_scopes.get(principal, set())

    def register_pending(
        self,
        op_id: str,
        op_type: str,
        module: str,
        diff: str,
        rationale: str,
    ) -> None:
        """Record an op as pending human approval."""
        self._pending_ops[op_id] = PendingOp(
            op_id=op_id,
            op_type=op_type,
            module=module,
            diff=diff,
            rationale=rationale,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def approve(self, op_id: str, principal: str) -> bool:
        """Mark a pending op as approved by a human principal."""
        op = self._pending_ops.get(op_id)
        if op is None:
            return False
        if op.approved:
            return True
        # Create a mutated copy with approval info (dataclass is frozen)
        self._pending_ops[op_id] = PendingOp(
            op_id=op.op_id,
            op_type=op.op_type,
            module=op.module,
            diff=op.diff,
            rationale=op.rationale,
            created_at=op.created_at,
            approved=True,
            approved_by=principal,
            approved_at=datetime.now(timezone.utc).isoformat(),
        )
        return True

    def list_pending(self) -> list[PendingOp]:
        """Return all pending ops, unapproved first."""
        return sorted(self._pending_ops.values(), key=lambda o: (not o.approved, o.created_at))

    def is_approved(self, op_id: str) -> bool:
        """Check whether a pending op has been approved."""
        op = self._pending_ops.get(op_id)
        return op is not None and op.approved

    def execute(
        self,
        name: str,
        principal: str = DEFAULT_PRINCIPAL,
        op_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute an op after permission check.

        Checks auth_scope against principal, then requires_approval escalation.
        For ops requiring approval, the op_id must have been approved by a
        human principal before execution proceeds.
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
        if spec.requires_approval:
            if principal == self.DEFAULT_PRINCIPAL:
                raise ApprovalRequired(
                    f"op {name} requires human approval; daemon cannot self-apply"
                )
            if op_id is None or not self.is_approved(op_id):
                raise ApprovalRequired(
                    f"op {name} (op_id={op_id}) requires human approval before execution"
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

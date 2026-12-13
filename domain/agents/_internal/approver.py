"""Approval policy — the one seam every approval-requiring tool call crosses.

``ToolRegistry.execute`` is fail-closed: a spec with ``requires_approval=True``
(``web_search``, ``run_code``) is refused unless the caller passes an
``approve`` callable declaring approval was obtained upstream. ``AgentLoop``
already prompts through its injected ``approve`` (``loop._run_call``); the
multi-agent orchestrator called ``execute`` bare, so those tools were silently
refused there. This module is the policy factory that closes that gap for
every caller (REPL interactive, headless routines auto, API server-side):

- ``interactive`` — auto-allow the read-only set, prompt the human (injected
  ``prompt`` callable; the domain core stays I/O-free) for everything else.
- ``auto`` — allow exactly ``auto_tools`` (default: the read-only set), deny
  the rest. ``auto_all=True`` approves every approval-requiring tool (the
  shell's ``agent --auto`` semantics, named explicitly at the call site).
- ``deny`` — refuse everything (the fail-closed default).

Every decision is audit-logged at INFO (tool name + arg keys only — never arg
values, which may carry code or queries).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Literal

from domain.agents._internal.loop import ApproveFn
from domain.agents._internal.protocol import ToolCall

logger = logging.getLogger("slo.agents.approver")

ApprovalMode = Literal["interactive", "auto", "deny"]

#: Tools safe to auto-approve by default: read-only, no side effects.
#: ``run_code`` is deliberately absent — execution is never default-auto.
READ_ONLY_AUTO_TOOLS: frozenset[str] = frozenset({"web_search"})


def make_approver(
    mode: ApprovalMode = "deny",
    *,
    auto_tools: Iterable[str] | None = None,
    auto_all: bool = False,
    prompt: Callable[[ToolCall], bool] | None = None,
) -> ApproveFn:
    """Build the ``ApproveFn`` a loop/orchestrator consults before executing.

    ``auto_tools=None`` selects :data:`READ_ONLY_AUTO_TOOLS`; pass an explicit
    (possibly empty) iterable to override. In ``interactive`` mode the
    auto-allow set short-circuits the prompt (the shell loop's safe-tools
    rule); a missing ``prompt`` in interactive mode fails closed.
    """
    allowed = READ_ONLY_AUTO_TOOLS if auto_tools is None else frozenset(auto_tools)

    def _decide(call: ToolCall) -> bool:
        if mode == "auto" and (auto_all or call.name in allowed):
            granted = True
        elif mode == "interactive" and call.name in allowed:
            granted = True
        elif mode == "interactive" and prompt is not None:
            granted = bool(prompt(call))
        else:
            granted = False
        logger.info(
            "approval %s for tool %s (mode=%s, args=%s)",
            "granted" if granted else "denied",
            call.name,
            mode,
            sorted(call.args),
        )
        return granted

    return _decide

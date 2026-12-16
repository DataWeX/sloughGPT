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
- ``make_pending_approver`` — the async bridge for one-way streams (SSE):
  auto-allow the read-only set instantly, park every other decision in a
  :class:`PendingApprovals` future the transport resolves from a separate
  request (web Approve/Deny buttons). Timeout denies — fail-closed.

Every decision is audit-logged at INFO (tool name + arg keys only — never arg
values, which may carry code or queries).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from typing import Literal

from domain.agents._internal.loop import ApproveFn
from domain.agents._internal.protocol import ToolCall
from domain.agents._internal.tools import ToolRegistry

logger = logging.getLogger("slo.agents.approver")

ApprovalMode = Literal["interactive", "auto", "deny"]

#: Tools safe to auto-approve by default: approval-gated tools the
#: registry itself classes read-only (today: ``web_search``). Derived
#: from the specs — never a hand-kept list that can drift from the
#: registry it describes. ``run_code``/workspace writes are absent by
#: construction: execution and writes are never default-auto.
READ_ONLY_AUTO_TOOLS: frozenset[str] = ToolRegistry().gated_read_tools()

#: The toolset a coding (software-engineering) agent works with: read a
#: file, look things up, scaffold/write project files, run code to
#: verify. Reads flow; writes and execution stay approval-gated unless
#: a caller widens auto-approval explicitly via ``auto_tools``.
CODING_TOOLS: frozenset[str] = frozenset(
    {"file_read", "web_search", "workspace_scaffold", "workspace_write", "run_code"}
)

#: Auto-allow subset of the coding profile under the default policy
#: (the coding profile's gated reads — ``file_read`` is ungated, so it
#: never reaches an approver at all).
CODING_AUTO_TOOLS: frozenset[str] = CODING_TOOLS & READ_ONLY_AUTO_TOOLS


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


class PendingApprovals:
    """One in-flight approval decision per run, resolved from elsewhere.

    The agent loop executes calls sequentially within a run, so at most one
    decision is ever parked per ``run_id`` — resolution needs no frame id,
    just the run. A second :meth:`wait` for the same run cancels the first
    (defensive; sequential execution makes it unreachable in the loop).
    :meth:`wait` fails closed: timeout or cancellation → ``False``.
    """

    def __init__(self) -> None:
        self._pending: dict[str, asyncio.Future[bool]] = {}

    async def wait(self, run_id: str, timeout_s: float) -> bool:
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        prior = self._pending.get(run_id)
        if prior is not None and not prior.done():
            prior.cancel()
        self._pending[run_id] = fut
        try:
            return bool(await asyncio.wait_for(asyncio.shield(fut), timeout_s))
        except TimeoutError:
            logger.info("approval timed out for run %s (fail-closed deny)", run_id)
            return False
        finally:
            if self._pending.get(run_id) is fut:
                del self._pending[run_id]

    def resolve(self, run_id: str, approved: bool) -> bool:
        """Settle the pending decision for ``run_id``; False if none pending."""
        fut = self._pending.get(run_id)
        if fut is None or fut.done():
            return False
        fut.set_result(bool(approved))
        return True

    def is_pending(self, run_id: str) -> bool:
        fut = self._pending.get(run_id)
        return fut is not None and not fut.done()


def make_pending_approver(
    pending: PendingApprovals,
    run_id: str,
    *,
    timeout_s: float = 120.0,
    auto_tools: Iterable[str] | None = None,
    serialize: bool = False,
) -> ApproveFn:
    """Async approver for one-way streams: read-only set grants instantly,
    everything else parks in ``pending`` until the transport resolves it
    (``pending.resolve(run_id, ...)``) or ``timeout_s`` denies it.

    ``serialize=True`` (the multi-agent orchestrator, whose level tasks call
    tools concurrently): an ``asyncio.Lock`` admits one parked decision at a
    time, so concurrent calls queue for the human's decision instead of
    cancelling each other's ``run_id`` future — one Approval at a time is
    also the only thing a resolve-by-run transport can decide unambiguously.
    """
    allowed = READ_ONLY_AUTO_TOOLS if auto_tools is None else frozenset(auto_tools)
    lock = asyncio.Lock() if serialize else None

    async def _decide(call: ToolCall) -> bool:
        if call.name in allowed:
            granted = True
        elif lock is not None:
            async with lock:
                granted = await pending.wait(run_id, timeout_s)
        else:
            granted = await pending.wait(run_id, timeout_s)
        logger.info(
            "approval %s for tool %s (mode=%s, args=%s)",
            "granted" if granted else "denied",
            call.name,
            "pending",
            sorted(call.args),
        )
        return granted

    return _decide

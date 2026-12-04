"""Tiny CLI output helper for devtools.

devtools is generic repo tooling — worktree lifecycle, launcher tree, gates.
It is deliberately standalone (``dependencies = []``), so it does not reach
into the product's ``domain.logging`` for its own rendering. This module is
the whole logger: plain-print methods for the surface devtools uses, nothing
more. Errors go to stderr so they survive ``| head``-style redirection; the
rest is ordinary stdout.

Methods mirror what the command modules call:
``error`` ``info`` ``header`` ``success`` ``warning`` ``status``.
"""

from __future__ import annotations

import sys

__all__ = ["log"]

# Prefixed strings, plain text — no ANSI, no timestamps, no lock. A devtool is
# for getting an answer on a terminal or in a pipe; that is all it needs.
_OK = "\u2713"  # ✓
_WARN = "!"


class _Log:
    def error(self, msg: str) -> None:
        print(msg, file=sys.stderr)

    def info(self, msg: str) -> None:
        print(msg)

    def warning(self, msg: str) -> None:
        print(f"{_WARN} {msg}")

    def success(self, msg: str) -> None:
        print(f"{_OK} {msg}")

    def header(self, title: str, char: str = "-") -> None:
        print(f"\n  {title}")
        print(f"  {char * 40}")

    def status(self, label: str, value: str, status: str = "ok") -> None:
        icon = _OK if status == "ok" else _WARN
        print(f"  {icon} {label}: {value}")


log = _Log()

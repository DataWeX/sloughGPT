"""devtools — developer-environment tooling, kept out of the product codebase.

The product is the core stack, the MLOps/AI-ML backend, the app surface, state
and engines. Worktree lifecycle and derived-state sharing are *development*
concerns: they answer "which checkout am I running", "who owns this tree" and
"may it be reaped". None of that is a capability the shipped app offers, so
none of it belongs in ``apps/`` — this package is where it lives instead.

Modules
-------
``tree``
    Which tree is running, is it stale, is it rolled back.
``worktree``
    Lane lifecycle: create for a card, classify, reap when the card closes.
``derived``
    Share ``node_modules`` and content-addressed caches; never copy them.
``policy``
    The declarations those modules obey, read from ``devtools.toml``.
``commands``
    Presentation for the ``devtools wt`` command (the CLI only wires click).

Dependency direction: devtools may know about the product (it logs through
``domain.logging`` and reports on checkouts); the product must never depend on
devtools — ``domain/`` may not import it, and only the CLI wires commands to it
(``devtools wt`` disappears from a wheel install, where this package is
absent). ``tests/test_devtools_boundary.py`` holds both halves of that line.
"""

from __future__ import annotations

__all__ = ["cli", "commands", "derived", "policy", "tree", "worktree"]

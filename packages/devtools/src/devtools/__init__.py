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
    Presentation for the ``sloughgpt wt`` command (the CLI only wires click).

Dependency direction: devtools may know about the product; the product must
never import devtools. ``apps/`` keeps click wrappers and nothing else.
"""

from __future__ import annotations

__all__ = ["commands", "derived", "policy", "tree", "worktree"]

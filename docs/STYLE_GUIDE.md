# SloughGPT Code Style Guide (Python)

PEP 8 baseline, with the repo's enforced deviations and agent-facing rules. Read before writing or editing Python code.

## Contents

- [0. How to use this guide](#0-how-to-use-this-guide)
- [1. Sources of truth](#1-sources-of-truth)
- [2. Naming](#2-naming)
- [3. Formatting & imports](#3-formatting--imports)
- [4. Types](#4-types)
- [5. Docstrings](#5-docstrings)
- [6. Errors](#6-errors)
- [7. Files & structure](#7-files--structure)
- [8. Agent checklist before pushing](#8-agent-checklist-before-pushing)
- [9. Quick commands](#9-quick-commands)
- [10. Related docs](#10-related-docs)

---

## 0. How to use this guide

This is the **how-to-write-it** half of the contract. It covers names, formatting, imports, types, docstrings, errors, files, and the pre-push checklist for Python in `domain/`, `apps/`, `packages/`, and `scripts/`.

Process rules (branches, commits, PRs, test selection, benchmarks, secrets, surfaces) live in `AGENTS.md` (root) — this guide does not repeat them. Type-error patterns and anti-pattern fixes live in `docs/OPENCODE_SKILLS.md`. Architecture/API-minimality rules live in `docs/PYTHON_FIRST.md` and `docs/DEVELOPER_GUIDE.md`.

When this guide and an existing file disagree, match the file you are editing; file an issue/card to align the guide afterward. Never modernize an unrelated file just to satisfy this guide.

---

## 1. Sources of truth

| Layer | Role |
|-------|------|
| **PEP 8** | Baseline style: names, indentation, whitespace, blank lines, imports. |
| **PEP 257** | Docstring conventions (module/class/function docstrings). |
| **Google style** | Docstring detail where PEP 257 is silent (`Args:`/`Returns:`/`Raises:` sections, one-line summaries). |
| **`pyproject.toml` [tool.ruff]** | Enforced linter config: `select = E, F, W, I, N, UP, B, C4`, `line-length = 100`. |
| **`tests/test_code_hygiene.py`** | Gates ruff does not catch: lazy logging, no bare `except:`, no `TODO`/`FIXME`/`HACK`/`XXX` markers, no `print()` in domain library code, mandatory `from __future__ import annotations` in `domain/`. |
| **`docs/PYTHON_FIRST.md`** | Architecture: minimal public API, implementation in `_internal`, public API from `__init__.py`. |

PEP 8's overriding principle — *"Names that are visible to the user as public parts of the API should follow conventions that reflect usage rather than implementation"* — is the naming rule for this repo: **name by role, not by implementation detail.**

Repo deviations from PEP 8 (intentional, documented):

- Line length: **100** (black/ruff config), not PEP 8's 79. `E501` is ignored in ruff; the formatter still wraps code at 100 columns.
- Naming rules N801–N818 are **not linted** (all ignored in `pyproject.toml`) — this guide + review enforces them.

---

## 2. Naming

| Kind | Convention | Example |
|------|-----------|---------|
| Modules / packages | `snake_case`, short, lowercase | `slonet.py`, `slo_format.py`, `mapped.py`, `_internal` |
| Classes | `CapWords` | `SloNet`, `StateCapture`, `AppError` |
| Exception classes | `CapWords` + `Error` suffix | `AppError`, `PromptTooLongError` |
| Functions / methods / variables | `snake_case` | `capture`, `_rebuild_from_state_dict`, `net.metadata` |
| Module-level constants | `UPPER_CASE_WITH_UNDERSCORES` | `ERROR_REGISTRY`, `MAX_SEQ_LEN` |
| Private / internal | single leading `_` | `_step`, `_internal`, `_from_sou` |
| Dunder names | reserved for Python | `__init__`, `__all__`, `__name__` |
| Loop / index counters | single letter only | `i`, `j`, `n` (nothing else single-letter) |

Rules specific to this repo:

1. **Name by role.** A field carrying topology + soul identity + training state is one name for three roles — a design smell. Split by role (topology → `config`, matching `PreTrainedConfig`; identity → existing constructor attributes; training state → explicit training-state attributes). `metadata` as a generic bag is the anti-pattern, not the name.
2. **No synonym stacks.** One concept, one name ("why have a thread and then a yarn").
3. **Serialization keys are contracts.** Renaming an in-memory attribute is safe; renaming the on-disk key (`.soul`/checkpoint `"metadata"`) breaks old files. Keep serialized keys stable unless you do an expand-contract migration with a legacy-read fallback.
4. **Don't shadow builtins** (`id`, `type`, `list`, `dict`, `str`, `json`). Add a trailing underscore if unavoidable (`id_`), never rename the builtin.
5. **Predicates read as questions:** `is_ready`, `has_state`, `should_resume`.
6. **Collections are plural or named for contents** (`experience_pairs`, `checkpoint_paths`); a single object keeps a singular name (`net`, `model`, `state`).
7. **Update references when you change code.** If you rename, remove, or re-type an attribute, method, or parameter, every caller and test that touches it must be updated in the same change. A half-updated tree (old attribute still imported, new attribute never written) is rubbish — green CI requires every reference to point at the same contract.

Example of the role split (guidance only — not a change to `SloNet` without a separate decision):

```python
# Smell: one bag, three roles
net.metadata = {"config": {...}, "lstm_dropout": 0.1, "_step": 5}

# Role-separated (preferred)
net.config = {...}           # reconstruction descriptor
net.lstm_dropout = 0.1       # training state, explicit attribute
net._step = 5                # training progress, private attribute
```

---

## 3. Formatting & imports

**Formatter:** `ruff format` (black-compatible, line-length 100). The `[tool.black]` block in `pyproject.toml` is legacy — CI runs `ruff format --check`, not black. Don't run both on the same files.

Formatting basics:

- 4-space indentation, no tabs.
- Two blank lines between top-level definitions; one between methods.
- Trailing comma on multi-line calls/collections (the formatter re-adds them).
- No semicolons, one statement per line.
- Trailing whitespace removed; files end with a newline.
- Aim ≤100 columns for code; comments/strings may exceed but stay readable.

Imports:

1. **Order:** standard library → third-party → first-party (`domain`, `apps`, `packages`, `scripts`). One import per line, no wildcard imports (`from x import *`) except `__init__.py` re-exports.
2. **Absolute imports within a package** (SPEC.md convention): `from domain.training import SloughGPTTrainer`. Relative imports only inside the same package: `from .models import SloughGPTModel`.
3. **`from __future__ import annotations`** is the first import after the module docstring in **every `domain/` file** (enforced by `test_code_hygiene.py`). Outside `domain/` it is recommended but not gated.
4. **`__all__`** is required in every `__init__.py` (SPEC.md); public API is exported from package `__init__`, never reached through `_internal/` from outside the package (PYTHON_FIRST.md).
5. Break import cycles with `TYPE_CHECKING` guards (see `domain/training/_internal/train_pipeline.py`).
6. Match ruff isort config: `domain` is known-first-party; `datasets` is known-third-party (a gitignored local `datasets/` directory fools probe-based classification — don't hand-sort imports contrary to the config).

Example import block (from `train_pipeline.py`):

```python
from __future__ import annotations

import functools
import json
import logging
import math
import os
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
```

---

## 4. Types

Python typing is **static, optional, and gradual**. The runtime ignores annotations entirely — they are `__annotations__` metadata consumed by type checkers (`mypy`, `pyright`), not enforced at runtime. You never `isinstance`-guard every argument based on its annotation; annotations document the contract, the checker verifies it statically.

### 4.1 Builtin generics over `typing` generics (3.9+)

Prefer builtin generics in annotations: `list[str]`, `dict[str, Any]`, `tuple[int, ...]`. `typing.Dict`/`typing.List` still appear in legacy 3.8-era modules — match the file you're editing; don't churn unrelated files just to modernize.

```python
# Good
def load_pairs(path: str) -> list[tuple[str, str]]:
    ...

# Legacy style — match the file, don't churn
def load_pairs(path: str) -> List[Tuple[str, str]]:
    ...
```

### 4.2 `from __future__ import annotations` (PEP 563)

Mandatory first import after the module docstring in every `domain/` file (enforced by `tests/test_code_hygiene.py`). It makes all annotations strings (lazy evaluation), which:
- enables forward references (`def next(self) -> "Node"` inside `class Node`);
- lets `X | None` annotations parse on 3.9+ (PEP 604 pipe unions work annotation-only).

Pipe unions still fail in **runtime** expressions on <3.10 (`isinstance(x, int | str)` crashes). On 3.9, use `Optional[X]` / `Union[X, Y]` in runtime positions; `X | None` is fine in annotation positions behind `from __future__ import annotations`.

### 4.3 `Optional[X]` vs `X | None`

- Annotations: `Optional[X]` or `X | None` — both fine behind `from __future__ import annotations`. Match the file's existing density.
- Runtime `isinstance` / `issubclass` / `cast` targets: `Optional[X]` only on 3.9; `X | None` works at runtime on 3.10+.
- `requires-python = ">=3.9"` — declare support honestly; don't use runtime pipe unions.

### 4.4 `Any` at boundaries only

`Any` only at edges: JSON payloads, dynamic config, untyped third-party libraries. Never as a default for a missing domain type. If you reach for `Any`, ask whether a `TypedDict`, `dataclass`, or `Protocol` describes the shape better.

### 4.5 Structured data: dataclasses + TypedDict

- `@dataclass` for model/config objects: required fields first, defaults last; mutable defaults via `field(default_factory=...)`; `frozen=True` for immutable value objects.
- `TypedDict` for fixed-shape dicts (API request/response bodies, JSON envelopes).

```python
@dataclass(frozen=True)
class SloNetConfig:
    model_type: str = "slonet"
    n_embed: int = 384
    n_layer: int = 6

class TrainingRequest(TypedDict, total=False):
    dataset: str
    epochs: int
    resume: bool
```

### 4.6 Protocols for structural subtyping

`typing.Protocol` (PEP 544) — duck typing with static verification. Use when multiple unrelated classes satisfy a caller's interface (e.g. a `ModelLoader` with `load(path)`).

```python
class SupportsLoad(Protocol):
    def load(self, path: str) -> Any: ...

def train(loader: SupportsLoad, data: str) -> None: ...
```

### 4.7 `# type: ignore` with error codes

Never bare `# type: ignore`. Use error-coded ignores (`# type: ignore[assignment,misc]`) so the suppression is scoped and reviewable; restructure code to remove the need where possible. `mypy` runs with `--ignore-missing-imports` and `warn_return_any = true`, but CI executes `mypy ... || true` — a soft gate. Hard gates are `ruff check` + `ruff format`.

### 4.8 Stubs for untyped libraries

Third-party packages without annotations need `types-<pkg>` stubs or a local `stubs/` directory so they type-check. Don't suppress whole modules with `# type: ignore` at the top of a file.

---

## 5. Docstrings

PEP 257 + Google detail where PEP 257 is silent.

- **Module:** one-line summary, blank line, then purpose + key invariants/features when non-trivial (see `train_pipeline.py`'s module docstring).
- **Class:** what it represents and its contract; public methods document what they do, not how.
- **Function:** one-line summary (imperative mood, present tense, ends with a period: *"Train a model. Returns model path."`), then `Args:`/`Returns:`/`Raises:` sections when the signature isn't self-explanatory. Add `Example:` only for non-obvious usage.
- Document exceptions callers must handle; document `None` returns.
- Private helpers: one line or omit; still document non-obvious algorithms.
- Don't repeat the signature in prose; don't say *"Returns X"* in the summary when a `Returns:` section exists.

Example:

```python
def load_experience_pairs(source: str) -> list[tuple[str, str]]:
    """Load experience (prompt, response) pairs from a source file.

    Args:
        source: Path to a text file; blank lines are skipped.

    Returns:
        Pairs in file order.

    Raises:
        FileNotFoundError: if ``source`` does not exist.
        ValueError: if a line does not contain exactly one tab separator.
    """
```

Docstrings are part of the public contract: if behavior changes, update the docstring; if an HTTP contract changes, update `docs/API.md` (contracts are declared once — see the endpoint rule in `AGENTS.md`).

---

## 6. Errors

Precedent in this tree: domain code raises specific stdlib exceptions — `ValueError` (invalid input), `RuntimeError` (violated state / precondition), `TypeError` (wrong type), `KeyError` (missing key). `raise AppError` does not occur in domain code, so don't invent an `AppError` hierarchy for new domain failures; use the stdlib type that matches the situation.

- Catch **specific types**, never `except:` (rejected by `test_code_hygiene.py::test_no_bare_except`).
- Chain causes: `raise SomeError(...) from e`; never swallow an exception silently without a comment explaining why.
- Log with lazy `%s`-style formatting: `logger.info("Processing %s", request.id)` — f-string logger calls are rejected by `test_code_hygiene.py::test_no_fstring_logger_calls`.
- Include context (ids, keys, paths) in error messages; never secrets or raw prompt text.
- Module logger: `logging.getLogger(__name__)` (dominant convention in `domain/`).

### 6.1 App errors (HTTP/API layer)

The API layer uses the error taxonomy in `domain/infrastructure/_internal/errors.py` — a single source of truth for all application errors. Every error is an `AppError` subclass carrying:

| Attribute | Purpose |
|-----------|---------|
| `code` | Machine-readable `E_UPPER_CASE` identifier (e.g. `E_NOT_FOUND`) |
| `message` | Developer-facing detail, never shown to users |
| `user_message` | End-user friendly string (what the HTTP body shows) |
| `recoverable` | Whether the client can safely retry |
| `http_status` | HTTP status for the response |
| `details` | Debug payload, stripped in production responses |
| `cause` | Original exception, for chaining (`raise ... from e`) |
| `source` | Where it originated (e.g. `"router.chat"`) |

HTTP response shape:
```json
{"error": "<user_message>", "code": "<E_CODE>", "details": {...}}
```

Rules for building app errors well:

1. **Raise by code, not by ad-hoc message.** Use `raise_error(message, "E_CODE")` from `schemas.common` so every error is registered in `ERROR_REGISTRY` with a consistent code, status, and user message. Never invent a one-off code inline.
2. **Match code to situation.** `E_NOT_FOUND` (404) for missing resources, `E_BAD_REQUEST`/`E_VAL_REQUEST` (400/422) for invalid input, `E_AUTH_MISSING`/`E_AUTH_FORBIDDEN` (401/403) for auth, `E_RATE_LIMITED` (429) for pressure, `E_MODEL_OOM`/`E_MODEL_TIMEOUT` (503) for model failures, `E_CONFIG` (500) for misconfiguration.
3. **Mark recoverable honestly.** Transient errors (timeout, OOM, rate limit, network) get `recoverable=True` so clients can retry. Permanent errors (bad input, not found, config) get `recoverable=False`.
4. **Never leak internals.** `details` and `message` are stripped from production HTTP bodies; only `user_message` and `code` reach the client. Never put secrets, raw prompts, or stack traces in `details`.
5. **Wrap raw exceptions at the boundary.** Domain/library code raises stdlib exceptions; the API seam wraps them with `classify_and_raise(exc, source="router")` so an unexpected `OSError` becomes a registered `E_INTERNAL` instead of leaking a 500 with a raw traceback.
6. **Don't swallow silently.** Every `except` either re-raises, wraps via `classify_and_raise`, or handles with a comment explaining why the error is expected and safe to ignore.
7. **SSE-safe.** `AppError.to_sse()` produces a clean dict (code, user_message, recoverable, http_status) with no stack traces — use it for streaming error frames.

Example:

```python
from schemas.common import raise_error

if not dataset_path.exists():
    raise_error(f"Dataset not found: {dataset_path}", "E_NOT_FOUND", status_code=404)

try:
    result = engine.generate(prompt)
except OSError as exc:
    classify_and_raise(exc, source="router.generate")
```

---

## 7. Files & structure

- Module names: `snake_case.py`; `PascalCase.py` only for main entry points (SPEC.md).
- Every package has `__init__.py` with `__all__` (SPEC.md).
- Implementation lives in `_internal`; public API is re-exported from the package `__init__.py` (PYTHON_FIRST.md). Imports from `_internal/` stay inside the package.
- No god modules: split by responsibility; one class per file unless they're tightly coupled (e.g. a dataclass + its builder).
- Test files: `test_<unit>.py`, test functions `test_<unit>_<behavior>`. Top-level suite is flat in `tests/`; `tests/core-py/` holds the core-py suite — put a new test beside related tests, not in a new directory.
- No `TODO:`/`FIXME:`/`HACK:`/`XXX:` markers (rejected by `test_code_hygiene.py::test_no_todo_markers` — follow-ups belong on the kanban/notes system).
- No `print()` in domain library code (rejected by `test_code_hygiene.py::test_print_only_in_exempted_stdout_channels`); stdout-channel work (CLI tools, TUI renderers, `__main__` entries, `file=...` calls) needs a reviewed exemption.

---

## 8. Agent checklist before pushing

- [ ] `ruff check` and `ruff format --check` pass on changed files.
- [ ] `tests/test_code_hygiene.py` passes (lazy logging, no bare except, no markers, no domain prints, future import in domain files).
- [ ] Targeted tests for the touched files pass (`scripts/run_affected.sh` or focused `pytest`); never run the full suite locally "to be safe" — CI's merge-to-main full run is the backstop.
- [ ] Docstrings and `docs/API.md` updated if a public contract changed.
- [ ] No new package, router, endpoint, page, or training loop unless a separate decision justifies it (endpoint rule / page rule / one-training-loop rule in `AGENTS.md`).
- [ ] Commit message: conventional-commit style (`feat:`, `fix:`, `docs:`, `chore:`), imperative mood, summary first; reference the kanban card when there is one.
- [ ] One shipping surface per branch/PR (Surface Rule in `AGENTS.md`).

---

## 9. Quick commands

Always use the project env (`./scripts/python`), never bare `python`/`pip` (see `AGENTS.md`):

```bash
# Lint + format changed files (hard gates)
./scripts/python -m ruff check <changed_files>
./scripts/python -m ruff format --check <changed_files>

# Hygiene gate
./scripts/python -m pytest tests/test_code_hygiene.py -q

# Targeted tests for changed code
./scripts/python -m pytest tests/test_<unit>.py -q
./scripts/run_affected.sh <pytest args>

# Type check (soft gate in CI; run on touched paths locally)
./scripts/python -m mypy domain/ apps/api/server/ --ignore-missing-imports --no-error-summary
```

---

## 10. Related docs

- `AGENTS.md` (root) — agent process rules: branches, commits, test loop, benchmarks, secrets, surfaces.
- `docs/PYTHON_FIRST.md` — architecture: minimal API, implementation in `_internal`, public API from `__init__.py`.
- `docs/DEVELOPER_GUIDE.md` — setup, architecture overview, testing, logging, metrics.
- `docs/OPENCODE_SKILLS.md` — common type errors and fixes, linting notes.
- `docs/API.md` — API contract reference; source of truth when HTTP envelopes change.
- `docs/TESTING.md` — test guide; `AGENTS.md` Test Rule for local vs CI execution.

# SloughGPT Code Style Guide (Python)

PEP 8 baseline, with the repo's enforced deviations and agent-facing rules. Read before writing or editing Python code.

Process rules (branches, commits, PRs, test selection, benchmarks, secrets, surfaces) live in `AGENTS.md` (root). Type-error anti-patterns live in `docs/OPENCODE_SKILLS.md`. Architecture rules live in `docs/PYTHON_FIRST.md`. This guide does not repeat them.

When this guide and an existing file disagree, match the file you are editing; file a card to align the guide afterward. Never modernize an unrelated file just to satisfy this guide.

---

## 1. Sources of truth

| Layer | Role |
|-------|------|
| **PEP 8** | Baseline: names, indentation, whitespace, blank lines, imports. |
| **PEP 257** | Docstring conventions. |
| **Google style** | Docstring detail where PEP 257 is silent (`Args:`/`Returns:`/`Raises:`). |
| **`pyproject.toml` [tool.ruff]** | Enforced linter: `select = E, F, W, I, N, UP, B, C4`, `line-length = 100`. |
| **`tests/test_code_hygiene.py`** | Gates ruff misses: lazy logging, no bare `except:`, no `TODO`/`FIXME`/`HACK`/`XXX` markers, no `print()` in domain library code, mandatory `from __future__ import annotations` in `domain/`. |

Repo deviations from PEP 8 (intentional):

- Line length **100** (`E501` ignored; formatter still wraps at 100).
- Naming rules N801–N818 are **not linted** — this guide + review enforces them.

---

## 2. Naming

| Kind | Convention | Example |
|------|-----------|---------|
| Modules / packages | `snake_case` | `slonet.py`, `slo_format.py`, `_internal` |
| Classes | `CapWords` | `SloNet`, `StateCapture`, `AppError` |
| Exception classes | `CapWords` + `Error` | `PromptTooLongError` |
| Functions / methods / variables | `snake_case` | `capture`, `_rebuild_from_state_dict` |
| Module-level constants | `UPPER_CASE_WITH_UNDERSCORES` | `ERROR_REGISTRY` |
| Private / internal | single leading `_` | `_step`, `_internal` |
| Loop / index counters | single letter only | `i`, `j`, `n` |

Repo rules:

1. **Name by role, not implementation.** One name per concept — no synonym stacks ("thread and then a yarn"). A field carrying topology + identity + training state is three roles in one bag — a design smell. Split it (topology → `config`).
2. **Serialization keys are contracts.** Renaming an in-memory attribute is safe; renaming the on-disk key (`.soul`/`"metadata"`) breaks old files. Keep serialized keys stable unless you do an expand-contract migration with a legacy-read fallback.
3. **Don't shadow builtins** (`id`, `type`, `list`, `dict`, `str`, `json`) — add a trailing underscore (`id_`) if unavoidable.
4. **Predicates read as questions:** `is_ready`, `has_state`, `should_resume`.
5. **Collections plural** (`experience_pairs`); single object singular (`net`, `model`, `state`).
6. **Update references when you change code.** Every caller and test touching a renamed/removed/re-typed symbol must be updated in the same change. A half-updated tree is rubbish — green CI requires every reference to point at the same contract.

---

## 3. Formatting & imports

**Formatter:** `ruff format` (line-length 100). The `[tool.black]` block is legacy; CI runs `ruff format --check`. Don't run both.

- 4-space indentation, no tabs; two blank lines between top-level definitions, one between methods.
- Trailing comma on multi-line calls/collections; no semicolons; one statement per line.
- Trailing whitespace removed; files end with a newline. Aim ≤100 columns.

**Imports:**

1. Order: standard library → third-party → first-party (`domain`, `apps`, `packages`, `scripts`). One per line; no wildcard imports except `__init__.py` re-exports.
2. Absolute imports within a package: `from domain.training import SloughGPTTrainer`. Relative imports only inside the same package: `from .models import SloughGPTModel`.
3. `from __future__ import annotations` is the first import after the module docstring in every `domain/` file (enforced). Recommended elsewhere.
4. `__all__` required in every `__init__.py`; public API is exported from package `__init__`, never reached through `_internal/` from outside the package.
5. Break import cycles with `TYPE_CHECKING` guards. Match ruff isort config: `domain` is known-first-party; `datasets` is known-third-party.

---

## 4. Types

Python typing is **static, optional, and gradual** — the runtime ignores annotations; a type checker (`mypy`, `pyright`) verifies them. `mypy` runs with `--ignore-missing-imports` and `warn_return_any = true`, but CI executes `mypy ... || true` — a soft gate. Hard gates are `ruff check` + `ruff format`.

- **Builtin generics:** `list[str]`, `dict[str, Any]`, `tuple[int, ...]`. `typing.Dict`/`typing.List` linger in legacy modules — match the file, don't churn.
- **`from __future__ import annotations`** (mandatory in `domain/`) enables forward references and annotation-only `X | None` on 3.9+. Pipe unions still crash in runtime `isinstance` on <3.10 — use `Optional[X]` / `Union[X, Y]` there.
- **`Any`** only at boundaries (JSON, dynamic config, untyped libraries); never as a default for a missing domain type.
- **Dataclasses:** required fields first, defaults last; mutable defaults via `field(default_factory=...)`; `frozen=True` for immutable value objects. `TypedDict` for fixed-shape API/JSON envelopes.
- **`Protocol`** (PEP 544) for structural subtyping when multiple unrelated classes satisfy one interface.
- **`# type: ignore`** must carry error codes (`# type: ignore[assignment,misc]`); never bare. Restructure code to remove the need where possible.

---

## 5. Docstrings

PEP 257 + Google detail where PEP 257 is silent:

- **Module:** one-line summary, then purpose + key invariants when non-trivial.
- **Class:** what it represents and its contract; public methods say what they do, not how.
- **Function:** one-line summary (imperative mood, present tense, ends with a period: *"Train a model. Returns model path."*), then `Args:`/`Returns:`/`Raises:` sections when the signature isn't self-explanatory. `Example:` only for non-obvious usage.
- Document exceptions callers must handle; document `None` returns. Don't repeat the signature in prose.
- Private helpers: one line or omit; document non-obvious algorithms.

Docstrings are part of the public contract — update them when behavior changes. If an HTTP contract changes, update `docs/API.md` too (contracts are declared once — see the endpoint rule in `AGENTS.md`).

---

## 6. Errors

Domain code raises specific stdlib exceptions — `ValueError` (invalid input), `RuntimeError` (violated state), `TypeError` (wrong type), `KeyError` (missing key). `raise AppError` does not occur in domain code; don't invent an `AppError` hierarchy for new domain failures.

- Catch **specific types**, never `except:` (rejected by `test_code_hygiene.py::test_no_bare_except`).
- Chain causes: `raise ... from e`; never swallow silently without a comment explaining why.
- Log with lazy `%s` formatting: `logger.info("Processing %s", request.id)` — f-string logger calls are rejected by `test_code_hygiene.py::test_no_fstring_logger_calls`.
- Include context (ids, keys, paths); never secrets or raw prompt text.
- Module logger: `logging.getLogger(__name__)`.

**App errors (HTTP/API layer):** `domain/infrastructure/_internal/errors.py` is the single source of truth. Every error is an `AppError` subclass with `code` (`E_UPPER_CASE`), `user_message`, `recoverable`, `http_status`, `details`, `cause`, `source`. HTTP body shape: `{"error": "<user_message>", "code": "<E_CODE>", "details": {...}}`.

Rules:

1. **Raise by code:** `raise_error(message, "E_CODE")` from `schemas.common` — every error is registered in `ERROR_REGISTRY`. Never invent one-off codes inline.
2. **Match code to situation:** `E_NOT_FOUND` (404), `E_BAD_REQUEST`/`E_VAL_REQUEST` (400/422), `E_AUTH_MISSING`/`E_AUTH_FORBIDDEN` (401/403), `E_RATE_LIMITED` (429), `E_MODEL_OOM`/`E_MODEL_TIMEOUT` (503), `E_CONFIG` (500).
3. **Mark `recoverable` honestly:** transient errors (timeout, OOM, rate limit, network) → `True`; permanent (bad input, not found, config) → `False`.
4. **Never leak internals:** `details`/`message` are stripped from production bodies; only `user_message`+`code` reach the client. No secrets, raw prompts, or stack traces in `details`.
5. **Wrap raw exceptions at the boundary:** `classify_and_raise(exc, source="router.generate")` so an unexpected `OSError` becomes a registered `E_INTERNAL`.
6. **Don't swallow silently:** every `except` re-raises, wraps, or handles with a comment.
7. **SSE-safe:** `AppError.to_sse()` gives a clean dict (code, user_message, recoverable, http_status) — no stack traces — for streaming error frames.

---

## 7. Files & structure

- Module names: `snake_case.py`; `PascalCase.py` only for main entry points.
- Every package has `__init__.py` with `__all__`.
- Implementation lives in `_internal`; public API is re-exported from package `__init__.py`. Imports from `_internal/` stay inside the package.
- No god modules — split by responsibility; one class per file unless tightly coupled.
- Test files: `test_<unit>.py`, test functions `test_<unit>_<behavior>`. Flat in `tests/`; `tests/core-py/` holds the core-py suite — put a new test beside related tests, not in a new directory.
- No `TODO:`/`FIXME:`/`HACK:`/`XXX:` markers (rejected by `test_code_hygiene.py::test_no_todo_markers`).
- No `print()` in domain library code (rejected by `test_code_hygiene.py::test_print_only_in_exempted_stdout_channels`); stdout-channel work needs a reviewed exemption.

---

## 8. Agent checklist before pushing

- [ ] `ruff check` and `ruff format --check` pass on changed files.
- [ ] `tests/test_code_hygiene.py` passes.
- [ ] Targeted tests for touched files pass (`scripts/run_affected.sh` or focused `pytest`); never run the full suite locally "to be safe" — CI's merge-to-main full run is the backstop.
- [ ] Docstrings and `docs/API.md` updated if a public contract changed.
- [ ] No new package, router, endpoint, page, or training loop unless a separate decision justifies it (endpoint rule / page rule / one-training-loop rule in `AGENTS.md`).
- [ ] Conventional-commit message (`feat:`, `fix:`, `docs:`, `chore:`), summary first, reference the kanban card.
- [ ] One shipping surface per branch/PR (Surface Rule in `AGENTS.md`).

---

## 9. Quick commands

Always use `./scripts/python`, never bare `python`/`pip`:

```bash
# Hard gates on changed files
./scripts/python -m ruff check <changed_files>
./scripts/python -m ruff format --check <changed_files>

# Hygiene gate
./scripts/python -m pytest tests/test_code_hygiene.py -q

# Targeted tests
./scripts/python -m pytest tests/test_<unit>.py -q
./scripts/run_affected.sh <pytest args>

# Type check (soft gate; run on touched paths locally)
./scripts/python -m mypy domain/ apps/api/server/ --ignore-missing-imports --no-error-summary
```

---

## 10. Related docs

- `AGENTS.md` — agent process rules: branches, commits, test loop, benchmarks, secrets, surfaces.
- `docs/PYTHON_FIRST.md` — architecture: minimal API, implementation in `_internal`, public API from `__init__.py`.
- `docs/DEVELOPER_GUIDE.md` — setup, architecture overview, testing, logging, metrics.
- `docs/OPENCODE_SKILLS.md` — common type errors and fixes, linting notes.
- `docs/API.md` — API contract reference; source of truth when HTTP envelopes change.
- `docs/TESTING.md` — test guide; `AGENTS.md` Test Rule for local vs CI execution.

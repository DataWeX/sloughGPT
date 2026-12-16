"""Parity gate: strui FEATURE_VERSIONS ↔ backend FEATURE_VERSIONS.

The version registry is one identity declared twice (TypeScript in
``packages/strui/src/versions.ts``, Python in
``apps/api/server/version.py``) because the two sides run in different
processes/languages. Hand-syncing formerly drifted silently — 12 backend
features were missing from the frontend manifest and the frontend-only
``icons`` entry was invisible to the backend. This gate makes that drift
a build failure instead: feature set, api, backend, state and dates must
agree exactly. ``components`` lists are frontend-only and not compared.
"""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TS_PATH = ROOT / "packages" / "strui" / "src" / "versions.ts"
PY_PATH = ROOT / "apps" / "api" / "server" / "version.py"

_COMPARE_KEYS = ("backend", "api", "state", "releasedAt", "updatedAt")


def _load_backend_registry() -> dict:
    spec = importlib.util.spec_from_file_location("slo_server_version", PY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FEATURE_VERSIONS


def _parse_strui_registry() -> dict[str, dict[str, str]]:
    text = TS_PATH.read_text(encoding="utf-8")
    assert "export const FEATURE_VERSIONS" in text, "FEATURE_VERSIONS not found in versions.ts"
    body = text.split("export const FEATURE_VERSIONS", 1)[1].split("} as const", 1)[0]
    # One entry per `  name: { ... }` block; component arrays contain no braces.
    blocks = re.findall(r"^\s{2}(\w+): \{([^}]*)\}", body, re.M)
    assert blocks, "parsed no features from versions.ts — registry format changed?"
    parsed: dict[str, dict[str, str]] = {}
    for name, block in blocks:
        entry: dict[str, str] = {}
        for key in _COMPARE_KEYS:
            m = re.search(rf"{key}: '([^']*)'", block)
            assert m, f"versions.ts feature {name!r} is missing {key!r}"
            entry[key] = m.group(1)
        parsed[name] = entry
    return parsed


@pytest.fixture(scope="module")
def registries():
    return _load_backend_registry(), _parse_strui_registry()


def test_feature_sets_match(registries):
    backend, strui = registries
    assert set(backend) == set(strui), (
        f"backend-only: {sorted(set(backend) - set(strui))}; "
        f"strui-only: {sorted(set(strui) - set(backend))}"
    )


@pytest.mark.parametrize("key", _COMPARE_KEYS)
def test_registry_fields_match(registries, key):
    backend, strui = registries
    for name in sorted(set(backend) & set(strui)):
        assert strui[name][key] == backend[name][key], (
            f"feature {name!r} field {key!r}: "
            f"strui={strui[name][key]!r} backend={backend[name][key]!r}"
        )

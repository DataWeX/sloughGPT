#!/usr/bin/env bash
# bootstrap.sh — one-command project environment setup.
#
# Creates .venv (if missing), installs the lean live-runtime requirements
# (requirements-live.txt: the closure that actually boots the server and runs
# the core suites — no torch/transformers), and verifies the result by
# importing the server entrypoint's path bootstrap.
#
#   ./scripts/bootstrap.sh            # venv + lean deps + import check
#   ./scripts/bootstrap.sh --full     # also install apps/api/server/requirements.txt extras
#   SLO_BOOTSTRAP_PYTHON=python3.12 ./scripts/bootstrap.sh
#
# After bootstrap:  make api   |   make live   |   ./scripts/python -m pytest ...
# scripts/python resolves .venv automatically (conda env `sloughgpt` still
# wins when present, per domain.shared.find_server_python).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${SLO_BOOTSTRAP_PYTHON:-python3}"
VENV_DIR="${SLO_VENV_DIR:-$ROOT/.venv}"
FULL=false
[ "${1:-}" = "--full" ] && FULL=true

command -v "$PY" >/dev/null 2>&1 || { echo "bootstrap: python interpreter '$PY' not found" >&2; exit 1; }
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), f"need Python >= 3.11, got {sys.version}"' \
  || { echo "bootstrap: Python >= 3.11 required (pyproject requires-python)" >&2; exit 1; }

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "bootstrap: creating venv at $VENV_DIR (interpreter: $("$PY" --version))"
  "$PY" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
echo "bootstrap: installing lean live requirements..."
"$VENV_PY" -m pip install --upgrade pip -q
"$VENV_PY" -m pip install -r "$ROOT/requirements-live.txt"

if [ "$FULL" = true ]; then
  echo "bootstrap: installing full server requirements (transformers, onnx, kaggle, ...)..."
  "$VENV_PY" -m pip install -r "$ROOT/apps/api/server/requirements.txt"
fi

echo "bootstrap: verifying import path..."
"$VENV_PY" -c '
from pathlib import Path
import compileall, sys
ok = compileall.compile_dir("domain", quiet=1) and compileall.compile_dir("apps/api/server", quiet=1)
assert ok, "compileall failed (Python version floor violated?)"
import domain.shared
print("bootstrap: domain imports OK on", sys.version.split()[0])
'

echo ""
echo "Done. Next:"
echo "  ./scripts/python -m apps.api.server.main   # API on :8000 (make api)"
echo "  make live                                   # boot + probe the live stack"
echo "  ./scripts/python -m pytest tests/mogdb -q   # smoke the test suites"

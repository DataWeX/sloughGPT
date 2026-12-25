#!/usr/bin/env bash
# dev-stack.sh — canonical dev launcher for SloughGPT.
#
# Single entry point through the Rust edge:
#   Gateway (:8080) → serves the built SPA (dist-vite) + proxies API traffic → Python (:8000)
#
# The frontend never talks to the Python core directly; every byte crosses
# the gateway. The SPA is served as-is from apps/web/dist-vite (build it
# separately with `npm run build:vite` in apps/web when assets change).
#
# Usage:
#   ./scripts/dev-stack.sh              # gateway + API
#   SLO_API_PORT=9000 ./scripts/dev-stack.sh  # custom API port
#   MAN_GATEWAY_PORT=8081 ./scripts/dev-stack.sh  # custom gateway port
#
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ── Config ─────────────────────────────────────────────────────
export SLO_API_PORT="${SLO_API_PORT:-8000}"
MAN_GATEWAY_PORT="${MAN_GATEWAY_PORT:-8080}"
MAN_DEV_GATEWAY="${MAN_DEV_GATEWAY:-1}"
MAX_RETRIES=5
INITIAL_BACKOFF=2

# ── Colors ─────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
DIM='\033[2m'
BOLD='\033[1m'
RESET='\033[0m'

# ── State ──────────────────────────────────────────────────────
API_PID=""
GW_PID=""
BUILD_PID=""
STOPPING=0
API_RESTARTS=0
GW_RESTARTS=0

# ── Cleanup ────────────────────────────────────────────────────
cleanup() {
  STOPPING=1
  for pid in "$GW_PID" "$API_PID" "$BUILD_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$GW_PID" "$API_PID" "$BUILD_PID"; do
    if [[ -n "$pid" ]]; then
      for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
      kill -9 "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  echo ""
  echo -e "${DIM}Services stopped.${RESET}"
}
trap cleanup EXIT INT TERM

# ── Helpers ────────────────────────────────────────────────────
log_api()  { echo -e "${CYAN}[api]${RESET}  $*"; }
log_gw()   { echo -e "${GREEN}[gw]${RESET}   $*"; }
log_ok()   { echo -e "  ${GREEN}✓${RESET} $*"; }
log_warn() { echo -e "  ${YELLOW}⚠${RESET} $*"; }
log_err()  { echo -e "  ${RED}✗${RESET} $*"; }

wait_for_health() {
  local port=$1 label=$2
  for _ in $(seq 1 40); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

# ── Live-build the SPA (rebuilds when sources change) ──────────
build_site() {
  log_build "Compiling SPA live (apps/web/dist-vite)..."
  (cd "$ROOT/apps/web" && exec npx vite build --watch 2>&1) &
  BUILD_PID=$!
  # Wait for the first build to emit index.html before serving.
  for _ in $(seq 1 60); do
    [[ $STOPPING -eq 1 ]] && return 1
    if [[ -f "$ROOT/apps/web/dist-vite/index.html" ]]; then
      log_ok "SPA live-compiled at apps/web/dist-vite"
      return 0
    fi
    sleep 1
  done
  log_err "SPA live-compile did not produce index.html"
  return 1
}

# ── Start API ──────────────────────────────────────────────────
start_api() {
  log_api "Starting (port $SLO_API_PORT)..."
  local py="$ROOT/scripts/python"
  "$py" -m apps.api.server.main 2>&1 &
  API_PID=$!

  if wait_for_health "$SLO_API_PORT" "api"; then
    log_ok "API healthy on :$SLO_API_PORT"
    return 0
  fi

  if ! kill -0 "$API_PID" 2>/dev/null; then
    wait "$API_PID" 2>/dev/null
    local code=$?
    log_err "API exited with code $code before becoming healthy"
    return 1
  fi

  log_err "API did not become healthy within 40s"
  kill -TERM "$API_PID" 2>/dev/null || true
  wait "$API_PID" 2>/dev/null || true
  return 1
}

# ── Start Gateway (always on) ──────────────────────────────────
start_gateway() {
  local bin="$ROOT/apps/gateway/target/release/slough-gateway"
  if [[ ! -x "$bin" ]]; then
    log_err "Gateway binary missing at $bin — run: cargo build --release --locked -p slough-gateway"
    return 1
  fi
  log_gw "Starting edge (port $MAN_GATEWAY_PORT → API :$SLO_API_PORT)..."
  MAN_GATEWAY_PORT="$MAN_GATEWAY_PORT" \
  MAN_CORE_URL="http://127.0.0.1:${SLO_API_PORT}" \
  "$bin" 2>&1 &
  GW_PID=$!
  for _ in $(seq 1 10); do
    if curl -sf "http://127.0.0.1:${MAN_GATEWAY_PORT}/health" >/dev/null 2>&1; then
      log_ok "Gateway on :$MAN_GATEWAY_PORT → API :$SLO_API_PORT"
      return 0
    fi
    kill -0 "$GW_PID" 2>/dev/null || break
    sleep 0.5
  done
  if ! kill -0 "$GW_PID" 2>/dev/null; then
    log_err "Gateway exited before healthy"
    return 1
  fi
  log_warn "Gateway not healthy within 5s (may still be starting)"
  return 0
}

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}SloughGPT Dev Stack${RESET}"
echo -e "${DIM}Edge (gateway): http://localhost:$MAN_GATEWAY_PORT  →  API :$SLO_API_PORT${RESET}"
echo ""

# ── Phase 1: Live-build the SPA ──
build_site || exit 1

# ── Phase 2: Start API (with retry) ──
attempt=0
backoff=$INITIAL_BACKOFF
while [[ $attempt -lt $MAX_RETRIES ]]; do
  [[ $STOPPING -eq 1 ]] && break
  start_api && break
  attempt=$((attempt + 1))
  if [[ $attempt -ge $MAX_RETRIES ]]; then
    log_err "API failed after $MAX_RETRIES attempts. Exiting."
    exit 1
  fi
  log_warn "Restarting in ${backoff}s... (attempt $attempt/$MAX_RETRIES)"
  sleep "$backoff"
  backoff=$((backoff * 2))
done

# ── Phase 2: Start Gateway edge ──
start_gateway || exit 1

echo ""
echo -e "${BOLD}All services ready!${RESET}"
echo -e "  ${DIM}Edge:${RESET}   http://localhost:$MAN_GATEWAY_PORT   (SPA + API proxy)"
echo -e "  ${DIM}API:${RESET}    http://localhost:$SLO_API_PORT       (Python core, behind edge)"
echo -e "  ${DIM}Docs:${RESET}   http://localhost:$MAN_GATEWAY_PORT/docs"
echo -e "  ${DIM}Press Ctrl+C to stop${RESET}"
echo ""

# ── Watch loop: restart crashed processes ──
while [[ $STOPPING -eq 0 ]]; do
  sleep 2

  # Check API
  if [[ -n "$API_PID" ]] && ! kill -0 "$API_PID" 2>/dev/null; then
    wait "$API_PID" 2>/dev/null
    local_code=$?
    [[ $STOPPING -eq 1 ]] && break
    API_RESTARTS=$((API_RESTARTS + 1))
    if [[ $API_RESTARTS -ge $MAX_RETRIES ]]; then
      log_err "API crashed too many times ($API_RESTARTS). Stopping gateway and exiting."
      STOPPING=1
      break
    fi
    log_warn "API exited (code $local_code). Restarting... ($API_RESTARTS/$MAX_RETRIES)"
    backoff=$INITIAL_BACKOFF
    attempt=0
    while [[ $attempt -lt $MAX_RETRIES ]]; do
      start_api && {
        log_ok "API recovered"
        API_RESTARTS=0
        break
      }
      attempt=$((attempt + 1))
      log_warn "  Restart in ${backoff}s... ($attempt/$MAX_RETRIES)"
      sleep "$backoff"
      backoff=$((backoff * 2))
    done
  fi

  # Check Gateway
  if [[ -n "$GW_PID" ]] && ! kill -0 "$GW_PID" 2>/dev/null; then
    wait "$GW_PID" 2>/dev/null
    local_code=$?
    [[ $STOPPING -eq 1 ]] && break
    GW_RESTARTS=$((GW_RESTARTS + 1))
    if [[ $GW_RESTARTS -ge $MAX_RETRIES ]]; then
      log_err "Gateway crashed too many times ($GW_RESTARTS). Exiting."
      STOPPING=1
      break
    fi
    log_warn "Gateway exited (code $local_code). Restarting... ($GW_RESTARTS/$MAX_RETRIES)"
    if start_gateway; then
      GW_RESTARTS=0
    fi
  fi
done

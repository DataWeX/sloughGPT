#!/usr/bin/env bash
# dev-stack.sh — canonical dev launcher for SloughGPT.
#
# Single entry point through the Rust edge:
#   Gateway (:8080) → proxies SPA reads to Vite (:5173) + API traffic to Python (:8000)
#
# Vite owns its own build/compile/serving on :5173 (HMR included). The gateway
# is the only browser-facing port: FE → gateway → Vite for SPA/assets, Python
# for API. FE and BE never talk directly.
#
# Usage:
#   ./scripts/dev-stack.sh                    # gateway + Vite + API
#   SLO_API_PORT=9000 ./scripts/dev-stack.sh  # custom API port
#   MAN_GATEWAY_PORT=8081 ./scripts/dev-stack.sh  # custom gateway port
#   MAN_WEB_PORT=5174 ./scripts/dev-stack.sh  # custom Vite port
#
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ── Config ─────────────────────────────────────────────────────
export SLO_API_PORT="${SLO_API_PORT:-8000}"
MAN_GATEWAY_PORT="${MAN_GATEWAY_PORT:-8080}"
MAN_WEB_PORT="${MAN_WEB_PORT:-5173}"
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
WEB_PID=""
GW_PID=""
STOPPING=0
API_RESTARTS=0
WEB_RESTARTS=0
GW_RESTARTS=0

# ── Cleanup ────────────────────────────────────────────────────
cleanup() {
  STOPPING=1
  for pid in "$GW_PID" "$WEB_PID" "$API_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$GW_PID" "$WEB_PID" "$API_PID"; do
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
log_web()  { echo -e "${MAGENTA}[web]${RESET}  $*"; }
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

wait_for_port() {
  local port=$1 label=$2
  for _ in $(seq 1 40); do
    if kill -0 "$2" 2>/dev/null && curl -s -o /dev/null "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
      return 0
    fi
    [[ $STOPPING -eq 1 ]] && return 1
    sleep 0.5
  done
  return 1
}

# ── Start API ──────────────────────────────────────────────────
start_api() {
  log_api "Starting (port $SLO_API_PORT, startup profile: quick)..."
  local py="$ROOT/scripts/python"
  SLO_STARTUP_PROFILE=quick SLO_AUTH_REQUIRED=true "$py" -m apps.api.server.main 2>&1 &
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

# ── Start Vite dev server ──────────────────────────────────────
start_web() {
  log_web "Starting Vite dev server (port $MAN_WEB_PORT)..."
  (cd "$ROOT/apps/web" && exec npm run dev 2>&1) &
  WEB_PID=$!
  # Wait for Vite to bind (vite logs "ready" when up)
  for _ in $(seq 1 60); do
    [[ $STOPPING -eq 1 ]] && return 1
    if curl -s -o /dev/null "http://127.0.0.1:${MAN_WEB_PORT}/" >/dev/null 2>&1; then
      log_ok "Vite dev server on :$MAN_WEB_PORT"
      return 0
    fi
    if ! kill -0 "$WEB_PID" 2>/dev/null; then
      log_err "Vite process failed to start"
      return 1
    fi
    sleep 0.5
  done
  log_err "Vite did not become ready within 30s"
  return 1
}

# ── Start Gateway (always on) ──────────────────────────────────
start_gateway() {
  local bin="$ROOT/apps/gateway/target/release/slough-gateway"
  if [[ ! -x "$bin" ]]; then
    log_err "Gateway binary missing at $bin — run: cargo build --release --locked -p slough-gateway"
    return 1
  fi
  log_gw "Starting edge (port $MAN_GATEWAY_PORT → Vite :$MAN_WEB_PORT + API :$SLO_API_PORT)..."
  MAN_GATEWAY_PORT="$MAN_GATEWAY_PORT" \
  MAN_CORE_URL="http://127.0.0.1:${SLO_API_PORT}" \
  MAN_DEV_VITE_URL="http://127.0.0.1:${MAN_WEB_PORT}" \
  "$bin" 2>&1 &
  GW_PID=$!
  for _ in $(seq 1 10); do
    if curl -sf "http://127.0.0.1:${MAN_GATEWAY_PORT}/health" >/dev/null 2>&1; then
      log_ok "Gateway on :$MAN_GATEWAY_PORT → Vite :$MAN_WEB_PORT + API :$SLO_API_PORT"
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
echo -e "${DIM}Edge (gateway): http://localhost:$MAN_GATEWAY_PORT  →  Vite :$MAN_WEB_PORT + API :$SLO_API_PORT${RESET}"
echo ""

# ── Phase 1: Start API (with retry) ──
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

# ── Phase 2: Start Vite dev server ──
start_web || exit 1

# ── Phase 3: Start Gateway edge ──
start_gateway || exit 1

echo ""
echo -e "${BOLD}All services ready!${RESET}"
echo -e "  ${DIM}Edge:${RESET}   http://localhost:$MAN_GATEWAY_PORT   (single entry point)"
echo -e "  ${DIM}Vite:${RESET}   http://localhost:$MAN_WEB_PORT       (SPA build/compile/serve, HMR)"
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

  # Check Vite
  if [[ -n "$WEB_PID" ]] && ! kill -0 "$WEB_PID" 2>/dev/null; then
    wait "$WEB_PID" 2>/dev/null
    local_code=$?
    [[ $STOPPING -eq 1 ]] && break
    WEB_RESTARTS=$((WEB_RESTARTS + 1))
    if [[ $WEB_RESTARTS -ge $MAX_RETRIES ]]; then
      log_err "Vite crashed too many times ($WEB_RESTARTS). Stopping gateway and exiting."
      STOPPING=1
      break
    fi
    log_warn "Vite exited (code $local_code). Restarting... ($WEB_RESTARTS/$MAX_RETRIES)"
    start_web || true
    [[ $? -eq 0 ]] && WEB_RESTARTS=0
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

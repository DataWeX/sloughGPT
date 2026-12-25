// ═══════════════════════════════════════════════════════════════════════════
// http-client — Full-featured HTTP request library for sloughGPT frontend
// ═══════════════════════════════════════════════════════════════════════════
//
// The implementation lives in ../lib/ (apps/lib — shared across apps), one
// module per concern:
//   errors · types · corr-id · url · retry · interceptors · resilience ·
//   state · request · verbs · api-client · client · auth · sse
//
// This file is a PURE FACADE for the public surface, plus the one thing only
// this file can do: wire the host into the transport. No implementation here —
// put it in the matching apps/lib/ module and (if public) expose it through
// apps/lib/index.ts. The wiring below is not implementation, it is the seam:
// apps/lib must never import apps/web (its ports are read at call time), so
// the host hands over base URL, bearer token and logger exactly here — on
// import of the facade, which by construction precedes any request.
//
// Features:
//   1. Interceptors — request/response middleware chain
//   2. Cache layer — TTL-based with stale-while-revalidate
//   3. Circuit breaker — closed → open → half-open state machine
//   4. Lifecycle hooks — beforeRequest, afterResponse, onError
//   5. Progress tracking — upload/download percentage
//   6. Dedup with TTL — recent-dedup beyond in-flight only
//   7. Request throttling — max concurrent with queue
//   8. Response metadata — timing, retry, cache hit, circuit state
//
// All existing exports (apiGet, apiPost, apiClient, etc.) are backward-
// compatible. New features are opt-in via RequestOptions or httpClient.
// ═══════════════════════════════════════════════════════════════════════════

import { configureTransport } from '../../lib/ports'
import { _globalInterceptors } from '../../lib/state'
import { PUBLIC_API_URL } from './config'
import { useAuthStore } from './auth'
import { notify } from './notify'
import { installRuntimeConfigGuards } from './runtime-config'

// Host → transport wiring. Every read in apps/lib is at call time, and this
// module body runs before anything can make a request, so the ports are
// populated before first use. An unwired host (SDK, a test importing apps/lib
// directly) simply gets the inert defaults: same-origin paths, no auth header,
// silent logging — never a crash.
//
// The logger port is deliberately NOT wired here: dev-log owns it and
// registers itself, so a host that mocks/supplies its own logger keeps full
// control (and a test mocking dev-log silently falls back to the no-op port).
configureTransport({
  getBaseUrl: () => PUBLIC_API_URL,
  getToken: () => useAuthStore.getState().token,
})

// 401 auth interceptor — when the gateway or Python returns 401, clear the
// stale token so subsequent requests don't carry it, and notify the user.
// The envelope is returned unchanged so the ApiError still propagates to the
// caller (which may show its own error UI). Registered at this seam so it
// runs before any request can be made (import precedes first use).
_globalInterceptors.response.use((envelope) => {
  if (envelope.status === 401) {
    useAuthStore.getState().logout()
    notify.toast('Session expired — please log in again', { type: 'error' })
  }
  return envelope
})

// Config-drift guards (card 20261108_222308): every unsafe request presents
// the held config_version; a stale/unknown claim is refused 412 server-side
// and surfaced here as the one global "Reload the page" banner. Registered at
// this seam deliberately — the facade's import precedes any request by
// construction, and registration is idempotent (HMR-safe).
installRuntimeConfigGuards()

export * from '../../lib/index'

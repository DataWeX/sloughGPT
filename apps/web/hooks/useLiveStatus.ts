/**
 * Live Status — single source of truth for server health.
 *
 * Replaces useApiHealth (28s poll) and useBackendWatcher (8s poll) with
 * a single SSE-backed store that pushes health every 3s. Falls back to
 * HTTP polling if the SSE stream fails.
 *
 * Usage:
 *   import { useLiveStatus } from '@/hooks/useLiveStatus'
 *   const { health, status, summary, connected } = useLiveStatus()
 *
 *   // Or access the store directly:
 *   import { liveStatusStore } from '@/hooks/useLiveStatus'
 *   const snap = liveStatusStore.getState()
 */

'use client'

import { createStore } from 'zustand/vanilla'
import { createSSEStream, type SSEEnvelope } from '@/lib/sse-client'
import type { HealthStatus } from '@/lib/model-controller'
import { systemController, type DetailedHealth } from '@/lib/system-controller'
import { PUBLIC_API_URL } from '@/lib/config'
import { trackEvent } from '@/lib/dev-log'
import { logStateEvent } from '@/lib/state-events'
import { revalidateAll } from '@/lib/cache/client'

export type ConnectionStatus = 'connected' | 'connecting' | 'offline' | 'reloading' | 'error'

export type StartupStage = 'init' | 'critical' | 'ready' | 'background' | 'unknown'

export interface HookStatus {
  name: string
  stage: StartupStage
  status: 'pending' | 'running' | 'ok' | 'timeout' | 'error'
  duration_seconds: number
  error: string | null
}

export interface StagedLoaderStatus {
  stage: StartupStage
  stage_value: number
  elapsed_seconds: number
  model_progress: number
  model_progress_message: string
  errors: Record<string, string>
  hooks: Record<string, HookStatus>
  stages: Record<string, { hooks: string[]; time: number | null }>
}

export interface LiveHealthSnapshot {
  model_loaded: boolean
  model_loading: boolean
  startup_stage: StartupStage
  startup_stage_value: number
  startup_elapsed: number
  startup_model_progress: number
  startup_model_progress_message: string
  startup_hooks: Record<string, HookStatus>
  model_type: string | null
  device: string | null
  soul: string | null
  is_inferencing: boolean
  inference_count: number
  uptime_seconds: number
  request_count: number
  error_count: number
  tokens_per_sec: number
  avg_latency_ms: number
  p95_latency_ms: number
  requests_per_minute: number
  total_tokens: number
  avg_tokens_per_request: number
  cpu_percent: number | null
  memory_percent: number | null
  health_score: number
  health_status: string
  health_summary: string
  /** The server's verdict — the same word `/health` answers. `health_status`
   *  is the composite score's own reading; a glowing score on a process that
   *  has not reached READY is exactly the lie this field corrects. Optional
   *  because older payloads predate the field. */
  verdict?: 'healthy' | 'degraded' | 'unhealthy' | 'unknown'
  status_message?: string
  lifecycle?: { phase: string; is_running: boolean; is_draining: boolean } | null
  diagnoses: Array<{ check: string; severity: string; score: number; message: string }>
  num_parameters: number | null
  quantization: unknown | null
  training_pool: { active_jobs: number; max_workers: number; total_tracked: number } | null
  model_metrics: Array<{
    model: string
    count: number
    total_tokens: number
    tokens_per_sec: number
    avg_tokens: number
  }>
  model_events: Array<{ type: string; model: string; detail: string; ts: number }>
  rate_violations: Array<{ path: string; count: number; limit: number; ts: number }>
  health_history: Array<{ score: number; status: string; ts: number }>
  memory_history: Array<{ rss_mb: number; virtual_mb: number; system_percent: number; ts: number }>
  path_latencies: Array<{ path: string; avg_ms: number; count: number; p95_ms: number }>
  recent_errors: Array<{
    path: string
    method: string
    status: number
    message: string
    error_type: string
    ts: number
  }>
}

export interface LiveStatusState {
  /** Connection status: connected (SSE active), connecting (trying), offline (failed),
    error (recoverable failure), reloading (legacy member — still rendered by consumers,
    no longer produced by this hook: health failures now revalidate in place) */
  connectionStatus: ConnectionStatus
  /** Latest health snapshot from SSE or fallback poll */
  health: LiveHealthSnapshot | null
  /** Legacy HealthStatus shape for backward compat with useApiHealth consumers */
  healthLegacy: HealthStatus | 'offline' | null
  /** Timestamp of last successful health update */
  lastUpdate: number | null
  /** How many consecutive SSE/poll failures */
  failureCount: number
  /** Last connection error message */
  lastError: string | null
  /** True once health endpoint first responds — gates feature polling hooks */
  ready: boolean

  // Actions
  setConnectionStatus: (s: ConnectionStatus) => void
  setHealth: (h: LiveHealthSnapshot) => void
  setHealthLegacy: (h: HealthStatus | 'offline' | null) => void
  setFailureCount: (n: number) => void
  incrementFailures: () => void
  setReady: (r: boolean) => void
  reset: () => void
}

const FALLBACK_POLL_MS = 8000

/** One failure is a hiccup; the Nth consecutive one is a drop. Until this
 *  escalation existed, nothing in production ever emitted 'offline' — the
 *  offline UI (status text, Retry button, drop banner) was unreachable. */
const OFFLINE_ESCALATION_FAILURES = 2
const MAX_FAILURES_BEFORE_REVALIDATE = 6

/**
 * One verdict vocabulary on the wire (`/health` and `/health/stream`), one
 * reader here. Anything unknown stays `unknown` so older payloads and the
 * embeddable instance fall back to score bands instead of inventing health.
 */
function toVerdict(value: unknown): NonNullable<LiveHealthSnapshot['verdict']> {
  return value === 'healthy' || value === 'degraded' || value === 'unhealthy' ? value : 'unknown'
}

function toLifecycle(value: unknown): LiveHealthSnapshot['lifecycle'] {
  if (!value || typeof value !== 'object') return null
  const l = value as Record<string, unknown>
  return {
    phase: typeof l.phase === 'string' ? l.phase : 'unknown',
    is_running: Boolean(l.is_running),
    is_draining: Boolean(l.is_draining),
  }
}

/**
 * Map the full /health/detailed response onto the live snapshot shape.
 * Used by the HTTP fallback poll so every field survives an SSE outage.
 */
export function mapDetailedToSnapshot(d: DetailedHealth): LiveHealthSnapshot {
  const healthScore = d.health_score ?? { score: 0, status: 'unknown' }
  const stagedLoader = (d as unknown as Record<string, unknown>).startup_progress as
    StagedLoaderStatus | undefined
  const rawStage = stagedLoader?.stage ?? 'unknown'
  return {
    model_loaded: Boolean(d.model_loaded),
    model_loading: Boolean(d.model_loading),
    // Same hardening as the SSE path: unknown + loaded model ⇒ background.
    startup_stage: rawStage === 'unknown' && Boolean(d.model_loaded) ? 'background' : rawStage,
    startup_stage_value: stagedLoader?.stage_value ?? 0,
    startup_elapsed: stagedLoader?.elapsed_seconds ?? 0,
    startup_model_progress: stagedLoader?.model_progress ?? 0,
    startup_model_progress_message: stagedLoader?.model_progress_message ?? '',
    startup_hooks: stagedLoader?.hooks ?? {},
    model_type: d.model_type ?? null,
    device: d.device ?? null,
    soul: d.soul ?? null,
    is_inferencing: Boolean(d.inference?.is_inferencing),
    inference_count: d.inference_count ?? 0,
    uptime_seconds: Number(d.uptime_seconds) || 0,
    request_count: Number(d.request_count) || 0,
    error_count: Number(d.error_count) || 0,
    tokens_per_sec: Number(d.tokens_per_sec) || 0,
    avg_latency_ms: Number(d.avg_latency_ms) || 0,
    p95_latency_ms: Number(d.p95_latency_ms) || 0,
    requests_per_minute: Number(d.requests_per_minute) || 0,
    total_tokens: Number(d.total_tokens) || 0,
    avg_tokens_per_request: Number(d.avg_tokens_per_request) || 0,
    cpu_percent: d.system?.cpu_percent != null ? Number(d.system.cpu_percent) : null,
    memory_percent: d.system?.memory_percent != null ? Number(d.system.memory_percent) : null,
    health_score: Number(healthScore.score) || 0,
    health_status: String(healthScore.status || d.status || 'unknown'),
    health_summary: String(d.status_message || ''),
    verdict: toVerdict(d.status),
    status_message: d.status_message ?? '',
    lifecycle: toLifecycle(d.lifecycle),
    diagnoses: [],
    num_parameters: d.num_parameters != null ? Number(d.num_parameters) : null,
    quantization: d.quantization ?? null,
    training_pool: d.training_pool ?? null,
    model_metrics: Array.isArray(d.model_metrics) ? d.model_metrics : [],
    model_events: Array.isArray(d.model_events) ? d.model_events : [],
    rate_violations: Array.isArray(d.rate_violations) ? d.rate_violations : [],
    health_history: Array.isArray(d.health_history) ? d.health_history : [],
    memory_history: Array.isArray(d.memory_history) ? d.memory_history : [],
    path_latencies: Array.isArray(d.path_latencies) ? d.path_latencies : [],
    recent_errors: Array.isArray(d.recent_errors) ? d.recent_errors : [],
  }
}

export const liveStatusStore = createStore<LiveStatusState>((set) => ({
  connectionStatus: 'connecting',
  health: null,
  healthLegacy: null,
  lastUpdate: null,
  failureCount: 0,
  lastError: null,
  ready: false,

  setConnectionStatus: (connectionStatus) =>
    set((s) => {
      if (s.connectionStatus !== connectionStatus) {
        trackEvent('connection_status_changed', { from: s.connectionStatus, to: connectionStatus })
        logStateEvent('connection_status_changed', {
          kind: 'connection',
          from: s.connectionStatus,
          to: connectionStatus,
        })
      }
      return { connectionStatus }
    }),
  setHealth: (health) =>
    set((s) => {
      const prev = s.health
      const prevStage = prev?.startup_stage ?? 'unknown'
      const nextStage = health.startup_stage ?? 'unknown'
      if (prevStage !== nextStage) {
        trackEvent('startup_stage_changed', { from: prevStage, to: nextStage })
        logStateEvent('startup_stage_changed', {
          kind: 'startup',
          from: prevStage,
          to: nextStage,
          data: {
            model_loaded: health.model_loaded,
            progress: health.startup_model_progress,
          },
        })
      }
      if ((prev?.model_loaded ?? false) !== health.model_loaded) {
        logStateEvent('health_model_loaded_changed', {
          kind: 'health',
          from: String(prev?.model_loaded ?? false),
          to: String(health.model_loaded),
          data: { model_type: health.model_type ?? undefined },
        })
      }
      return {
        health,
        lastUpdate: Date.now(),
        failureCount: 0,
        lastError: null,
        ready: s.ready || true,
      }
    }),
  setHealthLegacy: (healthLegacy) => set({ healthLegacy }),
  setFailureCount: (failureCount) => set({ failureCount }),
  incrementFailures: () => set((s) => ({ failureCount: s.failureCount + 1 })),
  setReady: (ready) => set({ ready }),
  reset: () =>
    set({
      connectionStatus: 'connecting',
      health: null,
      healthLegacy: null,
      lastUpdate: null,
      failureCount: 0,
      lastError: null,
      ready: false,
    }),
}))

/**
 * Subscribe to the live health SSE stream.
 * Call once at app root. The store updates automatically.
 */
export function initLiveStatus(): () => void {
  const store = liveStatusStore.getState()
  let fallbackTimer: ReturnType<typeof setInterval> | null = null
  let fallbackDelayTimer: ReturnType<typeof setTimeout> | null = null
  let _receivedHealthEvent = false
  let _stopped = false

  function startFallbackPoll() {
    if (fallbackTimer || _stopped) return
    const poll = async () => {
      if (_stopped) return
      try {
        const h = await systemController.getDetailedHealth()
        if (h && h !== null) {
          const hadFailures = liveStatusStore.getState().failureCount > 0
          liveStatusStore.getState().setHealthLegacy({
            status: 'healthy',
            model_loaded: h.model_loaded,
            model_type: h.model_type || '',
            summary: '',
            inference_count: h.inference_count,
            is_inferencing: h.inference?.is_inferencing,
          })
          liveStatusStore.getState().setConnectionStatus('connected')
          // Convert full detailed health to the live snapshot shape
          const snap = mapDetailedToSnapshot(h)
          liveStatusStore.getState().setHealth(snap)
          if (hadFailures) {
            logStateEvent('health_fallback_recovered', {
              kind: 'health',
              message: 'health_fallback_recovered connected',
            })
          }
        } else {
          const first = liveStatusStore.getState().failureCount === 0
          liveStatusStore.getState().setHealthLegacy('offline')
          liveStatusStore.getState().incrementFailures()
          if (first) {
            logStateEvent('health_fallback_empty', {
              kind: 'health',
              message: 'health_fallback_empty offline',
            })
          }
          escalateOffline()
          checkRevalidate()
        }
      } catch {
        const first = liveStatusStore.getState().failureCount === 0
        liveStatusStore.getState().setHealthLegacy('offline')
        liveStatusStore.getState().incrementFailures()
        if (first) {
          logStateEvent('health_fallback_error', {
            kind: 'health',
            message: 'health_fallback_error offline',
          })
        }
        escalateOffline()
        checkRevalidate()
      }
    }
    poll()
    fallbackTimer = setInterval(poll, FALLBACK_POLL_MS)
  }

  function stopFallbackPoll() {
    if (fallbackTimer) {
      clearInterval(fallbackTimer)
      fallbackTimer = null
    }
    if (fallbackDelayTimer) {
      clearTimeout(fallbackDelayTimer)
      fallbackDelayTimer = null
    }
  }

  function checkRevalidate() {
    const { failureCount } = liveStatusStore.getState()
    if (failureCount >= MAX_FAILURES_BEFORE_REVALIDATE) {
      // Health has failed N times in a row. Revalidate the client cache in
      // place rather than reloading the document: the SSE stream reconnects
      // with infinite backoff and the fallback poll keeps running, so the
      // old reload bought nothing but lost client state. Resetting the
      // counter makes this re-fire every N failures instead of every poll.
      logStateEvent('health_revalidate_threshold', {
        kind: 'health',
        message: `health_revalidate_threshold revalidated after ${MAX_FAILURES_BEFORE_REVALIDATE} consecutive failures`,
      })
      revalidateAll()
      liveStatusStore.getState().setConnectionStatus('connecting')
      liveStatusStore.getState().setFailureCount(0)
    }
  }

  /** First failure is a hiccup ('connecting'); the second consecutive one is
   *  a real drop ('offline') — the state the Retry UI and drop banner hang
   *  off. Called after every incrementFailures, before checkRevalidate (the
   *  threshold reset re-enters through 'connecting', which is honest: the
   *  cache was just revalidated and the next poll is a fresh probe). */
  function escalateOffline() {
    const { failureCount } = liveStatusStore.getState()
    liveStatusStore
      .getState()
      .setConnectionStatus(failureCount >= OFFLINE_ESCALATION_FAILURES ? 'offline' : 'connecting')
  }

  // Convert SSE envelope to our store shape
  function onHealthEvent(envelope: SSEEnvelope) {
    if (envelope.stream !== 'health') return
    _receivedHealthEvent = true
    stopFallbackPoll()
    const d = envelope.data as Partial<LiveHealthSnapshot>
    const stagedLoader = (d as unknown as Record<string, unknown>).startup_progress as
      StagedLoaderStatus | undefined
    // Hardening: very old / minimal snapshots omit every startup field, which
    // used to pin the StartupOverlay on "Connecting" forever. A loaded model
    // means startup finished — resolve to "background" (overlay-clearing).
    const rawStage = stagedLoader?.stage ?? d.startup_stage ?? 'unknown'
    const resolvedStage =
      rawStage === 'unknown' && Boolean(d.model_loaded) ? 'background' : rawStage
    const snap: LiveHealthSnapshot = {
      model_loaded: Boolean(d.model_loaded),
      model_loading: Boolean(d.model_loading),
      startup_stage: resolvedStage,
      startup_stage_value: stagedLoader?.stage_value ?? d.startup_stage_value ?? 0,
      startup_elapsed: stagedLoader?.elapsed_seconds ?? d.startup_elapsed ?? 0,
      startup_model_progress: stagedLoader?.model_progress ?? d.startup_model_progress ?? 0,
      startup_model_progress_message:
        stagedLoader?.model_progress_message ?? d.startup_model_progress_message ?? '',
      startup_hooks: stagedLoader?.hooks ?? d.startup_hooks ?? {},
      model_type: d.model_type ?? null,
      device: d.device ?? null,
      soul: d.soul ?? null,
      is_inferencing: Boolean(d.is_inferencing),
      inference_count: Number(d.inference_count) || 0,
      uptime_seconds: Number(d.uptime_seconds) || 0,
      request_count: Number(d.request_count) || 0,
      error_count: Number(d.error_count) || 0,
      tokens_per_sec: Number(d.tokens_per_sec) || 0,
      avg_latency_ms: Number(d.avg_latency_ms) || 0,
      p95_latency_ms: Number(d.p95_latency_ms) || 0,
      requests_per_minute: Number(d.requests_per_minute) || 0,
      total_tokens: Number(d.total_tokens) || 0,
      avg_tokens_per_request: Number(d.avg_tokens_per_request) || 0,
      cpu_percent: d.cpu_percent != null ? Number(d.cpu_percent) : null,
      memory_percent: d.memory_percent != null ? Number(d.memory_percent) : null,
      health_score: Number(d.health_score) || 0,
      health_status: String(d.health_status || 'unknown'),
      health_summary: String(d.health_summary || ''),
      // The stream now carries the same verdict /health answers. Reading it
      // here is what lets the dot and badge stop declaring health from a
      // score computed on counters that a booting server has not produced.
      verdict: toVerdict((d as unknown as Record<string, unknown>).status ?? d.verdict),
      status_message: String(d.status_message || ''),
      lifecycle: toLifecycle(d.lifecycle),
      diagnoses: Array.isArray(d.diagnoses)
        ? (d.diagnoses as Array<{
            check: string
            severity: string
            score: number
            message: string
          }>)
        : [],
      num_parameters: d.num_parameters != null ? Number(d.num_parameters) : null,
      quantization: d.quantization ?? null,
      training_pool: d.training_pool ?? null,
      model_metrics: Array.isArray(d.model_metrics)
        ? (d.model_metrics as Array<{
            model: string
            count: number
            total_tokens: number
            tokens_per_sec: number
            avg_tokens: number
          }>)
        : [],
      model_events: Array.isArray(d.model_events)
        ? (d.model_events as Array<{ type: string; model: string; detail: string; ts: number }>)
        : [],
      rate_violations: Array.isArray(d.rate_violations)
        ? (d.rate_violations as Array<{ path: string; count: number; limit: number; ts: number }>)
        : [],
      health_history: Array.isArray(d.health_history)
        ? (d.health_history as Array<{ score: number; status: string; ts: number }>)
        : [],
      memory_history: Array.isArray(d.memory_history)
        ? (d.memory_history as Array<{
            rss_mb: number
            virtual_mb: number
            system_percent: number
            ts: number
          }>)
        : [],
      path_latencies: Array.isArray(d.path_latencies)
        ? (d.path_latencies as Array<{
            path: string
            avg_ms: number
            count: number
            p95_ms: number
          }>)
        : [],
      recent_errors: Array.isArray(d.recent_errors)
        ? (d.recent_errors as Array<{
            path: string
            method: string
            status: number
            message: string
            error_type: string
            ts: number
          }>)
        : [],
    }
    liveStatusStore.getState().setHealth(snap)

    // Also update legacy shape for backward compat
    const legacy: HealthStatus = {
      status: snap.health_status,
      model_loaded: snap.model_loaded,
      model_type: snap.model_type || '',
      summary: snap.health_summary,
      inference_count: snap.inference_count,
      is_inferencing: snap.is_inferencing,
    }
    liveStatusStore.getState().setHealthLegacy(legacy)
    liveStatusStore.getState().setConnectionStatus('connected')
  }

  function onError(_err: Error) {
    liveStatusStore.getState().incrementFailures()
    escalateOffline()
    logStateEvent('sse_error', {
      kind: 'sse',
      message: `sse_error ${_err?.message ?? 'stream failed'}`,
      data: { message: _err?.message ?? 'stream failed' },
    })
    checkRevalidate()
  }

  function onOpen() {
    // Reconnect, not fresh boot: keep the last health snapshot — wiping it
    // flashed an empty "No model" through every SSE reconnect — but clear
    // the failure tally, the stream is up again.
    liveStatusStore.getState().setFailureCount(0)
    liveStatusStore.getState().setConnectionStatus('connected')
    logStateEvent('sse_open', { kind: 'sse', message: 'sse_open connected' })
  }

  function onClose() {
    if (_stopped) return
    // SSE disconnected — start fallback poll
    liveStatusStore.getState().setConnectionStatus('connecting')
    logStateEvent('sse_close', { kind: 'sse', message: 'sse_close → fallback poll' })
    stopFallbackPoll()
    startFallbackPoll()
  }

  // Try SSE first, fallback to poll immediately if it fails
  const stream = createSSEStream({
    url: '/health/stream',
    onEvent: onHealthEvent,
    onOpen,
    onClose,
    onError,
    reconnect: true,
    maxReconnects: Infinity,
    baseReconnectMs: 3000,
    maxReconnectMs: 15_000,
  })

  stream.start()

  // Start the fallback poll only if the SSE stream hasn't delivered a health
  // snapshot within one poll interval (grace period) — avoids a duplicate
  // /health/detailed request on every mount while the SSE stream is healthy.
  fallbackDelayTimer = setTimeout(() => {
    fallbackDelayTimer = null
    if (!_receivedHealthEvent) startFallbackPoll()
  }, FALLBACK_POLL_MS)

  return () => {
    _stopped = true
    stream.stop()
    stopFallbackPoll()
  }
}

/**
 * React hook — returns live server status.
 * Subscribes to the Zustand store and re-renders on changes.
 */
export function useLiveStatus() {
  const connectionStatus = useLiveStatusStore((s) => s.connectionStatus)
  const health = useLiveStatusStore((s) => s.health)
  const healthLegacy = useLiveStatusStore((s) => s.healthLegacy)
  const lastUpdate = useLiveStatusStore((s) => s.lastUpdate)
  const failureCount = useLiveStatusStore((s) => s.failureCount)
  const ready = useLiveStatusStore((s) => s.ready)

  return {
    /** SSE connection status */
    connectionStatus,
    /** Full live health snapshot (from SSE) */
    health,
    /** Legacy HealthStatus shape for backward compat */
    healthLegacy,
    /** When the last health update arrived */
    lastUpdate,
    /** Consecutive failures */
    failureCount,
    /** Whether the server is reachable */
    connected: connectionStatus === 'connected',
    /** Whether SSE is actively streaming */
    live: connectionStatus === 'connected' && health !== null,
    /** True once health endpoint first responds — gates feature polling hooks */
    ready,
    /** Current startup stage (init/critical/ready/background) */
    startupStage: health?.startup_stage ?? 'unknown',
    /** Elapsed seconds since startup began */
    startupElapsed: health?.startup_elapsed ?? 0,
    /** Model load progress (0.0 to 1.0) */
    startupModelProgress: health?.startup_model_progress ?? 0,
    /** Model load progress message */
    startupModelProgressMessage: health?.startup_model_progress_message ?? '',
    /** Startup hook statuses */
    startupHooks: health?.startup_hooks ?? {},
  }
}

/**
 * Convenience hook — returns true once the server's health endpoint first responds.
 * Use this to gate feature polling hooks that would otherwise 404 during startup.
 */
export function useApiReady(): boolean {
  return useLiveStatusStore((s) => s.ready)
}

// Re-export the store selector for non-hook usage
import { useStore } from 'zustand'

function useLiveStatusStore<T>(selector: (s: LiveStatusState) => T): T {
  return useStore(liveStatusStore, selector)
}

export { useLiveStatusStore }

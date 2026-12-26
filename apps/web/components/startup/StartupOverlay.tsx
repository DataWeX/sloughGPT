'use client'
import { notify } from '@/lib/notify'

import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useLiveStatus, type HookStatus } from '@/hooks/useLiveStatus'
import { Check, Loader2, X } from 'lucide-react'
import { BrandMark } from '@/components/brand/BrandMark'
import { discoveredRoutes } from '@/vite/routes'
import { FEATURE_COMPONENTS, HOOK_LABELS, STAGE_LABELS, STAGE_ORDER } from './startup-labels'
import { probeBackendAndRevalidate } from '@/lib/backend-retry'
import { logStateEvent } from '@/lib/state-events'
import { cn } from '@/lib/utils'

const STUCK_TIMEOUT_MS = 8_000

// No-progress bound for the whole boot path: any stage transition or model-%
// advance restarts the clock (see progressKey below).
const STALL_TIMEOUT_MS = 20_000

/** Fade-out duration before a dismissed overlay unmounts (single exit path). */
const OVERLAY_FADE_MS = 600

type ComponentStatus = 'pending' | 'running' | 'ok' | 'error' | 'timeout'

// Explicit module-load state — a queued module is NOT loading (only
// FEATURE_CONCURRENCY run at once), so the UI must not spin for all of them.
type FeatureState = 'queued' | 'loading' | 'ok' | 'error' | 'skipped'

const FEATURE_LOAD_TIMEOUT_MS = 3_000
const FEATURE_CONCURRENCY = 2
/** Preloads start at browser idle (bounded), never competing with first paint. */
const FEATURE_IDLE_TIMEOUT_MS = 1_500

/**
 * Preload every feature's route module like boot work, not a firehose:
 * at most FEATURE_CONCURRENCY loads in flight, one underlying load per
 * path (Chat/Talk share a module), each bounded by a timeout, and skipped
 * entirely on constrained connections (Save-Data / slow-2g / 2g).
 * States land via `onState`.
 */
async function preloadFeatureModules(
  isCancelled: () => boolean,
  onState: (id: string, state: Exclude<FeatureState, 'queued'>) => void,
): Promise<void> {
  const connection = (
    navigator as Navigator & { connection?: { saveData?: boolean; effectiveType?: string } }
  ).connection
  const constrained =
    connection?.saveData === true ||
    connection?.effectiveType === 'slow-2g' ||
    connection?.effectiveType === '2g'
  if (constrained) {
    for (const feature of FEATURE_COMPONENTS) onState(feature.id, 'skipped')
    return
  }

  const byPath = new Map<string, Promise<unknown>>()
  const loadPath = (path: string): Promise<unknown> => {
    let pending = byPath.get(path)
    if (!pending) {
      const route = discoveredRoutes.find((r) => r.path === path)
      pending = route ? route.load() : Promise.reject(new Error(`No discovered route for ${path}`))
      byPath.set(path, pending)
    }
    return pending
  }

  let cursor = 0
  const worker = async (): Promise<void> => {
    while (!isCancelled() && cursor < FEATURE_COMPONENTS.length) {
      const feature = FEATURE_COMPONENTS[cursor++]
      // Explicit transition queued → loading, so the row spins only while
      // its module is actually in flight.
      if (!isCancelled()) onState(feature.id, 'loading')
      let timer: ReturnType<typeof setTimeout> | undefined
      try {
        await Promise.race([
          loadPath(feature.path),
          new Promise((_, reject) => {
            timer = setTimeout(
              () => reject(new Error(`Feature load timed out: ${feature.path}`)),
              FEATURE_LOAD_TIMEOUT_MS,
            )
          }),
        ])
        if (!isCancelled()) onState(feature.id, 'ok')
      } catch {
        if (!isCancelled()) onState(feature.id, 'error')
      } finally {
        if (timer) clearTimeout(timer)
      }
    }
  }
  await Promise.all(Array.from({ length: FEATURE_CONCURRENCY }, () => worker()))
}

function StatusIcon({ status }: { status: ComponentStatus }) {
  if (status === 'ok') return <Check aria-hidden className="h-3 w-3 shrink-0 text-primary" />
  if (status === 'running')
    return (
      <Loader2
        aria-hidden
        className="h-3 w-3 shrink-0 animate-spin text-primary motion-reduce:animate-none"
      />
    )
  if (status === 'error' || status === 'timeout')
    return <X aria-hidden className="h-3 w-3 shrink-0 text-destructive" />
  return <span aria-hidden className="h-1.5 w-1.5 shrink-0 rounded-full bg-muted-foreground/30" />
}

// Rows are memoized on PRIMITIVE props (status string, duration number), so
// one hook/feature transitioning re-renders only its own row — not the list.
const HookRow = memo(function HookRow({
  name,
  status,
  durationSeconds,
}: {
  name: string
  status: HookStatus['status']
  durationSeconds: number
}) {
  return (
    <li className="flex items-center gap-2 text-[11px]">
      <StatusIcon status={status} />
      <span
        className={
          status === 'ok'
            ? 'text-muted-foreground'
            : status === 'running'
              ? 'text-foreground'
              : 'text-muted-foreground/70'
        }
      >
        {HOOK_LABELS[name] ?? name}
      </span>
      {status === 'ok' && durationSeconds > 0 && (
        <span className="ml-auto font-mono text-muted-foreground/70">{durationSeconds}s</span>
      )}
      {status === 'running' && <span className="ml-auto text-muted-foreground/70">loading…</span>}
    </li>
  )
})

const FeatureRow = memo(function FeatureRow({
  label,
  state,
}: {
  label: string
  state: FeatureState
}) {
  return (
    <li className="flex items-center gap-2 text-[11px]">
      <StatusIcon
        status={
          state === 'ok'
            ? 'ok'
            : state === 'error'
              ? 'error'
              : state === 'loading'
                ? 'running'
                : 'pending'
        }
      />
      <span
        className={
          state === 'ok'
            ? 'text-muted-foreground'
            : state === 'error'
              ? 'text-destructive'
              : state === 'loading'
                ? 'text-foreground'
                : 'text-muted-foreground/70'
        }
      >
        {label}
      </span>
      {state === 'loading' && <span className="ml-auto text-muted-foreground/70">loading…</span>}
      {state === 'queued' && <span className="ml-auto text-muted-foreground/70">queued</span>}
      {state === 'skipped' && <span className="ml-auto text-muted-foreground/70">skipped</span>}
      {state === 'error' && <span className="ml-auto text-destructive">failed</span>}
    </li>
  )
})

/**
 * App-shaped skeleton ghosted underneath the status card — startup reads as
 * the app arriving, not a void. Geometry comes from the SAME CSS custom
 * properties AppLayout uses (`--sidebar-width` at lg+, `--app-mobile-header-h`
 * below lg, see globals.css), so the ghost matches the real shell and cannot
 * drift from it. Memoized: pure decoration must not re-render on every
 * live-status tick the parent receives.
 */
const StartupSkeleton = memo(function StartupSkeleton() {
  return (
    <div aria-hidden className="absolute inset-0 flex bg-background">
      <div className="hidden w-[var(--sidebar-width)] shrink-0 flex-col gap-2 border-r border-border/50 p-4 lg:flex">
        <div className="mb-3 h-9 w-9 rounded-xl bg-muted-foreground/30" />
        {[100, 80, 90, 70, 85].map((w, i) => (
          <div key={i} className="h-8 rounded-lg bg-muted/60" style={{ width: `${w}%` }} />
        ))}
      </div>
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-[var(--app-mobile-header-h)] items-center gap-3 border-b border-border/50 px-4 lg:hidden">
          <div className="h-4 w-32 rounded bg-muted/70" />
          <div className="ml-auto h-7 w-20 rounded-full bg-muted/60" />
        </div>
        <div className="flex-1 space-y-3 p-4">
          <div className="h-5 w-1/3 rounded bg-muted/70" />
          <div className="grid gap-3 sm:grid-cols-3">
            {[0, 1, 2].map((i) => (
              <div key={i} className="h-28 rounded-xl border border-border/50 bg-muted/30" />
            ))}
          </div>
        </div>
      </div>
    </div>
  )
})

export function StartupOverlay() {
  const {
    startupStage,
    startupModelProgress,
    startupModelProgressMessage,
    startupHooks,
    startupElapsed,
    connected,
  } = useLiveStatus()
  const [visible, setVisible] = useState(true)
  const [fadeOut, setFadeOut] = useState(false)
  const [showDetails, setShowDetails] = useState(false)
  const [stuck, setStuck] = useState(false)

  // ONE exit path: every dismissal (ready, stall watchdog, Continue anyway)
  // goes through dismissOverlay — fade now, unmount after OVERLAY_FADE_MS,
  // rescheduling cancels the pending hide instead of stacking timers. The
  // timer lives in a ref, deliberately NOT tied to any effect cleanup: once
  // dismissal begins it completes even if boot state changes during the fade.
  const dismissTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const dismissOverlay = useCallback(() => {
    setFadeOut(true)
    if (dismissTimerRef.current) clearTimeout(dismissTimerRef.current)
    dismissTimerRef.current = setTimeout(() => setVisible(false), OVERLAY_FADE_MS)
  }, [])
  useEffect(
    () => () => {
      if (dismissTimerRef.current) clearTimeout(dismissTimerRef.current)
    },
    [],
  )

  // ONE recovery path: probe first, never reload — a reload under a down
  // backend looped (reload → fail → overlay → Retry → reload) and threw away
  // client state when it succeeded. Used by the stuck Retry button and the
  // stall banner action alike.
  const retryProbe = useCallback(() => {
    logStateEvent('overlay_retry', {
      kind: 'overlay',
      message: 'overlay_retry probe requested',
      data: { stage: startupStage },
    })
    void probeBackendAndRevalidate()
  }, [startupStage])

  const stageIndex = STAGE_ORDER.indexOf(startupStage)
  const isReady = startupStage === 'background' || startupStage === 'ready'
  // Boot-progress identity: any stage transition or model-% change restarts the
  // stall clock. Mere health updates do NOT count — a wedged backend that keeps
  // answering with a stuck stage must still trip the watchdog.
  const progressKey = `${startupStage}:${startupModelProgress}`
  // Model-load progress is a sub-step, not a stage: the loader pins it to 1.0
  // ("Model loaded successfully") while the stage machine can still be sitting
  // on `ready`/`background`. Headline, bar and detail row must agree, so once
  // the weights are in memory the headline reads "Ready" instead of claiming
  // the model is still loading — or that we are "Almost ready" at 100%.
  const modelLoaded = startupModelProgress >= 1
  const stageLabel = modelLoaded ? 'Ready' : STAGE_LABELS[startupStage] || 'Starting up'

  useEffect(() => {
    logStateEvent('overlay_shown', {
      kind: 'overlay',
      message: `overlay_shown stage=${startupStage}`,
      data: { stage: startupStage },
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Stuck-connecting watchdog: stage never leaves "unknown" (no health payload).
  useEffect(() => {
    if (isReady || stageIndex >= 0) {
      setStuck(false)
      return
    }
    const timer = setTimeout(() => {
      setStuck(true)
      logStateEvent('overlay_stuck', {
        kind: 'overlay',
        message: `overlay_stuck stage=${startupStage} after ${STUCK_TIMEOUT_MS}ms`,
        data: { stage: startupStage, timeout_ms: STUCK_TIMEOUT_MS },
      })
    }, STUCK_TIMEOUT_MS)
    return () => clearTimeout(timer)
  }, [isReady, stageIndex, startupStage])

  // Stall watchdog: no boot progress for STALL_TIMEOUT_MS. The stuck watchdog
  // above only covers an unknown stage — a wedged backend that already reported
  // a known stage would otherwise pin this overlay forever with no exit (the
  // "boot overlay never dismissed" journey blocker). Force-dismiss into
  // degraded mode and surface the one global banner (deduped by key) with a
  // Retry action.
  useEffect(() => {
    if (!visible || isReady) return
    const timer = setTimeout(() => {
      logStateEvent('overlay_timeout', {
        kind: 'overlay',
        message: `overlay_timeout no progress for ${STALL_TIMEOUT_MS}ms key=${progressKey}`,
        data: { progress_key: progressKey, timeout_ms: STALL_TIMEOUT_MS },
      })
      notify.banner({
        key: 'backend-connection',
        tone: 'warning',
        title: 'Backend not responding',
        message: 'The server did not respond in time — the app is running in degraded mode.',
        action: {
          label: 'Retry',
          onAction: retryProbe,
        },
      })
      // Via the one exit path; its timer is ref-owned, not effect-owned, so
      // the dismissal completes even if progress arrives during the fade.
      dismissOverlay()
    }, STALL_TIMEOUT_MS)
    return () => clearTimeout(timer)
  }, [visible, isReady, progressKey, dismissOverlay, retryProbe])

  useEffect(() => {
    if (isReady && connected) {
      logStateEvent('overlay_hidden', {
        kind: 'overlay',
        message: `overlay_hidden stage=${startupStage}`,
        data: { stage: startupStage },
      })
      dismissOverlay()
    }
  }, [isReady, connected, startupStage, dismissOverlay])

  // Feature components: preload each feature's route module once at boot and
  // track its real load state — the app's features checked the same way the
  // backend hooks are, and shown loading in the card. (Hooks before the
  // early return below — order must be stable across renders.)
  const [featureStates, setFeatureStates] = useState<Record<string, FeatureState>>({})
  useEffect(() => {
    let cancelled = false
    // Start at browser idle (bounded by FEATURE_IDLE_TIMEOUT_MS): chunk
    // fetch+parse must not compete with first paint / the health stream.
    // Fallback where requestIdleCallback is unavailable: next macrotask.
    let idleId: number | undefined
    let timer: ReturnType<typeof setTimeout> | undefined
    const start = () => {
      if (cancelled) return
      void preloadFeatureModules(
        () => cancelled,
        (id, state) => {
          if (!cancelled) setFeatureStates((prev) => ({ ...prev, [id]: state }))
        },
      )
    }
    const ric = (
      window as unknown as {
        requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number
        cancelIdleCallback?: (id: number) => void
      }
    ).requestIdleCallback
    if (ric) {
      idleId = ric.call(window, start, { timeout: FEATURE_IDLE_TIMEOUT_MS })
    } else {
      timer = setTimeout(start, 0)
    }
    return () => {
      cancelled = true
      if (idleId !== undefined) window.cancelIdleCallback?.(idleId)
      if (timer) clearTimeout(timer)
    }
  }, [])

  // Memoized derivations: health pushes re-render this overlay every few
  // seconds, but hook/feature lists only change when their source does.
  const { allHooks, hooksReady, completedHooks } = useMemo(() => {
    const all = Object.values(startupHooks)
    return {
      allHooks: all,
      hooksReady: all.filter((h) => h.status === 'ok').length,
      // Timing breakdown — ALL completed hooks, slowest first (collapsed by
      // default, so completeness costs the glance nothing).
      completedHooks: all
        .filter((h: HookStatus) => h.status === 'ok' && h.duration_seconds > 0)
        .sort((a: HookStatus, b: HookStatus) => b.duration_seconds - a.duration_seconds),
    }
  }, [startupHooks])
  const featuresSettled = useMemo(
    () =>
      FEATURE_COMPONENTS.filter((f) => {
        const s = featureStates[f.id] ?? 'queued'
        return s === 'ok' || s === 'error' || s === 'skipped'
      }).length,
    [featureStates],
  )

  if (!visible) return null

  const isIndeterminate = stageIndex < 0 && startupModelProgress <= 0
  const progress =
    startupModelProgress > 0
      ? startupModelProgress
      : stageIndex >= 0
        ? (stageIndex + 1) / STAGE_ORDER.length
        : 0.1
  const progressPct = Math.min(100, Math.round(progress * 100))

  // App-module summary for the section header: settled = ok/error/skipped
  // (count memoized above; the % is a single division, computed here).
  const featureStateOf = (id: string): FeatureState => featureStates[id] ?? 'queued'
  const featuresPct =
    FEATURE_COMPONENTS.length > 0
      ? Math.round((featuresSettled / FEATURE_COMPONENTS.length) * 100)
      : 100

  // Ambient, not modal: the layer is translucent and click-through, so the
  // shell underneath stays visible AND interactive for the whole boot — the
  // overlay informs, it does not gate. Its own controls opt back in with
  // pointer-events-auto (Retry / Show timing); the ready path still fades it
  // away so it never lingers over a booted app.
  const overlayClassName = cn(
    'fixed inset-0 z-[9999] flex flex-col items-center justify-center bg-background/60 backdrop-blur-sm transition-opacity duration-500 motion-reduce:transition-none pointer-events-none',
    fadeOut ? 'opacity-0' : 'opacity-100',
  )

  // Contained panel: startup reads as a card over the (visible) shell, not a
  // full-screen takeover — the app underneath stays legible while booting.
  const panelClassName =
    'flex w-72 max-w-[calc(100vw-2rem)] max-h-[calc(100vh-4rem)] overflow-y-auto flex-col items-center rounded-2xl border border-border/60 bg-card/90 px-6 py-7 shadow-2xl shadow-black/30 backdrop-blur-md'

  // "Stuck" is its own variant, not an extra row bolted onto the startup UI.
  // A no-response screen must not also claim progress, so the bar, the detail
  // row and the stage dots stay out of it: logo -> status -> one action.
  if (stuck) {
    return (
      <div className={overlayClassName}>
        <div className={panelClassName}>
          <div className="mb-6">
            <BrandMark className="h-12 w-12 rounded-2xl text-base font-bold shadow-lg shadow-primary/20" />
          </div>

          <h2 className="text-[14px] font-semibold text-foreground mb-3">Still connecting</h2>

          {/* Centred column with a readable measure: the warning wraps to two
            lines under the status instead of stretching edge-to-edge with the
            action pinned to the far side of the screen. */}
          <div role="alert" className="flex flex-col items-center gap-4">
            <p className="max-w-[20rem] text-[11px] leading-relaxed text-muted-foreground/70 text-center">
              No response from the server yet — check that the backend is running
            </p>
            <button
              type="button"
              onClick={retryProbe}
              className="pointer-events-auto px-4 py-1.5 rounded-full bg-primary text-primary-foreground text-[12px] font-medium transition-all duration-200 hover:bg-primary/90 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-background"
            >
              Retry
            </button>
          </div>

          <span className="sr-only" role="status">
            Still connecting — no response from the server
          </span>
        </div>
      </div>
    )
  }

  return (
    <div className={overlayClassName}>
      {/* App-shaped skeleton: the shell being booted, ghosted underneath the
          status card — startup reads as the app arriving, not a void. */}
      <StartupSkeleton />
      <div className={panelClassName}>
        {/* Logo + wordmark */}
        <div className="mb-6 flex flex-col items-center">
          <BrandMark className="h-12 w-12 rounded-2xl text-base font-bold shadow-lg shadow-primary/20" />
          <p className="mt-3 text-sm font-semibold tracking-wide text-foreground">SloughGPT</p>
        </div>

        {/* Stage label — with the real model-load % in the headline when known */}
        <h2 className="text-[14px] font-semibold text-foreground mb-6">
          {stageLabel}
          {!isIndeterminate && startupModelProgress > 0 && (
            <span className="text-muted-foreground/70">
              {' '}
              · {Math.round(startupModelProgress * 100)}%
            </span>
          )}
        </h2>
        <p className="-mt-4 mb-4 max-w-48 text-center text-[11px] leading-relaxed text-muted-foreground/70">
          {startupElapsed >= 10
            ? 'Still starting — you can continue anyway; features enable as services come up.'
            : 'Usually a few seconds — the app opens as core services come up.'}
        </p>

        {/* Progress bar */}
        <div
          role="progressbar"
          aria-label="Startup progress"
          aria-valuemin={0}
          aria-valuemax={100}
          {...(isIndeterminate ? {} : { 'aria-valuenow': progressPct })}
          className="w-48 h-1 rounded-full bg-primary/20 overflow-hidden mb-3"
        >
          {isIndeterminate ? (
            <div className="sl-bar-shimmer h-full w-1/3 rounded-full bg-primary" />
          ) : (
            <div
              className="h-full rounded-full bg-primary transition-all duration-300 ease-out"
              style={{ width: `${progressPct}%` }}
            />
          )}
        </div>

        {/* Progress details */}
        <div
          className="flex items-center gap-2 text-[11px] text-muted-foreground/70 mb-4"
          aria-live="polite"
        >
          {startupModelProgressMessage && (
            <span className="max-w-48 truncate">{startupModelProgressMessage}</span>
          )}
          {startupElapsed > 0 && <span className="font-mono">{startupElapsed.toFixed(1)}s</span>}
        </div>

        {/* Stuck-connecting recovery lives in its own variant above — a
          "no response" screen renders status + action only. */}

        {/* Component checklist — every checked component and its live state */}
        {allHooks.length > 0 && (
          <div className="mb-4 w-48">
            <div className="mb-1.5 flex items-baseline justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-muted-foreground/70 uppercase">
                Backend components
              </span>
              <span className="font-mono text-[11px] text-muted-foreground/70">
                {hooksReady}/{allHooks.length} ready
              </span>
            </div>
            <ul aria-label="Components" className="space-y-1">
              {allHooks.map((hook: HookStatus) => (
                <HookRow
                  key={hook.name}
                  name={hook.name}
                  status={hook.status}
                  durationSeconds={hook.duration_seconds}
                />
              ))}
            </ul>
          </div>
        )}

        {/* App modules — feature route modules preload-checked at boot.
            Header carries the settled count + bar, so progress reads at a
            glance without scanning every row. */}
        <div className="mb-4 w-48">
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className="text-[11px] font-semibold tracking-wider text-muted-foreground/70 uppercase">
              App modules
            </span>
            <span className="font-mono text-[11px] text-muted-foreground/70" aria-live="polite">
              {featuresSettled} of {FEATURE_COMPONENTS.length} loaded
            </span>
          </div>
          <div
            role="progressbar"
            aria-label="App modules loading"
            aria-valuemin={0}
            aria-valuemax={FEATURE_COMPONENTS.length}
            aria-valuenow={featuresSettled}
            className="mb-2 h-1 overflow-hidden rounded-full bg-primary/20"
          >
            <div
              className="h-full rounded-full bg-primary transition-all duration-300 ease-out motion-reduce:transition-none"
              style={{ width: `${featuresPct}%` }}
            />
          </div>
          <ul aria-label="Features" className="space-y-1">
            {FEATURE_COMPONENTS.map((feature) => (
              <FeatureRow
                key={feature.id}
                label={feature.label}
                state={featureStateOf(feature.id)}
              />
            ))}
          </ul>
        </div>

        {/* Own controls: timing details + the always-available exit — the
            overlay informs, it never traps the operator on a slow boot. */}
        <div className="mb-4 flex items-center gap-4">
          {completedHooks.length > 0 && (
            <button
              type="button"
              onClick={() => setShowDetails(!showDetails)}
              className="pointer-events-auto text-[11px] text-muted-foreground/70 hover:text-muted-foreground transition-colors"
            >
              {showDetails ? 'Hide details' : `Show timing (${completedHooks.length})`}
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              logStateEvent('overlay_dismissed', {
                kind: 'overlay',
                message: `overlay_dismissed stage=${startupStage} user continue`,
                data: { stage: startupStage },
              })
              dismissOverlay()
            }}
            className="pointer-events-auto rounded-sm text-[11px] text-muted-foreground/70 transition-colors hover:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            Continue anyway
          </button>
        </div>

        {showDetails && completedHooks.length > 0 && (
          <div className="w-48 space-y-1 mb-4">
            {completedHooks.map((hook: HookStatus) => (
              <div key={hook.name} className="flex items-center justify-between text-[11px]">
                <span className="text-muted-foreground truncate">
                  {HOOK_LABELS[hook.name] ?? hook.name}
                </span>
                <span className="text-muted-foreground/70 font-mono ml-2">
                  {hook.duration_seconds}s
                </span>
              </div>
            ))}
          </div>
        )}

        {/* Stage checklist — named rows, not bare dots: what is done, what
            is running, what is next, readable at a glance. */}
        <div role="group" aria-label="Startup stages" className="flex w-48 flex-col gap-1.5">
          {STAGE_ORDER.map((stage, i) => {
            const state =
              stageIndex < 0
                ? 'unknown'
                : i < stageIndex
                  ? 'done'
                  : i === stageIndex
                    ? 'active'
                    : 'pending'
            const stateLabel =
              state === 'done'
                ? 'done'
                : state === 'active'
                  ? 'active'
                  : state === 'unknown'
                    ? 'connecting'
                    : 'pending'
            return (
              <div key={stage} className="flex items-center gap-2">
                <div
                  role="img"
                  aria-label={`Stage ${i + 1} of ${STAGE_ORDER.length}: ${STAGE_LABELS[stage]} (${stateLabel})`}
                  className={cn(
                    'w-1.5 h-1.5 shrink-0 rounded-full transition-all duration-300',
                    state === 'done' && 'bg-primary',
                    state === 'active' && 'bg-primary scale-125 sl-dot-pulse',
                    state === 'pending' && 'bg-muted-foreground/30',
                    state === 'unknown' && 'bg-primary/60 sl-dot-wave',
                  )}
                  style={state === 'unknown' ? { animationDelay: `${i * 0.15}s` } : undefined}
                />
                <span
                  className={cn(
                    'text-[11px]',
                    state === 'done' && 'text-muted-foreground',
                    state === 'active' && 'text-foreground',
                    (state === 'pending' || state === 'unknown') && 'text-muted-foreground/70',
                  )}
                >
                  {STAGE_LABELS[stage]}
                </span>
                {state === 'done' && <Check aria-hidden className="ml-auto h-3 w-3 text-primary" />}
              </div>
            )
          })}
        </div>
        <span className="sr-only" role="status">
          {modelLoaded
            ? 'Ready'
            : stageIndex < 0
              ? 'Connecting'
              : `Stage ${stageIndex + 1} of ${STAGE_ORDER.length}: ${STAGE_LABELS[startupStage]}`}
        </span>
      </div>
    </div>
  )
}

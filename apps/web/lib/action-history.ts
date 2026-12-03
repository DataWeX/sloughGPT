/**
 * action-history — a bounded, durable record of what the UI and the server
 * told the user, so "what happened an hour ago / before the reload?" has an
 * answer after the toast is gone and the banner is dismissed.
 *
 * Card 20261115_133512. This module only RECORDS; it is not a second event
 * path. The three live tiers keep their behaviour exactly:
 *
 *   toast   → transient confirmation   (notify.toast)
 *   banner  → journey blocker          (notify.banner)
 *   process → live dock entry          (notify.process)
 *
 * Two sources, one list, each row tagged so a user can tell "the server did
 * this" from "this browser told me":
 *
 *   local  — this browser's toasts/banners/process events, persisted in
 *            localStorage (survives reload; per-browser, not per-user-account)
 *   server — the API's durable action log (/dashboard/events, backed by
 *            EventBuffer → data/logs/action-events.jsonl, survives restarts)
 *
 * Retention is explicit: cap N, drop oldest. Nothing here grows unbounded.
 */

import { useSyncExternalStore } from 'react'

export type ActionTone = 'success' | 'error' | 'warning' | 'info'

export type ActionSource = 'server' | 'local'

export interface ActionEvent {
  id: string
  /** Epoch milliseconds (server seconds are converted on merge). */
  ts: number
  /** Producer tag: TOAST / BANNER / PROCESS, or the server's own category. */
  category: string
  message: string
  tone: ActionTone
  source: ActionSource
  /** Collapsed raw detail (verbose toast text, server payload, …). */
  detail?: string
}

/** localStorage slot — versioned so a shape change can be migrated/dropped. */
export const ACTION_HISTORY_KEY = 'slo.action-history.v1'

/** Bounded retention: 200 one-liners, oldest dropped first. */
export const ACTION_HISTORY_LIMIT = 200

/** Dedupe window for repeat announcements of the same message (ms). */
const DEDUPE_WINDOW_MS = 2000

const EMPTY: ActionEvent[] = []

/* ── storage (guarded: SSR, private mode, quota all degrade to memory) ── */

function storage(): Storage | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return null
    return window.localStorage
  } catch {
    return null
  }
}

function isActionEvent(value: unknown): value is ActionEvent {
  if (typeof value !== 'object' || value === null) return false
  const v = value as Record<string, unknown>
  return (
    typeof v.id === 'string' &&
    typeof v.ts === 'number' &&
    typeof v.category === 'string' &&
    typeof v.message === 'string' &&
    typeof v.tone === 'string' &&
    (v.source === 'server' || v.source === 'local')
  )
}

let cache: ActionEvent[] | null = null
const listeners = new Set<() => void>()

function notifyListeners(): void {
  for (const listener of listeners) listener()
}

function persist(next: ActionEvent[]): void {
  cache = next
  const store = storage()
  if (store) {
    try {
      store.setItem(ACTION_HISTORY_KEY, JSON.stringify(next))
    } catch {
      // Quota / private mode: the in-memory ring still serves this session.
    }
  }
  notifyListeners()
}

/** The recorded local history, newest first. Stable reference until write. */
export function readActionHistory(): ActionEvent[] {
  if (cache !== null) return cache
  const store = storage()
  if (!store) {
    cache = EMPTY
    return cache
  }
  try {
    const raw = store.getItem(ACTION_HISTORY_KEY)
    const parsed: unknown = raw ? JSON.parse(raw) : []
    cache = Array.isArray(parsed) ? parsed.filter(isActionEvent) : EMPTY
  } catch {
    cache = EMPTY
  }
  return cache
}

export interface RecordActionInput {
  category: string
  message: string
  tone?: ActionTone
  detail?: string
}

/**
 * Record one local action. Returns the stored event (or the event it was
 * deduped against). A repeat of the same message inside the dedupe window
 * does not add a second row — a re-announcement is still one thing happening.
 */
export function recordAction(input: RecordActionInput): ActionEvent {
  const now = Date.now()
  const history = readActionHistory()
  const duplicate = history.find(
    (e) => e.source === 'local' && e.message === input.message && now - e.ts < DEDUPE_WINDOW_MS,
  )
  if (duplicate) return duplicate

  const event: ActionEvent = {
    id: `local_${now}_${Math.random().toString(36).slice(2, 8)}`,
    ts: now,
    category: input.category,
    message: input.message,
    tone: input.tone ?? inferTone(input.category, input.message),
    source: 'local',
    detail: input.detail,
  }
  persist([event, ...history].slice(0, ACTION_HISTORY_LIMIT))
  return event
}

/** Drop every local row (and the persisted copy). */
export function clearActionHistory(): void {
  persist([])
}

/** Test seam: forget the cache so the next read re-opens localStorage. */
export function __resetActionHistoryForTests(): void {
  cache = null
  listeners.clear()
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** Subscribe hook (useSyncExternalStore) — the recorded local history. */
export function useActionHistory(): ActionEvent[] {
  return useSyncExternalStore(subscribe, readActionHistory, () => EMPTY)
}

/* ── server feed → the same shape ─────────────────────────────────────── */

/** Shape of GET /dashboard/events rows (server EventBuffer.to_dict). */
export interface ServerActionEvent {
  ts: number
  category: string
  message: string
}

export function fromServerEvents(events: ServerActionEvent[]): ActionEvent[] {
  return events.map((e, i) => ({
    id: `server_${e.ts}_${i}`,
    ts: Math.round(e.ts * 1000),
    category: e.category,
    message: e.message,
    tone: inferTone(e.category, e.message),
    source: 'server' as const,
  }))
}

/**
 * Merge the server feed and this browser's history into one newest-first
 * list. Pure: the UI owns fetching and can memoise on the inputs.
 */
export function mergeActionHistory(
  server: ActionEvent[],
  local: ActionEvent[],
  limit = 100,
): ActionEvent[] {
  const seen = new Set<string>()
  const merged: ActionEvent[] = []
  for (const event of [...server, ...local]) {
    if (seen.has(event.id)) continue
    seen.add(event.id)
    merged.push(event)
  }
  merged.sort((a, b) => b.ts - a.ts)
  return merged.slice(0, limit)
}

/** Heuristic tone from a free-text category/message (server rows carry no
 * explicit tone). Deliberately conservative: unknown stays `info`. */
export function inferTone(category: string, message: string): ActionTone {
  const text = `${category} ${message}`.toLowerCase()
  if (/error|fail|exception|traceback|refused|denied|crash/.test(text)) return 'error'
  if (/warn|degrad|retry|slow|timeout/.test(text)) return 'warning'
  if (/success|done|complete|ready|loaded|finished|started/.test(text)) return 'success'
  return 'info'
}

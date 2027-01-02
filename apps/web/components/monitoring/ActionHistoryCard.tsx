'use client'

/**
 * ActionHistoryCard (card 20261115_133512) — the persistent, readable history
 * behind the transient tiers.
 *
 * Toasts vanish, the banner is single-slot, the dock only shows live
 * processes. This card answers the question none of them could: "what
 * happened, and what failed, while I was away?"
 *
 * Two sources, one list, each row badged so the user can tell them apart:
 *   local  — this browser's toasts/banners/process events (localStorage)
 *   server — the API's durable action log (/dashboard/events → JSONL on disk)
 *
 * Summary first: time, tone dot, category, message. The raw detail (verbose
 * toast text, server payload) sits folded away when present.
 */

import { memo, useCallback, useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'

import { Button, Card, CardContent, FoldSection, Spinner, StatusDot, cn } from '@sloughgpt/strui'
import type { StatusDotTone } from '@sloughgpt/strui'

import {
  type ActionEvent,
  type ActionTone,
  clearActionHistory,
  fromServerEvents,
  mergeActionHistory,
  useActionHistory,
} from '@/lib/action-history'
import { dashboardController } from '@/lib/dashboard-controller'
import { extractErrorMessage } from '@/lib/error-utils'
import { timeAgo } from '@/lib/time-ago'

const TONE_DOT: Record<ActionTone, StatusDotTone> = {
  success: 'success',
  warning: 'warning',
  error: 'destructive',
  info: 'muted',
}

const TONE_BADGE: Record<ActionTone, string> = {
  success: 'bg-success/15 text-success-text',
  warning: 'bg-warning/15 text-warning-text',
  error: 'bg-destructive/15 text-destructive-text',
  info: 'bg-muted text-muted-foreground',
}

const TONES: ActionTone[] = ['error', 'warning', 'success', 'info']

/** Cap the server fetch — 100 one-liners is a comfortable history window. */
const SERVER_LIMIT = 100
/** Refresh cadence for the server feed (ms). */
const REFRESH_MS = 30_000

export const ActionHistoryCard = memo(function ActionHistoryCard() {
  const local = useActionHistory()
  const [server, setServer] = useState<ActionEvent[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [tone, setTone] = useState<ActionTone | null>(null)

  const load = useCallback(async () => {
    try {
      const { events } = await dashboardController.getEvents(SERVER_LIMIT)
      setServer(fromServerEvents(events))
      setError(null)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
    const id = setInterval(() => void load(), REFRESH_MS)
    return () => clearInterval(id)
  }, [load])

  const merged = useMemo(() => mergeActionHistory(server, local), [server, local])
  const visible = useMemo(
    () => (tone ? merged.filter((e) => e.tone === tone) : merged),
    [merged, tone],
  )

  return (
    <Card className="p-2.5">
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
          Action history
        </span>
        <div className="flex items-center gap-1">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => void load()}
            aria-label="Refresh action history"
          >
            Refresh
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={clearActionHistory}
            aria-label="Clear this browser's action history"
            disabled={local.length === 0}
          >
            Clear
          </Button>
        </div>
      </div>

      <div className="flex flex-wrap gap-1 mb-1.5" role="group" aria-label="Filter by outcome">
        <FilterPill active={tone === null} onClick={() => setTone(null)}>
          All
        </FilterPill>
        {TONES.map((t) => (
          <FilterPill key={t} active={tone === t} onClick={() => setTone(tone === t ? null : t)}>
            {t}
          </FilterPill>
        ))}
      </div>

      {error && (
        <p className="text-[11px] text-destructive-text mb-1" role="alert">
          Server feed unavailable: {error}
        </p>
      )}

      <CardContent
        className="p-0 max-h-[280px] overflow-y-auto space-y-1"
        role="log"
        aria-live="polite"
        aria-label="Action history log"
      >
        {loading && server.length === 0 && local.length === 0 ? (
          <div className="flex items-center justify-center py-3">
            <Spinner />
          </div>
        ) : visible.length === 0 ? (
          <p className="text-xs text-muted-foreground text-center py-3">
            {merged.length === 0 ? 'Nothing has happened yet' : 'No actions match this filter'}
          </p>
        ) : (
          visible.map((event) => <ActionRow key={event.id} event={event} />)
        )}
      </CardContent>
    </Card>
  )
})

function FilterPill({
  active,
  onClick,
  children,
}: {
  active: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={cn(
        'text-[11px] px-1.5 py-0.5 rounded border transition-colors capitalize',
        active
          ? 'border-primary/50 bg-primary/10 text-primary'
          : 'border-border/40 text-muted-foreground hover:bg-muted/30',
      )}
    >
      {children}
    </button>
  )
}

function ActionRow({ event }: { event: ActionEvent }) {
  return (
    <div className="border border-border/40 hover:bg-muted/20 transition-colors rounded-md p-1.5">
      <div className="flex items-center gap-1.5">
        <StatusDot tone={TONE_DOT[event.tone]} aria-hidden />
        <span
          className={cn(
            'shrink-0 text-[11px] px-1 py-0.5 rounded font-medium uppercase',
            TONE_BADGE[event.tone],
          )}
        >
          {event.category}
        </span>
        <span
          className="shrink-0 text-[11px] px-1 py-0.5 rounded bg-muted text-muted-foreground"
          title={event.source === 'server' ? 'Recorded by the API' : 'Recorded by this browser'}
        >
          {event.source}
        </span>
        <span className="text-[11px] text-muted-foreground ms-auto font-mono tabular-nums">
          {timeAgo(event.ts)}
        </span>
      </div>
      <p className="text-xs text-foreground mt-0.5 break-words">{event.message}</p>
      {event.detail && (
        <FoldSection heading="Detail">
          <pre className="text-[11px] text-muted-foreground whitespace-pre-wrap break-words">
            {event.detail}
          </pre>
        </FoldSection>
      )}
    </div>
  )
}

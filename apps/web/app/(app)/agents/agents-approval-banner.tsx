'use client'

/**
 * Parked-approval banner — one designed state, two placements (Agent Loop
 * panel + Multi-Agent Orchestration panel, ux/agents).
 *
 * The run is paused server-side (pending-approval bridge); this banner is
 * the only surface that can settle it. Token-derived warning treatment per
 * docs/design/DESIGN_SYSTEM.md — no fixed hues, hierarchy via type scale:
 * title → tool chip → detail → actions.
 */
import { AlertTriangle } from 'lucide-react'
import { Button } from '@sloughgpt/strui'
import type { PendingApproval } from './agents-loop-frames'

export function AgentsApprovalBanner({
  pending,
  resolving,
  onResolve,
  actor,
}: {
  pending: PendingApproval
  resolving: boolean
  onResolve: (approved: boolean) => void
  /** Subject for the detail sentence: "The agent" (loop) / "An agent" (orchestration). */
  actor: string
}) {
  return (
    <div className="rounded-xl border border-warning/40 bg-warning/10 px-4 py-3.5" role="alert">
      <div className="flex items-start gap-3">
        <span className="rounded-full bg-warning/20 p-1.5 text-warning-text">
          <AlertTriangle className="h-4 w-4" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold">Waiting for your approval</p>
          <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">
            {actor} wants to run{' '}
            <span className="font-mono font-medium text-foreground">{pending.name}</span>
            {pending.detail ? ` — ${pending.detail}` : ''}. It stays paused until you decide.
          </p>
          <div className="mt-3 flex items-center gap-2">
            <Button
              size="sm"
              className="h-8 px-4 text-xs font-semibold"
              disabled={resolving}
              onClick={() => onResolve(true)}
            >
              Approve
            </Button>
            <Button
              size="sm"
              variant="outline"
              className="h-8 px-4 text-xs font-semibold"
              disabled={resolving}
              onClick={() => onResolve(false)}
            >
              Deny
            </Button>
            <span className="text-xs text-muted-foreground">Nothing runs until you decide.</span>
          </div>
        </div>
      </div>
    </div>
  )
}

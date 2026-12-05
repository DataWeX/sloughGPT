'use client'

import { memo } from 'react'
import { cn, Card, CardContent } from '@sloughgpt/strui'
import { StatCard, KpiGrid } from '@sloughgpt/strui'
import type { ExecutorStatus, KvSessionsInfo } from '@/lib/system-controller'

interface OperatorSummaryCardProps {
  executorStatus: ExecutorStatus | null
  inferenceRate: number
  isInferencing: boolean
  kvSessions: KvSessionsInfo | null | undefined
}

/**
 * Operator system view — one glance at the three shared-hardware lanes Jon
 * cares about: the executor pool, live inference, and the KV cache. This is
 * the summary; the raw components stay one click away behind a FoldSection.
 */
export const OperatorSummaryCard = memo(function OperatorSummaryCard({
  executorStatus,
  inferenceRate,
  isInferencing,
  kvSessions,
}: OperatorSummaryCardProps) {
  const cacheSessions = kvSessions?.enabled
    ? kvSessions.max_sessions != null
      ? `${kvSessions.active_sessions ?? 0}/${kvSessions.max_sessions} sessions`
      : `${kvSessions.active_sessions ?? 0} sessions`
    : 'disabled'

  return (
    <Card className="p-3" data-testid="operator-summary">
      <span className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2 block">
        System view
      </span>
      <CardContent className="p-0 grid grid-cols-1 md:grid-cols-3 gap-3">
        <div className="space-y-1.5">
          <span className="text-[11px] font-medium text-muted-foreground">Executor</span>
          <KpiGrid columns={2}>
            <StatCard
              label="Pool"
              value={
                executorStatus?.initialized
                  ? `${executorStatus.active_jobs}/${executorStatus.max_workers} active`
                  : 'idle'
              }
              numeric
              icon={
                <span
                  className={cn(
                    'inline-block w-2 h-2 rounded-full',
                    executorStatus?.initialized && executorStatus.active_jobs > 0
                      ? 'bg-warning'
                      : 'bg-success',
                  )}
                />
              }
            />
            <StatCard label="Tracked" value={executorStatus?.total_tracked ?? 0} numeric />
          </KpiGrid>
        </div>

        <div className="space-y-1.5">
          <span className="text-[11px] font-medium text-muted-foreground">Inference</span>
          <KpiGrid columns={2}>
            <StatCard label="Rate" value={`${inferenceRate.toFixed(1)}/min`} numeric />
            <StatCard
              label="State"
              value={isInferencing ? 'inferencing' : 'idle'}
              icon={
                <span
                  className={cn(
                    'inline-block w-2 h-2 rounded-full',
                    isInferencing ? 'bg-primary' : 'bg-muted-foreground/50',
                  )}
                />
              }
            />
          </KpiGrid>
        </div>

        <div className="space-y-1.5">
          <span className="text-[11px] font-medium text-muted-foreground">Cache</span>
          <KpiGrid columns={2}>
            <StatCard
              label="Sessions"
              value={cacheSessions}
              numeric
              icon={
                <span
                  className={cn(
                    'inline-block w-2 h-2 rounded-full',
                    kvSessions?.enabled && (kvSessions.active_sessions ?? 0) > 0
                      ? 'bg-success'
                      : 'bg-muted-foreground/50',
                  )}
                />
              }
            />
            <StatCard
              label="Cached"
              value={kvSessions?.enabled ? `${kvSessions.cached_tokens ?? 0} tok` : '—'}
              numeric
            />
          </KpiGrid>
        </div>
      </CardContent>
    </Card>
  )
})

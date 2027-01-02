'use client'

import { useState, useEffect, useCallback } from 'react'
import {
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  StatCard,
  KpiGrid,
  Skeleton,
} from '@sloughgpt/strui'
import { apiGet } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { logger } from '@/lib/dev-log'
import { asRecord } from './envelope'

interface WorkspaceUsage {
  workspace_id: string
  name: string
  members: {
    total: number
    by_role: Record<string, number>
  }
  training: {
    by_status: Record<string, number>
    total_minutes: number
  }
  datasets: number
  knowledge_items: number
  api_keys: number
}

/** Usage & cost — the `/workspace/usage` page body, now the Usage tab. */
export function UsageTab() {
  const [usage, setUsage] = useState<WorkspaceUsage | null>(null)
  const [loading, setLoading] = useState(true)
  const { currentWorkspace } = useAuthStore()

  const fetchUsage = useCallback(async () => {
    if (!currentWorkspace?.id) {
      setLoading(false)
      return
    }
    try {
      const res = await apiGet<{ data: WorkspaceUsage }>(`/workspaces/${currentWorkspace.id}/usage`)
      // `[]` is a truthy envelope; `usage.members.total` would throw on it.
      setUsage(asRecord<WorkspaceUsage>(res?.data))
    } catch {
      logger.warning('Could not fetch workspace usage')
    } finally {
      setLoading(false)
    }
  }, [currentWorkspace?.id])

  useEffect(() => {
    fetchUsage()
  }, [fetchUsage])

  return (
    <section aria-labelledby="workspace-usage-heading" className="space-y-4">
      <div className="space-y-1">
        <h2 id="workspace-usage-heading" className="text-sm font-semibold text-foreground">
          Usage
        </h2>
        <p className="text-xs text-muted-foreground">
          {(usage?.name ?? currentWorkspace?.name)
            ? `Metrics for ${usage?.name ?? currentWorkspace?.name}`
            : 'Select a workspace to view usage'}
        </p>
      </div>

      {loading ? (
        <div className="space-y-4" aria-busy="true">
          <KpiGrid>
            <StatCard label="Loading" value={<Skeleton className="h-3.5 w-10" />} />
            <StatCard label="Loading" value={<Skeleton className="h-3.5 w-10" />} />
            <StatCard label="Loading" value={<Skeleton className="h-3.5 w-10" />} />
            <StatCard label="Loading" value={<Skeleton className="h-3.5 w-10" />} />
          </KpiGrid>
        </div>
      ) : !currentWorkspace ? (
        <Card>
          <CardContent>
            <p className="text-xs text-muted-foreground text-center py-8">
              Select a workspace to view usage
            </p>
          </CardContent>
        </Card>
      ) : (
        <>
          <KpiGrid>
            <StatCard label="Members" value={usage?.members.total ?? 0} />
            <StatCard label="Datasets" value={usage?.datasets ?? 0} />
            <StatCard label="Knowledge Items" value={usage?.knowledge_items ?? 0} />
            <StatCard label="API Keys" value={usage?.api_keys ?? 0} />
          </KpiGrid>

          {/* Training overview */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Training Jobs</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="text-center p-2 rounded bg-muted/30">
                  <div className="text-base font-bold text-success-text">
                    {usage?.training.by_status.completed ?? 0}
                  </div>
                  <div className="text-xs text-muted-foreground">Completed</div>
                </div>
                <div className="text-center p-2 rounded bg-muted/30">
                  <div className="text-base font-bold text-info-text">
                    {usage?.training.by_status.running ?? 0}
                  </div>
                  <div className="text-xs text-muted-foreground">Running</div>
                </div>
                <div className="text-center p-2 rounded bg-muted/30">
                  <div className="text-base font-bold text-warning-text">
                    {usage?.training.by_status.queued ?? 0}
                  </div>
                  <div className="text-xs text-muted-foreground">Queued</div>
                </div>
                <div className="text-center p-2 rounded bg-muted/30">
                  <div className="text-base font-bold text-destructive-text">
                    {usage?.training.by_status.failed ?? 0}
                  </div>
                  <div className="text-xs text-muted-foreground">Failed</div>
                </div>
              </div>
              <div className="mt-3 text-xs text-muted-foreground text-center">
                Total training time: {usage?.training.total_minutes ?? 0} minutes
              </div>
            </CardContent>
          </Card>

          {/* Member roles */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Member Roles</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-1">
                {Object.entries(usage?.members.by_role ?? {}).map(([role, count]) => (
                  <div
                    key={role}
                    className="flex items-center justify-between px-2 py-1.5 rounded text-xs hover:bg-muted/50"
                  >
                    <span className="font-medium capitalize">{role}</span>
                    <span className="text-muted-foreground">{count}</span>
                  </div>
                ))}
                {Object.keys(usage?.members.by_role ?? {}).length === 0 && (
                  <p className="text-xs text-muted-foreground text-center py-2">No members</p>
                )}
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </section>
  )
}

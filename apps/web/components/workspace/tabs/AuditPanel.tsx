'use client'

import { useState, useEffect, useCallback, useMemo } from 'react'
import {
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  Button,
  Input,
  StatCard,
  KpiGrid,
  Skeleton,
} from '@sloughgpt/strui'
import { IconRefresh, IconDownload } from '@/components/icons/NavIcons'
import { apiGet } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { logger } from '@/lib/dev-log'
import { useRefreshShortcut } from '@/hooks/useRefreshShortcut'
import { ChevronDown, Clock, User, FileText, Activity } from 'lucide-react'

interface Activity {
  type: string
  action: string
  detail: string
  status: string
  timestamp: string
  user: string
}

/** Audit trail — the `/workspace/audit` page body, stacked under Usage. */
export function AuditPanel() {
  const [activities, setActivities] = useState<Activity[]>([])
  const [loading, setLoading] = useState(true)
  const [filter, setFilter] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null)
  const { currentWorkspace } = useAuthStore()

  const fetchActivities = useCallback(async () => {
    if (!currentWorkspace?.id) {
      setLoading(false)
      return
    }
    try {
      const params = new URLSearchParams()
      if (dateFrom) params.set('from_date', dateFrom)
      if (dateTo) params.set('to_date', dateTo)
      if (typeFilter !== 'all') params.set('type', typeFilter)
      const qs = params.toString()
      const res = await apiGet<{ data: { activities: Activity[] } }>(
        `/workspaces/${currentWorkspace.id}/activity${qs ? `?${qs}` : ''}`,
      )
      setActivities(res?.data?.activities ?? [])
    } catch {
      logger.warning('Could not fetch workspace activity')
    } finally {
      setLoading(false)
    }
  }, [currentWorkspace?.id, dateFrom, dateTo, typeFilter])

  useRefreshShortcut(fetchActivities)

  useEffect(() => {
    fetchActivities()
  }, [fetchActivities])

  const filteredActivities = useMemo(() => {
    return activities.filter((a) => {
      // Text filter (client-side)
      if (filter) {
        const q = filter.toLowerCase()
        return (
          (a.action ?? '').toLowerCase().includes(q) ||
          (a.detail ?? '').toLowerCase().includes(q) ||
          (a.type ?? '').toLowerCase().includes(q) ||
          (a.user ?? '').toLowerCase().includes(q)
        )
      }
      return true
    })
  }, [activities, filter])

  const exportCsv = () => {
    const headers = ['timestamp', 'type', 'action', 'detail', 'status', 'user']
    const rows = filteredActivities.map((a) => [
      a.timestamp,
      a.type,
      a.action,
      `"${(a.detail || '').replace(/"/g, '""')}"`,
      a.status,
      a.user,
    ])
    const csv = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `audit-trail-${currentWorkspace?.id || 'all'}-${new Date().toISOString().slice(0, 10)}.csv`
    link.click()
    URL.revokeObjectURL(url)
  }

  const formatTime = (ts: string) => {
    if (!ts) return ''
    try {
      return new Date(ts).toLocaleString()
    } catch {
      return ts
    }
  }

  const typeCounts = useMemo(() => {
    const counts: Record<string, number> = {}
    for (const a of activities) {
      counts[a.type] = (counts[a.type] || 0) + 1
    }
    return counts
  }, [activities])

  const uniqueTypes = useMemo(() => {
    const types = new Set(activities.map((a) => a.type))
    return Array.from(types).sort()
  }, [activities])

  return (
    <section aria-labelledby="workspace-audit-heading" className="space-y-4">
      <div className="space-y-1">
        <h2 id="workspace-audit-heading" className="text-sm font-semibold text-foreground">
          Audit trail
        </h2>
        <p className="text-xs text-muted-foreground">
          Who changed what, and when — every recorded workspace event
        </p>
      </div>

      {loading ? (
        <div className="space-y-4" aria-busy="true">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-64 w-full" />
        </div>
      ) : (
        <>
          <KpiGrid>
            <StatCard label="Total Events" value={activities.length} />
            <StatCard label="Filtered" value={filteredActivities.length} />
            <StatCard label="Training" value={typeCounts['training'] ?? 0} />
            <StatCard label="Audit" value={typeCounts['audit'] ?? 0} />
          </KpiGrid>

          {/* Filters */}
          <Card>
            <CardContent className="py-3 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <Input
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  placeholder="Filter by action, type, user..."
                  aria-label="Filter audit events"
                  className="min-w-0 flex-1 h-6 text-xs"
                />
                <select
                  value={typeFilter}
                  onChange={(e) => setTypeFilter(e.target.value)}
                  aria-label="Filter by event type"
                  className="h-6 text-xs rounded-md border border-border bg-background px-2"
                >
                  <option value="all">All types</option>
                  {uniqueTypes.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1">
                  <label className="text-xs text-muted-foreground" htmlFor="audit-from">
                    From:
                  </label>
                  <Input
                    id="audit-from"
                    type="date"
                    value={dateFrom}
                    onChange={(e) => setDateFrom(e.target.value)}
                    className="h-6 text-xs w-32"
                  />
                </div>
                <div className="flex items-center gap-1">
                  <label className="text-xs text-muted-foreground" htmlFor="audit-to">
                    To:
                  </label>
                  <Input
                    id="audit-to"
                    type="date"
                    value={dateTo}
                    onChange={(e) => setDateTo(e.target.value)}
                    className="h-6 text-xs w-32"
                  />
                </div>
                {(dateFrom || dateTo || typeFilter !== 'all') && (
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-6 text-xs"
                    onClick={() => {
                      setDateFrom('')
                      setDateTo('')
                      setTypeFilter('all')
                    }}
                  >
                    Clear filters
                  </Button>
                )}
                <div className="flex-1" />
                <Button
                  size="sm"
                  variant="outline"
                  className="h-6 text-xs"
                  onClick={fetchActivities}
                >
                  <IconRefresh className="h-3 w-3 mr-1" />
                  Refresh
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  className="h-6 text-xs"
                  onClick={exportCsv}
                  disabled={filteredActivities.length === 0}
                >
                  <IconDownload className="h-3 w-3 mr-1" />
                  Export CSV
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Activity feed */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Events ({filteredActivities.length})</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {filteredActivities.length === 0 ? (
                <p className="text-xs text-muted-foreground py-4 text-center">
                  {filter || dateFrom || dateTo || typeFilter !== 'all'
                    ? 'No events match filters'
                    : 'No events recorded'}
                </p>
              ) : (
                filteredActivities.map((a, i) => (
                  <div
                    key={i}
                    className="rounded-md border border-transparent hover:border-border/40 transition-colors"
                  >
                    <button
                      type="button"
                      aria-expanded={expandedIdx === i}
                      onClick={() => setExpandedIdx(expandedIdx === i ? null : i)}
                      className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs outline-none transition-colors hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <ChevronDown
                            className={`h-3 w-3 text-muted-foreground transition-transform ${expandedIdx === i ? 'rotate-180' : ''}`}
                          />
                          <span
                            className={`px-1.5 py-0.5 rounded text-[11px] font-medium ${
                              a.type === 'training'
                                ? 'bg-info/15 text-info-text dark:bg-info/10 dark:text-info-text'
                                : a.type === 'audit'
                                  ? 'bg-primary/15 text-primary dark:bg-primary/10 dark:text-primary'
                                  : 'bg-muted text-muted-foreground'
                            }`}
                          >
                            {a.type}
                          </span>
                          <span className="font-normal">{a.action}</span>
                        </div>
                        {a.detail && (
                          <div className="text-muted-foreground mt-0.5 ml-5 truncate">
                            {a.detail}
                          </div>
                        )}
                      </div>
                      <div className="flex items-center gap-3 shrink-0">
                        {a.user && <span className="text-muted-foreground">{a.user}</span>}
                        {a.status && (
                          <span
                            className={`px-1.5 py-0.5 rounded-full text-[11px] ${
                              a.status === 'completed' || a.status === 'success'
                                ? 'bg-success/15 text-success-text dark:bg-success/10 dark:text-success-text'
                                : a.status === 'failed' || a.status === 'failure'
                                  ? 'bg-destructive/15 text-destructive-text dark:bg-destructive/10 dark:text-destructive-text'
                                  : a.status === 'running'
                                    ? 'bg-info/15 text-info-text dark:bg-info/10 dark:text-info-text'
                                    : 'bg-muted text-muted-foreground'
                            }`}
                          >
                            {a.status}
                          </span>
                        )}
                        <span className="text-muted-foreground whitespace-nowrap">
                          {formatTime(a.timestamp)}
                        </span>
                      </div>
                    </button>
                    {expandedIdx === i && (
                      <div className="px-3 pb-3 pt-1 border-t border-border/30 ml-5">
                        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                          <div className="flex items-center gap-1.5">
                            <Activity className="h-3 w-3 text-muted-foreground" />
                            <span className="text-muted-foreground">Type:</span>
                            <span className="font-normal">{a.type}</span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <FileText className="h-3 w-3 text-muted-foreground" />
                            <span className="text-muted-foreground">Action:</span>
                            <span className="font-normal">{a.action}</span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <User className="h-3 w-3 text-muted-foreground" />
                            <span className="text-muted-foreground">User:</span>
                            <span className="font-normal">{a.user || '—'}</span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <Clock className="h-3 w-3 text-muted-foreground" />
                            <span className="text-muted-foreground">Time:</span>
                            <span className="font-normal">{formatTime(a.timestamp)}</span>
                          </div>
                        </div>
                        {a.detail && (
                          <div className="mt-2 p-2 bg-muted/30 rounded text-xs font-mono whitespace-pre-wrap">
                            {a.detail}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))
              )}
            </CardContent>
          </Card>
        </>
      )}
    </section>
  )
}

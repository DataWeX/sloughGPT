'use client'

import { useState, useEffect, useCallback } from 'react'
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
import { IconRefresh } from '@/components/icons/NavIcons'
import { apiGet } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { notify } from '@/lib/notify'

interface Notification {
  type: string
  title: string
  detail: string
  status: string
  timestamp: string
}

interface NotificationsResponse {
  data: { notifications: Notification[] }
}

/** Notifications — the `/workspace/settings/notifications` page body. */
export function NotificationsPanel() {
  const { currentWorkspace } = useAuthStore()
  const [notifications, setNotifications] = useState<Notification[]>([])
  const [loading, setLoading] = useState(true)
  const [filter, setFilter] = useState('')

  const fetchNotifications = useCallback(async () => {
    if (!currentWorkspace?.id) {
      setLoading(false)
      return
    }
    try {
      const res = await apiGet<NotificationsResponse>(
        `/workspaces/${currentWorkspace.id}/notifications`,
      )
      setNotifications(res?.data?.notifications ?? [])
    } catch {
      notify.toast('Could not load notifications', { type: 'error' })
    } finally {
      setLoading(false)
    }
  }, [currentWorkspace?.id])

  useEffect(() => {
    fetchNotifications()
  }, [fetchNotifications])

  const filtered = notifications.filter((n) => {
    if (!filter) return true
    const q = filter.toLowerCase()
    return (
      (n.title ?? '').toLowerCase().includes(q) ||
      (n.detail ?? '').toLowerCase().includes(q) ||
      (n.type ?? '').toLowerCase().includes(q)
    )
  })

  const typeCounts = notifications.reduce(
    (acc, n) => {
      acc[n.type] = (acc[n.type] || 0) + 1
      return acc
    },
    {} as Record<string, number>,
  )

  const formatTime = (ts: string) => {
    if (!ts) return ''
    try {
      return new Date(ts).toLocaleString()
    } catch {
      return ts
    }
  }

  return (
    <section aria-labelledby="workspace-notifications-heading" className="space-y-4">
      <div className="space-y-1">
        <h2 id="workspace-notifications-heading" className="text-sm font-semibold text-foreground">
          Notifications
        </h2>
        <p className="text-xs text-muted-foreground">Recent workspace events addressed to you</p>
      </div>

      {loading ? (
        <div className="space-y-4" aria-busy="true">
          <KpiGrid>
            {[1, 2, 3].map((i) => (
              <Card key={i}>
                <CardContent className="p-4 space-y-2">
                  <Skeleton className="h-2 w-12" />
                  <Skeleton className="h-5 w-8" />
                </CardContent>
              </Card>
            ))}
          </KpiGrid>
          <Card>
            <CardContent className="py-2">
              <Skeleton className="h-6 w-full" />
            </CardContent>
          </Card>
        </div>
      ) : (
        <>
          <KpiGrid>
            <StatCard label="Total" value={notifications.length} />
            <StatCard label="Training" value={typeCounts['training'] ?? 0} />
            <StatCard label="Members" value={typeCounts['member'] ?? 0} />
          </KpiGrid>

          <Card>
            <CardContent className="py-2">
              <div className="flex flex-wrap gap-2">
                <Input
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  placeholder="Filter notifications..."
                  aria-label="Filter notifications"
                  className="min-w-0 flex-1 h-6 text-xs"
                />
                <Button
                  size="sm"
                  variant="outline"
                  className="h-6 text-xs"
                  onClick={fetchNotifications}
                >
                  <IconRefresh className="h-3 w-3 mr-1" />
                  Refresh
                </Button>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Recent Events</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {filtered.length === 0 ? (
                <p className="text-xs text-muted-foreground py-4 text-center">
                  {filter ? 'No notifications match filter' : 'No notifications'}
                </p>
              ) : (
                filtered.map((n, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between px-3 py-2 rounded-md text-xs hover:bg-muted/50 border border-transparent hover:border-border/40"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[11px] font-medium ${
                            n.type === 'training'
                              ? 'bg-info/15 text-info-text dark:bg-info/10 dark:text-info-text'
                              : n.type === 'member'
                                ? 'bg-primary/15 text-primary dark:bg-primary/10 dark:text-primary'
                                : 'bg-muted text-muted-foreground'
                          }`}
                        >
                          {n.type}
                        </span>
                        <span className="font-semibold">{n.title}</span>
                      </div>
                      {n.detail && <div className="text-muted-foreground mt-0.5">{n.detail}</div>}
                    </div>
                    <div className="flex items-center gap-3 shrink-0">
                      {n.status && (
                        <span
                          className={`px-1.5 py-0.5 rounded-full text-[11px] ${
                            n.status === 'completed'
                              ? 'bg-success/15 text-success-text dark:bg-success/10 dark:text-success-text'
                              : n.status === 'failed'
                                ? 'bg-destructive/15 text-destructive-text dark:bg-destructive/10 dark:text-destructive-text'
                                : 'bg-muted text-muted-foreground'
                          }`}
                        >
                          {n.status}
                        </span>
                      )}
                      <span className="text-muted-foreground whitespace-nowrap">
                        {formatTime(n.timestamp)}
                      </span>
                    </div>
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

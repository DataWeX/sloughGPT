'use client'

import { useState, useEffect, useCallback, useMemo } from 'react'
import { Card, CardHeader, CardTitle, CardContent, Button, Input, Skeleton } from '@sloughgpt/strui'
import { apiGet, apiPost, apiDelete } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { datasetController } from '@/lib/dataset-controller'
import { notify } from '@/lib/notify'
import { Database, Key, ArrowRight, ArrowLeft, RefreshCw } from 'lucide-react'

interface Share {
  id: string
  resource_type: string
  resource_id: string
  source_workspace_id: string
  target_workspace_id: string
  permission: string
  shared_by: string
  shared_at: string
}

const RESOURCE_ICONS: Record<string, typeof Database> = {
  dataset: Database,
  knowledge: Key,
  api_key: Key,
}

const RESOURCE_COLORS: Record<string, string> = {
  dataset: 'bg-success/15 text-success-text dark:bg-success/10 dark:text-success-text',
  knowledge: 'bg-accent/15 text-accent dark:bg-accent/10 dark:text-accent',
  api_key: 'bg-primary/15 text-primary dark:bg-primary/10 dark:text-primary',
}

/** Shared datasets — the `/workspace/data` page body, now the Data tab. */
export function DataTab() {
  const { currentWorkspace } = useAuthStore()
  const [shares, setShares] = useState<Share[]>([])
  const [loading, setLoading] = useState(true)
  const [showShareDialog, setShowShareDialog] = useState(false)
  const [shareType, setShareType] = useState('dataset')
  const [shareResourceId, setShareResourceId] = useState('')
  const [shareTargetWs, setShareTargetWs] = useState('')
  const [sharePermission, setSharePermission] = useState('read')
  const [workspaces, setWorkspaces] = useState<Array<{ id: string; name: string }>>([])
  const [datasets, setDatasets] = useState<Array<{ id: string; name: string }>>([])

  // Name resolution maps
  const workspaceMap = useMemo(() => {
    const map: Record<string, string> = {}
    for (const w of workspaces) map[w.id] = w.name
    return map
  }, [workspaces])

  const datasetMap = useMemo(() => {
    const map: Record<string, string> = {}
    for (const d of datasets) map[d.id] = d.name
    return map
  }, [datasets])

  const resolveName = useCallback(
    (type: string, id: string): string => {
      if (type === 'dataset') return datasetMap[id] || id.slice(0, 8)
      return id.slice(0, 8)
    },
    [datasetMap],
  )

  const resolveWorkspace = useCallback(
    (id: string): string => {
      return workspaceMap[id] || id.slice(0, 8)
    },
    [workspaceMap],
  )

  const fetchShares = useCallback(async () => {
    if (!currentWorkspace?.id) {
      setLoading(false)
      return
    }
    try {
      const res = await apiGet<{ data: { shares: Share[] } }>(
        `/workspaces/${currentWorkspace.id}/shared`,
      )
      setShares(res?.data?.shares ?? [])
    } catch {
      notify.toast('Could not load shared data', { type: 'error' })
    } finally {
      setLoading(false)
    }
  }, [currentWorkspace?.id])

  const fetchWorkspaces = useCallback(async () => {
    try {
      const res = await apiGet<{ data: Array<{ id: string; name: string }> }>('/workspaces')
      setWorkspaces((res?.data ?? []).filter((w) => w.id !== currentWorkspace?.id))
    } catch {
      /* silent */
    }
  }, [currentWorkspace?.id])

  const fetchDatasets = useCallback(async () => {
    try {
      const list = await datasetController.list()
      setDatasets(list.map((d) => ({ id: d.id, name: d.name })))
    } catch {
      /* silent */
    }
  }, [])

  useEffect(() => {
    fetchShares()
    fetchWorkspaces()
    fetchDatasets()
  }, [fetchShares, fetchWorkspaces, fetchDatasets])

  const handleShare = async () => {
    if (!shareResourceId.trim() || !shareTargetWs) {
      notify.toast('Fill in all fields', { type: 'error' })
      return
    }
    try {
      await apiPost(`/workspaces/${currentWorkspace?.id}/share`, {
        resource_type: shareType,
        resource_id: shareResourceId.trim(),
        target_workspace_id: shareTargetWs,
        permission: sharePermission,
      })
      notify.toast('Data shared successfully', { type: 'success' })
      setShowShareDialog(false)
      setShareResourceId('')
      setShareTargetWs('')
      fetchShares()
    } catch {
      notify.toast('Could not share data', { type: 'error' })
    }
  }

  const handleRevoke = async (shareId: string) => {
    try {
      await apiDelete(`/workspaces/${currentWorkspace?.id}/share/${shareId}`)
      notify.toast('Share revoked', { type: 'success' })
      fetchShares()
    } catch {
      notify.toast('Could not revoke share', { type: 'error' })
    }
  }

  const incoming = shares.filter((s) => s.target_workspace_id === currentWorkspace?.id)
  const outgoing = shares.filter((s) => s.source_workspace_id === currentWorkspace?.id)

  return (
    <section aria-labelledby="workspace-data-heading" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div className="space-y-1">
          <h2 id="workspace-data-heading" className="text-sm font-semibold text-foreground">
            Shared data
          </h2>
          <p className="text-xs text-muted-foreground">
            Datasets, knowledge and keys shared between workspaces
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            size="sm"
            variant="ghost"
            className="h-6 text-xs"
            onClick={() => {
              fetchShares()
              fetchWorkspaces()
              fetchDatasets()
            }}
          >
            <RefreshCw className="h-3 w-3 mr-1" /> Refresh
          </Button>
          <Button size="sm" className="h-6 text-xs" onClick={() => setShowShareDialog(true)}>
            Share Data
          </Button>
        </div>
      </div>

      {loading ? (
        <div className="space-y-4" aria-busy="true">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-64 w-full" />
        </div>
      ) : (
        <>
          {/* Share dialog */}
          {showShareDialog && (
            <Card className="border-primary/30">
              <CardHeader className="pb-2">
                <CardTitle className="text-xs">Share Data with Another Workspace</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                <div className="flex flex-wrap gap-2">
                  <select
                    value={shareType}
                    onChange={(e) => setShareType(e.target.value)}
                    aria-label="Resource type to share"
                    className="h-6 text-xs rounded-md border border-border bg-background px-2"
                  >
                    <option value="dataset">Dataset</option>
                    <option value="knowledge">Knowledge</option>
                    <option value="api_key">API Key</option>
                  </select>
                  {shareType === 'dataset' ? (
                    <select
                      value={shareResourceId}
                      onChange={(e) => setShareResourceId(e.target.value)}
                      aria-label="Dataset to share"
                      className="min-w-0 flex-1 h-6 text-xs rounded-md border border-border bg-background px-2"
                    >
                      <option value="">Select dataset...</option>
                      {datasets.map((d) => (
                        <option key={d.id} value={d.id}>
                          {d.name}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <Input
                      value={shareResourceId}
                      onChange={(e) => setShareResourceId(e.target.value)}
                      placeholder={`${shareType} ID`}
                      aria-label="Resource ID to share"
                      className="min-w-0 flex-1 h-6 text-xs"
                    />
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  <select
                    value={shareTargetWs}
                    onChange={(e) => setShareTargetWs(e.target.value)}
                    aria-label="Target workspace"
                    className="min-w-0 flex-1 h-6 text-xs rounded-md border border-border bg-background px-2"
                  >
                    <option value="">Select workspace...</option>
                    {workspaces.map((w) => (
                      <option key={w.id} value={w.id}>
                        {w.name}
                      </option>
                    ))}
                  </select>
                  <select
                    value={sharePermission}
                    onChange={(e) => setSharePermission(e.target.value)}
                    aria-label="Permission for shared data"
                    className="h-6 text-xs rounded-md border border-border bg-background px-2"
                  >
                    <option value="read">Read only</option>
                    <option value="admin">Admin</option>
                  </select>
                </div>
                <div className="flex gap-2">
                  <Button size="sm" className="h-6 text-xs" onClick={handleShare}>
                    Share
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-6 text-xs"
                    onClick={() => setShowShareDialog(false)}
                  >
                    Cancel
                  </Button>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Incoming shares */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs flex items-center gap-2">
                <ArrowLeft className="h-3 w-3" />
                Shared With Me ({incoming.length})
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {incoming.length === 0 ? (
                <p className="text-xs text-muted-foreground text-center py-4">
                  No data shared with this workspace
                </p>
              ) : (
                incoming.map((s) => {
                  const Icon = RESOURCE_ICONS[s.resource_type] || Database
                  return (
                    <div
                      key={s.id}
                      className="flex items-center justify-between px-3 py-2 rounded-md text-xs hover:bg-muted/50 border border-transparent hover:border-border/40"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[11px] font-medium ${RESOURCE_COLORS[s.resource_type] || 'bg-muted/50 text-muted-foreground'}`}
                          >
                            <Icon className="h-2.5 w-2.5 inline mr-0.5" />
                            {s.resource_type}
                          </span>
                          <span className="font-normal">
                            {resolveName(s.resource_type, s.resource_id)}
                          </span>
                        </div>
                        <div className="text-muted-foreground mt-0.5 flex items-center gap-1">
                          From{' '}
                          <span className="font-normal">
                            {resolveWorkspace(s.source_workspace_id)}
                          </span>{' '}
                          · {s.permission}
                        </div>
                      </div>
                      <span className="text-muted-foreground">
                        {new Date(s.shared_at).toLocaleDateString()}
                      </span>
                    </div>
                  )
                })
              )}
            </CardContent>
          </Card>

          {/* Outgoing shares */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs flex items-center gap-2">
                <ArrowRight className="h-3 w-3" />
                Shared by Me ({outgoing.length})
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {outgoing.length === 0 ? (
                <p className="text-xs text-muted-foreground text-center py-4">
                  No data shared from this workspace
                </p>
              ) : (
                outgoing.map((s) => {
                  const Icon = RESOURCE_ICONS[s.resource_type] || Database
                  return (
                    <div
                      key={s.id}
                      className="flex items-center justify-between px-3 py-2 rounded-md text-xs hover:bg-muted/50 border border-transparent hover:border-border/40"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[11px] font-medium ${RESOURCE_COLORS[s.resource_type] || 'bg-muted/50 text-muted-foreground'}`}
                          >
                            <Icon className="h-2.5 w-2.5 inline mr-0.5" />
                            {s.resource_type}
                          </span>
                          <span className="font-normal">
                            {resolveName(s.resource_type, s.resource_id)}
                          </span>
                        </div>
                        <div className="text-muted-foreground mt-0.5 flex items-center gap-1">
                          To{' '}
                          <span className="font-normal">
                            {resolveWorkspace(s.target_workspace_id)}
                          </span>{' '}
                          · {s.permission}
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-muted-foreground">
                          {new Date(s.shared_at).toLocaleDateString()}
                        </span>
                        <Button
                          size="sm"
                          variant="ghost"
                          className="h-5 text-[11px] text-destructive-text"
                          onClick={() => handleRevoke(s.id)}
                        >
                          Revoke
                        </Button>
                      </div>
                    </div>
                  )
                })
              )}
            </CardContent>
          </Card>
        </>
      )}
    </section>
  )
}

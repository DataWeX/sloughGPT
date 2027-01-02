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
} from '@sloughgpt/strui'
import { IconTrash } from '@/components/icons/NavIcons'
import { apiGet, apiPost, apiPut, apiDelete } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { notify } from '@/lib/notify'
import { logger } from '@/lib/dev-log'

interface Workspace {
  id: string
  name: string
  description: string
  tenant_id: string
  role: string
  member_count: number
  created_at?: string
}

interface WorkspacesResponse {
  data: Workspace[]
  meta: { total: number }
}

/**
 * All workspaces — the retired `/workspaces` page, now a section of the
 * Settings tab. Switching happens in the header switcher; this is the
 * management half (create, rename, export, import, delete).
 *
 * The old page also embedded a per-workspace member panel. That duplicated the
 * Members tab over the same `/workspaces/{id}/members` endpoints, so roster
 * changes live there and the switcher picks which workspace they apply to.
 */
export function WorkspacesPanel() {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([])
  const [loading, setLoading] = useState(true)
  const [newName, setNewName] = useState('')
  const [newDesc, setNewDesc] = useState('')
  const [creating, setCreating] = useState(false)
  const [editingWs, setEditingWs] = useState<string | null>(null)
  const [editName, setEditName] = useState('')
  const [editDesc, setEditDesc] = useState('')
  const { currentWorkspace } = useAuthStore()

  const fetchWorkspaces = useCallback(async () => {
    try {
      const res = await apiGet<WorkspacesResponse>('/workspaces')
      setWorkspaces(res?.data ?? [])
    } catch {
      logger.warning('Could not fetch workspaces')
    } finally {
      setLoading(false)
    }
  }, [])

  const createWorkspace = async () => {
    if (!newName.trim()) return
    setCreating(true)
    try {
      await apiPost('/workspaces', { name: newName, description: newDesc })
      setNewName('')
      setNewDesc('')
      await fetchWorkspaces()
      notify.toast('Workspace created', { type: 'success' })
    } catch {
      notify.toast('Could not create workspace', { type: 'error' })
    } finally {
      setCreating(false)
    }
  }

  const deleteWorkspace = async (id: string) => {
    if (!confirm('Delete this workspace? This cannot be undone.')) return
    try {
      await apiDelete(`/workspaces/${id}`)
      await fetchWorkspaces()
      notify.toast('Workspace deleted', { type: 'success' })
    } catch {
      notify.toast('Could not delete workspace', { type: 'error' })
    }
  }

  const exportWorkspace = async (id: string, name: string) => {
    try {
      const res = await apiGet<{ data: Record<string, unknown> }>(`/workspaces/${id}/export`)
      const data = res?.data
      if (data) {
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = `${name.replace(/\s+/g, '_')}_export.json`
        a.click()
        URL.revokeObjectURL(url)
        notify.toast('Workspace exported', { type: 'success' })
      }
    } catch {
      notify.toast('Could not export workspace', { type: 'error' })
    }
  }

  const startEdit = (ws: Workspace) => {
    setEditingWs(ws.id)
    setEditName(ws.name)
    setEditDesc(ws.description)
  }

  const saveEdit = async () => {
    if (!editingWs || !editName.trim()) return
    try {
      await apiPut(`/workspaces/${editingWs}`, { name: editName, description: editDesc })
      setEditingWs(null)
      await fetchWorkspaces()
      notify.toast('Workspace updated', { type: 'success' })
    } catch {
      notify.toast('Could not update workspace', { type: 'error' })
    }
  }

  const importWorkspace = async () => {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = '.json'
    input.onchange = async (e) => {
      const file = (e.target as HTMLInputElement).files?.[0]
      if (!file) return
      try {
        const text = await file.text()
        const data = JSON.parse(text)
        await apiPost('/workspaces/import', { workspace_data: data })
        await fetchWorkspaces()
        notify.toast('Workspace imported', { type: 'success' })
      } catch {
        notify.toast('Could not import workspace', { type: 'error' })
      }
    }
    input.click()
  }

  useEffect(() => {
    fetchWorkspaces()
  }, [fetchWorkspaces])

  return (
    <section aria-labelledby="workspace-all-heading" className="space-y-4">
      <div className="space-y-1">
        <h2 id="workspace-all-heading" className="text-sm font-semibold text-foreground">
          All workspaces
        </h2>
        <p className="text-xs text-muted-foreground">
          Create, rename, export or delete the workspaces you belong to
        </p>
      </div>

      {loading ? (
        <Card>
          <CardContent>
            <div className="h-32 animate-pulse bg-muted/50 rounded-lg" aria-busy="true" />
          </CardContent>
        </Card>
      ) : (
        <>
          <KpiGrid>
            <StatCard label="Workspaces" value={workspaces.length} />
            <StatCard label="Current" value={currentWorkspace?.name ?? 'None'} />
          </KpiGrid>

          {/* Create workspace */}
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className="text-xs">Create Workspace</CardTitle>
                <Button
                  size="sm"
                  variant="outline"
                  className="h-6 text-xs"
                  onClick={importWorkspace}
                >
                  Import from JSON
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-2">
              <div className="flex flex-col gap-1.5 sm:flex-row">
                <Input
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="Workspace name"
                  aria-label="New workspace name"
                  className="min-w-0 flex-1 h-6 text-xs"
                />
                <Input
                  value={newDesc}
                  onChange={(e) => setNewDesc(e.target.value)}
                  placeholder="Description (optional)"
                  aria-label="New workspace description"
                  className="min-w-0 flex-1 h-6 text-xs"
                />
                <Button
                  size="sm"
                  className="h-6 text-xs"
                  onClick={createWorkspace}
                  disabled={creating || !newName.trim()}
                >
                  {creating ? 'Creating...' : 'Create'}
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Workspace list */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Workspaces</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {workspaces.length === 0 ? (
                <p className="text-xs text-muted-foreground py-4 text-center">No workspaces yet</p>
              ) : (
                workspaces.map((ws) => (
                  <div
                    key={ws.id}
                    className={`px-3 py-2 rounded-md text-xs transition-colors ${
                      ws.id === currentWorkspace?.id
                        ? 'bg-primary/[0.08] border border-primary/40'
                        : 'hover:bg-muted/50 border border-transparent'
                    }`}
                  >
                    {editingWs === ws.id ? (
                      /* Edit mode */
                      <div className="space-y-2">
                        <div className="flex flex-col gap-1.5 sm:flex-row">
                          <Input
                            value={editName}
                            onChange={(e) => setEditName(e.target.value)}
                            placeholder="Name"
                            aria-label={`Name for ${ws.name}`}
                            className="min-w-0 flex-1 h-6 text-xs"
                          />
                          <Input
                            value={editDesc}
                            onChange={(e) => setEditDesc(e.target.value)}
                            placeholder="Description"
                            aria-label={`Description for ${ws.name}`}
                            className="min-w-0 flex-1 h-6 text-xs"
                          />
                        </div>
                        <div className="flex gap-1.5">
                          <Button size="sm" className="h-5 text-xs" onClick={saveEdit}>
                            Save
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 text-xs"
                            onClick={() => setEditingWs(null)}
                          >
                            Cancel
                          </Button>
                        </div>
                      </div>
                    ) : (
                      /* View mode */
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <div className="font-medium truncate">{ws.name}</div>
                          {ws.description && (
                            <div className="text-xs text-muted-foreground truncate">
                              {ws.description}
                            </div>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-2 shrink-0">
                          <span className="text-xs text-muted-foreground">
                            {ws.member_count ?? 0} members
                          </span>
                          {ws.id === currentWorkspace?.id && (
                            <span className="text-xs px-1.5 py-0.5 rounded-full bg-primary/10 text-primary">
                              Active
                            </span>
                          )}
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 text-xs"
                            onClick={() => startEdit(ws)}
                          >
                            Edit
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 text-xs"
                            onClick={() => exportWorkspace(ws.id, ws.name)}
                          >
                            Export
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 w-5 p-0 text-muted-foreground hover:text-destructive-text"
                            onClick={() => deleteWorkspace(ws.id)}
                            aria-label={`Delete ${ws.name}`}
                          >
                            <IconTrash className="h-3 w-3" />
                          </Button>
                        </div>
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

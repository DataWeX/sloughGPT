'use client'

import { Fragment, useState, useEffect, useCallback } from 'react'
import { Card, CardHeader, CardTitle, CardContent, Skeleton } from '@sloughgpt/strui'
import { apiGet } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { notify } from '@/lib/notify'
import { useRefreshShortcut } from '@/hooks/useRefreshShortcut'

interface PermissionsResponse {
  data: {
    roles: Record<string, { name: string; permissions: string[] }>
    all_permissions: Record<string, string[]>
    member_permissions: { user_id: string; username: string; role: string; permissions: string[] }[]
  }
}

const ROLE_COLORS: Record<string, string> = {
  owner: 'bg-warning/15 text-warning-text dark:bg-warning/10 dark:text-warning-text',
  admin: 'bg-info/15 text-info-text dark:bg-info/10 dark:text-info-text',
  user: 'bg-success/15 text-success-text dark:bg-success/10 dark:text-success-text',
  viewer: 'bg-muted text-muted-foreground',
}

const CATEGORY_LABELS: Record<string, string> = {
  model: 'Models',
  train: 'Training',
  chat: 'Chat',
  dataset: 'Datasets',
  knowledge: 'Knowledge',
  user: 'Users',
  tenant: 'Tenants',
  workspace: 'Workspaces',
  system: 'System',
}

/** Role→permission matrix — the `/workspace/members/permissions` page body. */
export function PermissionsPanel() {
  const { currentWorkspace } = useAuthStore()
  const [roles, setRoles] = useState<Record<string, { name: string; permissions: string[] }>>({})
  const [allPermissions, setAllPermissions] = useState<Record<string, string[]>>({})
  const [memberPerms, setMemberPerms] = useState<
    { user_id: string; username: string; role: string; permissions: string[] }[]
  >([])
  const [loading, setLoading] = useState(true)
  const [selectedRole, setSelectedRole] = useState<string | null>(null)

  const fetchPermissions = useCallback(async () => {
    if (!currentWorkspace?.id) {
      setLoading(false)
      return
    }
    try {
      const res = await apiGet<PermissionsResponse>(
        `/workspaces/${currentWorkspace.id}/permissions`,
      )
      if (res?.data) {
        // `if (res.data)` is truthy for an empty-list envelope too; the fields
        // inside it are then undefined and Object.keys threw during render.
        setRoles(res.data.roles ?? {})
        setAllPermissions(res.data.all_permissions ?? {})
        setMemberPerms(res.data.member_permissions ?? [])
      }
    } catch {
      notify.toast('Could not load permissions', { type: 'error' })
    } finally {
      setLoading(false)
    }
  }, [currentWorkspace?.id])

  useRefreshShortcut(fetchPermissions)

  useEffect(() => {
    fetchPermissions()
  }, [fetchPermissions])

  return (
    <section aria-labelledby="workspace-permissions-heading" className="space-y-4">
      <div className="space-y-1">
        <h2 id="workspace-permissions-heading" className="text-sm font-semibold text-foreground">
          Roles &amp; permissions
        </h2>
        <p className="text-xs text-muted-foreground">
          What each role can do, and the permissions held by every member
        </p>
      </div>

      {loading ? (
        <div className="space-y-4" aria-busy="true">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-64 w-full" />
        </div>
      ) : (
        <>
          {/* Role-Permission Matrix */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Role Permissions</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b">
                      <th className="text-left py-2 pr-4 font-medium">Permission</th>
                      {Object.keys(roles).map((role) => (
                        <th key={role} className="text-center py-2 px-2 font-medium">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[11px] font-medium ${ROLE_COLORS[role] || 'bg-muted'}`}
                          >
                            {role}
                          </span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(allPermissions).map(([category, perms]) => (
                      <Fragment key={`cat-${category}`}>
                        <tr className="border-b bg-muted/30">
                          <td
                            colSpan={Object.keys(roles).length + 1}
                            className="py-1.5 font-medium text-muted-foreground"
                          >
                            {CATEGORY_LABELS[category] || category}
                          </td>
                        </tr>
                        {perms.map((perm) => (
                          <tr key={perm} className="border-b border-border/40">
                            <td className="py-1.5 pr-4 text-muted-foreground">{perm}</td>
                            {Object.entries(roles).map(([role, { permissions }]) => (
                              <td key={role} className="text-center py-1.5 px-2">
                                {permissions.includes(perm) ? (
                                  <span className="text-success-text">✓</span>
                                ) : (
                                  <span className="text-muted-foreground">—</span>
                                )}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          {/* Member Permissions */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Member Permissions ({memberPerms.length})</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {memberPerms.length === 0 ? (
                <p className="text-xs text-muted-foreground text-center py-4">No members</p>
              ) : (
                memberPerms.map((m) => (
                  <button
                    key={m.user_id}
                    type="button"
                    aria-expanded={selectedRole === m.user_id}
                    onClick={() => setSelectedRole(selectedRole === m.user_id ? null : m.user_id)}
                    className="flex w-full items-center justify-between rounded-md border border-transparent px-3 py-2 text-left text-xs outline-none transition-colors hover:bg-muted/50 hover:border-border/40 focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="font-normal">{m.username || m.user_id}</div>
                    </div>
                    <span
                      className={`px-1.5 py-0.5 rounded text-[11px] font-medium ${ROLE_COLORS[m.role] || 'bg-muted'}`}
                    >
                      {m.role}
                    </span>
                  </button>
                ))
              )}

              {/* Expanded permission details */}
              {selectedRole && memberPerms.find((m) => m.user_id === selectedRole) && (
                <div className="mt-2 p-3 rounded-md bg-muted/30 border">
                  <p className="text-xs font-medium mb-2">
                    {memberPerms.find((m) => m.user_id === selectedRole)?.username} permissions:
                  </p>
                  <div className="flex flex-wrap gap-1">
                    {memberPerms
                      .find((m) => m.user_id === selectedRole)
                      ?.permissions.map((p) => (
                        <span
                          key={p}
                          className="px-1.5 py-0.5 rounded bg-background text-[11px] border"
                        >
                          {p}
                        </span>
                      ))}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </section>
  )
}

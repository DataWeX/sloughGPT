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
import { IconTrash, IconRefresh } from '@/components/icons/NavIcons'
import { apiGet, apiPost, apiPut, apiDelete } from '@/lib/http-client'
import { notify } from '@/lib/notify'
import { logger } from '@/lib/dev-log'

interface User {
  id: string
  username: string
  email: string
  role: string
  status: string
  display_name: string
  tenant_id: string
  created_at: string
  last_login_at: string
}

interface UsersResponse {
  data: User[]
  meta: { total: number }
}

/**
 * Account directory — the retired `/users` page, folded into the Members tab
 * (card 20261201_102959). Workspace membership and account administration are
 * two views of the same people, so they live one scroll apart, not on two
 * pages. Every request below is byte-identical to the old page's.
 */
export function UsersPanel() {
  const [users, setUsers] = useState<User[]>([])
  const [loading, setLoading] = useState(true)
  const [creating, setCreating] = useState(false)
  const [newUsername, setNewUsername] = useState('')
  const [newEmail, setNewEmail] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [newRole, setNewRole] = useState('user')
  const [editingUser, setEditingUser] = useState<string | null>(null)
  const [editEmail, setEditEmail] = useState('')
  const [editRole, setEditRole] = useState('')
  const [editStatus, setEditStatus] = useState('')

  const fetchUsers = useCallback(async () => {
    try {
      const res = await apiGet<UsersResponse>('/users')
      setUsers(res?.data ?? [])
    } catch {
      logger.warning('Could not fetch users')
    } finally {
      setLoading(false)
    }
  }, [])

  const createUser = async () => {
    if (!newUsername.trim() || !newEmail.trim() || !newPassword.trim()) return
    setCreating(true)
    try {
      await apiPost('/users', {
        username: newUsername,
        email: newEmail,
        password: newPassword,
        role: newRole,
      })
      setNewUsername('')
      setNewEmail('')
      setNewPassword('')
      setNewRole('user')
      await fetchUsers()
      notify.toast('User created', { type: 'success' })
    } catch {
      notify.toast('Could not create user', { type: 'error' })
    } finally {
      setCreating(false)
    }
  }

  const deleteUser = async (id: string, username: string) => {
    if (!confirm(`Delete user "${username}"? This cannot be undone.`)) return
    try {
      await apiDelete(`/users/${id}`)
      await fetchUsers()
      notify.toast('User deleted', { type: 'success' })
    } catch {
      notify.toast('Could not delete user', { type: 'error' })
    }
  }

  const startEdit = (user: User) => {
    setEditingUser(user.id)
    setEditEmail(user.email)
    setEditRole(user.role)
    setEditStatus(user.status)
  }

  const saveEdit = async () => {
    if (!editingUser) return
    try {
      await apiPut(`/users/${editingUser}`, {
        email: editEmail,
        role: editRole,
        status: editStatus,
      })
      setEditingUser(null)
      await fetchUsers()
      notify.toast('User updated', { type: 'success' })
    } catch {
      notify.toast('Could not update user', { type: 'error' })
    }
  }

  useEffect(() => {
    fetchUsers()
  }, [fetchUsers])

  const activeUsers = users.filter((u) => u.status === 'active')
  const adminUsers = users.filter((u) => u.role === 'admin' || u.role === 'owner')

  return (
    <section aria-labelledby="workspace-users-heading" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div className="space-y-1">
          <h2 id="workspace-users-heading" className="text-sm font-semibold text-foreground">
            User accounts
          </h2>
          <p className="text-xs text-muted-foreground">Accounts that can join a workspace</p>
        </div>
        <Button size="sm" variant="ghost" className="h-6 text-xs" onClick={() => fetchUsers()}>
          <IconRefresh className="h-3 w-3 mr-1" /> Refresh
        </Button>
      </div>

      {loading ? (
        <div className="space-y-4" aria-busy="true">
          <KpiGrid>
            <StatCard label="Loading" value="—" />
            <StatCard label="Loading" value="—" />
            <StatCard label="Loading" value="—" />
          </KpiGrid>
          <Card>
            <CardContent>
              <div className="h-48 animate-pulse bg-muted/50 rounded-lg" />
            </CardContent>
          </Card>
        </div>
      ) : (
        <>
          <KpiGrid>
            <StatCard label="Total Users" value={users.length} />
            <StatCard label="Active" value={activeUsers.length} />
            <StatCard label="Admins" value={adminUsers.length} />
          </KpiGrid>

          {/* Create user */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Create User</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                <Input
                  value={newUsername}
                  onChange={(e) => setNewUsername(e.target.value)}
                  placeholder="Username"
                  className="h-6 text-xs"
                />
                <Input
                  value={newEmail}
                  onChange={(e) => setNewEmail(e.target.value)}
                  placeholder="Email"
                  type="email"
                  className="h-6 text-xs"
                />
                <Input
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="Password (min 8 chars)"
                  type="password"
                  className="h-6 text-xs"
                />
                <select
                  value={newRole}
                  onChange={(e) => setNewRole(e.target.value)}
                  aria-label="Role for new user"
                  className="h-6 text-xs rounded-md border border-border bg-background px-2"
                >
                  <option value="viewer">Viewer</option>
                  <option value="user">User</option>
                  <option value="admin">Admin</option>
                </select>
              </div>
              <Button
                size="sm"
                className="h-6 text-xs"
                onClick={createUser}
                disabled={
                  creating || !newUsername.trim() || !newEmail.trim() || !newPassword.trim()
                }
              >
                {creating ? 'Creating...' : 'Create User'}
              </Button>
            </CardContent>
          </Card>

          {/* User list */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Users</CardTitle>
            </CardHeader>
            <CardContent className="space-y-0.5">
              {users.length === 0 ? (
                <p className="text-xs text-muted-foreground py-4 text-center">No users yet</p>
              ) : (
                users.map((u) => (
                  <div
                    key={u.id}
                    className="px-3 py-2 rounded-md hover:bg-muted/50 transition-colors"
                  >
                    {editingUser === u.id ? (
                      /* Edit mode */
                      <div className="space-y-2">
                        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
                          <Input
                            value={editEmail}
                            onChange={(e) => setEditEmail(e.target.value)}
                            placeholder="Email"
                            aria-label={`Email for ${u.username}`}
                            className="h-6 text-xs"
                          />
                          <select
                            value={editRole}
                            onChange={(e) => setEditRole(e.target.value)}
                            aria-label={`Role for ${u.username}`}
                            className="h-6 text-xs rounded-md border border-border bg-background px-2"
                          >
                            <option value="viewer">Viewer</option>
                            <option value="user">User</option>
                            <option value="admin">Admin</option>
                            <option value="owner">Owner</option>
                          </select>
                          <select
                            value={editStatus}
                            onChange={(e) => setEditStatus(e.target.value)}
                            aria-label={`Status for ${u.username}`}
                            className="h-6 text-xs rounded-md border border-border bg-background px-2"
                          >
                            <option value="active">Active</option>
                            <option value="inactive">Inactive</option>
                            <option value="suspended">Suspended</option>
                          </select>
                        </div>
                        <div className="flex gap-1.5">
                          <Button size="sm" className="h-5 text-xs" onClick={saveEdit}>
                            Save
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 text-xs"
                            onClick={() => setEditingUser(null)}
                          >
                            Cancel
                          </Button>
                        </div>
                      </div>
                    ) : (
                      /* View mode */
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-normal text-xs">{u.username}</span>
                            <span
                              className={`text-xs px-1.5 py-0.5 rounded-full ${
                                u.role === 'owner'
                                  ? 'bg-accent/15 text-accent'
                                  : u.role === 'admin'
                                    ? 'bg-info/15 text-info-text dark:bg-info/15 dark:text-info-text'
                                    : 'bg-muted text-muted-foreground'
                              }`}
                            >
                              {u.role}
                            </span>
                            <span
                              className={`text-xs px-1.5 py-0.5 rounded-full ${
                                u.status === 'active'
                                  ? 'bg-success/15 text-success-text dark:bg-success/15 dark:text-success-text'
                                  : 'bg-destructive/15 text-destructive-text dark:bg-destructive/15 dark:text-destructive-text'
                              }`}
                            >
                              {u.status}
                            </span>
                          </div>
                          <div className="text-xs text-muted-foreground mt-0.5">
                            {u.email} · {u.display_name || '—'} · Last login:{' '}
                            {u.last_login_at
                              ? new Date(u.last_login_at).toLocaleDateString()
                              : 'Never'}
                          </div>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 text-xs"
                            onClick={() => startEdit(u)}
                          >
                            Edit
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-5 w-5 p-0 text-muted-foreground hover:text-destructive-text"
                            onClick={() => deleteUser(u.id, u.username)}
                            aria-label={`Delete ${u.username}`}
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

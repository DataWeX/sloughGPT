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
import { IconPlus, IconTrash, IconUpload } from '@/components/icons/NavIcons'
import { apiGet, apiPost, apiDelete } from '@/lib/http-client'
import { useAuthStore } from '@/lib/auth'
import { notify } from '@/lib/notify'
import { logger } from '@/lib/dev-log'

interface Member {
  user_id: string
  username: string
  email: string
  role: string
  joined_at?: string
}

interface MembersResponse {
  data: Member[]
}

/**
 * Workspace roster — the `/workspace/members` page body, now the Members tab.
 * The workspace itself is chosen by the header switcher (one source:
 * `useAuthStore().currentWorkspace`), not by a second in-page selector.
 */
export function MembersTab() {
  const { currentWorkspace } = useAuthStore()
  const [members, setMembers] = useState<Member[]>([])
  const [loading, setLoading] = useState(true)
  const [addMemberId, setAddMemberId] = useState('')
  const [addMemberRole, setAddMemberRole] = useState('member')
  const [inviteEmail, setInviteEmail] = useState('')
  const [inviteRole, setInviteRole] = useState('user')
  const [inviting, setInviting] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [bulkInput, setBulkInput] = useState('')
  const [bulkRole, setBulkRole] = useState('user')
  const [bulkImporting, setBulkImporting] = useState(false)
  const [showBulkImport, setShowBulkImport] = useState(false)

  const fetchMembers = useCallback(async () => {
    if (!currentWorkspace?.id) {
      setLoading(false)
      setMembers([])
      return
    }
    setLoading(true)
    try {
      const res = await apiGet<MembersResponse>(`/workspaces/${currentWorkspace.id}/members`)
      setMembers(res?.data ?? [])
    } catch {
      logger.warning('Could not fetch members')
    } finally {
      setLoading(false)
    }
  }, [currentWorkspace?.id])

  useEffect(() => {
    fetchMembers()
  }, [fetchMembers])

  const addMember = async () => {
    if (!currentWorkspace?.id || !addMemberId.trim()) return
    try {
      await apiPost(`/workspaces/${currentWorkspace.id}/members`, {
        user_id: addMemberId,
        role: addMemberRole,
      })
      setAddMemberId('')
      await fetchMembers()
      notify.toast('Member added', { type: 'success' })
    } catch {
      notify.toast('Could not add member', { type: 'error' })
    }
  }

  const removeMember = async (userId: string) => {
    if (!currentWorkspace?.id) return
    if (!confirm('Remove this member from the workspace?')) return
    try {
      await apiDelete(`/workspaces/${currentWorkspace.id}/members/${userId}`)
      await fetchMembers()
      notify.toast('Member removed', { type: 'success' })
    } catch {
      notify.toast('Could not remove member', { type: 'error' })
    }
  }

  const inviteMember = async () => {
    if (!currentWorkspace?.id || !inviteEmail.trim()) return
    setInviting(true)
    try {
      await apiPost(`/workspaces/${currentWorkspace.id}/invite`, {
        email: inviteEmail,
        role: inviteRole,
      })
      setInviteEmail('')
      await fetchMembers()
      notify.toast('Member invited', { type: 'success' })
    } catch {
      notify.toast('Could not invite member', { type: 'error' })
    } finally {
      setInviting(false)
    }
  }

  const bulkImport = async () => {
    if (!currentWorkspace?.id || !bulkInput.trim()) return
    setBulkImporting(true)
    try {
      const lines = bulkInput
        .split('\n')
        .map((l) => l.trim())
        .filter(Boolean)
      const rows = lines.map((line) => {
        const parts = line.split(',').map((p) => p.trim())
        if (parts[0].includes('@')) {
          return { email: parts[0], role: parts[1] || bulkRole }
        }
        return { user_id: parts[0], role: parts[1] || bulkRole }
      })
      const res = await apiPost<{ data: { added: number; skipped: number; errors: string[] } }>(
        `/workspaces/${currentWorkspace.id}/members/bulk`,
        { members: rows },
      )
      const data = res?.data
      setBulkInput('')
      setShowBulkImport(false)
      await fetchMembers()
      if (data) {
        notify.toast(`Imported ${data.added} member(s), ${data.skipped} skipped`, {
          type: 'success',
        })
        if (data.errors?.length > 0) {
          notify.toast(`${data.errors.length} error(s) during import`, { type: 'error' })
        }
      }
    } catch {
      notify.toast('Could not import members', { type: 'error' })
    } finally {
      setBulkImporting(false)
    }
  }

  const filteredMembers = members.filter(
    (m) =>
      m.username.toLowerCase().includes(searchQuery.toLowerCase()) ||
      m.email.toLowerCase().includes(searchQuery.toLowerCase()) ||
      m.role.toLowerCase().includes(searchQuery.toLowerCase()),
  )

  const roleCounts = members.reduce(
    (acc, m) => {
      acc[m.role] = (acc[m.role] || 0) + 1
      return acc
    },
    {} as Record<string, number>,
  )

  return (
    <section aria-labelledby="workspace-members-heading" className="space-y-4">
      <div className="space-y-1">
        <h2 id="workspace-members-heading" className="text-sm font-semibold text-foreground">
          Workspace members
        </h2>
        <p className="text-xs text-muted-foreground">
          {currentWorkspace?.name
            ? `People with access to ${currentWorkspace.name}`
            : 'Select a workspace to manage its members'}
        </p>
      </div>

      {!currentWorkspace?.id ? (
        <Card>
          <CardContent className="py-8 text-center text-xs text-muted-foreground">
            Select a workspace to view members
          </CardContent>
        </Card>
      ) : (
        <>
          <KpiGrid>
            <StatCard label="Total Members" value={members.length} />
            <StatCard label="Admins" value={roleCounts['admin'] ?? 0} />
            <StatCard label="Members" value={roleCounts['member'] ?? 0} />
            <StatCard label="Viewers" value={roleCounts['viewer'] ?? 0} />
          </KpiGrid>

          {/* Add member form */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Add Member by ID</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-2">
                <Input
                  value={addMemberId}
                  onChange={(e) => setAddMemberId(e.target.value)}
                  placeholder="User ID"
                  className="min-w-0 flex-1 h-6 text-xs"
                />
                <select
                  value={addMemberRole}
                  onChange={(e) => setAddMemberRole(e.target.value)}
                  aria-label="Role for added member"
                  className="h-6 text-xs rounded-md border border-border bg-background px-2"
                >
                  <option value="viewer">Viewer</option>
                  <option value="member">Member</option>
                  <option value="admin">Admin</option>
                </select>
                <Button
                  size="sm"
                  className="h-6 text-xs"
                  onClick={addMember}
                  disabled={!addMemberId.trim()}
                >
                  <IconPlus className="h-3 w-3 mr-1" />
                  Add
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Invite by email */}
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-xs">Invite by Email</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-2">
                <Input
                  type="email"
                  value={inviteEmail}
                  onChange={(e) => setInviteEmail(e.target.value)}
                  placeholder="user@example.com"
                  className="min-w-0 flex-1 h-6 text-xs"
                />
                <select
                  value={inviteRole}
                  onChange={(e) => setInviteRole(e.target.value)}
                  aria-label="Role for invited member"
                  className="h-6 text-xs rounded-md border border-border bg-background px-2"
                >
                  <option value="viewer">Viewer</option>
                  <option value="user">User</option>
                  <option value="admin">Admin</option>
                </select>
                <Button
                  size="sm"
                  className="h-6 text-xs"
                  onClick={inviteMember}
                  disabled={!inviteEmail.trim() || inviting}
                >
                  <IconPlus className="h-3 w-3 mr-1" />
                  {inviting ? 'Inviting...' : 'Invite'}
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Bulk Import */}
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className="text-xs">Bulk Import</CardTitle>
                <Button
                  size="sm"
                  variant="ghost"
                  className="h-6 text-xs"
                  onClick={() => setShowBulkImport(!showBulkImport)}
                  aria-expanded={showBulkImport}
                >
                  <IconUpload className="h-3 w-3 mr-1" />
                  {showBulkImport ? 'Cancel' : 'Import'}
                </Button>
              </div>
            </CardHeader>
            {showBulkImport && (
              <CardContent className="space-y-2">
                <p className="text-xs text-muted-foreground">
                  One user ID or email per line. Optional role after comma (default: {bulkRole}).
                </p>
                <textarea
                  value={bulkInput}
                  onChange={(e) => setBulkInput(e.target.value)}
                  placeholder={'user-id-1\nuser-id-2,admin\nuser@example.com,viewer'}
                  aria-label="Members to import, one per line"
                  className="w-full h-24 text-xs rounded-md border border-border bg-background px-2 py-1 resize-none"
                />
                <div className="flex flex-wrap gap-2">
                  <select
                    value={bulkRole}
                    onChange={(e) => setBulkRole(e.target.value)}
                    aria-label="Default role for imported members"
                    className="h-6 text-xs rounded-md border border-border bg-background px-2"
                  >
                    <option value="viewer">Default: Viewer</option>
                    <option value="user">Default: User</option>
                    <option value="admin">Default: Admin</option>
                  </select>
                  <Button
                    size="sm"
                    className="h-6 text-xs"
                    onClick={bulkImport}
                    disabled={!bulkInput.trim() || bulkImporting}
                  >
                    <IconUpload className="h-3 w-3 mr-1" />
                    {bulkImporting ? 'Importing...' : 'Import All'}
                  </Button>
                </div>
              </CardContent>
            )}
          </Card>

          {/* Members list */}
          <Card>
            <CardHeader className="pb-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="text-xs">Members</CardTitle>
                <Input
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search..."
                  aria-label="Search members"
                  className="w-full sm:w-48 h-6 text-xs"
                />
              </div>
            </CardHeader>
            <CardContent className="space-y-1">
              {loading ? (
                <div className="h-32 animate-pulse bg-muted/50 rounded" aria-busy="true" />
              ) : filteredMembers.length === 0 ? (
                <p className="text-xs text-muted-foreground py-4 text-center">
                  {searchQuery ? 'No members match search' : 'No members in this workspace'}
                </p>
              ) : (
                filteredMembers.map((m) => (
                  <div
                    key={m.user_id}
                    className="flex items-center justify-between px-3 py-2 rounded-md text-xs hover:bg-muted/50 border border-transparent hover:border-border/40"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="font-normal">{m.username}</div>
                      <div className="text-muted-foreground">{m.email}</div>
                    </div>
                    <div className="flex items-center gap-3 shrink-0">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                          m.role === 'admin'
                            ? 'bg-info/15 text-info-text dark:bg-info/10 dark:text-info-text'
                            : m.role === 'member'
                              ? 'bg-success/15 text-success-text dark:bg-success/10 dark:text-success-text'
                              : 'bg-muted text-muted-foreground'
                        }`}
                      >
                        {m.role}
                      </span>
                      {m.joined_at && (
                        <span className="hidden text-muted-foreground whitespace-nowrap sm:inline">
                          Joined {new Date(m.joined_at).toLocaleDateString()}
                        </span>
                      )}
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-5 w-5 p-0 text-muted-foreground hover:text-destructive-text"
                        onClick={() => removeMember(m.user_id)}
                        aria-label={`Remove ${m.username}`}
                      >
                        <IconTrash className="h-3 w-3" />
                      </Button>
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

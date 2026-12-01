'use client'

import type { ReactNode } from 'react'
import { Button } from '@sloughgpt/strui'
import { useRouter } from '@/vite/next-compat/navigation'
import { PageContainer } from '@/components/PageContainer'
import { WorkspaceSwitcher } from '@/components/WorkspaceSwitcher'
import { WorkspaceTabBar } from '@/components/workspace/WorkspaceTabBar'
import type { WorkspaceTabId } from '@/components/workspace/workspace-tabs'
import { useAuthStore } from '@/lib/auth'
import { OverviewTab } from '@/components/workspace/tabs/OverviewTab'
import { MembersTab } from '@/components/workspace/tabs/MembersTab'
import { PermissionsPanel } from '@/components/workspace/tabs/PermissionsPanel'
import { UsersPanel } from '@/components/workspace/tabs/UsersPanel'
import { DataTab } from '@/components/workspace/tabs/DataTab'
import { SearchPanel } from '@/components/workspace/tabs/SearchPanel'
import { UsageTab } from '@/components/workspace/tabs/UsageTab'
import { AuditPanel } from '@/components/workspace/tabs/AuditPanel'
import { SettingsTab } from '@/components/workspace/tabs/SettingsTab'
import { WorkspacesPanel } from '@/components/workspace/tabs/WorkspacesPanel'
import { ApiKeysPanel } from '@/components/workspace/tabs/ApiKeysPanel'
import { NotificationsPanel } from '@/components/workspace/tabs/NotificationsPanel'

/**
 * ONE workspace page (card 20261201_102959) — the 13 tenancy routes collapsed
 * into five in-page tabs persisted as `/workspace?tab=<id>`:
 *
 *   overview  <- /workspace
 *   members   <- /workspace/members + /workspace/members/permissions + /users
 *   data      <- /workspace/data + /workspace/data/search
 *   usage     <- /workspace/usage + /workspace/audit
 *   settings  <- /workspace/settings + /settings/workspace
 *                + /workspace/settings/api-keys + /workspace/settings/notifications
 *                + /workspaces
 *
 * Every retired path 307s into the matching tab (lib/redirects.ts), so old
 * links and bookmarks keep working. Sections are stacked with headings rather
 * than nested in more chrome; only the active tab's panels mount, so opening
 * the page does not fetch all five surfaces at once.
 */
export default function WorkspacePage() {
  const router = useRouter()
  const { currentWorkspace } = useAuthStore()

  const panels: Record<WorkspaceTabId, ReactNode> = {
    overview: <OverviewTab />,
    members: (
      <div className="space-y-6">
        <MembersTab />
        <PermissionsPanel />
        <UsersPanel />
      </div>
    ),
    data: (
      <div className="space-y-6">
        <DataTab />
        <SearchPanel />
      </div>
    ),
    usage: (
      <div className="space-y-6">
        <UsageTab />
        <AuditPanel />
      </div>
    ),
    settings: (
      <div className="space-y-6">
        <SettingsTab />
        <WorkspacesPanel />
        <ApiKeysPanel />
        <NotificationsPanel />
      </div>
    ),
  }

  return (
    <PageContainer
      title="Workspace"
      subtitle={
        currentWorkspace?.name
          ? `${currentWorkspace.name} — members, data, usage and settings`
          : 'Members, data, usage and settings for your workspace'
      }
      headerRight={
        <div className="flex items-center gap-2">
          <WorkspaceSwitcher />
          <Button
            variant="ghost"
            size="sm"
            className="h-7 text-xs"
            onClick={() => router.push('/workspace?tab=settings')}
          >
            Manage
          </Button>
        </div>
      }
    >
      <WorkspaceTabBar panels={panels} />
    </PageContainer>
  )
}

'use client'

import type { ReactNode } from 'react'
import { PageContainer } from '@/components/composed/PageContainer'
import { SectionErrorBoundary } from '@/components/SectionErrorBoundary'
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
/**
 * Each panel is its own failure domain. A tab stacks two to four panels, so one
 * thrower used to blank the whole section; the boundary's Retry remounts only
 * the panel that failed.
 */
function Panel({ name, children }: { name: string; children: ReactNode }) {
  return <SectionErrorBoundary sectionName={name}>{children}</SectionErrorBoundary>
}

export default function WorkspacePage() {
  const { currentWorkspace } = useAuthStore()

  const panels: Record<WorkspaceTabId, ReactNode> = {
    overview: (
      <Panel name="Overview">
        <OverviewTab />
      </Panel>
    ),
    members: (
      <div className="space-y-6">
        <Panel name="Members">
          <MembersTab />
        </Panel>
        <Panel name="Permissions">
          <PermissionsPanel />
        </Panel>
        <Panel name="User accounts">
          <UsersPanel />
        </Panel>
      </div>
    ),
    data: (
      <div className="space-y-6">
        <Panel name="Shared data">
          <DataTab />
        </Panel>
        <Panel name="Search">
          <SearchPanel />
        </Panel>
      </div>
    ),
    usage: (
      <div className="space-y-6">
        <Panel name="Usage">
          <UsageTab />
        </Panel>
        <Panel name="Audit trail">
          <AuditPanel />
        </Panel>
      </div>
    ),
    settings: (
      <div className="space-y-6">
        <Panel name="Workspace settings">
          <SettingsTab />
        </Panel>
        <Panel name="Your workspaces">
          <WorkspacesPanel />
        </Panel>
        <Panel name="API keys">
          <ApiKeysPanel />
        </Panel>
        <Panel name="Notifications">
          <NotificationsPanel />
        </Panel>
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
    >
      <WorkspaceTabBar panels={panels} />
    </PageContainer>
  )
}

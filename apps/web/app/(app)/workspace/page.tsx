'use client'

import type { ReactNode } from 'react'
import { useCallback, useState } from 'react'
import { Button, SectionHeader, Tabs, TabsContent, TabsList, TabsTrigger } from '@sloughgpt/strui'
import { RefreshCw } from 'lucide-react'
import { PageContainer } from '@/components/PageContainer'
import { SectionErrorBoundary } from '@/components/SectionErrorBoundary'
import { WorkspaceSwitcher } from '@/components/WorkspaceSwitcher'
import { ApiKeysPanel } from '@/components/workspace/panels/ApiKeysPanel'
import { AuditPanel } from '@/components/workspace/panels/AuditPanel'
import { DataPanel } from '@/components/workspace/panels/DataPanel'
import { MembersPanel } from '@/components/workspace/panels/MembersPanel'
import { NotificationsPanel } from '@/components/workspace/panels/NotificationsPanel'
import { OverviewPanel } from '@/components/workspace/panels/OverviewPanel'
import { PermissionsPanel } from '@/components/workspace/panels/PermissionsPanel'
import { SearchPanel } from '@/components/workspace/panels/SearchPanel'
import { SettingsPanel } from '@/components/workspace/panels/SettingsPanel'
import { UsagePanel } from '@/components/workspace/panels/UsagePanel'
import { UsersPanel } from '@/components/workspace/panels/UsersPanel'
import { useRefreshShortcut } from '@/hooks/useRefreshShortcut'
import { useAuthStore } from '@/lib/auth'
import { useRouter, useSearchParams } from '@/vite/next-compat/navigation'

/**
 * /workspace — one page, five tabs.
 *
 * The tenancy surface used to be thirteen routes, four of them sidebar entries
 * for one concept. Everything lives here now; the tab is URL state
 * (`?tab=members`) so a link into a section is still a link.
 *
 * The one route that stays outside this page is /workspaces: it is the list of
 * workspaces (create / delete), a different noun from "the workspace you are
 * in" — folding a CRUD list of workspaces into a workspace's Settings tab
 * would be a different page wearing a tab's clothes.
 */

const TABS = [
  { value: 'overview', label: 'Overview' },
  { value: 'members', label: 'Members' },
  { value: 'data', label: 'Data' },
  { value: 'usage', label: 'Usage' },
  { value: 'settings', label: 'Settings' },
] as const

type TabValue = (typeof TABS)[number]['value']

const DEFAULT_TAB: TabValue = 'overview'

function asTab(value: string | null): TabValue {
  return TABS.some((tab) => tab.value === value) ? (value as TabValue) : DEFAULT_TAB
}

/**
 * Each panel is its own failure domain. On the old routes a throwing panel
 * blanked one page; stacked in a tab it would blank the whole section — so the
 * boundary is per panel, not per page, and the Retry remounts only that panel.
 */
function Panel({ name, children }: { name: string; children: ReactNode }) {
  return <SectionErrorBoundary sectionName={name}>{children}</SectionErrorBoundary>
}

export default function WorkspacePage() {
  const router = useRouter()
  const searchParams = useSearchParams()
  const currentWorkspace = useAuthStore((state) => state.currentWorkspace)
  const [revision, setRevision] = useState(0)

  const tab = asTab(searchParams.get('tab'))

  const refresh = useCallback(() => setRevision((n) => n + 1), [])
  useRefreshShortcut(refresh)

  const selectTab = useCallback(
    (next: string) => {
      const params = new URLSearchParams(searchParams.toString())
      if (next === DEFAULT_TAB) params.delete('tab')
      else params.set('tab', next)
      const query = params.toString()
      router.replace(query ? `/workspace?${query}` : '/workspace')
    },
    [router, searchParams],
  )

  // Remount the active tab's panels on refresh — every panel fetches on mount,
  // so one key bump is a whole-page refresh without a new fetch layer.
  const panelKey = `${tab}:${revision}`

  return (
    <PageContainer
      title="Workspace"
      subtitle={
        currentWorkspace
          ? `${currentWorkspace.name} — people, data, spend and settings`
          : 'People, data, spend and settings'
      }
      headerRight={
        <div className="flex items-center gap-2">
          {/* the mobile app header carries its own switcher below lg */}
          <div className="hidden lg:block">
            <WorkspaceSwitcher />
          </div>
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={refresh}
            aria-label="Refresh workspace data"
            title="Refresh (r)"
          >
            <RefreshCw className="h-4 w-4" />
          </Button>
        </div>
      }
      maxWidth="max-w-6xl"
    >
      <Tabs value={tab} onValueChange={selectTab}>
        <TabsList aria-label="Workspace sections" className="max-w-full overflow-x-auto">
          {TABS.map((item) => (
            <TabsTrigger key={item.value} value={item.value}>
              {item.label}
            </TabsTrigger>
          ))}
        </TabsList>

        <TabsContent value="overview" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <Panel name="Overview">
              <OverviewPanel />
            </Panel>
          </div>
        </TabsContent>

        <TabsContent value="members" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <Panel name="Members">
              <MembersPanel />
            </Panel>
            <SectionHeader
              title="Permissions"
              description="What each role can do in this workspace."
            />
            <Panel name="Permissions">
              <PermissionsPanel />
            </Panel>
            <SectionHeader
              title="All user accounts"
              description="Every account on this installation."
            />
            <Panel name="User accounts">
              <UsersPanel />
            </Panel>
          </div>
        </TabsContent>

        <TabsContent value="data" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <Panel name="Shared data">
              <DataPanel />
            </Panel>
            <SectionHeader title="Search" description="Find a dataset or knowledge item by name." />
            <Panel name="Search">
              <SearchPanel />
            </Panel>
          </div>
        </TabsContent>

        <TabsContent value="usage" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <Panel name="Usage">
              <UsagePanel />
            </Panel>
            <SectionHeader
              title="Audit trail"
              description="Every action taken in this workspace."
            />
            <Panel name="Audit trail">
              <AuditPanel />
            </Panel>
          </div>
        </TabsContent>

        <TabsContent value="settings" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <Panel name="Workspace settings">
              <SettingsPanel />
            </Panel>
            <SectionHeader title="API keys" description="Programmatic access to this workspace." />
            <Panel name="API keys">
              <ApiKeysPanel />
            </Panel>
            <SectionHeader
              title="Notifications"
              description="What this workspace tells you about."
            />
            <Panel name="Notifications">
              <NotificationsPanel />
            </Panel>
          </div>
        </TabsContent>
      </Tabs>
    </PageContainer>
  )
}

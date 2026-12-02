'use client'

import { useCallback, useState } from 'react'
import { Button, SectionHeader, Tabs, TabsContent, TabsList, TabsTrigger } from '@sloughgpt/strui'
import { RefreshCw } from 'lucide-react'
import { PageContainer } from '@/components/PageContainer'
import { WorkspaceSwitcher } from '@/components/WorkspaceSwitcher'
import { AuditPanel } from '@/components/workspace/panels/AuditPanel'
import { ApiKeysPanel } from '@/components/workspace/panels/ApiKeysPanel'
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
 * The tenancy surface used to be thirteen routes, four of them sidebar
 * entries for one concept. Everything lives here now; the tab is URL state
 * (`?tab=members`) so a link into a section is still a link.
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
            <OverviewPanel />
          </div>
        </TabsContent>

        <TabsContent value="members" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <MembersPanel />
            <SectionHeader
              title="Permissions"
              description="What each role can do in this workspace."
            />
            <PermissionsPanel />
            <SectionHeader
              title="All user accounts"
              description="Every account on this installation."
            />
            <UsersPanel />
          </div>
        </TabsContent>

        <TabsContent value="data" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <DataPanel />
            <SectionHeader title="Search" description="Find a dataset or knowledge item by name." />
            <SearchPanel />
          </div>
        </TabsContent>

        <TabsContent value="usage" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <UsagePanel />
            <SectionHeader
              title="Audit trail"
              description="Every action taken in this workspace."
            />
            <AuditPanel />
          </div>
        </TabsContent>

        <TabsContent value="settings" className="space-y-6">
          <div key={panelKey} className="space-y-6">
            <SettingsPanel />
            <SectionHeader title="API keys" description="Programmatic access to this workspace." />
            <ApiKeysPanel />
            <SectionHeader
              title="Notifications"
              description="What this workspace tells you about."
            />
            <NotificationsPanel />
          </div>
        </TabsContent>
      </Tabs>
    </PageContainer>
  )
}

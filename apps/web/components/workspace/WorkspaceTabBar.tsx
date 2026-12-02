'use client'

import { useEffect, useState, type ReactNode } from 'react'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@sloughgpt/strui'
import { useRouter, useSearchParams } from '@/vite/next-compat/navigation'
import { useLocale } from '@/hooks/useLocale'
import {
  WORKSPACE_TABS,
  normalizeWorkspaceTab,
  workspaceTabHref,
  type WorkspaceTabId,
} from './workspace-tabs'

/**
 * The one workspace tab bar (card 20261201_102959).
 *
 * - `role="tablist"` / `role="tab"` / `aria-selected` / `aria-controls` and the
 *   ArrowLeft/ArrowRight/Home/End roving focus all come from `@sloughgpt/strui`
 *   `Tabs` — no second a11y implementation to drift.
 * - Selection lives in the URL (`?tab=<id>`), so every tab is linkable, the
 *   back button works, and a reload lands where the user was.
 * - Only the active panel mounts. Each panel owns its own fetches, so mounting
 *   all five would fire the whole workspace API surface on open.
 * - Unknown `?tab=` falls back to `overview` instead of rendering nothing.
 */
export function WorkspaceTabBar({
  panels,
  ariaLabel = 'Workspace sections',
}: {
  panels: Record<WorkspaceTabId, ReactNode>
  ariaLabel?: string
}) {
  const router = useRouter()
  const searchParams = useSearchParams()
  const { t } = useSafeLocale()

  const urlTab = normalizeWorkspaceTab(searchParams.get('tab'))
  // The URL is the source of truth, but the router replace is a transition:
  // driving the tab purely from searchParams makes a second arrow-key press
  // read the stale tab and select the same neighbour twice. Keep an optimistic
  // copy and re-seed it whenever the URL actually changes (back/forward too).
  const [active, setActive] = useState(urlTab)
  useEffect(() => setActive(urlTab), [urlTab])

  const handleChange = (next: string) => {
    const tab = normalizeWorkspaceTab(next)
    setActive(tab)
    router.replace(workspaceTabHref(tab))
  }

  return (
    <Tabs value={active} onValueChange={handleChange}>
      <TabsList
        aria-label={ariaLabel}
        className="h-auto w-full max-w-full justify-start gap-1 overflow-x-auto rounded-lg p-1"
      >
        {WORKSPACE_TABS.map((tab) => (
          <TabsTrigger key={tab.id} value={tab.id} className="shrink-0 px-3 py-1.5 text-xs">
            {t(tab.labelKey)}
          </TabsTrigger>
        ))}
      </TabsList>

      {WORKSPACE_TABS.map((tab) => (
        <TabsContent key={tab.id} value={tab.id} className="space-y-4">
          {panels[tab.id]}
        </TabsContent>
      ))}
    </Tabs>
  )
}

/** Safe locale — unit tests may render without a LocaleProvider. */
function useSafeLocale(): { t: (key: string) => string } {
  try {
    return useLocale()
  } catch {
    return { t: (key: string) => key }
  }
}

/**
 * Workspace tab vocabulary — the single declaration of the five in-page tabs
 * (card 20261201_102959). URL form is `/workspace?tab=<id>`; every retired
 * `/workspace/*` route 307s to one of these ids (lib/redirects.ts).
 *
 * The ids are the contract: the tab bar, the redirect table, the command
 * palette deep links and the page's panel switch all read from here.
 */

export type WorkspaceTabId = 'overview' | 'members' | 'data' | 'usage' | 'settings'

export interface WorkspaceTab {
  id: WorkspaceTabId
  /** i18n key — labels reuse the surviving `nav.*` keys (no dangling refs). */
  labelKey: string
}

export const WORKSPACE_TABS: WorkspaceTab[] = [
  { id: 'overview', labelKey: 'nav.workspace_dashboard' },
  { id: 'members', labelKey: 'nav.members' },
  { id: 'data', labelKey: 'nav.shared_data' },
  { id: 'usage', labelKey: 'nav.usage' },
  { id: 'settings', labelKey: 'nav.workspace_settings' },
]

export const DEFAULT_WORKSPACE_TAB: WorkspaceTabId = 'overview'

const TAB_IDS = new Set<string>(WORKSPACE_TABS.map((t) => t.id))

export function isWorkspaceTabId(value: string | null | undefined): value is WorkspaceTabId {
  return typeof value === 'string' && TAB_IDS.has(value)
}

/**
 * `?tab=` -> a real tab. Missing or unknown values fall back to `overview`
 * (a stale bookmark must land on a working page, never a blank one).
 */
export function normalizeWorkspaceTab(value: string | null | undefined): WorkspaceTabId {
  return isWorkspaceTabId(value) ? value : DEFAULT_WORKSPACE_TAB
}

/** Canonical URL for a tab — the tab is always explicit so it survives a reload. */
export function workspaceTabHref(id: WorkspaceTabId): string {
  return `/workspace?tab=${id}`
}

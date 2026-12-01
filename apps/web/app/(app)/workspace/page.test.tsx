import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'

// The page's contract is tabs + URL state; panel bodies have their own tests.
vi.mock('@/components/workspace/panels/OverviewPanel', () => ({
  OverviewPanel: () => <div>overview-panel</div>,
}))
vi.mock('@/components/workspace/panels/MembersPanel', () => ({
  MembersPanel: () => <div>members-panel</div>,
}))
vi.mock('@/components/workspace/panels/PermissionsPanel', () => ({
  PermissionsPanel: () => <div>permissions-panel</div>,
}))
vi.mock('@/components/workspace/panels/UsersPanel', () => ({
  UsersPanel: () => <div>users-panel</div>,
}))
vi.mock('@/components/workspace/panels/DataPanel', () => ({
  DataPanel: () => <div>data-panel</div>,
}))
vi.mock('@/components/workspace/panels/SearchPanel', () => ({
  SearchPanel: () => <div>search-panel</div>,
}))
vi.mock('@/components/workspace/panels/UsagePanel', () => ({
  UsagePanel: () => <div>usage-panel</div>,
}))
vi.mock('@/components/workspace/panels/AuditPanel', () => ({
  AuditPanel: () => <div>audit-panel</div>,
}))
vi.mock('@/components/workspace/panels/SettingsPanel', () => ({
  SettingsPanel: () => <div>settings-panel</div>,
}))
vi.mock('@/components/workspace/panels/ApiKeysPanel', () => ({
  ApiKeysPanel: () => <div>api-keys-panel</div>,
}))
vi.mock('@/components/workspace/panels/NotificationsPanel', () => ({
  NotificationsPanel: () => <div>notifications-panel</div>,
}))

const mockReplace = vi.fn()
let mockSearch = ''

vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: mockReplace, refresh: vi.fn(), back: vi.fn() }),
  useSearchParams: () => new URLSearchParams(mockSearch),
}))

vi.mock('@/lib/auth', () => ({
  useAuthStore: (
    selector?: (s: {
      currentWorkspace: { id: string; name: string; role: string } | null
      workspaces: unknown[]
    }) => unknown,
  ) => {
    const state = {
      currentWorkspace: { id: 'ws-1', name: 'Test Workspace', role: 'admin' },
      workspaces: [{ id: 'ws-1', name: 'Test Workspace' }],
    }
    return selector ? selector(state) : state
  },
}))

import WorkspacePage from './page'

function renderAt(search: string) {
  mockSearch = search
  return render(<WorkspacePage />)
}

describe('WorkspacePage — one page, five tabs', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockSearch = ''
  })

  afterEach(() => {
    cleanup()
  })

  it('renders one page header and the five section tabs', () => {
    renderAt('')
    expect(screen.getByRole('heading', { level: 1, name: /workspace/i })).toBeTruthy()
    const tabs = screen.getAllByRole('tab')
    expect(tabs.map((t) => t.textContent)).toEqual([
      'Overview',
      'Members',
      'Data',
      'Usage',
      'Settings',
    ])
  })

  it('defaults to the overview tab', () => {
    renderAt('')
    expect(screen.getByRole('tab', { name: 'Overview' }).getAttribute('aria-selected')).toBe('true')
    expect(screen.getByText('overview-panel')).toBeTruthy()
  })

  it('deep-links a tab from ?tab=', () => {
    renderAt('tab=usage')
    expect(screen.getByRole('tab', { name: 'Usage' }).getAttribute('aria-selected')).toBe('true')
    expect(screen.getByText('usage-panel')).toBeTruthy()
    expect(screen.getByText('audit-panel')).toBeTruthy()
  })

  it('falls back to overview for an unknown tab', () => {
    renderAt('tab=nope')
    expect(screen.getByRole('tab', { name: 'Overview' }).getAttribute('aria-selected')).toBe('true')
  })

  it('writes the selected tab back to the URL', () => {
    renderAt('')
    screen.getByRole('tab', { name: 'Members' }).click()
    expect(mockReplace).toHaveBeenCalledWith('/workspace?tab=members')
  })

  it('drops the query when returning to the default tab', () => {
    renderAt('tab=settings')
    screen.getByRole('tab', { name: 'Overview' }).click()
    expect(mockReplace).toHaveBeenCalledWith('/workspace')
  })

  it('stacks the panels that used to be their own routes', () => {
    renderAt('tab=members')
    expect(screen.getByText('members-panel')).toBeTruthy()
    expect(screen.getByText('permissions-panel')).toBeTruthy()
    expect(screen.getByText('users-panel')).toBeTruthy()
  })
})

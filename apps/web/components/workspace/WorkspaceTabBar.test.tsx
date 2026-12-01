import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, cleanup, fireEvent } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

const mockReplace = vi.fn()
let mockSearch = ''

vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: mockReplace, refresh: vi.fn(), back: vi.fn() }),
  useSearchParams: () => new URLSearchParams(mockSearch),
  usePathname: () => '/workspace',
}))

vi.mock('@/hooks/useLocale', () => ({
  useLocale: () => ({ t: (k: string) => k }),
  LOCALES: [],
}))

import { WorkspaceTabBar } from './WorkspaceTabBar'

const panels = {
  overview: <p>overview-body</p>,
  members: <p>members-body</p>,
  data: <p>data-body</p>,
  usage: <p>usage-body</p>,
  settings: <p>settings-body</p>,
}

function tabLabels() {
  return screen.getAllByRole('tab').map((t) => t.textContent)
}

describe('WorkspaceTabBar', () => {
  beforeEach(() => {
    mockSearch = ''
    vi.clearAllMocks()
  })

  afterEach(cleanup)

  it('renders five tabs in a labelled tablist', () => {
    render(<WorkspaceTabBar panels={panels} />)
    expect(screen.getByRole('tablist', { name: 'Workspace sections' })).toBeTruthy()
    expect(tabLabels()).toEqual([
      'nav.workspace_dashboard',
      'nav.members',
      'nav.shared_data',
      'nav.usage',
      'nav.workspace_settings',
    ])
  })

  it('defaults to overview when ?tab= is absent', () => {
    render(<WorkspaceTabBar panels={panels} />)
    expect(
      screen.getByRole('tab', { name: 'nav.workspace_dashboard' }).getAttribute('aria-selected'),
    ).toBe('true')
    expect(screen.getByText('overview-body')).toBeTruthy()
    expect(screen.queryByText('members-body')).toBeNull()
  })

  it('honours ?tab=<id> from the URL', () => {
    mockSearch = 'tab=settings'
    render(<WorkspaceTabBar panels={panels} />)
    expect(
      screen.getByRole('tab', { name: 'nav.workspace_settings' }).getAttribute('aria-selected'),
    ).toBe('true')
    expect(screen.getByText('settings-body')).toBeTruthy()
  })

  it('falls back to overview for an unknown ?tab=', () => {
    mockSearch = 'tab=not-a-real-tab'
    render(<WorkspaceTabBar panels={panels} />)
    expect(
      screen.getByRole('tab', { name: 'nav.workspace_dashboard' }).getAttribute('aria-selected'),
    ).toBe('true')
    expect(screen.getByText('overview-body')).toBeTruthy()
  })

  it('writes the selection into the URL on click', async () => {
    const user = userEvent.setup()
    render(<WorkspaceTabBar panels={panels} />)
    await user.click(screen.getByRole('tab', { name: 'nav.members' }))
    expect(mockReplace).toHaveBeenCalledWith('/workspace?tab=members')
  })

  it('wires aria-controls to the mounted tabpanel', () => {
    mockSearch = 'tab=data'
    render(<WorkspaceTabBar panels={panels} />)
    const tab = screen.getByRole('tab', { name: 'nav.shared_data' })
    const panelId = tab.getAttribute('aria-controls')
    expect(panelId).toBeTruthy()
    expect(document.getElementById(panelId as string)?.getAttribute('role')).toBe('tabpanel')
    expect(screen.getByRole('tabpanel').getAttribute('aria-labelledby')).toBe(
      tab.getAttribute('id'),
    )
  })

  it('moves selection with ArrowRight / ArrowLeft', () => {
    render(<WorkspaceTabBar panels={panels} />)
    const list = screen.getByRole('tablist')

    fireEvent.keyDown(list, { key: 'ArrowRight' })
    expect(mockReplace).toHaveBeenLastCalledWith('/workspace?tab=members')

    fireEvent.keyDown(list, { key: 'ArrowLeft' })
    expect(mockReplace).toHaveBeenLastCalledWith('/workspace?tab=overview')
  })

  it('mounts only the active panel (no fetch storm on open)', () => {
    render(<WorkspaceTabBar panels={panels} />)
    expect(screen.getAllByRole('tabpanel')).toHaveLength(1)
  })
})

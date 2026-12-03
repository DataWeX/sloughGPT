import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'

vi.mock('@/lib/http-client', () => ({
  apiGet: vi.fn(() => Promise.resolve({ data: null })),
  apiPost: vi.fn(() => Promise.resolve({ data: null })),
  apiPut: vi.fn(() => Promise.resolve({ data: null })),
  apiDelete: vi.fn(() => Promise.resolve({ data: null })),
}))

vi.mock('@/lib/auth', () => ({
  useAuthStore: (
    selector?: (s: {
      currentWorkspace: { id: string; name: string } | null
      workspaces: { id: string; name: string }[]
      switchWorkspace: (id: string) => void
    }) => unknown,
  ) => {
    const state = {
      currentWorkspace: { id: 'ws-1', name: 'Test Workspace' },
      workspaces: [{ id: 'ws-1', name: 'Test Workspace' }],
      switchWorkspace: vi.fn(),
    }
    return selector ? selector(state) : state
  },
}))

vi.mock('@/lib/dev-log', () => {
  const logger = {
    warning: vi.fn(),
    log: vi.fn(),
    error: vi.fn(),
    info: vi.fn(),
    debug: vi.fn(),
    child: () => logger,
  }
  return { logger, trackEvent: vi.fn() }
})

vi.mock('@/lib/notify', () => ({
  notify: { toast: vi.fn(), banner: vi.fn() },
  useToastStore: (selector: (s: { addToast: (...a: unknown[]) => void }) => unknown) =>
    selector({ addToast: vi.fn() }),
}))

vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    refresh: vi.fn(),
    back: vi.fn(),
    prefetch: vi.fn(),
  }),
  useSearchParams: () => new URLSearchParams(''),
  usePathname: () => '/workspace',
}))

vi.mock('@/hooks/useLocale', () => ({
  useLocale: () => ({ t: (k: string) => k }),
  LOCALES: [],
}))

import WorkspacePage from './page'

describe('WorkspacePage', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  afterEach(() => {
    cleanup()
  })

  it('renders one page header for the whole workspace surface', async () => {
    render(<WorkspacePage />)
    expect(await screen.findByRole('heading', { level: 1, name: 'Workspace' })).toBeTruthy()
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
  })

  it('hosts all five journeys as tabs of one page', () => {
    render(<WorkspacePage />)
    const tabs = screen.getAllByRole('tab').map((t) => t.textContent)
    expect(tabs).toEqual([
      'nav.workspace_dashboard',
      'nav.members',
      'nav.shared_data',
      'nav.usage',
      'nav.workspace_settings',
    ])
  })

  it('does not duplicate the workspace switcher inside the page', () => {
    render(<WorkspacePage />)
    // The sidebar owns the one switcher (AppLayout); repeating it in the page
    // header put two identical controls on screen. The page names the current
    // workspace in its subtitle instead.
    expect(screen.queryByRole('button', { name: /select workspace/i })).toBeNull()
    expect(screen.getAllByText(/Test Workspace/).length).toBeGreaterThanOrEqual(1)
  })
})

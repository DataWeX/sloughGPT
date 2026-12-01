import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, cleanup, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

const mockApiGet = vi.fn()
const mockApiPost = vi.fn()
const mockApiDelete = vi.fn()

vi.mock('@/lib/http-client', () => ({
  apiGet: (...args: unknown[]) => mockApiGet(...args),
  apiPost: (...args: unknown[]) => mockApiPost(...args),
  apiDelete: (...args: unknown[]) => mockApiDelete(...args),
}))

vi.mock('@/lib/auth', () => ({
  useAuthStore: (
    selector?: (s: {
      currentWorkspace: { id: string } | null
      switchWorkspace: (id: string) => void
    }) => unknown,
  ) => {
    const state = {
      currentWorkspace: { id: 'ws-1' },
      switchWorkspace: vi.fn(),
    }
    return selector ? selector(state) : state
  },
}))

vi.mock('@/lib/notify', () => ({
  notify: { toast: vi.fn(), banner: vi.fn() },

  useToastStore: (selector: (s: { addToast: (...a: unknown[]) => void }) => unknown) =>
    selector({ addToast: vi.fn() }),
}))

vi.mock('@/lib/dev-log', () => ({
  logger: { warning: vi.fn(), log: vi.fn(), error: vi.fn() },
}))

vi.mock('@/components/icons/NavIcons', () => ({
  IconPlus: (props: Record<string, unknown>) => <svg data-testid="icon-plus" {...props} />,
  IconTrash: (props: Record<string, unknown>) => <svg data-testid="icon-trash" {...props} />,
  IconUpload: (props: Record<string, unknown>) => <svg data-testid="icon-upload" {...props} />,
}))

import { MembersTab } from './MembersTab'

describe('MembersTab', () => {
  const mockMembers = {
    data: [
      {
        user_id: 'u1',
        username: 'alice',
        email: 'alice@test.com',
        role: 'admin',
        joined_at: '2024-01-01T00:00:00Z',
      },
      {
        user_id: 'u2',
        username: 'bob',
        email: 'bob@test.com',
        role: 'member',
        joined_at: '2024-02-01T00:00:00Z',
      },
      {
        user_id: 'u3',
        username: 'carol',
        email: 'carol@test.com',
        role: 'viewer',
        joined_at: '2024-03-01T00:00:00Z',
      },
    ],
  }

  beforeEach(() => {
    vi.clearAllMocks()
    mockApiGet.mockResolvedValue(mockMembers)
    mockApiPost.mockResolvedValue({})
    mockApiDelete.mockResolvedValue({})
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('renders page header', async () => {
    render(<MembersTab />)
    expect(await screen.findByRole('heading', { name: 'Workspace members' })).toBeTruthy()
  })

  it('shows loading skeleton initially', () => {
    mockApiGet.mockReturnValue(new Promise(() => {}))
    const { container } = render(<MembersTab />)
    expect(container.querySelector('[aria-busy="true"]')).toBeTruthy()
  })

  it('fetches the roster for the active workspace on mount', async () => {
    render(<MembersTab />)
    expect(await screen.findByText('alice')).toBeTruthy()
    expect(mockApiGet).toHaveBeenCalledWith('/workspaces/ws-1/members')
  })

  it('displays the member roster', async () => {
    render(<MembersTab />)
    expect(await screen.findByText('alice')).toBeTruthy()
    expect(screen.getAllByText('bob').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('carol').length).toBeGreaterThanOrEqual(1)
  })

  it('shows KPI stats after members load', async () => {
    render(<MembersTab />)
    await screen.findByText('Total Members')
    expect(screen.getAllByText('Admins').length).toBeGreaterThanOrEqual(1)
  })

  it('shows add member form', async () => {
    render(<MembersTab />)
    expect(await screen.findByPlaceholderText('User ID')).toBeTruthy()
    expect(screen.getAllByText('Add').length).toBeGreaterThanOrEqual(1)
  })

  it('shows invite form', async () => {
    render(<MembersTab />)
    expect(await screen.findByPlaceholderText('user@example.com')).toBeTruthy()
    expect(screen.getAllByText(/invite/i).length).toBeGreaterThanOrEqual(1)
  })

  it('shows search input', async () => {
    render(<MembersTab />)
    expect(await screen.findByPlaceholderText(/search/i)).toBeTruthy()
  })

  it('shows bulk import button', async () => {
    render(<MembersTab />)
    await screen.findByText('Bulk Import')
  })
})

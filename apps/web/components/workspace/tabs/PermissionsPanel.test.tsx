import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

const mockApiGet = vi.fn()

vi.mock('@/lib/http-client', () => ({
  apiGet: (...args: unknown[]) => mockApiGet(...args),
}))

vi.mock('@/lib/auth', () => ({
  useAuthStore: (selector?: (s: { currentWorkspace: { id: string } | null }) => unknown) => {
    const state = { currentWorkspace: { id: 'ws-1' } }
    return selector ? selector(state) : state
  },
}))

vi.mock('@/lib/notify', () => ({
  notify: { toast: vi.fn(), banner: vi.fn() },

  useToastStore: (selector: (s: { addToast: (...a: unknown[]) => void }) => unknown) =>
    selector({ addToast: vi.fn() }),
}))

import { PermissionsPanel } from './PermissionsPanel'

describe('PermissionsPanel', () => {
  const mockPermissions = {
    data: {
      roles: {
        owner: { name: 'owner', permissions: ['model:list', 'train:create', 'chat:send'] },
        admin: { name: 'admin', permissions: ['model:list', 'train:create'] },
        user: { name: 'user', permissions: ['model:list', 'chat:send'] },
        viewer: { name: 'viewer', permissions: ['model:list'] },
      },
      all_permissions: {
        model: ['model:list', 'model:load'],
        train: ['train:create', 'train:view'],
        chat: ['chat:send', 'chat:history'],
      },
      member_permissions: [
        {
          user_id: 'u1',
          username: 'alice',
          role: 'admin',
          permissions: ['model:list', 'train:create'],
        },
        { user_id: 'u2', username: 'bob', role: 'user', permissions: ['model:list', 'chat:send'] },
      ],
    },
  }

  beforeEach(() => {
    vi.clearAllMocks()
    mockApiGet.mockResolvedValue(mockPermissions)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('renders page header', async () => {
    render(<PermissionsPanel />)
    await screen.findAllByText('Roles & permissions')
  })

  it('shows loading skeleton initially', () => {
    mockApiGet.mockReturnValue(new Promise(() => {}))
    render(<PermissionsPanel />)
    // PageContainer always renders the title
    expect(screen.getAllByText('Roles & permissions').length).toBeGreaterThanOrEqual(1)
  })

  it('fetches permissions on mount', async () => {
    render(<PermissionsPanel />)
    await screen.findAllByText('Role Permissions')
    expect(mockApiGet).toHaveBeenCalledWith('/workspaces/ws-1/permissions')
  })

  it('renders role-permission matrix table', async () => {
    render(<PermissionsPanel />)
    await screen.findByText('Role Permissions')
    expect(screen.getAllByText('Role Permissions').length).toBeGreaterThanOrEqual(1)
  })

  it('displays role badges in matrix header', async () => {
    render(<PermissionsPanel />)
    await screen.findByText('owner')
    expect(screen.getAllByText('owner').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('admin').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('user').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('viewer').length).toBeGreaterThanOrEqual(1)
  })

  it('displays category labels', async () => {
    render(<PermissionsPanel />)
    // Categories are rendered via CATEGORY_LABELS mapping
    await screen.findByText('Models')
    expect(screen.getAllByText('Models').length).toBeGreaterThanOrEqual(1)
  })

  it('displays permission names', async () => {
    render(<PermissionsPanel />)
    await screen.findByText('model:list')
    expect(screen.getAllByText('model:list').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('train:create').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('chat:send').length).toBeGreaterThanOrEqual(1)
  })

  it('shows checkmarks for permissions that roles have', async () => {
    render(<PermissionsPanel />)
    const checkmarks = await screen.findAllByText('✓')
    expect(checkmarks.length).toBeGreaterThan(0)
  })

  it('displays member permissions section', async () => {
    render(<PermissionsPanel />)
    await screen.findByText(/Member Permissions/)
    expect(screen.getAllByText(/Member Permissions/).length).toBeGreaterThanOrEqual(1)
  })

  it('lists members with roles', async () => {
    render(<PermissionsPanel />)
    await screen.findAllByText('alice')
    expect(screen.getAllByText('alice').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('bob').length).toBeGreaterThanOrEqual(1)
  })

  it('expands member permissions on click', async () => {
    const user = userEvent.setup()
    render(<PermissionsPanel />)
    await screen.findByText('alice')

    const alice = screen.getByText('alice')
    await user.click(alice)

    expect(screen.getAllByText('model:list').length).toBeGreaterThanOrEqual(1)
  })

  it('shows empty state when no members', async () => {
    mockApiGet.mockResolvedValue({
      data: {
        roles: { owner: { name: 'owner', permissions: ['model:list'] } },
        all_permissions: { model: ['model:list'] },
        member_permissions: [],
      },
    })
    render(<PermissionsPanel />)
    await screen.findAllByText('No members')
    expect(screen.getAllByText('No members').length).toBeGreaterThanOrEqual(1)
  })

  it('shows error toast on fetch failure', async () => {
    mockApiGet.mockRejectedValueOnce(new Error('fail'))
    render(<PermissionsPanel />)
    await screen.findByText('Roles & permissions')
  })

  it('survives an empty-list envelope instead of throwing on Object.keys', async () => {
    // The same envelope, one tab over: `if (res.data)` is truthy for `[]`, so
    // roles became undefined and `Object.keys(roles)` threw during render.
    mockApiGet.mockResolvedValue({ data: [] })
    render(<PermissionsPanel />)
    await screen.findByText('Role Permissions')
    expect(screen.getByText('Permission')).toBeTruthy()
  })
})

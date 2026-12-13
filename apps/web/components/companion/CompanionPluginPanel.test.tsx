import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, fireEvent } from '@testing-library/react'

const { mockGetKV, mockSetKV, mockPush } = vi.hoisted(() => ({
  mockGetKV: vi.fn(),
  mockSetKV: vi.fn(),
  mockPush: vi.fn(),
}))

vi.mock('@/lib/db', () => ({
  chatDB: { getKV: mockGetKV, setKV: mockSetKV },
}))
vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({ push: mockPush }),
}))
vi.mock('@sloughgpt/strui', () => ({
  Button: ({ children, onClick, ...props }: any) => (
    <button onClick={onClick} {...props}>
      {children}
    </button>
  ),
  Input: ({ value, onChange, ...props }: any) => (
    <input value={value} onChange={onChange} {...props} />
  ),
  EmptyCard: ({ message, description, action }: any) => (
    <div role="status">
      <div>{message}</div>
      <div>{description}</div>
      {action}
    </div>
  ),
}))

import { CompanionPluginPanel } from './CompanionPluginPanel'

describe('CompanionPluginPanel — simple avatar, personalities own the soul', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockSetKV.mockResolvedValue(undefined)
    mockGetKV.mockImplementation((key: string) => {
      const values: Record<string, string> = {
        'companion:enabled': '1',
        'companion:user_name': 'Mana',
        'companion:user_mood': 'calm',
        'companion:context_core': '1',
      }
      return Promise.resolve(values[key] ?? null)
    })
  })

  it('shows a disabled empty state until the built-in plugin is enabled', async () => {
    mockGetKV.mockImplementation((key: string) =>
      Promise.resolve(key === 'companion:enabled' ? null : null),
    )
    render(<CompanionPluginPanel />)
    expect(await screen.findByText('Companion plugin disabled')).toBeTruthy()
    expect(screen.queryByText('Open companion chat')).toBeNull()
  })

  it('enables the built-in plugin from the disabled state', async () => {
    mockGetKV.mockImplementation((key: string) =>
      Promise.resolve(key === 'companion:enabled' ? null : null),
    )
    render(<CompanionPluginPanel />)
    expect(await screen.findByText('Companion plugin disabled')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /enable companion/i }))
    expect(mockSetKV).toHaveBeenCalledWith('companion:enabled', '1')
    expect(await screen.findByTestId('companion-plugin-panel')).toBeTruthy()
  })

  it('shows a simple avatar with owner context and the context-core toggle', async () => {
    render(<CompanionPluginPanel />)
    await waitFor(() => expect(screen.getByLabelText('Your name')).toHaveProperty('value', 'Mana'))
    expect(screen.getByText('Companion — Avatar')).toBeTruthy()
    expect(screen.getByText(/Personality comes from Personalities/)).toBeTruthy()
    expect(screen.getByLabelText('Your mood')).toHaveProperty('value', 'calm')
    expect(screen.getByRole('button', { name: /context core/i })).toHaveProperty(
      'ariaPressed',
      'true',
    )
    expect(screen.getByText('Open companion chat')).toBeTruthy()
  })

  it('hands off to the one chat surface with a companion context flag', async () => {
    render(<CompanionPluginPanel />)
    const open = await screen.findByText('Open companion chat')
    fireEvent.click(open)
    expect(mockPush).toHaveBeenCalledWith('/chat?companion=1')
  })

  it('persists owner context and the context-core setting', async () => {
    render(<CompanionPluginPanel />)
    await waitFor(() => expect(screen.getByLabelText('Your name')).toHaveProperty('value', 'Mana'))
    fireEvent.change(screen.getByLabelText('Your name'), { target: { value: 'Ada' } })
    fireEvent.click(screen.getByRole('button', { name: /context core/i }))
    expect(mockSetKV).toHaveBeenCalledWith('companion:user_name', 'Ada')
    expect(mockSetKV).toHaveBeenCalledWith('companion:context_core', '0')
  })
})

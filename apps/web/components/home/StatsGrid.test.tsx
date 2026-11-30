import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import { StatsGrid } from './StatsGrid'

vi.mock('@/vite/next-compat/link', () => ({
  default: ({ children, href, ...props }: any) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}))

vi.mock('@/components/icons/NavIcons', () => ({
  IconChat: () => <span data-testid="icon-chat" />,
  IconModels: () => <span data-testid="icon-models" />,
}))

const t = (k: string) => k

const base = {
  apiStatus: 'online',
  modelCount: 3,
  currentSoul: { name: 'Friendly', description: '', traits: [] },
  modelStatus: { loaded: true, model: 'gpt2' },
  inferenceCount: 42,
  t,
}

describe('StatsGrid', () => {
  it('shows skeleton divs when loading', () => {
    const { container } = render(<StatsGrid {...base} apiStatus="loading" />)
    expect(container.querySelectorAll('.animate-pulse').length).toBeGreaterThanOrEqual(1)
  })
  it('shows model count', () => {
    render(<StatsGrid {...base} />)
    expect(screen.getAllByText('3').length).toBeGreaterThanOrEqual(1)
  })
  it('shows None when models are absent — not a bare em dash', () => {
    // Card 20261123_141032: the loaded-but-empty state used the same '—'
    // as the loading state, so an empty model list was indistinguishable
    // from "still loading" (walkthrough audit finding 6).
    render(<StatsGrid {...base} modelCount={null} />)
    expect(screen.getByText('None')).toBeDefined()
    expect(screen.queryByText('\u2014')).toBeNull()
  })
  it('shows Not set when no personality is configured', () => {
    render(<StatsGrid {...base} currentSoul={null} />)
    expect(screen.getByText('Not set')).toBeDefined()
  })
  it('shows soul name', () => {
    render(<StatsGrid {...base} />)
    expect(screen.getAllByText('Friendly').length).toBeGreaterThanOrEqual(1)
  })
  it('shows model Loaded state', () => {
    render(<StatsGrid {...base} />)
    expect(screen.getAllByText('Loaded').length).toBeGreaterThanOrEqual(1)
  })
  it('shows Not loaded', () => {
    render(<StatsGrid {...base} modelStatus={{ loaded: false, model: null }} />)
    expect(screen.getAllByText('Not loaded').length).toBeGreaterThanOrEqual(1)
  })
  it('shows conversations', () => {
    render(<StatsGrid {...base} />)
    expect(screen.getAllByText(/42 conversations/).length).toBeGreaterThanOrEqual(1)
  })
  it('hides conversations when null', () => {
    const { container } = render(<StatsGrid {...base} inferenceCount={null} />)
    expect(container.textContent).not.toMatch(/\d+ conversations/)
  })
})

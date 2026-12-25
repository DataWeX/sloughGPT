import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, cleanup, waitFor, fireEvent } from '@testing-library/react'

const mockApiGet = vi.fn()
const mockAddGlobalError = vi.fn()

vi.mock('@/lib/http-client', () => ({
  apiGet: (...a: unknown[]) => mockApiGet(...a),
}))

vi.mock('@/lib/error-store', () => ({
  addGlobalError: (...a: unknown[]) => mockAddGlobalError(...a),
}))

vi.mock('@/components/calendar/MiniCalendar', () => ({
  MiniCalendar: ({ selected, onSelect }: any) => (
    <div data-testid="mini-calendar">
      <span data-testid="mini-calendar-selected">
        {selected ? selected.toISOString().split('T')[0] : '—'}
      </span>
      <button onClick={() => onSelect?.(new Date(2026, 5, 21))}>June 21</button>
    </div>
  ),
}))

vi.mock('@/components/composed/PageContainer', () => {
  const PC = ({ children, title, subtitle, loading, headerRight, toolbar }: any) => (
    <div data-testid="page-container">
      <div data-testid="page-title">{title}</div>
      {subtitle && <div data-testid="page-subtitle">{String(subtitle)}</div>}
      {headerRight && <div data-testid="header-right">{headerRight}</div>}
      {toolbar && <div data-testid="toolbar">{toolbar}</div>}
      {loading && <div data-testid="page-loading" />}
      {children}
    </div>
  )
  return { default: PC, PageContainer: PC }
})

vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({ push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}))

import CalendarPage from './page'

afterEach(() => cleanup())

const mockEvents = [
  {
    id: 'e1',
    title: 'Standup',
    description: 'Daily team sync',
    date: '2026-06-15',
    start_time: '09:00',
    end_time: '09:30',
    color: 'primary',
    created_at: '2026-06-15T08:00:00Z',
    updated_at: '2026-06-15T08:00:00Z',
  },
  {
    id: 'e2',
    title: 'Lunch',
    description: '',
    date: '2026-06-15',
    start_time: '12:00',
    end_time: '13:00',
    color: 'accent',
    created_at: '2026-06-15T08:00:00Z',
    updated_at: '2026-06-15T08:00:00Z',
  },
]

beforeEach(() => {
  vi.resetAllMocks()
  mockApiGet.mockResolvedValue({ events: mockEvents })
})

describe('CalendarPage', () => {
  it('fetches events on mount', async () => {
    render(<CalendarPage />)
    await waitFor(() => expect(mockApiGet).toHaveBeenCalled())
    expect(mockApiGet).toHaveBeenCalledWith('/api/calendar/events', { date: expect.any(String) })
  })

  it('renders calendar title and date', async () => {
    render(<CalendarPage />)
    await waitFor(() => expect(screen.getByTestId('page-title')).toBeTruthy())
    expect(screen.getByTestId('page-title').textContent).toContain('Calendar')
    expect(screen.getByTestId('page-subtitle')).toBeTruthy()
  })

  it('renders today button and day navigation', async () => {
    render(<CalendarPage />)
    const buttons = screen.getAllByRole('button')
    await waitFor(() =>
      expect(buttons.some((b) => b.textContent === 'Today')).toBeTruthy()
    )
    expect(
      buttons.some((b) => b.getAttribute('aria-label') === 'Previous day')
    ).toBeTruthy()
    expect(buttons.some((b) => b.getAttribute('aria-label') === 'Next day')).toBeTruthy()
  })

  it('renders mini calendar', async () => {
    render(<CalendarPage />)
    await waitFor(() => expect(screen.getByTestId('mini-calendar')).toBeTruthy())
  })

  it('renders event cards for matching hours', async () => {
    render(<CalendarPage />)
    await waitFor(() => expect(screen.getByText('Standup')).toBeTruthy())
    expect(screen.getByText('Daily team sync')).toBeTruthy()
    expect(screen.getByText('Lunch')).toBeTruthy()
  })

  it('renders empty state when no events', async () => {
    mockApiGet.mockResolvedValue({ events: [] })
    render(<CalendarPage />)
    await waitFor(() => expect(screen.getByText('No events scheduled')).toBeTruthy())
  })

  it('shows loading state while fetching', async () => {
    mockApiGet.mockReturnValue(new Promise(() => {}))
    render(<CalendarPage />)
    expect(screen.getByTestId('page-loading')).toBeTruthy()
  })

  it('calls addGlobalError on fetch failure', async () => {
    mockApiGet.mockRejectedValue(new Error('Network down'))
    render(<CalendarPage />)
    await waitFor(() => expect(mockAddGlobalError).toHaveBeenCalled())
  })

  it('navigates to today', async () => {
    render(<CalendarPage />)
    const buttons = screen.getAllByRole('button')
    const todayBtn = buttons.find((b) => b.textContent === 'Today')
    expect(todayBtn).toBeTruthy()
    fireEvent.click(todayBtn!)
    await waitFor(() => expect(screen.getByTestId('page-container')).toBeTruthy())
  })
})

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'

import {
  __resetActionHistoryForTests,
  clearActionHistory,
  recordAction,
} from '@/lib/action-history'

const getEvents = vi.fn()

vi.mock('@/lib/dashboard-controller', () => ({
  dashboardController: {
    getEvents: (...args: unknown[]) => getEvents(...args),
  },
}))

import { ActionHistoryCard } from './ActionHistoryCard'

beforeEach(() => {
  window.localStorage.clear()
  __resetActionHistoryForTests()
  getEvents.mockReset()
  getEvents.mockResolvedValue({ events: [], count: 0 })
  clearActionHistory()
})

afterEach(cleanup)

async function renderCard() {
  const result = render(<ActionHistoryCard />)
  await act(async () => {})
  return result
}

describe('ActionHistoryCard', () => {
  it('renders local notifications recorded in this browser', async () => {
    recordAction({ category: 'TOAST', message: 'Dataset imported', tone: 'success' })
    await renderCard()
    expect(screen.getByText('Dataset imported')).toBeDefined()
    expect(screen.getByText('TOAST')).toBeDefined()
    expect(screen.getByText('local')).toBeDefined()
  })

  it('renders the server feed with its own source badge', async () => {
    getEvents.mockResolvedValue({
      events: [{ ts: 1_700_000_000, category: 'TRAIN', message: 'step 310/500' }],
      count: 1,
    })
    await renderCard()
    expect(await screen.findByText('step 310/500')).toBeDefined()
    expect(screen.getByText('server')).toBeDefined()
  })

  it('shows an empty state when nothing has happened', async () => {
    await renderCard()
    expect(await screen.findByText('Nothing has happened yet')).toBeDefined()
  })

  it('surfaces a server-feed failure without hiding local history', async () => {
    getEvents.mockRejectedValue(new Error('offline'))
    recordAction({ category: 'TOAST', message: 'still here', tone: 'info' })
    await renderCard()
    expect(await screen.findByRole('alert')).toBeDefined()
    expect(screen.getByText('still here')).toBeDefined()
  })

  it('filters by outcome', async () => {
    recordAction({ category: 'TOAST', message: 'Import failed', tone: 'error' })
    recordAction({ category: 'TOAST', message: 'Import done', tone: 'success' })
    await renderCard()

    expect(screen.getByText('Import failed')).toBeDefined()
    fireEvent.click(screen.getByRole('button', { name: 'error' }))
    expect(screen.getByText('Import failed')).toBeDefined()
    expect(screen.queryByText('Import done')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'success' }))
    expect(screen.getByText('Import done')).toBeDefined()
    expect(screen.queryByText('Import failed')).toBeNull()
  })

  it('clears the local history', async () => {
    recordAction({ category: 'TOAST', message: 'temp', tone: 'info' })
    await renderCard()
    fireEvent.click(screen.getByRole('button', { name: "Clear this browser's action history" }))
    await waitFor(() => expect(screen.queryByText('temp')).toBeNull())
  })
})

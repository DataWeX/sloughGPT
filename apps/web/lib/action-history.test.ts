import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  ACTION_HISTORY_KEY,
  ACTION_HISTORY_LIMIT,
  __resetActionHistoryForTests,
  clearActionHistory,
  fromServerEvents,
  inferTone,
  mergeActionHistory,
  readActionHistory,
  recordAction,
} from './action-history'

beforeEach(() => {
  window.localStorage.clear()
  __resetActionHistoryForTests()
  vi.useRealTimers()
})

afterEach(() => {
  window.localStorage.clear()
  __resetActionHistoryForTests()
})

describe('recordAction', () => {
  it('records newest first with the given tone', () => {
    recordAction({ category: 'TOAST', message: 'first', tone: 'info' })
    recordAction({ category: 'TOAST', message: 'second', tone: 'success' })
    const history = readActionHistory()
    expect(history.map((e) => e.message)).toEqual(['second', 'first'])
    expect(history[0].tone).toBe('success')
    expect(history[0].source).toBe('local')
  })

  it('infers a tone when none is given', () => {
    recordAction({ category: 'SYSTEM', message: 'training failed hard' })
    expect(readActionHistory()[0].tone).toBe('error')
  })

  it('dedupes a repeat of the same message inside the window', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000_000)
    recordAction({ category: 'TOAST', message: 'Saved' })
    vi.setSystemTime(1_000_500)
    recordAction({ category: 'TOAST', message: 'Saved' })
    expect(readActionHistory()).toHaveLength(1)
  })

  it('records again after the dedupe window', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000_000)
    recordAction({ category: 'TOAST', message: 'Saved' })
    vi.setSystemTime(1_010_000)
    recordAction({ category: 'TOAST', message: 'Saved' })
    expect(readActionHistory()).toHaveLength(2)
  })

  it('caps retention and drops the oldest', () => {
    for (let i = 0; i < ACTION_HISTORY_LIMIT + 5; i++) {
      recordAction({ category: 'SYS', message: `event ${i}` })
    }
    const history = readActionHistory()
    expect(history).toHaveLength(ACTION_HISTORY_LIMIT)
    expect(history[0].message).toBe(`event ${ACTION_HISTORY_LIMIT + 4}`)
  })

  it('survives a cache reset (reads back from localStorage)', () => {
    recordAction({ category: 'TOAST', message: 'durable' })
    __resetActionHistoryForTests()
    expect(readActionHistory()[0].message).toBe('durable')
    const raw = window.localStorage.getItem(ACTION_HISTORY_KEY)
    expect(raw).toContain('durable')
  })

  it('ignores corrupt stored data', () => {
    window.localStorage.setItem(ACTION_HISTORY_KEY, 'not json')
    __resetActionHistoryForTests()
    expect(readActionHistory()).toEqual([])
  })

  it('drops stored rows that do not match the shape', () => {
    window.localStorage.setItem(
      ACTION_HISTORY_KEY,
      JSON.stringify([
        { id: 'x', ts: 1 },
        { id: 'y', ts: 2, category: 'A', message: 'ok', tone: 'info', source: 'local' },
      ]),
    )
    __resetActionHistoryForTests()
    expect(readActionHistory().map((e) => e.id)).toEqual(['y'])
  })

  it('clearActionHistory empties both memory and storage', () => {
    recordAction({ category: 'TOAST', message: 'gone' })
    clearActionHistory()
    expect(readActionHistory()).toEqual([])
    expect(window.localStorage.getItem(ACTION_HISTORY_KEY)).toBe('[]')
  })
})

describe('server feed', () => {
  it('converts seconds to ms and tags the source', () => {
    const [event] = fromServerEvents([
      { ts: 1_700_000_000, category: 'TRAIN', message: 'step 310' },
    ])
    expect(event.ts).toBe(1_700_000_000_000)
    expect(event.source).toBe('server')
    expect(event.category).toBe('TRAIN')
    expect(event.tone).toBe('info')
  })

  it('merges with local newest-first and dedupes by id', () => {
    const server = fromServerEvents([
      { ts: 300, category: 'TRAIN', message: 'server old' },
      { ts: 100, category: 'TRAIN', message: 'server older' },
    ])
    const local = [{ ...server[0], source: 'local' as const }] // same id — dropped
    const merged = mergeActionHistory(server, local)
    expect(merged.map((e) => e.message)).toEqual(['server old', 'server older'])
  })

  it('honours the limit', () => {
    const server = fromServerEvents(
      Array.from({ length: 50 }, (_, i) => ({ ts: i, category: 'SYS', message: `e${i}` })),
    )
    expect(mergeActionHistory(server, [], 10)).toHaveLength(10)
    expect(mergeActionHistory(server, [], 10)[0].message).toBe('e49')
  })
})

describe('inferTone', () => {
  it.each([
    ['ERROR', 'boom', 'error'],
    ['SYSTEM', 'connection refused', 'error'],
    ['SYSTEM', 'retrying after timeout', 'warning'],
    ['TRAIN', 'training completed', 'success'],
    ['MODEL', 'gpt2 loaded', 'success'],
    ['SYSTEM', 'heartbeat', 'info'],
  ] as const)('%s: %s → %s', (category, message, tone) => {
    expect(inferTone(category, message)).toBe(tone)
  })
})

describe('notify tier wiring', () => {
  it('records toasts and banners through the live tiers', async () => {
    const { toast } = await import('@/lib/notify/toast')
    const { banner } = await import('@/lib/notify/banner')

    toast('Saved', { type: 'success' })
    banner({ tone: 'destructive', title: 'Lost', message: 'connection dropped' })

    const history = readActionHistory()
    expect(history.some((e) => e.category === 'TOAST' && e.message === 'Saved')).toBe(true)
    const bannerRow = history.find((e) => e.category === 'BANNER')
    expect(bannerRow?.tone).toBe('error')
    expect(bannerRow?.message).toContain('connection dropped')
  })
})

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'

const mocks = vi.hoisted(() => ({
  banner: vi.fn((_input: any) => `banner_${Date.now()}_mock`),
  dismissBanner: vi.fn((_id: string) => undefined),
  getState: vi.fn(() => ({ banners: [] } as any)),
  probe: vi.fn().mockResolvedValue(true),
  useAppStoreGetState: vi.fn(() => ({ settings: { bannerGraceMs: 5_000, bannerHoldMs: 4_000 } })),
}))

vi.mock('@/lib/notify', () => ({
  notify: { banner: mocks.banner, dismissBanner: mocks.dismissBanner },
  banner: mocks.banner,
  dismissBanner: mocks.dismissBanner,
  useBannerStore: Object.assign(
    vi.fn((sel: any) => sel(mocks.getState())),
    { getState: mocks.getState },
  ),
}))

vi.mock('@/lib/backend-retry', () => ({
  probeBackendAndRevalidate: mocks.probe,
}))

vi.mock('@/lib/store', () => ({
  useAppStore: {
    getState: mocks.useAppStoreGetState,
  },
}))

import { useConnectionBanner } from './useConnectionBanner'

beforeEach(() => {
  vi.clearAllMocks()
  mocks.getState.mockImplementation(() => ({ banners: [] } as any))
})

afterEach(() => {
  vi.useRealTimers()
})

describe('useConnectionBanner', () => {
  it('raises a red backend-unreachable banner after grace when offline', () => {
    vi.useFakeTimers()
    renderHook(() => useConnectionBanner('offline'))
    expect(mocks.banner).not.toHaveBeenCalled()

    act(() => {
      vi.advanceTimersByTime(5_000)
    })
    expect(mocks.banner).toHaveBeenCalledWith({
      key: 'backend-connection',
      tone: 'destructive',
      title: 'Backend unreachable',
      message: 'The connection dropped — retrying automatically.',
      action: {
        label: 'Retry',
        onAction: expect.any(Function),
      },
    })
  })

  it('does not raise a banner during the grace window', () => {
    vi.useFakeTimers()
    renderHook(() => useConnectionBanner('offline'))
    act(() => {
      vi.advanceTimersByTime(4_999)
    })
    expect(mocks.banner).not.toHaveBeenCalled()
  })

  it('does not show a green banner without a prior drop', () => {
    vi.useFakeTimers()
    renderHook(() => useConnectionBanner('connected'))
    expect(mocks.banner).not.toHaveBeenCalled()
  })

  it('does not displace an unrelated banner during recovery', () => {
    vi.useFakeTimers()
    mocks.getState.mockImplementation(() => ({
      banners: [{ key: 'some-other-key', tone: 'info' }],
    }))
    renderHook(() => useConnectionBanner('connected'))
    const successCall = mocks.banner.mock.calls.find((c) => c[0].tone === 'success')
    expect(successCall).toBeUndefined()
  })

  it('re-raises the banner on retry failure when no unrelated banner holds the slot', async () => {
    vi.useFakeTimers()
    mocks.probe.mockResolvedValue(false)
    renderHook(() => useConnectionBanner('offline'))
    act(() => {
      vi.advanceTimersByTime(5_000)
    })
    expect(mocks.banner).toHaveBeenCalledTimes(1)

    const retryCall = mocks.banner.mock.calls.find((c) => c[0].key === 'backend-connection')
    expect(retryCall).toBeDefined()
    await act(async () => {
      void retryCall![0].action!.onAction()
      vi.runAllTimers()
    })
    expect(mocks.banner).toHaveBeenCalledTimes(2)
  })

  it('does not re-raise on retry failure when an unrelated banner holds the slot', () => {
    vi.useFakeTimers()
    mocks.probe.mockResolvedValue(false)
    mocks.getState.mockImplementation(() => ({
      banners: [{ key: 'backend-connection', tone: 'destructive' }],
    }))
    renderHook(() => useConnectionBanner('offline'))
    act(() => {
      vi.advanceTimersByTime(5_000)
    })
    // Already showing -> no second raise
    expect(mocks.banner).toHaveBeenCalledTimes(1)
  })
})

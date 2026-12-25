'use client'

import { renderHook } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

const mockPathname = vi.fn(() => '/chat')

vi.mock('@/vite/next-compat/navigation', () => ({
  usePathname: () => mockPathname(),
}))

vi.mock('@/hooks/useLocale', () => ({
  useLocale: () => ({ t: (key: string) => key }),
}))

import { usePageKicker } from './usePageKicker'

describe('usePageKicker', () => {
  beforeEach(() => {
    mockPathname.mockReset()
  })

  it('returns section label for a core route', () => {
    mockPathname.mockReturnValue('/chat')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBe('nav.section.core')
  })

  it('returns section label for a nested route', () => {
    mockPathname.mockReturnValue('/training/runs')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBe('nav.section.core')
  })

  it('returns section label for AI route', () => {
    mockPathname.mockReturnValue('/agents')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBe('nav.section.ai')
  })

  it('returns section label for system route', () => {
    mockPathname.mockReturnValue('/monitoring')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBe('nav.section.system')
  })

  it('returns section label for tools route', () => {
    mockPathname.mockReturnValue('/kanban')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBe('nav.section.tools')
  })

  it('returns undefined for unknown route', () => {
    mockPathname.mockReturnValue('/unknown-page')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBeUndefined()
  })

  it('returns undefined for root path', () => {
    mockPathname.mockReturnValue('/')
    const { result } = renderHook(() => usePageKicker())
    expect(result.current).toBeUndefined()
  })
})

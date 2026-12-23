import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'

vi.mock('@sloughgpt/strui', () => ({
  cn: vi.fn((...args: any[]) => args.join(' ')),
}))

import { PageKicker } from './PageKicker'

afterEach(() => cleanup())

describe('PageKicker', () => {
  it('renders children text', () => {
    render(<PageKicker>Knowledge</PageKicker>)
    expect(screen.getByText('Knowledge')).toBeTruthy()
  })

  it('renders as a span element', () => {
    render(<PageKicker>Training</PageKicker>)
    const el = screen.getByText('Training')
    expect(el.tagName).toBe('SPAN')
  })

  it('applies custom className', () => {
    render(<PageKicker className="mt-4">Settings</PageKicker>)
    const el = screen.getByText('Settings')
    expect(el.className).toContain('mt-4')
  })

  it('renders complex children', () => {
    render(<PageKicker><strong>Knowledge</strong></PageKicker>)
    expect(screen.getByText('Knowledge')).toBeTruthy()
  })
})

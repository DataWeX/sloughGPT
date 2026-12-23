import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { PageKicker } from './page-kicker'

describe('PageKicker', () => {
  it('renders children text', () => {
    const html = renderToStaticMarkup(<PageKicker>Knowledge</PageKicker>)
    expect(html).toContain('Knowledge')
    expect(html).toContain('uppercase')
    expect(html).toContain('tracking-wider')
  })

  it('renders as a span', () => {
    const html = renderToStaticMarkup(<PageKicker>Training</PageKicker>)
    expect(html).toMatch(/^<span /)
    expect(html).toContain('Training')
  })

  it('applies custom className', () => {
    const html = renderToStaticMarkup(<PageKicker className="mt-4">Settings</PageKicker>)
    expect(html).toContain('mt-4')
    expect(html).toContain('Settings')
  })

  it('renders complex children', () => {
    const html = renderToStaticMarkup(<PageKicker><strong>Knowledge</strong></PageKicker>)
    expect(html).toContain('<strong>')
    expect(html).toContain('Knowledge')
  })
})

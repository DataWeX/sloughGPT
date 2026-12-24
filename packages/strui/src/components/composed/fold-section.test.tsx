import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { FoldSection } from './fold-section'

describe('FoldSection', () => {
  it('renders collapsible with summary heading and body', () => {
    const html = renderToStaticMarkup(
      <FoldSection heading="More options">
        <p>Hidden until expanded</p>
      </FoldSection>,
    )
    expect(html).toContain('data-state="closed"')
    expect(html).toContain('More options')
    expect(html).toContain('Hidden until expanded')
  })

  it('renders open state when open prop is true', () => {
    const html = renderToStaticMarkup(
      <FoldSection heading="Open section" open>
        <p>Visible content</p>
      </FoldSection>,
    )
    expect(html).toContain('data-state="open"')
    expect(html).toContain('Visible content')
  })

  it('applies custom className', () => {
    const html = renderToStaticMarkup(<FoldSection heading="H" className="my-fold">x</FoldSection>)
    expect(html).toContain('my-fold')
  })

  it('forwards id', () => {
    const html = renderToStaticMarkup(<FoldSection heading="H" id="my-fold">x</FoldSection>)
    expect(html).toContain('id="my-fold"')
  })
})

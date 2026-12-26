import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { LoadingDots } from './loading-dots'

describe('LoadingDots', () => {
  it('renders a status label', () => {
    const html = renderToStaticMarkup(<LoadingDots />)
    expect(html).toContain('role="status"')
    expect(html).toContain('Loading')
  })

  it('uses a non-bouncing pulse and respects reduced motion', () => {
    const html = renderToStaticMarkup(<LoadingDots />)
    expect(html).not.toContain('animate-bounce')
    expect(html).toContain('animate-pulse')
    expect(html).toContain('motion-reduce:animate-none')
  })
})

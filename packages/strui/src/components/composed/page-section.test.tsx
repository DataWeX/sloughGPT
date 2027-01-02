import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'

import { PageSection } from './page-section'

describe('PageSection', () => {
  it('renders title', () => {
    const html = renderToStaticMarkup(<PageSection title="Recent Activity"><p>Content</p></PageSection>)
    expect(html).toContain('Recent Activity')
  })

  it('renders description', () => {
    const html = renderToStaticMarkup(<PageSection title="T" description="Last 24 hours"><p>C</p></PageSection>)
    expect(html).toContain('Last 24 hours')
  })

  it('renders children', () => {
    const html = renderToStaticMarkup(<PageSection title="T"><p>Child content</p></PageSection>)
    expect(html).toContain('Child content')
  })

  it('renders action', () => {
    const html = renderToStaticMarkup(<PageSection title="T" action={<button>View all</button>}><p>C</p></PageSection>)
    expect(html).toContain('View all')
  })

  it('applies testId', () => {
    const html = renderToStaticMarkup(<PageSection title="T" testId="sec-1"><p>C</p></PageSection>)
    expect(html).toContain('data-testid="sec-1"')
  })
})
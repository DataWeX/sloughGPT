import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'

import { PageContainer } from './page-container'

describe('PageContainer', () => {
  it('renders the header, toolbar and content', () => {
    const html = renderToStaticMarkup(
      <PageContainer header={<h1>Title</h1>} toolbar={<input placeholder="Search" />}>
        <p>Body</p>
      </PageContainer>,
    )
    expect(html).toContain('Title')
    expect(html).toContain('placeholder="Search"')
    expect(html).toContain('Body')
    expect(html).toContain('data-state="ready"')
  })

  it('exposes the page-container testid and state', () => {
    const html = renderToStaticMarkup(<PageContainer header={<h1>T</h1>}>body</PageContainer>)
    expect(html).toContain('data-testid="page-container"')
    expect(html).toContain('data-state="ready"')
  })

  it('renders the error state with a banner (no retry without onRetry)', () => {
    const html = renderToStaticMarkup(<PageContainer header={<h1>T</h1>} error="Boom">
      hidden
    </PageContainer>)
    expect(html).toContain('Boom')
    expect(html).toContain('data-state="error"')
    expect(html).not.toContain('hidden')
    expect(html).not.toContain('>Retry<')
  })

  it('renders the empty state with the empty message', () => {
    const html = renderToStaticMarkup(<PageContainer header={<h1>T</h1>} empty emptyMessage="Nothing">
      hidden
    </PageContainer>)
    expect(html).toContain('Nothing')
    expect(html).toContain('data-state="empty"')
    expect(html).not.toContain('hidden')
  })

  it('renders the loading state with the supplied skeleton', () => {
    const html = renderToStaticMarkup(
      <PageContainer header={<h1>T</h1>} loading skeleton={<div data-testid="sk" />}>
        hidden
      </PageContainer>,
    )
    expect(html).toContain('data-testid="sk"')
    expect(html).toContain('data-state="loading"')
    expect(html).not.toContain('hidden')
  })

  it('prefers loadingContent over skeleton', () => {
    const html = renderToStaticMarkup(
      <PageContainer
        header={<h1>T</h1>}
        loading
        loadingContent={<div data-testid="lc" />}
        skeleton={<div data-testid="sk" />}
      >
        hidden
      </PageContainer>,
    )
    expect(html).toContain('data-testid="lc"')
    expect(html).not.toContain('data-testid="sk"')
  })

  it('renders a default h1 header when only title is given', () => {
    const html = renderToStaticMarkup(<PageContainer title="Hello">body</PageContainer>)
    expect(html).toContain('<h1')
    expect(html).toContain('Hello')
  })
})
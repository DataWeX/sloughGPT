import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { EmptyState, EmptyStateIcon, EmptyStateTitle, EmptyStateDescription, EmptyStateAction } from './empty-state'

describe('EmptyState', () => {
  it('renders title', () => {
    const html = renderToStaticMarkup(<EmptyState title="No items" />)
    expect(html).toContain('No items')
  })

  it('renders full composition', () => {
    const html = renderToStaticMarkup(
      <EmptyState>
        <EmptyStateIcon>📭</EmptyStateIcon>
        <EmptyStateTitle>No data</EmptyStateTitle>
        <EmptyStateDescription>Import some data</EmptyStateDescription>
        <EmptyStateAction><button>Import</button></EmptyStateAction>
      </EmptyState>,
    )
    expect(html).toContain('No data')
    expect(html).toContain('Import some data')
    expect(html).toContain('Import')
  })

  it('renders nothing when empty', () => {
    const html = renderToStaticMarkup(<EmptyState />)
    expect(html).toBe('')
  })
})

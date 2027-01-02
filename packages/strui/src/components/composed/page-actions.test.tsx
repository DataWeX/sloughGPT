import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { renderToStaticMarkup } from 'react-dom/server'

import { PageActions, PageActionsPrimary, PageActionsSecondary, PageActionsTrailing } from './page-actions'

describe('PageActions', () => {
  it('renders primary action', () => {
    const html = renderToStaticMarkup(<PageActions><PageActionsPrimary><button>Create</button></PageActionsPrimary></PageActions>)
    expect(html).toContain('Create')
  })

  it('renders secondary actions', () => {
    const html = renderToStaticMarkup(<PageActions><PageActionsSecondary><button>Import</button></PageActionsSecondary></PageActions>)
    expect(html).toContain('Import')
  })

  it('renders trailing actions', () => {
    const html = renderToStaticMarkup(<PageActions><PageActionsTrailing><button>More</button></PageActionsTrailing></PageActions>)
    expect(html).toContain('More')
  })

  it('renders all action slots', () => {
    const html = renderToStaticMarkup(
      <PageActions>
        <PageActionsPrimary><button>Save</button></PageActionsPrimary>
        <PageActionsSecondary><button>Cancel</button></PageActionsSecondary>
        <PageActionsTrailing><button>Delete</button></PageActionsTrailing>
      </PageActions>,
    )
    expect(html).toContain('Save')
    expect(html).toContain('Cancel')
    expect(html).toContain('Delete')
  })

  it('renders nothing when empty', () => {
    const { container } = render(<PageActions />)
    expect(container.firstChild).toBeNull()
  })
})
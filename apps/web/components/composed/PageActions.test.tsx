import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { PageActions, PageActionsPrimary, PageActionsSecondary, PageActionsTrailing } from './PageActions'

describe('PageActions', () => {
  it('renders primary action', () => {
    render(<PageActions><PageActionsPrimary><button>Create</button></PageActionsPrimary></PageActions>)
    expect(screen.getByText('Create')).toBeInTheDocument()
  })

  it('renders secondary actions', () => {
    render(<PageActions><PageActionsSecondary><button>Import</button></PageActionsSecondary></PageActions>)
    expect(screen.getByText('Import')).toBeInTheDocument()
  })

  it('renders trailing actions', () => {
    render(<PageActions><PageActionsTrailing><button>More</button></PageActionsTrailing></PageActions>)
    expect(screen.getByText('More')).toBeInTheDocument()
  })

  it('renders all action slots', () => {
    render(
      <PageActions>
        <PageActionsPrimary><button>Save</button></PageActionsPrimary>
        <PageActionsSecondary><button>Cancel</button></PageActionsSecondary>
        <PageActionsTrailing><button>Delete</button></PageActionsTrailing>
      </PageActions>,
    )
    expect(screen.getByText('Save')).toBeInTheDocument()
    expect(screen.getByText('Cancel')).toBeInTheDocument()
    expect(screen.getByText('Delete')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<PageActions />)
    expect(container.firstChild).toBeNull()
  })
})

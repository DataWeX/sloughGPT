import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { PageActions } from './PageActions'

describe('PageActions', () => {
  it('renders primary action', () => {
    render(<PageActions><PageActions.Primary><button>Create</button></PageActions.Primary></PageActions>)
    expect(screen.getByText('Create')).toBeInTheDocument()
  })

  it('renders secondary actions', () => {
    render(<PageActions><PageActions.Secondary><button>Import</button></PageActions.Secondary></PageActions>)
    expect(screen.getByText('Import')).toBeInTheDocument()
  })

  it('renders trailing actions', () => {
    render(<PageActions><PageActions.Trailing><button>More</button></PageActions.Trailing></PageActions>)
    expect(screen.getByText('More')).toBeInTheDocument()
  })

  it('renders all action slots', () => {
    render(
      <PageActions>
        <PageActions.Primary><button>Save</button></PageActions.Primary>
        <PageActions.Secondary><button>Cancel</button></PageActions.Secondary>
        <PageActions.Trailing><button>Delete</button></PageActions.Trailing>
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

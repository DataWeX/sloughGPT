import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { PageActions } from './PageActions'

describe('PageActions', () => {
  it('renders primary action', () => {
    render(<PageActions primary={<button>Create</button>} />)
    expect(screen.getByText('Create')).toBeInTheDocument()
  })

  it('renders secondary actions', () => {
    render(<PageActions secondary={<button>Import</button>} />)
    expect(screen.getByText('Import')).toBeInTheDocument()
  })

  it('renders trailing actions', () => {
    render(<PageActions trailing={<button>More</button>} />)
    expect(screen.getByText('More')).toBeInTheDocument()
  })

  it('renders all action slots', () => {
    render(
      <PageActions
        primary={<button>Save</button>}
        secondary={<button>Cancel</button>}
        trailing={<button>Delete</button>}
      />,
    )
    expect(screen.getByText('Save')).toBeInTheDocument()
    expect(screen.getByText('Cancel')).toBeInTheDocument()
    expect(screen.getByText('Delete')).toBeInTheDocument()
  })

  it('renders nothing when no actions provided', () => {
    const { container } = render(<PageActions />)
    expect(container.firstChild).toBeNull()
  })
})

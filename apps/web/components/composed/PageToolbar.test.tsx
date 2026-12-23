import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { PageToolbar, PageToolbarSearch, PageToolbarFilters, PageToolbarActions } from './PageToolbar'

describe('PageToolbar', () => {
  it('renders search', () => {
    render(<PageToolbar><PageToolbarSearch><input placeholder="Search..." /></PageToolbarSearch></PageToolbar>)
    expect(screen.getByPlaceholderText('Search...')).toBeInTheDocument()
  })

  it('renders filters', () => {
    render(<PageToolbar><PageToolbarFilters><button>Filter</button></PageToolbarFilters></PageToolbar>)
    expect(screen.getByText('Filter')).toBeInTheDocument()
  })

  it('renders actions', () => {
    render(<PageToolbar><PageToolbarActions><button>Delete</button></PageToolbarActions></PageToolbar>)
    expect(screen.getByText('Delete')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<PageToolbar />)
    expect(container.firstChild).toBeNull()
  })
})

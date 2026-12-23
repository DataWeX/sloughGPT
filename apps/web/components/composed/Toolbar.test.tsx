import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { Toolbar, ToolbarSearch, ToolbarFilters, ToolbarActions } from './Toolbar'

describe('Toolbar', () => {
  it('renders search', () => {
    render(<Toolbar><ToolbarSearch><input placeholder="Search..." /></ToolbarSearch></Toolbar>)
    expect(screen.getByPlaceholderText('Search...')).toBeInTheDocument()
  })

  it('renders filters', () => {
    render(<Toolbar><ToolbarFilters><button>Filter</button></ToolbarFilters></Toolbar>)
    expect(screen.getByText('Filter')).toBeInTheDocument()
  })

  it('renders actions', () => {
    render(<Toolbar><ToolbarActions><button>Delete</button></ToolbarActions></Toolbar>)
    expect(screen.getByText('Delete')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<Toolbar />)
    expect(container.firstChild).toBeNull()
  })
})

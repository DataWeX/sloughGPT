import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { PageToolbar } from './PageToolbar'

describe('PageToolbar', () => {
  it('renders search', () => {
    render(<PageToolbar><PageToolbar.Search><input placeholder="Search..." /></PageToolbar.Search></PageToolbar>)
    expect(screen.getByPlaceholderText('Search...')).toBeInTheDocument()
  })

  it('renders filters', () => {
    render(<PageToolbar><PageToolbar.Filters><button>Filter</button></PageToolbar.Filters></PageToolbar>)
    expect(screen.getByText('Filter')).toBeInTheDocument()
  })

  it('renders actions', () => {
    render(<PageToolbar><PageToolbar.Actions><button>Delete</button></PageToolbar.Actions></PageToolbar>)
    expect(screen.getByText('Delete')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<PageToolbar />)
    expect(container.firstChild).toBeNull()
  })
})

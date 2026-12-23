import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { EmptyState, EmptyStateIcon, EmptyStateTitle, EmptyStateDescription, EmptyStateAction } from './EmptyState'

describe('EmptyState', () => {
  it('renders title', () => {
    render(<EmptyState><EmptyStateTitle>No items</EmptyStateTitle></EmptyState>)
    expect(screen.getByText('No items')).toBeInTheDocument()
  })

  it('renders description', () => {
    render(<EmptyState><EmptyStateDescription>Add your first item</EmptyStateDescription></EmptyState>)
    expect(screen.getByText('Add your first item')).toBeInTheDocument()
  })

  it('renders action', () => {
    render(<EmptyState><EmptyStateAction><button>Create</button></EmptyStateAction></EmptyState>)
    expect(screen.getByText('Create')).toBeInTheDocument()
  })

  it('renders full composition', () => {
    render(
      <EmptyState>
        <EmptyStateIcon>📭</EmptyStateIcon>
        <EmptyStateTitle>No data</EmptyStateTitle>
        <EmptyStateDescription>Import some data to get started</EmptyStateDescription>
        <EmptyStateAction><button>Import</button></EmptyStateAction>
      </EmptyState>,
    )
    expect(screen.getByText('No data')).toBeInTheDocument()
    expect(screen.getByText('Import some data to get started')).toBeInTheDocument()
    expect(screen.getByText('Import')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<EmptyState />)
    expect(container.firstChild).toBeNull()
  })
})

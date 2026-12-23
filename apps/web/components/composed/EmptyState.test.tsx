import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { EmptyState } from './EmptyState'

describe('EmptyState', () => {
  it('renders title', () => {
    render(<EmptyState><EmptyState.Title>No items</EmptyState.Title></EmptyState>)
    expect(screen.getByText('No items')).toBeInTheDocument()
  })

  it('renders description', () => {
    render(<EmptyState><EmptyState.Description>Add your first item</EmptyState.Description></EmptyState>)
    expect(screen.getByText('Add your first item')).toBeInTheDocument()
  })

  it('renders action', () => {
    render(<EmptyState><EmptyState.Action><button>Create</button></EmptyState.Action></EmptyState>)
    expect(screen.getByText('Create')).toBeInTheDocument()
  })

  it('renders full composition', () => {
    render(
      <EmptyState>
        <EmptyState.Icon>📭</EmptyState.Icon>
        <EmptyState.Title>No data</EmptyState.Title>
        <EmptyState.Description>Import some data to get started</EmptyState.Description>
        <EmptyState.Action><button>Import</button></EmptyState.Action>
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

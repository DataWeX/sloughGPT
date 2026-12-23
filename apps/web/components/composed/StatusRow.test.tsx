import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { StatusRow, StatusRowLabel, StatusRowValue, StatusRowIcon } from './StatusRow'

describe('StatusRow', () => {
  it('renders label and value', () => {
    render(<StatusRow><StatusRowLabel>Status</StatusRowLabel><StatusRowValue>Active</StatusRowValue></StatusRow>)
    expect(screen.getByText('Status')).toBeInTheDocument()
    expect(screen.getByText('Active')).toBeInTheDocument()
  })

  it('renders icon', () => {
    render(<StatusRow><StatusRowIcon>●</StatusRowIcon><StatusRowValue>OK</StatusRowValue></StatusRow>)
    expect(screen.getByText('●')).toBeInTheDocument()
    expect(screen.getByText('OK')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<StatusRow />)
    expect(container.firstChild).toBeNull()
  })
})

import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { PageSection } from './PageSection'

describe('PageSection', () => {
  it('renders title', () => {
    render(<PageSection title="Recent Activity"><p>Content</p></PageSection>)
    expect(screen.getByText('Recent Activity')).toBeInTheDocument()
  })

  it('renders description', () => {
    render(<PageSection title="T" description="Last 24 hours"><p>C</p></PageSection>)
    expect(screen.getByText('Last 24 hours')).toBeInTheDocument()
  })

  it('renders children', () => {
    render(<PageSection title="T"><p>Child content</p></PageSection>)
    expect(screen.getByText('Child content')).toBeInTheDocument()
  })

  it('renders action', () => {
    render(<PageSection title="T" action={<button>View all</button>}><p>C</p></PageSection>)
    expect(screen.getByText('View all')).toBeInTheDocument()
  })

  it('applies testId', () => {
    const { container } = render(<PageSection title="T" testId="sec-1"><p>C</p></PageSection>)
    expect(container.querySelector('[data-testid="sec-1"]')).toBeInTheDocument()
  })
})

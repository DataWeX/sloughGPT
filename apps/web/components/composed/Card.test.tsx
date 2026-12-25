import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { Card, CardHeader, CardTitle, CardBody, CardContent, CardFooter, CardActions, CardDropdown, CardDescription } from './Card'

describe('Card', () => {
  it('renders children', () => {
    render(<Card><CardBody>Hello</CardBody></Card>)
    expect(screen.getByText('Hello')).toBeInTheDocument()
  })

  it('renders full composition', () => {
    render(
      <Card>
        <CardHeader>
          <CardTitle>Title</CardTitle>
          <CardDropdown><button>⋮</button></CardDropdown>
        </CardHeader>
        <CardBody>Body content</CardBody>
        <CardFooter>
          <CardDescription>Footer text</CardDescription>
          <CardActions><button>Action</button></CardActions>
        </CardFooter>
      </Card>,
    )
    expect(screen.getByText('Title')).toBeInTheDocument()
    expect(screen.getByText('Body content')).toBeInTheDocument()
    expect(screen.getByText('Footer text')).toBeInTheDocument()
    expect(screen.getByText('Action')).toBeInTheDocument()
    expect(screen.getByText('⋮')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<Card />)
    expect(container.firstChild).toBeNull()
  })

  it('applies hover class', () => {
    const { container } = render(<Card hover><CardBody>X</CardBody></Card>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('hover:border-border/60')
  })
})

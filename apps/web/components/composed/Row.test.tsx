import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { Row } from './Row'

describe('Row', () => {
  it('renders children', () => {
    render(<Row><span>A</span><span>B</span></Row>)
    expect(screen.getByText('A')).toBeInTheDocument()
    expect(screen.getByText('B')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<Row />)
    expect(container.firstChild).toBeNull()
  })

  it('applies gap class', () => {
    const { container } = render(<Row gap="lg"><span>A</span></Row>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('gap-4')
  })

  it('applies align class', () => {
    const { container } = render(<Row align="start"><span>A</span></Row>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('items-start')
  })

  it('applies justify class', () => {
    const { container } = render(<Row justify="between"><span>A</span></Row>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('justify-between')
  })

  it('applies wrap class', () => {
    const { container } = render(<Row wrap><span>A</span></Row>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('flex-wrap')
  })
})

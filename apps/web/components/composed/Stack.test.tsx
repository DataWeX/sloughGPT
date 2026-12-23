import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { Stack } from './Stack'

describe('Stack', () => {
  it('renders children', () => {
    render(<Stack><span>A</span><span>B</span></Stack>)
    expect(screen.getByText('A')).toBeInTheDocument()
    expect(screen.getByText('B')).toBeInTheDocument()
  })

  it('renders nothing when empty', () => {
    const { container } = render(<Stack />)
    expect(container.firstChild).toBeNull()
  })

  it('applies gap class', () => {
    const { container } = render(<Stack gap="lg"><span>A</span></Stack>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('gap-4')
  })

  it('applies align class', () => {
    const { container } = render(<Stack align="start"><span>A</span></Stack>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('items-start')
  })

  it('applies justify class', () => {
    const { container } = render(<Stack justify="between"><span>A</span></Stack>)
    const el = container.firstChild as HTMLElement
    expect(el.className).toContain('justify-between')
  })
})

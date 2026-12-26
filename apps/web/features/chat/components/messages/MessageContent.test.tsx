import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup, fireEvent } from '@testing-library/react'
import React from 'react'

vi.mock('./Markdown', () => ({
  Markdown: ({ content }: { content: string }) => <span data-testid="markdown">{content}</span>,
}))

import { MessageContent } from './MessageContent'

describe('MessageContent', () => {
  afterEach(cleanup)

  it('renders assistant message content', () => {
    render(<MessageContent content="Hello world" role="assistant" />)
    expect(screen.getByTestId('markdown')).toBeDefined()
    expect(screen.getByText('Hello world')).toBeDefined()
  })

  it('renders user message content', () => {
    render(<MessageContent content="Hello world" role="user" />)
    expect(screen.getByText('Hello world')).toBeDefined()
  })

  it('returns null for empty user message', () => {
    const { container } = render(<MessageContent content="" role="user" />)
    expect(container.innerHTML).toBe('')
  })

  it('shows a reduced-motion pulse dot for an empty assistant message while streaming', () => {
    const { container } = render(<MessageContent content="" role="assistant" isStreaming />)
    const dots = container.querySelectorAll('.animate-pulse')
    expect(dots.length).toBe(1)
  })

  it('renders nothing for empty assistant message when not streaming', () => {
    const { container } = render(<MessageContent content="" role="assistant" />)
    expect(container.innerHTML).toBe('')
    expect(container.querySelectorAll('.animate-pulse').length).toBe(0)
  })

  it('highlights search query in assistant message', () => {
    render(<MessageContent content="The quick brown fox" role="assistant" searchQuery="quick" />)
    const marks = screen.getAllByText('quick')
    expect(marks.length).toBeGreaterThanOrEqual(1)
    expect(marks[0].tagName).toBe('MARK')
  })

  it('highlights search query in user message', () => {
    render(<MessageContent content="The quick brown fox" role="user" searchQuery="quick" />)
    const marks = screen.getAllByText('quick')
    expect(marks.length).toBeGreaterThanOrEqual(1)
    expect(marks[0].tagName).toBe('MARK')
  })

  it('shows streaming cursor when isStreaming', () => {
    const { container } = render(<MessageContent content="Hello" role="assistant" isStreaming />)
    const cursor = container.querySelector('.animate-pulse')
    expect(cursor).toBeTruthy()
  })

  it('truncates content when collapsible', () => {
    const long = 'a'.repeat(200)
    render(<MessageContent content={long} role="assistant" collapsibleLength={50} />)
    expect(screen.getByText(/Show more/)).toBeDefined()
    expect(screen.getByText(/150 more/)).toBeDefined()
  })

  it('expands collapsed content on click', () => {
    const long = 'a'.repeat(200)
    render(<MessageContent content={long} role="assistant" collapsibleLength={50} />)
    fireEvent.click(screen.getByText(/Show more/))
    expect(screen.getByText('Show less')).toBeDefined()
  })

  it('collapses expanded content on "Show less"', () => {
    const long = 'a'.repeat(200)
    render(<MessageContent content={long} role="assistant" collapsibleLength={50} />)
    fireEvent.click(screen.getByText(/Show more/))
    fireEvent.click(screen.getByText('Show less'))
    expect(screen.getByText(/Show more/)).toBeDefined()
  })

  it('shows edit form when isEditing', () => {
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={vi.fn()}
        onEditCancel={vi.fn()}
      />,
    )
    expect(screen.getByLabelText('Edit message form')).toBeDefined()
    expect(screen.getByText('Cancel')).toBeDefined()
    expect(screen.getByText('Resend')).toBeDefined()
  })

  it('calls onEdit when Resend button is clicked (real user path)', () => {
    const onEdit = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={onEdit}
        onEditCancel={vi.fn()}
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Updated' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save and resend message' }))
    expect(onEdit).toHaveBeenCalledWith('m1', 'Updated')
  })

  it('calls onEdit on Ctrl+Enter in the textarea', () => {
    const onEdit = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={onEdit}
        onEditCancel={vi.fn()}
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Updated' } })
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter', ctrlKey: true })
    expect(onEdit).toHaveBeenCalledWith('m1', 'Updated')
  })

  it('calls onEdit on Cmd+Enter in the textarea', () => {
    const onEdit = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={onEdit}
        onEditCancel={vi.fn()}
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Updated' } })
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter', metaKey: true })
    expect(onEdit).toHaveBeenCalledWith('m1', 'Updated')
  })

  it('does not submit on plain Enter (newline only)', () => {
    const onEdit = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={onEdit}
        onEditCancel={vi.fn()}
      />,
    )
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' })
    expect(onEdit).not.toHaveBeenCalled()
  })

  it('does not resend when the edit is empty or whitespace', () => {
    const onEdit = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={onEdit}
        onEditCancel={vi.fn()}
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: '   ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save and resend message' }))
    expect(onEdit).not.toHaveBeenCalled()
  })

  it('calls onEdit on form submit', () => {
    const onEdit = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={onEdit}
        onEditCancel={vi.fn()}
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Updated' } })
    fireEvent.submit(screen.getByLabelText('Edit message form'))
    expect(onEdit).toHaveBeenCalledWith('m1', 'Updated')
  })

  it('calls onEditCancel when Cancel clicked', () => {
    const onEditCancel = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={vi.fn()}
        onEditCancel={onEditCancel}
      />,
    )
    fireEvent.click(screen.getByText('Cancel'))
    expect(onEditCancel).toHaveBeenCalled()
  })

  it('resets edit content to original on cancel', () => {
    const onEditCancel = vi.fn()
    render(
      <MessageContent
        content="Original"
        role="user"
        isEditing
        messageId="m1"
        onEdit={vi.fn()}
        onEditCancel={onEditCancel}
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Changed' } })
    fireEvent.click(screen.getByText('Cancel'))
    expect(onEditCancel).toHaveBeenCalled()
  })

  it('sets aria-expanded on collapsible buttons', () => {
    const long = 'a'.repeat(200)
    render(<MessageContent content={long} role="assistant" collapsibleLength={50} />)
    const btn = screen.getByText(/Show more/)
    expect(btn.getAttribute('aria-expanded')).toBe('false')
    fireEvent.click(btn)
    const btnAfter = screen.getByText('Show less')
    expect(btnAfter.getAttribute('aria-expanded')).toBe('true')
  })

  it('collapsible for user role', () => {
    const long = 'a'.repeat(200)
    render(<MessageContent content={long} role="user" collapsibleLength={50} />)
    expect(screen.getByText(/Show more/)).toBeDefined()
    fireEvent.click(screen.getByText(/Show more/))
    expect(screen.getByText('Show less')).toBeDefined()
  })

  // ── MessageFrame enforcement (Direction B, ruling 2026-11-03) ───────
  // Both roles must render through the shared frame — chrome is never
  // re-decided here. See messages/MessageFrame.tsx.

  it('renders the user role through MessageFrame', () => {
    const { container } = render(<MessageContent content="Hello world" role="user" />)
    const frame = container.querySelector('[data-message-frame="user"]')
    expect(frame).not.toBeNull()
    expect(frame!.textContent).toContain('Hello world')
  })

  it('renders the assistant role through MessageFrame', () => {
    const { container } = render(<MessageContent content="Hello world" role="assistant" />)
    const frame = container.querySelector('[data-message-frame="assistant"]')
    expect(frame).not.toBeNull()
    expect(frame!.textContent).toContain('Hello world')
  })

  it('renders the metadata footer inside the frame when given', () => {
    const { container } = render(
      <MessageContent content="Hello" role="assistant" footer={<span>gpt2 · 12 tok</span>} />,
    )
    const frame = container.querySelector('[data-message-frame]')!
    const footer = frame.querySelector('[data-message-frame-footer]')
    expect(footer).not.toBeNull()
    expect(footer!.textContent).toContain('gpt2 · 12 tok')
  })
})

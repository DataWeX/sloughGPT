import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { renderToStaticMarkup } from 'react-dom/server'

import { StatusBanner } from './status-banner'

afterEach(() => {
  cleanup()
})

describe('StatusBanner', () => {
  it('renders the message with the default info variant', () => {
    const html = renderToStaticMarkup(<StatusBanner message="Saved" />)
    expect(html).toContain('Saved')
    expect(html).toContain('bg-primary/10')
    expect(html).toContain('role="status"')
  })

  it('uses alert semantics for the error variant', () => {
    const html = renderToStaticMarkup(<StatusBanner variant="error" message="Failed" />)
    expect(html).toContain('bg-destructive/10')
    expect(html).toContain('role="alert"')
  })

  it('maps every variant to its semantic token', () => {
    expect(renderToStaticMarkup(<StatusBanner variant="success" message="x" />)).toContain(
      'bg-success/10',
    )
    expect(renderToStaticMarkup(<StatusBanner variant="warning" message="x" />)).toContain(
      'bg-warning/10',
    )
  })

  it('renders a Retry button when onRetry is given and fires it', () => {
    const onRetry = vi.fn()
    render(<StatusBanner message="Oops" onRetry={onRetry} />)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it('renders a Dismiss button that hides the banner and fires onDismiss', () => {
    const onDismiss = vi.fn()
    render(<StatusBanner message="Hi" onDismiss={onDismiss} />)
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(onDismiss).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('Hi')).toBeNull()
  })

  it('hides Dismiss when not dismissible and no onDismiss', () => {
    const html = renderToStaticMarkup(<StatusBanner message="Hi" dismissible={false} />)
    expect(html).not.toContain('Dismiss')
  })

  it('renders no actions when neither retry nor dismiss is available', () => {
    const html = renderToStaticMarkup(<StatusBanner message="Hi" dismissible={false} />)
    expect(html).not.toContain('Retry')
  })
})
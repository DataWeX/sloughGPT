import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'

import { notify } from '@/lib/notify'

import { NotificationToasts } from './NotificationToasts'

describe('NotificationToasts', () => {
  beforeEach(() => {
    notify.clearToasts()
  })

  it('portals store toasts to body and renders undo', () => {
    const onUndo = vi.fn()
    notify.toast('Saved', { type: 'success', onUndo })

    render(<NotificationToasts />)

    const toast = screen.getByText('Saved')
    expect(document.body.contains(toast)).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(onUndo).toHaveBeenCalledTimes(1)
  })

  it('clears all from the host', () => {
    notify.toast('One', { type: 'info' })
    notify.toast('Two', { type: 'info' })
    notify.toast('Three', { type: 'info' })

    render(<NotificationToasts />)

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss all notifications' }))
    expect(screen.queryByText('One')).not.toBeInTheDocument()
    expect(screen.queryByText('Two')).not.toBeInTheDocument()
    expect(screen.queryByText('Three')).not.toBeInTheDocument()
  })
})

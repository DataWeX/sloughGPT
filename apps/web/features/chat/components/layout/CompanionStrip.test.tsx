import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { CompanionStrip } from './CompanionStrip'

function renderStrip(overrides: Partial<Parameters<typeof CompanionStrip>[0]> = {}) {
  const props = {
    speaker: 'Rhea',
    userName: 'Mana',
    userMood: 'calm',
    speaking: false,
    canReplay: true,
    onUserNameChange: vi.fn(),
    onUserMoodChange: vi.fn(),
    onSpeak: vi.fn(),
    onReplay: vi.fn(),
    ...overrides,
  }
  render(<CompanionStrip {...props} />)
  return props
}

describe('CompanionStrip', () => {
  it('labels both owner fields and both actions', () => {
    renderStrip()
    expect(screen.getByLabelText('Your name')).toBeTruthy()
    expect(screen.getByLabelText('Your mood')).toBeTruthy()
    expect(screen.getByLabelText('Speak with companion')).toBeTruthy()
    expect(screen.getByLabelText('Replay last companion reply')).toBeTruthy()
  })

  it('persists owner edits through the supplied handlers', () => {
    const props = renderStrip()
    fireEvent.change(screen.getByLabelText('Your name'), { target: { value: 'Ada' } })
    fireEvent.change(screen.getByLabelText('Your mood'), { target: { value: 'curious' } })
    expect(props.onUserNameChange).toHaveBeenCalledWith('Ada')
    expect(props.onUserMoodChange).toHaveBeenCalledWith('curious')
  })

  it('disables replay until there is a reply and announces speech', () => {
    const { onSpeak } = renderStrip({ canReplay: false, speaking: true })
    expect(
      (screen.getByLabelText('Replay last companion reply') as HTMLButtonElement).disabled,
    ).toBe(true)
    expect(screen.getByText('Speaking…').getAttribute('aria-live')).toBe('polite')
    fireEvent.click(screen.getByLabelText('Speak with companion'))
    expect(onSpeak).toHaveBeenCalled()
  })
})

import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, fireEvent, cleanup, act } from '@testing-library/react'
import React from 'react'

vi.mock('@sloughgpt/strui', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@sloughgpt/strui')>()
  function SelectTrigger({ children, ...props }: any) {
    return <button {...props}>{children}</button>
  }
  return {
    ...actual,
    cn: (...args: any[]) => args.filter(Boolean).join(' '),
    Button: ({ children, onClick, ...rest }: any) => (
      <button onClick={onClick} {...rest}>
        {children}
      </button>
    ),
    IconX: () => <span data-testid="icon-x">x</span>,
    IconRefresh: () => <span data-testid="icon-refresh">refresh</span>,
    IconSettings: () => <span data-testid="icon-settings">settings</span>,
    IconSpeaker: () => <span data-testid="icon-speaker">speaker</span>,
    IconMicFilled: () => <span data-testid="icon-mic-filled">mic-filled</span>,
    Slider: ({ value, onValueChange, min, max, step, label }: any) => (
      <div>
        {label && <label>{label}</label>}
        <input
          type="range"
          value={value?.[0]}
          onChange={(e) => onValueChange?.([Number(e.target.value)])}
          min={min}
          max={max}
          step={step}
          data-testid="slider"
        />
      </div>
    ),
    Select: ({ children }: any) => <div data-testid="select">{children}</div>,
    SelectTrigger,
    SelectValue: ({ placeholder }: any) => <span data-testid="select-value">{placeholder}</span>,
    SelectContent: ({ children }: any) => <div data-testid="select-content">{children}</div>,
    SelectItem: ({ children, value }: any) => (
      <button data-testid="select-item" data-value={value}>
        {children}
      </button>
    ),
    Switch: ({ checked, onCheckedChange, disabled, 'aria-label': label, ...rest }: any) => (
      <button
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        onClick={() => onCheckedChange?.(!checked)}
        {...rest}
      />
    ),

    Spinner: ({ className }: any) => <div className={className} data-testid="spinner" />,
    Skeleton: ({ className }: any) => <div className={className} data-testid="skeleton" />,
    ActionCard: ({ title, children }: any) => (
      <div data-testid="action-card">
        <h3>{title}</h3>
        {children}
      </div>
    ),
    Tabs: ({ children }: any) => <div>{children}</div>,
    TabsList: ({ children }: any) => <div>{children}</div>,
    TabsTrigger: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    TabsContent: ({ children }: any) => <div>{children}</div>,
    Badge: ({ children, ...props }: any) => <span {...props}>{children}</span>,
    Textarea: ({ value, onChange, ...props }: any) => (
      <textarea value={value} onChange={onChange} {...props} />
    ),
    Separator: () => <hr />,
    Tooltip: ({ children }: any) => <>{children}</>,
    TooltipTrigger: ({ children }: any) => <>{children}</>,
    TooltipContent: ({ children }: any) => <>{children}</>,
    Progress: ({ value }: any) => <div data-testid="progress" data-value={value} />,
    Avatar: ({ children }: any) => <div>{children}</div>,
    AvatarFallback: ({ children }: any) => <div>{children}</div>,
    ScrollArea: ({ children }: any) => <div>{children}</div>,
    Table: ({ children }: any) => <table>{children}</table>,
    TableBody: ({ children }: any) => <tbody>{children}</tbody>,
    TableRow: ({ children }: any) => <tr>{children}</tr>,
    TableCell: ({ children }: any) => <td>{children}</td>,
    TableHead: ({ children }: any) => <th>{children}</th>,
    TableHeader: ({ children }: any) => <thead>{children}</thead>,
    Collapsible: ({ children }: any) => <div>{children}</div>,
    CollapsibleTrigger: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    CollapsibleContent: ({ children }: any) => <div>{children}</div>,
    Toggle: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    ToggleGroup: ({ children }: any) => <div>{children}</div>,
    ToggleGroupItem: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    Command: ({ children }: any) => <div>{children}</div>,
    CommandInput: ({ ...props }: any) => <input {...props} />,
    CommandList: ({ children }: any) => <div>{children}</div>,
    CommandEmpty: ({ children }: any) => <div>{children}</div>,
    CommandGroup: ({ children }: any) => <div>{children}</div>,
    CommandItem: ({ children, ...props }: any) => <div {...props}>{children}</div>,
  }
})

import { VoiceChatMode } from './VoiceChatMode'

function makeMockRecognition() {
  const handlers: Record<string, ((...args: any[]) => void) | null> = {
    start: null,
    end: null,
    error: null,
    result: null,
  }
  const instance = {
    continuous: false,
    interimResults: false,
    lang: '',
    start: vi.fn(() => setTimeout(() => handlers.start?.())),
    stop: vi.fn(() => setTimeout(() => handlers.end?.())),
    abort: vi.fn(),
    get onstart() {
      return handlers.start
    },
    set onstart(fn) {
      handlers.start = fn
    },
    get onend() {
      return handlers.end
    },
    set onend(fn) {
      handlers.end = fn
    },
    get onerror() {
      return handlers.error
    },
    set onerror(fn) {
      handlers.error = fn
    },
    get onresult() {
      return handlers.result
    },
    set onresult(fn) {
      handlers.result = fn
    },
  }
  return { instance, handlers }
}

function makeResultEvent(
  resultIndex = 0,
  results: Array<{ transcript: string; isFinal: boolean }>,
) {
  return {
    resultIndex,
    results: results.map((r, i) => ({
      isFinal: r.isFinal,
      0: { transcript: r.transcript, confidence: 0.9 },
      [i === 0 ? 'length' : '']: undefined,
    })),
    length: results.length,
  } as any
}

describe('VoiceChatMode', () => {
  const onMessage = vi.fn()
  const onClose = vi.fn()
  let mockRecognition: ReturnType<typeof makeMockRecognition>

  function setupSpeechRecognition() {
    mockRecognition = makeMockRecognition()
    const Ctor = vi.fn(() => mockRecognition.instance)
    ;(window as any).SpeechRecognition = Ctor
    return Ctor
  }

  beforeEach(() => {
    vi.clearAllMocks()
    vi.useFakeTimers()
    delete (window as any).SpeechRecognition
    delete (window as any).webkitSpeechRecognition
    // Mock getUserMedia for audio level monitoring
    ;(navigator as any).mediaDevices = {
      getUserMedia: vi.fn().mockResolvedValue({
        getTracks: () => [{ stop: vi.fn() }],
      }),
    }
    // Mock AudioContext for waveform + server-mode capture fallback
    const mockDisconnect = vi.fn()
    ;(window as any).AudioContext = vi.fn((opts?: { sampleRate?: number }) => ({
      sampleRate: opts?.sampleRate ?? 48000,
      createAnalyser: () => ({
        fftSize: 256,
        smoothingTimeConstant: 0.4,
        frequencyBinCount: 128,
        getByteFrequencyData: vi.fn(),
        connect: vi.fn(),
      }),
      createMediaStreamSource: () => ({ connect: vi.fn(), disconnect: mockDisconnect }),
      createScriptProcessor: () => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
        onaudioprocess: null,
      }),
      createGain: () => ({ gain: { value: 0 }, connect: vi.fn(), disconnect: vi.fn() }),
      close: vi.fn(),
    }))
  })

  afterEach(() => {
    vi.useRealTimers()
    cleanup()
    delete (window as any).SpeechRecognition
    delete (window as any).webkitSpeechRecognition
    delete (navigator as any).mediaDevices
    delete (window as any).AudioContext
  })

  it('falls back to server transcription when SpeechRecognition not available', async () => {
    // No setupSpeechRecognition() — Electron pane / Android WebView world.
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    // Server mode engaged via the mic: listening, no dead-end error banner.
    expect((navigator as any).mediaDevices.getUserMedia).toHaveBeenCalled()
    expect(screen.getByText('Listening')).toBeDefined()
    expect(screen.queryByText(/Speech recognition not supported/)).toBeNull()
    expect(screen.queryByText('Microphone access denied')).toBeNull()
  })

  it('renders close button', () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    expect(screen.getByLabelText('Exit voice mode')).toBeDefined()
  })

  it('shows listening state after recognition starts', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })
    // Header shows "Listening" (no dots), body shows instructions
    expect(screen.getByText('Listening')).toBeDefined()
  })

  it('calls onClose when close button clicked', () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    fireEvent.click(screen.getByLabelText('Exit voice mode'))
    expect(onClose).toHaveBeenCalled()
  })

  it('shows interim text during recognition', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    act(() => {
      mockRecognition.handlers.result?.(
        makeResultEvent(0, [{ transcript: 'hello ', isFinal: false }]),
      )
    })

    expect(screen.getByText('hello')).toBeDefined()
  })

  it('accumulates final text', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    act(() => {
      mockRecognition.handlers.result?.(
        makeResultEvent(0, [{ transcript: 'hello world', isFinal: true }]),
      )
    })

    expect(screen.getByText('hello world')).toBeDefined()
  })

  it('stops listening when toggle button clicked while listening', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    fireEvent.click(screen.getByLabelText('Tap to stop listening'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(100)
    })

    expect(mockRecognition.instance.stop).toHaveBeenCalled()
  })

  it("fails over to server mode on 'not-allowed' (webviews grant getUserMedia separately)", async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    act(() => {
      mockRecognition.handlers.error?.({ error: 'not-allowed' } as any)
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    // Mic is still grantable via getUserMedia here — voice chat keeps
    // working on the server pipeline instead of dying with an error.
    expect(screen.queryByText('Microphone access denied')).toBeNull()
    expect(screen.getByText('Listening')).toBeDefined()
  })

  it("shows 'Microphone access denied' when 'not-allowed' AND the mic itself is denied", async () => {
    setupSpeechRecognition()
    ;(navigator as any).mediaDevices.getUserMedia = vi.fn().mockRejectedValue(new Error('denied'))
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    act(() => {
      mockRecognition.handlers.error?.({ error: 'not-allowed' } as any)
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    expect(screen.getByText('Microphone access denied')).toBeDefined()
  })

  it('shows error for speech recognition errors', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })

    act(() => {
      mockRecognition.handlers.error?.({ error: 'no-speech' } as any)
    })

    expect(screen.getByText('Speech error: no-speech')).toBeDefined()
  })

  it('shows instructions text when listening', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    expect(screen.getByText(/Speak naturally/)).toBeDefined()
  })

  it('renders settings button', () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    expect(screen.getByLabelText('Voice settings')).toBeDefined()
  })

  it('opens settings panel when settings button clicked', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    fireEvent.click(screen.getByLabelText('Voice settings'))
    expect(screen.getByText('Speech Rate')).toBeDefined()
    expect(screen.getByText('Interrupt Sensitivity')).toBeDefined()
    expect(screen.getByText('Auto-resume Listening')).toBeDefined()
  })

  it('toggles transcript visibility', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    const toggleBtn = screen.getByText('Show transcript')
    fireEvent.click(toggleBtn)
    expect(screen.getByText('Hide transcript')).toBeDefined()
  })

  it('shows exchange count in footer', async () => {
    setupSpeechRecognition()
    render(<VoiceChatMode onMessage={onMessage} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    expect(screen.getByText(/No conversation yet/)).toBeDefined()
  })
})

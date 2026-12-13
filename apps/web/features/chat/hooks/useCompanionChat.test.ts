import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook, act, waitFor } from '@testing-library/react'

const { mockTts, mockPlayAudio, mockGetKV, mockSetKV, mockState, mockListeners } = vi.hoisted(
  () => ({
    mockTts: vi.fn(),
    mockPlayAudio: vi.fn(),
    mockGetKV: vi.fn(),
    mockSetKV: vi.fn(),
    mockState: {
      messages: [] as Array<Record<string, unknown>>,
      loading: false,
      _config: null as null | {
        currentSoul: { name: string; description?: string; traits?: string[] } | null
      },
    },
    mockListeners: new Set<(state: any) => void>(),
  }),
)

vi.mock('@/lib/voice-controller', () => ({
  voiceController: { tts: mockTts, playAudio: mockPlayAudio },
}))
vi.mock('@/lib/db', () => ({
  chatDB: { getKV: mockGetKV, setKV: mockSetKV },
}))
vi.mock('@/lib/chat-store', () => ({
  useChatStore: Object.assign(
    (selector?: (state: typeof mockState) => unknown) =>
      selector ? selector(mockState) : mockState,
    {
      getState: () => mockState,
      subscribe: (listener: (state: typeof mockState) => void) => {
        mockListeners.add(listener)
        return () => mockListeners.delete(listener)
      },
    },
  ),
  // Mirror the real builder: soul block + owner-context block.
  buildChatSystemPrompt: (config: {
    currentSoul: { name: string; description?: string; traits?: string[] } | null
    personaPrompt?: string
  }) => {
    const parts: string[] = []
    if (config.currentSoul) {
      parts.push(`[Personality: ${config.currentSoul.name}]`)
      if (config.currentSoul.description) parts.push(config.currentSoul.description)
      if (config.currentSoul.traits?.length)
        parts.push(`Traits: ${config.currentSoul.traits.join(', ')}`)
    }
    if (config.personaPrompt) parts.push(config.personaPrompt)
    return parts.join('\n')
  },
}))

import { useCompanionChat } from './useCompanionChat'

function emitStoreChange() {
  act(() => {
    mockListeners.forEach((listener) => listener(mockState))
  })
}

describe('useCompanionChat — identity of the loaded model, not a mode', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockListeners.clear()
    mockState.messages = []
    mockState.loading = false
    mockState._config = {
      currentSoul: { name: 'Rhea', description: 'A warm friend.', traits: ['kind'] },
    }
    mockGetKV.mockImplementation((key: string) => {
      const values: Record<string, string> = {
        'companion:user_name': 'Mana',
        'companion:user_mood': 'calm',
        'companion:context_core': '1',
      }
      return Promise.resolve(values[key] ?? null)
    })
    mockSetKV.mockResolvedValue(undefined)
    mockTts.mockResolvedValue({
      audio: 'AAAA',
      duration_ms: 100,
      backend: 'server',
      sample_rate: 24000,
    })
    mockPlayAudio.mockResolvedValue(undefined)
  })

  it('takes the active personality from Personalities, not a second identity fetch', async () => {
    const { result } = renderHook(() => useCompanionChat({ enabled: true, showToast: vi.fn() }))
    await waitFor(() => {
      expect(result.current.userName).toBe('Mana')
      expect(result.current.speaker).toBe('Rhea')
    })
    // Owner context only — the soul block is not duplicated here.
    expect(result.current.personaPrompt).toContain("The user's name is Mana.")
    expect(result.current.personaPrompt).toContain("The user's mood is calm.")
    expect(result.current.personaPrompt).not.toContain('Rhea')
    // Voice builds its own /chat body, so it carries the loaded soul once.
    expect(result.current.voiceSystemPrompt).toContain('[Personality: Rhea]')
    expect(result.current.voiceSystemPrompt).toContain("The user's name is Mana.")
  })

  it('speaks each newly streamed assistant reply once, on the existing send path', async () => {
    const { result } = renderHook(() => useCompanionChat({ enabled: true, showToast: vi.fn() }))
    await waitFor(() => expect(result.current.speaker).toBe('Rhea'))
    expect(mockTts).not.toHaveBeenCalled()

    mockState.messages = [
      { id: 'a1', role: 'assistant', content: 'Hello Mana.', timestamp: new Date() },
    ]
    emitStoreChange()
    await waitFor(() => expect(mockTts).toHaveBeenCalledWith('Hello Mana.'))
    expect(mockPlayAudio).toHaveBeenCalledWith('AAAA', 24000)

    // Same transcript again (unrelated store update) must not re-speak it.
    emitStoreChange()
    await Promise.resolve()
    expect(mockTts).toHaveBeenCalledTimes(1)
  })

  it('keeps the text reply when TTS is unavailable', async () => {
    mockTts.mockRejectedValue(new Error('no tts'))
    const { result } = renderHook(() => useCompanionChat({ enabled: true, showToast: vi.fn() }))
    await waitFor(() => expect(result.current.speaker).toBe('Rhea'))
    mockState.messages = [
      { id: 'a2', role: 'assistant', content: 'Still here.', timestamp: new Date() },
    ]
    emitStoreChange()
    await waitFor(() => expect(result.current.lastReply).toBe('Still here.'))
    expect(vi.mocked(mockTts)).toHaveBeenCalled()
  })

  it('persists edits to the owner name and mood', async () => {
    const { result } = renderHook(() => useCompanionChat({ enabled: true, showToast: vi.fn() }))
    await waitFor(() => expect(result.current.userName).toBe('Mana'))
    act(() => {
      result.current.setUserName('Ada')
      result.current.setUserMood('curious')
    })
    expect(mockSetKV).toHaveBeenCalledWith('companion:user_name', 'Ada')
    expect(mockSetKV).toHaveBeenCalledWith('companion:user_mood', 'curious')
  })

  it('replays the last reply without a second generation', async () => {
    const { result } = renderHook(() => useCompanionChat({ enabled: true, showToast: vi.fn() }))
    await waitFor(() => expect(result.current.speaker).toBe('Rhea'))
    mockState.messages = [
      { id: 'a3', role: 'assistant', content: 'Replay me.', timestamp: new Date() },
    ]
    emitStoreChange()
    await waitFor(() => expect(result.current.lastReply).toBe('Replay me.'))
    mockTts.mockClear()
    act(() => result.current.replay())
    await waitFor(() => expect(mockTts).toHaveBeenCalledWith('Replay me.'))
  })

  it('stays inert in plain /chat — no persona, no identity fetch, no TTS', async () => {
    const { result } = renderHook(() => useCompanionChat({ enabled: false, showToast: vi.fn() }))
    expect(result.current.personaPrompt).toBe('')
    expect(result.current.voiceSystemPrompt).toBe('')
    expect(result.current.useContextCore).toBe(false)
    expect(result.current.enabled).toBe(false)
    expect(result.current.speaker).toBe('Companion')
    expect(mockGetKV).not.toHaveBeenCalled()

    mockState.messages = [
      { id: 'a4', role: 'assistant', content: 'General chat reply.', timestamp: new Date() },
    ]
    emitStoreChange()
    await Promise.resolve()
    expect(mockTts).not.toHaveBeenCalled()
  })

  it('loads the context-core setting from the companion plugin', async () => {
    const { result } = renderHook(() => useCompanionChat({ enabled: true, showToast: vi.fn() }))
    await waitFor(() => expect(result.current.useContextCore).toBe(true))
  })

  it('drops the loaded context-core flag when leaving companion mode', async () => {
    const { result, rerender } = renderHook(
      ({ enabled }: { enabled: boolean }) => useCompanionChat({ enabled, showToast: vi.fn() }),
      { initialProps: { enabled: true } },
    )
    await waitFor(() => expect(result.current.useContextCore).toBe(true))

    rerender({ enabled: false })
    expect(result.current.enabled).toBe(false)
    expect(result.current.personaPrompt).toBe('')
    expect(result.current.useContextCore).toBe(false)
  })
})

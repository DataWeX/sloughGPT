import { renderHook, act } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach, afterEach, type MockInstance } from 'vitest'
import { chatDB } from '@/lib/db'
import { sessionController } from '@/lib/session-controller'

// ── Set up hoisted mocks first ──────────────────────────────────────────────
const { mockGetErrorInfo, mockGenerateSessionId, mockGetOrCreateUserId, mockStreamChatResponse } =
  vi.hoisted(() => ({
    mockGetErrorInfo: vi.fn((): any => null),
    mockGenerateSessionId: vi.fn(() => 'test-session-id'),
    mockGetOrCreateUserId: vi.fn(async () => 'test-user'),
    mockStreamChatResponse: vi.fn(),
  }))

vi.mock('@/features/chat/components/feedback/ErrorBanner', () => ({
  getErrorInfo: mockGetErrorInfo,
}))

vi.mock('@/lib/chat-utils', () => ({
  cleanStreamedContent: (s: string) => s,
  stripAssistantPrefix: (s: string) => s,
  getOrCreateUserId: mockGetOrCreateUserId,
  generateSessionId: mockGenerateSessionId,
  CURRENT_SESSION_KEY: 'man_current_conversation',
  buildLocalPrompt: vi.fn(() => 'prompt'),
  exportConversationAsMarkdown: vi.fn(),
  copyConversationAsMarkdown: vi.fn(),
}))

vi.mock('@/lib/stream-chat-response', () => ({
  streamChatResponse: mockStreamChatResponse,
}))

vi.mock('@/lib/chat-controller', () => ({
  chatController: { saveSessionContext: vi.fn(), regenerateStream: vi.fn() },
}))

vi.mock('@/lib/knowledge-controller', () => ({
  knowledgeController: { context: vi.fn().mockResolvedValue({ count: 0, context: '' }) },
}))

vi.mock('@/lib/multimodal-controller', () => ({
  multimodalController: {
    trainImage: vi.fn().mockResolvedValue({ caption: 'test' }),
    getCapabilities: vi.fn().mockResolvedValue({}),
    getTrainingReport: vi.fn().mockResolvedValue({}),
  },
}))

vi.mock('@/lib/error-store', () => ({
  useErrorStore: { getState: vi.fn(() => ({ addError: vi.fn() })) },
  addGlobalError: vi.fn(),
}))

vi.mock('@/lib/dev-log', () => ({
  devDebug: vi.fn(),
  trackEvent: vi.fn(),
  logger: {
    debug: vi.fn(),
    info: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
    critical: vi.fn(),
    child: vi.fn(() => ({
      debug: vi.fn(),
      info: vi.fn(),
      warning: vi.fn(),
      error: vi.fn(),
      critical: vi.fn(),
    })),
  },
}))

import { useChatMessages } from './useChatMessages'
// Imported after the vi.mock block so it sees the mocked collaborators.
import { useChatStore, streamAbortRef, type ChatConfig } from '@/lib/chat-store'

function makeConfig(overrides = {}) {
  return {
    model: 'gpt2',
    temperature: 0.8,
    maxTokens: 200,
    currentSoul: null,
    currentAgent: null,
    useLocalEngine: false,
    engineRef: { current: null },
    engineLoadingRef: { current: false },
    initLocalEngine: vi.fn().mockResolvedValue(false),
    showToast: vi.fn(),
    recordFeedback: vi.fn().mockResolvedValue(true),
    fetchStats: vi.fn(),
    fetchAdapterStats: vi.fn(),
    onVisionUpdate: vi.fn(),
    onKnowledgeUpdate: vi.fn(),
    ...overrides,
  }
}

/**
 * Stage 3: the facade's actions ARE the store's — they read their inputs
 * (showToast, recordFeedback, save seam) from the store's ChatConfig, which
 * useChatStoreBridge normally syncs. Tests init it directly here.
 */
function makeStoreConfig(overrides: Partial<ChatConfig> = {}): ChatConfig {
  return {
    personaPrompt: '',
    useContextCore: false,
    model: 'gpt2',
    temperature: 0.8,
    maxTokens: 200,
    currentSoul: null,
    currentAgent: null,
    useLocalEngine: false,
    engineRef: { current: null } as unknown as ChatConfig['engineRef'],
    engineLoadingRef: { current: false },
    initLocalEngine: vi.fn().mockResolvedValue(false),
    customSystemPrompt: '',
    showToast: vi.fn(),
    recordFeedback: vi.fn(async () => true),
    onVisionUpdate: vi.fn(),
    onKnowledgeUpdate: vi.fn(),
    saveSessionToStorage: vi.fn(async () => {}),
    renameSession: vi.fn(async () => {}),
    ...overrides,
  }
}

function initStoreConfig(overrides: Partial<ChatConfig> = {}) {
  useChatStore.setState({ _config: makeStoreConfig(overrides) })
}

describe('useChatMessages', () => {
  const spies: MockInstance[] = []

  beforeEach(() => {
    mockGetErrorInfo.mockReturnValue(null)
    mockStreamChatResponse.mockReset()
    mockGenerateSessionId.mockReturnValue('test-session-id')
    const db = chatDB as any
    spies.push(vi.spyOn(db, 'getKV').mockResolvedValue(undefined))
    spies.push(vi.spyOn(db, 'setKV').mockResolvedValue(undefined))
    spies.push(vi.spyOn(db, 'getDraft').mockResolvedValue(''))
    spies.push(vi.spyOn(db, 'loadSessions').mockResolvedValue([]))
    // Store-backed setInput auto-saves a draft on every write — keep the real
    // docstore API out of jsdom (card 20261116_124020 state rewiring).
    spies.push(vi.spyOn(db, 'saveDraft').mockResolvedValue(undefined))
    spies.push(vi.spyOn(sessionController, 'list').mockResolvedValue([]))
    // loadSession merges via chat-merge → fetchMessages; keep it out of jsdom.
    spies.push(vi.spyOn(sessionController, 'fetchMessages').mockResolvedValue([]))
    // ChatStore is the single state authority now — reset it between tests so
    // one test's messages/input don't leak into the next render's selectors.
    // _config is the stage-3 send seam: actions run against it directly.
    useChatStore.setState({
      _config: makeStoreConfig(),
      messages: [],
      input: '',
      loading: false,
      sessionLoading: false,
      images: [],
      sessionSaved: false,
      currentError: null,
      contextLayers: [],
      toolEvents: [],
      ragVerification: null,
      pendingToolApproval: null,
      selectedMessageIds: new Set(),
      selectionMode: false,
      sessionId: '',
    })
  })

  afterEach(() => {
    spies.forEach((s) => s.mockRestore())
    spies.length = 0
  })

  afterEach(() => {
    mockGetErrorInfo.mockReset()
    mockStreamChatResponse.mockReset()
  })

  it('returns default state', () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    expect(result.current.messages).toEqual([])
    expect(result.current.input).toBe('')
    expect(result.current.loading).toBe(false)
  })

  it('initializes session ID from chatDB', async () => {
    const spy = vi.spyOn(chatDB as any, 'getKV').mockResolvedValueOnce('existing-session')
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      await new Promise((r) => setTimeout(r, 10))
    })
    expect(result.current.sessionIdRef.current).toBe('existing-session')
    spy.mockRestore()
  })

  it('generates new session ID when none exists', async () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      await new Promise((r) => setTimeout(r, 10))
    })
    expect(result.current.sessionIdRef.current).toBe('test-session-id')
    expect(chatDB.setKV).toHaveBeenCalledWith('man_current_conversation', 'test-session-id')
  })

  it('newChat resets state', () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setMessages([{ id: '1', role: 'user', content: 'hi', timestamp: new Date() }])
    })
    act(() => {
      result.current.setInput('hello')
    })
    act(() => {
      result.current.newChat()
    })
    expect(result.current.messages).toEqual([])
    expect(result.current.input).toBe('')
  })

  it('handleCopy shows toast', async () => {
    const showToast = vi.fn()
    initStoreConfig({ showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.handleCopy()
    })
    expect(showToast).toHaveBeenCalledWith('Copied to clipboard')
  })

  it('sendMessage does nothing when no text and no images', async () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(result.current.messages).toEqual([])
  })

  it('sendMessage adds user and assistant messages', async () => {
    const showToast = vi.fn()
    mockStreamChatResponse.mockImplementation(({ onComplete }) => {
      onComplete?.()
    })
    const { result } = renderHook(() => useChatMessages(makeConfig({ showToast })))
    act(() => {
      result.current.setInput('Hello')
    })
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(result.current.messages.length).toBe(2)
    expect(result.current.messages[0].role).toBe('user')
    expect(result.current.messages[0].content).toBe('Hello')
    expect(result.current.messages[1].role).toBe('assistant')
  })

  it('handleSuggestionClick sends suggestion', async () => {
    mockStreamChatResponse.mockImplementation(({ onComplete }) => {
      onComplete?.()
    })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      result.current.handleSuggestionClick('Tell me a joke')
    })
    expect(result.current.messages.length).toBe(2)
    expect(result.current.messages[0].content).toBe('Tell me a joke')
  })

  it('handleRetry resends last user message', async () => {
    mockStreamChatResponse.mockImplementation(({ onComplete }) => {
      onComplete?.()
    })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setMessages([
        { id: '1', role: 'user', content: 'Hi', timestamp: new Date() },
        { id: '2', role: 'assistant', content: 'Hello!', timestamp: new Date() },
      ])
    })
    await act(async () => {
      result.current.handleRetry()
    })
    expect(result.current.messages.length).toBe(4)
    expect(result.current.messages[2].content).toBe('Hi')
  })

  it('handleEditMessage replaces content from that point', async () => {
    mockStreamChatResponse.mockImplementation(({ onComplete }) => {
      onComplete?.()
    })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setMessages([
        { id: '1', role: 'user', content: 'Hi', timestamp: new Date() },
        { id: '2', role: 'assistant', content: 'Hello', timestamp: new Date() },
      ])
    })
    await act(async () => {
      result.current.handleEditMessage('2', 'Edited')
    })
    await new Promise((r) => setTimeout(r, 50))
    expect(result.current.messages.length).toBeLessThan(4)
    expect(result.current.messages[0].content).toBe('Hi')
  })

  it('handleThumbsUp records feedback', async () => {
    const recordFeedback = vi.fn().mockResolvedValue(true)
    const showToast = vi.fn()
    initStoreConfig({ recordFeedback, showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setMessages([
        { id: '1', role: 'user', content: 'Hi', timestamp: new Date() },
        { id: '2', role: 'assistant', content: 'Hello', timestamp: new Date() },
      ])
    })
    await act(async () => {
      result.current.handleThumbsUp('2')
    })
    expect(recordFeedback).toHaveBeenCalledWith(
      expect.objectContaining({
        rating: 'thumbs_up',
        userMessage: 'Hi',
        assistantResponse: 'Hello',
      }),
    )
    expect(showToast).toHaveBeenCalledWith('Thanks for the feedback!', 'success')
  })

  it('handleThumbsDown records feedback', async () => {
    const recordFeedback = vi.fn().mockResolvedValue(true)
    const showToast = vi.fn()
    initStoreConfig({ recordFeedback, showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setMessages([
        { id: '1', role: 'user', content: 'Bad', timestamp: new Date() },
        { id: '2', role: 'assistant', content: 'Sorry', timestamp: new Date() },
      ])
    })
    await act(async () => {
      result.current.handleThumbsDown('2')
    })
    expect(recordFeedback).toHaveBeenCalledWith(
      expect.objectContaining({
        rating: 'thumbs_down',
        userMessage: 'Bad',
        assistantResponse: 'Sorry',
      }),
    )
  })

  it('handleAddImage calls multimodalController', async () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      result.current.handleAddImage('data:image/png;base64,abc')
    })
    expect(result.current.images).toHaveLength(1)
  })

  it('handleRemoveImage removes by id', async () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      result.current.handleAddImage('data:image/png;base64,abc')
    })
    expect(result.current.images).toHaveLength(1)
    act(() => {
      result.current.handleRemoveImage(result.current.images[0].id)
    })
    expect(result.current.images).toEqual([])
  })

  it('handles stream error', async () => {
    mockGetErrorInfo.mockReturnValue({ type: 'error', message: 'Server error' })
    mockStreamChatResponse.mockImplementation(({ onError }) => {
      onError?.(500, 'Server error')
    })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setInput('Hi')
    })
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(result.current.currentError).toBeTruthy()
  })

  it('shows the remembered fact in the memory toast', async () => {
    const showToast = vi.fn()
    mockStreamChatResponse.mockImplementation(({ onMemory }) => {
      onMemory?.({ stored: true, fact: 'The capital of France is Paris.' })
    })
    initStoreConfig({ showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setInput('What is the capital?')
    })
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(showToast).toHaveBeenCalledWith('Remembered: The capital of France is Paris.', 'success')
  })

  it('falls back to generic toast when memory event has no fact', async () => {
    const showToast = vi.fn()
    mockStreamChatResponse.mockImplementation(({ onMemory }) => {
      onMemory?.({ stored: true })
    })
    initStoreConfig({ showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setInput('What is the capital?')
    })
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(showToast).toHaveBeenCalledWith('New fact saved to memory', 'success')
  })

  it('shows the count of additional stored facts in the memory toast', async () => {
    const showToast = vi.fn()
    mockStreamChatResponse.mockImplementation(({ onMemory }) => {
      onMemory?.({
        stored: true,
        fact: 'Paris is the capital.',
        facts: ['Paris is the capital.', 'The Seine flows through it.', 'Louvre is a museum.'],
      })
    })
    initStoreConfig({ showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setInput('Tell me about Paris')
    })
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(showToast).toHaveBeenCalledWith('Remembered: Paris is the capital. +2 more', 'success')
  })

  it('does not toast when memory was skipped', async () => {
    const showToast = vi.fn()
    mockStreamChatResponse.mockImplementation(({ onMemory }) => {
      onMemory?.({ stored: false })
    })
    initStoreConfig({ showToast })
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    act(() => {
      result.current.setInput('What is the capital?')
    })
    await act(async () => {
      await result.current.sendMessage()
    })
    expect(showToast).not.toHaveBeenCalled()
  })

  // ── Stage 3: the facade IS a projection of the store ──────────────────────

  it('facade send/regenerate actions are the store actions (one pipeline)', () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    expect(result.current.sendMessage).toBe(useChatStore.getState().sendMessage)
    expect(result.current.handleRegenerate).toBe(useChatStore.getState().regenerate)
    expect(result.current.handleRegenerateWithOptions).toBe(
      useChatStore.getState().regenerateWithOptions,
    )
    expect(result.current.handleRetry).toBe(useChatStore.getState().handleRetry)
    // The ONE AbortController — stop/Escape/stop-button all hit it.
    expect(result.current.loadingRef).toBe(streamAbortRef)
  })

  it('session list CRUD stays hook-owned (store has no session actions)', () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    const store = useChatStore.getState() as unknown as Record<string, unknown>
    expect(typeof result.current.loadSession).toBe('function')
    expect(typeof result.current.deleteSession).toBe('function')
    expect(typeof result.current.saveSessionToStorage).toBe('function')
    expect(store.loadSession).toBeUndefined()
    expect(store.deleteSession).toBeUndefined()
    expect(store.saveSessionToStorage).toBeUndefined()
  })

  it('sessionIdRef mirrors store state live (newChat/loadSession move the claim)', async () => {
    const { result } = renderHook(() => useChatMessages(makeConfig()))
    await act(async () => {
      await new Promise((r) => setTimeout(r, 10))
    })

    // Store moves the claim → the ref readers see it immediately.
    act(() => {
      useChatStore.setState({ sessionId: 'store-claimed' })
    })
    expect(result.current.sessionIdRef.current).toBe('store-claimed')

    // The ref writer (mount bootstrap) lands in the store.
    act(() => {
      result.current.sessionIdRef.current = 'ref-written'
    })
    expect(useChatStore.getState().sessionId).toBe('ref-written')
  })
})

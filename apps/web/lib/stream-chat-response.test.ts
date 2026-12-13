import { describe, it, expect, vi, beforeEach } from 'vitest'
import { streamChatResponse } from './stream-chat-response'

describe('streamChatResponse', () => {
  const mockParams = {
    messages: [{ role: 'user', content: 'hello' }],
    model: 'gpt2',
    systemPrompt: '',
    maxTokens: 256,
    temperature: 0.8,
    userId: 'test',
    sessionId: 'test-session',
    onToken: vi.fn(),
    onComplete: vi.fn(),
    onError: vi.fn(),
    onKnowledge: vi.fn(),
    onThinking: vi.fn(),
    onToolCall: vi.fn(),
    onMemory: vi.fn(),
    onRagVerification: vi.fn(),
  }

  beforeEach(() => {
    vi.clearAllMocks()
    vi.stubGlobal('fetch', vi.fn())
  })

  function mockSSE(lines: string[]) {
    const encoder = new TextEncoder()
    const stream = new ReadableStream({
      start(controller) {
        for (const line of lines) {
          controller.enqueue(encoder.encode(line + '\n'))
        }
        controller.close()
      },
    })
    vi.mocked(fetch).mockResolvedValue({
      ok: true,
      body: stream,
    } as Response)
  }

  it('dispatches tool_call executing event', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"TOOL","status":"working","data":{"tool":"calculator","args":{"expression":"2+2"},"status":"executing"},"message":"Running tool: calculator"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onToolCall).toHaveBeenCalledWith(
      expect.objectContaining({ tool: 'calculator', status: 'executing' }),
    )
  })

  it('dispatches tool_call success event', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"TOOL","status":"complete","data":{"tool":"calculator","status":"success","output":"4","duration_ms":12.5},"message":"Tool calculator completed"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onToolCall).toHaveBeenCalledWith(
      expect.objectContaining({
        tool: 'calculator',
        status: 'success',
        output: '4',
        duration_ms: 12.5,
      }),
    )
  })

  it('dispatches tool_call error event', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"TOOL","status":"error","data":{"tool":"run_code","status":"error","error":"SyntaxError"},"message":"Tool run_code failed"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onToolCall).toHaveBeenCalledWith(
      expect.objectContaining({ tool: 'run_code', status: 'error', error: 'SyntaxError' }),
    )
  })

  it('handles multiple SSE events including tool calls', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"thinking","data":{},"message":"Thinking..."}',
      'data: {"stream":"chat","phase":"TOOL","status":"working","data":{"tool":"calculator","status":"executing"},"message":"Running"}',
      'data: {"stream":"chat","phase":"TOOL","status":"complete","data":{"tool":"calculator","status":"success","output":"4"},"message":"Done"}',
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":"The"},"message":""}',
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":" answer"},"message":""}',
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{"token":""},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onThinking).toHaveBeenCalled()
    expect(mockParams.onToolCall).toHaveBeenCalledTimes(2)
    expect(mockParams.onToolCall).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({ status: 'executing' }),
    )
    expect(mockParams.onToolCall).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ status: 'success' }),
    )
    expect(mockParams.onToken).toHaveBeenCalledWith('The')
    expect(mockParams.onToken).toHaveBeenCalledWith(' answer')
    expect(mockParams.onComplete).toHaveBeenCalled()
  })

  it('does not dispatch tool_call for non-tool events', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":"hello"},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onToolCall).not.toHaveBeenCalled()
  })

  it('dispatches knowledge event', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"source":"rag","fact_count":3},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onKnowledge).toHaveBeenCalledWith('rag', 3)
  })

  it('calls onComplete on stream finish', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{"token":""},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onComplete).toHaveBeenCalled()
  })

  it('dispatches onMeta with token count and elapsed time before onComplete', async () => {
    const onMeta = vi.fn()
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":"a"},"message":""}',
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":"b"},"message":""}',
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{},"message":""}',
    ])
    const order: string[] = []
    await streamChatResponse({
      ...mockParams,
      onMeta: (meta) => {
        order.push('meta')
        onMeta(meta)
      },
      onComplete: () => {
        order.push('complete')
      },
    })
    expect(onMeta).toHaveBeenCalledWith({ tokens: 2, elapsedMs: expect.any(Number) })
    expect(onMeta.mock.calls[0][0].elapsedMs).toBeGreaterThanOrEqual(0)
    expect(order).toEqual(['meta', 'complete'])
  })

  it('does not call onMeta when it is not provided', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{},"message":""}',
    ])
    await expect(streamChatResponse({ ...mockParams, onMeta: undefined })).resolves.toBeUndefined()
  })

  it('dispatches memory event after complete', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{"token":""},"message":""}',
      'data: {"stream":"chat","phase":"MEMORY","status":"success","data":{"stored":true,"fact":"The capital of France is Paris."},"message":"New fact remembered"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onComplete).toHaveBeenCalledTimes(1)
    expect(mockParams.onMemory).toHaveBeenCalledWith({
      stored: true,
      fact: 'The capital of France is Paris.',
    })
  })

  it('dispatches memory event without fact when payload omits it', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"MEMORY","status":"success","data":{"stored":true},"message":"New fact remembered"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onMemory).toHaveBeenCalledWith({ stored: true, fact: undefined })
  })

  it('dispatches memory skipped event', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"MEMORY","status":"success","data":{"stored":false},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onMemory).toHaveBeenCalledWith({ stored: false, fact: undefined })
  })

  it('dispatches RAG verification event', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"RAG_VERIFICATION","status":"success","data":{"confidence":0.92,"is_verified":true,"hallucination_rate":0.05,"citations":"[1] Source A","grounded_claims":3,"hallucinated_claims":0},"message":"RAG grounding verification complete"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onRagVerification).toHaveBeenCalledWith({
      confidence: 0.92,
      is_verified: true,
      hallucination_rate: 0.05,
      citations: '[1] Source A',
      grounded_claims: 3,
      hallucinated_claims: 0,
    })
  })

  it('dispatches RAG verification with defaults on missing fields', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"RAG_VERIFICATION","status":"success","data":{},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onRagVerification).toHaveBeenCalledWith({
      confidence: 0,
      is_verified: false,
      hallucination_rate: 0,
      citations: '',
      grounded_claims: 0,
      hallucinated_claims: 0,
    })
  })

  it('dispatches all stored facts when the payload carries a facts array', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"MEMORY","status":"success","data":{"stored":true,"fact":"A.","facts":["A.","B.","C."]},"message":"New fact remembered"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onMemory).toHaveBeenCalledWith({
      stored: true,
      fact: 'A.',
      facts: ['A.', 'B.', 'C.'],
    })
  })

  it('drops non-string entries from the facts array', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"MEMORY","status":"success","data":{"stored":true,"fact":"A.","facts":["A.",7,null,"B."]},"message":"New fact remembered"}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onMemory).toHaveBeenCalledWith({
      stored: true,
      fact: 'A.',
      facts: ['A.', 'B.'],
    })
  })

  it('does not call onComplete twice when post-complete events follow', async () => {
    mockSSE([
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{"token":""},"message":""}',
      'data: {"stream":"chat","phase":"MEMORY","status":"success","data":{"stored":true,"fact":"Gradient descent is an optimizer."},"message":"New fact remembered"}',
      'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":"tail"},"message":""}',
    ])
    await streamChatResponse(mockParams)
    expect(mockParams.onComplete).toHaveBeenCalledTimes(1)
    expect(mockParams.onMemory).toHaveBeenCalledTimes(1)
  })

  it('calls onError on non-ok response', async () => {
    vi.mocked(fetch).mockResolvedValue({
      ok: false,
      status: 503,
      statusText: 'Service Unavailable',
      text: () => Promise.resolve('Service unavailable'),
    } as unknown as Response)
    await streamChatResponse(mockParams)
    expect(mockParams.onError).toHaveBeenCalledWith(
      503,
      expect.stringContaining('503'),
      expect.any(Object),
    )
  })

  it('retries on transient 503 before calling onError', async () => {
    const encoder = new TextEncoder()
    const successStream = new ReadableStream({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'data: {"stream":"chat","phase":"STREAMING","status":"working","data":{"token":"Hi"},"message":""}\n',
          ),
        )
        controller.enqueue(
          encoder.encode(
            'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{},"message":""}\n',
          ),
        )
        controller.close()
      },
    })
    const errorResponse = {
      ok: false,
      status: 503,
      statusText: 'Service Unavailable',
    } as unknown as Response
    const successResponse = {
      ok: true,
      body: successStream,
    } as unknown as Response

    vi.mocked(fetch)
      .mockResolvedValueOnce(errorResponse)
      .mockResolvedValueOnce(errorResponse)
      .mockResolvedValue(successResponse)

    await streamChatResponse(mockParams)

    expect(mockParams.onToken).toHaveBeenCalledWith('Hi')
    expect(mockParams.onComplete).toHaveBeenCalled()
    expect(mockParams.onError).not.toHaveBeenCalled()
  }, 40_000)

  it('calls onError after exhausting retries on persistent 503', async () => {
    vi.mocked(fetch).mockResolvedValue({
      ok: false,
      status: 503,
      statusText: 'Service Unavailable',
    } as unknown as Response)

    await streamChatResponse(mockParams)

    expect(mockParams.onError).toHaveBeenCalledTimes(1)
    expect(mockParams.onError).toHaveBeenCalledWith(
      503,
      expect.stringContaining('503'),
      expect.any(Object),
    )
  }, 40_000)

  it('does not retry on non-retryable 400 error', async () => {
    vi.mocked(fetch).mockResolvedValue({
      ok: false,
      status: 400,
      statusText: 'Bad Request',
    } as unknown as Response)

    await streamChatResponse(mockParams)

    expect(mockParams.onError).toHaveBeenCalledTimes(1)
    expect(mockParams.onError).toHaveBeenCalledWith(
      400,
      expect.stringContaining('400'),
      expect.any(Object),
    )
  })

  it('does not retry when signal is aborted', async () => {
    const ac = new AbortController()
    ac.abort()
    vi.mocked(fetch).mockImplementation(() => {
      const err = new DOMException('The operation was aborted.', 'AbortError')
      return Promise.reject(err)
    })

    await streamChatResponse({ ...mockParams, signal: ac.signal })

    expect(mockParams.onError).not.toHaveBeenCalled()
    expect(mockParams.onComplete).not.toHaveBeenCalled()
    expect(fetch).toHaveBeenCalledTimes(1)
  })

  it('dispatches control event for cancelled', async () => {
    const onControl = vi.fn()
    mockSSE([
      'data: {"stream":"chat","phase":"CONTROL","status":"cancelled","data":{"action":"cancel"},"message":"Stream cancelled"}',
    ])
    await streamChatResponse({ ...mockParams, onControl })
    expect(onControl).toHaveBeenCalledWith({
      action: 'cancelled',
      tool: undefined,
      approved: undefined,
      context: undefined,
    })
  })

  it('dispatches control event for tool approval', async () => {
    const onControl = vi.fn()
    mockSSE([
      'data: {"stream":"chat","phase":"CONTROL","status":"approved","data":{"tool":"calculator","approved":true},"message":"Tool approved"}',
    ])
    await streamChatResponse({ ...mockParams, onControl })
    expect(onControl).toHaveBeenCalledWith({
      action: 'approved',
      tool: 'calculator',
      approved: true,
      context: undefined,
    })
  })

  it('dispatches control event for context injection', async () => {
    const onControl = vi.fn()
    mockSSE([
      'data: {"stream":"chat","phase":"CONTROL","status":"context","data":{"context":"extra info"},"message":"Context injected"}',
    ])
    await streamChatResponse({ ...mockParams, onControl })
    expect(onControl).toHaveBeenCalledWith({
      action: 'context',
      tool: undefined,
      approved: undefined,
      context: 'extra info',
    })
  })

  describe('turn-layer body (Phase 2: turn > conversation scope > global)', () => {
    function sentBody(): Record<string, unknown> {
      const init = vi.mocked(fetch).mock.calls[0][1] as { body?: unknown }
      return JSON.parse(String(init.body)) as Record<string, unknown>
    }
    const COMPLETE = [
      'data: {"stream":"chat","phase":"STREAMING","status":"complete","data":{},"message":""}',
    ]

    it('omits temperature/max_new_tokens/use_rag when the caller sets nothing', async () => {
      mockSSE(COMPLETE)
      await streamChatResponse({ ...mockParams, temperature: undefined, maxTokens: undefined })

      const body = sentBody()
      // Absence IS the signal: shipping defaults here would pin the
      // conversation AppScope out of the precedence at the turn seam.
      expect(body).not.toHaveProperty('temperature')
      expect(body).not.toHaveProperty('max_new_tokens')
      expect(body).not.toHaveProperty('use_rag')
      // Routing fields still ride every turn.
      expect(body.session_id).toBe('test-session')
      expect(body.model).toBe('gpt2')
    })

    it('sends an explicit one-off override when the caller provides one', async () => {
      mockSSE(COMPLETE)
      await streamChatResponse(mockParams)

      const body = sentBody()
      expect(body.temperature).toBe(0.8)
      expect(body.max_new_tokens).toBe(256)
    })

    it('carries use_context_core only on the companion turn', async () => {
      mockSSE(COMPLETE)
      await streamChatResponse({ ...mockParams, useContextCore: true })
      expect(sentBody().use_context_core).toBe(true)

      vi.mocked(fetch).mockClear()
      mockSSE(COMPLETE)
      await streamChatResponse(mockParams)
      expect(sentBody()).not.toHaveProperty('use_context_core')
    })
  })
})

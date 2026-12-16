// @vitest-environment jsdom
/**
 * useAgentLoopRun — POST /agents/loop driver for the Agent Loop panel.
 *
 * Pins the wire contract the panel depends on: task body, no stream
 * retries (a retry re-runs the whole task), auto-approve widening only
 * when the operator opts in, and explicit isRunning true→false.
 */
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { apiPost, streamSSE, type SSEEvent } from '@/lib/http-client'
import { useAgentLoopRun } from './useAgentLoopRun'

vi.mock('@/lib/http-client', () => ({
  streamSSE: vi.fn(),
  apiPost: vi.fn(),
}))

function frames(list: SSEEvent[]) {
  return (async function* () {
    for (const f of list) yield f
  })()
}

const plan = (tools: string[] = ['web_search']): SSEEvent => ({
  stream: 'agent-loop',
  phase: 'PLAN',
  status: 'working',
  data: { task: 't', tools, max_iters: 10 },
})

const fin = (text: string): SSEEvent => ({
  stream: 'agent-loop',
  phase: 'FINAL',
  status: 'complete',
  data: { text, iteration: 2, truncated: false },
})

describe('useAgentLoopRun', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('streams a run to completion without auto-approve widening', async () => {
    vi.mocked(streamSSE).mockReturnValue(frames([plan(), fin('done text')]))

    const { result } = renderHook(() => useAgentLoopRun())
    act(() => result.current.setTask('search for cats'))
    await act(async () => {
      await result.current.run()
    })

    expect(streamSSE).toHaveBeenCalledWith('/agents/loop', {
      body: { task: 'search for cats', interactive_approval: true },
      signal: expect.any(AbortSignal),
      maxRetries: 0,
    })
    expect(result.current.isRunning).toBe(false)
    expect(result.current.steps.map((s) => s.title)).toEqual(['Planning started', 'Run complete'])
    expect(result.current.finalText).toBe('done text')
    expect(result.current.error).toBeNull()
  })

  it('sends auto_approve_tools only when the operator opts in', async () => {
    vi.mocked(streamSSE).mockReturnValue(frames([plan(), fin('ok')]))

    const { result } = renderHook(() => useAgentLoopRun())
    act(() => {
      result.current.setTask('run the thing')
      result.current.setAutoApproveCode(true)
    })
    await act(async () => {
      await result.current.run()
    })

    expect(streamSSE).toHaveBeenCalledWith(
      '/agents/loop',
      expect.objectContaining({
        body: {
          task: 'run the thing',
          interactive_approval: true,
          auto_approve_tools: ['web_search', 'run_code'],
        },
      }),
    )
    await waitFor(() => expect(result.current.finalText).toBe('ok'))
  })

  it('surfaces a transport failure as plain language, running cleared', async () => {
    vi.mocked(streamSSE).mockImplementation(async function* () {
      yield plan()
      throw new Error('network down')
    })

    const { result } = renderHook(() => useAgentLoopRun())
    act(() => result.current.setTask('anything'))
    await act(async () => {
      await result.current.run()
    })

    expect(result.current.isRunning).toBe(false)
    expect(result.current.error).toContain('could not finish')
  })

  it('refuses to run with an empty task', async () => {
    const { result } = renderHook(() => useAgentLoopRun())
    await act(async () => {
      await result.current.run()
    })
    expect(streamSSE).not.toHaveBeenCalled()
    expect(result.current.isRunning).toBe(false)
  })

  it('resolveApproval posts the parked decision for the streamed run_id', async () => {
    let release!: () => void
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    const planWithRun: SSEEvent = {
      stream: 'agent-loop',
      phase: 'PLAN',
      status: 'working',
      data: { task: 't', tools: ['run_code'], max_iters: 10, run_id: 'run-42' },
    }
    const approval: SSEEvent = {
      stream: 'agent-loop',
      phase: 'APPROVAL_REQUESTED',
      status: 'working',
      data: { name: 'run_code', args: { code: 'print(1)' }, iteration: 1 },
    }
    vi.mocked(streamSSE).mockImplementation(async function* () {
      yield planWithRun
      yield approval
      await gate
      yield fin('done after approval')
    })
    vi.mocked(apiPost).mockResolvedValue({ resolved: true })

    const { result } = renderHook(() => useAgentLoopRun())
    act(() => result.current.setTask('run it'))
    act(() => {
      void result.current.run()
    })

    await waitFor(() => expect(result.current.pendingApproval?.name).toBe('run_code'))
    expect(result.current.runId).toBe('run-42')

    await act(async () => {
      await result.current.resolveApproval(true)
    })
    expect(apiPost).toHaveBeenCalledWith('/agents/loop/approve', {
      run_id: 'run-42',
      approved: true,
    })

    act(() => release())
    await waitFor(() => expect(result.current.finalText).toBe('done after approval'))
    expect(result.current.pendingApproval).toBeNull()
  })

  it('resolveApproval is a no-op before any run_id is known', async () => {
    const { result } = renderHook(() => useAgentLoopRun())
    await act(async () => {
      await result.current.resolveApproval(true)
    })
    expect(apiPost).not.toHaveBeenCalled()
  })
})

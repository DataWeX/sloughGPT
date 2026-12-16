import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('./auth', () => ({
  useAuthStore: {
    getState: () => ({ token: null as string | null }),
  },
}))

vi.mock('./config', () => ({
  PUBLIC_API_URL: 'http://127.0.0.1:9',
}))

import { setupApiMocks, apiClient } from './__test-helper'
setupApiMocks()

import { agentsController } from './agents-controller'

describe('agentsController.list', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('GETs /agents', async () => {
    apiClient.apiGet.mockResolvedValue([{ id: 'a1', name: 'Agent 1', description: '', instructions: '', tools: [], avatar: '' }])

    const result = await agentsController.list()
    expect(result).toHaveLength(1)
    expect(result[0].id).toBe('a1')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/agents')
  })
})

describe('agentsController.create', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('POSTs to /agents with data', async () => {
    apiClient.apiPost.mockResolvedValue({ id: 'a2', name: 'New Agent', description: 'desc', instructions: '', tools: [], avatar: '' })

    const result = await agentsController.create({ name: 'New Agent', description: 'desc' })
    expect(result.id).toBe('a2')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/agents', { name: 'New Agent', description: 'desc', instructions: undefined, tools: undefined, avatar: undefined })
  })
})

describe('agentsController.update', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('PUTs to /agents/{id}', async () => {
    apiClient.apiPut.mockResolvedValue({ id: 'a1', name: 'Renamed', description: '', instructions: '', tools: [], avatar: '' })

    const result = await agentsController.update('a1', { name: 'Renamed' })
    expect(result.name).toBe('Renamed')
    expect(apiClient.apiPut).toHaveBeenCalledWith('/agents/a1', { name: 'Renamed', description: undefined, instructions: undefined, tools: undefined, avatar: undefined })
  })
})

describe('agentsController.delete', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('DELETEs /agents/{id}', async () => {
    apiClient.apiDelete.mockResolvedValue(undefined)

    await agentsController.delete('a1')
    expect(apiClient.apiDelete).toHaveBeenCalledWith('/agents/a1')
  })
})

describe('agentsController.execute', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('POSTs to /agents/{id}/execute', async () => {
    apiClient.apiPost.mockResolvedValue({ response: 'done', tools_used: [] })

    const result = await agentsController.execute('a1', 'hello')
    expect(result.response).toBe('done')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/agents/a1/execute', { request: 'hello', session_id: '' })
  })
})

describe('agentsController.listRuns', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('GETs /agents/runs', async () => {
    apiClient.apiGet.mockResolvedValue({
      runs: [{ id: 'run_1', goal: 'Research', status: 'completed', tasks: [], completed_count: 1, failed_count: 0, logs: [] }],
      count: 1,
    })

    const result = await agentsController.listRuns(20)
    expect(result.count).toBe(1)
    expect(result.runs[0].id).toBe('run_1')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/agents/runs?limit=20')
  })

  it('GETs run detail', async () => {
    apiClient.apiGet.mockResolvedValue({ id: 'run_1', goal: 'Research', status: 'completed', tasks: [], completed_count: 1, failed_count: 0, logs: ['started'] })

    const result = await agentsController.getRun('run_1')
    expect(result.goal).toBe('Research')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/agents/runs/run_1')
  })
})

describe('agentsController.orchestrate', () => {
  beforeEach(() => { vi.clearAllMocks() })

  function mockFetchSSE(events: string[]) {
    const encoder = new TextEncoder()
    const chunks = events.map(e => encoder.encode(`data: ${e}\n\n`))
    const stream = new ReadableStream({
      async start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(chunk)
        }
        controller.close()
      },
    })
    vi.spyOn(globalThis, 'fetch').mockResolvedValue({
      ok: true,
      body: stream,
      status: 200,
      headers: new Headers(),
    } as Response)
  }

  it('POSTs to /agents/orchestrate with goal and context', async () => {
    mockFetchSSE([
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'PLAN', status: 'success', data: { tasks: [{ id: '1', description: 'research', agent: 'researcher', status: 'pending', result_preview: '', depends_on: [] }], task_count: 1 } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'EXECUTE', status: 'success', data: { task_id: '1', agent: 'researcher', description: 'research', result_preview: 'findings...' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'COMPOSE', status: 'working' }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'COMPLETE', status: 'complete', data: { response: 'final result', tasks: [] } }),
    ])

    const planFn = vi.fn()
    const statusFn = vi.fn()
    const composeFn = vi.fn()
    const completeFn = vi.fn()

    await agentsController.orchestrate('test goal', 'context', {
      onPlan: planFn,
      onTaskStatus: statusFn,
      onCompose: composeFn,
      onComplete: completeFn,
      onError: vi.fn(),
    })

    expect(globalThis.fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:9/agents/orchestrate',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ goal: 'test goal', context: 'context', agent_ids: [] }),
      }),
    )
    expect(planFn).toHaveBeenCalledWith(expect.arrayContaining([expect.objectContaining({ id: '1' })]))
    expect(statusFn).toHaveBeenCalled()
    expect(composeFn).toHaveBeenCalled()
    expect(completeFn).toHaveBeenCalledWith('final result', [])
  })

  it('passes agentIds through to the payload', async () => {
    mockFetchSSE([
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'COMPLETE', status: 'complete', data: { response: 'done', tasks: [] } }),
    ])

    await agentsController.orchestrate('goal', 'ctx', { onComplete: vi.fn(), onError: vi.fn() }, undefined, ['a1', 'a2'])

    expect(globalThis.fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:9/agents/orchestrate',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ goal: 'goal', context: 'ctx', agent_ids: ['a1', 'a2'] }),
      }),
    )
  })

  it('dispatches APPROVAL_REQUESTED and approval_run_id when interactive', async () => {
    mockFetchSSE([
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'PLAN', status: 'working', data: { goal: 'g', run_id: 'store-1', approval_run_id: 'orch-9' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'PLAN', status: 'success', data: { tasks: [{ id: '1', description: 'code', agent: 'coder', status: 'pending', result_preview: '', depends_on: [] }], task_count: 1, approval_run_id: 'orch-9' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'APPROVAL_REQUESTED', status: 'working', data: { name: 'run_code', args: { code: 'print(1)' }, run_id: 'orch-9' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'EXECUTE', status: 'success', data: { task_id: '1', agent: 'coder', description: 'code', result_preview: 'ok' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'COMPLETE', status: 'complete', data: { response: 'done', tasks: [] } }),
    ])

    const runIdFn = vi.fn()
    const approvalFn = vi.fn()

    await agentsController.orchestrate(
      'g',
      '',
      {
        onApprovalRunId: runIdFn,
        onApprovalRequested: approvalFn,
        onComplete: vi.fn(),
        onError: vi.fn(),
      },
      undefined,
      undefined,
      { interactiveApproval: true },
    )

    expect(globalThis.fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:9/agents/orchestrate',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ goal: 'g', context: '', agent_ids: [], interactive_approval: true }),
      }),
    )
    expect(runIdFn).toHaveBeenCalledWith('orch-9')
    expect(approvalFn).toHaveBeenCalledWith({
      name: 'run_code',
      args: { code: 'print(1)' },
      runId: 'orch-9',
    })
  })

  it('calls onError on HTTP error', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue({
      ok: false,
      status: 500,
      statusText: 'Server Error',
    } as Response)

    const errorFn = vi.fn()
    await agentsController.orchestrate('test', '', { onComplete: vi.fn(), onError: errorFn })
    expect(errorFn).toHaveBeenCalledWith('HTTP 500: Server Error')
  })

  it('calls onError on stream error event', async () => {
    mockFetchSSE([
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'ERROR', status: 'error', data: { error: 'LLM failed' } }),
    ])

    const errorFn = vi.fn()
    await agentsController.orchestrate('test', '', { onComplete: vi.fn(), onError: errorFn })
    expect(errorFn).toHaveBeenCalledWith('LLM failed')
  })

  it('treats a per-task EXECUTE failure as non-terminal and reports task vocabulary', async () => {
    mockFetchSSE([
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'EXECUTE', status: 'success', data: { task_id: '1', agent: 'coder', description: 'code', result_preview: 'ok' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'EXECUTE', status: 'error', data: { task_id: '2', agent: 'coder', description: 'run checks', error: 'denied by operator' } }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'COMPOSE', status: 'working' }),
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'COMPLETE', status: 'complete', data: { response: 'done with one failure', tasks: [] } }),
    ])

    const statusFn = vi.fn()
    const completeFn = vi.fn()
    const errorFn = vi.fn()
    await agentsController.orchestrate('test', '', {
      onTaskStatus: statusFn,
      onComplete: completeFn,
      onError: errorFn,
    })

    // Wire success/error surface as task vocabulary; the failed task does
    // not kill the run — COMPLETE still lands, onError never fires.
    expect(statusFn).toHaveBeenCalledWith('1', 'completed', 'coder', 'code', 'ok')
    expect(statusFn).toHaveBeenCalledWith('2', 'failed', 'coder', 'run checks', undefined)
    expect(completeFn).toHaveBeenCalledWith('done with one failure', [])
    expect(errorFn).not.toHaveBeenCalled()
  })

  it('keeps PLAN failures terminal', async () => {
    mockFetchSSE([
      JSON.stringify({ stream: 'agent-orchestrate', phase: 'PLAN', status: 'error', data: { error: 'Could not plan this goal' } }),
    ])

    const completeFn = vi.fn()
    const errorFn = vi.fn()
    await agentsController.orchestrate('test', '', { onComplete: completeFn, onError: errorFn })
    expect(errorFn).toHaveBeenCalledWith('Could not plan this goal')
    expect(completeFn).not.toHaveBeenCalled()
  })
})

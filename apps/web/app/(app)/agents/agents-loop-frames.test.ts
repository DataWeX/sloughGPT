/**
 * agent-loop-frames — frame → timeline reduction for the Agent Loop panel.
 *
 * Pins the summary contract: one-line step titles, abbreviated details,
 * plain-language errors, done/final semantics. The raw frame rides along
 * verbatim for the explicit expand — summaries never replace it.
 */
import { describe, expect, it } from 'vitest'
import type { SSEEvent } from '@/lib/http-client'
import { applyLoopFrame, initialLoopFrameState, plainLoopError } from './agents-loop-frames'

const ev = (
  phase: string,
  data: Record<string, unknown> = {},
  extra: Partial<SSEEvent> = {},
): SSEEvent => ({
  stream: 'agent-loop',
  phase,
  status: 'working',
  data,
  ...extra,
})

describe('applyLoopFrame', () => {
  it('reduces plan → call → result → final into a step timeline', () => {
    let s = initialLoopFrameState
    s = applyLoopFrame(
      s,
      ev('PLAN', { task: 't', tools: ['web_search', 'run_code'], max_iters: 10 }),
    )
    s = applyLoopFrame(
      s,
      ev('TOOL_CALL', { name: 'web_search', args: { query: 'cats' }, iteration: 1 }),
    )
    s = applyLoopFrame(
      s,
      ev('TOOL_RESULT', {
        name: 'web_search',
        output: 'found cats',
        error: null,
        success: true,
        iteration: 1,
      }),
    )
    s = applyLoopFrame(
      s,
      ev(
        'FINAL',
        { text: 'Cats are great.', iteration: 2, truncated: false },
        { status: 'complete' },
      ),
    )

    expect(s.steps.map((x) => x.title)).toEqual([
      'Planning started',
      'Calling web_search',
      'web_search finished',
      'Run complete',
    ])
    expect(s.steps[0].detail).toBe('2 tools available')
    expect(s.steps[1].detail).toContain('query: cats')
    expect(s.steps[2].success).toBe(true)
    expect(s.finalText).toBe('Cats are great.')
    expect(s.truncated).toBe(false)
    expect(s.done).toBe(true)
    expect(s.error).toBeNull()
  })

  it('marks failed tool results and keeps the error text abbreviated', () => {
    const long = 'x'.repeat(500)
    const s = applyLoopFrame(
      initialLoopFrameState,
      ev('TOOL_RESULT', {
        name: 'run_code',
        output: null,
        error: long,
        success: false,
        iteration: 1,
      }),
    )
    expect(s.steps[0].title).toBe('run_code failed')
    expect(s.steps[0].success).toBe(false)
    expect(s.steps[0].detail.length).toBeLessThanOrEqual(200)
    expect(s.steps[0].detail.endsWith('…')).toBe(true)
  })

  it('records truncated finals honestly', () => {
    const s = applyLoopFrame(
      initialLoopFrameState,
      ev('FINAL', { text: 'partial', iteration: 10, truncated: true }),
    )
    expect(s.truncated).toBe(true)
    expect(s.done).toBe(true)
  })

  it('ignores unknown phases without touching state', () => {
    const s = applyLoopFrame(initialLoopFrameState, ev('HEARTBEAT', {}))
    expect(s).toBe(initialLoopFrameState)
  })

  it('keeps the raw frame verbatim on every step', () => {
    const frame = ev('TOOL_CALL', { name: 'web_search', args: { query: 'q' }, iteration: 3 })
    const s = applyLoopFrame(initialLoopFrameState, frame)
    expect(s.steps[0].raw).toBe(frame)
  })

  it('captures run_id from plan and parks approval until its tool_result', () => {
    let s = applyLoopFrame(
      initialLoopFrameState,
      ev('PLAN', { task: 't', tools: [], max_iters: 10, run_id: 'run-9' }),
    )
    expect(s.runId).toBe('run-9')

    s = applyLoopFrame(
      s,
      ev('APPROVAL_REQUESTED', { name: 'run_code', args: { code: 'print(1)' }, iteration: 1 }),
    )
    expect(s.pendingApproval).toEqual({ name: 'run_code', detail: 'code: print(1)' })
    expect(s.steps[s.steps.length - 1].kind).toBe('approval_requested')
    expect(s.steps[s.steps.length - 1].title).toBe('Waiting for approval: run_code')

    s = applyLoopFrame(
      s,
      ev('TOOL_RESULT', {
        name: 'run_code',
        output: 'ok',
        error: null,
        success: true,
        iteration: 1,
      }),
    )
    expect(s.pendingApproval).toBeNull()
  })

  it('clears a parked approval on final and error frames', () => {
    let s = applyLoopFrame(
      initialLoopFrameState,
      ev('APPROVAL_REQUESTED', { name: 'run_code', args: {}, iteration: 1 }),
    )
    s = applyLoopFrame(s, ev('FINAL', { text: 'x', iteration: 2, truncated: false }))
    expect(s.pendingApproval).toBeNull()

    let e = applyLoopFrame(
      initialLoopFrameState,
      ev('APPROVAL_REQUESTED', { name: 'run_code', args: {}, iteration: 1 }),
    )
    e = applyLoopFrame(e, ev('ERROR', { error: 'boom' }))
    expect(e.pendingApproval).toBeNull()
  })
})

describe('plainLoopError', () => {
  it('maps the no-provider code to start-the-server language', () => {
    const msg = plainLoopError(
      ev(
        'ERROR',
        { error: 'No provider registered', code: 'E_MODEL_NOT_READY' },
        { status: 'error' },
      ),
    )
    expect(msg).toBe('No AI model is running yet. Start the AI server, then try again.')
  })

  it('uses the loop error event message (stage payloads)', () => {
    const msg = plainLoopError(
      ev(
        'ERROR',
        { stage: 'decode', message: 'model output was not valid JSON' },
        { status: 'error' },
      ),
    )
    expect(msg).toBe('model output was not valid JSON')
  })

  it('strips the Error: prefix from envelope messages', () => {
    const msg = plainLoopError(
      ev('ERROR', { error: 'boom' }, { status: 'error', message: 'Error: boom' }),
    )
    expect(msg).toBe('boom')
  })

  it('falls back to a plain sentence when nothing is carried', () => {
    expect(plainLoopError(ev('ERROR', {}, { status: 'error' }))).toBe(
      'The agent run stopped unexpectedly. Try again in a moment.',
    )
  })
})

describe('error frames through the reducer', () => {
  it('sets error + done and adds an error step', () => {
    const s = applyLoopFrame(
      initialLoopFrameState,
      ev('ERROR', { error: 'no provider', code: 'E_MODEL_NOT_READY' }, { status: 'error' }),
    )
    expect(s.error).toBe('No AI model is running yet. Start the AI server, then try again.')
    expect(s.done).toBe(true)
    expect(s.steps[0].kind).toBe('error')
  })
})

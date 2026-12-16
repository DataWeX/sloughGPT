/**
 * Agent-loop SSE frames → step timeline (ux/agents "Watch the Factory").
 *
 * Pure reducer for the `/agents/loop` stream (plan → tool_call/tool_result
 * pairs → final, or error). Every frame reduces to one deterministic
 * timeline state — the same discipline as run-state.ts for the orchestrate
 * floor — so the panel and the raw-frame expander can never disagree about
 * what a step was. Summaries are one line by construction (abbreviated
 * details); the full frame stays available verbatim as `raw`.
 */
import type { SSEEvent } from '@/lib/http-client'

export type LoopStepKind =
  'plan' | 'tool_call' | 'approval_requested' | 'tool_result' | 'final' | 'error'

export interface LoopStep {
  id: number
  kind: LoopStepKind
  title: string
  detail: string
  /** tool_result only: whether the tool reported success. */
  success?: boolean
  /** The frame as received — shown only when the operator expands it. */
  raw: SSEEvent
}

/** A parked tool call awaiting the operator's Approve/Deny decision. */
export interface PendingApproval {
  name: string
  detail: string
}

export interface LoopFrameState {
  steps: LoopStep[]
  finalText: string | null
  truncated: boolean
  error: string | null
  done: boolean
  /** Server-issued run id (plan frame) — the approval-resolution handle. */
  runId: string | null
  /** Set between approval_requested and its tool_result; null otherwise. */
  pendingApproval: PendingApproval | null
}

export const initialLoopFrameState: LoopFrameState = {
  steps: [],
  finalText: null,
  truncated: false,
  error: null,
  done: false,
  runId: null,
  pendingApproval: null,
}

function abbrev(text: string, max: number): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat
}

export function summarizeArgs(args: Record<string, unknown> | undefined): string {
  if (!args || Object.keys(args).length === 0) return ''
  return abbrev(
    Object.entries(args)
      .map(([k, v]) => `${k}: ${typeof v === 'string' ? v : (JSON.stringify(v) ?? String(v))}`)
      .join(' · '),
    180,
  )
}

/** Plain-language error for a loop stream failure — never a raw code to the user. */
export function plainLoopError(ev: SSEEvent): string {
  const data = (ev.data ?? {}) as Record<string, unknown>
  const code = typeof data.code === 'string' ? data.code : undefined
  if (code === 'E_MODEL_NOT_READY') {
    return 'No AI model is running yet. Start the AI server, then try again.'
  }
  const raw =
    (typeof data.message === 'string' && data.message) ||
    (typeof data.error === 'string' && data.error) ||
    ev.message ||
    ev.error ||
    ''
  const cleaned = raw.replace(/^Error:\s*/, '').trim()
  if (code === 'E_INVALID_REQUEST') {
    return cleaned || 'That request was invalid. Check the task and try again.'
  }
  return cleaned || 'The agent run stopped unexpectedly. Try again in a moment.'
}

export function applyLoopFrame(state: LoopFrameState, ev: SSEEvent): LoopFrameState {
  const data = (ev.data ?? {}) as Record<string, unknown>
  const id = state.steps.length
  const step = (kind: LoopStepKind, title: string, detail = '', success?: boolean): LoopStep => ({
    id,
    kind,
    title,
    detail,
    success,
    raw: ev,
  })

  switch (ev.phase) {
    case 'PLAN': {
      const tools = Array.isArray(data.tools) ? data.tools : []
      return {
        ...state,
        runId: typeof data.run_id === 'string' && data.run_id ? data.run_id : state.runId,
        steps: [
          ...state.steps,
          step('plan', 'Planning started', tools.length ? `${tools.length} tools available` : ''),
        ],
      }
    }
    case 'APPROVAL_REQUESTED': {
      const name = typeof data.name === 'string' && data.name ? data.name : 'a tool'
      const args = (data.args ?? {}) as Record<string, unknown>
      const detail = summarizeArgs(args)
      return {
        ...state,
        pendingApproval: { name, detail },
        steps: [
          ...state.steps,
          step('approval_requested', `Waiting for approval: ${name}`, detail),
        ],
      }
    }
    case 'TOOL_CALL': {
      const name = typeof data.name === 'string' && data.name ? data.name : 'a tool'
      const args = (data.args ?? {}) as Record<string, unknown>
      return {
        ...state,
        steps: [...state.steps, step('tool_call', `Calling ${name}`, summarizeArgs(args))],
      }
    }
    case 'TOOL_RESULT': {
      const name = typeof data.name === 'string' && data.name ? data.name : 'Tool'
      const success = data.success === true
      const body = typeof data.error === 'string' && data.error ? data.error : data.output
      const detail = abbrev(body == null ? '' : String(body), 200)
      return {
        ...state,
        pendingApproval: null,
        steps: [
          ...state.steps,
          step('tool_result', success ? `${name} finished` : `${name} failed`, detail, success),
        ],
      }
    }
    case 'FINAL':
      return {
        ...state,
        pendingApproval: null,
        steps: [...state.steps, step('final', 'Run complete')],
        finalText: typeof data.text === 'string' ? data.text : '',
        truncated: data.truncated === true,
        done: true,
      }
    case 'ERROR': {
      const error = plainLoopError(ev)
      return {
        ...state,
        pendingApproval: null,
        steps: [...state.steps, step('error', 'Something went wrong', error)],
        error,
        done: true,
      }
    }
    default:
      return state
  }
}

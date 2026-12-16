/**
 * Agents Controller — axios-based API for agent management.
 */

import { apiGet, apiPost, apiPut, apiDelete, streamSSE } from './http-client'

export interface Agent {
  id: string
  name: string
  description: string
  instructions: string
  tools: string[]
  avatar: string
  /**
   * Speaker preset this agent speaks with. Phase 1 is passthrough only — the
   * TTS engine records it and ignores it (no speaker axis in the distilled
   * checkpoint), so output is identical whether or not it is set. Phase 2
   * turns it into a trained speaker embedding. `''` = engine default.
   */
  voice?: string
}

export interface OrchestrateTask {
  id: string
  description: string
  agent: string
  status: string
  result_preview: string
  depends_on: string[]
}

export interface AgentRun {
  id: string
  goal: string
  context: string
  status: 'running' | 'completed' | 'failed'
  started_at: string | null
  finished_at: string | null
  tasks: OrchestrateTask[]
  completed_count: number
  failed_count: number
  response: string
  error: string
  logs: string[]
}

export interface OrchestrateOptions {
  /** Park non-auto approval decisions for the client (APPROVAL_REQUESTED frames). */
  interactiveApproval?: boolean
  /** Approval-requiring tools to auto-approve server-side for this run. */
  autoApproveTools?: string[]
}

export interface OrchestrateCallbacks {
  onPlan?: (tasks: OrchestrateTask[]) => void
  /** Approval correlation id from plan frames — the resolve handle. */
  onApprovalRunId?: (runId: string) => void
  /** A tool call is parked awaiting the operator's Approve/Deny decision. */
  onApprovalRequested?: (info: {
    name: string
    args: Record<string, unknown>
    runId: string | null
  }) => void
  /** Status is task vocabulary (`completed` | `failed` | `working`), translated from the wire's `success` | `error` | `working`. */
  onTaskStatus?: (
    taskId: string,
    status: string,
    agent: string,
    description: string,
    resultPreview?: string,
  ) => void
  onTaskComplete?: (taskId: string, result: string) => void
  onLevelChange?: (level: number, totalLevels: number, taskIds: string[]) => void
  onCompose?: () => void
  onComplete: (response: string, tasks: OrchestrateTask[]) => void
  onError: (error: string) => void
}

export const agentsController = {
  async list(): Promise<Agent[]> {
    return apiGet<Agent[]>('/agents')
  },

  async create(data: {
    name: string
    description?: string
    instructions?: string
    tools?: string[]
    avatar?: string
    voice?: string
  }): Promise<Agent> {
    return apiPost<Agent>('/agents', data)
  },

  async update(
    id: string,
    data: {
      name?: string
      description?: string
      instructions?: string
      tools?: string[]
      avatar?: string
      voice?: string
    },
  ): Promise<Agent> {
    return apiPut<Agent>(`/agents/${encodeURIComponent(id)}`, data)
  },

  async delete(id: string): Promise<void> {
    await apiDelete(`/agents/${encodeURIComponent(id)}`)
  },

  async execute(
    id: string,
    request: string,
    sessionId?: string,
  ): Promise<{ response: string; tools_used: Array<{ tool: string; result: unknown }> }> {
    return apiPost<{ response: string; tools_used: Array<{ tool: string; result: unknown }> }>(
      `/agents/${encodeURIComponent(id)}/execute`,
      { request, session_id: sessionId || '' },
    )
  },

  async listRuns(limit = 20): Promise<{ runs: AgentRun[]; count: number }> {
    return apiGet<{ runs: AgentRun[]; count: number }>(`/agents/runs?limit=${limit}`)
  },

  async getRun(runId: string): Promise<AgentRun> {
    return apiGet<AgentRun>(`/agents/runs/${encodeURIComponent(runId)}`)
  },

  async orchestrate(
    goal: string,
    context: string,
    callbacks: OrchestrateCallbacks,
    signal?: AbortSignal,
    agentIds?: string[],
    options?: OrchestrateOptions,
  ): Promise<void> {
    try {
      const body: Record<string, unknown> = { goal, context, agent_ids: agentIds ?? [] }
      if (options?.interactiveApproval) body.interactive_approval = true
      if (options?.autoApproveTools) body.auto_approve_tools = options.autoApproveTools
      for await (const event of streamSSE('/agents/orchestrate', {
        body,
        signal,
      })) {
        const phase = event.phase
        const d = event.data ?? {}

        // Terminal only for run-level failures. A per-task EXECUTE failure
        // (status=error carries a task_id) is not terminal: the server
        // continues the remaining levels and still emits COMPOSE/COMPLETE
        // (the reducer maps it to a failed station). PLAN errors stay
        // terminal — the server returns after emitting one.
        const isTaskFailure =
          event.status === 'error' && phase === 'EXECUTE' && typeof d.task_id === 'string'
        if (event.status === 'error' && !isTaskFailure) {
          callbacks.onError(
            event.message || (event.data?.error as string) || 'Could not orchestration',
          )
          return
        }

        if (phase === 'APPROVAL_REQUESTED') {
          callbacks.onApprovalRequested?.({
            name: typeof d.name === 'string' && d.name ? d.name : 'a tool',
            args: (d.args as Record<string, unknown> | undefined) ?? {},
            runId: typeof d.run_id === 'string' ? d.run_id : null,
          })
          continue
        }

        if (phase === 'PLAN') {
          if (typeof d.approval_run_id === 'string' && d.approval_run_id) {
            callbacks.onApprovalRunId?.(d.approval_run_id)
          }
        }

        if (phase === 'PLAN' && event.status === 'success') {
          callbacks.onPlan?.((d.tasks as OrchestrateTask[]) ?? [])
          continue
        }

        if (phase === 'EXECUTE' && event.status === 'working') {
          if (d.level !== undefined) {
            callbacks.onLevelChange?.(
              d.level as number,
              (d.levels as number) ?? 1,
              (d.tasks as string[]) ?? [],
            )
          }
          continue
        }

        if (phase === 'EXECUTE') {
          const taskId = d.task_id as string | undefined
          if (taskId) {
            // Wire → task vocabulary (see OrchestrateCallbacks): consumers
            // switch on completed/failed, never on success/error.
            const taskStatus =
              event.status === 'success'
                ? 'completed'
                : event.status === 'error'
                  ? 'failed'
                  : (event.status ?? 'unknown')
            callbacks.onTaskStatus?.(
              taskId,
              taskStatus,
              (d.agent as string) ?? '',
              (d.description as string) ?? '',
              d.result_preview as string | undefined,
            )
          }
          continue
        }

        if (phase === 'COMPOSE' && event.status === 'working') {
          callbacks.onCompose?.()
          continue
        }

        if (event.status === 'complete') {
          callbacks.onComplete((d.response as string) ?? '', (d.tasks as OrchestrateTask[]) ?? [])
          return
        }
      }
      callbacks.onError('Stream ended unexpectedly')
    } catch (err) {
      callbacks.onError(err instanceof Error ? err.message : 'Connection error')
    }
  },
}

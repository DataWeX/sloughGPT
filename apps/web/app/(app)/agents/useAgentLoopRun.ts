'use client'

/**
 * One agent-loop run over POST /agents/loop — task in, step timeline out.
 *
 * State is split the way the page already splits it: this hook owns IO +
 * running state, agents-loop-frames owns the frame→timeline reduction,
 * the card owns render. `isRunning` is an explicit boolean (apps/web
 * loading rule) — never inferred from an empty/full step list.
 *
 * No retries: streamSSE would otherwise re-POST and re-run the whole task
 * after a dropped connection. Approval is interactive: the server parks
 * non-auto tools (approval_requested frame) and `resolveApproval` settles
 * them via POST /agents/loop/approve while the stream stays open. The
 * auto-approve checkbox widens the server-side auto set per run — off by
 * default, so web_search auto-allows and run_code asks first.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { apiPost, streamSSE } from '@/lib/http-client'
import { applyLoopFrame, initialLoopFrameState } from './agents-loop-frames'

export function useAgentLoopRun() {
  const [task, setTask] = useState('')
  const [autoApproveCode, setAutoApproveCode] = useState(false)
  const [isRunning, setIsRunning] = useState(false)
  const [resolvingApproval, setResolvingApproval] = useState(false)
  const [state, setState] = useState(initialLoopFrameState)
  const abortRef = useRef<AbortController | null>(null)
  const runIdRef = useRef<string | null>(null)
  const resolvingRef = useRef(false)

  // A panel unmount mid-run must not leave a stream writing to dead state.
  useEffect(() => () => abortRef.current?.abort(), [])

  const stop = useCallback(() => abortRef.current?.abort(), [])

  const clear = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    runIdRef.current = null
    resolvingRef.current = false
    setResolvingApproval(false)
    setIsRunning(false)
    setState(initialLoopFrameState)
  }, [])

  const resolveApproval = useCallback(async (approved: boolean) => {
    const runId = runIdRef.current
    if (!runId || resolvingRef.current) return
    resolvingRef.current = true
    setResolvingApproval(true)
    try {
      await apiPost('/agents/loop/approve', { run_id: runId, approved })
    } catch {
      // The decision stays pending server-side (fail-closed timeout will
      // deny it); clearing the resolving flag re-enables the buttons.
    } finally {
      resolvingRef.current = false
      setResolvingApproval(false)
    }
  }, [])

  const run = useCallback(async () => {
    const trimmed = task.trim()
    if (!trimmed || isRunning) return
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    runIdRef.current = null
    setIsRunning(true)
    setState(initialLoopFrameState)
    try {
      const body: Record<string, unknown> = { task: trimmed, interactive_approval: true }
      if (autoApproveCode) body.auto_approve_tools = ['web_search', 'run_code']
      for await (const ev of streamSSE('/agents/loop', {
        body,
        signal: controller.signal,
        maxRetries: 0,
      })) {
        if (ev.phase === 'PLAN') {
          const rid = (ev.data as Record<string, unknown> | undefined)?.run_id
          if (typeof rid === 'string' && rid) runIdRef.current = rid
        }
        setState((s) => applyLoopFrame(s, ev))
      }
    } catch {
      if (!controller.signal.aborted) {
        setState((s) =>
          s.done
            ? s
            : {
                ...s,
                done: true,
                pendingApproval: null,
                error:
                  'The agent run could not finish. Check that the AI server is running, then try again.',
              },
        )
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null
      setIsRunning(false)
    }
  }, [task, autoApproveCode, isRunning])

  return {
    task,
    setTask,
    autoApproveCode,
    setAutoApproveCode,
    isRunning,
    steps: state.steps,
    finalText: state.finalText,
    truncated: state.truncated,
    error: state.error,
    done: state.done,
    runId: state.runId,
    pendingApproval: state.pendingApproval,
    resolvingApproval,
    resolveApproval,
    run,
    stop,
    clear,
  }
}

'use client'

/**
 * Agent Loop panel — one agent, one task, its steps as they happen.
 *
 * Timeline by default (summaries, one line each); the raw SSE frame for a
 * step is one explicit expand away, collapsed — operators debugging a run
 * get full fidelity without the floor turning into a log dump. Composed
 * onto the existing /agents workbench (ux/agents), no new route.
 */
import { memo, useState } from 'react'
import {
  Button,
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  Input,
  StatusDot,
  type StatusDotTone,
} from '@sloughgpt/strui'
import { SectionErrorBoundary } from '@/components/SectionErrorBoundary'
import { SectionLabel } from '@/components/composed/SectionLabel'
import { StatusBanner } from '@/components/composed/StatusBanner'
import { AgentsApprovalBanner } from './agents-approval-banner'
import { useAgentLoopRun } from './useAgentLoopRun'
import type { LoopStep } from './agents-loop-frames'

function stepTone(step: LoopStep): StatusDotTone {
  if (step.kind === 'error') return 'destructive'
  if (step.kind === 'tool_result') return step.success ? 'success' : 'destructive'
  if (step.kind === 'final') return 'success'
  return 'warning'
}

function stepPulses(step: LoopStep): boolean {
  return step.kind === 'plan' || step.kind === 'tool_call' || step.kind === 'approval_requested'
}

// Memoized: the reducer preserves step object identity ([...steps, next]),
// so an arriving frame re-renders only the new row — not every prior row.
// The raw frame is stringified ONLY when expanded (and unmounted on close):
// previously every row paid JSON.stringify(step.raw) on every render even
// while collapsed, which is O(n²) bytes over a run.
const StepRow = memo(function StepRow({ step }: { step: LoopStep }) {
  const [rawOpen, setRawOpen] = useState(false)
  return (
    <div className="rounded-lg border border-border/40 px-3 py-2.5">
      <div className="flex items-center gap-2.5">
        <StatusDot tone={stepTone(step)} pulse={stepPulses(step)} />
        <span className="text-sm font-semibold">{step.title}</span>
      </div>
      {step.detail && (
        <p className="mt-1 break-words pl-5 text-xs leading-relaxed text-muted-foreground">
          {step.detail}
        </p>
      )}
      <details className="mt-1" onToggle={(e) => setRawOpen(e.currentTarget.open)}>
        <summary className="cursor-pointer text-xs text-muted-foreground">Raw frame</summary>
        {rawOpen && (
          <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-all rounded bg-muted/50 p-2 text-xs leading-snug">
            {JSON.stringify(step.raw, null, 2)}
          </pre>
        )}
      </details>
    </div>
  )
})

export function AgentLoopCard() {
  const loop = useAgentLoopRun()
  const {
    task,
    setTask,
    autoApproveCode,
    setAutoApproveCode,
    isRunning,
    steps,
    finalText,
    truncated,
    error,
    pendingApproval,
    resolvingApproval,
    resolveApproval,
    run,
    stop,
    clear,
  } = loop
  const hasRun = steps.length > 0 || !!error || finalText !== null

  return (
    <SectionErrorBoundary sectionName="Agent loop panel">
      <Card>
        <CardHeader className="px-4 pb-2 pt-4">
          <CardTitle className="text-sm font-semibold">Agent Loop</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4 px-4 pb-4">
          <p className="text-sm leading-relaxed text-muted-foreground">
            Give one agent a task and watch its steps. Searches run automatically; before anything
            else runs, the agent pauses and asks — Approve or Deny below.
          </p>
          <Input
            id="agent-loop-task"
            className="h-9 text-sm"
            placeholder="Task — e.g. find the latest Python release notes"
            value={task}
            onChange={(e: React.ChangeEvent<HTMLInputElement>) => setTask(e.target.value)}
            onKeyDown={(e: React.KeyboardEvent<HTMLInputElement>) => {
              if (e.key === 'Enter' && !e.shiftKey && task.trim() && !isRunning) {
                e.preventDefault()
                void run()
              }
            }}
          />
          <label className="flex items-center gap-2 text-sm text-muted-foreground">
            <input
              type="checkbox"
              checked={autoApproveCode}
              onChange={(e) => setAutoApproveCode(e.target.checked)}
              className="h-4 w-4"
            />
            Auto-approve code execution for this run
          </label>
          <div className="flex gap-2">
            <Button
              onClick={() => void run()}
              disabled={isRunning || !task.trim()}
              className="h-8 text-xs font-semibold"
            >
              {isRunning ? 'Running...' : 'Run agent'}
            </Button>
            {isRunning && (
              <Button onClick={stop} variant="outline" className="h-8 text-xs font-semibold">
                Stop
              </Button>
            )}
            {!isRunning && hasRun && (
              <Button variant="ghost" onClick={clear} className="h-8 text-xs">
                Clear
              </Button>
            )}
          </div>

          {isRunning && <StatusDot tone="warning" pulse showLabel label="Running agent" />}

          {pendingApproval && (
            <AgentsApprovalBanner
              pending={pendingApproval}
              resolving={resolvingApproval}
              onResolve={(approved) => void resolveApproval(approved)}
              actor="The agent"
            />
          )}

          {steps.length > 0 && (
            <div className="space-y-1.5">
              <SectionLabel>Steps ({steps.length})</SectionLabel>
              {steps.map((s) => (
                <StepRow key={s.id} step={s} />
              ))}
            </div>
          )}

          {finalText !== null && (
            <div className="rounded-lg border border-border/40 bg-muted/30 p-4">
              <SectionLabel>Result</SectionLabel>
              <p className="whitespace-pre-wrap text-sm leading-relaxed">{finalText}</p>
              {truncated && (
                <p className="mt-1.5 text-xs text-muted-foreground">
                  Stopped at the step limit — this answer may be incomplete.
                </p>
              )}
            </div>
          )}

          {error && <StatusBanner variant="error" message={error} dismissible={false} />}
        </CardContent>
      </Card>
    </SectionErrorBoundary>
  )
}

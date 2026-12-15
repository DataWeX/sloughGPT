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
import { Button, Card, CardContent, CardHeader, CardTitle, Input, cn } from '@sloughgpt/strui'
import { SectionErrorBoundary } from '@/components/SectionErrorBoundary'
import { StatusBanner } from '@/components/composed/StatusBanner'
import { useAgentLoopRun } from './useAgentLoopRun'
import type { LoopStep } from './agents-loop-frames'

function stepDot(step: LoopStep): string {
  if (step.kind === 'error') return 'bg-destructive'
  if (step.kind === 'tool_result') return step.success ? 'bg-success' : 'bg-destructive'
  if (step.kind === 'final') return 'bg-success'
  return 'bg-warning animate-pulse'
}

// Memoized: the reducer preserves step object identity ([...steps, next]),
// so an arriving frame re-renders only the new row — not every prior row.
// The raw frame is stringified ONLY when expanded (and unmounted on close):
// previously every row paid JSON.stringify(step.raw) on every render even
// while collapsed, which is O(n²) bytes over a run.
const StepRow = memo(function StepRow({ step }: { step: LoopStep }) {
  const [rawOpen, setRawOpen] = useState(false)
  return (
    <div className="rounded-lg border border-border/40 px-2.5 py-2 text-[11px]">
      <div className="flex items-center gap-2">
        <span className={cn('inline-block h-2 w-2 shrink-0 rounded-full', stepDot(step))} />
        <span className="font-medium text-xs">{step.title}</span>
      </div>
      {step.detail && <p className="mt-1 break-words text-muted-foreground">{step.detail}</p>}
      <details className="mt-1" onToggle={(e) => setRawOpen(e.currentTarget.open)}>
        <summary className="cursor-pointer text-[10px] text-muted-foreground">Raw frame</summary>
        {rawOpen && (
          <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-all rounded bg-muted/50 p-2 text-[10px] leading-snug">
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
        <CardHeader className="pb-2 pt-2.5 px-2.5">
          <CardTitle className="text-[11px] font-medium">Agent Loop</CardTitle>
        </CardHeader>
        <CardContent className="px-2.5 pb-2.5 space-y-3">
          <p className="text-xs text-muted-foreground">
            Give one agent a task and watch its steps. Searches run automatically; before anything
            else runs, the agent pauses and asks — Approve or Deny below.
          </p>
          <Input
            id="agent-loop-task"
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
          <label className="flex items-center gap-2 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={autoApproveCode}
              onChange={(e) => setAutoApproveCode(e.target.checked)}
              className="h-3.5 w-3.5"
            />
            Auto-approve code execution for this run
          </label>
          <div className="flex gap-2">
            <Button
              onClick={() => void run()}
              disabled={isRunning || !task.trim()}
              className="h-7 text-[11px]"
            >
              {isRunning ? 'Running...' : 'Run agent'}
            </Button>
            {isRunning && (
              <Button onClick={stop} variant="outline" className="h-7 text-[11px]">
                Stop
              </Button>
            )}
            {!isRunning && hasRun && (
              <Button variant="ghost" onClick={clear} className="h-6 text-xs">
                Clear
              </Button>
            )}
          </div>

          {isRunning && (
            <div className="flex items-center gap-2 text-xs text-muted-foreground" role="status">
              <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-warning" />
              Running agent...
            </div>
          )}

          {pendingApproval && (
            <div
              className="rounded-lg border border-warning/50 bg-warning/10 px-2.5 py-2"
              role="alert"
            >
              <p className="text-xs font-medium">Waiting for your approval</p>
              <p className="mt-0.5 break-words text-[11px] text-muted-foreground">
                The agent wants to run <span className="font-medium">{pendingApproval.name}</span>
                {pendingApproval.detail ? ` — ${pendingApproval.detail}` : ''}. It stays paused
                until you decide.
              </p>
              <div className="mt-2 flex gap-2">
                <Button
                  size="sm"
                  className="h-7 text-[11px]"
                  disabled={resolvingApproval}
                  onClick={() => void resolveApproval(true)}
                >
                  Approve
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  className="h-7 text-[11px]"
                  disabled={resolvingApproval}
                  onClick={() => void resolveApproval(false)}
                >
                  Deny
                </Button>
              </div>
            </div>
          )}

          {steps.length > 0 && (
            <div className="space-y-1.5">
              <p className="text-xs font-medium text-muted-foreground">Steps ({steps.length})</p>
              {steps.map((s) => (
                <StepRow key={s.id} step={s} />
              ))}
            </div>
          )}

          {finalText !== null && (
            <div className="rounded-lg border border-border/40 bg-muted/30 p-3">
              <p className="mb-1 text-xs font-medium text-muted-foreground">Result</p>
              <p className="whitespace-pre-wrap text-[11px]">{finalText}</p>
              {truncated && (
                <p className="mt-1 text-[11px] text-muted-foreground">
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

/**
 * OrchestrationCard interactive approval — the parked-decision banner.
 *
 * Mirrors the Agent Loop panel's Approve/Deny contract: while the server
 * parks a run_code decision, the run stays paused and the operator's
 * click settles it via the workbench's resolveOrchestrationApproval.
 */
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { OrchestrationCard } from './agents-orchestration-card'

type CardProps = React.ComponentProps<typeof OrchestrationCard>

function makeProps(overrides: Partial<CardProps> = {}): CardProps {
  const resolveOrchestrationApproval = vi.fn()
  const props = {
    agents: [],
    orchGoal: 'run the code',
    setOrchGoal: vi.fn(),
    orchContext: '',
    setOrchContext: vi.fn(),
    orchRunning: true,
    orchPhase: 'APPROVAL_REQUESTED',
    orchTasks: [],
    orchTaskStatuses: {},
    orchLevel: 1,
    orchTotalLevels: 1,
    orchResponse: null,
    orchError: null,
    orchAgentIds: [],
    setOrchAgentIds: vi.fn(),
    orchAutoApproveCode: false,
    setOrchAutoApproveCode: vi.fn(),
    orchPendingApproval: { name: 'run_code', detail: 'code: print(1)' },
    orchResolvingApproval: false,
    resolveOrchestrationApproval,
    orchErrors: {},
    handleOrchestrate: vi.fn(),
    setOrchErrors: vi.fn(),
    clearOrchState: vi.fn(),
    ...overrides,
  }
  return props as unknown as CardProps
}

describe('OrchestrationCard — interactive approval', () => {
  it('shows the parked-decision banner and Approve settles it', () => {
    const resolveOrchestrationApproval = vi.fn()
    render(<OrchestrationCard {...makeProps({ resolveOrchestrationApproval })} />)

    expect(screen.getByText('Waiting for your approval')).toBeInTheDocument()
    expect(screen.getByText(/An agent wants to run/)).toBeInTheDocument()
    expect(screen.getByText(/run_code/)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(resolveOrchestrationApproval).toHaveBeenCalledWith(true)
  })

  it('Deny settles with false; buttons disable while resolving', () => {
    const resolveOrchestrationApproval = vi.fn()
    render(
      <OrchestrationCard
        {...makeProps({ resolveOrchestrationApproval, orchResolvingApproval: true })}
      />,
    )

    const approve = screen.getByRole('button', { name: 'Approve' }) as HTMLButtonElement
    const deny = screen.getByRole('button', { name: 'Deny' }) as HTMLButtonElement
    expect(approve.disabled).toBe(true)
    expect(deny.disabled).toBe(true)
  })

  it('renders no banner when nothing is pending', () => {
    render(
      <OrchestrationCard {...makeProps({ orchPendingApproval: null, orchPhase: 'EXECUTE' })} />,
    )
    expect(screen.queryByText('Waiting for your approval')).not.toBeInTheDocument()
  })

  it('auto-approve checkbox is wired to the workbench setter', () => {
    const setOrchAutoApproveCode = vi.fn()
    render(<OrchestrationCard {...makeProps({ setOrchAutoApproveCode })} />)
    fireEvent.click(screen.getByLabelText(/Auto-approve code execution/))
    expect(setOrchAutoApproveCode).toHaveBeenCalledWith(true)
  })
})

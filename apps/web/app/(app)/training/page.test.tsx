/** @jsx React.createElement */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, cleanup, waitFor, fireEvent } from '@testing-library/react'
import React from 'react'
import { act } from 'react'

vi.mock('@sloughgpt/strui', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@sloughgpt/strui')>()
  const passthrough = ({ children }: any) => <div>{children}</div>
  return {
    ...actual,
    cn: (...a: any[]) => a.join(' '),
    Button: ({ children, onClick, disabled, className }: any) => (
      <button onClick={onClick} disabled={disabled} className={className}>
        {children}
      </button>
    ),
    Card: passthrough,
    CardContent: passthrough,
    CardHeader: passthrough,
    CardTitle: ({ children }: any) => <div>{children}</div>,
    CardDescription: ({ children }: any) => <p>{children}</p>,
    Label: ({ children }: any) => <label>{children}</label>,
    Input: ({ value, onChange, placeholder, type }: any) => (
      <input value={value} onChange={onChange} placeholder={placeholder} type={type} />
    ),
    Progress: () => <div role="progressbar" />,
    Badge: ({ children, className }: any) => <span className={className}>{children}</span>,
    Textarea: ({ value, onChange, placeholder }: any) => (
      <textarea value={value} onChange={onChange} placeholder={placeholder} />
    ),
    Skeleton: () => <div data-testid="skeleton" />,
    ToggleGroup: ({ children }: any) => <div>{children}</div>,
    ToggleGroupItem: ({ children, onClick, value }: any) => (
      <button type="button" value={value} onClick={onClick}>
        {children}
      </button>
    ),
    Select: ({ value, onValueChange, disabled, children }: any) => (
      <select value={value} disabled={disabled} onChange={(e) => onValueChange?.(e.target.value)}>
        {children}
      </select>
    ),
    SelectTrigger: ({ children }: any) => <div>{children}</div>,
    SelectValue: () => null,
    SelectContent: ({ children }: any) => <div>{children}</div>,
    SelectItem: ({ value, children }: any) => <option value={value}>{children}</option>,
    Dialog: ({ children }: any) => <div data-testid="dialog">{children}</div>,
    DialogContent: ({ children }: any) => <div data-testid="dialog-content">{children}</div>,
    DialogHeader: ({ children }: any) => <div>{children}</div>,
    DialogFooter: ({ children }: any) => <div>{children}</div>,
    DialogTitle: ({ children }: any) => <div>{children}</div>,
    DialogDescription: ({ children }: any) => <p>{children}</p>,
    Spinner: () => <span data-testid="spinner" />,
    IconCheck: () => <span data-testid="icon-check" />,
    IconTrash: () => <span data-testid="icon-trash" />,
    IconRefresh: () => <span data-testid="icon-refresh" />,
    StatCard: ({ label, value }: any) => (
      <div data-testid={`stat-${label}`}>
        <span>{label}</span>
        <span>{String(value)}</span>
      </div>
    ),
    KpiGrid: ({ children }: any) => <div>{children}</div>,
    StatusDot: ({ tone, label }: any) => <span data-testid={`status-dot-${tone}`}>{label}</span>,
    SectionHeader: ({ title, description }: any) => (
      <div>
        <h2>{title}</h2>
        {description ? <p>{description}</p> : null}
      </div>
    ),
    FoldSection: ({ heading, children }: any) => (
      <details open>
        <summary>{heading}</summary>
        <div>{children}</div>
      </details>
    ),
    ActionCard: ({ title, children }: any) => (
      <div data-testid="action-card">
        <h3>{title}</h3>
        {children}
      </div>
    ),
    AlertDialog: ({ children }: any) => <div data-testid="alert-dialog">{children}</div>,
    AlertDialogAction: ({ children, onClick }: any) => (
      <button onClick={onClick}>{children}</button>
    ),
    AlertDialogCancel: ({ children }: any) => <button>{children}</button>,
    AlertDialogContent: ({ children }: any) => <div>{children}</div>,
    AlertDialogDescription: ({ children }: any) => <p>{children}</p>,
    AlertDialogFooter: ({ children }: any) => <div>{children}</div>,
    AlertDialogHeader: ({ children }: any) => <div>{children}</div>,
    AlertDialogTitle: ({ children }: any) => <div>{children}</div>,
    DropdownMenu: ({ children }: any) => <div>{children}</div>,
    DropdownMenuTrigger: ({ children }: any) => <>{children}</>,
    DropdownMenuContent: ({ children }: any) => <div>{children}</div>,
    DropdownMenuItem: ({ children, onClick }: any) => <button onClick={onClick}>{children}</button>,
    Tooltip: ({ children }: any) => <>{children}</>,
    TooltipTrigger: ({ children, asChild }: any) => <>{children}</>,
    TooltipContent: ({ children }: any) => <div>{children}</div>,
  }
})

const mockSearchParams = vi.hoisted(() => ({ dataset: null as string | null }))
const mockSession = vi.hoisted(() => ({ trainingRunning: false }))
const mockDatasets = vi.hoisted(() => ({
  datasets: [] as any[],
  selectedDataset: '',
  loadingDatasets: false,
  importModalOpen: false,
  datasetPreview: null,
  setSelectedDataset: vi.fn(),
  setImportModalOpen: vi.fn(),
  setDatasetPreview: vi.fn(),
  fetchDatasets: vi.fn(),
}))
const mockCheckpoints = vi.hoisted(() => ({
  checkpoints: [] as any[],
  loadingCheckpoints: false,
  loadingJobs: false,
  activeCheckpoint: null,
  builds: [],
  loadingBuilds: false,
  jobs: [],
  setActiveCheckpoint: vi.fn(),
  setCheckpoints: vi.fn(),
  fetchCheckpoints: vi.fn(),
  fetchBuilds: vi.fn(),
  fetchJobs: vi.fn(),
  handleLoadCheckpoint: vi.fn(),
  handleDeleteCheckpoint: vi.fn(),
}))
const mockForm = vi.hoisted(() => ({
  canStart: true,
  inputMode: 'dataset',
  allJobs: [] as any[],
  startTraining: vi.fn(),
  setInputMode: vi.fn(),
}))
const mockTest = vi.hoisted(() => ({
  testDialogOpen: false,
  testPrompt: '',
  testResult: null,
  testLoading: false,
  setTestDialogOpen: vi.fn(),
  setTestPrompt: vi.fn(),
  handleTestModel: vi.fn(),
  clearTest: vi.fn(),
}))

const { mockExportMetrics, mockModelStatus, mockPreview, mockAddToast, mockTrainingJobs } =
  vi.hoisted(() => ({
    mockExportMetrics: vi.fn(),
    mockModelStatus: vi.fn(),
    mockPreview: vi.fn(),
    mockAddToast: vi.fn(),
    mockTrainingJobs: { stop: vi.fn() },
  }))

vi.mock('@/vite/next-compat/navigation', async (importOriginal) => ({ ...(await importOriginal<typeof import('@/vite/next-compat/navigation')>()),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), back: vi.fn(), prefetch: vi.fn() }),
  useSearchParams: () => ({
    get: (k: string) => (mockSearchParams as Record<string, string | null>)[k] ?? null,
  }),
  usePathname: () => '/training',
}))
vi.mock('@/lib/controllers', () => ({
  datasetController: { preview: mockPreview },
  modelController: { status: mockModelStatus },
}))
vi.mock('@/lib/training-controller', () => ({
  trainingJobsController: {
    exportMetrics: mockExportMetrics,
    stop: (...args: unknown[]) => (mockTrainingJobs.stop as (...a: unknown[]) => unknown)(...args),
  },
}))
vi.mock('@/lib/souls-controller', () => ({ soulsController: { loadCheckpoint: vi.fn() } }))
vi.mock('@/lib/notify', () => ({
  notify: { toast: mockAddToast, banner: vi.fn() },

  useToastStore: (sel: any) => sel({ addToast: mockAddToast }),
}))

vi.mock('@/hooks/useTrainingSession', () => ({ useTrainingSession: () => mockSession }))
vi.mock('@/hooks/useTrainingDatasets', () => ({ useTrainingDatasets: () => mockDatasets }))
vi.mock('@/hooks/useTrainingCheckpoints', () => ({ useTrainingCheckpoints: () => mockCheckpoints }))
vi.mock('@/hooks/useTestDialog', () => ({ useTestDialog: () => mockTest }))
vi.mock('@/hooks/useTrainingForm', () => ({ useTrainingForm: () => mockForm }))
vi.mock('@/hooks/useLiveStatus', () => ({
  useApiReady: () => true,
  liveStatusStore: {
    getState: () => ({ health: null, connectionStatus: 'connected' }),
    subscribe: () => () => {},
  },
}))
vi.mock('@/components/training/TrainingSummaryCard', () => ({ TrainingSummaryCard: () => null }))
vi.mock('@/components/training/TrainingHealthCard', () => ({ TrainingHealthCard: () => null }))
vi.mock('@/components/OutputCard', () => ({ OutputCard: () => null }))
vi.mock('@/components/training/TestModelDialog', () => ({ TestModelDialog: () => null }))
vi.mock('@/components/training/TrainingPipeline', () => ({
  TrainingPipeline: ({ form, datasets, session, checkpoints, onTest, step }: any) => (
    <div data-testid="training-pipeline">
      <span>pipeline:{checkpoints.checkpoints.length}</span>
      <span>jobs:{form.allJobs.length}</span>
      <span>step:{step}</span>
      {session.trainingRunning && <span>running</span>}
    </div>
  ),
}))
vi.mock('@/components/training/StopTrainingButton', () => ({
  StopTrainingButton: ({ onStop }: { onStop: () => Promise<void> }) => (
    <button data-testid="stop-training-button" onClick={() => void onStop()}>
      Stop training
    </button>
  ),
}))
vi.mock('@/components/training/LiveFeedStream', () => ({ LiveFeedStream: () => null }))

import Page from './page'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})
beforeEach(() => {
  vi.clearAllMocks()
  mockSearchParams.dataset = null
  mockSession.trainingRunning = false
  mockDatasets.datasets = []
  mockDatasets.selectedDataset = ''
  mockCheckpoints.checkpoints = []
  mockCheckpoints.loadingCheckpoints = false
  mockCheckpoints.loadingJobs = false
  mockForm.allJobs = []
  mockForm.canStart = true
  mockForm.inputMode = 'dataset'
  mockModelStatus.mockResolvedValue({ model_type: 'gpt2' })
  mockExportMetrics.mockResolvedValue(new Blob())
  mockTrainingJobs.stop.mockResolvedValue(undefined)
  vi.stubGlobal('URL', { createObjectURL: vi.fn(() => 'blob:fake'), revokeObjectURL: vi.fn() })
})

describe('TrainingPage', () => {
  it('renders header on initial load', async () => {
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByText('Teach me')).toBeTruthy()
    })
    expect(screen.getByText('Teach your agent from your data')).toBeTruthy()
  })

  it('renders the training pipeline with zero jobs and checkpoints', async () => {
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByTestId('training-pipeline')).toBeTruthy()
    })
    expect(screen.getByText('pipeline:0')).toBeTruthy()
    expect(screen.getByText('jobs:0')).toBeTruthy()
  })

  it('passes job and checkpoint counts into the pipeline', async () => {
    mockForm.allJobs = [
      { id: 'a', status: 'running' },
      { id: 'b', status: 'completed' },
      { id: 'c', status: 'completed' },
    ]
    mockCheckpoints.checkpoints = [{ name: 'cp-1' }, { name: 'cp-2' }]
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByText('jobs:3')).toBeTruthy()
    })
    expect(screen.getByText('pipeline:2')).toBeTruthy()
  })

  it('fetches datasets, checkpoints, and jobs on mount', async () => {
    render(<Page />)
    await waitFor(() => {
      expect(mockDatasets.fetchDatasets).toHaveBeenCalled()
    })
    expect(mockCheckpoints.fetchCheckpoints).toHaveBeenCalled()
    expect(mockCheckpoints.fetchJobs).toHaveBeenCalled()
  })

  // Card 20261119_110913 (dedupe polling): checkpoints change while a job is
  // saving (running) or on an explicit refresh — an idle page's 10s poll was
  // pure co-tenant noise (26 checkpoint errors in the /training capture).
  it('an idle page does not poll checkpoints on the 10s tick', async () => {
    vi.useFakeTimers()
    try {
      render(<Page />)
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      const mountCalls = mockCheckpoints.fetchCheckpoints.mock.calls.length
      expect(mountCalls).toBeGreaterThan(0) // the mount fetch still happens
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
        await vi.advanceTimersByTimeAsync(10_000)
      })
      expect(mockCheckpoints.fetchCheckpoints.mock.calls.length).toBe(mountCalls)
    } finally {
      vi.useRealTimers()
    }
  })

  it('polls checkpoints while a job runs, with one final fetch after it finishes', async () => {
    mockForm.allJobs = [{ id: 'a', status: 'running' }]
    vi.useFakeTimers()
    try {
      render(<Page />)
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      const cpCalls = mockCheckpoints.fetchCheckpoints.mock.calls.length
      const jobCalls = mockCheckpoints.fetchJobs.mock.calls.length

      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
      })
      expect(mockCheckpoints.fetchCheckpoints.mock.calls.length).toBe(cpCalls + 1)
      expect(mockCheckpoints.fetchJobs.mock.calls.length).toBe(jobCalls + 1)

      // the job finishes — one last checkpoint fetch catches the final save,
      // then the page goes quiet (the tick stops polling)
      mockForm.allJobs = []
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
      })
      expect(mockCheckpoints.fetchCheckpoints.mock.calls.length).toBe(cpCalls + 2)
      expect(mockCheckpoints.fetchJobs.mock.calls.length).toBe(jobCalls + 1)

      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
      })
      expect(mockCheckpoints.fetchCheckpoints.mock.calls.length).toBe(cpCalls + 2)
    } finally {
      vi.useRealTimers()
    }
  })

  it('previews the selected dataset in dataset mode', async () => {
    mockDatasets.selectedDataset = 'ds-1'
    mockForm.inputMode = 'dataset'
    mockPreview.mockResolvedValue({ id: 'ds-1', samples: 3 })
    render(<Page />)
    await waitFor(() => {
      expect(mockPreview).toHaveBeenCalledWith('ds-1', 3)
    })
    expect(mockDatasets.setDatasetPreview).toHaveBeenCalledWith({ id: 'ds-1', samples: 3 })
  })

  it('auto-selects the dataset from the dataset search param', async () => {
    mockSearchParams.dataset = 'ds-9'
    mockDatasets.datasets = [{ id: 'ds-1' }]
    render(<Page />)
    await waitFor(() => {
      expect(mockDatasets.setSelectedDataset).toHaveBeenCalledWith('ds-9')
    })
    expect(mockDatasets.setSelectedDataset).not.toHaveBeenCalledWith('ds-1')
  })

  it('auto-selects the first dataset when no search param is present', async () => {
    mockDatasets.datasets = [{ id: 'ds-1' }, { id: 'ds-2' }]
    render(<Page />)
    await waitFor(() => {
      expect(mockDatasets.setSelectedDataset).toHaveBeenCalledWith('ds-1')
    })
  })

  it('shows the stop button while a job is running and stops it on click', async () => {
    mockForm.allJobs = [{ id: 'job-1', status: 'running' }]
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByTestId('stop-training-button')).toBeTruthy()
    })
    await act(async () => {
      screen.getByTestId('stop-training-button').click()
    })
    await waitFor(() => {
      expect(mockTrainingJobs.stop).toHaveBeenCalledWith('job-1')
    })
    expect(mockCheckpoints.fetchJobs).toHaveBeenCalled()
  })

  it('hides the stop button when no job is running', async () => {
    mockForm.allJobs = [{ id: 'job-1', status: 'completed' }]
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByTestId('training-pipeline')).toBeTruthy()
    })
    expect(screen.queryByTestId('stop-training-button')).toBeNull()
  })

  it('links the hero and Active-jobs KPI to the running job live view', async () => {
    // Journey: glance at the page → click hero/KPI → watch the job in place.
    mockForm.allJobs = [{ id: 'job-1', status: 'running', name: 'My run' }]
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByTestId('stop-training-button')).toBeTruthy()
    })
    const links = screen.getAllByRole('link', { name: /Open live view for My run|Training live/ })
    expect(links.length).toBeGreaterThanOrEqual(2)
    for (const link of links) {
      expect(link).toHaveAttribute('href', '/training/job/job-1')
    }
  })

  it('renders the hero as plain text when no job is running', async () => {
    mockForm.allJobs = []
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByTestId('training-pipeline')).toBeTruthy()
    })
    expect(screen.queryByRole('link', { name: /Open live view/ })).toBeNull()
    expect(screen.getByRole('status')).toHaveTextContent(/No active training/)
  })

  it('refreshes jobs and checkpoints when Refresh is clicked', async () => {
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByText('Refresh')).toBeTruthy()
    })
    await act(async () => {
      screen.getByText('Refresh').click()
    })
    await waitFor(() => {
      expect(mockCheckpoints.fetchJobs).toHaveBeenCalled()
    })
    expect(mockCheckpoints.fetchCheckpoints).toHaveBeenCalled()
  })

  it('reflects a running session in the pipeline', async () => {
    mockSession.trainingRunning = true
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByText('running')).toBeTruthy()
    })
  })

  it('does not start training via Ctrl+Enter when canStart is false', async () => {
    mockForm.canStart = false
    render(<Page />)
    await waitFor(() => {
      expect(mockDatasets.fetchDatasets).toHaveBeenCalled()
    })
    await act(async () => {
      fireEvent.keyDown(window, { key: 'Enter', ctrlKey: true })
    })
    expect(mockForm.startTraining).not.toHaveBeenCalled()
  })

  it('surfaces the mode chooser and routes a card into the guided setup', async () => {
    // Journey (card 20261119_130319): land on /training → see there is more
    // than datasets → pick a way → the setup below is configured for it.
    render(<Page />)
    await waitFor(() => {
      expect(screen.getByText('How do you want to train?')).toBeTruthy()
    })

    fireEvent.click(screen.getByRole('button', { name: /Paste text/ }))
    expect(mockForm.setInputMode).toHaveBeenCalledWith('text')
    expect(screen.getByText('step:configure')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /Train on a dataset/ }))
    expect(mockForm.setInputMode).toHaveBeenCalledWith('dataset')
    expect(screen.getByText('step:data')).toBeTruthy()
  })
})

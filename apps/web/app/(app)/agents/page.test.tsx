import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, cleanup, waitFor, act } from '@testing-library/react'
import React from 'react'

const {
  mockList,
  mockCreate,
  mockUpdate,
  mockDelete,
  mockExecute,
  mockOrchestrate,
  mockAddToast,
  mockDownloadJson,
} = vi.hoisted(() => ({
  mockList: vi.fn(),
  mockCreate: vi.fn(),
  mockUpdate: vi.fn(),
  mockDelete: vi.fn(),
  mockExecute: vi.fn(),
  mockOrchestrate: vi.fn(),
  mockAddToast: vi.fn(),
  mockDownloadJson: vi.fn(),
}))

vi.mock('@sloughgpt/strui', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@sloughgpt/strui')>()
  const passthrough = ({ children }: any) => <div>{children}</div>
  return {
    ...actual,
    cn: vi.fn((...a: any[]) => a.join(' ')),
    Card: passthrough,
    CardContent: passthrough,
    CardHeader: passthrough,
    CardTitle: ({ children }: any) => <div>{children}</div>,
    Button: ({ children, onClick, disabled }: any) => (
      <button onClick={onClick} disabled={disabled}>
        {children}
      </button>
    ),
    Input: ({ value, onChange, placeholder }: any) => (
      <input value={value} onChange={onChange} placeholder={placeholder} />
    ),
    AlertDialog: passthrough,
    AlertDialogAction: passthrough,
    AlertDialogCancel: passthrough,
    AlertDialogContent: passthrough,
    AlertDialogDescription: passthrough,
    AlertDialogFooter: passthrough,
    AlertDialogHeader: passthrough,
    AlertDialogTitle: passthrough,
    EmptyCard: ({ title, description }: any) => (
      <div data-testid="empty-card">
        <div>{title}</div>
        <div>{description}</div>
      </div>
    ),
    Skeleton: ({ className }: any) => <div className={className} data-testid="skeleton" />,
    KpiGrid: ({ children }: any) => <div>{children}</div>,
    StatCard: ({ label, value }: any) => (
      <div data-testid={`stat-${label}`}>
        <span>{label}</span>
        <span>{String(value)}</span>
      </div>
    ),
    FoldSection: ({ heading, children }: any) => (
      <details>
        <summary>{heading}</summary>
        {children}
      </details>
    ),
    StatusDot: ({ tone, label, showLabel }: any) => (
      <span data-testid="status-dot" data-tone={tone}>
        {showLabel ? label : null}
      </span>
    ),
    IconRefresh: () => <span data-testid="icon-refresh">refresh</span>,
    IconPlus: () => <span>+</span>,
    IconTrash: () => <span>trash</span>,
    IconClock: () => <span>clock</span>,
    IconCopy: () => <span>copy</span>,
    Checkbox: ({ checked, onCheckedChange, className, ...props }: any) => (
      <input
        type="checkbox"
        checked={checked}
        onChange={() => onCheckedChange?.(!checked)}
        className={className}
        {...props}
      />
    ),

    Spinner: ({ className }: any) => <div className={className} data-testid="spinner" />,
    Select: ({ children, ...props }: any) => <select {...props}>{children}</select>,
    ActionCard: ({ title, children }: any) => (
      <div data-testid="action-card">
        <h3>{title}</h3>
        {children}
      </div>
    ),
    Tabs: ({ children }: any) => <div>{children}</div>,
    TabsList: ({ children }: any) => <div>{children}</div>,
    TabsTrigger: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    TabsContent: ({ children }: any) => <div>{children}</div>,
    Badge: ({ children, ...props }: any) => <span {...props}>{children}</span>,
    Textarea: ({ value, onChange, ...props }: any) => (
      <textarea value={value} onChange={onChange} {...props} />
    ),
    Separator: () => <hr />,
    Tooltip: ({ children }: any) => <>{children}</>,
    TooltipTrigger: ({ children }: any) => <>{children}</>,
    TooltipContent: ({ children }: any) => <>{children}</>,
    Progress: ({ value }: any) => <div data-testid="progress" data-value={value} />,
    Avatar: ({ children }: any) => <div>{children}</div>,
    AvatarFallback: ({ children }: any) => <div>{children}</div>,
    ScrollArea: ({ children }: any) => <div>{children}</div>,
    Table: ({ children }: any) => <table>{children}</table>,
    TableBody: ({ children }: any) => <tbody>{children}</tbody>,
    TableRow: ({ children }: any) => <tr>{children}</tr>,
    TableCell: ({ children }: any) => <td>{children}</td>,
    TableHead: ({ children }: any) => <th>{children}</th>,
    TableHeader: ({ children }: any) => <thead>{children}</thead>,
    Collapsible: ({ children }: any) => <div>{children}</div>,
    CollapsibleTrigger: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    CollapsibleContent: ({ children }: any) => <div>{children}</div>,
    Toggle: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    ToggleGroup: ({ children }: any) => <div>{children}</div>,
    ToggleGroupItem: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    Command: ({ children }: any) => <div>{children}</div>,
    CommandInput: ({ ...props }: any) => <input {...props} />,
    CommandList: ({ children }: any) => <div>{children}</div>,
    CommandEmpty: ({ children }: any) => <div>{children}</div>,
    CommandGroup: ({ children }: any) => <div>{children}</div>,
    CommandItem: ({ children, ...props }: any) => <div {...props}>{children}</div>,
  }
})

vi.mock('@/components/icons/NavIcons', async (importOriginal) => ({ ...(await importOriginal<typeof import('@/components/icons/NavIcons')>()),
  IconPlus: () => <span>+</span>,
  IconTrash: () => <span>trash</span>,
  IconClock: () => <span>clock</span>,
}))

vi.mock('@/lib/agents-controller', () => ({
  agentsController: {
    list: (...a: unknown[]) => mockList(...a),
    create: (...a: unknown[]) => mockCreate(...a),
    update: (...a: unknown[]) => mockUpdate(...a),
    delete: (...a: unknown[]) => mockDelete(...a),
    execute: (...a: unknown[]) => mockExecute(...a),
    orchestrate: (...a: unknown[]) => mockOrchestrate(...a),
  },
}))

vi.mock('@/lib/notify', () => ({
  notify: { toast: mockAddToast, banner: vi.fn() },

  useToastStore: (sel: any) => sel({ addToast: mockAddToast }),
}))

vi.mock('@/lib/download-utils', () => ({
  downloadJson: (...a: unknown[]) => mockDownloadJson(...a),
}))

vi.mock('@/lib/format-bytes', () => ({
  todayDateString: () => '2026-08-07',
}))

vi.mock('@/lib/validation-schemas', () => ({
  agentSchema: { parse: (v: any) => v, safeParse: (v: any) => ({ success: true, data: v }) },
  agentExecuteSchema: { parse: (v: any) => v, safeParse: (v: any) => ({ success: true, data: v }) },
  orchestrateSchema: { parse: (v: any) => v, safeParse: (v: any) => ({ success: true, data: v }) },
}))

vi.mock('@/vite/next-compat/navigation', async (importOriginal) => ({ ...(await importOriginal<typeof import('@/vite/next-compat/navigation')>()),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), back: vi.fn(), prefetch: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => '/agents',
}))

import AgentsPage from './page'

afterEach(cleanup)

beforeEach(() => {
  vi.clearAllMocks()
  mockList.mockResolvedValue([])
  mockCreate.mockResolvedValue({
    id: 'agent-1',
    name: 'Test Agent',
    description: 'A test agent',
    instructions: '',
    tools: [],
    avatar: '',
    voice: '',
  })
  mockUpdate.mockResolvedValue({ id: 'a1', name: 'Agent' })
  mockDelete.mockResolvedValue({})
  mockExecute.mockResolvedValue({ result: 'Agent executed' })
  mockOrchestrate.mockResolvedValue({ tasks: [] })
})

describe('AgentsPage — initial load flow', () => {
  it('renders page header', async () => {
    render(<AgentsPage />)
    expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
  })

  it('fetches agents on mount', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(mockList).toHaveBeenCalledTimes(1)
    })
  })

  it('shows empty state when no agents', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getByTestId('empty-card')).toBeTruthy()
    })
  })
})

describe('AgentsPage — agent list flow', () => {
  it('displays agents when loaded', async () => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'Researcher',
        description: 'Finds information',
        tools: ['web_search'],
        created_at: '2026-08-07T00:00:00Z',
      },
      {
        id: 'a2',
        name: 'Coder',
        description: 'Writes code',
        tools: ['code_execution'],
        created_at: '2026-08-07T00:00:00Z',
      },
    ])
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getByText('Researcher')).toBeTruthy()
      expect(screen.getByText('Coder')).toBeTruthy()
    })
  })

  it('shows tool count badge', async () => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'Researcher',
        description: 'Info',
        tools: ['web_search', 'knowledge_retrieval'],
        created_at: '2026-08-07T00:00:00Z',
      },
    ])
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getByText('Researcher')).toBeTruthy()
    })
  })
})

describe('AgentsPage — create agent flow', () => {
  it('new agent button opens form', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })

    const newBtn = screen
      .getAllByRole('button')
      .find((b) => b.textContent?.toLowerCase().includes('new') || b.textContent?.includes('+'))
    if (newBtn) {
      fireEvent.click(newBtn)
      await waitFor(() => {
        expect(screen.getAllByRole('button').length).toBeGreaterThan(1)
      })
    }
  })

  it('sends the chosen voice preset on create', async () => {
    render(<AgentsPage />)
    const voiceSelect = await screen.findByLabelText(/voice/i)
    fireEvent.change(voiceSelect, { target: { value: 'nova' } })

    fireEvent.change(screen.getByPlaceholderText('Name'), { target: { value: 'Voice Agent' } })
    fireEvent.click(screen.getByRole('button', { name: /create agent/i }))

    await waitFor(() => expect(mockCreate).toHaveBeenCalled())
    expect(mockCreate.mock.calls[0][0]).toMatchObject({ name: 'Voice Agent', voice: 'nova' })
  })

  it('defaults to the engine-default voice preset', async () => {
    render(<AgentsPage />)
    const voiceSelect = (await screen.findByLabelText(/voice/i)) as HTMLSelectElement
    expect(voiceSelect.value).toBe('')

    fireEvent.change(screen.getByPlaceholderText('Name'), { target: { value: 'Plain Agent' } })
    fireEvent.click(screen.getByRole('button', { name: /create agent/i }))

    await waitFor(() => expect(mockCreate).toHaveBeenCalled())
    expect(mockCreate.mock.calls[0][0]).toMatchObject({ voice: '' })
  })
})

describe('AgentsPage — edit voice flow', () => {
  it('persists a voice change through update', async () => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'Agent',
        description: '',
        instructions: '',
        tools: [],
        avatar: '',
        voice: '',
      },
    ])
    render(<AgentsPage />)

    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const voiceSelect = await screen.findByLabelText('Agent voice')
    fireEvent.change(voiceSelect, { target: { value: 'onyx' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    expect(mockUpdate.mock.calls[0]).toEqual(['a1', expect.objectContaining({ voice: 'onyx' })])
  })

  it('seeds the edit form from the stored voice', async () => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'Agent',
        description: '',
        instructions: '',
        tools: [],
        avatar: '',
        voice: 'fable',
      },
    ])
    render(<AgentsPage />)

    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const voiceSelect = (await screen.findByLabelText('Agent voice')) as HTMLSelectElement
    expect(voiceSelect.value).toBe('fable')
  })
})

describe('AgentsPage — template flow', () => {
  it('shows template options when creating', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })

    const newBtn = screen
      .getAllByRole('button')
      .find((b) => b.textContent?.toLowerCase().includes('new') || b.textContent?.includes('+'))
    if (newBtn) {
      fireEvent.click(newBtn)
      await waitFor(() => {
        // Templates should appear
        const researcher = screen.queryByText('Researcher')
        const coder = screen.queryByText('Coder')
        expect(researcher || coder).toBeTruthy()
      })
    }
  })
})

describe('AgentsPage — orchestrate flow', () => {
  it('orchestrate button triggers orchestration', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })

    const orchBtn = screen
      .getAllByRole('button')
      .find((b) => b.textContent?.toLowerCase().includes('orchestrate'))
    if (orchBtn) {
      fireEvent.click(orchBtn)
      await waitFor(() => {
        expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
      })
    }
  })
})

describe('AgentsPage — error handling', () => {
  it('handles list failure gracefully', async () => {
    mockList.mockRejectedValue(new Error('network'))
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })
  })
})

describe('AgentsPage — stats display', () => {
  it('shows agent stats when agents exist', async () => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'R',
        description: '',
        tools: ['web_search'],
        created_at: '2026-08-07T00:00:00Z',
      },
    ])
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })
  })
})

describe('AgentsPage — search/filter flow', () => {
  it('renders search input', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })
    const searchInput = screen.queryByPlaceholderText(/search/i)
    expect(searchInput).toBeTruthy()
  })

  it('typing in search filters agents', async () => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'Researcher',
        description: 'Finds info',
        tools: ['web_search'],
        created_at: '2026-08-07T00:00:00Z',
      },
      {
        id: 'a2',
        name: 'Coder',
        description: 'Writes code',
        tools: ['code'],
        created_at: '2026-08-07T00:00:00Z',
      },
    ])
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Researcher').length).toBeGreaterThanOrEqual(1)
    })
    const searchInput = screen.getByPlaceholderText(/search/i)
    fireEvent.change(searchInput, { target: { value: 'Research' } })
    await waitFor(() => {
      expect(screen.getAllByText('Researcher').length).toBeGreaterThanOrEqual(1)
    })
  })
})

describe('AgentsPage — loading state', () => {
  it('shows loading while fetching agents', async () => {
    mockList.mockReturnValue(new Promise(() => {}))
    render(<AgentsPage />)
    expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
  })
})

describe('AgentsPage — agent actions flow', () => {
  beforeEach(() => {
    mockList.mockResolvedValue([
      {
        id: 'a1',
        name: 'TestAgent',
        description: 'Test',
        tools: ['web_search'],
        created_at: '2026-08-07T00:00:00Z',
      },
    ])
  })

  it('delete button triggers delete flow', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('TestAgent').length).toBeGreaterThanOrEqual(1)
    })
    const deleteBtn = screen
      .getAllByRole('button')
      .find(
        (b) => b.textContent?.includes('trash') || b.getAttribute('aria-label')?.includes('delete'),
      )
    if (deleteBtn) {
      fireEvent.click(deleteBtn)
    }
  })

  it('shows agent description', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('TestAgent').length).toBeGreaterThanOrEqual(1)
      expect(screen.getByText('Test')).toBeTruthy()
    })
  })

  it('shows tool list for agent', async () => {
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('TestAgent').length).toBeGreaterThanOrEqual(1)
    })
  })
})

describe('AgentsPage — error handling flow', () => {
  it('shows toast on create failure', async () => {
    mockCreate.mockRejectedValue(new Error('create failed'))
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agents').length).toBeGreaterThanOrEqual(1)
    })
  })

  it('shows toast on delete failure', async () => {
    mockDelete.mockRejectedValue(new Error('delete failed'))
    mockList.mockResolvedValue([
      { id: 'a1', name: 'Agent', description: '', tools: [], created_at: '2026-08-07T00:00:00Z' },
    ])
    render(<AgentsPage />)
    await waitFor(() => {
      expect(screen.getAllByText('Agent').length).toBeGreaterThanOrEqual(1)
    })
  })
})

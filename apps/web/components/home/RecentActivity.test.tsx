import { describe, it, expect, vi } from 'vitest'
import { render, fireEvent } from '@testing-library/react'
import { RecentActivity } from './RecentActivity'

const mockPush = vi.fn()

vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({ push: mockPush }),
}))

vi.mock('@/vite/next-compat/link', () => ({
  default: ({ children, href, ...props }: any) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}))

vi.mock('@/lib/time-ago', () => ({
  timeAgo: () => '2 hours ago',
}))

vi.mock('@sloughgpt/strui', () => {
  const passthrough = ({ children, className }: any) => <div className={className}>{children}</div>
  return {
    Card: passthrough,
    CardContent: passthrough,
    cn: (...args: any[]) => args.filter(Boolean).join(' '),
    IconStar: ({ className }: any) => <svg className={className} data-testid="icon-star" />,
    IconPin: ({ className }: any) => <svg className={className} data-testid="icon-pin" />,

    Spinner: ({ className }: any) => <div className={className} data-testid="spinner" />,
    Skeleton: ({ className }: any) => <div className={className} data-testid="skeleton" />,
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

const baseProps = {
  apiStatus: 'online',
  loading: false,
  modelStatus: { loaded: true, model: 'gpt2' },
  recentSessions: [
    {
      id: 's1',
      name: 'Chat 1',
      updated_at: '2026-01-01',
      message_count: 10,
      starred: true,
      pinned: false,
    },
    { id: 's2', name: 'Chat 2', updated_at: '2026-01-02', message_count: 5 },
  ],
  recentJobs: [
    { id: 'j1', name: 'Training run', status: 'completed', created_at: '2026-01-01' },
    { id: 'j2', name: 'Another run', status: 'running', created_at: '2026-01-02' },
  ],
  recentDatasets: [
    { id: 'd1', name: 'Dataset A', samples: 1000 },
    { id: 'd2', name: 'Dataset B', samples: 500 },
  ],
}

describe('RecentActivity', () => {
  it('shows skeleton when loading', () => {
    const { container } = render(<RecentActivity {...baseProps} loading={true} />)
    expect(container.querySelector('.animate-pulse')).toBeTruthy()
  })

  it('renders nothing when offline', () => {
    const { container } = render(<RecentActivity {...baseProps} apiStatus="offline" />)
    expect(container.innerHTML).toBe('')
  })

  it('renders nothing when model not loaded', () => {
    const { container } = render(
      <RecentActivity {...baseProps} modelStatus={{ loaded: false, model: null }} />,
    )
    expect(container.innerHTML).toBe('')
  })

  it('shows recent sessions', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    expect(container.textContent).toContain('Chat 1')
    expect(container.textContent).toContain('Chat 2')
  })

  it('shows starred icon for starred sessions', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    // Star is now an IconStar SVG (emoji removed in a6) — assert the icon node.
    expect(container.querySelector('svg.text-warning-text')).toBeTruthy()
  })

  it('navigates to chat on session click', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    const buttons = container.querySelectorAll('button')
    const chat1Btn = Array.from(buttons).find((b) => b.textContent?.includes('Chat 1'))
    fireEvent.click(chat1Btn!)
    expect(mockPush).toHaveBeenCalledWith('/chat?session=s1')
  })

  it('shows recent training jobs', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    expect(container.textContent).toContain('Training run')
    expect(container.textContent).toContain('completed')
    expect(container.textContent).toContain('running')
  })

  it('shows recent datasets card when datasets exist', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    expect(container.textContent).toContain('Recent datasets')
    expect(container.textContent).toContain('Dataset A')
  })

  it('navigates to training on dataset click', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    const buttons = container.querySelectorAll('button')
    const datasetBtn = Array.from(buttons).find((b) => b.textContent?.includes('Dataset A'))
    fireEvent.click(datasetBtn!)
    expect(mockPush).toHaveBeenCalledWith('/training?dataset=d1')
  })

  it('hides datasets card when empty', () => {
    const { container } = render(<RecentActivity {...baseProps} recentDatasets={[]} />)
    expect(container.textContent).not.toContain('Recent datasets')
  })

  it('links to datasets page', () => {
    const { container } = render(<RecentActivity {...baseProps} />)
    const links = container.querySelectorAll('a')
    const datasetsLink = Array.from(links).find((a) => a.getAttribute('href') === '/datasets')
    expect(datasetsLink).toBeDefined()
    expect(datasetsLink!.textContent).toContain('View all →')
  })

  it('shows empty-state copy instead of a header over a blank body', () => {
    // Card 20261123_141032 finding 6: with no sessions and no jobs the
    // "Recent activity" heading rendered above an empty list.
    const { container } = render(
      <RecentActivity {...baseProps} recentSessions={[]} recentJobs={[]} />,
    )
    expect(container.textContent).toContain('Recent activity')
    expect(container.textContent).toContain('No activity yet')
  })

  it('keeps the activity list when at least one session exists', () => {
    const { container } = render(<RecentActivity {...baseProps} recentJobs={[]} />)
    expect(container.textContent).toContain('Chat 1')
    expect(container.textContent).not.toContain('No activity yet')
  })
})

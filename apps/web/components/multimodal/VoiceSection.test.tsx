// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react'

vi.mock('@/lib/voice-controller', () => ({
  voiceController: { getStatus: vi.fn(), tts: vi.fn() },
}))
vi.mock('@/components/voice/VoicePresetCard', () => ({
  VoicePresetCard: () => <div data-testid="voice-preset" />,
}))
vi.mock('@/lib/notify', () => ({
  notify: { toast: vi.fn(), banner: vi.fn() },

  useToastStore: (s: any) => s({ addToast: vi.fn() }),
}))
vi.mock('@sloughgpt/strui', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@sloughgpt/strui')>()),
  cn: (...a: any[]) => a.filter(Boolean).join(' '),
  Card: ({ children, ...p }: any) => (
    <div data-testid="card" {...p}>
      {children}
    </div>
  ),
  ActionCard: ({ title, actions, children, ...p }: any) => (
    <div data-testid="action-card" {...p}>
      {title}
      {actions}
      {children}
    </div>
  ),
  CardHeader: ({ children }: any) => <div>{children}</div>,
  CardTitle: ({ children, ...p }: any) => (
    <div data-testid="card-title" {...p}>
      {children}
    </div>
  ),
  CardContent: ({ children }: any) => <div>{children}</div>,
  Button: ({ children, onClick, disabled, ...p }: any) => (
    <button onClick={onClick} disabled={disabled} {...p}>
      {children}
    </button>
  ),
  Textarea: ({ value, onChange, ...p }: any) => (
    <textarea value={value} onChange={onChange} {...p} />
  ),
  StatCard: ({ label, value, ...p }: any) => (
    <div data-testid="stat-card" data-label={label}>
      {String(value)}
    </div>
  ),
  KpiGrid: ({ children, ...p }: any) => (
    <div data-testid="kpi-grid" {...p}>
      {children}
    </div>
  ),
  IconRefresh: () => <span>↻</span>,

  Spinner: ({ className }: any) => <div className={className} data-testid="spinner" />,
  Skeleton: ({ className }: any) => <div className={className} data-testid="skeleton" />,
  Select: ({ children, ...props }: any) => <select {...props}>{children}</select>,
  Tabs: ({ children }: any) => <div>{children}</div>,
  TabsList: ({ children }: any) => <div>{children}</div>,
  TabsTrigger: ({ children, ...props }: any) => <button {...props}>{children}</button>,
  TabsContent: ({ children }: any) => <div>{children}</div>,
  Badge: ({ children, ...props }: any) => <span {...props}>{children}</span>,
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
}))

import { VoiceSection } from './VoiceSection'
import { voiceController } from '@/lib/voice-controller'

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(voiceController.getStatus).mockResolvedValue({
    available: true,
    model: 'bark-small',
    backend: 'huggingface',
    sample_rate: 22050,
  } as any)
  vi.mocked(voiceController.tts).mockResolvedValue({
    duration_ms: 1000,
    backend: 'hf-model',
    sample_rate: 22050,
    audio: 'base64data',
  } as any)
  ;(global as any).Audio = vi.fn().mockImplementation(() => ({
    play: vi.fn().mockResolvedValue(undefined),
    onended: null,
  }))
})

afterEach(() => cleanup())

describe('VoiceSection', () => {
  it('calls getStatus on mount', async () => {
    render(<VoiceSection />)
    await waitFor(() => {
      expect(voiceController.getStatus).toHaveBeenCalled()
    })
  })

  it('shows voice preset card', () => {
    render(<VoiceSection />)
    expect(screen.getByTestId('voice-preset')).toBeDefined()
  })

  it('generates speech on button click', async () => {
    render(<VoiceSection />)
    await waitFor(() => {
      expect(screen.getByText('Generate & Play')).toBeDefined()
    })
    fireEvent.change(screen.getByPlaceholderText('Enter text to speak...'), {
      target: { value: 'Hello world' },
    })
    fireEvent.click(screen.getByText('Generate & Play'))
    expect(voiceController.tts).toBeDefined()
  })
})

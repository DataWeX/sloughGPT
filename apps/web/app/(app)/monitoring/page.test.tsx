import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, act, cleanup, within } from '@testing-library/react'
import { systemController } from '@/lib/system-controller'
import { trainingController } from '@/lib/training-controller'
import { knowledgeController } from '@/lib/knowledge-controller'
import { benchmarkController } from '@/lib/benchmark-controller'
import { multimodalController } from '@/lib/controllers'
import { sessionController } from '@/lib/session-controller'

const { mockDetailedHealth, mockUseLiveStatus } = vi.hoisted(() => ({
  mockDetailedHealth: {
    status: 'healthy',
    uptime_seconds: 3600,
    timestamp: new Date().toISOString(),
    request_count: 100,
    error_count: 2,
    avg_latency_ms: 45,
    p95_latency_ms: 120,
    requests_per_minute: 5,
    path_latencies: [],
    recent_errors: [],
    inference_count: 50,
    total_tokens: 10000,
    tokens_per_sec: 25,
    avg_tokens_per_request: 200,
    health_score: { score: 85, status: 'healthy' },
    status_message: 'OK',
    model_metrics: [],
    model_events: [],
    health_history: [],
    memory_history: [],
    rate_violations: [],
    system: { cpu_percent: 45.2, memory_percent: 62.1, memory_available_mb: 8192 },
    model_loaded: true,
    model_loading: false,
    model_type: 'gpt2',
    soul: 'default',
    inference: { is_inferencing: false, inference_count: 50 },
    kv_sessions: { enabled: true, active_sessions: 3, cached_tokens: 120 },
    training_pool: { active_jobs: 0, max_workers: 2, total_tracked: 0 },
  },
  mockUseLiveStatus: {
    health: null as Record<string, unknown> | null,
    connectionStatus: 'disconnected' as string,
  },
}))

vi.mock('@/lib/system-controller', () => ({
  systemController: {
    getDetailedHealth: vi.fn().mockResolvedValue(mockDetailedHealth),
    getMetrics: vi.fn().mockResolvedValue({
      cpu_percent: 45,
      memory_percent: 62,
      memory_used_gb: 8,
      memory_total_gb: 16,
    }),
    getDisk: vi.fn().mockResolvedValue({ total_gb: 500, used_gb: 275, free_gb: 225, percent: 55 }),
    getBattery: vi.fn().mockResolvedValue({
      status: {
        level: 72,
        is_charging: true,
        is_plugged: true,
        health: 'Good',
        capacity: -1,
        voltage_mv: 7400,
        current_ma: 1200,
        time_to_full_min: 30,
        time_to_empty_min: null,
        source: 'simulated',
        name: 'SIM0',
        level_band: 'ok',
        updated_at: 0,
        cycle_count: 12,
        energy_full: 48000000,
        energy_full_design: 50000000,
        health_percent: 96,
      },
      control: {
        supported: false,
        writable: false,
        path: null,
        current_limit: null,
        reason: 'no battery device in sysfs',
        start_supported: false,
        start_path: null,
        current_floor: null,
        incumbent: null,
      },
      advice: { limit: 80, action: 'maintain', reason: 'ok' },
      policy: {
        enabled: false,
        floor: 40,
        ceiling: 80,
        mode: 'band',
        interval_seconds: 60,
        band: '40-80',
        file: '/root/.config/chargectl/policy.json',
        error: null,
        explain: 'policy off — charge thresholds untouched',
      },
      daemon: { present: false, active: false },
    }),
    setBatteryLimit: vi.fn().mockResolvedValue({
      applied: false,
      supported: false,
      limit: null,
      reason: 'no battery device in sysfs',
      path: null,
      floor_limit: null,
    }),
    setBatteryPolicy: vi.fn().mockResolvedValue({
      ok: true,
      error: null,
      policy: {
        enabled: true,
        floor: 40,
        ceiling: 80,
        mode: 'band',
        interval_seconds: 60,
        band: '40-80',
      },
      file: '/root/.config/chargectl/policy.json',
      explain: 'policy on — holding 40-80%',
    }),
    getInfo: vi.fn().mockResolvedValue({
      platform: 'linux',
      platform_release: '5.15',
      platform_version: '#1 SMP',
      architecture: 'x86_64',
      processor: 'Intel',
      cpu_count: 8,
    }),
    getExecutorStatus: vi.fn().mockResolvedValue({
      initialized: true,
      active_jobs: 0,
      max_workers: 2,
      total_tracked: 0,
      jobs: [],
    }),
    getInferencePoolStatus: vi.fn().mockResolvedValue(null),
    getProcessGuardStatus: vi.fn().mockResolvedValue(null),
  },
}))

vi.mock('@/lib/benchmark-controller', () => ({
  benchmarkController: {
    quality: vi.fn().mockResolvedValue(null),
    stats: vi.fn().mockResolvedValue(null),
  },
}))

vi.mock('@/lib/knowledge-controller', () => ({
  knowledgeController: {
    stats: vi.fn().mockResolvedValue(null),
    getAdapterStatus: vi.fn().mockResolvedValue(null),
    list: vi.fn().mockResolvedValue([]),
  },
}))

vi.mock('@/lib/controllers', () => ({
  multimodalController: {
    getDPOStatus: vi.fn().mockResolvedValue(null),
    getStatus: vi.fn().mockResolvedValue(null),
    getCapabilities: vi.fn().mockResolvedValue(null),
    getTrainingReport: vi.fn().mockResolvedValue({ caption_history: [], vocab_size: 0 }),
  },
}))

vi.mock('@/lib/training-controller', () => ({
  trainingController: {
    list: vi.fn().mockResolvedValue([]),
    getRecoveryStats: vi.fn().mockResolvedValue(null),
    getAutoTrainStatus: vi.fn().mockResolvedValue(null),
    getStatus: vi.fn().mockResolvedValue(null),
  },
}))

vi.mock('@/lib/session-controller', () => ({
  sessionController: {
    getInspector: vi.fn(),
    fetchMessages: vi.fn(),
    regenerate: vi.fn(),
  },
}))

vi.mock('@/lib/notify', () => ({
  notify: { toast: vi.fn(), banner: vi.fn() },

  useToastStore: () => ({ addToast: vi.fn() }),
}))

vi.mock('@/lib/dev-log', () => ({
  logger: { info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}))
vi.mock('@/lib/download-utils', () => ({
  downloadJson: vi.fn(),
}))

vi.mock('@/lib/format-bytes', () => ({
  todayDateString: () => '2026-08-07',
  getJsonItem: vi.fn().mockResolvedValue({}),
  setJsonItem: vi.fn().mockResolvedValue(undefined),
}))

vi.mock('@/lib/error-utils', () => ({
  extractErrorMessage: vi.fn().mockReturnValue('Error'),
}))

vi.mock('@/components/monitoring/SystemStatusCard', () => ({
  SystemStatusCard: () => <div data-testid="status-card" />,
}))
vi.mock('@/components/monitoring/ResourceCard', () => ({
  ResourceCard: () => <div data-testid="resource-card" />,
}))
vi.mock('@/components/monitoring/InferencePoolCard', () => ({
  InferencePoolCard: () => <div data-testid="inference-pool-card" />,
}))
vi.mock('@/components/monitoring/ProcessCard', () => ({
  ProcessCard: () => <div data-testid="process-card" />,
}))
vi.mock('@/components/monitoring/TrafficCard', () => ({
  TrafficCard: () => <div data-testid="traffic-card" />,
}))
vi.mock('@/components/monitoring/LatencyCard', () => ({
  LatencyCard: () => <div data-testid="latency-card" />,
}))
vi.mock('@/components/monitoring/PathLatenciesCard', () => ({
  PathLatenciesCard: () => <div data-testid="path-latencies-card" />,
}))
vi.mock('@/components/monitoring/ServerErrorsCard', () => ({
  ServerErrorsCard: () => <div data-testid="server-errors-card" />,
}))
vi.mock('@/components/monitoring/RateViolationsCard', () => ({
  RateViolationsCard: () => <div data-testid="rate-violations-card" />,
}))
vi.mock('@/components/monitoring/AlertPanel', () => ({
  AlertPanel: () => <div data-testid="alert-panel" />,
}))
vi.mock('@/components/monitoring/QualityCard', () => ({
  QualityCard: () => <div data-testid="quality-card" />,
}))
vi.mock('@/components/monitoring/ModelMetricsCard', () => ({
  ModelMetricsCard: () => <div data-testid="model-metrics-card" />,
}))
vi.mock('@/components/monitoring/ModelEventsCard', () => ({
  ModelEventsCard: () => <div data-testid="model-events-card" />,
}))
vi.mock('@/components/monitoring/DiagnosticsCard', () => ({
  DiagnosticsCard: () => <div data-testid="diagnostics-card" />,
}))
vi.mock('@/components/monitoring/KnowledgeCard', () => ({
  KnowledgeCard: () => <div data-testid="knowledge-card" />,
}))
vi.mock('@/components/monitoring/AutoTrainCard', () => ({
  AutoTrainCard: () => <div data-testid="autotrain-card" />,
}))
vi.mock('@/components/monitoring/FeedbackCard', () => ({
  FeedbackCard: () => <div data-testid="feedback-card" />,
}))
vi.mock('@/components/monitoring/ExecutorPool', () => ({
  ExecutorPool: () => <div data-testid="executor-pool" />,
}))
vi.mock('@/components/monitoring/KVCacheCard', () => ({
  KVCacheCard: () => <div data-testid="kv-cache-card" />,
}))
vi.mock('@/components/monitoring/SystemInfoCards', () => ({
  GpuCard: () => <div data-testid="gpu-card" />,
  DiskCard: () => <div data-testid="disk-card" />,
  BatteryCard: () => <div data-testid="battery-card" />,
  ServerInfoCard: () => <div data-testid="server-info-card" />,
}))
vi.mock('@/components/monitoring/TrainingHistory', () => ({
  TrainingHistory: () => <div data-testid="training-history" />,
}))
vi.mock('@/components/ActivityTicker', () => ({
  ActivityTicker: () => <div data-testid="activity-ticker" />,
  ErrorList: () => <div data-testid="error-list" />,
}))
vi.mock('@/components/OutputCard', () => ({ OutputCard: () => <div data-testid="output-card" /> }))
vi.mock('@/components/monitoring/SystemChart', () => ({
  SystemChart: () => <div data-testid="system-chart" />,
}))
vi.mock('@/components/monitoring/TrendChart', () => ({
  TrendChart: () => <div data-testid="trend-chart" />,
}))
vi.mock('@/components/monitoring/WorkflowCard', () => ({
  WorkflowCard: () => <div data-testid="workflow-card" />,
}))
vi.mock('@/hooks/useLiveStatus', () => ({
  useLiveStatus: () => mockUseLiveStatus,
  // api-monitor-store.ts does a module-level import('@/hooks/useLiveStatus')
  // .then(({liveStatusStore}) => ...) in jsdom — the mock must expose it or
  // the property access becomes an unhandled rejection (vitest exits 1).
  liveStatusStore: {
    getState: () => ({ health: null, connectionStatus: 'connected' }),
    subscribe: () => () => {},
  },
}))

import MonitoringPage from './page'

describe('MonitoringPage — initial load flow', () => {
  afterEach(() => {
    cleanup()
  })

  it('renders without crashing', async () => {
    render(<MonitoringPage />)
    expect(document.body).toBeTruthy()
    await act(async () => {})
  })

  it('renders page header', async () => {
    render(<MonitoringPage />)
    expect(screen.getAllByText(/system health/i).length).toBeGreaterThanOrEqual(1)
    await act(async () => {})
  })

  it('shows System Health title', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/system health/i).length).toBeGreaterThanOrEqual(1)
    })
  })

  it('renders the battery card once the battery resolves', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('battery-card')).toBeDefined()
    })
  })
})

describe('MonitoringPage — auto-refresh flow', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('auto-refresh toggle present', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/auto/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })
})

describe('MonitoringPage — refresh flow', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('refresh button calls fetchAll', async () => {
    const { systemController } = await import('@/lib/system-controller')
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/refresh/i).length).toBeGreaterThanOrEqual(1)
    })
    const refreshBtn = screen.getAllByText(/refresh/i)[0]
    await act(async () => {
      fireEvent.click(refreshBtn)
    })
    expect(systemController.getDetailedHealth).toHaveBeenCalled()
    await act(async () => {})
  })
})

describe('MonitoringPage — essential cards always visible', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('renders status card', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('status-card')).toBeTruthy()
    })
    await act(async () => {})
  })

  it('renders resource card', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('resource-card')).toBeTruthy()
    })
    await act(async () => {})
  })

  it('renders alert panel', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('alert-panel')).toBeTruthy()
    })
    await act(async () => {})
  })

  it('renders server errors card', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('server-errors-card')).toBeTruthy()
    })
    await act(async () => {})
  })

  it('renders trend chart', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('trend-chart')).toBeTruthy()
    })
    await act(async () => {})
  })
})

describe('MonitoringPage — collapsed sections exist', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('has Diagnostics section header', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/diagnostics/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })

  it('has Training & Quality section header', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/training/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })

  it('has System Info section header', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/system info/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })

  it('has Server Output section header', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/server output/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })
})

describe('MonitoringPage — error handling flow', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('handles health fetch failure gracefully', async () => {
    const { systemController } = await import('@/lib/system-controller')
    vi.mocked(systemController.getDetailedHealth).mockRejectedValue(new Error('Network error'))
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/system health/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })

  it('handles metrics fetch failure gracefully', async () => {
    const { systemController } = await import('@/lib/system-controller')
    vi.mocked(systemController.getMetrics).mockRejectedValue(new Error('Metrics error'))
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/system health/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })
})

describe('MonitoringPage — data loading flow', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
    const sc = vi.mocked(systemController)
    sc.getDetailedHealth.mockResolvedValue(mockDetailedHealth)
    sc.getMetrics.mockResolvedValue({
      cpu_percent: 45,
      memory_percent: 62,
      memory_used_gb: 8,
      memory_total_gb: 16,
    })
    sc.getInfo.mockResolvedValue({
      platform: 'linux',
      platform_release: '5.15',
      platform_version: '#1 SMP',
      architecture: 'x86_64',
      processor: 'Intel',
      cpu_count: 8,
    })
    sc.getDisk.mockResolvedValue({ total_gb: 500, used_gb: 275, free_gb: 225, percent: 55 })
    sc.getExecutorStatus.mockResolvedValue({
      initialized: true,
      active_jobs: 0,
      max_workers: 2,
      total_tracked: 0,
      jobs: [],
    })
    sc.getProcessGuardStatus.mockResolvedValue({
      enabled: false,
      active: false,
      pid: null,
      crash_count: 0,
      restart_count: 0,
      last_error: null,
      worker_state: null,
      pending_restart: false,
    } as any)
    sc.getInferencePoolStatus.mockResolvedValue({ initialized: false } as any)
    vi.mocked(trainingController).list.mockResolvedValue([])
    vi.mocked(trainingController).getAutoTrainStatus.mockResolvedValue({ running: false } as any)
    vi.mocked(knowledgeController).stats.mockResolvedValue({ total_facts: 0 } as any)
    vi.mocked(knowledgeController).getAdapterStatus.mockResolvedValue({ has_adapter: false } as any)
    vi.mocked(benchmarkController).quality.mockResolvedValue({ count: 0, adapters: [] } as any)
    vi.mocked(benchmarkController).stats.mockResolvedValue({ total_runs: 0 } as any)
    vi.mocked(multimodalController).getDPOStatus.mockResolvedValue({
      status: 'idle',
      accepted_count: 0,
      rejected_count: 0,
    } as any)
    vi.mocked(multimodalController).getStatus.mockResolvedValue({ enabled: false } as any)
  })
  afterEach(() => {
    cleanup()
  })

  it('calls systemController on mount', async () => {
    const { systemController } = await import('@/lib/system-controller')
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(systemController.getDetailedHealth).toHaveBeenCalled()
    })
    await act(async () => {})
  })

  it('calls getMetrics on mount', async () => {
    const { systemController } = await import('@/lib/system-controller')
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(systemController.getMetrics).toHaveBeenCalled()
    })
    await act(async () => {})
  })

  it('calls getDisk on mount', async () => {
    const { systemController } = await import('@/lib/system-controller')
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(systemController.getDisk).toHaveBeenCalled()
    })
    await act(async () => {})
  })

  it('calls getInfo on mount', async () => {
    const { systemController } = await import('@/lib/system-controller')
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(systemController.getInfo).toHaveBeenCalled()
    })
    await act(async () => {})
  })

  it('loads training jobs', async () => {
    const { trainingController } = await import('@/lib/training-controller')
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(trainingController.list).toHaveBeenCalled()
    })
    await act(async () => {})
  })
})

describe('MonitoringPage — connection-status gating', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('does not re-poll when connectionStatus is disconnected', async () => {
    const { systemController } = await import('@/lib/system-controller')
    vi.mocked(systemController.getDetailedHealth).mockClear()
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(systemController.getDetailedHealth).toHaveBeenCalled()
    })
    const countAfterInitial = vi.mocked(systemController.getDetailedHealth).mock.calls.length
    await act(async () => {
      await new Promise((r) => setTimeout(r, 12000))
    })
    expect(vi.mocked(systemController.getDetailedHealth).mock.calls.length).toBe(countAfterInitial)
  })
})

describe('MonitoringPage — fetchAll failure handling', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
  })
  afterEach(() => {
    cleanup()
  })

  it('handles individual endpoint failure gracefully', async () => {
    const { systemController } = await import('@/lib/system-controller')
    vi.mocked(systemController.getDetailedHealth).mockRejectedValue(new Error('Network down'))
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(systemController.getDetailedHealth).toHaveBeenCalled()
    })
    await act(async () => {})
  })

  it('renders page structure even when all endpoints fail', async () => {
    const { systemController } = await import('@/lib/system-controller')
    vi.mocked(systemController.getDetailedHealth).mockRejectedValue(new Error('fail'))
    vi.mocked(systemController.getMetrics).mockRejectedValue(new Error('fail'))
    vi.mocked(systemController.getInfo).mockRejectedValue(new Error('fail'))
    vi.mocked(systemController.getDisk).mockRejectedValue(new Error('fail'))
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getAllByText(/system health/i).length).toBeGreaterThanOrEqual(1)
    })
    await act(async () => {})
  })

  it('keeps previously fetched data on partial failure', async () => {
    const { systemController } = await import('@/lib/system-controller')
    type Health = Awaited<ReturnType<typeof systemController.getDetailedHealth>>
    vi.mocked(systemController.getDetailedHealth).mockResolvedValue(
      mockDetailedHealth as unknown as Health,
    )
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByTestId('status-card')).toBeTruthy()
    })
    vi.mocked(systemController.getDetailedHealth).mockRejectedValue(new Error('fail'))
    await act(async () => {
      fireEvent.click(screen.getAllByText(/refresh/i)[0])
    })
    await waitFor(() => {
      expect(screen.getByTestId('status-card')).toBeTruthy()
      expect(screen.getAllByText(/error/i).length).toBeGreaterThanOrEqual(1)
    })
  })
})

describe('MonitoringPage — session inspector compose (card 20261101_154058)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
    // Earlier describes leave fetch mocks rejected — restore the happy path so
    // `loaded` flips and the compose gate renders.
    const sc = vi.mocked(systemController)
    sc.getDetailedHealth.mockResolvedValue(mockDetailedHealth as never)
    sc.getMetrics.mockResolvedValue({
      cpu_percent: 45,
      memory_percent: 62,
      memory_used_gb: 8,
      memory_total_gb: 16,
    } as never)
    sc.getInfo.mockResolvedValue({
      platform: 'linux',
      platform_release: '5.15',
      platform_version: '#1 SMP',
      architecture: 'x86_64',
      processor: 'Intel',
      cpu_count: 8,
    } as never)
    sc.getDisk.mockResolvedValue({
      total_gb: 500,
      used_gb: 275,
      free_gb: 225,
      percent: 55,
    } as never)
    sc.getExecutorStatus.mockResolvedValue({
      initialized: true,
      active_jobs: 0,
      max_workers: 2,
      total_tracked: 0,
      jobs: [],
    } as never)
    sc.getProcessGuardStatus.mockResolvedValue(null as never)
    sc.getInferencePoolStatus.mockResolvedValue(null as never)
    vi.mocked(sessionController.getInspector).mockResolvedValue({
      session: {
        id: 'ctx_abc',
        message_count: 2,
        messages: [
          { role: 'user', content: 'hello there' },
          { role: 'assistant', content: 'hi back' },
        ],
      },
      knowledge: { total_facts: 7, topics: ['ops'] },
      traits: {},
      modes: { personality: 'calm' },
      feedback: { total: 3, thumbs_up: 2, thumbs_down: 1 },
      workspace: {
        working_memory: [],
        semantic_keys: [],
        episodic_count: 0,
        sensory_buffer_size: 0,
        system_prompt: '',
      },
      elapsed_ms: 12,
    } as never)
    vi.mocked(sessionController.fetchMessages).mockResolvedValue([
      { role: 'user', content: 'hello there' },
      { role: 'assistant', content: 'hi back' },
    ] as never)
  })
  afterEach(() => {
    cleanup()
  })

  it('shows the load-session input without fetching on mount', async () => {
    render(<MonitoringPage />)
    await waitFor(() => {
      expect(screen.getByPlaceholderText('Enter session ID...')).toBeTruthy()
    })
    expect(sessionController.getInspector).not.toHaveBeenCalled()
    expect(sessionController.fetchMessages).not.toHaveBeenCalled()
  })

  it('inspect loads inspector stats and messages', async () => {
    render(<MonitoringPage />)
    const input = await screen.findByPlaceholderText('Enter session ID...')
    await act(async () => {
      fireEvent.change(input, { target: { value: 'ctx_abc' } })
    })
    const inspectBtn = screen.getByRole('button', { name: 'Inspect' })
    await act(async () => {
      fireEvent.click(inspectBtn)
    })
    await waitFor(() => {
      expect(sessionController.getInspector).toHaveBeenCalledWith('ctx_abc')
      expect(sessionController.fetchMessages).toHaveBeenCalledWith('ctx_abc')
    })
    await waitFor(() => {
      expect(screen.getByText('Knowledge Facts')).toBeTruthy()
      expect(screen.getByText('7')).toBeTruthy()
      expect(screen.getByText('hello there')).toBeTruthy()
      expect(screen.getByText('hi back')).toBeTruthy()
    })
  })

  it('inspect failure surfaces an error and shows no stats', async () => {
    const { extractErrorMessage } = await import('@/lib/error-utils')
    vi.mocked(extractErrorMessage).mockReturnValue('no such session')
    vi.mocked(sessionController.getInspector).mockRejectedValue(new Error('no such session'))
    render(<MonitoringPage />)
    const input = await screen.findByPlaceholderText('Enter session ID...')
    await act(async () => {
      fireEvent.change(input, { target: { value: 'ctx_missing' } })
    })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Inspect' }))
    })
    await waitFor(() => {
      expect(sessionController.getInspector).toHaveBeenCalledWith('ctx_missing')
    })
    await waitFor(() => {
      expect(screen.queryByText('Knowledge Facts')).toBeNull()
      expect(screen.getByText(/no such session/i)).toBeTruthy()
    })
  })
})

describe('MonitoringPage — operator system view (card 20261205_115354)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockUseLiveStatus.connectionStatus = 'disconnected'
    mockUseLiveStatus.health = null
    // Happy-path restore: earlier describes leave fetch mocks rejected.
    const sc = vi.mocked(systemController)
    sc.getDetailedHealth.mockResolvedValue(mockDetailedHealth as never)
    sc.getMetrics.mockResolvedValue({
      cpu_percent: 45,
      memory_percent: 62,
      memory_used_gb: 8,
      memory_total_gb: 16,
    } as never)
    sc.getInfo.mockResolvedValue({
      platform: 'linux',
      platform_release: '5.15',
      platform_version: '#1 SMP',
      architecture: 'x86_64',
      processor: 'Intel',
      cpu_count: 8,
    } as never)
    sc.getDisk.mockResolvedValue({
      total_gb: 500,
      used_gb: 275,
      free_gb: 225,
      percent: 55,
    } as never)
    // Executor lane: 1 of 4 workers busy, 3 jobs tracked.
    sc.getExecutorStatus.mockResolvedValue({
      initialized: true,
      active_jobs: 1,
      max_workers: 4,
      total_tracked: 3,
      jobs: [],
    } as never)
    sc.getProcessGuardStatus.mockResolvedValue(null as never)
    sc.getInferencePoolStatus.mockResolvedValue(null as never)
    vi.mocked(trainingController.list).mockResolvedValue([])
    vi.mocked(trainingController).getAutoTrainStatus.mockResolvedValue(null as never)
    vi.mocked(knowledgeController).stats.mockResolvedValue(null as never)
    vi.mocked(knowledgeController).getAdapterStatus.mockResolvedValue(null as never)
    vi.mocked(benchmarkController).quality.mockResolvedValue(null as never)
    vi.mocked(benchmarkController).stats.mockResolvedValue(null as never)
    vi.mocked(multimodalController).getDPOStatus.mockResolvedValue(null as never)
    vi.mocked(multimodalController).getStatus.mockResolvedValue(null as never)
  })
  afterEach(() => {
    cleanup()
  })

  it('shows executor, inference and cache values in one summary', async () => {
    render(<MonitoringPage />)
    const summary = await screen.findByTestId('operator-summary')
    // Three lanes, each labelled.
    expect(within(summary).getByText('Executor')).toBeTruthy()
    expect(within(summary).getByText('Inference')).toBeTruthy()
    expect(within(summary).getByText('Cache')).toBeTruthy()
    // Executor: 1/4 active, 3 tracked.
    expect(within(summary).getByText('1/4 active')).toBeTruthy()
    expect(within(summary).getByText('Tracked')).toBeTruthy()
    expect(within(summary).getByText('3')).toBeTruthy()
    // Inference: idle at 0.0/min (no live health in this harness).
    expect(within(summary).getByText('0.0/min')).toBeTruthy()
    expect(within(summary).getByText('idle')).toBeTruthy()
    // Cache: kv_sessions {enabled, active_sessions:3, cached_tokens:120}.
    expect(within(summary).getByText('3 sessions')).toBeTruthy()
    expect(within(summary).getByText('120 tok')).toBeTruthy()
  })

  it('keeps the raw executor & cache detail collapsed by default', async () => {
    render(<MonitoringPage />)
    await screen.findByTestId('operator-summary')
    // Wait for the executor lane to resolve — the summary tile is the signal.
    await screen.findByText('1/4 active')

    const summaryHeading = screen.getByText('Executor & cache (raw)')
    const trigger = summaryHeading.closest('button[aria-expanded]') as HTMLButtonElement
    expect(trigger).toBeTruthy()
    expect(trigger.getAttribute('aria-expanded')).toBe('false')

    // One click away: expanding the fold reveals the raw components.
    fireEvent.click(trigger)
    expect(trigger.getAttribute('aria-expanded')).toBe('true')
    // The raw components are mocked to test-id divs in this file (lines 260-265).
    expect(screen.getByTestId('executor-pool')).toBeTruthy()
    expect(screen.getByTestId('kv-cache-card')).toBeTruthy()
  })
})

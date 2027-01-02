'use client'
import { notify } from '@/lib/notify'
export const dynamic = 'force-dynamic'

import { useState, useEffect, useCallback, useRef } from 'react'
import { PageContainer } from '@/components/composed/PageContainer'
import { PageActions, PageActionsPrimary, PageActionsSecondary, PageActionsTrailing } from '@/components/composed/PageActions'
import { Card, CardContent, FoldSection } from '@sloughgpt/strui'
import { Button, Switch } from '@sloughgpt/strui'
import { Skeleton } from '@sloughgpt/strui'
import { StatusBanner } from '@/components/composed/StatusBanner'
import { extractErrorMessage } from '@/lib/error-utils'
import {
  systemController,
  type DetailedHealth,
  type SystemMetrics,
  type SystemInfo,
  type DiskUsage,
  type GPUInfo,
  type BatteryInfo,
  type ExecutorStatus,
  type ServicesHealth,
} from '@/lib/system-controller'
import { trainingController, type TrainingJob } from '@/lib/training-controller'
import { knowledgeController } from '@/lib/knowledge-controller'
import { benchmarkController } from '@/lib/benchmark-controller'
import { multimodalController } from '@/lib/controllers'
import type { AutoTrainStatus } from '@/lib/training-controller'
import dynamicNext from '@/vite/next-compat/dynamic'
import { useLiveStatus } from '@/hooks/useLiveStatus'
import { downloadJson } from '@/lib/download-utils'
import { todayDateString, getJsonItem, setJsonItem } from '@/lib/format-bytes'
import { SystemStatusCard } from '@/components/monitoring/SystemStatusCard'
import { DiagnosticsCard } from '@/components/monitoring/DiagnosticsCard'
import { TrafficCard } from '@/components/monitoring/TrafficCard'
import { ModelMetricsCard } from '@/components/monitoring/ModelMetricsCard'
import { PathLatenciesCard } from '@/components/monitoring/PathLatenciesCard'
import { ServerErrorsCard } from '@/components/monitoring/ServerErrorsCard'
import { SessionLoadCard } from '@/components/session/SessionLoadCard'
import { SessionInspectorGrid } from '@/components/session/SessionInspectorGrid'
import { SessionMessages } from '@/components/session/SessionMessages'
import { sessionController, type SessionInspector } from '@/lib/session-controller'
import { ModelEventsCard } from '@/components/monitoring/ModelEventsCard'
import { ActionHistoryCard } from '@/components/monitoring/ActionHistoryCard'
import { RateViolationsCard } from '@/components/monitoring/RateViolationsCard'
import { ResourceCard } from '@/components/monitoring/ResourceCard'
import { LatencyCard } from '@/components/monitoring/LatencyCard'
import { InferencePoolCard } from '@/components/monitoring/InferencePoolCard'
import { AlertPanel } from '@/components/monitoring/AlertPanel'
import { KnowledgeCard } from '@/components/monitoring/KnowledgeCard'
import { AutoTrainCard } from '@/components/monitoring/AutoTrainCard'
import { QualityCard } from '@/components/monitoring/QualityCard'
import { FeedbackCard } from '@/components/monitoring/FeedbackCard'
import { TrainingHistory } from '@/components/monitoring/TrainingHistory'
import { ExecutorPool } from '@/components/monitoring/ExecutorPool'
import { ProcessCard } from '@/components/monitoring/ProcessCard'
import { KVCacheCard } from '@/components/monitoring/KVCacheCard'
import { OperatorSummaryCard } from '@/components/monitoring/OperatorSummaryCard'
import {
  GpuCard,
  DiskCard,
  ServerInfoCard,
  BatteryCard,
} from '@/components/monitoring/SystemInfoCards'
import { WorkflowCard } from '@/components/monitoring/WorkflowCard'
import { TestRunsCard } from '@/components/monitoring/TestRunsCard'
import { ActivityTicker, ErrorList } from '@/components/ActivityTicker'
import { OutputCard } from '@/components/OutputCard'
// Module scope: `addToast` must keep a stable identity — it sits in
// useCallback/useEffect dependency arrays, and a per-render arrow would
// re-fire those effects on every render.
const addToast = (message: string, type?: string) =>
  notify.toast(message, { type: type as 'success' | 'error' | 'info' })

const POLL_INTERVAL_MS = 5000
const POLL_MAX_BACKOFF_MS = 60_000
const MAX_ALERT_HISTORY = 20

const SystemChart = dynamicNext(
  () => import('@/components/monitoring/SystemChart').then((m) => m.SystemChart),
  {
    ssr: false,
    loading: () => <Skeleton className="h-40 w-full rounded-lg" />,
  },
)

const TrendChart = dynamicNext(
  () => import('@/components/monitoring/TrendChart').then((m) => m.TrendChart),
  {
    ssr: false,
    loading: () => <Skeleton className="h-40 w-full rounded-lg" />,
  },
)

export default function SystemHealthPage() {
  const { health: liveHealth, connectionStatus } = useLiveStatus()
  const [detailed, setDetailed] = useState<DetailedHealth | null>(null)
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null)
  const [info, setInfo] = useState<SystemInfo | null>(null)
  const [disk, setDisk] = useState<DiskUsage | null>(null)
  const [battery, setBattery] = useState<BatteryInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [autoRefresh, setAutoRefresh] = useState(true)
  const [knowledgeStats, setKnowledgeStats] = useState<{
    total_items: number
    topic_count: number
    avg_importance: number
    searchable: boolean
  } | null>(null)
  const [adapterStatus, setAdapterStatus] = useState<{
    adapter_exists: boolean
    fact_count: number
    total_facts_available: number
  } | null>(null)
  const [benchQuality, setBenchQuality] = useState<{
    status: string
    total_responses: number
    coherence_score: number
    quality_score: number
    repetition_rate: number
    avg_length: number
    empty_rate: number
  } | null>(null)
  const [benchStats, setBenchStats] = useState<{
    total: number
    avg_tokens: number
    models: string[]
  } | null>(null)
  const [lastUpdated, setLastUpdated] = useState<string | null>(null)
  const [chartHistory, setChartHistory] = useState<
    Array<{ time: string; cpu: number; mem: number; tokens?: number; latency?: number }>
  >([])
  const [dpoStatus, setDpoStatus] = useState<{
    status: string
    last_run: string | null
    accepted_count: number
    rejected_count: number
    result: {
      perplexity_delta?: number
      bleu_delta?: number
      verdict?: string
      report_path?: string
    } | null
  } | null>(null)
  const [dpoRunning, setDpoRunning] = useState(false)
  const [visualStatus, setVisualStatus] = useState<{
    visual_loaded: boolean
    training: { status: string }
  } | null>(null)
  const [executorStatus, setExecutorStatus] = useState<ExecutorStatus | null>(null)
  const [autoTrainStatus, setAutoTrainStatus] = useState<AutoTrainStatus | null>(null)
  const [trainingJobs, setTrainingJobs] = useState<TrainingJob[]>([])
  const [servicesHealth, setServicesHealth] = useState<ServicesHealth | null>(null)
  const MAX_HISTORY = 30
  const [inferenceRate, setInferenceRate] = useState<number>(0)
  const prevInferenceRef = useRef<{ count: number; time: number } | null>(null)
  const [cpuThreshold, setCpuThreshold] = useState(80)
  const [memThreshold, setMemThreshold] = useState(80)
  const [alerts, setAlerts] = useState<Array<{ time: string; type: string; value: number }>>([])
  const alertsRef = useRef<Array<{ time: string; type: string; value: number }>>([])
  const prevCpuOverRef = useRef(false)
  const prevMemOverRef = useRef(false)
  // Session inspector compose (card 20261101_154058) — explicit loading boolean,
  // fetch only on the operator's Inspect action, never on mount.
  const [sessionId, setSessionId] = useState('')
  const [sessionInspector, setSessionInspector] = useState<SessionInspector | null>(null)
  const [sessionMessages, setSessionMessages] = useState<Array<{ role: string; content: string }>>(
    [],
  )
  const [sessionLoading, setSessionLoading] = useState(false)
  const [sessionError, setSessionError] = useState<string | null>(null)
  const [sessionRegenerating, setSessionRegenerating] = useState(false)

  const handleSessionInspect = useCallback(async () => {
    const id = sessionId.trim()
    if (!id) return
    setSessionLoading(true)
    setSessionError(null)
    try {
      const [inspector, messages] = await Promise.all([
        sessionController.getInspector(id),
        sessionController.fetchMessages(id),
      ])
      setSessionInspector(inspector)
      setSessionMessages(messages)
    } catch (e) {
      setSessionInspector(null)
      setSessionMessages([])
      setSessionError(extractErrorMessage(e, 'Failed to load session'))
    } finally {
      setSessionLoading(false)
    }
  }, [sessionId])

  const handleSessionRegenerate = useCallback(async () => {
    const id = sessionId.trim()
    if (!id) return
    setSessionRegenerating(true)
    setSessionError(null)
    try {
      await sessionController.regenerate(id)
      addToast('Session response regeneration requested', 'success')
    } catch (e) {
      setSessionError(extractErrorMessage(e, 'Could not regenerate session response'))
    } finally {
      setSessionRegenerating(false)
    }
  }, [sessionId])

  useEffect(() => {
    let cancelled = false
    getJsonItem<Record<string, number>>('sloughgpt-monitoring-thresholds', {}).then((t) => {
      if (!cancelled) {
        if (t.cpu != null) setCpuThreshold(t.cpu)
        if (t.mem != null) setMemThreshold(t.mem)
      }
    })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    setJsonItem('sloughgpt-monitoring-thresholds', { cpu: cpuThreshold, mem: memThreshold }).catch(
      () => {},
    )
  }, [cpuThreshold, memThreshold])

  const handleBatteryLimit = useCallback(async (percent: number) => {
    try {
      const result = await systemController.setBatteryLimit(percent)
      const next = await systemController.getBattery().catch(() => null)
      if (next) setBattery(next)
      notify.toast(result.reason, { type: result.applied ? 'success' : 'error' })
    } catch (e: unknown) {
      notify.toast(extractErrorMessage(e, 'Could not change the charge cap'), { type: 'error' })
    }
  }, [])

  const handleBatteryPolicy = useCallback(async (enabled: boolean) => {
    try {
      const result = await systemController.setBatteryPolicy({ enabled })
      if (!result.ok) {
        notify.toast(result.error || 'Could not update the charge policy', { type: 'error' })
        return
      }
      const next = await systemController.getBattery().catch(() => null)
      if (next) setBattery(next)
      notify.toast(result.policy.enabled ? 'Battery management on' : 'Battery management off', {
        type: 'success',
      })
    } catch (e: unknown) {
      notify.toast(extractErrorMessage(e, 'Could not update the charge policy'), { type: 'error' })
    }
  }, [])

  const fetchAll = useCallback(async (showRefreshing = false): Promise<boolean> => {
    if (showRefreshing) setRefreshing(true)
    setError(null)
    try {
      // Critical endpoint — failure means the page cannot render.
      const d = await systemController.getDetailedHealth()
      setDetailed(d)

      // Non-critical endpoints — each degrades independently on failure.
      const [m, i, di, bt, ks, as_, bq, bs, dsRes, vs, ex, at, tj] = await Promise.all([
        systemController.getMetrics().catch(() => null),
        systemController.getInfo().catch(() => null),
        systemController.getDisk().catch(() => null),
        systemController.getBattery().catch(() => null),
        knowledgeController.stats().catch(() => null),
        knowledgeController.getAdapterStatus().catch(() => null),
        benchmarkController.quality().catch(() => null),
        benchmarkController.stats().catch(() => null),
        multimodalController.getDPOStatus().catch(() => null),
        multimodalController.getStatus().catch(() => null),
        systemController.getExecutorStatus().catch(() => null),
        trainingController.getAutoTrainStatus().catch(() => null),
        trainingController.list().catch(() => []),
      ])
      if (m != null) setMetrics(m)
      if (i != null) setInfo(i)
      if (di != null) setDisk(di)
      if (bt != null) setBattery(bt)
      if (ks != null) setKnowledgeStats(ks)
      if (as_ != null) setAdapterStatus(as_)
      if (bq && 'coherence_score' in bq) {
        setBenchQuality(
          bq as {
            status: string
            total_responses: number
            coherence_score: number
            quality_score: number
            repetition_rate: number
            avg_length: number
            empty_rate: number
          },
        )
      }
      if (bs != null)
        setBenchStats(bs as { total: number; avg_tokens: number; models: string[] } | null)
      if (dsRes != null) setDpoStatus(dsRes as typeof dpoStatus)
      if (vs != null)
        setVisualStatus({
          visual_loaded: vs.engine.vision_model != null,
          training: { status: vs.engine.status },
        })
      if (ex != null) setExecutorStatus(ex)
      if (at != null) setAutoTrainStatus(at)
      if (Array.isArray(tj)) setTrainingJobs(tj)
      const sh = await systemController.getServicesHealth().catch(() => null)
      if (sh != null) setServicesHealth(sh)
      setLastUpdated(new Date().toLocaleTimeString())
      return true
    } catch (e: unknown) {
      setError(extractErrorMessage(e, 'Failed to load system health'))
      return false
    } finally {
      if (showRefreshing) setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    fetchAll()
  }, [fetchAll])

  useEffect(() => {
    if ('Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission()
    }
  }, [])

  const loaded = detailed !== null
  // Raw executor/cache detail moved behind one collapsed fold — Jon reads the
  // summary first, drills in only when a lane looks wrong.
  const showRawExecutor = executorStatus?.initialized === true
  const showRawCache = detailed?.kv_sessions?.enabled === true

  useEffect(() => {
    if (!liveHealth || !loaded) return
    const cpu = liveHealth.cpu_percent ?? 0
    const mem = liveHealth.memory_percent ?? 0
    const now = new Date().toLocaleTimeString()
    setLastUpdated(now)
    const cpuOver = cpu > cpuThreshold
    if (cpuOver && !prevCpuOverRef.current) {
      const alert = { time: now, type: 'CPU', value: cpu }
      alertsRef.current = [alert, ...alertsRef.current.slice(0, MAX_ALERT_HISTORY - 1)]
      setAlerts(alertsRef.current)
      if (Notification.permission === 'granted') {
        new Notification('High CPU Usage', {
          body: `CPU at ${cpu.toFixed(0)}% (threshold: ${cpuThreshold}%)`,
          icon: '/favicon.svg',
        })
      }
    }
    prevCpuOverRef.current = cpuOver
    const memOver = mem > memThreshold
    if (memOver && !prevMemOverRef.current) {
      const alert = { time: now, type: 'Memory', value: mem }
      alertsRef.current = [alert, ...alertsRef.current.slice(0, MAX_ALERT_HISTORY - 1)]
      setAlerts(alertsRef.current)
      if (Notification.permission === 'granted') {
        new Notification('High Memory Usage', {
          body: `Memory at ${mem.toFixed(0)}% (threshold: ${memThreshold}%)`,
          icon: '/favicon.svg',
        })
      }
    }
    prevMemOverRef.current = memOver
    setChartHistory((prev) => {
      const next = [
        ...prev,
        {
          time: now,
          cpu,
          mem,
          tokens: liveHealth.tokens_per_sec ?? 0,
          latency: liveHealth.avg_latency_ms ?? 0,
        },
      ]
      if (next.length > MAX_HISTORY) next.shift()
      return next
    })
  }, [liveHealth, loaded, cpuThreshold, memThreshold])

  useEffect(() => {
    if (!liveHealth) return
    const now = Date.now()
    const count = liveHealth.inference_count ?? 0
    const prev = prevInferenceRef.current
    if (prev) {
      const elapsed = (now - prev.time) / 1000
      if (elapsed > 0) {
        const rate = ((count - prev.count) / elapsed) * 60
        setInferenceRate(Math.max(0, rate))
      }
    }
    prevInferenceRef.current = { count, time: now }
  }, [liveHealth])

  useEffect(() => {
    if (!loaded || !autoRefresh) return
    if (connectionStatus !== 'connected') return
    let failures = 0
    let timer: ReturnType<typeof setTimeout> | null = null
    let generation = 0
    let fetching = false

    const run = async (gen: number) => {
      if (fetching) return
      if (document.hidden) return
      fetching = true
      const ok = await fetchAll()
      fetching = false
      if (gen !== generation) return
      failures = ok ? 0 : failures + 1
      const delay = Math.min(POLL_INTERVAL_MS * Math.pow(2, failures), POLL_MAX_BACKOFF_MS)
      timer = setTimeout(() => tick(), delay)
    }

    const tick = () => {
      const gen = ++generation
      if (timer !== null) {
        clearTimeout(timer)
        timer = null
      }
      run(gen)
    }

    const onVisible = () => {
      if (document.hidden || !autoRefresh) return
      failures = 0
      tick()
    }

    document.addEventListener('visibilitychange', onVisible)
    run(0)

    return () => {
      generation++
      if (timer !== null) clearTimeout(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [loaded, fetchAll, autoRefresh, connectionStatus])

  const handleExportReport = () => {
    const report = {
      timestamp: new Date().toISOString(),
      api_health: liveHealth,
      connection_status: connectionStatus,
      detailed_health: detailed,
      system_metrics: metrics,
      system_info: info,
      disk_usage: disk,
      knowledge_stats: knowledgeStats,
      adapter_status: adapterStatus,
      benchmark_quality: benchQuality,
      training_jobs: trainingJobs,
      dpo_status: dpoStatus,
      executor_status: executorStatus,
      visual_status: visualStatus,
    }
    downloadJson(
      report,
      `system-report-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json`,
    )
  }

  const handleExportHistory = () => {
    if (chartHistory.length === 0) return
    downloadJson(chartHistory, `system-history-${todayDateString()}.json`)
  }

  const headerRight = (
    <PageActions>
      <PageActionsSecondary>
        <>
          {lastUpdated && (
            <span className="text-[11px] text-muted-foreground hidden sm:inline font-mono">
              Updated {lastUpdated}
            </span>
          )}
          <div className="flex items-center gap-1.5">
            <label className="text-xs text-muted-foreground">Auto</label>
            <Switch checked={autoRefresh} onCheckedChange={setAutoRefresh} className="scale-75" />
          </div>
        </>
      </PageActionsSecondary>
      <PageActionsPrimary>
        <>
          <Button variant="outline" size="sm" onClick={handleExportReport} disabled={!loaded}>
            Export
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => fetchAll(true)}
            disabled={refreshing || !loaded}
          >
            {refreshing ? 'Refreshing...' : 'Refresh'}
          </Button>
        </>
      </PageActionsPrimary>
    </PageActions>
  )

  return (
    <PageContainer title="System Health" headerRight={headerRight}>
      {/* Loading: skeleton matching actual 3-card layout */}
      {!loaded && !error && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {/* Status card skeleton: 2x4 KPI grid */}
          <Card className="p-3">
            <Skeleton className="h-3 w-12 mb-2" />
            <CardContent className="p-0">
              <div className="grid grid-cols-2 gap-3">
                {[1, 2, 3, 4, 5, 6, 7, 8].map((i) => (
                  <div key={i} className="space-y-1">
                    <Skeleton className="h-2 w-10" />
                    <Skeleton className="h-4 w-16" />
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
          {/* Resources card skeleton: 2x2 KPI grid + text line */}
          <Card className="p-3">
            <Skeleton className="h-3 w-16 mb-2" />
            <CardContent className="p-0">
              <div className="grid grid-cols-2 gap-3">
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="space-y-1">
                    <Skeleton className="h-2 w-12" />
                    <Skeleton className="h-4 w-12" />
                  </div>
                ))}
              </div>
              <Skeleton className="h-2 w-32 mx-auto mt-2" />
            </CardContent>
          </Card>
          {/* Alert thresholds skeleton: 2 sliders + alerts list */}
          <Card className="p-3">
            <div className="flex items-center justify-between mb-2">
              <Skeleton className="h-3 w-28" />
              <Skeleton className="h-2 w-20" />
            </div>
            <CardContent className="p-0 space-y-3">
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Skeleton className="h-2 w-8" />
                  <Skeleton className="h-2 w-8" />
                </div>
                <Skeleton className="h-1.5 w-full rounded-full" />
              </div>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Skeleton className="h-2 w-8" />
                  <Skeleton className="h-2 w-8" />
                </div>
                <Skeleton className="h-1.5 w-full rounded-full" />
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Error: fetch failed — show message with retry */}
      {!loaded && error && (
        <StatusBanner
          variant="error"
          message={error}
          dismissible={false}
          onRetry={() => fetchAll(true)}
        />
      )}

      {/* Row 1: Status + Resources + Alerts — essential overview */}
      {loaded && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <SystemStatusCard
            liveHealth={liveHealth}
            detailed={detailed}
            connectionStatus={connectionStatus}
            inferenceRate={inferenceRate}
            loaded={loaded}
          />
          <ResourceCard
            liveHealth={liveHealth}
            metrics={metrics}
            detailed={detailed}
            cpuThreshold={cpuThreshold}
            memThreshold={memThreshold}
            loaded={loaded}
          />
          <AlertPanel
            cpuThreshold={cpuThreshold}
            memThreshold={memThreshold}
            onCpuThresholdChange={setCpuThreshold}
            onMemThresholdChange={setMemThreshold}
            alerts={alerts}
          />
        </div>
      )}

      {/* Operator system view — Jon's shared-hardware summary: executor,
          inference and cache in one glance. Raw detail stays collapsed below. */}
      {loaded && (
        <OperatorSummaryCard
          executorStatus={executorStatus}
          inferenceRate={inferenceRate}
          isInferencing={detailed?.inference?.is_inferencing ?? false}
          kvSessions={detailed?.kv_sessions}
        />
      )}

      {/* Raw executor & cache components — collapsed by default, one click away. */}
      {loaded && (showRawExecutor || showRawCache) && (
        <FoldSection heading="Executor & cache (raw)" defaultOpen={false}>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {showRawExecutor && executorStatus && (
              <ExecutorPool status={executorStatus} onRefresh={fetchAll} />
            )}
            {showRawCache && detailed?.kv_sessions?.enabled && (
              <KVCacheCard kvSessions={detailed.kv_sessions} />
            )}
          </div>
        </FoldSection>
      )}

      {/* Row 2: Server errors — always visible */}
      {loaded && <ServerErrorsCard liveHealth={liveHealth} />}

      {/* Persistent action history — what happened while you were away
          (card 20261115_133512): local notifications + the API's durable log. */}
      {loaded && <ActionHistoryCard />}

      {/* Test-run summaries from the stored artifacts (card 20261111_110106) */}
      {loaded && <TestRunsCard />}

      {/* Session inspector (folded from the old /session page, card 20261101_154058) */}
      {loaded && (
        <FoldSection heading="Session Inspector">
          <div className="space-y-3">
            <SessionLoadCard
              sessionId={sessionId}
              loading={sessionLoading}
              regenerating={sessionRegenerating}
              onSessionIdChange={setSessionId}
              onInspect={() => void handleSessionInspect()}
              onRegenerate={() => void handleSessionRegenerate()}
            />
            {sessionError && <span className="block text-xs text-destructive-text">{sessionError}</span>}
            {sessionInspector && (
              <SessionInspectorGrid
                stats={{
                  messages: sessionInspector.session.message_count,
                  knowledgeFacts: sessionInspector.knowledge.total_facts,
                  feedback: sessionInspector.feedback.total,
                  elapsedMs: sessionInspector.elapsed_ms,
                  episodicCount: sessionInspector.workspace.episodic_count,
                  sensoryBufferSize: sessionInspector.workspace.sensory_buffer_size,
                  workingMemory: sessionInspector.workspace.working_memory,
                  semanticKeys: sessionInspector.workspace.semantic_keys,
                  systemPrompt: sessionInspector.workspace.system_prompt,
                }}
                modes={sessionInspector.modes}
                traits={sessionInspector.traits}
              />
            )}
            {sessionInspector && <SessionMessages messages={sessionMessages} />}
          </div>
        </FoldSection>
      )}

      {/* Row 3: Health & memory trend — always visible */}
      {loaded && (
        <Card className="p-4">
          <span className="sl-label mb-2">
            Health &amp; memory trend
          </span>
          <CardContent className="p-0">
            <div className="h-40">
              <TrendChart liveHealth={liveHealth} />
            </div>
          </CardContent>
        </Card>
      )}

      {/* Collapsible: Diagnostics (SSE-driven real-time data) */}
      {loaded && (
        <FoldSection heading="Diagnostics">
          <div className="space-y-3">
            <DiagnosticsCard liveHealth={liveHealth} />
            <TrafficCard liveHealth={liveHealth} />
            <ModelMetricsCard liveHealth={liveHealth} />
            <PathLatenciesCard liveHealth={liveHealth} />
            <ModelEventsCard liveHealth={liveHealth} />
            <RateViolationsCard liveHealth={liveHealth} />
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <LatencyCard liveHealth={liveHealth} />
              <ProcessCard detailed={detailed} />
            </div>
          </div>
        </FoldSection>
      )}

      {/* Collapsible: Training & Quality */}
      {loaded && (
        <FoldSection heading="Training &amp; Quality">
          <div className="space-y-3">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {autoTrainStatus && <AutoTrainCard status={autoTrainStatus} />}
              <WorkflowCard onRefresh={fetchAll} />
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {benchQuality && <QualityCard quality={benchQuality} stats={benchStats} />}
              <FeedbackCard
                dpoStatus={dpoStatus}
                visualStatus={visualStatus}
                dpoRunning={dpoRunning}
                onDpoRunningChange={setDpoRunning}
                onRefresh={fetchAll}
              />
            </div>
            {(trainingJobs.length > 0 || (executorStatus && executorStatus.initialized)) && (
              <TrainingHistory
                jobs={trainingJobs}
                onRecovered={() => {
                  void fetchAll()
                }}
              />
            )}
          </div>
        </FoldSection>
      )}

      {/* Collapsible: System Info */}
      {loaded && (
        <FoldSection heading="System Info" defaultOpen={false}>
          <div className="space-y-3">
            <KnowledgeCard
              knowledgeStats={knowledgeStats}
              adapterStatus={adapterStatus}
              loaded={loaded}
            />
            {servicesHealth && (
              <Card className="p-4">
                <div className="flex items-center gap-2 mb-3">
                  <div
                    className={`h-2 w-2 rounded-full ${servicesHealth.status === 'healthy' ? 'bg-success' : 'bg-warning'}`}
                  />
                  <span className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                    Services Health
                  </span>
                </div>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                  {Object.entries(servicesHealth.services).map(([name, svc]) => (
                    <div key={name} className="flex items-center gap-2 text-sm">
                      <div
                        className={`h-1.5 w-1.5 rounded-full ${svc.status === 'ok' ? 'bg-success' : 'bg-destructive'}`}
                      />
                      <span className="capitalize">{name}</span>
                    </div>
                  ))}
                </div>
              </Card>
            )}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <GpuCard gpu={detailed?.gpu as GPUInfo | undefined} />
              <DiskCard disk={disk ?? undefined} />
              <BatteryCard
                battery={battery ?? undefined}
                onSetLimit={handleBatteryLimit}
                onTogglePolicy={handleBatteryPolicy}
              />
              <ServerInfoCard info={info ?? undefined} />
            </div>
            <InferencePoolCard onRefresh={fetchAll} />
            {chartHistory.length > 1 && (
              <Card className="p-4">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                    Real-time chart
                  </span>
                  <button
                    onClick={handleExportHistory}
                    className="text-xs text-muted-foreground hover:text-primary transition-colors"
                    aria-label="Export history"
                  >
                    Export
                  </button>
                </div>
                <CardContent className="p-0">
                  <div
                    className="h-48"
                    role="img"
                    aria-label="CPU and memory usage chart over time"
                  >
                    <SystemChart data={chartHistory} />
                  </div>
                </CardContent>
              </Card>
            )}
          </div>
        </FoldSection>
      )}

      {/* Collapsible: Server Output & Activity */}
      {loaded && (
        <FoldSection heading="Server Output" defaultOpen={false}>
          <div className="space-y-3">
            <OutputCard compact />
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="md:col-span-2">
                <ActivityTicker />
              </div>
              <Card className="p-4">
                <span className="sl-label mb-2">
                  Errors
                </span>
                <CardContent className="p-0 max-h-[200px] overflow-y-auto">
                  <ErrorList />
                </CardContent>
              </Card>
            </div>
          </div>
        </FoldSection>
      )}
    </PageContainer>
  )
}

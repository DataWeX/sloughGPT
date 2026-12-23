'use client'
import { notify } from '@/lib/notify'
export const dynamic = 'force-dynamic'

import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from '@/vite/next-compat/navigation'
import Link from '@/vite/next-compat/link'
import { PageContainer } from '@/components/PageContainer'
import { Button, FoldSection, KpiGrid, SectionHeader, StatCard, StatusDot } from '@sloughgpt/strui'
import { PageSection } from '@/components/composed/PageSection'
import { datasetController } from '@/lib/controllers'
import { trainingJobsController } from '@/lib/training-controller'
import { useTrainingForm } from '@/hooks/useTrainingForm'
import { TestModelDialog } from '@/components/training/TestModelDialog'
import { useApiReady } from '@/hooks/useLiveStatus'
import { useTrainingSession } from '@/hooks/useTrainingSession'
import { useTrainingDatasets } from '@/hooks/useTrainingDatasets'
import { useTrainingCheckpoints } from '@/hooks/useTrainingCheckpoints'
import { useTestDialog } from '@/hooks/useTestDialog'
import { TrainingPipeline } from '@/components/training/TrainingPipeline'
import { TrainingModeChoice } from '@/components/training/TrainingModeChoice'
import { LiveFeedStream } from '@/components/training/LiveFeedStream'
import { QuickTrainCard } from '@/components/training/QuickTrainCard'
import { StopTrainingButton } from '@/components/training/StopTrainingButton'
import { useRefreshShortcut } from '@/hooks/useRefreshShortcut'

export default function TrainingPage() {
  const searchParams = useSearchParams()
  const initialLoadDone = useRef(false)
  // Typed adapter: this page threads `addToast` into hooks/props that take
  // the legacy (message, type?) shape — one place, over the notify facade.
  const addToast = (message: string, type?: string) =>
    notify.toast(message, { type: type as 'success' | 'error' | 'info' })
  const session = useTrainingSession()
  const datasets = useTrainingDatasets(addToast)
  const checkpoints = useTrainingCheckpoints()
  const test = useTestDialog()
  const [pipelineStep, setPipelineStep] = useState<'data' | 'configure' | 'train' | 'results'>(
    'data',
  )
  const [completedSteps, setCompletedSteps] = useState<
    Set<'data' | 'configure' | 'train' | 'results'>
  >(new Set())

  const form = useTrainingForm(datasets, session, checkpoints, addToast)
  useRefreshShortcut(() => {
    void datasets.fetchDatasets()
    void checkpoints.fetchCheckpoints()
    void checkpoints.fetchJobs()
  })

  // Pause checkpoint polling when page is hidden
  const visibilityRef = useRef<boolean>(true)
  const ready = useApiReady()
  const tickRef = useRef<() => void>(() => {})
  // Checkpoints only change while a job is saving — so the tick polls them on
  // the running cadence plus ONE tick after the last running tick (the final
  // save can land just before the job flips out of 'running'). An idle page
  // polls nothing: mount fetch + the Refresh shortcut + post-action fetches
  // cover every other refresh need (card 20261119_110913 — the unconditional
  // 10s poll was pure co-tenant noise: 26 checkpoint errors in the /training
  // capture). Jobs keep their existing cadence (while running only).
  const hadRunningRef = useRef(false)
  tickRef.current = () => {
    if (!visibilityRef.current) return
    const hasRunning = form.allJobs.some((j) => j.status === 'running')
    if (hasRunning || hadRunningRef.current) {
      void checkpoints.fetchCheckpoints()
      if (hasRunning) void checkpoints.fetchJobs()
    }
    hadRunningRef.current = hasRunning
  }
  useEffect(() => {
    if (!ready) return
    const onVisibility = () => {
      visibilityRef.current = !document.hidden
    }
    document.addEventListener('visibilitychange', onVisibility)
    const id = setInterval(() => tickRef.current(), 10000)
    return () => {
      clearInterval(id)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [ready])

  useEffect(() => {
    void datasets.fetchDatasets()
    void checkpoints.fetchCheckpoints()
    void checkpoints.fetchJobs()
    const urlDataset = searchParams.get('dataset')
    if (urlDataset) {
      datasets.setSelectedDataset(urlDataset)
    } else if (!initialLoadDone.current && datasets.datasets.length > 0) {
      initialLoadDone.current = true
      datasets.setSelectedDataset(datasets.datasets[0].id)
    }
  }, [searchParams])

  useEffect(() => {
    let active = true
    if (datasets.selectedDataset && form.inputMode === 'dataset') {
      datasetController
        .preview(datasets.selectedDataset, 3)
        .then((preview) => {
          if (active) datasets.setDatasetPreview(preview)
        })
        .catch(() => {
          if (active) datasets.setDatasetPreview(null)
        })
    } else {
      datasets.setDatasetPreview(null)
    }
    return () => {
      active = false
    }
  }, [datasets.selectedDataset, form.inputMode])

  // Browser notification on training completion
  const prevJobStatusesRef = useRef<Map<string, string>>(new Map())
  useEffect(() => {
    const prev = prevJobStatusesRef.current
    for (const job of form.allJobs) {
      const prevStatus = prev.get(job.id)
      if (prevStatus === 'running' && job.status === 'completed') {
        if ('Notification' in window && Notification.permission === 'granted') {
          new Notification('Training Complete', {
            body: `${job.name || 'Training job'} finished successfully`,
            icon: '/favicon.svg',
          })
        }
      }
    }
    const next = new Map<string, string>()
    for (const job of form.allJobs) {
      next.set(job.id, job.status)
    }
    prevJobStatusesRef.current = next
  }, [form.allJobs])

  const requestNotificationPermission = () => {
    if ('Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission()
    }
  }
  useEffect(() => {
    requestNotificationPermission()
  }, [])

  // Prefer real server jobs over phantom optimistic pending-* entries so
  // Stop targets an id the backend knows (pending-* 404s).
  const runningJob =
    form.allJobs.find((j) => j.status === 'running' && !j.id.startsWith('pending-')) ??
    form.allJobs.find((j) => j.status === 'running')
  const completedCount = form.allJobs.filter((j) => j.status === 'completed').length
  const runningCount = form.allJobs.filter((j) => j.status === 'running').length

  // Choice hand-off: scroll a card's target into view. Reduced-motion users
  // get an instant jump — smooth scrolling is decoration, not information.
  const scrollTo = (id: string) => {
    const target = document.getElementById(id)
    if (!target) return
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    target.scrollIntoView?.({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
  }

  // Hero status: the one thing the eye lands on.
  const liveTraining = session.turboRunning || runningJob != null
  const heroTone = liveTraining
    ? 'primary'
    : session.turboPhase === 'complete'
      ? 'success'
      : session.turboPhase === 'error'
        ? 'destructive'
        : 'muted'
  const heroText = liveTraining
    ? `Training live — ${Math.round(session.turboProgress)}%${session.turboLoss != null ? ` · loss ${session.turboLoss.toFixed(4)}` : ''}`
    : session.turboPhase === 'complete'
      ? 'Training finished — review results below'
      : session.turboPhase === 'error'
        ? `Training failed — ${session.turboError ?? 'see details below'}`
        : 'No active training — configure a run below'

  return (
    <PageContainer
      title="Teach me"
      subtitle="Teach your agent from your data"
      className="items-start"
      loading={checkpoints.loadingJobs && form.allJobs.length === 0}
      headerRight={
        <div className="flex items-center gap-2">
          {runningJob && (
            <StopTrainingButton
              onStop={async () => {
                // Phantom optimistic entry: no backend job exists, so broadcast
                // stop-all (always succeeds) and clear local state instead of 404ing.
                if (runningJob.id.startsWith('pending-')) {
                  await trainingJobsController.stopAutoTrain()
                  form.clearOptimisticJobs()
                  session.resetTraining()
                  void checkpoints.fetchJobs()
                  return
                }
                try {
                  await trainingJobsController.stop(runningJob.id)
                } catch {
                  // Job vanished server-side (restart/purge) — still stop-all + reset
                  // so the UI doesn't stick on "Could not stop training".
                  await trainingJobsController.stopAutoTrain()
                  form.clearOptimisticJobs()
                  session.resetTraining()
                }
                void checkpoints.fetchJobs()
              }}
              addToast={addToast}
            />
          )}
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              void checkpoints.fetchJobs()
              void checkpoints.fetchCheckpoints()
            }}
          >
            Refresh
          </Button>
        </div>
      }
    >
      {/* Hero: live training status — click through to the job's live view */}
      <div
        role="status"
        aria-live="polite"
        className="flex items-center gap-2 rounded-lg border border-border/40 bg-card/50 px-3 py-2"
      >
        <StatusDot tone={heroTone} pulse={liveTraining} />
        {runningJob && !runningJob.id.startsWith('pending-') ? (
          <Link
            href={`/training/job/${runningJob.id}`}
            className="text-sm text-muted-foreground hover:text-foreground underline-offset-2 hover:underline transition-colors"
          >
            {heroText}
          </Link>
        ) : (
          <p className="text-sm text-muted-foreground">{heroText}</p>
        )}
      </div>

      {/* At-a-glance counts — Active jobs links into the running job's live view */}
      <KpiGrid columns={4}>
        <StatCard label="Datasets" value={datasets.datasets.length} numeric />
        {runningJob && !runningJob.id.startsWith('pending-') ? (
          <Link
            href={`/training/job/${runningJob.id}`}
            aria-label={`Open live view for ${runningJob.name || runningJob.id}`}
            className="rounded-lg transition-shadow hover:shadow-sm focus-visible:outline-2 focus-visible:outline-primary"
          >
            <StatCard label="Active jobs" value={runningCount} numeric />
          </Link>
        ) : (
          <StatCard label="Active jobs" value={runningCount} numeric />
        )}
        <StatCard label="Finished jobs" value={completedCount} numeric />
        <StatCard label="Saved checkpoints" value={checkpoints.checkpoints.length} numeric />
      </KpiGrid>

      {/* Mode choice — the other ways in, surfaced as an inline widget
          (surface ladder: compose onto the journey page, no new page). */}
      <TrainingModeChoice
        inputMode={form.inputMode}
        onPickDataset={() => {
          form.setInputMode('dataset')
          setPipelineStep('data')
          scrollTo('guided-setup')
        }}
        onPickText={() => {
          form.setInputMode('text')
          // The paste box lives on Configure — mark Data done so the step
          // indicator still lets the user walk back.
          setCompletedSteps((prev) => new Set(prev).add('data'))
          setPipelineStep('configure')
          scrollTo('guided-setup')
        }}
        onPickQuick={() => {
          const fold = document.getElementById('fast-train')
          if (fold instanceof HTMLDetailsElement) fold.open = true
          scrollTo('fast-train')
        }}
      />

      {/* 3-step pipeline */}
      <div id="guided-setup" className="space-y-4 scroll-mt-6">
        <PageSection title="Guided setup" description="Data, configure, train, results." spacing="sm">
        <TrainingPipeline
          form={form}
          datasets={datasets}
          session={session}
          checkpoints={checkpoints}
          onTest={() => test.setTestDialogOpen(true)}
          addToast={addToast}
          step={pipelineStep}
          onStepChange={setPipelineStep}
          completedSteps={completedSteps}
          onStepComplete={(id) => setCompletedSteps((prev) => new Set(prev).add(id))}
        />
        </PageSection>
      </div>

      {/* Quick train alternative */}
      <FoldSection id="fast-train" heading="Fast train alternative" className="scroll-mt-6">
        <QuickTrainCard datasets={datasets} session={session} addToast={addToast} />
      </FoldSection>

      {/* Live feed + job activity stream */}
      <PageSection title="Live stream" description="Feed arrivals and job activity, as they happen." spacing="md">
        <LiveFeedStream />
      </PageSection>

      <TestModelDialog
        open={test.testDialogOpen}
        prompt={test.testPrompt}
        result={test.testResult}
        loading={test.testLoading}
        streaming={test.testStreaming}
        streamingText={test.testStreamingText}
        responseFormat={test.responseFormat}
        onClose={() => test.setTestDialogOpen(false)}
        onPromptChange={test.setTestPrompt}
        onGenerate={test.handleTestModel}
        onClear={test.clearTest}
        onResponseFormatChange={test.setResponseFormat}
      />
    </PageContainer>
  )
}

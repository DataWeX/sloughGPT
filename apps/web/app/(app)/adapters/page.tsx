'use client'
import { notify } from '@/lib/notify'

import { useRouter } from '@/vite/next-compat/navigation'
import { useState, useEffect } from 'react'
import {
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  Button,
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  cn,
  Spinner,
} from '@sloughgpt/strui'
import { IconTrash } from '@sloughgpt/strui'
import { PageContainer } from '@/components/composed/PageContainer'
import { PageActions, PageActionsPrimary, PageActionsSecondary, PageActionsTrailing } from '@/components/composed/PageActions'
import {
  userAdaptersController,
  type UserAdapterInfo,
  type UserAdapterStats,
} from '@/lib/user-adapters-controller'
import { useRefreshShortcut } from '@/hooks/useRefreshShortcut'
import { loraEvalController, type LoraEvalResult } from '@/lib/lora-eval-controller'
import { AdapterHealthCard } from '@/components/adapters/AdapterHealthCard'
import { extractErrorMessage } from '@/lib/error-utils'

export default function AdaptersPage() {
  const router = useRouter()
  const [stats, setStats] = useState<UserAdapterStats | null>(null)
  const [adapters, setAdapters] = useState<UserAdapterInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [aggregating, setAggregating] = useState(false)
  const [aggregateResult, setAggregateResult] = useState<string | null>(null)
  const [pruning, setPruning] = useState(false)
  const [evalHistory, setEvalHistory] = useState<LoraEvalResult[]>([])
  const [pendingResetUserId, setPendingResetUserId] = useState<string | null>(null)
  const [runningEval, setRunningEval] = useState(false)

  const refreshData = async () => {
    try {
      setError(null)
      const listRes = await userAdaptersController.list()
      setStats(listRes.stats)
      setAdapters(listRes.adapters ?? [])
    } catch (e) {
      notify.toast(extractErrorMessage(e, 'Could not refresh adapters'), { type: 'error' })
    }
  }

  useRefreshShortcut(refreshData)

  useEffect(() => {
    let ignore = false
    const load = async () => {
      setLoading(true)
      setError(null)
      try {
        const listRes = await userAdaptersController.list()
        if (ignore) return
        setStats(listRes.stats)
        setAdapters(listRes.adapters ?? [])
      } catch (e) {
        if (!ignore) setError(extractErrorMessage(e, 'Could not load adapters'))
      } finally {
        if (!ignore) setLoading(false)
      }
    }
    load()
    return () => {
      ignore = true
    }
  }, [])

  const handleAggregate = async () => {
    setAggregating(true)
    setAggregateResult(null)
    try {
      const res = await userAdaptersController.aggregateBest()
      const evalInfo = res.eval
      if (evalInfo?.verdict) {
        setAggregateResult(
          `Aggregated ${res.user_count ?? 0} adapters. Verdict: ${evalInfo.verdict}`,
        )
      } else {
        setAggregateResult(`Aggregated ${res.user_count ?? 0} adapters`)
      }
    } catch (err) {
      setAggregateResult(err instanceof Error ? err.message : 'Could not aggregation')
    } finally {
      setAggregating(false)
    }
  }

  const handlePrune = async () => {
    setPruning(true)
    try {
      const res = await userAdaptersController.prune()
      setAggregateResult(`Pruned ${res.deleted_count} adapters`)
      await refreshData()
    } catch (err) {
      setAggregateResult(err instanceof Error ? err.message : 'Could not prune')
    } finally {
      setPruning(false)
    }
  }

  const handleRunEval = async () => {
    setRunningEval(true)
    try {
      await loraEvalController.runEval('data/user_adapters/best_aggregated.npz')
      const evalResults = await loraEvalController.getHistory(10)
      setEvalHistory(evalResults)
      notify.toast('Evaluation complete', { type: 'success' })
    } catch {
      notify.toast('Could not eval', { type: 'error' })
    } finally {
      setRunningEval(false)
    }
  }

  if (loading) {
    return (
      <PageContainer title="Adapters" subtitle="Per-user LoRA adapter management" loadingCards={1}>
        <Card>
          <CardContent>
            <div className="h-24 animate-pulse bg-muted/20 rounded-lg" />
          </CardContent>
        </Card>
      </PageContainer>
    )
  }

  if (error) {
    return (
      <PageContainer
        title="Adapters"
        subtitle="Per-user LoRA adapter management"
        error={error}
        onRetry={() => void refreshData()}
      >
        <></>
      </PageContainer>
    )
  }

  return (
    <PageContainer
      title="Adapters"
      subtitle="Per-user LoRA adapter management"
      headerRight={
        <PageActions>
          <PageActionsPrimary>
            <Button size="sm" variant="ghost" onClick={refreshData} aria-label="Refresh">
              <Spinner className="h-4 w-4" />
            </Button>
          </PageActionsPrimary>
        </PageActions>
      }
    >
      {aggregateResult && (
        <div className="rounded-md bg-primary/10 border border-primary/20 p-2 text-sm text-primary">
          {aggregateResult}
          <button
            type="button"
            className="ml-2 rounded-sm underline hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
            onClick={() => setAggregateResult(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {stats && (
        <Card>
          <CardHeader className="pb-2 pt-2.5 px-2.5">
            <CardTitle className="text-xs font-semibold">Adapter Stats</CardTitle>
          </CardHeader>
          <CardContent className="px-2.5 pb-2.5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
              {[
                { label: 'Users', value: stats.total_users },
                { label: 'Total Size', value: `${stats.total_size_mb?.toFixed(1) ?? 0} MB` },
                { label: 'Rank', value: stats.adapter_rank },
                { label: 'Avg/User', value: `${stats.avg_size_per_user_kb?.toFixed(1) ?? 0} KB` },
              ].map((s) => (
                <div key={s.label} className="rounded-md bg-muted/30 p-3 text-center">
                  <div className="text-xs text-muted-foreground">{s.label}</div>
                  <div className="text-[11px] font-mono font-normal tabular-nums">{s.value}</div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      <AdapterHealthCard adapters={adapters} />

      <Card>
        <CardHeader className="flex flex-row items-center justify-between pb-2 pt-2.5 px-2.5">
          <CardTitle className="text-xs font-semibold">Actions</CardTitle>
          <Button size="sm" variant="ghost" onClick={refreshData} aria-label="Refresh">
            <Spinner className="h-4 w-4" />
          </Button>
        </CardHeader>
        <CardContent className="px-2.5 pb-2.5">
          <div className="flex gap-2">
            <Button size="sm" onClick={handleAggregate} disabled={aggregating}>
              {aggregating ? 'Aggregating...' : 'Aggregate Best'}
            </Button>
            <Button size="sm" variant="outline" onClick={handlePrune} disabled={pruning}>
              {pruning ? 'Pruning...' : 'Prune Old'}
            </Button>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="pb-2 pt-2.5 px-2.5">
          <CardTitle className="text-xs font-semibold">Adapters ({adapters.length})</CardTitle>
        </CardHeader>
        <CardContent className="px-2.5 pb-2.5">
          {adapters.length === 0 ? (
            <div className="text-center py-6 space-y-2">
              <p className="text-xs text-muted-foreground">No adapters yet.</p>
              <Button
                size="sm"
                variant="outline"
                className="h-7 text-[11px]"
                onClick={() => router.push('/chat')}
              >
                Start a chat
              </Button>
              <p className="text-xs text-muted-foreground">
                and give feedback to create adapters.
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              {adapters.map((a) => (
                <div
                  key={a.user_id}
                  className="flex items-center justify-between rounded-lg border-border/40 p-2.5 hover:bg-muted/20 transition-colors"
                >
                  <div className="min-w-0 flex-1">
                    <div className="font-medium truncate">{a.user_id}</div>
                    <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-muted-foreground mt-0.5">
                      <span>{a.feedback_count} feedback</span>
                      <span>rank {a.rank}</span>
                      <span>alpha {a.alpha}</span>
                      <span>dim {a.model_dim}</span>
                      {a.updated_at && (
                        <span>updated {new Date(a.updated_at).toLocaleDateString()}</span>
                      )}
                    </div>
                  </div>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="text-destructive-text"
                    onClick={() => setPendingResetUserId(a.user_id)}
                  >
                    <IconTrash className="h-4 w-4" />
                  </Button>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="pb-2 pt-2.5 px-2.5">
          <CardTitle className="text-xs font-semibold">Evaluation</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3 px-2.5 pb-2.5">
          <Button size="sm" onClick={handleRunEval} disabled={runningEval}>
            {runningEval ? 'Running...' : 'Run LoRA Eval'}
          </Button>
          {evalHistory.length > 0 && (
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {evalHistory.map((r, i) => (
                <div key={i} className="rounded-lg border-border/40 p-2.5 text-xs space-y-1.5">
                  <div className="flex items-center gap-2">
                    <span className="font-medium truncate">{String(r.adapter_path ?? '—')}</span>
                    <span
                      className={cn(
                        'rounded-full text-[11px] px-1.5 py-0.5 font-medium',
                        r.verdict === 'accept'
                          ? 'bg-success/15 text-success-text'
                          : r.verdict === 'reject'
                            ? 'bg-destructive/15 text-destructive-text'
                            : 'bg-muted text-muted-foreground',
                      )}
                    >
                      {String(r.verdict ?? '—')}
                    </span>
                    {r.timestamp && (
                      <span className="text-muted-foreground ml-auto">
                        {new Date(r.timestamp).toLocaleString()}
                      </span>
                    )}
                  </div>
                  {(r.perplexity != null || r.bleu != null) && (
                    <div className="flex gap-4 text-muted-foreground">
                      {r.perplexity != null && (
                        <span>Perplexity: {Number(r.perplexity).toFixed(3)}</span>
                      )}
                      {r.bleu != null && <span>BLEU: {Number(r.bleu).toFixed(3)}</span>}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <AlertDialog
        open={pendingResetUserId !== null}
        onOpenChange={(open) => {
          if (!open) setPendingResetUserId(null)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Reset adapter?</AlertDialogTitle>
            <AlertDialogDescription>
              This will reset the adapter for this user. This cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              onClick={async () => {
                const userId = pendingResetUserId
                setPendingResetUserId(null)
                if (userId) {
                  try {
                    await userAdaptersController.reset(userId)
                    await refreshData()
                    notify.toast(`Adapter for ${userId} reset`, { type: 'success' })
                  } catch {
                    notify.toast('Could not reset adapter', { type: 'error' })
                  }
                }
              }}
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
            >
              Reset
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </PageContainer>
  )
}

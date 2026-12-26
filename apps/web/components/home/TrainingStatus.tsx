'use client'

import Link from '@/vite/next-compat/link'
import { Card, CardContent, CardHeader, CardTitle, Progress, StatusDot } from '@sloughgpt/strui'
import { useLocale } from '@/hooks/useLocale'
import { PUBLIC_API_URL } from '@/lib/config'

interface TrainingStatusProps {
  apiStatus: string
  modelStatus: { loaded: boolean; model: string | null }
  modelReadiness: { ready: boolean; phase: string; step: number; total: number; message: string }
  runningTraining: { name: string; status_message: string } | null
}

export function TrainingStatus({
  apiStatus,
  modelStatus,
  modelReadiness,
  runningTraining,
}: TrainingStatusProps) {
  const { t } = useLocale()

  return (
    <>
      {apiStatus === 'offline' ? (
        modelReadiness.phase !== 'initializing' && modelReadiness.phase !== 'unknown' ? (
          <Card className="border-warning/35 bg-warning/5">
            <CardHeader>
              <CardTitle className="text-base">
                Starting up… ({modelReadiness.step}/{modelReadiness.total})
              </CardTitle>
            </CardHeader>
            <CardContent className="text-sm space-y-2">
              <p>{modelReadiness.message}</p>
              <Progress
                value={modelReadiness.step}
                max={modelReadiness.total || 1}
                variant="warning"
                size="sm"
              />
              <p className="text-xs text-muted-foreground/60">
                First startup may take 90 seconds while AI components load.
              </p>
            </CardContent>
          </Card>
        ) : (
          <Card className="border-warning/35 bg-warning/5">
            <CardHeader>
              <CardTitle className="text-base">{t('home.apiOffline.title')}</CardTitle>
            </CardHeader>
            <CardContent className="text-sm">
              {t('home.apiOffline.body', { url: PUBLIC_API_URL })}
            </CardContent>
          </Card>
        )
      ) : null}

      {apiStatus !== 'offline' && runningTraining && (
        <Link href="/training" className="block">
          <Card className="border-primary/30 bg-primary/5 cursor-pointer hover:border-primary/50 transition-colors">
            <CardContent className="py-3">
              <div className="flex items-center gap-3">
                <StatusDot tone="primary" pulse />
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-semibold truncate">Training: {runningTraining.name}</p>
                  <p className="text-xs text-muted-foreground truncate">
                    {runningTraining.status_message}
                  </p>
                </div>
                <span className="text-xs text-primary/60 shrink-0">View →</span>
              </div>
            </CardContent>
          </Card>
        </Link>
      )}

      {apiStatus === 'online' &&
        !modelReadiness.ready &&
        modelReadiness.phase !== 'initializing' &&
        modelReadiness.phase !== 'unknown' && (
          <Card className="border-warning/30 bg-warning/5">
            <CardContent className="py-3">
              <div className="flex items-center gap-3">
                <StatusDot tone="warning" pulse />
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-semibold">Model loading</p>
                  <p className="text-xs text-muted-foreground">{modelReadiness.message}</p>
                </div>
                <Progress
                  value={modelReadiness.step}
                  max={modelReadiness.total || 1}
                  variant="warning"
                  size="sm"
                  className="w-16 shrink-0"
                />
              </div>
            </CardContent>
          </Card>
        )}

      {apiStatus === 'online' && !modelStatus.loaded && (
        <Card className="border-dashed border-border/60 bg-muted/20">
          <CardContent className="py-3 flex items-center justify-between gap-3">
            <div className="min-w-0 flex-1">
              <p className="text-sm font-semibold">No model loaded</p>
              <p className="text-xs text-muted-foreground">
                Load a model in Developer to start chatting
              </p>
            </div>
            <Link
              href="/developer"
              className="inline-flex items-center h-7 px-2.5 rounded-md text-[11px] font-medium border border-border bg-background hover:bg-muted transition-colors shrink-0"
            >
              Open Models
            </Link>
          </CardContent>
        </Card>
      )}
    </>
  )
}

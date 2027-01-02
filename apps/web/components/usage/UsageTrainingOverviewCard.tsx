'use client'

import { Card, CardHeader, CardTitle, CardContent } from '@sloughgpt/strui'

export interface TrainingStatus {
  completed: number
  running: number
  queued: number
  failed: number
}

export interface UsageTrainingOverviewCardProps {
  status: TrainingStatus
  totalMinutes: number
}

export function UsageTrainingOverviewCard({
  status,
  totalMinutes,
}: UsageTrainingOverviewCardProps) {
  const stats = [
    { label: 'Completed', value: status.completed, color: 'text-success-text' },
    { label: 'Running', value: status.running, color: 'text-info-text' },
    { label: 'Queued', value: status.queued, color: 'text-warning-text' },
    { label: 'Failed', value: status.failed, color: 'text-destructive-text' },
  ]

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-xs">Training Jobs</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {stats.map((s) => (
            <div key={s.label} className="text-center p-2 rounded bg-muted/30">
              <div className={`text-base font-bold ${s.color}`}>{s.value}</div>
              <div className="text-xs text-muted-foreground">{s.label}</div>
            </div>
          ))}
        </div>
        <div className="mt-3 text-xs text-muted-foreground text-center">
          Total training time: {totalMinutes} minutes
        </div>
      </CardContent>
    </Card>
  )
}

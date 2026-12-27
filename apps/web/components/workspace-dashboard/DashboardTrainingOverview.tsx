'use client'

import { Card, CardHeader, CardTitle, CardContent, Button, Progress } from '@sloughgpt/strui'
import { RefreshCw } from 'lucide-react'

interface TrainingStatus {
  completed: number
  running: number
  failed: number
}

interface DashboardTrainingOverviewProps {
  training: TrainingStatus
  totalMinutes: number
  totalJobs: number
  onRefresh?: () => void
}

export function DashboardTrainingOverview({
  training,
  totalMinutes,
  totalJobs,
  onRefresh,
}: DashboardTrainingOverviewProps) {
  const completedPct = totalJobs ? (training.completed / totalJobs) * 100 : 0
  const runningPct = totalJobs ? (training.running / totalJobs) * 100 : 0
  const failedPct = totalJobs ? (training.failed / totalJobs) * 100 : 0

  return (
    <Card>
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <CardTitle className="text-xs">Training Overview</CardTitle>
          {onRefresh && (
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={onRefresh}
              title="Refresh"
            >
              <RefreshCw className="h-3 w-3" />
            </Button>
          )}
        </div>
      </CardHeader>
      <CardContent>
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs">
            <span className="text-muted-foreground">Completed</span>
            <span className="font-medium text-success">{training.completed}</span>
          </div>
          <Progress value={completedPct} variant="success" size="sm" />

          <div className="flex items-center justify-between text-xs">
            <span className="text-muted-foreground">Running</span>
            <span className="font-medium text-info">{training.running}</span>
          </div>
          <Progress value={runningPct} variant="info" size="sm" />

          <div className="flex items-center justify-between text-xs">
            <span className="text-muted-foreground">Failed</span>
            <span className="font-medium text-destructive">{training.failed}</span>
          </div>
          <Progress value={failedPct} variant="error" size="sm" />

          <div className="pt-2 border-t text-xs text-muted-foreground">
            Total training time: {totalMinutes} min
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface StatCardProps {
  label: string
  value: string | number | ReactNode
  icon?: ReactNode
  trend?: { value: number; positive?: boolean }
  className?: string
  numeric?: boolean
}

/**
 * @deprecated Use the root `StatCard` export (`components/ui/stat-card`) instead —
 * same label/value/icon/trend/numeric props plus `description`/`loading` skeleton.
 * This composed variant is retained for existing dense-layout imports only;
 * migrate when next touched. (Two same-named StatCards was the duplication
 * this note exists to retire.)
 */
export function StatCard({ label, value, icon, trend, className, numeric }: StatCardProps) {
  return (
    <div
      className={cn('flex flex-col p-3 rounded-lg border border-border/50 bg-card/50', className)}
    >
      <div className="flex items-center gap-1.5 mb-1">
        {icon && <span className="text-muted-foreground">{icon}</span>}
        <span className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
          {label}
        </span>
      </div>
      <div className="flex items-baseline gap-1.5">
        <span
          className={cn(
            'text-base font-semibold font-mono tabular-nums',
            numeric && 'font-numeric',
          )}
        >
          {value}
        </span>
        {trend && (
          <span className={cn('text-xs tabular-nums', trend.positive ? 'text-success-text' : 'text-destructive-text')}>
            {trend.positive ? '+' : ''}
            {trend.value}%
          </span>
        )}
      </div>
    </div>
  )
}

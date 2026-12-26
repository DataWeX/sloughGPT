'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

/* ── Individual composable components ─────────────────────── */

export interface MetricSlotProps {
  children: ReactNode
  className?: string
}

export function MetricLabel({ children, className }: MetricSlotProps) {
  return <span className={cn('text-xs font-semibold text-muted-foreground uppercase tracking-wider', className)}>{children}</span>
}

export function MetricValue({ children, className }: MetricSlotProps) {
  return <span className={cn('text-xl font-bold tracking-tight text-foreground', className)}>{children}</span>
}

export function MetricIcon({ children, className }: MetricSlotProps) {
  return <span className={cn('text-muted-foreground', className)}>{children}</span>
}

export function MetricTrend({ children, className, positive = true }: MetricSlotProps & { positive?: boolean }) {
  return (
    <span className={cn(
      'inline-flex items-center gap-0.5 text-xs font-semibold rounded-full px-1.5 py-0.5',
      positive ? 'text-success bg-success/10' : 'text-destructive bg-destructive/10',
      className,
    )}>
      {positive ? '↑' : '↓'} {children}
    </span>
  )
}

export function MetricDescription({ children, className }: MetricSlotProps) {
  return <p className={cn('text-xs text-muted-foreground leading-relaxed', className)}>{children}</p>
}

/* ── Root ───────────────────────────────────────────────────── */

export interface MetricProps {
  /** Simple label (shorthand). */
  label?: string
  /** Simple value (shorthand). */
  value?: string | number | ReactNode
  /** Simple icon (shorthand). */
  icon?: ReactNode
  /** Simple trend (shorthand). */
  trend?: { value: number; positive?: boolean; label?: string }
  /** Simple description (shorthand). */
  description?: string
  /** Loading state. */
  loading?: boolean
  /** Numeric font. */
  numeric?: boolean
  /** Composable children (override props). */
  children?: ReactNode
  className?: string
}

export function Metric({
  label,
  value,
  icon,
  trend,
  description,
  loading,
  numeric,
  children,
  className,
}: MetricProps) {
  if (loading) {
    return (
      <div className={cn('flex flex-col p-3 rounded-lg border border-border/50 bg-card/50 gap-2', className)}>
        <div className="h-3 w-16 rounded bg-muted animate-pulse motion-reduce:animate-none" />
        <div className="h-6 w-24 rounded bg-muted animate-pulse motion-reduce:animate-none" />
      </div>
    )
  }

  return (
    <div className={cn('flex flex-col p-3 rounded-lg border border-border/50 bg-card/50 gap-1', className)}>
      {children ?? (
        <>
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5">
              {icon && <MetricIcon>{icon}</MetricIcon>}
              {label && <MetricLabel>{label}</MetricLabel>}
            </div>
            {trend && (
              <MetricTrend positive={trend.positive !== false}>
                {Math.abs(trend.value)}%
              </MetricTrend>
            )}
          </div>
          {value !== undefined && <MetricValue className={numeric ? 'font-numeric' : undefined}>{value}</MetricValue>}
          {(description || trend?.label) && (
            <MetricDescription>{trend?.label ?? description}</MetricDescription>
          )}
        </>
      )}
    </div>
  )
}

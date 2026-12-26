'use client'

import { type ReactNode } from 'react'
import { cn } from '../../lib/cn'
import { Card, CardContent } from './card'

interface StatCardProps {
  label: string
  value: string | number | ReactNode
  icon?: ReactNode
  trend?: { value: number; positive?: boolean; label?: string }
  description?: string
  loading?: boolean
  className?: string
  numeric?: boolean
  /** Surface variant. Default 'stat' (light, p-3). */
  variant?: 'stat' | 'metric'
}

/**
 * Stat card — a `Card` surface variant for stat displays (label + value +
 * optional trend). Composes `Card` instead of forking its own bound.
 */
export function StatCard({
  label,
  value,
  icon,
  trend,
  description,
  loading,
  className,
  numeric,
  variant = 'stat',
}: StatCardProps) {
  const statBase =
    variant === 'metric'
      ? 'p-4 border border-border rounded-lg bg-card shadow-sm'
      : 'p-3 border border-border/50 bg-card/50 rounded-lg'

  if (loading) {
    return (
      <Card className={cn(statBase, className)}>
        <CardContent className="p-0">
          <div className="flex flex-col p-3 gap-2">
            <div className="h-3 w-16 rounded bg-muted animate-pulse motion-reduce:animate-none" />
            <div className="h-6 w-24 rounded bg-muted animate-pulse motion-reduce:animate-none" />
          </div>
        </CardContent>
      </Card>
    )
  }

  return (
    <Card className={cn(statBase, className)}>
      <CardContent className="p-0">
        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5">
              {icon && <span className="text-muted-foreground">{icon}</span>}
              <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                {label}
              </span>
            </div>
            {trend && (
              <span
                className={cn(
                  'inline-flex items-center gap-0.5 text-xs font-semibold rounded-full px-1.5 py-0.5',
                  trend.positive !== false
                    ? 'text-success bg-success/10'
                    : 'text-destructive bg-destructive/10',
                )}
              >
                {trend.positive !== false ? '↑' : '↓'} {Math.abs(trend.value)}%
              </span>
            )}
          </div>
          <span
            className={cn(
              'text-xl font-bold tracking-tight text-foreground',
              numeric && 'font-numeric',
            )}
          >
            {value}
          </span>
          {(description || trend?.label) && (
            <p className="text-xs text-muted-foreground leading-relaxed">
              {trend?.label ?? description}
            </p>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
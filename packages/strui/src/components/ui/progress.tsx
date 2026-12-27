'use client'

import * as React from 'react'
import { cn } from '../../lib/cn'

export interface ProgressProps {
  /** Progress value 0–`max`. `null`/`undefined` means unknown — renders “--” instead of misleading “0%”. */
  value?: number | null
  max?: number
  /** Variant controls fill color using design tokens */
  variant?: 'default' | 'success' | 'warning' | 'error' | 'info' | 'accent'
  /** Optional override for the fill colour (e.g. dynamic score colours). Takes precedence over `variant`. */
  fillClassName?: string
  /** Optional inline style for the fill (e.g. dynamic colours). Merged after width. */
  fillStyle?: React.CSSProperties
  /** Track height */
  size?: 'xs' | 'sm' | 'default' | 'lg'
  /** Animated indeterminate state (ignores value) */
  indeterminate?: boolean
  label?: string
  showValue?: boolean
  className?: string
}

const variantClasses = {
  default: 'bg-primary',
  success: 'bg-success',
  warning: 'bg-warning',
  error: 'bg-destructive',
  info: 'bg-info',
  accent: 'bg-accent',
}

const sizeClasses = {
  xs: 'h-1',
  sm: 'h-1.5',
  default: 'h-2',
  lg: 'h-3',
}

export function Progress({
  value = null,
  max = 100,
  variant = 'default',
  size = 'default',
  indeterminate = false,
  label,
  showValue = false,
  fillClassName,
  fillStyle,
  className = '',
}: ProgressProps) {
  const known = value != null && Number.isFinite(value)
  const pct =
    indeterminate || !known ? 0 : Math.min(100, Math.max(0, ((value as number) / max) * 100))

  return (
    <div className={cn('w-full space-y-1', className)}>
      {(label || showValue) && (
        <div className="flex justify-between text-xs text-muted-foreground">
          {label && <span>{label}</span>}
          {showValue && !indeterminate && (
            <span className="font-mono tabular-nums text-foreground">
              {known ? `${Math.round(pct)}%` : '--'}
            </span>
          )}
        </div>
      )}
      <div
        className={cn('w-full overflow-hidden rounded-full bg-muted', sizeClasses[size])}
        role="progressbar"
        aria-valuenow={indeterminate || !known ? undefined : (value as number)}
        aria-valuemin={0}
        aria-valuemax={indeterminate || !known ? undefined : max}
        aria-label={label}
        aria-busy={indeterminate}
      >
        {indeterminate ? (
          <div
            className={cn(
              'h-full w-1/3 rounded-full animate-[progress-indeterminate_1.4s_ease-in-out_infinite]',
              fillClassName ?? variantClasses[variant],
            )}
          />
        ) : (
          <div
            className={cn(
              'h-full rounded-full transition-all duration-500 ease-smooth',
              fillClassName ?? variantClasses[variant],
            )}
            style={{ width: `${pct}%`, ...fillStyle }}
          />
        )}
      </div>
    </div>
  )
}

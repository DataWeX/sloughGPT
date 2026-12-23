'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface AlertSlotProps {
  children: ReactNode
  className?: string
}

export function AlertIcon({ children, className }: AlertSlotProps) {
  return <div className={cn('shrink-0', className)}>{children}</div>
}

export function AlertTitle({ children, className }: AlertSlotProps) {
  return <p className={cn('text-sm font-medium text-foreground', className)}>{children}</p>
}

export function AlertDescription({ children, className }: AlertSlotProps) {
  return <p className={cn('text-xs text-muted-foreground mt-0.5', className)}>{children}</p>
}

export function AlertAction({ children, className }: AlertSlotProps) {
  return <div className={cn('ml-auto shrink-0', className)}>{children}</div>
}

export interface AlertProps {
  /** Variant. */
  variant?: 'default' | 'info' | 'success' | 'warning' | 'error'
  children?: ReactNode
  className?: string
}

const variantClasses = {
  default: 'border-border bg-card',
  info: 'border-primary/30 bg-primary/5',
  success: 'border-success/30 bg-success/5',
  warning: 'border-warning/30 bg-warning/5',
  error: 'border-destructive/30 bg-destructive/5',
}

export function Alert({ variant = 'default', children, className }: AlertProps) {
  if (!children) return null
  return (
    <div className={cn('flex items-start gap-3 rounded-lg border p-3', variantClasses[variant], className)}>
      {children}
    </div>
  )
}

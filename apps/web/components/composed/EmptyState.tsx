'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

/* ── Individual composable components ─────────────────────── */

export interface EmptyStateSlotProps {
  children: ReactNode
  className?: string
}

export function EmptyStateIcon({ children, className }: EmptyStateSlotProps) {
  return <div className={cn('mb-3 text-muted-foreground/40', className)}>{children}</div>
}

export function EmptyStateTitle({ children, className }: EmptyStateSlotProps) {
  return <h3 className={cn('sl-h2', className)}>{children}</h3>
}

export function EmptyStateDescription({ children, className }: EmptyStateSlotProps) {
  return <p className={cn('mt-1 text-xs text-muted-foreground max-w-sm', className)}>{children}</p>
}

export function EmptyStateAction({ children, className }: EmptyStateSlotProps) {
  return <div className={cn('mt-4', className)}>{children}</div>
}

/* ── Root ───────────────────────────────────────────────────── */

export interface EmptyStateProps {
  /** Optional icon (emoji or element). */
  icon?: ReactNode
  /** Optional title text. */
  title?: string
  /** Optional description text. */
  description?: string
  /** Optional action element. */
  action?: ReactNode
  /** Composable children (override props). */
  children?: ReactNode
  className?: string
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  children,
  className,
}: EmptyStateProps) {
  if (!children && !icon && !title && !description && !action) return null
  return (
    <div className={cn('flex flex-col items-center justify-center py-12 px-4 text-center', className)}>
      {children ?? (
        <>
          {icon && <EmptyStateIcon>{icon}</EmptyStateIcon>}
          {title && <EmptyStateTitle>{title}</EmptyStateTitle>}
          {description && <EmptyStateDescription>{description}</EmptyStateDescription>}
          {action && <EmptyStateAction>{action}</EmptyStateAction>}
        </>
      )}
    </div>
  )
}

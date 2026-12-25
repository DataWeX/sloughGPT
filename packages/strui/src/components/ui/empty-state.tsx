'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

/* ── Individual composable components ─────────────────────── */

export interface EmptyStateSlotProps {
  children: ReactNode
  className?: string
}

export function EmptyStateIcon({ children, className }: EmptyStateSlotProps) {
  return <div className={cn('mb-4 flex items-center justify-center rounded-xl bg-muted/50 p-3 text-muted-foreground', className)}>{children}</div>
}

export function EmptyStateTitle({ children, className }: EmptyStateSlotProps) {
  return <p className={cn('text-sm font-semibold text-foreground', className)}>{children}</p>
}

export function EmptyStateDescription({ children, className }: EmptyStateSlotProps) {
  return <p className={cn('text-xs text-muted-foreground mt-1 max-w-xs', className)}>{children}</p>
}

export function EmptyStateAction({ children, className }: EmptyStateSlotProps) {
  return <div className={cn('mt-4', className)}>{children}</div>
}

/* ── Root ───────────────────────────────────────────────────── */

export interface EmptyStateProps {
  icon?: ReactNode
  title?: string
  description?: string
  action?: ReactNode
  size?: 'sm' | 'default' | 'lg'
  children?: ReactNode
  className?: string
}

const paddings = { sm: 'py-8 px-3', default: 'py-12 px-4', lg: 'py-16 px-6' }

export function EmptyState({ icon, title, description, action, size = 'default', children, className }: EmptyStateProps) {
  if (!children && !icon && !title && !description && !action) return null
  return (
    <div className={cn('flex flex-col items-center justify-center text-center', paddings[size], className)}>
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

'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

export interface EmptyStateSlotProps {
  children: ReactNode
  className?: string
}

export function EmptyStateIcon({ children, className }: EmptyStateSlotProps) {
  return <div className={cn('mb-3 text-muted-foreground/40', className)}>{children}</div>
}

export function EmptyStateTitle({ children, className }: EmptyStateSlotProps) {
  return <h3 className={cn('text-sm font-medium text-foreground', className)}>{children}</h3>
}

export function EmptyStateDescription({ children, className }: EmptyStateSlotProps) {
  return <p className={cn('mt-1 text-xs text-muted-foreground max-w-sm', className)}>{children}</p>
}

export function EmptyStateAction({ children, className }: EmptyStateSlotProps) {
  return <div className={cn('mt-4', className)}>{children}</div>
}

export interface EmptyStateProps {
  children?: ReactNode
  className?: string
}

export function EmptyState({ children, className }: EmptyStateProps) {
  if (!children) return null
  return (
    <div className={cn('flex flex-col items-center justify-center py-12 px-4 text-center', className)}>
      {children}
    </div>
  )
}

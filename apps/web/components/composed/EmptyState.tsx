'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

/* ── Compound sub-components ─────────────────────────────── */

interface SlotProps {
  children: ReactNode
  className?: string
}

function Icon({ children, className }: SlotProps) {
  return <div className={cn('mb-3 text-muted-foreground/40', className)}>{children}</div>
}

function Title({ children, className }: SlotProps) {
  return <h3 className={cn('text-sm font-medium text-foreground', className)}>{children}</h3>
}

function Description({ children, className }: SlotProps) {
  return <p className={cn('mt-1 text-xs text-muted-foreground max-w-sm', className)}>{children}</p>
}

function Action({ children, className }: SlotProps) {
  return <div className={cn('mt-4', className)}>{children}</div>
}

/* ── Root ───────────────────────────────────────────────────── */

interface EmptyStateProps {
  children?: ReactNode
  className?: string
}

function EmptyStateRoot({ children, className }: EmptyStateProps) {
  if (!children) return null
  return (
    <div className={cn('flex flex-col items-center justify-center py-12 px-4 text-center', className)}>
      {children}
    </div>
  )
}

export const EmptyState = Object.assign(EmptyStateRoot, {
  Icon,
  Title,
  Description,
  Action,
})

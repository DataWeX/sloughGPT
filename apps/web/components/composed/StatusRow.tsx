'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

/* ── Individual composable components ─────────────────────── */

export interface StatusRowSlotProps {
  children: ReactNode
  className?: string
}

export function StatusRowLabel({ children, className }: StatusRowSlotProps) {
  return <span className={cn('text-xs text-muted-foreground', className)}>{children}</span>
}

export function StatusRowValue({ children, className }: StatusRowSlotProps) {
  return <span className={cn('text-xs font-medium text-foreground', className)}>{children}</span>
}

export function StatusRowIcon({ children, className }: StatusRowSlotProps) {
  return <span className={cn('inline-flex items-center', className)}>{children}</span>
}

/* ── Root ───────────────────────────────────────────────────── */

export interface StatusRowProps {
  children?: ReactNode
  className?: string
}

export function StatusRow({ children, className }: StatusRowProps) {
  if (!children) return null
  return (
    <div className={cn('flex items-center justify-between gap-2 py-1', className)}>
      {children}
    </div>
  )
}

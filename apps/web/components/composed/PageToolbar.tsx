'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

/* ── Compound sub-components ─────────────────────────────── */

interface SlotProps {
  children: ReactNode
  className?: string
}

function Search({ children, className }: SlotProps) {
  return <div className={cn('flex-1 min-w-0 max-w-xs', className)}>{children}</div>
}

function Filters({ children, className }: SlotProps) {
  return <div className={cn('flex items-center gap-2 flex-wrap', className)}>{children}</div>
}

function Actions({ children, className }: SlotProps) {
  return <div className={cn('flex items-center gap-2 ml-auto', className)}>{children}</div>
}

/* ── Root ───────────────────────────────────────────────────── */

interface PageToolbarProps {
  children?: ReactNode
  className?: string
}

function PageToolbarRoot({ children, className }: PageToolbarProps) {
  if (!children) return null
  return (
    <div className={cn('flex items-center gap-3 flex-wrap', className)}>
      {children}
    </div>
  )
}

export const PageToolbar = Object.assign(PageToolbarRoot, {
  Search,
  Filters,
  Actions,
})

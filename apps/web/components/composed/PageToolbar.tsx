'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

export interface PageToolbarSlotProps {
  children: ReactNode
  className?: string
}

export function PageToolbarSearch({ children, className }: PageToolbarSlotProps) {
  return <div className={cn('flex-1 min-w-0 max-w-xs', className)}>{children}</div>
}

export function PageToolbarFilters({ children, className }: PageToolbarSlotProps) {
  return <div className={cn('flex items-center gap-2 flex-wrap', className)}>{children}</div>
}

export function PageToolbarActions({ children, className }: PageToolbarSlotProps) {
  return <div className={cn('flex items-center gap-2 ml-auto', className)}>{children}</div>
}

export interface PageToolbarProps {
  children?: ReactNode
  className?: string
}

export function PageToolbar({ children, className }: PageToolbarProps) {
  if (!children) return null
  return (
    <div className={cn('flex items-center gap-3 flex-wrap', className)}>
      {children}
    </div>
  )
}

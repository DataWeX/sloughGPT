'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

export interface ToolbarSlotProps {
  children: ReactNode
  className?: string
}

export function ToolbarSearch({ children, className }: ToolbarSlotProps) {
  return <div className={cn('flex-1 min-w-0 max-w-xs', className)}>{children}</div>
}

export function ToolbarFilters({ children, className }: ToolbarSlotProps) {
  return <div className={cn('flex items-center gap-2 flex-wrap', className)}>{children}</div>
}

export function ToolbarActions({ children, className }: ToolbarSlotProps) {
  return <div className={cn('flex items-center gap-2 ml-auto', className)}>{children}</div>
}

export interface ToolbarProps {
  children?: ReactNode
  className?: string
}

export function Toolbar({ children, className }: ToolbarProps) {
  if (!children) return null
  return (
    <div className={cn('flex items-center gap-3 flex-wrap', className)}>
      {children}
    </div>
  )
}

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface PageActionsSlotProps {
  children: ReactNode
  className?: string
}

export function PageActionsPrimary({ children, className }: PageActionsSlotProps) {
  return <div className={cn('flex items-center gap-2', className)}>{children}</div>
}

export function PageActionsSecondary({ children, className }: PageActionsSlotProps) {
  return <div className={cn('flex items-center gap-2', className)}>{children}</div>
}

export function PageActionsTrailing({ children, className }: PageActionsSlotProps) {
  return <div className={cn('flex items-center gap-2 ml-auto', className)}>{children}</div>
}

export interface PageActionsProps {
  children?: ReactNode
  className?: string
}

/** Action cluster for a page header: flex row, wraps on small screens. */
export function PageActions({ children, className }: PageActionsProps) {
  if (!children) return null
  return (
    <div className={cn('flex items-center gap-2 flex-col sm:flex-row sm:justify-end', className)}>
      {children}
    </div>
  )
}
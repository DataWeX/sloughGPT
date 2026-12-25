'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface DescriptionsSlotProps {
  children: ReactNode
  className?: string
}

export function DescriptionsItem({ children, className }: DescriptionsSlotProps) {
  return <div className={cn('contents', className)}>{children}</div>
}

export function DescriptionsLabel({ children, className }: DescriptionsSlotProps) {
  return <dt className={cn('text-xs text-muted-foreground font-medium', className)}>{children}</dt>
}

export function DescriptionsContent({ children, className }: DescriptionsSlotProps) {
  return <dd className={cn('text-xs text-foreground', className)}>{children}</dd>
}

export interface DescriptionsProps {
  children?: ReactNode
  /** Number of columns. */
  columns?: number
  className?: string
}

export function Descriptions({ children, columns = 2, className }: DescriptionsProps) {
  if (!children) return null
  return (
    <dl className={cn('grid gap-x-4 gap-y-2', `grid-cols-${columns}`, className)}>
      {children}
    </dl>
  )
}

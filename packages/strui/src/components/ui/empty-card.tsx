'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'
import { EmptyState, EmptyStateIcon, EmptyStateTitle, EmptyStateDescription, EmptyStateAction } from './empty-state'

interface EmptyCardProps {
  message?: string
  description?: string
  action?: ReactNode
  icon?: ReactNode
  className?: string
}

export function EmptyCard({ message = 'No items', description, action, icon, className }: EmptyCardProps) {
  return (
    <div className={cn('border border-dashed border-border rounded-lg', className)}>
      <EmptyState>
        {icon && <EmptyStateIcon>{icon}</EmptyStateIcon>}
        <EmptyStateTitle>{message}</EmptyStateTitle>
        {description && <EmptyStateDescription>{description}</EmptyStateDescription>}
        {action && <EmptyStateAction>{action}</EmptyStateAction>}
      </EmptyState>
    </div>
  )
}

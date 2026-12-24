'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'
import { Card, CardContent } from './card'
import {
  EmptyState,
  EmptyStateAction,
  EmptyStateDescription,
  EmptyStateIcon,
  EmptyStateTitle,
} from './empty-state'

interface EmptyCardProps {
  message?: string
  description?: string
  action?: ReactNode
  icon?: ReactNode
  className?: string
  /** Surface variant. Default 'empty' (dashed border). */
  variant?: 'empty' | 'solid'
}

/**
 * Empty card — a `Card` surface variant for empty states. Composes `Card`
 * instead of forking its own bound.
 */
export function EmptyCard({
  message = 'No items',
  description,
  action,
  icon,
  className,
  variant = 'empty',
}: EmptyCardProps) {
  const surface =
    variant === 'solid'
      ? 'border border-border rounded-lg bg-card'
      : 'border border-dashed border-border rounded-lg'

  return (
    <Card className={cn(surface, className)}>
      <CardContent className="p-4">
        <EmptyState>
          {icon && <EmptyStateIcon>{icon}</EmptyStateIcon>}
          <EmptyStateTitle>{message}</EmptyStateTitle>
          {description && <EmptyStateDescription>{description}</EmptyStateDescription>}
          {action && <EmptyStateAction>{action}</EmptyStateAction>}
        </EmptyState>
      </CardContent>
    </Card>
  )
}

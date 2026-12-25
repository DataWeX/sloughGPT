'use client'

import { type ReactNode } from 'react'

import { cn } from '../../lib/cn'
import { Badge, type BadgeProps } from '../ui/badge'

const toneToVariant: Record<string, BadgeProps['variant']> = {
  default: 'secondary',
  success: 'success',
  warning: 'warning',
  destructive: 'error',
  info: 'primary',
}

const toneToSize: Record<string, BadgeProps['size']> = {
  sm: 'sm',
  md: 'default',
}

export interface StatusBadgeProps {
  /** Status label text */
  children: ReactNode
  /** Status tone */
  tone?: 'default' | 'success' | 'warning' | 'destructive' | 'info'
  /** Size variant */
  size?: 'sm' | 'md'
  /** Additional CSS classes */
  className?: string
}

/**
 * Status badge — a `Badge` with status-toned coloring. Composes `Badge`
 * rather than forking its own class set.
 */
export function StatusBadge({ children, tone = 'default', size = 'sm', className }: StatusBadgeProps) {
  return (
    <Badge as="span" variant={toneToVariant[tone]} size={toneToSize[size]} className={className}>
      {children}
    </Badge>
  )
}
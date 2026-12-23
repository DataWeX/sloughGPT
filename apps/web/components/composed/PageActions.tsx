'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

interface PageActionsProps {
  /** Primary action (right-aligned, prominent). */
  primary?: ReactNode
  /** Secondary actions (left of primary). */
  secondary?: ReactNode
  /** Additional actions (overflow, far right). */
  trailing?: ReactNode
  /** Arbitrary children rendered as the primary action area. */
  children?: ReactNode
  /** Stack vertically on mobile. */
  responsive?: boolean
  className?: string
}

/**
 * Consistent action bar for page headers.
 *
 * Provides a uniform layout for page-level actions (create, save, delete, etc.)
 * so every page has the same action placement and responsive behavior.
 *
 * @example
 * ```tsx
 * <PageActions
 *   primary={<Button>Create</Button>}
 *   secondary={<Button variant="outline">Import</Button>}
 * />
 * ```
 */
export function PageActions({
  primary,
  secondary,
  trailing,
  children,
  responsive = true,
  className,
}: PageActionsProps) {
  if (!primary && !secondary && !trailing && !children) return null
  return (
    <div
      className={cn(
        'flex items-center gap-2',
        responsive && 'flex-col sm:flex-row sm:justify-end',
        className,
      )}
    >
      {secondary && <div className="flex items-center gap-2">{secondary}</div>}
      {primary && <div className="flex items-center gap-2">{primary}</div>}
      {trailing && <div className="flex items-center gap-2 ml-auto">{trailing}</div>}
      {children && <div className="flex items-center gap-2">{children}</div>}
    </div>
  )
}

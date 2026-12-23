'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface ListSectionProps {
  /** Section title. */
  title?: string
  /** Optional description below the title. */
  description?: string
  /** List rows. */
  children?: ReactNode
  className?: string
}

/**
 * Compact list bound: caption header (not a document heading) + bordered,
 * divided body. Kept separate from `Section` because its header is a caption,
 * not a section heading.
 */
export function ListSection({ title, description, children, className }: ListSectionProps) {
  if (!children && !title && !description) return null

  return (
    <div className={cn('space-y-1', className)}>
      {(title || description) && (
        <div className="px-3 pb-1">
          {title && <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">{title}</p>}
          {description && <p className="text-xs text-muted-foreground mt-0.5">{description}</p>}
        </div>
      )}
      {children && <div className="border border-border rounded-lg overflow-hidden divide-y divide-border">{children}</div>}
    </div>
  )
}

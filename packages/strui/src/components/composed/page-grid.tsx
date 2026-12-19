'use client'

import type { ReactNode } from 'react'
import { cn } from '../../lib/cn'

interface PageGridProps {
  children: ReactNode
  /** Responsive column count (mobile always 1). */
  columns?: 1 | 2 | 3 | 4 | 5
  /** Gap between grid items. */
  gap?: '1' | '1.5' | '2' | '3' | '4' | '6'
  /** Break out of PageContainer's max-width centering to span full width. */
  fullWidth?: boolean
  className?: string
}

/**
 * Responsive page grid — the standard multi-column layout for pages.
 * Mobile always stacks single-column; desktop uses the declared column count.
 * Use inside PageContainer; set fullWidth to edge-to-edge when the page
 * itself is full-width (dashboards, kanban, wide catalogs).
 */
export function PageGrid({
  children,
  columns = 1,
  gap = '3',
  fullWidth = false,
  className,
}: PageGridProps) {
  const cols = {
    1: 'grid-cols-1',
    2: 'grid-cols-1 sm:grid-cols-2',
    3: 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3',
    4: 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-4',
    5: 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5',
  }

  const gapClasses = {
    '1': 'gap-1',
    '1.5': 'gap-1.5',
    '2': 'gap-2',
    '3': 'gap-3',
    '4': 'gap-4',
    '6': 'gap-6',
  }

  return (
    <div
      className={cn(
        'grid w-full',
        cols[columns],
        gapClasses[gap],
        fullWidth ? 'max-w-none' : 'max-w-7xl mx-auto',
        className,
      )}
    >
      {children}
    </div>
  )
}

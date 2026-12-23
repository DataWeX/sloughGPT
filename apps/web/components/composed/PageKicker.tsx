import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

export interface PageKickerProps {
  /** Category label text (e.g. "Knowledge", "Training", "Settings"). */
  children: ReactNode
  /** Additional CSS classes. */
  className?: string
}

/**
 * Page kicker — small category label above the page title.
 *
 * Ties pages in the same app section together visually. Every page in a
 * section (Knowledge, Training, Settings, …) shares the same kicker text
 * so the site feels coherent instead of a collection of standalone pages.
 *
 * Renders as a small uppercase label with letter-spacing. Place it above
 * the page title, or pass `kicker` to `PageContainer`.
 *
 * @example
 * ```tsx
 * <PageKicker>Knowledge</PageKicker>
 * <h1 className="sl-h1">Memory</h1>
 * ```
 */
export function PageKicker({ children, className }: PageKickerProps) {
  return (
    <span
      className={cn(
        'text-xs font-medium text-muted-foreground/60 uppercase tracking-wider mb-2 block',
        className,
      )}
    >
      {children}
    </span>
  )
}

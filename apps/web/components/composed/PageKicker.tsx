'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

type PageKickerSize = 'sm' | 'md'
type PageKickerTone = 'default' | 'primary' | 'accent'

interface PageKickerProps {
  /** Category label text (e.g. "Knowledge", "Training", "Settings"). */
  children: ReactNode
  /** Size variant — sm for compact headers, md (default) for standard. */
  size?: PageKickerSize
  /** Tone variant — default muted, primary for active section, accent for emphasis. */
  tone?: PageKickerTone
  /** Optional leading icon. */
  icon?: ReactNode
  /** Additional CSS classes. */
  className?: string
}

const sizeClasses: Record<PageKickerSize, string> = {
  sm: 'text-[11px] tracking-widest',
  md: 'text-xs tracking-wider',
}

const toneClasses: Record<PageKickerTone, string> = {
  default: 'text-muted-foreground/60',
  primary: 'text-primary/80',
  accent: 'text-accent/80',
}

/**
 * Page kicker — small category label above the page title.
 *
 * Ties pages in the same app section together visually. Every page in a
 * section (Knowledge, Training, Settings, …) shares the same kicker text
 * so the site feels coherent instead of a collection of standalone pages.
 *
 * Renders as a small uppercase label with letter-spacing, matching the
 * SectionLabel visual style but at page scope.
 *
 * @example
 * ```tsx
 * <PageKicker>Knowledge</PageKicker>
 * <PageContainer title="Memory" subtitle="Manage facts the AI remembers" />
 * ```
 */
export function PageKicker({
  children,
  size = 'md',
  tone = 'default',
  icon,
  className,
}: PageKickerProps) {
  return (
    <span
      role="doc-subtitle"
      className={cn(
        'font-medium uppercase mb-2 block',
        sizeClasses[size],
        toneClasses[tone],
        className,
      )}
    >
      {icon ? <span className="inline-flex items-center mr-1.5 align-middle">{icon}</span> : null}
      {children}
    </span>
  )
}

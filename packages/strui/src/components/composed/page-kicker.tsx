import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export type PageKickerSize = 'sm' | 'md'
export type PageKickerTone = 'default' | 'primary' | 'accent'

export interface PageKickerProps {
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

/** Small uppercase category label above a page title. */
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
      className={cn('font-medium uppercase mb-2 block', sizeClasses[size], toneClasses[tone], className)}
    >
      {icon ? <span className="inline-flex items-center mr-1.5 align-middle">{icon}</span> : null}
      {children}
    </span>
  )
}
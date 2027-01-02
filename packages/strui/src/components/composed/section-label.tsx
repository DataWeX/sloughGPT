import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface SectionLabelProps {
  children: ReactNode
  className?: string
}

/** Uppercase micro-label that groups a section of content. */
export function SectionLabel({ children, className }: SectionLabelProps) {
  return (
    <span
      className={cn(
        'text-xs font-medium text-muted-foreground/60 uppercase tracking-wider mb-1.5 block',
        className,
      )}
    >
      {children}
    </span>
  )
}
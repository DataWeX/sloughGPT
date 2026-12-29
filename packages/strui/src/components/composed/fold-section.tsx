'use client'

import type { ReactNode } from 'react'

import { ChevronDownIcon } from '../../lib/icons'
import { cn } from '../../lib/cn'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '../ui/collapsible'

export interface FoldSectionProps {
  /** Visible heading in the summary row. */
  heading: ReactNode
  /** Collapsible content. */
  children: ReactNode
  /** Accessible name for the disclosure trigger. */
  'aria-label'?: string
  /** Test id for the disclosure trigger. */
  'data-testid'?: string
  /** Controlled open state. */
  open?: boolean
  /** Initial open state (uncontrolled). */
  defaultOpen?: boolean
  /** Fired when open state changes. */
  onOpenChange?: (open: boolean) => void
  /** DOM id. */
  id?: string
  /** Additional CSS classes. */
  className?: string
}

/**
 * Collapsible block — `Collapsible` with a heading trigger and chevron.
 * Composes `Collapsible` rather than forking its own open/close logic.
 */
export function FoldSection({
  heading,
  children,
  className,
  open,
  defaultOpen,
  onOpenChange,
  id,
  'aria-label': ariaLabel,
  'data-testid': dataTestId,
}: FoldSectionProps) {
  return (
    <Collapsible
      open={open}
      defaultOpen={defaultOpen}
      onOpenChange={onOpenChange}
      id={id}
      className={cn('group rounded-none border border-border bg-card/30 open:bg-card/50', className)}
    >
      <CollapsibleTrigger
        aria-label={ariaLabel}
        data-testid={dataTestId}
        className={cn(
          'flex cursor-pointer list-none items-center justify-between gap-2 px-4 py-3 text-left text-sm font-semibold text-foreground',
          className && 'group',
        )}
      >
        <span className="min-w-0">{heading}</span>
        <ChevronDownIcon
          className="h-4 w-4 shrink-0 text-muted-foreground transition-transform duration-200 group-open:rotate-180"
        />
      </CollapsibleTrigger>
      <CollapsibleContent className="border-t border-border px-4 py-3 text-sm text-muted-foreground">
        <div>{children}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}

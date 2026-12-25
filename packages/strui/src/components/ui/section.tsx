'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface SectionSlotProps {
  children: ReactNode
  className?: string
}

export function SectionTitle({ children, className }: SectionSlotProps) {
  return <h2 className={cn('text-lg font-semibold tracking-tight text-foreground', className)}>{children}</h2>
}

export function SectionDescription({ children, className }: SectionSlotProps) {
  return <p className={cn('text-xs text-muted-foreground mt-0.5', className)}>{children}</p>
}

export function SectionBody({ children, className }: SectionSlotProps) {
  return <div className={cn('mt-4', className)}>{children}</div>
}

export function SectionFooter({ children, className }: SectionSlotProps) {
  return <div className={cn('mt-3 pt-3 border-t border-border/40', className)}>{children}</div>
}

export interface SectionProps {
  title?: string
  description?: string
  action?: ReactNode
  children?: ReactNode
  spacing?: 'sm' | 'md' | 'lg'
  bordered?: boolean
  className?: string
  testId?: string
}

const spacingClasses = { sm: 'mt-4', md: 'mt-6', lg: 'mt-8' }
const listBodyClassName = 'overflow-hidden border border-border rounded-lg divide-y divide-border'

/**
 * Canonical section bound: page spacing, a composed header (title,
 * description, action), and an optional bordered, divided body for lists.
 *
 * `ListSection` and `CardDeck` are separate bounds with their own header
 * semantics (caption vs. section heading); they do not duplicate this API.
 */
export function Section({
  title,
  description,
  action,
  children,
  spacing = 'md',
  bordered = false,
  className,
  testId,
}: SectionProps) {
  if (!children && !title && !description && !action) return null

  return (
    <section className={cn(spacingClasses[spacing], className)} data-testid={testId}>
      {title || description || action ? (
        <div className={cn('flex items-center justify-between gap-2', bordered ? 'mb-3' : 'mb-4')}>
          <div className="min-w-0">
            {title && <SectionTitle>{title}</SectionTitle>}
            {description && <SectionDescription>{description}</SectionDescription>}
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </div>
      ) : null}
      {children && <SectionBody className={bordered ? listBodyClassName : undefined}>{children}</SectionBody>}
    </section>
  )
}
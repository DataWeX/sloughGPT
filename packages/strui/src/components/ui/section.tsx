'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'
import { SectionHeader } from '../composed/section-header'

export interface SectionProps {
  /** Section title. */
  title?: string
  /** Optional description below the title. */
  description?: string
  /** Optional action cluster (buttons, menus). */
  action?: ReactNode
  /** Section content. */
  children?: ReactNode
  /** Spacing between sections. */
  spacing?: 'sm' | 'md' | 'lg'
  /** Render the body as a bordered, divided list. */
  bordered?: boolean
  className?: string
  /** Test ID. */
  testId?: string
}

const spacingClasses = {
  sm: 'mt-4',
  md: 'mt-6',
  lg: 'mt-8',
}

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
        <SectionHeader title={title} description={description} action={action} border={!bordered} />
      ) : null}
      {children && <div className={cn('mt-4', bordered && listBodyClassName)}>{children}</div>}
    </section>
  )
}

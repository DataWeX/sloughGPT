'use client'

import type { ReactNode } from 'react'
import { cn } from '../../lib/cn'
import { SectionHeader } from './section-header'
import { FoldSection } from './fold-section'

interface PageSectionProps {
  /** Section title — rendered as sl-h2 via SectionHeader. */
  title?: string
  /** Optional subtitle below title. */
  description?: string
  /** Right-aligned action cluster (buttons, toggles). */
  action?: ReactNode
  /** When true, wraps content in a collapsible FoldSection. */
  fold?: boolean
  /** Heading text for the fold summary (defaults to title). */
  foldHeading?: ReactNode
  children: ReactNode
  className?: string
  headerClassName?: string
}

/**
 * Standard page section: SectionHeader + content wrapper with consistent
 * spacing. Replaces hand-rolled section patterns (raw Card stacks, inline
 * grid gaps, duplicated SettingsSection logic).
 *
 * Use fold for secondary/advanced content that shouldn't compete with the
 * page's primary section for attention.
 */
export function PageSection({
  title,
  description,
  action,
  fold = false,
  foldHeading,
  children,
  className,
  headerClassName,
}: PageSectionProps) {
  const header = (
    <SectionHeader title={title} description={description} action={action} className={headerClassName} />
  )
  const content = <div className="space-y-3">{children}</div>

  if (fold) {
    return (
      <FoldSection heading={foldHeading || title} className={className}>
        {content}
      </FoldSection>
    )
  }

  return (
    <div className={cn('space-y-4', className)}>
      {(title || description || action) && header}
      {content}
    </div>
  )
}

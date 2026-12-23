'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'
import { SectionHeader } from '@sloughgpt/strui'

interface PageSectionProps {
  /** Section title. */
  title: string
  /** Optional description below the title. */
  description?: string
  /** Optional action cluster (buttons, menus). */
  action?: ReactNode
  /** Section content. */
  children: ReactNode
  /** Spacing between sections. */
  spacing?: 'sm' | 'md' | 'lg'
  className?: string
  /** Test ID. */
  testId?: string
}

const spacingClasses = {
  sm: 'mt-4',
  md: 'mt-6',
  lg: 'mt-8',
}

/**
 * Consistent page section wrapper.
 *
 * Provides uniform spacing and a section header so every page section
 * looks the same. Use inside PageContainer for multi-section pages.
 *
 * @example
 * ```tsx
 * <PageSection title="Recent Activity" description="Last 24 hours">
 *   <ActivityList />
 * </PageSection>
 * ```
 */
export function PageSection({
  title,
  description,
  action,
  children,
  spacing = 'md',
  className,
  testId,
}: PageSectionProps) {
  return (
    <section className={cn(spacingClasses[spacing], className)} data-testid={testId}>
      <SectionHeader title={title} description={description} action={action} />
      <div className="mt-4">{children}</div>
    </section>
  )
}

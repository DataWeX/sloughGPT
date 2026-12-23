'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface SectionSlotProps {
  children: ReactNode
  className?: string
}

export function SectionHeader({ children, className }: SectionSlotProps) {
  return <div className={cn('mb-3', className)}>{children}</div>
}

export function SectionTitle({ children, className }: SectionSlotProps) {
  return <h2 className={cn('text-lg font-semibold tracking-tight text-foreground', className)}>{children}</h2>
}

export function SectionDescription({ children, className }: SectionSlotProps) {
  return <p className={cn('text-xs text-muted-foreground mt-0.5', className)}>{children}</p>
}

export function SectionBody({ children, className }: SectionSlotProps) {
  return <div className={cn('mt-3', className)}>{children}</div>
}

export function SectionFooter({ children, className }: SectionSlotProps) {
  return <div className={cn('mt-3 pt-3 border-t border-border/40', className)}>{children}</div>
}

export interface SectionProps {
  title?: string
  description?: string
  children?: ReactNode
  /** Spacing between sections. */
  spacing?: 'sm' | 'md' | 'lg'
  /** Bordered body (list-section style). */
  bordered?: boolean
  className?: string
}

const spacingClasses = { sm: 'mt-4', md: 'mt-6', lg: 'mt-8' }

export function Section({ title, description, children, spacing = 'md', bordered, className }: SectionProps) {
  if (!children && !title && !description) return null
  return (
    <section className={cn(spacingClasses[spacing], className)}>
      {(title || description) && (
        <SectionHeader>
          {title && <SectionTitle>{title}</SectionTitle>}
          {description && <SectionDescription>{description}</SectionDescription>}
        </SectionHeader>
      )}
      {children && (
        <SectionBody className={bordered ? 'border border-border rounded-lg overflow-hidden divide-y divide-border' : undefined}>
          {children}
        </SectionBody>
      )}
    </section>
  )
}

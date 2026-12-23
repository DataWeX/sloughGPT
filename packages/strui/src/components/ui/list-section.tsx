'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface ListSectionSlotProps {
  children: ReactNode
  className?: string
}

export function ListSectionHeader({ children, className }: ListSectionSlotProps) {
  return <div className={cn('px-3 pb-1', className)}>{children}</div>
}

export function ListSectionTitle({ children, className }: ListSectionSlotProps) {
  return <p className={cn('text-xs font-semibold text-muted-foreground uppercase tracking-wider', className)}>{children}</p>
}

export function ListSectionDescription({ children, className }: ListSectionSlotProps) {
  return <p className={cn('text-xs text-muted-foreground mt-0.5', className)}>{children}</p>
}

export function ListSectionBody({ children, className }: ListSectionSlotProps) {
  return <div className={cn('border border-border rounded-lg overflow-hidden divide-y divide-border', className)}>{children}</div>
}

export interface ListSectionProps {
  title?: string
  description?: string
  children?: ReactNode
  className?: string
}

export function ListSection({ title, description, children, className }: ListSectionProps) {
  if (!children && !title && !description) return null
  return (
    <div className={cn('space-y-1', className)}>
      {(title || description) && (
        <ListSectionHeader>
          {title && <ListSectionTitle>{title}</ListSectionTitle>}
          {description && <ListSectionDescription>{description}</ListSectionDescription>}
        </ListSectionHeader>
      )}
      {children && <ListSectionBody>{children}</ListSectionBody>}
    </div>
  )
}

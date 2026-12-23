'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'
import { Row } from './Row'

export interface StatusRowSlotProps {
  children: ReactNode
  className?: string
}

export function StatusRowLabel({ children, className }: StatusRowSlotProps) {
  return <span className={cn('text-xs text-muted-foreground', className)}>{children}</span>
}

export function StatusRowValue({ children, className }: StatusRowSlotProps) {
  return <span className={cn('text-xs font-medium text-foreground', className)}>{children}</span>
}

export function StatusRowIcon({ children, className }: StatusRowSlotProps) {
  return <span className={cn('inline-flex items-center', className)}>{children}</span>
}

export interface StatusRowProps {
  children?: ReactNode
  className?: string
}

export function StatusRow({ children, className }: StatusRowProps) {
  if (!children) return null
  return (
    <Row justify="between" className={className}>
      {children}
    </Row>
  )
}

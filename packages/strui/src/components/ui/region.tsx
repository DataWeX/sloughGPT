'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface RegionSlotProps {
  children: ReactNode
  className?: string
}

export function RegionHeader({ children, className }: RegionSlotProps) {
  return <header className={cn('flex items-center justify-between gap-2 px-4 py-3 border-b border-border/40', className)}>{children}</header>
}

export function RegionBody({ children, className }: RegionSlotProps) {
  return <div className={cn('overflow-auto min-h-0', className)}>{children}</div>
}

export function RegionFooter({ children, className }: RegionSlotProps) {
  return <footer className={cn('flex items-center justify-between gap-2 px-4 py-3 border-t border-border/40', className)}>{children}</footer>
}

export interface RegionProps {
  children?: ReactNode
  /** Pin footer at bottom of region. */
  footer?: ReactNode
  className?: string
}

export function Region({ children, footer, className }: RegionProps) {
  if (!children && !footer) return null
  return (
    <section className={cn('flex flex-col h-full min-h-0', className)}>
      {children && <RegionBody>{children}</RegionBody>}
      {footer && <RegionFooter>{footer}</RegionFooter>}
    </section>
  )
}

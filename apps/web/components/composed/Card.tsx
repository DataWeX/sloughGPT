'use client'

import type { ReactNode } from 'react'

import { cn } from '@sloughgpt/strui'

/* ── Individual composable components ─────────────────────── */

export interface CardSlotProps {
  children: ReactNode
  className?: string
}

export function CardHeader({ children, className }: CardSlotProps) {
  return <div className={cn('flex items-center justify-between gap-2 px-4 py-3 border-b border-border/40', className)}>{children}</div>
}

export function CardTitle({ children, className }: CardSlotProps) {
  return <h3 className={cn('text-sm font-medium text-foreground', className)}>{children}</h3>
}

export function CardDescription({ children, className }: CardSlotProps) {
  return <p className={cn('text-xs text-muted-foreground', className)}>{children}</p>
}

export function CardBody({ children, className }: CardSlotProps) {
  return <div className={cn('px-4 py-3', className)}>{children}</div>
}

export function CardContent({ children, className }: CardSlotProps) {
  return <div className={cn('px-4 py-3', className)}>{children}</div>
}

export function CardFooter({ children, className }: CardSlotProps) {
  return <div className={cn('flex items-center justify-between gap-2 px-4 py-3 border-t border-border/40', className)}>{children}</div>
}

export function CardActions({ children, className }: CardSlotProps) {
  return <div className={cn('flex items-center gap-2', className)}>{children}</div>
}

export function CardDropdown({ children, className }: CardSlotProps) {
  return <div className={cn('relative', className)}>{children}</div>
}

/* ── Root ───────────────────────────────────────────────────── */

export interface CardProps {
  children?: ReactNode
  className?: string
  /** Hover effect. */
  hover?: boolean
}

export function Card({ children, className, hover }: CardProps) {
  if (!children) return null
  return (
    <div className={cn(
      'rounded-lg border border-border/40 bg-card overflow-hidden',
      hover && 'transition-colors hover:border-border/60 hover:bg-card/80',
      className,
    )}>
      {children}
    </div>
  )
}

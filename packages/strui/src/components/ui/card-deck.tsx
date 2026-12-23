'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface CardDeckSlotProps {
  children: ReactNode
  className?: string
}

export function CardDeckHeader({ children, className }: CardDeckSlotProps) {
  return <div className={cn('px-4 py-3 border-b border-border', className)}>{children}</div>
}

export function CardDeckTitle({ children, className }: CardDeckSlotProps) {
  return <p className={cn('font-semibold text-sm text-foreground', className)}>{children}</p>
}

export function CardDeckDescription({ children, className }: CardDeckSlotProps) {
  return <p className={cn('text-xs text-muted-foreground mt-0.5', className)}>{children}</p>
}

export function CardDeckBody({ children, className }: CardDeckSlotProps) {
  return <div className={cn('p-4', className)}>{children}</div>
}

export function CardDeckFooter({ children, className }: CardDeckSlotProps) {
  return <div className={cn('px-4 py-3 border-t border-border bg-muted/30', className)}>{children}</div>
}

export interface CardDeckProps {
  title?: string
  description?: string
  footer?: ReactNode
  children?: ReactNode
  className?: string
}

export function CardDeck({ title, description, footer, children, className }: CardDeckProps) {
  if (!children && !title && !description && !footer) return null
  return (
    <div className={cn('border border-border rounded-lg overflow-hidden bg-card', className)}>
      {(title || description) && (
        <CardDeckHeader>
          {title && <CardDeckTitle>{title}</CardDeckTitle>}
          {description && <CardDeckDescription>{description}</CardDeckDescription>}
        </CardDeckHeader>
      )}
      {children && <CardDeckBody>{children}</CardDeckBody>}
      {footer && <CardDeckFooter>{footer}</CardDeckFooter>}
    </div>
  )
}

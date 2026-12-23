'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'
import { Card, CardContent, CardFooter, CardHeader } from './card'

export interface CardDeckProps {
  title?: string
  description?: string
  footer?: ReactNode
  children?: ReactNode
  className?: string
}

/**
 * Card deck bound: a `Card` surface with a compact header, body, and muted
 * footer. Composition, not a second slot vocabulary.
 */
export function CardDeck({ title, description, footer, children, className }: CardDeckProps) {
  if (!children && !title && !description && !footer) return null

  return (
    <Card className={cn('overflow-hidden', className)}>
      {(title || description) && (
        <CardHeader className="px-4 py-3">
          {title && <p className="font-semibold text-sm text-foreground">{title}</p>}
          {description && <p className="text-xs text-muted-foreground mt-0.5">{description}</p>}
        </CardHeader>
      )}
      {children && <CardContent>{children}</CardContent>}
      {footer && <CardFooter className="px-4 py-3 border-t border-border bg-muted/30">{footer}</CardFooter>}
    </Card>
  )
}

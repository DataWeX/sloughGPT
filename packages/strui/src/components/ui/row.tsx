'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface RowProps {
  children?: ReactNode
  gap?: 'none' | 'sm' | 'md' | 'lg'
  align?: 'start' | 'center' | 'end' | 'stretch' | 'baseline'
  justify?: 'start' | 'center' | 'end' | 'between' | 'around'
  wrap?: boolean
  className?: string
}

const gapClasses = { none: 'gap-0', sm: 'gap-1', md: 'gap-2', lg: 'gap-4' }
const alignClasses = { start: 'items-start', center: 'items-center', end: 'items-end', stretch: 'items-stretch', baseline: 'items-baseline' }
const justifyClasses = { start: 'justify-start', center: 'justify-center', end: 'justify-end', between: 'justify-between', around: 'justify-around' }

export function Row({ children, gap = 'md', align = 'center', justify = 'start', wrap = false, className }: RowProps) {
  if (!children) return null
  return (
    <div className={cn('flex flex-row', wrap && 'flex-wrap', gapClasses[gap], alignClasses[align], justifyClasses[justify], className)}>
      {children}
    </div>
  )
}

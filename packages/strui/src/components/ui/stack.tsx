'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface StackProps {
  children?: ReactNode
  mobile?: 'row' | 'col'
  desktop?: 'row' | 'col'
  gap?: 'none' | 'sm' | 'md' | 'lg'
  align?: 'start' | 'center' | 'end' | 'stretch'
  justify?: 'start' | 'center' | 'end' | 'between'
  className?: string
}

const gapClasses = { none: 'gap-0', sm: 'gap-1', md: 'gap-2', lg: 'gap-4' }
const alignClasses = { start: 'items-start', center: 'items-center', end: 'items-end', stretch: 'items-stretch' }
const justifyClasses = { start: 'justify-start', center: 'justify-center', end: 'justify-end', between: 'justify-between' }

export function Stack({ children, mobile = 'col', desktop = 'row', gap = 'md', align = 'center', justify = 'start', className }: StackProps) {
  if (!children) return null
  return (
    <div className={cn('flex', mobile === 'col' ? 'flex-col' : 'flex-row', desktop === 'col' ? 'sm:flex-col' : 'sm:flex-row', gapClasses[gap], alignClasses[align], justifyClasses[justify], className)}>
      {children}
    </div>
  )
}

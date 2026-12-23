'use client'

import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'

export interface FormSlotProps {
  children: ReactNode
  className?: string
}

export function Field({ children, className }: FormSlotProps) {
  return <div className={cn('flex flex-col gap-1.5', className)}>{children}</div>
}

export function FormLabel({ children, className }: FormSlotProps) {
  return <label className={cn('text-xs font-medium text-foreground', className)}>{children}</label>
}

export function FormDescription({ children, className }: FormSlotProps) {
  return <p className={cn('text-xs text-muted-foreground', className)}>{children}</p>
}

export function FormError({ children, className }: FormSlotProps) {
  return <p className={cn('text-xs text-destructive', className)}>{children}</p>
}

export function FormActions({ children, className }: FormSlotProps) {
  return <div className={cn('flex items-center gap-2 justify-end', className)}>{children}</div>
}

export interface FormProps {
  children?: ReactNode
  className?: string
  onSubmit?: (e: React.FormEvent) => void
}

export function Form({ children, className, onSubmit }: FormProps) {
  if (!children) return null
  return (
    <form className={cn('flex flex-col gap-4', className)} onSubmit={onSubmit}>
      {children}
    </form>
  )
}

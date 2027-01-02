'use client'

import type { ReactNode } from 'react'

import { Label } from '../ui/label'
import { cn } from '../../lib/cn'

export interface FieldProps {
  /** Field label. Renders as an uppercase label bound above the control. */
  label?: string
  /** Hint/description text below the control (hidden when `error` is set). */
  description?: string
  /** Error message. Renders as an alert and hides description. */
  error?: string
  /** Field id for label-to-control association. */
  id?: string
  /** Marks field as required (renders asterisk on label). */
  required?: boolean
  /** Disabled state. */
  disabled?: boolean
  /** Field density. Default 'md'. */
  size?: 'sm' | 'md' | 'lg'
  className?: string
  /** Field control and any additional content. */
  children?: ReactNode
}

const sizeGap = {
  sm: 'space-y-1',
  md: 'space-y-2',
  lg: 'space-y-3',
}

/**
 * Form field bound: label, control, and validation/hint text stacked with
 * design-system spacing. Composes `Label` for the label part; the control
 * (input, select, textarea, etc.) is passed as `children`.
 *
 * Accessibility: `id` links the `<Label>` to the control via `htmlFor`;
 * error text renders with `role="alert"` so screen readers announce it.
 */
export function Field({
  label,
  description,
  error,
  id,
  required,
  disabled,
  size = 'md',
  className,
  children,
}: FieldProps) {
  const errorId = id ? `${id}-error` : undefined
  const descId = id ? `${id}-description` : undefined

  return (
    <div className={cn(sizeGap[size], className)}>
      {label && (
        <Label htmlFor={id} required={required} variant="uppercase">
          {label}
        </Label>
      )}
      {children}
      {error ? (
        <p id={errorId} className="text-xs text-destructive-text" role="alert">
          {error}
        </p>
      ) : description ? (
        <p id={descId} className="text-xs text-muted-foreground">{description}</p>
      ) : null}
    </div>
  )
}

export interface FormSlotProps {
  children: ReactNode
  className?: string
}

export function FormDescription({ children, className }: FormSlotProps) {
  return <p className={cn('text-xs text-muted-foreground', className)}>{children}</p>
}

export function FormError({ children, className }: FormSlotProps) {
  return <p className={cn('text-xs text-destructive-text', className)}>{children}</p>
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
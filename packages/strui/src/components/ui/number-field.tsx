'use client'

import { forwardRef } from 'react'

import { cn } from '../../lib/cn'
import { Input, type InputProps } from './input'

export interface NumberFieldProps extends Omit<InputProps, 'type' | 'onChange' | 'value'> {
  value?: number | string
  onChange?: (value: number | string) => void
  min?: number
  max?: number
  step?: number
}

/**
 * Number field: an `Input` with increment/decrement steppers. Composition,
 * not a new bound — the steppers are the only added behavior.
 */
export const NumberField = forwardRef<HTMLInputElement, NumberFieldProps>(
  function NumberField({ value, onChange, min, max, step = 1, className, ...props }, ref) {
    const handleStep = (delta: number) => {
      const current = typeof value === 'number' ? value : value === '' || value === undefined ? 0 : Number(value)
      if (Number.isNaN(current)) return
      let next = current + delta * step
      if (min !== undefined) next = Math.max(min, next)
      if (max !== undefined) next = Math.min(max, next)
      onChange?.(next)
    }
    return (
      <div className="relative flex items-center">
        <Input
          ref={ref}
          type="number"
          value={value}
          onChange={(e) => onChange?.(e.target.value === '' ? '' : Number(e.target.value))}
          min={min}
          max={max}
          step={step}
          className={cn('pr-8', className)}
          {...props}
        />
        <div className="absolute right-1 top-1/2 -translate-y-1/2 flex flex-col">
          <button
            type="button"
            aria-label="Increment"
            onClick={() => handleStep(1)}
            className="h-3.5 w-5 flex items-center justify-center text-muted-foreground hover:text-foreground transition-colors focus:outline-none leading-none"
          >
            <svg className="h-2.5 w-2.5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden>
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M5 15l7-7 7 7" />
            </svg>
          </button>
          <button
            type="button"
            aria-label="Decrement"
            onClick={() => handleStep(-1)}
            className="h-3.5 w-5 flex items-center justify-center text-muted-foreground hover:text-foreground transition-colors focus:outline-none leading-none"
          >
            <svg className="h-2.5 w-2.5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden>
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M19 9l-7 7-7-7" />
            </svg>
          </button>
        </div>
      </div>
    )
  },
)
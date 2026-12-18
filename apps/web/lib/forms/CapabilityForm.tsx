/**
 * CapabilityForm — form projection for a ToolSpec capability.
 *
 * Composes strui primitives. Explicit loading boolean. No form library.
 * Usage:
 *   import { CapabilityForm } from '@/lib/forms/CapabilityForm'
 *   import { CONTRACTS } from '@/lib/protocol/contracts.gen'
 *
 *   <CapabilityForm descriptor={CONTRACTS['training_start']} />
 */

'use client'

import { useState } from 'react'
import { FormField } from '@sloughgpt/strui/components/composed/form-field'
import { Input } from '@sloughgpt/strui/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@sloughgpt/strui/components/ui/select'
import { Checkbox } from '@sloughgpt/strui/components/ui/checkbox'
import { Button } from '@sloughgpt/strui/components/ui/button'
import { Textarea } from '@sloughgpt/strui/components/ui/textarea'
import { Label } from '@sloughgpt/strui/components/ui/label'
import { Separator } from '@sloughgpt/strui/components/ui/separator'
import type { ContractDescriptor, ContractName } from './protocol/contracts.gen'
import { extractFormFields, FormFieldDef, submitForm, FormSubmitResult } from './form-projection'

interface CapabilityFormProps {
  descriptor: ContractDescriptor
  onSuccess?: (data: unknown) => void
  onError?: (error: string) => void
  className?: string
}

export function CapabilityForm({ descriptor, onSuccess, onError, className }: CapabilityFormProps) {
  const fields = extractFormFields(descriptor)
  const [values, setValues] = useState<Record<string, unknown>>(
    Object.fromEntries(fields.map(f => [f.name, f.default ?? (f.type === 'boolean' ? false : '')]))
  )
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [submitResult, setSubmitResult] = useState<FormSubmitResult | null>(null)

  const handleChange = (name: string, value: unknown) => {
    setValues(prev => ({ ...prev, [name]: value }))
    if (errors[name]) {
      setErrors(prev => { const next = { ...prev }; delete next[name]; return next })
    }
  }

  const validate = (): boolean => {
    const newErrors: Record<string, string> = {}
    for (const field of fields) {
      if (field.required) {
        const v = values[field.name]
        if (v === '' || v === false || v === null || v === undefined) {
          newErrors[field.name] = `${field.label} is required`
        }
      }
      if (field.type === 'number' && field.min !== undefined) {
        const n = Number(values[field.name])
        if (!isNaN(n) && n < field.min) newErrors[field.name] = `Must be at least ${field.min}`
      }
      if (field.type === 'number' && field.max !== undefined) {
        const n = Number(values[field.name])
        if (!isNaN(n) && n > field.max) newErrors[field.name] = `Must be at most ${field.max}`
      }
    }
    setErrors(newErrors)
    return Object.keys(newErrors).length === 0
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!validate()) return

    setIsSubmitting(true)
    setSubmitResult(null)

    const result = await submitForm(descriptor, values)
    setSubmitResult(result)
    setIsSubmitting(false)

    if (result.ok) {
      onSuccess?.(result.data)
      setSubmitResult({ ok: true, data: result.data })
    } else {
      onError?.(result.error || 'Submission failed')
      setSubmitResult({ ok: false, error: result.error })
    }
  }

  const renderField = (field: FormFieldDef) => {
    const error = errors[field.name]
    const value = values[field.name]
    const id = `${descriptor.name}-${field.name}`

    switch (field.type) {
      case 'number':
        return (
          <FormField key={field.name} id={id} label={field.label} error={error} hint={field.description}>
            <Input
              id={id}
              type="number"
              value={value as string}
              onChange={e => handleChange(field.name, e.target.valueAsNumber)}
              min={field.min}
              max={field.max}
              step="any"
              aria-invalid={!!error}
              aria-describedby={error ? `${id}-error` : field.description ? `${id}-hint` : undefined}
            />
          </FormField>
        )

      case 'boolean':
        return (
          <FormField key={field.name} id={id} label={field.label} error={error} hint={field.description}>
            <div className="flex items-center gap-2">
              <Checkbox
                id={id}
                checked={value as boolean}
                onCheckedChange={checked => handleChange(field.name, checked)}
                aria-invalid={!!error}
              />
              <Label htmlFor={id} className="cursor-pointer">{field.label}</Label>
            </div>
          </FormField>
        )

      case 'select':
        return (
          <FormField key={field.name} id={id} label={field.label} error={error} hint={field.description}>
            <Select
              value={value as string}
              onValueChange={v => handleChange(field.name, v)}
              aria-invalid={!!error}
            >
              <SelectTrigger id={id}>
                <SelectValue placeholder="Select..." />
              </SelectTrigger>
              <SelectContent>
                {field.options?.map(opt => (
                  <SelectItem key={opt.value} value={opt.value}>{opt.label}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          </FormField>
        )

      case 'textarea':
        return (
          <FormField key={field.name} id={id} label={field.label} error={error} hint={field.description}>
            <Textarea
              id={id}
              value={value as string}
              onChange={e => handleChange(field.name, e.target.value)}
              aria-invalid={!!error}
              aria-describedby={error ? `${id}-error` : field.description ? `${id}-hint` : undefined}
            />
          </FormField>
        )

      default: // text
        return (
          <FormField key={field.name} id={id} label={field.label} error={error} hint={field.description}>
            <Input
              id={id}
              value={value as string}
              onChange={e => handleChange(field.name, e.target.value)}
              aria-invalid={!!error}
              aria-describedby={error ? `${id}-error` : field.description ? `${id}-hint` : undefined}
            />
          </FormField>
        )
    }
  }

  return (
    <form onSubmit={handleSubmit} className={className} noValidate>
      <div className="space-y-4">
        {fields.map(renderField)}

        <Separator />

        <div className="flex items-center gap-3">
          <Button type="submit" disabled={isSubmitting} className="w-full sm:w-auto">
            {isSubmitting ? 'Submitting...' : descriptor.idempotent ? 'Run' : 'Submit'}
          </Button>

          {submitResult?.ok && (
            <span className="text-sm text-success" role="status">
              ✓ {descriptor.name} complete
            </span>
          )}

          {submitResult?.ok === false && (
            <span className="text-sm text-destructive" role="alert">
              ✗ {submitResult.error}
            </span>
          )}
        </div>
      </div>
    </form>
  )
}

/** Convenience: get a capability's form by name from the generated contracts */
export function getCapabilityForm(name: ContractName): ContractDescriptor | null {
  // Import dynamically to avoid circular dependency at module load
  const contracts = (await import('./protocol/contracts.gen')).CONTRACTS
  return contracts[name] || null
}
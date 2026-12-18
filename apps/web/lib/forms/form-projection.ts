/**
 * Form Projection — derive a form from a ToolSpec/ContractDescriptor.
 *
 * One declaration (ToolSpec.params → JSON Schema) → form projection.
 * No separate form schema. Uses strui primitives + http-client.ts.
 */

import type { ContractDescriptor, ContractName } from './protocol/contracts.gen'
import { apiPost } from './http-client'

/** Map JSON Schema type → strui input variant */
export function schemaTypeToInputType(type: string, format?: string): 'text' | 'number' | 'select' | 'boolean' | 'textarea' {
  if (type === 'integer' || type === 'number') return 'number'
  if (type === 'boolean') return 'boolean'
  if (format === 'textarea' || type === 'string') return 'text' // fallback
  return 'text'
}

/** Form field derived from a single JSON Schema property */
export interface FormFieldDef {
  name: string
  label: string
  type: 'text' | 'number' | 'select' | 'boolean' | 'textarea'
  required: boolean
  description?: string
  default?: unknown
  options?: { value: string; label: string }[] // for select
  min?: number
  max?: number
}

/** Extract form fields from a ContractDescriptor's params (JSON Schema) */
export function extractFormFields(descriptor: ContractDescriptor): FormFieldDef[] {
  const schema = descriptor.params
  const properties = (schema.properties as Record<string, any>) || {}
  const required = new Set(schema.required || [])

  return Object.entries(properties).map(([name, prop]) => {
    const p = prop as any
    const field: FormFieldDef = {
      name,
      label: p.title || name.replace(/([A-Z])/g, ' $1').replace(/^./, c => c.toUpperCase()),
      type: schemaTypeToInputType(p.type, p.format),
      required: required.has(name),
      description: p.description,
      default: p.default,
    }

    if (p.enum) {
      field.type = 'select'
      field.options = p.enum.map((v: string) => ({ value: v, label: v }))
    }

    if (p.minimum !== undefined) field.min = p.minimum
    if (p.maximum !== undefined) field.max = p.maximum

    return field
  })
}

/** Form submission result */
export interface FormSubmitResult<T = unknown> {
  ok: boolean
  data?: T
  error?: string
}

/**
 * Submit form data to the capability's endpoint via http-client.ts.
 * Uses the descriptor's method/path — no raw fetch.
 */
export async function submitForm<T = unknown>(
  descriptor: ContractDescriptor,
  data: Record<string, unknown>
): Promise<FormSubmitResult<T>> {
  const method = descriptor.method.toLowerCase() as 'get' | 'post' | 'put' | 'patch' | 'delete'
  const fn = method === 'get' ? (await import('./http-client')).apiGet
    : method === 'post' ? (await import('./http-client')).apiPost
    : method === 'put' ? (await import('./http-client')).apiPut
    : method === 'patch' ? (await import('./http-client')).apiPatch
    : (await import('./http-client')).apiDelete

  try {
    const result = await fn<T>(descriptor.path, data)
    return { ok: true, data: result as T }
  } catch (e: any) {
    return { ok: false, error: e.message || 'Submission failed' }
  }
}

/** React hook for a capability's form — explicit loading state, strui composition */
export function useCapabilityForm<T = unknown>(descriptor: ContractDescriptor) {
  // This is the shape — implementation lives in the consumer component
  // to keep this library-free and explicit about loading boolean
  return {
    fields: extractFormFields(descriptor),
    submit: (data: Record<string, unknown>) => submitForm<T>(descriptor, data),
    loadingKey: `${descriptor.name}.submitting`,
    successMessage: `${descriptor.name} complete`,
  }
}
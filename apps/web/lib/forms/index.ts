/**
 * Forms projection layer — one declaration (ToolSpec) → form UI.
 *
 * Usage:
 *   import { CapabilityForm } from '@/lib/forms'
 *   import { CONTRACTS } from '@/lib/protocol/contracts.gen'
 *
 *   <CapabilityForm descriptor={CONTRACTS['training_start']} />
 */

export { CapabilityForm, getCapabilityForm } from './CapabilityForm'
export { extractFormFields, submitForm, type FormFieldDef, type FormSubmitResult } from './form-projection'
export { schemaTypeToInputType } from './form-projection'
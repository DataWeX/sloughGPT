// The `{ data: ... }` envelope does not promise the shape you asked for.
//
// List endpoints answer `{ data: [] }`. When a panel that asked for an object
// gets that, `res.data` is a truthy ARRAY — `res?.data ?? null` stores it, and
// the next `obj.field.sub` throws during render. Inside the workspace tabs one
// throwing panel used to take the whole tab down with it.
//
// Rule: only an object is usable as the object you asked for. Everything else
// (array, null, primitive) means "no data", and every tab already renders a
// sane empty state for null.
//
// Call sites that read `res?.data?.field ?? fallback` are safe without this
// helper (an array has no `field`); they must keep the `?.` if converted.

export function asRecord<T>(value: unknown): T | null {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as T) : null
}

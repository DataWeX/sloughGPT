// The `{ data: ... }` envelope does not promise the shape you asked for.
//
// list endpoints answer `{ data: [] }`; when a panel asking for an object gets
// that, `res.data` is a truthy ARRAY. `setUsage(res?.data ?? null)` then stores
// it, and the next `usage.members.total` throws — which, stacked inside a tab,
// blanks the whole section instead of one page.
//
// Rule: only an object is usable as the object you asked for. Everything else
// (array, null, string, undefined) is "no data", and every panel already
// renders a sane empty state for null.
//
// Other panel call sites read `res?.data?.field ?? fallback` — safe without this
// helper because an array has no `field`; they must keep the `?.` if converted.

export function asRecord<T>(value: unknown): T | null {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as T) : null
}

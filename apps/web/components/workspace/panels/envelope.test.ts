import { describe, expect, it } from 'vitest'
import { asRecord } from './envelope'

describe('asRecord — the { data } envelope promises nothing', () => {
  it('passes an object envelope through', () => {
    const usage = { workspace_id: 'ws-1', members: { total: 3 } }
    expect(asRecord<typeof usage>(usage)).toBe(usage)
  })

  it('rejects the empty-list envelope — the case that used to throw', () => {
    // GET /workspaces/{id}/usage on a degraded API answers { data: [] }.
    // `[] ?? null` is still `[]`, and `[].members.total` is a TypeError.
    expect(asRecord([])).toBeNull()
  })

  it('rejects null, undefined and primitives', () => {
    expect(asRecord(null)).toBeNull()
    expect(asRecord(undefined)).toBeNull()
    expect(asRecord('ok')).toBeNull()
    expect(asRecord(0)).toBeNull()
  })
})

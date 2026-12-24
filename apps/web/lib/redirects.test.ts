import { describe, expect, it } from 'vitest'

import { validateRedirectTable } from './redirects'

const routes = [{ path: '/' }, { path: '/chat' }, { path: '/training' }]

describe('validateRedirectTable', () => {
  it('accepts redirects to live routes (query ignored for resolution)', () => {
    expect(validateRedirectTable(routes, { '/old': '/chat' })).toEqual([])
    expect(validateRedirectTable(routes, { '/old': '/chat?tab=1' })).toEqual([])
  })

  it('flags redirects to unknown targets', () => {
    expect(validateRedirectTable(routes, { '/old': '/nope' })).toEqual([
      { source: '/old', target: '/nope', reason: 'unknown_target' },
    ])
  })

  it('follows redirect chains to a live final target', () => {
    expect(validateRedirectTable(routes, { '/a': '/b', '/b': '/chat' })).toEqual([])
  })

  it('flags cycles', () => {
    const issues = validateRedirectTable(routes, { '/a': '/b', '/b': '/a' })
    expect(issues.some((issue) => issue.reason === 'loop')).toBe(true)
  })

  it('flags a source that is itself a live route', () => {
    const issues = validateRedirectTable(routes, { '/chat': '/training' })
    expect(issues).toEqual(
      expect.arrayContaining([expect.objectContaining({ source: '/chat', reason: 'live_source' })]),
    )
  })

  it('flags a chain whose terminal target is missing', () => {
    const issues = validateRedirectTable(routes, { '/a': '/b', '/b': '/nope' })
    expect(issues).toEqual(
      expect.arrayContaining([expect.objectContaining({ source: '/b', reason: 'unknown_target' })]),
    )
  })
})
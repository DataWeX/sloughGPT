import { describe, expect, it } from 'vitest'
import { resolveRedirect, splitTarget, isIgnoredPath, REDIRECTS } from '../lib/redirects'
import { applyRedirect } from './redirect-plugin'
import type { ServerResponse } from 'node:http'

function mockRes() {
  const headers: Record<string, string> = {}
  const res = {
    statusCode: 200,
    ended: false,
    setHeader(k: string, v: string) {
      headers[k.toLowerCase()] = v
    },
    end() {
      this.ended = true
    },
    _headers: headers,
  }
  return res as typeof res & ServerResponse
}

describe('resolveRedirect / splitTarget', () => {
  it('maps legacy paths', () => {
    expect(resolveRedirect('/collections')).toBe('/datasets')
    expect(resolveRedirect('/voice')).toBe('/chat?mode=talk')
    expect(resolveRedirect('/errors')).toBe('/monitoring')
    expect(resolveRedirect('/settings')).toBeNull()
    expect(resolveRedirect('/_next/static/x.js')).toBeNull()
    expect(isIgnoredPath('/_next/static/x.js')).toBe(true)
  })

  it('splits query targets', () => {
    expect(splitTarget('/chat?mode=talk')).toEqual({ path: '/chat', search: '?mode=talk' })
    expect(splitTarget('/datasets')).toEqual({ path: '/datasets', search: '' })
  })

  it('has 60 entries matching proxy table', () => {
    // 2026-11-08: 48 -> 49 — /vm folded into /developer (route-map card 6/7).
    // 2026-12-02: 49 -> 60 — the tenancy surface became one page with five tabs
    // (card 20261201_102323). The 10 legacy aliases stay, retargeted at tabs;
    // the 9 old /workspace/* sub-routes, /settings/workspace and /users were
    // live pages, so they join the table now that their pages are gone.
    expect(Object.keys(REDIRECTS).length).toBe(60)
  })

  it('redirects the retired /mole page to the plugin surface', () => {
    // /mole stopped being a hardwired page (2026-10-28) — the checks are now
    // the Mole plugin's panel on /plugins-cloud.
    expect(resolveRedirect('/mole')).toBe('/plugins-cloud')
  })

  it('never redirects a live route away from itself', () => {
    // /files absorbed the /images page (card 7839a7c6). A redirect source on a
    // live route fires before routing (applyRedirect is unconditional), which
    // silently makes the page unreachable — that already happened once when
    // both /files and /images pointed at /developer.
    expect(resolveRedirect('/images')).toBe('/files')
    expect(resolveRedirect('/files')).toBeNull()
  })

  it('maps workspace legacy paths to the tab that now carries them', () => {
    // One page, five tabs. Every retired path lands on its tab directly — a 307
    // to a path that 307s again costs two round-trips and breaks the bookmark.
    expect(resolveRedirect('/workspace-dashboard')).toBe('/workspace')
    expect(resolveRedirect('/usage')).toBe('/workspace?tab=usage')
    expect(resolveRedirect('/audit-trail')).toBe('/workspace?tab=usage')
    expect(resolveRedirect('/members')).toBe('/workspace?tab=members')
    expect(resolveRedirect('/permissions')).toBe('/workspace?tab=members')
    expect(resolveRedirect('/users')).toBe('/workspace?tab=members')
    expect(resolveRedirect('/workspace-settings')).toBe('/workspace?tab=settings')
    expect(resolveRedirect('/settings/workspace')).toBe('/workspace?tab=settings')
    expect(resolveRedirect('/api-keys')).toBe('/workspace?tab=settings')
    expect(resolveRedirect('/notifications')).toBe('/workspace?tab=settings')
    expect(resolveRedirect('/shared-data')).toBe('/workspace?tab=data')
    expect(resolveRedirect('/workspace-search')).toBe('/workspace?tab=data')

    // the old sub-routes themselves
    expect(resolveRedirect('/workspace/usage')).toBe('/workspace?tab=usage')
    expect(resolveRedirect('/workspace/audit')).toBe('/workspace?tab=usage')
    expect(resolveRedirect('/workspace/members')).toBe('/workspace?tab=members')
    expect(resolveRedirect('/workspace/members/permissions')).toBe('/workspace?tab=members')
    expect(resolveRedirect('/workspace/data')).toBe('/workspace?tab=data')
    expect(resolveRedirect('/workspace/data/search')).toBe('/workspace?tab=data')
    expect(resolveRedirect('/workspace/settings')).toBe('/workspace?tab=settings')
    expect(resolveRedirect('/workspace/settings/api-keys')).toBe('/workspace?tab=settings')
    expect(resolveRedirect('/workspace/settings/notifications')).toBe('/workspace?tab=settings')

    // /workspace and /workspaces are both LIVE — never redirect sources
    expect(resolveRedirect('/workspace')).toBeNull()
    expect(resolveRedirect('/workspaces')).toBeNull()
  })
})

describe('applyRedirect', () => {
  it('writes 307 + location and returns true', () => {
    const res = mockRes()
    expect(applyRedirect('/infer', res)).toBe(true)
    expect(res.statusCode).toBe(307)
    expect(res._headers.location).toBe('/models')
    expect(res.ended).toBe(true)
  })

  it('is a no-op for normal and ignored paths', () => {
    const a = mockRes()
    expect(applyRedirect('/settings', a)).toBe(false)
    expect(a.ended).toBe(false)

    const b = mockRes()
    expect(applyRedirect('/_next/static/a.js', b)).toBe(false)
    expect(b.ended).toBe(false)

    const c = mockRes()
    expect(applyRedirect('/api/planner/board', c)).toBe(false)
  })
})

import { describe, expect, it } from 'vitest'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { discoverApiRoutes, isScopedApiPath, matchApiRoute, toPattern } from './api-routes'
import { invokeRouteHandler, toSsrUrl } from './api-middleware-plugin'

const webRoot = join(import.meta.dirname, '..')

describe('toPattern', () => {
  it('maps Next dynamic segments', () => {
    expect(toPattern('/api/calendar/events')).toBe('/api/calendar/events')
    expect(toPattern('/api/calendar/events/[id]')).toBe('/api/calendar/events/:id')
  })
})

describe('isScopedApiPath', () => {
  it('accepts calendar only', () => {
    expect(isScopedApiPath('/api/planner/board')).toBe(false)
    expect(isScopedApiPath('/api/calendar/events')).toBe(true)
    expect(isScopedApiPath('/api/auth/providers')).toBe(false)
    expect(isScopedApiPath('/api/other')).toBe(false)
    expect(isScopedApiPath('/settings')).toBe(false)
  })
})

describe('discoverApiRoutes', () => {
  it('finds calendar route.ts files with methods', () => {
    const routes = discoverApiRoutes(webRoot)
    expect(routes.length).toBeGreaterThanOrEqual(1)

    const events = routes.find((r) => r.pattern === '/api/calendar/events')
    expect(events).toBeTruthy()
    expect(events!.methods).toEqual(expect.arrayContaining(['GET', 'POST']))

    for (const r of routes) {
      expect(existsSync(r.file)).toBe(true)
    }

    expect(routes.some((r) => r.pattern.includes('planner'))).toBe(false)
    expect(routes.some((r) => r.pattern.includes('auth'))).toBe(false)
  })
})

describe('matchApiRoute', () => {
  const routes = discoverApiRoutes(webRoot)

  it('matches static and dynamic paths', () => {
    const events = matchApiRoute('/api/calendar/events', routes)
    expect(events?.route.pattern).toBe('/api/calendar/events')
    expect(events?.params).toEqual({})

    expect(matchApiRoute('/api/planner/missing', routes)).toBeNull()
    expect(matchApiRoute('/api/auth/x', routes)).toBeNull()
  })
})

describe('toSsrUrl', () => {
  it('maps absolute file to root-relative ssr URL', () => {
    expect(
      toSsrUrl(
        '/home/x/sloughGPT/apps/web/app/api/calendar/events/route.ts',
        '/home/x/sloughGPT/apps/web',
      ),
    ).toBe('/app/api/calendar/events/route.ts')
  })
})

describe('invokeRouteHandler', () => {
  it('returns 405 when method not exported', async () => {
    const res = await invokeRouteHandler(
      { GET: () => Response.json({ ok: 1 }) },
      'POST',
      new Request('http://x'),
      {},
    )
    expect(res.status).toBe(405)
  })

  it('passes params promise to the handler', async () => {
    let seen: string | undefined
    const mod = {
      PUT: async (_req: Request, ctx?: { params?: Promise<Record<string, string>> }) => {
        const p = await ctx?.params
        seen = p?.id
        return Response.json({ id: p?.id })
      },
    }
    const res = await invokeRouteHandler(mod, 'PUT', new Request('http://x'), {
      id: 'abc',
    })
    expect(res.status).toBe(200)
    expect(seen).toBe('abc')
    expect(await res.json()).toEqual({ id: 'abc' })
  })
})

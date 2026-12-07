import { describe, expect, it, vi } from 'vitest'
import { join } from 'node:path'
import { apiRoutesPlugin } from './api-middleware-plugin'

const webRoot = join(import.meta.dirname, '..')

function mountPlugin() {
  const plugin = apiRoutesPlugin()
  let middleware: ((req: unknown, res: unknown, next: (err?: unknown) => void) => void) | undefined
  const server = {
    config: { root: webRoot },
    middlewares: {
      use: (fn: typeof middleware) => {
        middleware = fn
      },
    },
    ssrLoadModule: vi.fn(),
  }
  const hook = plugin.configureServer
  const run = (typeof hook === 'function' ? hook : hook?.handler) as
    ((s: unknown) => void) | undefined
  run?.(server)
  return { middleware, server }
}

describe('apiRoutesPlugin', () => {
  it('falls through when a scoped path has no app/api route', async () => {
    const { middleware, server } = mountPlugin()
    const next = vi.fn()
    const res = { statusCode: 200, headersSent: false, setHeader: vi.fn(), end: vi.fn() }
    await middleware?.(
      { method: 'POST', url: '/api/planner/board/transition', headers: {} },
      res,
      next,
    )
    expect(next).toHaveBeenCalledOnce()
    expect(res.end).not.toHaveBeenCalled()
    expect(server.ssrLoadModule).not.toHaveBeenCalled()
  })

  it('still 405s a known route with the wrong method', async () => {
    const { middleware } = mountPlugin()
    const next = vi.fn()
    const res = { statusCode: 200, headersSent: false, setHeader: vi.fn(), end: vi.fn() }
    await middleware?.({ method: 'PATCH', url: '/api/planner/board', headers: {} }, res, next)
    expect(res.statusCode).toBe(405)
    expect(next).not.toHaveBeenCalled()
  })
})

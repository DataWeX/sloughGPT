import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'

import { discoveredRoutes } from '@/vite/routes'

// The global setup mocks the shim with a plain <a> (no router, no prefetch).
// These tests exercise the real shim, so pull the actual module.
let RealLink: typeof import('./link').default

beforeAll(async () => {
  RealLink = (await vi.importActual<typeof import('./link')>(
    '@/vite/next-compat/link',
  )).default
})

function routeFor(path: string) {
  const route = discoveredRoutes.find((candidate) => candidate.path === path)
  if (!route) throw new Error(`missing test route ${path}`)
  return route
}

function renderLink(to: string, props: { prefetch?: boolean } = {}) {
  return render(
    <MemoryRouter>
      <RealLink href={to} {...props}>
        Go
      </RealLink>
    </MemoryRouter>,
  )
}

describe('Link prefetch', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('preloads the target chunk once on hover, deduped across params/query', async () => {
    const route = routeFor('/training/job/:id')
    const load = vi.spyOn(route, 'load')
    const user = userEvent.setup()

    renderLink('/training/job/one', { prefetch: true })
    await user.hover(screen.getByRole('link', { name: 'Go' }))

    // Second link to the same route with a different param/query: still one load.
    render(
      <MemoryRouter>
        <RealLink href="/training/job/two?tab=1" prefetch>
          Go twice
        </RealLink>
      </MemoryRouter>,
    )
    await user.hover(screen.getByRole('link', { name: 'Go twice' }))

    expect(load).toHaveBeenCalledTimes(1)
  })

  it('does not prefetch by default', async () => {
    const route = routeFor('/agents/:id')
    const load = vi.spyOn(route, 'load')
    const user = userEvent.setup()

    renderLink('/agents/1')
    await user.hover(screen.getByRole('link', { name: 'Go' }))

    expect(load).not.toHaveBeenCalled()
  })

  it('does not prefetch when explicitly disabled', async () => {
    const route = routeFor('/dataset/:id')
    const load = vi.spyOn(route, 'load')
    const user = userEvent.setup()

    renderLink('/dataset/1', { prefetch: false })
    await user.hover(screen.getByRole('link', { name: 'Go' }))

    expect(load).not.toHaveBeenCalled()
  })

  it('still calls the consumer hover handler', async () => {
    const route = routeFor('/agents/:id')
    const load = vi.spyOn(route, 'load')
    const user = userEvent.setup()
    const onMouseEnter = vi.fn()

    render(
      <MemoryRouter>
        <RealLink href="/agents/1" prefetch onMouseEnter={onMouseEnter}>
          Go
        </RealLink>
      </MemoryRouter>,
    )
    await user.hover(screen.getByRole('link', { name: 'Go' }))

    expect(onMouseEnter).toHaveBeenCalled()
    expect(load).toHaveBeenCalledTimes(1)
  })
})
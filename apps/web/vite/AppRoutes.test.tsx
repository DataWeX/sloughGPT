import type { ComponentType, ReactElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Link, MemoryRouter, Outlet } from 'react-router-dom'

import { AppRoutes } from './AppRoutes'
import type { AppRouteEntry } from './routes'
import type { RouteErrorProps } from './RouteErrorBoundary'

function entry(path: string, Component: ComponentType): AppRouteEntry {
  return { path, Component }
}

function renderApp(initialEntries: string[], routes: AppRouteEntry[]) {
  return render(
    <MemoryRouter initialEntries={initialEntries}>
      <AppRoutes
        routes={routes}
        shell={
          <main id="main-content" tabIndex={-1}>
            <Outlet />
          </main>
        }
        notFound={<div>page not found</div>}
      />
    </MemoryRouter>,
  )
}

function Alpha() {
  return (
    <div>
      Alpha
      <div id="section" tabIndex={-1}>
        Section
      </div>
      <Link to="/alpha#section">Jump</Link>
      <Link to="/beta">Beta</Link>
    </div>
  )
}

function Beta() {
  return <div>Beta</div>
}

function Souls() {
  return <div>Souls</div>
}

let scrollTo: ReturnType<typeof vi.spyOn>

beforeEach(() => {
  // jsdom does not implement scrolling; the navigation effect still calls it.
  scrollTo = vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('AppRoutes', () => {
  it('renders the route for the initial entry without stealing focus', () => {
    renderApp(['/alpha'], [entry('/alpha', Alpha), entry('/beta', Beta)])
    expect(screen.getByText('Alpha')).toBeInTheDocument()
    expect(document.getElementById('main-content')).not.toHaveFocus()
  })

  it('scrolls to top and focuses the main region on navigation', async () => {
    const user = userEvent.setup()
    renderApp(['/alpha'], [entry('/alpha', Alpha), entry('/beta', Beta)])

    await user.click(screen.getByRole('link', { name: 'Beta' }))
    await waitFor(() => expect(screen.getByText('Beta')).toBeInTheDocument())
    await waitFor(() => expect(document.getElementById('main-content')).toHaveFocus())
    expect(scrollTo).toHaveBeenCalledWith({ top: 0, left: 0 })
  })

  it('focuses the hash target without scrolling to top', async () => {
    const user = userEvent.setup()
    renderApp(['/alpha'], [entry('/alpha', Alpha), entry('/beta', Beta)])

    await user.click(screen.getByRole('link', { name: 'Jump' }))
    await waitFor(() => expect(document.getElementById('section')).toHaveFocus())
    expect(scrollTo).not.toHaveBeenCalledWith({ top: 0, left: 0 })
  })

  it('renders the not-found content for unknown paths', () => {
    renderApp(['/nope'], [entry('/alpha', Alpha)])
    expect(screen.getByText('page not found')).toBeInTheDocument()
  })

  it('resolves legacy redirects before pages', async () => {
    renderApp(['/companion'], [entry('/souls', Souls)])
    expect(await screen.findByText('Souls')).toBeInTheDocument()
  })

  it('renders the route error component for a throwing page', () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    function Broken(): ReactElement {
      throw new Error('boom')
    }
    const ErrorView = ({ error }: RouteErrorProps) => <div>error:{error.message}</div>
    renderApp(['/broken'], [{ path: '/broken', Component: Broken, ErrorComponent: ErrorView }])
    expect(screen.getByText('error:boom')).toBeInTheDocument()
    errorSpy.mockRestore()
  })

  it('shows the loading fallback while a route is pending', () => {
    function Pending(): React.ReactElement {
      throw new Promise<void>(() => {})
    }
    renderApp(['/pending'], [entry('/pending', Pending)])
    expect(screen.getByText('Loading…')).toBeInTheDocument()
  })
})
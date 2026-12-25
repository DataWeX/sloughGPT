import { Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import type { ReactNode } from 'react'

import { REDIRECTS, splitTarget } from '@/lib/redirects'
import { AppReadySentinel } from './AppReadySentinel'
import { PageFallback } from './PageFallback'
import { RouteErrorBoundary } from './RouteErrorBoundary'
import { RouteNavigationEffects } from './RouteNavigationEffects'
import type { AppRouteEntry } from './routes'

export interface AppRoutesProps {
  routes: AppRouteEntry[]
  /** Layout shell rendered inside the root route (sidebar, header, outlet). */
  shell: ReactNode
  /** 404 content rendered by the catch-all route. */
  notFound: ReactNode
}

/**
 * The route tree: legacy redirects → discovered pages → home fallback → 404.
 *
 * Each page is wrapped in its nearest error.tsx (RouteErrorBoundary) and a
 * Suspense with its nearest loading.tsx, per the Next segment rules. The
 * navigation effects (scroll/focus) live outside the tree so they observe
 * every pathname change, including redirects and 404s.
 */
export function AppRoutes({ routes, shell, notFound }: AppRoutesProps) {
  const hasHome = routes.some((route) => route.path === '/')

  return (
    <>
      <RouteNavigationEffects />
      <Routes>
        <Route element={shell}>
          {/* Legacy redirects first — Next proxy shadows real pages. */}
          {Object.entries(REDIRECTS).map(([from, to]) => {
            const { path, search } = splitTarget(to)
            return (
              <Route
                key={from}
                path={from}
                element={<Navigate to={{ pathname: path, search }} replace />}
              />
            )
          })}
          {routes.map(({ path, Component, Loading, ErrorComponent }) => (
            <Route
              key={path}
              path={path}
              element={
                <RouteErrorBoundary errorComponent={ErrorComponent}>
                  <Suspense fallback={Loading ? <Loading /> : <PageFallback />}>
                    <Component />
                    <AppReadySentinel />
                  </Suspense>
                </RouteErrorBoundary>
              }
            />
          ))}
          {!hasHome && routes.some((route) => route.path === '/datasets') ? (
            <Route path="/" element={<Navigate to="/datasets" replace />} />
          ) : null}
          {/* 404s render a real route — the sentinel rides beside the content so
              readiness is declared for this commit, not the shell that loaded. */}
          <Route
            path="*"
            element={
              <>
                {notFound}
                <AppReadySentinel />
              </>
            }
          />
        </Route>
      </Routes>
    </>
  )
}
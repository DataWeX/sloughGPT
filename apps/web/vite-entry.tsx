/**
 * Phase 1 Vite entry — AppLayout shell + every app/(app) route via import.meta.glob.
 * Coexists with Next (index.html is ignored by next dev/build).
 * Phase 4: legacy REDIRECTS mount before discovered routes (proxy.ts shadowing).
 */
import './app/globals.css'

import { Suspense, StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, Navigate, Outlet, Route, Routes } from 'react-router-dom'

import AppLayout from '@/components/AppLayout'
import { ThemeProvider } from '@/components/ThemeProvider'
import { BootstrapProvider } from '@/contexts/BootstrapContext'
import { LocaleProvider } from '@/hooks/useLocale'
import { ErrorLifecycle } from '@/components/ErrorLifecycle'
import { StartupOverlay } from '@/components/startup/StartupOverlay'
import { ConsciousnessQuickActionsWrapper } from '@/components/consciousness/ConsciousnessQuickActionsWrapper'
import { RouteDigestBoundary, ViteNavigatorBinder } from '@/vite/next-compat/digest-boundary'
import { AppReadySentinel } from '@/vite/AppReadySentinel'
import { RouteErrorBoundary } from '@/vite/RouteErrorBoundary'
import { discoveredRoutes } from '@/vite/routes'
import { REDIRECTS, splitTarget } from '@/lib/redirects'

function PageFallback() {
  return (
    <div
      className="flex min-h-[40vh] flex-col items-center justify-center gap-3 p-6"
      role="status"
      aria-busy="true"
    >
      <div className="w-full max-w-md space-y-2" aria-hidden>
        <div className="h-4 w-2/3 animate-pulse rounded bg-muted motion-reduce:animate-none" />
        <div className="h-4 w-full animate-pulse rounded bg-muted motion-reduce:animate-none" />
        <div className="h-4 w-1/2 animate-pulse rounded bg-muted motion-reduce:animate-none" />
      </div>
      <span className="text-sm text-muted-foreground">Loading…</span>
    </div>
  )
}

function Shell() {
  return (
    <RouteDigestBoundary>
      <ViteNavigatorBinder />
      <AppLayout>
        <Suspense fallback={<PageFallback />}>
          <Outlet />
        </Suspense>
      </AppLayout>
      <ConsciousnessQuickActionsWrapper />
    </RouteDigestBoundary>
  )
}

function NotFound() {
  // Mirrors app/not-found.tsx (Next 404): h1 + Home/Chat links — the
  // not-found-page.cy.ts spec asserts this markup in both stacks.
  return (
    <div className="flex min-h-[50vh] flex-col items-center justify-center gap-4 p-8 text-center">
      <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-primary/10">
        <span className="text-2xl font-bold text-primary">?</span>
      </div>
      <h1 className="text-xl font-semibold">Page not found</h1>
      <p className="text-sm text-muted-foreground text-center max-w-sm">
        The page you&apos;re looking for doesn&apos;t exist or has been moved.
      </p>
      <div className="flex gap-2 mt-2">
        <Link
          to="/"
          className="inline-flex items-center justify-center rounded-md border border-input bg-background px-3 h-8 text-xs font-medium hover:bg-accent hover:text-accent-foreground transition-colors"
        >
          Home
        </Link>
        <Link
          to="/chat"
          className="inline-flex items-center justify-center rounded-md bg-primary text-primary-foreground px-3 h-8 text-xs font-medium hover:bg-primary/90 transition-colors"
        >
          Chat
        </Link>
      </div>
    </div>
  )
}

function App() {
  const hasHome = discoveredRoutes.some((r) => r.path === '/')
  return (
    <ThemeProvider>
      <BootstrapProvider>
        <LocaleProvider>
          <ErrorLifecycle />
          <StartupOverlay />
          <BrowserRouter>
            <Routes>
              <Route element={<Shell />}>
                {/* Legacy redirects first — Next proxy shadows real pages (30/39 have page.tsx) */}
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
                {/* The sentinel sits INSIDE each route's Suspense boundary,
                      beside the (lazy) page: React mounts a suspended boundary's
                      children only once its chunk has committed, so the
                      data-app-ready flag can never lead the route content it
                      declares readiness for. */}
                {discoveredRoutes.map(({ path, Component, Loading, ErrorComponent }) => (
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
                {!hasHome ? <Route path="/" element={<Navigate to="/datasets" replace />} /> : null}
                {/* 404s render a real (static) route — the sentinel still has to
                      ride beside the content so readiness is declared for THIS
                      commit, not for the shell that loaded before it. */}
                <Route
                  path="*"
                  element={
                    <>
                      <NotFound />
                      <AppReadySentinel />
                    </>
                  }
                />
              </Route>
            </Routes>
          </BrowserRouter>
        </LocaleProvider>
      </BootstrapProvider>
    </ThemeProvider>
  )
}

const el = document.getElementById('root')
if (!el) throw new Error('#root missing')

createRoot(el).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

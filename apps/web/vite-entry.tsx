/**
 * Phase 1 Vite entry — AppLayout shell + every app/(app) route via import.meta.glob.
 * Coexists with Next (index.html is ignored by next dev/build).
 * Phase 4: legacy REDIRECTS mount before discovered routes (proxy.ts shadowing).
 *
 * Routing itself lives in vite/AppRoutes.tsx (route table, per-route error/loading,
 * navigation effects); this file only wires providers and the shell.
 */
import './app/globals.css'

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Outlet } from 'react-router-dom'

import AppLayout from '@/components/AppLayout'
import { ThemeProvider } from '@/components/ThemeProvider'
import { BootstrapProvider } from '@/contexts/BootstrapContext'
import { LocaleProvider } from '@/hooks/useLocale'
import { ErrorLifecycle } from '@/components/ErrorLifecycle'
import { StartupOverlay } from '@/components/startup/StartupOverlay'
import { ConsciousnessQuickActionsWrapper } from '@/components/consciousness/ConsciousnessQuickActionsWrapper'
import { RouteDigestBoundary, ViteNavigatorBinder } from '@/vite/next-compat/digest-boundary'
import { AppRoutes } from '@/vite/AppRoutes'
import { NotFound } from '@/vite/NotFound'
import { discoveredRoutes } from '@/vite/routes'

function Shell() {
  return (
    <RouteDigestBoundary>
      <ViteNavigatorBinder />
      <AppLayout>
        <Outlet />
      </AppLayout>
      <ConsciousnessQuickActionsWrapper />
    </RouteDigestBoundary>
  )
}

function App() {
  return (
    <ThemeProvider>
      <BootstrapProvider>
        <LocaleProvider>
          <ErrorLifecycle />
          <StartupOverlay />
          <BrowserRouter>
            <AppRoutes
              routes={discoveredRoutes}
              shell={<Shell />}
              notFound={<NotFound />}
            />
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
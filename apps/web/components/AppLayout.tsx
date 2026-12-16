'use client'

import { useEffect, useState } from 'react'

import { notify, useToastStore } from '@/lib/notify'
import { useApiMonitor } from '@/lib/api-monitor-store'
import { syncWithBackend } from '@/lib/store'
import { loadProcessSnapshot } from '@/lib/process-notifications'
import { initLiveStatus } from '@/hooks/useLiveStatus'
import { useGlobalShortcuts } from '@/hooks/useGlobalShortcuts'
import { useConsciousnessShortcuts } from '@/hooks/useConsciousnessShortcuts'
import { useConnectionBanner } from '@/hooks/useConnectionBanner'
import { useWindowToggle } from '@/hooks/useWindowToggle'
import { useLocale } from '@/hooks/useLocale'
import { ConvSidebarProvider, useConvSidebar } from '@/features/chat/contexts/ConvSidebarContext'
import { Sidebar } from '@/components/Sidebar'
import { BottomNav } from '@/components/BottomNav'
import { StatusBar } from '@/components/StatusBar'
import { GlobalBanner } from '@/components/GlobalBanner'
import { NotificationDock } from '@/components/NotificationDock'
import { WorkspaceSwitcher } from '@/components/WorkspaceSwitcher'
import { MobileHeader } from '@/components/shell/MobileHeader'
import { SidebarRegion } from '@/components/shell/SidebarRegion'
import { MainRegion } from '@/components/shell/MainRegion'
import { MobileDrawer } from '@/components/shell/MobileDrawer'
import { ShellOverlays } from '@/components/shell/ShellOverlays'
import { useMobileNav } from '@/components/shell/useMobileNav'

// Banner lifecycle timings live with the hook that owns the lifecycle;
// re-exported here for existing importers (AppLayout.test).
export { OFFLINE_BANNER_GRACE_MS, RECOVERY_BANNER_HOLD_MS } from '@/hooks/useConnectionBanner'

/**
 * App instance shell — a thin assembly of stackable layout blocks:
 * banner tier, mobile header, sidebar region, main region (content +
 * status bar), bottom nav, mobile drawer, overlays. Instance concerns
 * (boot effects, event bridges, connection banner) live in hooks; block
 * internals (drawer portal, bookmark tab) live in the blocks.
 */
export default function AppLayout({ children }: { children: React.ReactNode }) {
  return (
    <ConvSidebarProvider>
      <AppLayoutInner>{children}</AppLayoutInner>
    </ConvSidebarProvider>
  )
}

function AppLayoutInner({ children }: { children: React.ReactNode }) {
  const { t } = useLocale()
  const mobileNav = useMobileNav()
  const [showShortcuts, setShowShortcuts] = useState(false)
  const [showDebug, setShowDebug] = useState(false)
  const [showWhatsNew, setShowWhatsNew] = useState(false)
  const [showOutput, setShowOutput] = useState(false)
  const toasts = useToastStore((s) => s.toasts)
  const apiStatus = useApiMonitor((s) => s.status)
  const { navCollapsed, toggleNav, toggleConv } = useConvSidebar()

  useGlobalShortcuts()
  useConsciousnessShortcuts()
  useConnectionBanner(apiStatus)

  // Boot effects: live health SSE, process-notification snapshot (SSE
  // cannot deliver events from before this client connected), and the
  // server-truth global defaults pull (conversation AppScope delta ??
  // global default resolution depends on it).
  useEffect(() => initLiveStatus(), [])
  useEffect(() => {
    void loadProcessSnapshot()
  }, [])
  useEffect(() => {
    void syncWithBackend()
  }, [])

  // Panel toggles arrive as window events dispatched from hooks/menus.
  useWindowToggle('toggle-shortcuts', () => setShowShortcuts((v) => !v))
  useWindowToggle('toggle-nav-sidebar', toggleNav)
  useWindowToggle('toggle-conv-sidebar', toggleConv)
  useWindowToggle('toggle-whatsnew', () => setShowWhatsNew((v) => !v))
  useWindowToggle('toggle-output-panel', () => setShowOutput((v) => !v))

  // Global toast listener — bridges show-toast custom events to the toast store
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent).detail
      if (detail?.message) {
        notify.toast(detail.message, { type: detail.type || 'info' })
      }
    }
    window.addEventListener('show-toast', handler)
    return () => window.removeEventListener('show-toast', handler)
  }, [])

  return (
    <div className="sl-app-shell">
      {/* Global banner system — one banner surface for all pages. The backend
          "restarting" notice is raised through the store (see useConnectionBanner),
          so it never stacks a second row beside the boot-stall banner. */}
      <GlobalBanner />

      {/* Process notifications — THIRD tier: multi-slot, process-backed,
          action-first. Deliberately separate from the single-slot banner
          above (one-banner invariant) and from transient toasts. */}
      <NotificationDock />

      <MobileHeader
        open={mobileNav.open}
        onToggle={mobileNav.toggle}
        appName={t('app.name')}
        leading={<WorkspaceSwitcher />}
      />

      {/* Main horizontal split: sidebar + content */}
      <div className="sl-app-body">
        {/* Skip link */}
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[200] focus:rounded-md focus:border focus:border-border focus:bg-card focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-foreground focus:shadow-lg focus:outline-none focus:ring-2 focus:ring-ring"
        >
          Skip to main content
        </a>

        <SidebarRegion collapsed={navCollapsed} onToggleCollapse={toggleNav}>
          <Sidebar variant="desktop" collapsed={navCollapsed} onToggleCollapse={toggleNav} />
        </SidebarRegion>

        <MainRegion footer={<StatusBar />}>{children}</MainRegion>
      </div>

      <BottomNav />

      <MobileDrawer open={mobileNav.open}>
        <Sidebar variant="drawer" onClose={mobileNav.close} onNavigate={mobileNav.close} />
      </MobileDrawer>

      <ShellOverlays
        toasts={toasts}
        onDismissToast={notify.dismissToast}
        onClearToasts={notify.clearToasts}
        shortcutsOpen={showShortcuts}
        onShortcutsOpenChange={setShowShortcuts}
        debugOpen={showDebug}
        onDebugOpenChange={setShowDebug}
        whatsNewOpen={showWhatsNew}
        onWhatsNewOpenChange={setShowWhatsNew}
        outputOpen={showOutput}
        onOutputClose={() => setShowOutput(false)}
      />
    </div>
  )
}

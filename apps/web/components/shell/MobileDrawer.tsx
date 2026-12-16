import { useEffect, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import { cn } from '@sloughgpt/strui'

export interface MobileDrawerProps {
  open: boolean
  children: ReactNode
}

/**
 * Mobile navigation drawer, portaled to document.body (the shell column
 * clips via overflow:hidden). Mount-gated so SSR/first paint never touches
 * document. Backdrop click is aria-hidden decoration — dismissal is the
 * drawer's own close affordances (nav items call the same close).
 */
export function MobileDrawer({ open, children }: MobileDrawerProps) {
  const [portalMounted, setPortalMounted] = useState(false)
  useEffect(() => {
    setPortalMounted(true)
  }, [])

  if (!portalMounted) return null
  return createPortal(
    <>
      <div
        aria-hidden="true"
        className={cn('sl-app-drawer-backdrop', open ? 'opacity-100' : 'opacity-0 pointer-events-none')}
      />
      <div
        id="mobile-navigation-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Main navigation"
        className={cn(
          'sl-app-drawer',
          open ? 'translate-x-0' : '-translate-x-full pointer-events-none',
        )}
      >
        <span className="sr-only">Main navigation</span>
        <span className="sr-only">
          Primary navigation for the sloughGPT console. Choose a section or close this panel.
        </span>
        {children}
      </div>
    </>,
    document.body,
  )
}

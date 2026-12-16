import type { ReactNode } from 'react'

export interface MainRegionProps {
  children: ReactNode
  /** Pinned under the scrollable content (e.g. StatusBar). */
  footer?: ReactNode
}

/**
 * Main content region: scrollable content over an optional pinned footer.
 * Owns the skip-link target (`#main-content`, tabIndex -1) the shell's
 * skip link points at.
 */
export function MainRegion({ children, footer }: MainRegionProps) {
  return (
    <main id="main-content" className="sl-app-main" tabIndex={-1}>
      <div className="sl-app-content">{children}</div>
      {footer}
    </main>
  )
}

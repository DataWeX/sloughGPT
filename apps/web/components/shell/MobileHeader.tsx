import type { ReactNode } from 'react'

import { Button } from '@sloughgpt/strui'

import { IconMenu } from '@/components/icons/NavIcons'
import Link from '@/vite/next-compat/link'

export interface MobileHeaderProps {
  /** Drawer open state (drives aria-expanded on the menu button). */
  open: boolean
  onToggle: () => void
  /** Instance brand text linking home (already localized by the caller). */
  appName: string
  /** Instance-specific leading cluster (e.g. WorkspaceSwitcher). */
  leading?: ReactNode
}

/** Full-width top bar on < lg: menu button, instance leading cluster, brand. */
export function MobileHeader({ open, onToggle, appName, leading }: MobileHeaderProps) {
  return (
    <header className="sl-app-mobile-header">
      <Button
        variant="menu"
        size="icon"
        aria-expanded={open}
        aria-controls="mobile-navigation-drawer"
        aria-haspopup="dialog"
        onClick={onToggle}
      >
        <IconMenu className="h-4 w-4" aria-hidden />
        <span className="sr-only">Open menu</span>
      </Button>
      {leading}
      <Link
        href="/"
        className="min-w-0 truncate text-[11px] font-semibold tracking-tight text-foreground hover:text-primary transition-colors"
      >
        {appName}
      </Link>
    </header>
  )
}

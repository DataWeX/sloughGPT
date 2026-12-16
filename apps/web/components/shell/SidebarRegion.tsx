import type { ReactNode } from 'react'

import { cn, IconChevronRight } from '@sloughgpt/strui'

export interface SidebarRegionProps {
  collapsed: boolean
  onToggleCollapse: () => void
  children: ReactNode
}

/**
 * Desktop sidebar region with the 3D bookmark tab that protrudes from its
 * edge and floats over the conversation panel. The tab reserves a matching
 * gutter in the panel via --nav-tab-protrusion; z-40 keeps it hoverable at
 * any scroll position.
 */
export function SidebarRegion({ collapsed, onToggleCollapse, children }: SidebarRegionProps) {
  return (
    <div className="sl-app-sidebar-desktop relative" data-collapsed={collapsed ? 'true' : undefined}>
      {children}
      <button
        type="button"
        onClick={onToggleCollapse}
        aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        className={cn(
          'group/tab absolute top-1/2 z-40 flex h-[4.5rem] w-[var(--nav-tab-protrusion)] -translate-y-1/2 items-center justify-center',
          'rounded-r-md cursor-pointer',
          'transition-all duration-300 ease-[cubic-bezier(0.222,0.133,0,1)]',
          'hover:w-[calc(var(--nav-tab-protrusion)_+_0.25rem)]',
          'right-0 translate-x-[calc(100%-1px)]',
          'bg-gradient-to-b from-primary/80 via-primary to-primary/90',
          'shadow-[1px_0_2px_-1px_rgba(0,0,0,0.2),2px_0_4px_-2px_rgba(0,0,0,0.1)]',
          'before:pointer-events-none before:absolute before:inset-x-0 before:top-0 before:h-px before:rounded-r-md before:bg-gradient-to-b before:from-white/40 before:to-transparent',
          'after:pointer-events-none after:absolute after:inset-x-0 after:bottom-0 after:h-px after:rounded-r-md after:bg-gradient-to-t after:from-black/20 after:to-transparent',
          'hover:shadow-[1px_0_2px_-1px_rgba(0,0,0,0.2),2px_0_4px_-2px_rgba(0,0,0,0.15),3px_0_8px_-3px_rgba(0,0,0,0.1),0_0_12px_-2px_rgba(var(--primary)/0.3)]',
        )}
      >
        <IconChevronRight
          className={cn(
            'h-3 w-3 text-primary-foreground transition-transform duration-300',
            'drop-shadow-[0_1px_1px_rgba(0,0,0,0.3)]',
            collapsed ? 'rotate-0' : 'rotate-180',
            'group-hover/tab:scale-110',
          )}
        />
      </button>
    </div>
  )
}

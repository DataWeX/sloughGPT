'use client'

import type { ReactNode } from 'react'
import { createContext, useContext } from 'react'

import { cn } from '@sloughgpt/strui'

/* ── Context ────────────────────────────────────────────────── */

interface PageActionsContextValue {
  /** Whether to stack vertically on mobile. */
  responsive: boolean
}

const PageActionsContext = createContext<PageActionsContextValue>({ responsive: true })

/* ── Compound sub-components ───────────────────────────────── */

interface SlotProps {
  children: ReactNode
  className?: string
}

function Primary({ children, className }: SlotProps) {
  return <div className={cn('flex items-center gap-2', className)}>{children}</div>
}

function Secondary({ children, className }: SlotProps) {
  return <div className={cn('flex items-center gap-2', className)}>{children}</div>
}

function Trailing({ children, className }: SlotProps) {
  return <div className={cn('flex items-center gap-2 ml-auto', className)}>{children}</div>
}

/* ── Root ───────────────────────────────────────────────────── */

interface PageActionsProps {
  /** Stack vertically on mobile (default true). */
  responsive?: boolean
  /** Compound children: PageActions.Primary, PageActions.Secondary, PageActions.Trailing, or arbitrary nodes. */
  children?: ReactNode
  className?: string
}

function PageActionsRoot({ responsive = true, children, className }: PageActionsProps) {
  if (!children) return null

  return (
    <PageActionsContext.Provider value={{ responsive }}>
      <div
        className={cn(
          'flex items-center gap-2',
          responsive && 'flex-col sm:flex-row sm:justify-end',
          className,
        )}
      >
        {children}
      </div>
    </PageActionsContext.Provider>
  )
}

/* ── Attach sub-components ─────────────────────────────────── */

export const PageActions = Object.assign(PageActionsRoot, {
  Primary,
  Secondary,
  Trailing,
})

export type { PageActionsProps }

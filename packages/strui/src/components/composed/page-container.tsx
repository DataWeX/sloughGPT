import type { ReactNode } from 'react'

import { cn } from '../../lib/cn'
import { EmptyCard } from '../ui/empty-card'
import { StatusBanner } from './status-banner'

export type PageContainerMaxWidth =
  | 'max-w-3xl'
  | 'max-w-4xl'
  | 'max-w-5xl'
  | 'max-w-6xl'
  | 'max-w-7xl'
  | 'max-w-none'

export interface PageContainerProps {
  /** Full header block: kicker + title/subtitle + actions. Rendered in every state. */
  header?: ReactNode
  /** Fallback header when `header` is omitted (renders title/subtitle/actions). */
  title?: ReactNode
  subtitle?: ReactNode
  headerRight?: ReactNode
  /** Toolbar slot — search/filters/sort. Rendered between header and content. */
  toolbar?: ReactNode
  /** Max width of the centered column. Default: max-w-4xl (896px). */
  maxWidth?: PageContainerMaxWidth
  className?: string
  contentClassName?: string
  loading?: boolean
  /** Replaces the default loading skeleton. */
  loadingContent?: ReactNode
  /** Default loading skeleton rendered when `loadingContent` is absent. */
  skeleton?: ReactNode
  error?: string | null
  onRetry?: () => void
  empty?: boolean
  emptyMessage?: string
  emptyDescription?: string
  emptyIcon?: ReactNode
  emptyAction?: ReactNode
  children?: ReactNode
}

const DEFAULT_MAX_WIDTH: PageContainerMaxWidth = 'max-w-4xl'

/**
 * Standard page container — the layout + state machine behind every app page.
 *
 * Structure:
 *   .sl-page (outer, responsive page padding + bg)
 *     └─ .mx-auto max-w-* (centered column)
 *          ├─ header (kicker + title/subtitle/actions)  — always rendered
 *          ├─ toolbar (optional)
 *          └─ content | loading | error | empty
 *
 * All colors come from theme tokens; the header/skeleton are caller-supplied
 * so this primitive stays app-agnostic.
 */
export function PageContainer({
  header,
  title,
  subtitle,
  headerRight,
  toolbar,
  maxWidth = DEFAULT_MAX_WIDTH,
  className,
  contentClassName,
  loading = false,
  loadingContent,
  skeleton,
  error = null,
  onRetry,
  empty = false,
  emptyMessage = 'Nothing here yet',
  emptyDescription,
  emptyIcon,
  emptyAction,
  children,
}: PageContainerProps) {
  const resolvedHeader =
    header ??
    (title ? (
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
        <div className="min-w-0">
          <h1 className="sl-h1">{title}</h1>
          {subtitle ? <div className="text-sm text-muted-foreground">{subtitle}</div> : null}
        </div>
        {headerRight ? <div className="flex shrink-0 items-center gap-2">{headerRight}</div> : null}
      </div>
    ) : null)

  const body = loading ? (
    loadingContent ?? skeleton ?? <div className="h-32 animate-pulse rounded-lg bg-muted" aria-busy="true" />
  ) : error ? (
    <div
      className="mt-6 flex min-h-[40vh] flex-col items-center justify-center px-4 py-16 text-center sm:px-0"
      role="alert"
    >
      <div className="max-w-sm space-y-3">
        <StatusBanner variant="error" message={error} dismissible={false} onRetry={onRetry} />
      </div>
    </div>
  ) : empty ? (
    <div className="mt-6 flex min-h-[40vh] flex-col items-center justify-center px-4 py-16 text-center sm:px-0">
      <EmptyCard
        message={emptyMessage}
        description={emptyDescription}
        icon={emptyIcon as any}
        action={(emptyAction ?? null) as any}
      />
    </div>
  ) : (
    <div className={cn('mt-6 space-y-4', contentClassName)}>{children}</div>
  )

  return (
    <div
      className={cn('sl-page view-pane', className)}
      data-testid="page-container"
      data-state={loading ? 'loading' : error ? 'error' : empty ? 'empty' : 'ready'}
    >
      <div className={cn('mx-auto w-full', maxWidth)}>
        {resolvedHeader}
        {toolbar ? <div className="mb-4 mt-4">{toolbar}</div> : null}
        {body}
      </div>
    </div>
  )
}
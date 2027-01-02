'use client'

import type { ReactNode } from 'react'

import { PageContainer as StrPageContainer } from '@sloughgpt/strui'
import { AppRouteHeader, AppRouteHeaderLead } from '@/components/AppRouteHeader'
import { PageSkeleton } from '@/components/ui/PageSkeleton'
import { PageKicker } from '@/components/composed/PageKicker'
import { usePageKicker } from '@/hooks/usePageKicker'

type MaxWidth = 'max-w-3xl' | 'max-w-4xl' | 'max-w-5xl' | 'max-w-6xl' | 'max-w-7xl' | 'max-w-none'

interface PageContainerProps {
  /** Page category label shown above the title (e.g. "Knowledge", "Training"). */
  kicker?: React.ReactNode
  /** Page title — rendered inside AppRouteHeaderLead as h1. */
  title: ReactNode
  /** Optional subtitle below title. */
  subtitle?: ReactNode
  /** Right-side actions in the header. Wraps on mobile. */
  headerRight?: ReactNode
  /** Toolbar slot — search, filters, sort. Rendered between header and content. */
  toolbar?: ReactNode
  /** Max width of centered column. Default: max-w-4xl (896px). */
  maxWidth?: MaxWidth
  /** Additional classes on the outer sl-page wrapper. */
  className?: string
  /** Content classes applied to the inner content stack. */
  contentClassName?: string
  /** Show loading skeleton. */
  loading?: boolean
  /** Custom loading content — replaces default skeleton cards. */
  loadingContent?: ReactNode
  /** Number of skeleton cards while loading. */
  loadingCards?: number
  /** Show grid skeleton instead of card skeleton while loading. */
  loadingGrid?: boolean
  /** Error state — shows banner + retry. */
  error?: string | null
  /** Callback when retry button is clicked. */
  onRetry?: () => void
  /** Show empty state when true. Children are hidden. */
  empty?: boolean
  /** Empty state message. */
  emptyMessage?: string
  /** Empty state description. */
  emptyDescription?: string
  /** Empty state icon. */
  emptyIcon?: ReactNode
  /** Empty state action button. */
  emptyAction?: ReactNode
  /** Page content — hidden when loading, error, or empty. */
  children?: ReactNode
}

/**
 * Standard page container — app-level adapter around the strui PageContainer
 * state machine. Supplies the app-specific header (AppRouteHeader/PageKicker)
 * and loading skeleton (PageSkeleton); strui owns layout + loading/error/empty.
 *
 * Public props and rendered contract are unchanged (see PageContainer.test.tsx).
 */
export function PageContainer({
  kicker,
  title,
  subtitle,
  headerRight,
  toolbar,
  maxWidth = 'max-w-4xl',
  className,
  contentClassName,
  loading = false,
  loadingContent,
  loadingCards = 3,
  loadingGrid = false,
  error = null,
  onRetry,
  empty = false,
  emptyMessage = 'Nothing here yet',
  emptyDescription,
  emptyIcon,
  emptyAction,
  children,
}: PageContainerProps) {
  const autoKicker = usePageKicker()
  const resolvedKicker = kicker ?? autoKicker

  const header = (
    <>
      {resolvedKicker ? <PageKicker>{resolvedKicker}</PageKicker> : null}
      <AppRouteHeader
        left={<AppRouteHeaderLead title={title} subtitle={subtitle} />}
        right={headerRight}
      />
    </>
  )

  const skeleton = <PageSkeleton cards={loadingCards} grid={loadingGrid} header={false} />

  return (
    <StrPageContainer
      header={header}
      toolbar={toolbar}
      maxWidth={maxWidth}
      className={className}
      contentClassName={contentClassName}
      loading={loading}
      loadingContent={loadingContent}
      skeleton={skeleton}
      error={error}
      onRetry={onRetry}
      empty={empty}
      emptyMessage={emptyMessage}
      emptyDescription={emptyDescription}
      emptyIcon={emptyIcon}
      emptyAction={emptyAction}
    >
      {children}
    </StrPageContainer>
  )
}
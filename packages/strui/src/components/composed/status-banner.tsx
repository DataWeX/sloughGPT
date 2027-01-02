import { useState } from 'react'

import { cn } from '../../lib/cn'

export type StatusBannerVariant = 'info' | 'success' | 'warning' | 'error'

export interface StatusBannerProps {
  variant?: StatusBannerVariant
  message: string
  dismissible?: boolean
  onRetry?: () => void
  onDismiss?: () => void
  className?: string
}

const STATUS_BANNER_VARIANT_CLASSES: Record<StatusBannerVariant, string> = {
  info: 'bg-primary/10 border-primary/20 text-primary',
  success: 'bg-success/10 border-success/20 text-success-text',
  warning: 'bg-warning/10 border-warning/20 text-warning-text',
  error: 'bg-destructive/10 border-destructive/20 text-destructive-text',
}

/** Slim inline banner: message + optional Retry/Dismiss, tone via semantic tokens. */
export function StatusBanner({
  variant = 'info',
  message,
  dismissible = true,
  onRetry,
  onDismiss,
  className,
}: StatusBannerProps) {
  const [dismissed, setDismissed] = useState(false)

  if (dismissed) return null

  const handleDismiss = () => {
    setDismissed(true)
    onDismiss?.()
  }

  return (
    <div
      role={variant === 'error' ? 'alert' : 'status'}
      className={cn(
        'rounded-lg border px-2.5 py-1.5 text-[11px] flex items-center justify-between',
        STATUS_BANNER_VARIANT_CLASSES[variant],
        className,
      )}
    >
      <span>{message}</span>
      <div className="flex items-center gap-1.5 ml-1.5">
        {onRetry && (
          <button
            type="button"
            className="underline text-current opacity-80 hover:opacity-100 text-xs"
            onClick={onRetry}
            aria-label="Retry"
          >
            Retry
          </button>
        )}
        {(dismissible || onDismiss) && (
          <button
            type="button"
            className="underline text-current opacity-80 hover:opacity-100 text-xs"
            onClick={handleDismiss}
            aria-label="Dismiss"
          >
            Dismiss
          </button>
        )}
      </div>
    </div>
  )
}
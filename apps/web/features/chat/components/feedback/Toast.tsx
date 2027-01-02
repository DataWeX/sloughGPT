'use client'

import { memo, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { cn, IconX, IconCheckCircle, IconError, IconInfo, IconPin } from '@sloughgpt/strui'

export type ToastType = 'success' | 'error' | 'info'

export interface Toast {
  id: string
  message: string
  type: ToastType
  verbose?: string
  onUndo?: () => void
  /** Sticky toasts never auto-expire — pinned until the user dismisses them. */
  sticky?: boolean
}

interface ToastItemProps {
  toast: Toast
  onDismiss: (id: string) => void
}

const TYPE_STYLES: Record<ToastType, { bar: string; icon: string }> = {
  success: { bar: 'bg-success', icon: 'text-success-text' },
  error: { bar: 'bg-destructive', icon: 'text-destructive-text' },
  info: { bar: 'bg-primary', icon: 'text-primary' },
}

const DURATION = 4000
const EXIT_MS = 250

function ToastIcon({ type, className }: { type: ToastType; className?: string }) {
  return (
    <span className={cn('text-sm', className)}>
      {type === 'success' ? (
        <IconCheckCircle className="h-4 w-4 text-success-text" />
      ) : type === 'error' ? (
        <IconError className="h-4 w-4 text-destructive-text" />
      ) : (
        <IconInfo className="h-4 w-4 text-primary" />
      )}
    </span>
  )
}

function ToastItem({ toast, onDismiss }: ToastItemProps) {
  const styles = TYPE_STYLES[toast.type]
  const [exiting, setExiting] = useState(false)
  const [showVerbose, setShowVerbose] = useState(false)
  const [progress, setProgress] = useState(100)

  const startRef = useRef(Date.now())
  const pausedAtRef = useRef(0)
  const isPausedRef = useRef(false)
  const frameRef = useRef<number>(0)
  const dismissedRef = useRef(false)

  const scheduleDismiss = (id: string) => {
    if (dismissedRef.current) return
    dismissedRef.current = true
    setExiting(true)
    setTimeout(() => onDismiss(id), EXIT_MS)
  }

  useEffect(() => {
    if (toast.sticky) return // pinned rows have no countdown — no auto-dismiss
    startRef.current = Date.now()
    const id = toast.id

    const tick = () => {
      if (isPausedRef.current) {
        frameRef.current = requestAnimationFrame(tick)
        return
      }
      const elapsed = Date.now() - startRef.current
      const remaining = Math.max(0, 100 - (elapsed / DURATION) * 100)
      setProgress(remaining)
      if (remaining <= 0) {
        scheduleDismiss(id)
      } else {
        frameRef.current = requestAnimationFrame(tick)
      }
    }
    frameRef.current = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frameRef.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [toast.id])

  const handleMouseEnter = () => {
    if (dismissedRef.current) return
    isPausedRef.current = true
    pausedAtRef.current = Date.now()
  }

  const handleMouseLeave = () => {
    if (!isPausedRef.current) return
    isPausedRef.current = false
    const pauseDuration = Date.now() - pausedAtRef.current
    startRef.current += pauseDuration
  }

  const dismiss = () => {
    scheduleDismiss(toast.id)
  }

  return (
    <div
      className={cn('sl-toast', exiting ? ' sl-toast--exit' : '')}
      role="alert"
      aria-live={toast.type === 'error' ? 'assertive' : 'polite'}
      aria-atomic="true"
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onClick={dismiss}
    >
      <span className="sr-only">
        {toast.sticky && 'Pinned. '}
        {toast.type === 'success' && 'Success: '}
        {toast.type === 'error' && 'Error: '}
        {toast.type === 'info' && 'Information: '}
      </span>

      <div className={cn('sl-toast__bar', styles.bar)} />

      <span className="sl-toast__body">
        <ToastIcon type={toast.type} className={cn('sl-toast__icon', styles.icon)} />
        <span className="sl-toast__message">
          {toast.sticky && (
            <span className="mr-1 inline-flex shrink-0 items-center align-middle text-xs text-muted-foreground">
              <IconPin className="h-3 w-3" aria-hidden="true" />
              <span className="sr-only">Pinned: </span>
            </span>
          )}
          {toast.message}
          {toast.verbose && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                setShowVerbose((v) => !v)
              }}
              className="active:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset sl-toast__verbose hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              {showVerbose ? 'Hide' : 'Details'}
            </button>
          )}
        </span>
        {toast.onUndo && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation()
              toast.onUndo!()
              dismiss()
            }}
            className="active:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset sl-toast__undo hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
          >
            Undo
          </button>
        )}
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation()
            dismiss()
          }}
          className="active:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset sl-toast__close hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
          aria-label={`Dismiss notification: ${toast.message}`}
        >
          <IconX className="h-3 w-3" />
        </button>
      </span>

      {showVerbose && toast.verbose && (
        <pre className="sl-toast__verbose-block">{toast.verbose}</pre>
      )}

      {!toast.sticky && (
        <span className="sl-toast__track">
          <span className={cn('sl-toast__fill', styles.bar)} style={{ width: `${progress}%` }} />
        </span>
      )}
    </div>
  )
}

interface ToastContainerProps {
  toasts: Toast[]
  onDismiss: (id: string) => void
  onClearAll?: () => void
}

export const ToastContainer = memo(function ToastContainer({
  toasts,
  onDismiss,
  onClearAll,
}: ToastContainerProps) {
  if (toasts.length === 0) return null
  return (
    <div className="sl-toast-container" role="region" aria-label="Notifications">
      {toasts.length > 2 && onClearAll && (
        <button
          type="button"
          onClick={onClearAll}
          className="active:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset absolute top-1 right-1 z-10 text-[11px] text-muted-foreground hover:text-foreground px-1.5 py-0.5 rounded bg-background/60 backdrop-blur-sm transition-colors"
          aria-label="Dismiss all notifications"
        >
          Clear all
        </button>
      )}
      {toasts.map((toast) => (
        <ToastItem key={toast.id} toast={toast} onDismiss={onDismiss} />
      ))}
    </div>
  )
})

// ── Radix Toast Bridge ──────────────────────────────────────────

import {
  ToastProvider,
  ToastViewport,
  Toast,
  ToastTitle,
  ToastDescription,
  ToastClose,
} from '@sloughgpt/strui'

const TYPE_BORDER: Record<ToastType, string> = {
  success: 'border-l-success',
  error: 'border-l-destructive',
  info: 'border-l-primary',
}

export function RadixToastContainer({ toasts, onDismiss, onClearAll }: ToastContainerProps) {
  const [mounted, setMounted] = useState(false)
  useEffect(() => setMounted(true), [])

  // The store's toasts must escape `.sl-app-shell` (height:100dvh;
  // overflow:hidden). `toastVariants` are `relative`, and `ToastProvider`
  // emits no wrapper element, so rendering them inline would drop them into
  // the shell's flex column where `overflow:hidden` clips them — the toast
  // row never reaches the viewport. Portal to `document.body` in a fixed
  // container (mirrors strui's `ToastViewport`) so they float above content
  // instead of being cut off at the shell edge.
  if (!mounted) return null
  return (
    <ToastProvider>
      {createPortal(
        <>
          {toasts.length > 2 && onClearAll && (
            <button
              type="button"
              onClick={onClearAll}
              className="active:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset fixed bottom-20 right-4 z-[301] text-[11px] text-muted-foreground hover:text-foreground px-1.5 py-0.5 rounded bg-background/60 backdrop-blur-sm transition-colors"
              aria-label="Dismiss all notifications"
            >
              Clear all
            </button>
          )}
          <div
            role="region"
            aria-label="Notifications"
            className="fixed bottom-20 right-0 z-[300] lg:bottom-0 flex flex-col-reverse gap-2 p-4 max-h-screen w-full sm:w-[400px] pointer-events-none"
          >
            {toasts.map((t) => (
              <Toast key={t.id} className={['border-l-4', TYPE_BORDER[t.type]].join(' ')}>
                <div className="flex items-start gap-3 w-full">
                  <span className="mt-0.5 text-sm shrink-0">
                    {t.type === 'success' ? (
                      <IconCheckCircle className="h-4 w-4 text-success-text" />
                    ) : t.type === 'error' ? (
                      <IconError className="h-4 w-4 text-destructive-text" />
                    ) : (
                      <IconInfo className="h-4 w-4 text-primary" />
                    )}
                  </span>
                  <div className="flex-1 min-w-0">
                    <ToastTitle className="text-sm">
                      {t.sticky && (
                        <span className="mr-1 inline-flex items-center align-middle text-xs font-normal text-muted-foreground">
                          <IconPin className="h-3 w-3" aria-hidden="true" />
                          <span className="sr-only">Pinned: </span>
                        </span>
                      )}
                      {t.message}
                    </ToastTitle>
                    {t.verbose && <ToastDescription className="mt-1">{t.verbose}</ToastDescription>}
                  </div>
                  <ToastClose onClick={() => onDismiss(t.id)} />
                </div>
              </Toast>
            ))}
          </div>
        </>,
        document.body,
      )}
      <ToastViewport />
    </ToastProvider>
  )
}

'use client'

import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'

import { ToastContainer } from '@/features/chat/components/feedback/Toast'
import { useToastStore } from '@/lib/notify'

/**
 * Global toast host.
 *
 * The single writer is `notify.toast` (lib/notify store/engine); this only
 * renders it. The full stack — undo, sticky, verbose, timed progress — is the
 * chat feedback renderer, portaled to document.body so the shell's
 * overflow:hidden cannot clip it. The retired Radix bridge is no longer
 * mounted.
 */
export function NotificationToasts() {
  const toasts = useToastStore((s) => s.toasts)
  const dismissToast = useToastStore((s) => s.dismissToast)
  const clearToasts = useToastStore((s) => s.clearToasts)
  const [mounted, setMounted] = useState(false)

  useEffect(() => setMounted(true), [])

  if (!mounted) return null
  return createPortal(
    <ToastContainer toasts={toasts} onDismiss={dismissToast} onClearAll={clearToasts} />,
    document.body,
  )
}

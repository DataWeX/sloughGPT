import { ErrorPanel } from '@sloughgpt/strui'

import { CommandPalette } from '@/components/CommandPalette'
import { DebugOverlay } from '@/components/DebugOverlay'
import { KeyboardShortcutsDialog } from '@/components/KeyboardShortcutsDialog'
import { OutputPanel } from '@/components/OutputPanel'
import { WhatsNewDialog } from '@/components/WhatsNewDialog'
import { RadixToastContainer } from '@/features/chat/components/feedback/Toast'
import type { Toast } from '@/lib/notify/types'

export interface ShellOverlaysProps {
  toasts: Toast[]
  onDismissToast: (id: string) => void
  onClearToasts: () => void
  shortcutsOpen: boolean
  onShortcutsOpenChange: (open: boolean) => void
  debugOpen: boolean
  onDebugOpenChange: (open: boolean) => void
  whatsNewOpen: boolean
  onWhatsNewOpenChange: (open: boolean) => void
  outputOpen: boolean
  onOutputClose: () => void
}

/**
 * Instance-level overlays mounted once at the shell root: error panel,
 * toasts, and the toggleable dialogs/panels (their open state lives in
 * AppLayout, driven by useWindowToggle bridges).
 */
export function ShellOverlays({
  toasts,
  onDismissToast,
  onClearToasts,
  shortcutsOpen,
  onShortcutsOpenChange,
  debugOpen,
  onDebugOpenChange,
  whatsNewOpen,
  onWhatsNewOpenChange,
  outputOpen,
  onOutputClose,
}: ShellOverlaysProps) {
  return (
    <>
      <ErrorPanel />
      <RadixToastContainer toasts={toasts} onDismiss={onDismissToast} onClearAll={onClearToasts} />
      <KeyboardShortcutsDialog open={shortcutsOpen} onOpenChange={onShortcutsOpenChange} />
      <DebugOverlay open={debugOpen} onOpenChange={onDebugOpenChange} />
      <CommandPalette />
      <WhatsNewDialog open={whatsNewOpen} onOpenChange={onWhatsNewOpenChange} />
      <OutputPanel open={outputOpen} onClose={onOutputClose} />
    </>
  )
}

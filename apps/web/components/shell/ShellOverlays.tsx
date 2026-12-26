import { ErrorPanel } from '@sloughgpt/strui'

import { CommandPalette } from '@/components/CommandPalette'
import { DebugOverlay } from '@/components/DebugOverlay'
import { KeyboardShortcutsDialog } from '@/components/KeyboardShortcutsDialog'
import { OutputPanel } from '@/components/OutputPanel'
import { WhatsNewDialog } from '@/components/WhatsNewDialog'
import { NotificationToasts } from '@/components/NotificationToasts'

export interface ShellOverlaysProps {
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
      <NotificationToasts />
      <KeyboardShortcutsDialog open={shortcutsOpen} onOpenChange={onShortcutsOpenChange} />
      <DebugOverlay open={debugOpen} onOpenChange={onDebugOpenChange} />
      <CommandPalette />
      <WhatsNewDialog open={whatsNewOpen} onOpenChange={onWhatsNewOpenChange} />
      <OutputPanel open={outputOpen} onClose={onOutputClose} />
    </>
  )
}

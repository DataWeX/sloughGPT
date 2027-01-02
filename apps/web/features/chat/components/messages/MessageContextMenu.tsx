'use client'

import { useState, useEffect, useCallback, useRef, useMemo, memo } from 'react'
import { cn } from '@sloughgpt/strui'
import {
  IconCopy,
  IconCheck,
  IconRefresh,
  IconEdit,
  IconStar,
  IconTrash,
  IconPin,
  IconMessage,
  IconChat,
} from '@sloughgpt/strui'

interface MessageContextMenuProps {
  messageId: string
  content: string
  role: 'user' | 'assistant'
  isBookmarked?: boolean
  isPinned?: boolean
  hasNote?: boolean
  hasThread?: boolean
  onCopy?: (text: string) => void
  onEdit?: (messageId: string) => void
  onBookmark?: (messageId: string) => void
  onPin?: (messageId: string) => void
  onRegenerate?: (messageId: string) => void
  onDelete?: (messageId: string) => void
  onSaveToKnowledge?: (messageId: string, content: string) => void
  onAddNote?: (messageId: string) => void
  onThread?: (messageId: string) => void
  children: React.ReactNode
}

interface MenuItem {
  label: string
  icon: React.ReactNode
  onClick: () => void
  variant?: 'default' | 'destructive'
  disabled?: boolean
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

function simpleMarkdownToHtml(md: string): string {
  return escapeHtml(md)
    .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code class="language-$1">$2</code></pre>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/^### (.+)$/gm, '<h3>$1</h3>')
    .replace(/^## (.+)$/gm, '<h2>$1</h2>')
    .replace(/^# (.+)$/gm, '<h1>$1</h1>')
    .replace(/^- (.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*<\/li>\n?)+/g, (m) => `<ul>${m}</ul>`)
    .replace(/\n{2,}/g, '</p><p>')
    .replace(/\n/g, '<br>')
    .replace(/^/, '<p>')
    .replace(/$/, '</p>')
}

export const MessageContextMenu = memo(function MessageContextMenu({
  messageId,
  content,
  role,
  isBookmarked,
  isPinned,
  hasNote,
  hasThread,
  onCopy,
  onEdit,
  onBookmark,
  onPin,
  onRegenerate,
  onDelete,
  onSaveToKnowledge,
  onAddNote,
  onThread,
  children,
}: MessageContextMenuProps) {
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState({ x: 0, y: 0 })
  const [copied, setCopied] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)
  // Auto-close timer from handleCopy — tracked so the [open] effect's
  // cleanup can cancel it. Otherwise it survives unmount and fires
  // setState after the component is gone (production: setState-after-
  // unmount leak; vitest: post-teardown "window is not defined" once
  // jsdom is destroyed).
  const closeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const aliveRef = useRef(true)
  useEffect(() => {
    aliveRef.current = true
    return () => {
      aliveRef.current = false
    }
  }, [])

  const handleContextMenu = useCallback((e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()
    const x = Math.min(e.clientX, window.innerWidth - 200)
    const y = Math.min(e.clientY, window.innerHeight - 280)
    setPos({ x, y })
    setOpen(true)
    setCopied(false)
  }, [])

  useEffect(() => {
    if (!open) return
    const close = () => setOpen(false)
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close()
    }
    document.addEventListener('keydown', handleKey)
    document.addEventListener('click', close)
    // Auto-focus first menu item
    const focusTimer = setTimeout(() => {
      const firstItem = menuRef.current?.querySelector(
        '[role="menuitem"]:not([disabled])',
      ) as HTMLElement
      firstItem?.focus()
    }, 0)
    return () => {
      // Runs on every open-change AND on unmount: cancels the pending
      // auto-close (stale cycle) and the focus timer (leak past cleanup).
      if (closeTimerRef.current !== null) {
        clearTimeout(closeTimerRef.current)
        closeTimerRef.current = null
      }
      clearTimeout(focusTimer)
      document.removeEventListener('keydown', handleKey)
      document.removeEventListener('click', close)
    }
  }, [open])

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(content)
      if (!aliveRef.current) return
      setCopied(true)
      onCopy?.(content)
      if (closeTimerRef.current !== null) clearTimeout(closeTimerRef.current)
      closeTimerRef.current = setTimeout(() => setOpen(false), 400)
    } catch {
      /* clipboard unavailable */
    }
  }, [content, onCopy])

  const items: MenuItem[] = useMemo(
    () => [
      {
        label: copied ? 'Copied!' : 'Copy',
        icon: copied ? <IconCheck className="h-3.5 w-3.5" /> : <IconCopy className="h-3.5 w-3.5" />,
        onClick: handleCopy,
      },
      ...(role === 'assistant'
        ? [
            {
              label: 'Copy as HTML',
              icon: <IconCopy className="h-3.5 w-3.5" />,
              onClick: async () => {
                try {
                  const html = simpleMarkdownToHtml(content)
                  await navigator.clipboard.write([
                    new ClipboardItem({ 'text/html': new Blob([html], { type: 'text/html' }) }),
                  ])
                  setOpen(false)
                } catch {
                  /* clipboard unavailable */
                }
              },
            },
          ]
        : []),
      ...(role === 'user' && onEdit
        ? [
            {
              label: 'Edit',
              icon: <IconEdit className="h-3.5 w-3.5" />,
              onClick: () => {
                onEdit(messageId)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(onBookmark
        ? [
            {
              label: isBookmarked ? 'Remove bookmark' : 'Bookmark',
              icon: <IconStar className={cn('h-3.5 w-3.5', isBookmarked && 'fill-current')} />,
              onClick: () => {
                onBookmark(messageId)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(onPin
        ? [
            {
              label: isPinned ? 'Unpin message' : 'Pin message',
              icon: <IconPin className={cn('h-3.5 w-3.5', isPinned && 'fill-current')} />,
              onClick: () => {
                onPin(messageId)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(role === 'assistant' && onRegenerate
        ? [
            {
              label: 'Regenerate',
              icon: <IconRefresh className="h-3.5 w-3.5" />,
              onClick: () => {
                onRegenerate(messageId)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(onSaveToKnowledge
        ? [
            {
              label: 'Save to knowledge',
              icon: <IconPin className="h-3.5 w-3.5" />,
              onClick: () => {
                onSaveToKnowledge(messageId, content)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(onAddNote
        ? [
            {
              label: hasNote ? 'Edit note' : 'Add note',
              icon: <IconMessage className="h-3.5 w-3.5" />,
              onClick: () => {
                onAddNote(messageId)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(onThread
        ? [
            {
              label: hasThread ? 'Open thread' : 'Reply in thread',
              icon: <IconChat className="h-3.5 w-3.5" />,
              onClick: () => {
                onThread(messageId)
                setOpen(false)
              },
            },
          ]
        : []),
      ...(onDelete
        ? [
            {
              label: 'Delete',
              icon: <IconTrash className="h-3.5 w-3.5" />,
              onClick: () => {
                onDelete(messageId)
                setOpen(false)
              },
              variant: 'destructive' as const,
            },
          ]
        : []),
    ],
    [
      copied,
      handleCopy,
      content,
      messageId,
      role,
      onEdit,
      onBookmark,
      isBookmarked,
      onPin,
      isPinned,
      onRegenerate,
      onSaveToKnowledge,
      onAddNote,
      hasNote,
      onThread,
      hasThread,
      onDelete,
    ],
  )

  return (
    <>
      <div onContextMenu={handleContextMenu}>{children}</div>
      {open && (
        <div
          ref={menuRef}
          className="fixed z-[200] min-w-[160px] rounded-lg border border-border/50 bg-popover shadow-xl py-1 animate-in fade-in zoom-in-95 duration-100"
          style={{ left: pos.x, top: pos.y }}
          role="menu"
          aria-label="Message actions"
          onKeyDown={(e) => {
            const menuItems = menuRef.current?.querySelectorAll('[role="menuitem"]:not([disabled])')
            if (!menuItems?.length) return
            const currentIndex = Array.from(menuItems).indexOf(document.activeElement as Element)
            if (e.key === 'ArrowDown') {
              e.preventDefault()
              const next = currentIndex < menuItems.length - 1 ? currentIndex + 1 : 0
              ;(menuItems[next] as HTMLElement).focus()
            } else if (e.key === 'ArrowUp') {
              e.preventDefault()
              const prev = currentIndex > 0 ? currentIndex - 1 : menuItems.length - 1
              ;(menuItems[prev] as HTMLElement).focus()
            } else if (e.key === 'Home') {
              e.preventDefault()
              ;(menuItems[0] as HTMLElement).focus()
            } else if (e.key === 'End') {
              e.preventDefault()
              ;(menuItems[menuItems.length - 1] as HTMLElement).focus()
            } else if (e.key === 'Escape') {
              e.preventDefault()
              setOpen(false)
            }
          }}
        >
          {items.map((item, idx) => (
            <button
              key={idx}
              type="button"
              role="menuitem"
              tabIndex={0}
              disabled={item.disabled}
              onClick={item.onClick}
              className={cn(
                'w-full flex items-center gap-2.5 px-3 py-2 text-sm text-left transition-colors',
                'hover:bg-muted/50 focus:bg-muted/50 focus:outline-none disabled:opacity-40 disabled:pointer-events-none',
                item.variant === 'destructive' &&
                  'text-destructive-text hover:bg-destructive/10 focus:bg-destructive/10',
                'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset',
              )}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </div>
      )}
    </>
  )
})

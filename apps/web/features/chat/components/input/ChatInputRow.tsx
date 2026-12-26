'use client'

import { useState, useCallback, useRef, memo, type RefObject } from 'react'
import { ChatInputAccessories } from './ChatInputAccessories'
import { ChatInputField } from './ChatInputField'
import { ChatSendButton } from './ChatSendButton'
import { SlashCommandMenu } from './SlashCommandMenu'
import { MentionMenu } from './MentionMenu'
import { cn } from '@sloughgpt/strui'
import { estimateTokens } from '@/lib/format-bytes'
import type { ChatCommand } from '@/lib/chat-commands'

interface ChatInputRowProps {
  value: string
  onChange: (value: string) => void
  onSend: () => void
  onStop?: () => void
  onCancel?: () => void
  loading: boolean
  disabled: boolean
  placeholder: string
  textareaRef: RefObject<HTMLTextAreaElement | null>
  onImage: (dataUrl: string) => void
  onTranscript: (text: string) => void
  onAudioRecorded?: (blob: Blob) => void
  onAudioTranscript?: (text: string) => void
  onGeneratedImage?: (dataUrl: string, prompt: string) => void
  onPDFAnalysis?: (analysis: string, filename: string) => void
  onPDFError?: (error: string) => void
  hasContent: boolean
  onExecuteCommand?: (cmd: ChatCommand, args: string[]) => void
  onKeyDown?: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void
}

export const ChatInputRow = memo(function ChatInputRow({
  value,
  onChange,
  onSend,
  onStop,
  onCancel,
  loading,
  disabled,
  placeholder,
  textareaRef,
  onImage,
  onTranscript,
  onAudioRecorded,
  onAudioTranscript,
  onGeneratedImage,
  onPDFAnalysis,
  onPDFError,
  hasContent,
  onExecuteCommand,
  onKeyDown,
}: ChatInputRowProps) {
  const [showSlashMenu, setShowSlashMenu] = useState(false)
  const [slashMenuDismissed, setSlashMenuDismissed] = useState(false)
  const [showMentionMenu, setShowMentionMenu] = useState(false)
  const [mentionMenuDismissed, setMentionMenuDismissed] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)
  const slashMenuDismissedRef = useRef(slashMenuDismissed)
  const mentionMenuDismissedRef = useRef(mentionMenuDismissed)
  slashMenuDismissedRef.current = slashMenuDismissed
  mentionMenuDismissedRef.current = mentionMenuDismissed

  const showSlash = showSlashMenu && value.startsWith('/')
  const showMention = showMentionMenu && value.startsWith('@')

  const handleExecuteCommand = useCallback(
    (cmd: ChatCommand, args: string[]) => {
      if (onExecuteCommand) {
        onExecuteCommand(cmd, args)
      } else {
        onChange(cmd.command + ' ')
      }
      setShowSlashMenu(false)
      setSlashMenuDismissed(true)
    },
    [onChange, onExecuteCommand],
  )

  const handleCloseSlash = useCallback(() => {
    setShowSlashMenu(false)
    setSlashMenuDismissed(true)
  }, [])

  const handleCloseMention = useCallback(() => {
    setShowMentionMenu(false)
    setMentionMenuDismissed(true)
  }, [])

  const handleChange = useCallback(
    (newVal: string) => {
      onChange(newVal)
      const slashDismissed = slashMenuDismissedRef.current
      const mentionDismissed = mentionMenuDismissedRef.current
      if (newVal.startsWith('/') && !slashDismissed) {
        setShowSlashMenu(true)
        setShowMentionMenu(false)
      } else if (newVal.startsWith('@') && !mentionDismissed) {
        setShowMentionMenu(true)
        setShowSlashMenu(false)
      } else {
        setShowSlashMenu(false)
        setShowMentionMenu(false)
      }
      if (!newVal.startsWith('/')) {
        setSlashMenuDismissed(false)
      }
      if (!newVal.startsWith('@')) {
        setMentionMenuDismissed(false)
      }
    },
    [onChange],
  )

  return (
    <div className="flex flex-col w-full" ref={containerRef}>
      <div className="relative">
        {showSlash && (
          <SlashCommandMenu
            value={value}
            onInsert={onChange}
            onClose={handleCloseSlash}
            onExecute={handleExecuteCommand}
          />
        )}
        {showMention && (
          <MentionMenu value={value} onInsert={onChange} onClose={handleCloseMention} />
        )}
      </div>
      <div
        className="w-full rounded-2xl border border-border/50 bg-card px-4 py-3 shadow-sm focus-within:border-primary/40 focus-within:shadow-md focus-within:ring-1 focus-within:ring-primary/10"
        role="group"
        aria-label="Message composition"
      >
        {/* Row 1 — the message field. Row 2 — controls, never inline with the
            first line of typed text. */}
        <ChatInputField
          value={value}
          onChange={handleChange}
          onSend={onSend}
          placeholder={placeholder}
          disabled={disabled}
          textareaRef={textareaRef}
          suppressEnter={showSlash || showMention}
          onKeyDown={onKeyDown}
        />
        <div className="mt-2 flex flex-wrap items-center gap-1">
          <ChatInputAccessories
            onImage={onImage}
            onTranscript={onTranscript}
            disabled={disabled}
            onAudioTranscript={onAudioTranscript}
            onGeneratedImage={onGeneratedImage}
            onPDFAnalysis={onPDFAnalysis}
            onPDFError={onPDFError}
            textareaRef={textareaRef}
            value={value}
            onChange={onChange}
          />
          <div className="ml-auto flex items-center gap-2">
            {value.length > 0 && (
              <span
                className={cn(
                  'text-[11px] tabular-nums',
                  value.length > 4000
                    ? 'text-destructive'
                    : value.length > 2000
                      ? 'text-warning'
                      : 'text-muted-foreground/40',
                )}
                aria-label={`Estimated ${estimateTokens(value)} tokens`}
              >
                ~{estimateTokens(value)}
              </span>
            )}
            <ChatSendButton
              loading={loading}
              hasContent={hasContent}
              onSend={onSend}
              onStop={onCancel ?? onStop}
              disabled={disabled}
            />
          </div>
        </div>
      </div>
    </div>
  )
})

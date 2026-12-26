'use client'

import React, { memo, useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { Virtuoso, type VirtuosoHandle } from 'react-virtuoso'
import { MessageBubble } from './../messages/MessageBubble'
import { EmptyState } from './../messages/EmptyState'
import { SystemBanner } from './../messages/SystemBanner'
import { ReasoningPanel } from './../messages/ReasoningPanel'
import { ToolCallPanel } from './../messages/ToolCallPanel'
import type { ToolCallEvent } from '@/lib/stream-chat-response'
import type { ApiHealthSnapshot } from '@/hooks/useApiHealth'
import type { ChatMessage } from './../types'
import { cn } from '@sloughgpt/strui'
import { MS_PER_DAY } from '@/lib/format-bytes'

function formatDateLabel(date: Date): string {
  const now = new Date()
  const input = new Date(date)
  // Calendar-day difference, NOT a rolling 24h window. The divider decision
  // below (isDifferentDay) compares Y/M/D, so the label must use the same
  // basis: flooring elapsed time labelled a message from yesterday evening
  // "Today" whenever it was read within 24h, producing two identical TODAY
  // dividers in a row. Round (not floor) so a 23h/25h DST day still counts
  // as one day.
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const startOfInput = new Date(input.getFullYear(), input.getMonth(), input.getDate()).getTime()
  const diffDays = Math.round((startOfToday - startOfInput) / MS_PER_DAY)
  if (diffDays === 0) return 'Today'
  if (diffDays === 1) return 'Yesterday'
  if (diffDays < 7) return input.toLocaleDateString(undefined, { weekday: 'long' })
  return input.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })
}

function isDifferentDay(a: Date | string | number, b: Date | string | number): boolean {
  const da = new Date(a)
  const db = new Date(b)
  return (
    da.getFullYear() !== db.getFullYear() ||
    da.getMonth() !== db.getMonth() ||
    da.getDate() !== db.getDate()
  )
}

interface ChatScreenProps {
  messages: ChatMessage[]
  loading: boolean
  sessionLoading?: boolean
  health: ApiHealthSnapshot
  suggestions?: { text: string; icon: string }[]
  toolEvents?: ToolCallEvent[]
  ragVerification?: {
    confidence: number
    is_verified: boolean
    hallucination_rate: number
    citations: string
    grounded_claims: number
    hallucinated_claims: number
  } | null
  onRefreshHealth: () => void
  onCopy: (text: string) => void
  onRegenerate?: (fromMessageId?: string) => void
  onThumbsUp?: (messageId: string) => void
  onThumbsDown?: (messageId: string) => void
  onEdit?: (messageId: string, newContent: string) => void
  searchQuery?: string
  onSuggestionClick?: (text: string) => void
  className?: string
  model?: string
  isBookmarked?: (id: string) => boolean
  onBookmark?: (messageId: string) => void
  onDelete?: (messageId: string) => void
  onSaveToKnowledge?: (messageId: string, content: string) => void
  collapsibleLength?: number
  onReact?: (messageId: string, emoji: string) => void
  onPin?: (messageId: string) => void
  temperature?: number
  contextLayers?: Array<{
    type: 'knowledge' | 'memory' | 'rag' | 'tool' | 'soul' | 'system'
    label: string
    detail?: string
  }>
  noteMap?: Record<string, string>
  onAddNote?: (messageId: string) => void
  selectionMode?: boolean
  selectedMessageIds?: Set<string>
  onToggleSelection?: (messageId: string) => void
  hasThread?: boolean | ((id: string) => boolean)
  onThread?: (messageId: string) => void
}

export function shouldFollowOutput(isAtBottom: boolean): 'auto' | false {
  // Instant follow when pinned to the bottom; never animate each streamed
  // token, and never yank the viewport back while the user is reading up.
  return isAtBottom ? 'auto' : false
}

export const ChatScreen = memo(function ChatScreen({
  messages,
  loading,
  sessionLoading,
  health,
  suggestions,
  toolEvents,
  ragVerification,
  onRefreshHealth,
  onCopy,
  onRegenerate,
  onThumbsUp,
  onThumbsDown,
  onEdit,
  searchQuery,
  onSuggestionClick,
  className,
  model,
  isBookmarked,
  onBookmark,
  onDelete,
  onSaveToKnowledge,
  collapsibleLength,
  onReact,
  onPin,
  noteMap,
  onAddNote,
  selectionMode,
  selectedMessageIds,
  onToggleSelection,
  hasThread,
  onThread,
}: ChatScreenProps) {
  const isOffline = health === 'offline'
  const hasModel = health !== null && health !== 'offline' && health.model_loaded
  const [emptyFading, setEmptyFading] = useState(false)
  const virtuosoRef = useRef<VirtuosoHandle>(null)

  const handleSuggestionClick = useCallback(
    (text: string) => {
      onSuggestionClick?.(text)
    },
    [onSuggestionClick],
  )

  const handleRegenerate = useCallback(
    (messageId: string) => {
      onRegenerate?.(messageId)
    },
    [onRegenerate],
  )

  const handleReact = useCallback(
    (messageId: string, emoji: string) => {
      onReact?.(messageId, emoji)
    },
    [onReact],
  )

  const handleAddNote = useCallback(
    (messageId: string) => {
      onAddNote?.(messageId)
    },
    [onAddNote],
  )

  const memoizedSuggestions = useMemo(() => {
    if (
      !onSuggestionClick ||
      loading ||
      messages.length === 0 ||
      messages[messages.length - 1].role !== 'assistant'
    )
      return null
    const last = messages[messages.length - 1].content.toLowerCase()
    const secondToLast =
      messages.length > 1 ? messages[messages.length - 2].content.toLowerCase() : ''
    const hasCode = last.includes('```')
    const isFileUpload = secondToLast.includes('📎') || secondToLast.includes('uploaded')
    const isSummary = last.length > 200 && !hasCode && !isFileUpload
    let suggestionsList: string[]
    if (isFileUpload) {
      suggestionsList = [
        'Summarize this',
        'What are the key points?',
        'Explain in simple terms',
        'What does this mean for me?',
      ]
    } else if (hasCode) {
      suggestionsList = ['Explain this code', 'Simplify this', 'How do I test this?']
    } else if (isSummary) {
      suggestionsList = ['Summarize this', "Explain like I'm 5", 'Tell me more', 'Give an example']
    } else {
      suggestionsList = ['Tell me more', 'Give an example', 'Why is that?']
    }
    return suggestionsList
  }, [messages, loading, onSuggestionClick])

  useEffect(() => {
    if (messages.length > 0) {
      setEmptyFading(true)
      const timer = setTimeout(() => setEmptyFading(false), 300)
      return () => clearTimeout(timer)
    } else {
      setEmptyFading(false)
    }
  }, [messages.length])

  // Virtuoso Header — system banners, loading skeleton, empty state, tool events
  const ListHeader = useCallback(
    () => (
      <>
        {isOffline && (
          <SystemBanner
            type="offline"
            title="API Server Offline"
            message="The API server is not responding. Make sure it is running."
            actionLabel="Check Again"
            onAction={onRefreshHealth}
          />
        )}

        {sessionLoading && (
          <div
            className="w-full px-4 sm:px-6 py-4 space-y-2"
            role="status"
            aria-busy="true"
            aria-label="Loading messages"
          >
            <span className="sr-only">Loading conversation...</span>
            {[1, 2, 3].map((i) => (
              <div
                key={i}
                className="animate-pulse motion-reduce:animate-none space-y-1"
                aria-hidden="true"
              >
                <div
                  className={cn(
                    'h-5 rounded-lg bg-muted/40',
                    i % 2 === 0 ? 'ml-8 w-2/3' : 'mr-8 w-1/2 ml-auto',
                  )}
                />
                <div
                  className={cn(
                    'h-2.5 rounded bg-muted/30',
                    i % 2 === 0 ? 'ml-8 w-1/3' : 'mr-8 w-1/4 ml-auto',
                  )}
                />
              </div>
            ))}
          </div>
        )}

        {messages.length === 0 && !isOffline && !sessionLoading && (
          <div
            className={cn(
              'transition-[opacity,transform] duration-300 motion-reduce:transition-none',
              emptyFading && 'opacity-0 scale-95',
            )}
          >
            <EmptyState
              hasModel={hasModel}
              suggestions={suggestions}
              onSuggestionClick={onSuggestionClick}
            />
          </div>
        )}

        {toolEvents && toolEvents.length > 0 && (
          <div className="w-full px-4 sm:px-6 pb-1">
            <ToolCallPanel events={toolEvents} />
          </div>
        )}

        {ragVerification && (
          <div className="w-full px-4 sm:px-6 pb-1">
            <div className="flex items-center gap-2 text-xs text-muted-foreground rounded-md border border-border/40 bg-muted/30 px-3 py-1.5">
              <span
                className={cn(
                  'inline-block h-1.5 w-1.5 rounded-full',
                  ragVerification.is_verified
                    ? 'bg-success'
                    : ragVerification.confidence > 0.5
                      ? 'bg-warning'
                      : 'bg-destructive',
                )}
              />
              <span>
                RAG: {ragVerification.is_verified ? 'Verified' : 'Unverified'} (
                {(ragVerification.confidence * 100).toFixed(0)}% confidence)
              </span>
              {ragVerification.grounded_claims > 0 && (
                <span className="text-success">{ragVerification.grounded_claims} grounded</span>
              )}
              {ragVerification.hallucinated_claims > 0 && (
                <span className="text-destructive">
                  {ragVerification.hallucinated_claims} hallucinated
                </span>
              )}
              {ragVerification.citations && (
                <span
                  className="truncate max-w-[200px] opacity-60"
                  title={ragVerification.citations}
                >
                  {ragVerification.citations.slice(0, 60)}
                  {ragVerification.citations.length > 60 ? '...' : ''}
                </span>
              )}
            </div>
          </div>
        )}
      </>
    ),
    [
      isOffline,
      sessionLoading,
      messages.length,
      emptyFading,
      hasModel,
      suggestions,
      onSuggestionClick,
      onRefreshHealth,
      toolEvents,
      ragVerification,
    ],
  )

  // Virtuoso Footer — suggestions, thinking indicator
  const ListFooter = useCallback(
    () => (
      <>
        {memoizedSuggestions && (
          <div
            className="flex flex-wrap gap-1 px-4 sm:px-6"
            role="group"
            aria-label="Suggested follow-ups"
          >
            {memoizedSuggestions.map((s) => (
              <button
                key={s}
                onClick={() => handleSuggestionClick(s)}
                className="active:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset px-2.5 py-1 rounded-full border border-border/50 bg-muted/30 text-[11px] text-muted-foreground hover:bg-muted/50 hover:text-foreground transition-colors"
              >
                {s}
              </button>
            ))}
          </div>
        )}

        {loading && messages.length > 0 && messages[messages.length - 1].role !== 'assistant' && (
          <ReasoningPanel isThinking={true} className="py-1" />
        )}
      </>
    ),
    [memoizedSuggestions, handleSuggestionClick, loading, messages],
  )

  // Virtuoso item content — renders each message with date dividers
  const itemContent = useCallback(
    (index: number, message: ChatMessage) => {
      const isLast = index === messages.length - 1
      const showRegenerate = message.role === 'assistant' && onRegenerate && !loading
      const isStreaming = loading && isLast && message.role === 'assistant'
      const prevMsg = index > 0 ? messages[index - 1] : null
      const showDateDivider = !prevMsg || isDifferentDay(prevMsg.timestamp, message.timestamp)

      return (
        <div className="mx-auto w-full px-4 sm:px-6 py-1.5">
          {showDateDivider && (
            <div
              className="relative flex items-center py-2"
              role="separator"
              aria-label={formatDateLabel(new Date(message.timestamp))}
            >
              <div className="flex-1 border-t border-border/40" />
              <span className="mx-3 text-xs font-medium text-muted-foreground/60 uppercase tracking-widest">
                {formatDateLabel(new Date(message.timestamp))}
              </span>
              <div className="flex-1 border-t border-border/40" />
            </div>
          )}
          <MessageBubble
            messageId={message.id}
            content={message.content}
            role={message.role}
            timestamp={message.timestamp}
            showTimestamp={true}
            model={model}
            images={message.images}
            metrics={message.metrics}
            onCopy={onCopy}
            onThumbsUp={onThumbsUp}
            onThumbsDown={onThumbsDown}
            onEdit={onEdit}
            onRegenerate={showRegenerate ? handleRegenerate : undefined}
            onSuggestionClick={onSuggestionClick}
            searchQuery={searchQuery}
            isStreaming={isStreaming}
            isError={message.isError}
            isBookmarked={isBookmarked?.(message.id)}
            onBookmark={onBookmark}
            onDelete={onDelete}
            onSaveToKnowledge={onSaveToKnowledge}
            collapsibleLength={collapsibleLength}
            onReact={onReact ? handleReact : undefined}
            onPin={onPin}
            hasNote={!!noteMap?.[message.id]}
            onAddNote={onAddNote ? handleAddNote : undefined}
            hasThread={typeof hasThread === 'function' ? hasThread(message.id) : hasThread}
            onThread={onThread}
          />
        </div>
      )
    },
    [
      messages,
      loading,
      model,
      onCopy,
      onRegenerate,
      onThumbsUp,
      onThumbsDown,
      onEdit,
      onSuggestionClick,
      searchQuery,
      isBookmarked,
      onBookmark,
      onDelete,
      onSaveToKnowledge,
      collapsibleLength,
      onReact,
      onPin,
      noteMap,
      onAddNote,
      hasThread,
      onThread,
      handleRegenerate,
      handleReact,
      handleAddNote,
    ],
  )

  // Stable key extractor
  const computeItemKey = useCallback((_index: number, message: ChatMessage) => message.id, [])

  return (
    <div className={cn('flex flex-col flex-1 min-h-0', className)}>
      {/* One polite status for the whole stream. Per-message live regions would
          announce every streamed token; aria-busy on the feed below already
          marks the region busy while generation runs. */}
      <div className="sr-only" role="status" aria-live="polite">
        {loading && !sessionLoading ? 'Assistant is responding' : ''}
      </div>
      <Virtuoso
        ref={virtuosoRef}
        style={{ height: '100%' }}
        data={messages}
        followOutput={shouldFollowOutput}
        initialTopMostItemIndex={Math.max(0, messages.length - 1)}
        computeItemKey={computeItemKey}
        // 200 items rendered twice around the viewport is a per-token cost on
        // long transcripts; a small overscan keeps scroll gaps closed without
        // reconciling messages that are off-screen.
        overscan={6}
        itemContent={itemContent}
        components={{
          Header: ListHeader,
          Footer: ListFooter,
        }}
        aria-label="Message history"
        aria-busy={loading}
      />
    </div>
  )
})

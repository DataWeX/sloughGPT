'use client'

import { useState, memo } from 'react'
import { Lightbulb } from 'lucide-react'
import { useLocale } from '@/hooks/useLocale'
import { IconChat, IconEdit, IconBrain, IconBolt } from '@sloughgpt/strui'
import { Button } from '@sloughgpt/strui'

interface EmptyStateProps {
  hasModel: boolean
  suggestions?: { text: string; icon: React.ReactNode }[]
  onSuggestionClick?: (text: string) => void
}

// First-impression empty state: one greeting, a short line, and a few
// concrete next actions. No capability rail or ambient glow — the composer
// and the suggestion chips carry the journey.
const QUICK_STARTERS = [
  { text: 'Explain quantum computing simply', icon: <Lightbulb className="h-3.5 w-3.5" /> },
  { text: 'Write a professional email', icon: <IconEdit className="h-3.5 w-3.5" /> },
  { text: 'Help me decide between two options', icon: <IconBrain className="h-3.5 w-3.5" /> },
  { text: 'Brainstorm weekend activities', icon: <IconBolt className="h-3.5 w-3.5" /> },
]

function computeGreeting(): string {
  const h = new Date().getHours()
  if (h < 12) return 'Good morning'
  if (h < 18) return 'Good afternoon'
  return 'Good evening'
}

export const EmptyState = memo(function EmptyState({
  hasModel,
  suggestions,
  onSuggestionClick,
}: EmptyStateProps) {
  const { t } = useLocale()
  // Lazy initializer: the greeting word is correct at first paint (the old
  // ''-then-effect version flashed "Ready!" before swapping to the real word).
  const [greeting] = useState(computeGreeting)

  const displayStarters = hasModel
    ? suggestions && suggestions.length > 0
      ? suggestions
      : QUICK_STARTERS
    : null

  return (
    <div
      className="flex flex-col items-center justify-center gap-4 py-8 sm:py-10 text-center px-4 animate-in fade-in duration-200 motion-reduce:animate-none"
      role="region"
      aria-label="Chat ready"
    >
      <div
        className="flex h-10 w-10 items-center justify-center rounded-xl bg-primary/10 text-primary"
        aria-hidden="true"
      >
        <IconChat className="h-5 w-5" />
      </div>

      <div className="space-y-1">
        <p className="text-base font-semibold text-foreground tracking-tight">
          {hasModel ? greeting + '!' : t('common.starting')}
        </p>
        <p className="text-xs text-muted-foreground max-w-sm leading-relaxed">
          {hasModel
            ? 'Just ask — writing, translation, ideas, explanations, or a plain chat.'
            : t('common.starting_sub')}
        </p>
      </div>

      {displayStarters && (
        <div className="w-full max-w-md space-y-2 pt-1">
          <p className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground/70">
            Or try asking
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
            {displayStarters.map((s) => (
              <button
                key={s.text}
                type="button"
                onClick={() => onSuggestionClick?.(s.text)}
                className="focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset w-full text-left px-3 py-2 text-xs rounded-lg border border-border/30 bg-card/30 hover:border-primary/20 hover:bg-primary/[0.03] hover:shadow-sm transition-colors duration-200 cursor-pointer flex items-center gap-2 group"
              >
                <span className="text-muted-foreground group-hover:text-primary/60 shrink-0 transition-colors">
                  {s.icon}
                </span>
                <span className="text-muted-foreground group-hover:text-foreground/80 truncate">
                  {s.text}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {!hasModel && (
        <div className="pt-1">
          <Button size="sm" className="gap-1.5 h-8 text-xs">
            <IconBolt className="w-3 h-3" aria-hidden="true" />
            Load a model to start
          </Button>
        </div>
      )}

      <p className="pt-1 text-[11px] text-muted-foreground/50">
        Enter to send ·{' '}
        <kbd className="rounded bg-muted/40 px-1 py-0.5 font-mono text-[11px] border border-border/20">
          /
        </kbd>{' '}
        for commands ·{' '}
        <kbd className="rounded bg-muted/40 px-1 py-0.5 font-mono text-[11px] border border-border/20">
          ?
        </kbd>{' '}
        for shortcuts
      </p>
    </div>
  )
})

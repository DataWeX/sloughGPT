'use client'

interface CompanionStripProps {
  speaker: string
  userName: string
  userMood: string
  speaking: boolean
  canReplay: boolean
  onUserNameChange: (value: string) => void
  onUserMoodChange: (value: string) => void
  onSpeak: () => void
  onReplay: () => void
}

const fieldClass =
  'min-w-0 rounded-md border border-border/60 bg-background/60 px-2 py-1 text-xs text-foreground placeholder:text-muted-foreground/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const actionClass =
  'rounded-md border border-border/60 px-2 py-1 text-xs text-foreground transition-colors hover:bg-primary/10 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50'

/**
 * Avatar + active-personality strip inside the chat window — shown only after
 * the built-in plugin hands off to `/chat?companion=1`. No new page, no new
 * banner surface, no UI mode switch. The personality comes from the soul
 * loaded under Personalities; the owner's name/mood become part of the persona
 * prompt carried on the single `/chat` turn, and this is the entry point to
 * the existing voice overlay. All colour comes from Noir Violet tokens.
 */
export function CompanionStrip({
  speaker,
  userName,
  userMood,
  speaking,
  canReplay,
  onUserNameChange,
  onUserMoodChange,
  onSpeak,
  onReplay,
}: CompanionStripProps) {
  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-border/50 bg-primary/[0.04] px-4 py-2">
      <span
        className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-primary/15 text-xs font-semibold text-primary ring-1 ring-primary/30"
        aria-hidden
      >
        {speaker.slice(0, 1).toUpperCase() || 'S'}
      </span>
      <span className="h-2 w-2 rounded-full bg-primary motion-safe:animate-pulse" aria-hidden />
      <span className="text-xs font-medium text-foreground">Companion conversation</span>
      <span className="text-xs text-muted-foreground">with {speaker}</span>

      <label className="sr-only" htmlFor="companion-owner-name">
        Your name
      </label>
      <input
        id="companion-owner-name"
        className={fieldClass}
        value={userName}
        placeholder="Your name"
        onChange={(e) => onUserNameChange(e.target.value)}
      />
      <label className="sr-only" htmlFor="companion-owner-mood">
        Your mood
      </label>
      <input
        id="companion-owner-mood"
        className={fieldClass}
        value={userMood}
        placeholder="How you feel"
        onChange={(e) => onUserMoodChange(e.target.value)}
      />

      <button
        type="button"
        className={actionClass}
        onClick={onSpeak}
        aria-label="Speak with companion"
      >
        Speak
      </button>
      <button
        type="button"
        className={actionClass}
        onClick={onReplay}
        disabled={!canReplay || speaking}
        aria-label="Replay last companion reply"
      >
        Replay
      </button>
      {speaking && (
        <span className="text-xs text-muted-foreground" aria-live="polite">
          Speaking…
        </span>
      )}
    </div>
  )
}

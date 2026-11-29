'use client'

/**
 * CompanionPluginPanel — the built-in companion ability's UI on the Plugins
 * tab. It is the avatar shell only: avatar, your name/mood and the
 * context-core/memory setting. Personality is not configured here — souls live
 * under Personalities, and the loaded soul rides the existing `/chat` turn.
 * Conversation never happens here either: the panel hands off to the one
 * `/chat` engine with `?companion=1`, which is the only gate that attaches the
 * companion fields to the shared turn.
 *
 * Gated on the plugin's local enabled flag (persisted in chatDB). Disabled
 * state explains how to turn it on. No new page, no new endpoint, no audio.
 */

import { useCallback, useEffect, useState } from 'react'
import { Button, EmptyCard, Input } from '@sloughgpt/strui'
import { User } from 'lucide-react'
import { useRouter } from '@/vite/next-compat/navigation'
import { chatDB } from '@/lib/db'

const ENABLED_KEY = 'companion:enabled'
const NAME_KEY = 'companion:user_name'
const MOOD_KEY = 'companion:user_mood'
const CORE_KEY = 'companion:context_core'

const fieldClass =
  'min-w-0 rounded-md border border-border/60 bg-background/60 px-2 py-1 text-xs text-foreground placeholder:text-muted-foreground/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const actionClass =
  'rounded-md border border-border/60 px-2 py-1 text-xs text-foreground transition-colors hover:bg-primary/10 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

export function CompanionPluginPanel() {
  const router = useRouter()
  const [enabled, setEnabled] = useState(false)
  const [userName, setUserName] = useState('')
  const [userMood, setUserMood] = useState('')
  const [contextCore, setContextCore] = useState(false)

  useEffect(() => {
    Promise.all([
      chatDB.getKV<string>(ENABLED_KEY),
      chatDB.getKV<string>(NAME_KEY),
      chatDB.getKV<string>(MOOD_KEY),
      chatDB.getKV<string>(CORE_KEY),
    ])
      .then(([isEnabled, name, mood, core]) => {
        setEnabled(isEnabled === '1')
        setUserName(name ?? '')
        setUserMood(mood ?? '')
        setContextCore(core === '1')
      })
      .catch(() => /* companion works with defaults */ {})
  }, [])

  const save = useCallback((key: string, value: string) => {
    void chatDB.setKV(key, value).catch(() => /* settings are best-effort */ {})
  }, [])

  if (!enabled) {
    return (
      <EmptyCard
        message="Companion plugin disabled"
        description="Enable the built-in companion avatar to set your name, mood and memory, then open it in the one chat window."
        action={
          <Button
            className={actionClass}
            onClick={() => {
              setEnabled(true)
              save(ENABLED_KEY, '1')
            }}
          >
            Enable companion
          </Button>
        }
      />
    )
  }

  return (
    <div className="space-y-4" data-testid="companion-plugin-panel">
      <div className="flex items-center gap-3">
        <span
          className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-primary/15 text-primary ring-1 ring-primary/30"
          aria-hidden
        >
          <User className="h-4 w-4" />
        </span>
        <div className="min-w-0">
          <h2 className="text-base font-semibold">Companion — Avatar</h2>
          <p className="text-xs text-muted-foreground">
            Personality comes from Personalities; this is the avatar and memory.
          </p>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <label className="min-w-0 space-y-1">
          <span className="text-xs text-muted-foreground">Your name</span>
          <Input
            aria-label="Your name"
            className={fieldClass}
            value={userName}
            placeholder="How should I address you?"
            onChange={(event) => {
              const value = event.target.value
              setUserName(value)
              save(NAME_KEY, value)
            }}
          />
        </label>
        <label className="min-w-0 space-y-1">
          <span className="text-xs text-muted-foreground">Your mood</span>
          <Input
            aria-label="Your mood"
            className={fieldClass}
            value={userMood}
            placeholder="How are you feeling?"
            onChange={(event) => {
              const value = event.target.value
              setUserMood(value)
              save(MOOD_KEY, value)
            }}
          />
        </label>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <Button
          aria-pressed={contextCore}
          className={actionClass}
          onClick={() => {
            const next = !contextCore
            setContextCore(next)
            save(CORE_KEY, next ? '1' : '0')
          }}
        >
          Context core {contextCore ? 'on' : 'off'}
        </Button>
        <Button className={actionClass} onClick={() => router.push('/chat?companion=1')}>
          Open companion chat
        </Button>
      </div>
    </div>
  )
}

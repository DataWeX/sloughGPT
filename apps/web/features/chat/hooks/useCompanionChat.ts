'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'

import { voiceController } from '@/lib/voice-controller'
import { chatDB } from '@/lib/db'
import { buildChatSystemPrompt, useChatStore } from '@/lib/chat-store'

const NAME_KEY = 'companion:user_name'
const MOOD_KEY = 'companion:user_mood'
const CORE_KEY = 'companion:context_core'
const DEFAULT_SPEAKER = 'Companion'

/**
 * Identity for a companion-entered `/chat` turn — never the default.
 *
 * Plain `/chat` renders with `enabled: false`: this hook stays inert (no
 * identity fetch, no persona prompt, no TTS). The built-in Companion plugin
 * panel hands off to `/chat?companion=1`, which enables it; then the owner
 * name/mood and context-core setting ride the single `/chat` stream as
 * turn-layer fields. Personality is NOT duplicated here — the soul loaded
 * under Personalities already travels on the same turn via `currentSoul`.
 * Typed and spoken turns share that one engine and transcript.
 */
export function useCompanionChat({
  enabled,
}: {
  enabled: boolean
  showToast: (message: string, type?: 'success' | 'error' | 'info') => void
}) {
  const [userName, setUserNameState] = useState('')
  const [userMood, setUserMoodState] = useState('')
  const [useContextCore, setUseContextCore] = useState(false)
  const [speaking, setSpeaking] = useState(false)
  const [lastReply, setLastReply] = useState('')

  // The active personality comes from Personalities (the store's currentSoul),
  // never from a second companion identity fetch.
  const currentSoul = useChatStore((s) => (enabled ? (s._config?.currentSoul ?? null) : null))
  const speaker = enabled && currentSoul?.name?.trim() ? currentSoul.name.trim() : DEFAULT_SPEAKER

  useEffect(() => {
    if (!enabled) return
    chatDB
      .getKV<string>(NAME_KEY)
      .then((saved) => {
        if (saved) setUserNameState(saved)
      })
      .catch(() => /* companion works without a saved name */ {})
    chatDB
      .getKV<string>(MOOD_KEY)
      .then((saved) => {
        if (saved) setUserMoodState(saved)
      })
      .catch(() => /* companion works without a saved mood */ {})
    chatDB
      .getKV<string>(CORE_KEY)
      .then((saved) => setUseContextCore(saved === '1'))
      .catch(() => /* context core is optional */ {})
  }, [enabled])

  const personaPrompt = useMemo(() => {
    if (!enabled) return ''
    const lines: string[] = []
    if (userName.trim()) lines.push(`The user's name is ${userName.trim()}.`)
    if (userMood.trim()) lines.push(`The user's mood is ${userMood.trim()}.`)
    return lines.join('\n')
  }, [enabled, userName, userMood])

  // Typed turns get the soul block from the chat store's prompt builder; the
  // voice overlay builds its own `/chat` body, so carry the loaded personality
  // plus owner context there too.
  const voiceSystemPrompt = useMemo(() => {
    if (!enabled) return ''
    return buildChatSystemPrompt(
      { customSystemPrompt: '', currentSoul, currentAgent: null, personaPrompt },
      '',
    )
  }, [enabled, currentSoul, personaPrompt])

  const setUserName = useCallback((value: string) => {
    setUserNameState(value)
    void chatDB.setKV(NAME_KEY, value).catch(() => {})
  }, [])

  const setUserMood = useCallback((value: string) => {
    setUserMoodState(value)
    void chatDB.setKV(MOOD_KEY, value).catch(() => {})
  }, [])

  const speak = useCallback(async (text: string) => {
    setSpeaking(true)
    try {
      const result = await voiceController.tts(text)
      if (result.audio && result.backend !== 'browser-fallback') {
        await voiceController.playAudio(result.audio, result.sample_rate)
        return
      }
      if ('speechSynthesis' in window) {
        await new Promise<void>((resolve) => {
          const utterance = new SpeechSynthesisUtterance(text)
          utterance.onend = () => resolve()
          utterance.onerror = () => resolve()
          window.speechSynthesis.speak(utterance)
        })
      }
    } catch {
      // Voice is an enhancement — the reply is already in the transcript.
    } finally {
      setSpeaking(false)
    }
  }, [])

  // Imperative subscription: token flushes replace the messages array many
  // times per turn. React must not re-render the whole page controller on each
  // flush — only once, when a completed reply appears.
  useEffect(() => {
    if (!enabled) return
    const findLatest = (state: ReturnType<typeof useChatStore.getState>) => {
      const messages = state.messages
      for (let i = messages.length - 1; i >= 0; i -= 1) {
        if (messages[i].role === 'assistant' && messages[i].content?.trim()) return messages[i]
      }
      return undefined
    }
    // Seed from the current transcript without speaking it — opening a saved
    // conversation must not replay its last reply unprompted.
    const initial = findLatest(useChatStore.getState())
    let spokenId: string | null = initial?.id ?? null
    if (initial) setLastReply(initial.content || '')
    return useChatStore.subscribe((state) => {
      if (state.loading) return // token flushes are not finished replies
      const latest = findLatest(state)
      if (!latest?.id || latest.id === spokenId) return
      spokenId = latest.id
      setLastReply(latest.content || '')
      void speak(latest.content || '')
    })
  }, [enabled, speak])

  const replay = useCallback(() => {
    if (lastReply) void speak(lastReply)
  }, [lastReply, speak])

  return {
    enabled,
    userName,
    setUserName,
    userMood,
    setUserMood,
    useContextCore: enabled && useContextCore,
    speaker,
    personaPrompt,
    voiceSystemPrompt,
    lastReply,
    speaking,
    replay,
  }
}

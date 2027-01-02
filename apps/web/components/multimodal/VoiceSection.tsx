'use client'
import { notify } from '@/lib/notify'

import { useState, useEffect, useRef } from 'react'
import {
  ActionCard,
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  Button,
  Textarea,
  StatCard,
  KpiGrid,
} from '@sloughgpt/strui'
import { IconRefresh } from '@sloughgpt/strui'
import { SectionLabel } from '@/components/composed/SectionLabel'
import { StatusBanner } from '@/components/composed/StatusBanner'
import { voiceController, type VoiceStatus } from '@/lib/voice-controller'
import { VoicePresetCard } from '@/components/voice/VoicePresetCard'

export function VoiceSection() {
  const [status, setStatus] = useState<VoiceStatus | null>(null)
  const [loading, setLoading] = useState(true)
  const [ttsText, setTtsText] = useState('')
  const [generating, setGenerating] = useState(false)
  const [lastResult, setLastResult] = useState<{
    duration_ms: number
    backend: string
    sample_rate: number
  } | null>(null)
  const [ttsError, setTtsError] = useState<string | null>(null)
  const [ttsCount, setTtsCount] = useState(0)
  const audioRef = useRef<HTMLAudioElement | null>(null)

  useEffect(() => {
    let active = true
    voiceController
      .getStatus()
      .then((d) => {
        if (active) setStatus(d)
      })
      .catch(() => {
        if (active) notify.toast('Could not load voice status', { type: 'error' })
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const handleRefreshStatus = async () => {
    try {
      setStatus(await voiceController.getStatus())
    } catch {
      notify.toast('Could not refresh voice status', { type: 'error' })
    }
  }

  const handleGenerate = async () => {
    if (!ttsText.trim()) return
    setGenerating(true)
    setTtsError(null)
    setLastResult(null)
    try {
      const data = await voiceController.tts(ttsText)
      if (data.detail) {
        setTtsError(data.detail)
        return
      }
      setLastResult({
        duration_ms: data.duration_ms,
        backend: data.backend,
        sample_rate: data.sample_rate,
      })
      setTtsCount((c) => c + 1)
      if (data.audio && data.backend !== 'browser-fallback') {
        const audio = new Audio(`data:audio/wav;base64,${data.audio}`)
        audioRef.current = audio
        audio.play().catch(() => {}) // autoplay policy — expected
      } else if (data.backend === 'browser-fallback') {
        if ('speechSynthesis' in window) {
          const utterance = new SpeechSynthesisUtterance(ttsText)
          window.speechSynthesis.speak(utterance)
        }
      }
    } catch (err) {
      setTtsError(err instanceof Error ? err.message : 'Could not tts')
    } finally {
      setGenerating(false)
    }
  }

  return (
    <>
      <div className="flex items-center justify-between border-b border-border/30 pb-2 pt-1">
        <SectionLabel>Text to Speech</SectionLabel>
      </div>

      {loading ? (
        <KpiGrid>
          <StatCard label="Loading" value="..." />
          <StatCard label="Loading" value="..." />
          <StatCard label="Loading" value="..." />
        </KpiGrid>
      ) : (
        <KpiGrid>
          <StatCard
            label="Text-to-Speech"
            value={status?.server_tts ? 'Available' : 'Unavailable'}
          />
          <StatCard label="Model" value={status?.model ?? 'None'} />
          <StatCard label="TTS Calls" value={ttsCount} />
        </KpiGrid>
      )}

      <ActionCard
        title="TTS Backend"
        actions={
          <Button
            size="sm"
            variant="ghost"
            onClick={handleRefreshStatus}
            aria-label="Refresh TTS status"
          >
            <IconRefresh className="h-4 w-4" />
          </Button>
        }
      >
        {status ? (
          <div className="space-y-3">
            <KpiGrid columns={4}>
              <StatCard
                label="Service"
                value={
                  <span className={status.server_tts ? 'text-success-text' : 'text-muted-foreground'}>
                    {status.server_tts ? 'Online' : 'Offline'}
                  </span>
                }
              />
              <StatCard label="Model" value={status.model ?? '—'} />
              <StatCard label="Fallback" value="Browser" />
              <StatCard
                label="Status"
                value={
                  <span className={status.error ? 'text-destructive-text' : 'text-success-text'}>
                    {status.error ? 'Error' : 'Ready'}
                  </span>
                }
              />
            </KpiGrid>
            {status.error && (
              <StatusBanner variant="error" message={status.error} dismissible={false} />
            )}
          </div>
        ) : (
          <p className="text-sm text-muted-foreground">Could not load TTS status.</p>
        )}
      </ActionCard>

      <VoicePresetCard />

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Test TTS</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <Textarea
            value={ttsText}
            onChange={(e) => setTtsText(e.target.value)}
            placeholder="Enter text to speak..."
            rows={3}
          />
          <div className="flex items-center gap-3">
            <Button size="sm" onClick={handleGenerate} disabled={generating || !ttsText.trim()}>
              {generating ? 'Generating...' : 'Generate & Play'}
            </Button>
            {lastResult && (
              <span className="text-xs text-muted-foreground">
                {lastResult.backend} · {lastResult.duration_ms}ms · {lastResult.sample_rate}Hz
              </span>
            )}
          </div>
          {ttsError && <StatusBanner variant="error" message={ttsError} dismissible={false} />}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">About</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-sm text-muted-foreground space-y-1">
            <p>Text-to-speech uses HuggingFace bark-small model when available.</p>
            <p>Falls back to browser native speechSynthesis if the model is unavailable.</p>
            <p>Voice input is available in the chat page via the microphone button.</p>
          </div>
        </CardContent>
      </Card>
    </>
  )
}

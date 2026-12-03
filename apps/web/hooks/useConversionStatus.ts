'use client'

import { useState, useEffect, useCallback, useRef } from 'react'
import { modelController, type ConversionStatus } from '@/lib/model-controller'
import { logger, trackEvent } from '@/lib/dev-log'

export type { ConversionStatus }

export function useConversionStatus(modelId: string | null) {
  const [status, setStatus] = useState<ConversionStatus | null>(null)
  const intervalRef = useRef<NodeJS.Timeout | null>(null)
  const hiddenRef = useRef(false)
  const prevStageRef = useRef<string | null>(null)

  const fetchStatus = useCallback(async () => {
    if (!modelId || hiddenRef.current) {
      return
    }
    try {
      const s = await modelController.conversionStatus(modelId)
      if (s.stage !== prevStageRef.current) {
        trackEvent('conversion_stage_changed', { from: prevStageRef.current, to: s.stage })
        prevStageRef.current = s.stage
      }
      if (s.stage === 'error') {
        trackEvent('conversion_error', {
          error: s.error || s.message || 'Unknown conversion error',
        })
      }
      setStatus(s)
      if (s.stage === 'ready' || s.stage === 'error' || s.stage === 'idle') {
        if (intervalRef.current) clearInterval(intervalRef.current)
      }
    } catch {
      /* polling errors are expected during conversion */
    }
  }, [modelId])

  useEffect(() => {
    if (!modelId) {
      setStatus(null)
      return
    }

    fetchStatus()

    intervalRef.current = setInterval(fetchStatus, 2000)

    const onVisibility = () => {
      hiddenRef.current = document.hidden
      if (!document.hidden) fetchStatus()
    }
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [modelId, fetchStatus])

  const startTracking = useCallback((id: string) => {
    modelController
      .conversionStatus(id)
      .then((s) => setStatus(s))
      .catch((e) => {
        logger.warning('Could not starttracking conversion status', {
          model_id: id,
          exception: String(e),
        })
      })
  }, [])

  return { status, startTracking }
}

export function formatStage(stage: string): string {
  const labels: Record<string, string> = {
    idle: 'Preparing',
    downloading: 'Downloading',
    converting: 'Converting to .slnc',
    protecting: 'Protecting files',
    loading: 'Loading into memory',
    ready: 'Ready',
    error: 'Error',
  }
  return labels[stage] || stage
}

'use client'

import { create } from 'zustand'
import { PUBLIC_API_URL } from '@/lib/config'
import { chatDB } from '@/lib/db'
import { trackEvent } from '@/lib/dev-log'
import { settingsController, type AllSettings } from '@/lib/settings-controller'

export interface AppSettings {
  apiUrl: string
  hfToken: string
  defaultTemp: number
  defaultMaxTokens: number
  defaultTopP: number
  defaultTopK: number
  /** Canvas preference, mirrored by the Appearance picker — `ThemeProvider.mode`
   *  is what actually reaches `<html>`. `system` is legacy: older clients
   *  persisted it, nothing writes it now (the picker offers three canvases). */
  theme: 'dark' | 'light' | 'high-contrast' | 'system'
  streaming: boolean
  customContext: string
  collapsibleMessageLength: number
  autoApproveTools: boolean
  trainingPreferredModel: string
  trainingPreferredMethod: string
  trainingMaxCheckpoints: number
  trainingAutoTrain: boolean
  trainingAutoTrainThreshold: number
  trainingEnableTracking: boolean
  /** Grace before the backend-drop banner raises (ms) — a blip never flashes it.
   *  Local-only: the banner fires when the backend is unreachable, so these
   *  flags must be readable offline — backend-persisted settings can't be. */
  bannerGraceMs: number
  /** How long the green reconnected banner stays before it retires (ms).
   *  0 disables the recovery confirmation entirely. */
  bannerHoldMs: number
}

export interface InjectedKnowledge {
  id: string
  content: string
  timestamp: number
}

export interface ModelReadiness {
  ready: boolean
  phase: string
  step: number
  total: number
  message: string
}

interface AppStore {
  settings: AppSettings
  injectedKnowledge: InjectedKnowledge[]
  modelReadiness: ModelReadiness
  updateSettings: (partial: Partial<AppSettings>) => void
  addKnowledge: (content: string) => void
  removeKnowledge: (id: string) => void
  clearKnowledge: () => void
  setModelReadiness: (readiness: Partial<ModelReadiness>) => void
}

const SETTINGS_KEY = 'app-settings'
const KNOWLEDGE_KEY = 'app-knowledge'
const DEBOUNCE_MS = 300

export const DEFAULT_SETTINGS: AppSettings = {
  apiUrl: PUBLIC_API_URL,
  hfToken: '',
  defaultTemp: 0.7,
  defaultMaxTokens: 300,
  defaultTopP: 0.85,
  defaultTopK: 40,
  theme: 'light',
  streaming: true,
  customContext: '',
  collapsibleMessageLength: 500,
  autoApproveTools: false,
  trainingPreferredModel: 'slo-1.6b',
  trainingPreferredMethod: 'finetune',
  trainingMaxCheckpoints: 10,
  trainingAutoTrain: false,
  trainingAutoTrainThreshold: 0.8,
  trainingEnableTracking: true,
  bannerGraceMs: 5_000,
  bannerHoldMs: 4_000,
}

let _settingsTimer: ReturnType<typeof setTimeout> | null = null
let _pendingSettings: Partial<AppSettings> | null = null

function _flushSettings(get: () => AppStore) {
  _settingsTimer = null
  if (!_pendingSettings) return
  const partial = _pendingSettings
  _pendingSettings = null
  const full = { ...get().settings, ...partial }
  chatDB.setKV(SETTINGS_KEY, full).catch((err: any) => {
    console.warn('Settings persistence failed:', err?.message || err)
    if (_pendingSettings) {
      _pendingSettings = { ..._pendingSettings, ...partial }
    } else {
      _pendingSettings = partial
    }
    _settingsTimer = setTimeout(() => _flushSettings(get), 2000)
  })
}

export const useAppStore = create<AppStore>()((set, get) => ({
  settings: DEFAULT_SETTINGS,
  injectedKnowledge: [],
  modelReadiness: {
    ready: false,
    phase: 'initializing',
    step: 0,
    total: 9,
    message: 'Starting...',
  },

  updateSettings: (partial) => {
    trackEvent('settings_changed', { keys: Object.keys(partial) })
    const next = { ...get().settings, ...partial }
    set({ settings: next })
    _pendingSettings = { ...(_pendingSettings ?? {}), ...partial }
    if (_settingsTimer) clearTimeout(_settingsTimer)
    _settingsTimer = setTimeout(() => _flushSettings(get), DEBOUNCE_MS)
    _pushToBackend(partial).catch(() => {})
  },

  setModelReadiness: (readiness) => {
    set((state) => ({ modelReadiness: { ...state.modelReadiness, ...readiness } }))
  },

  addKnowledge: (content) => {
    trackEvent('knowledge_added')
    const item = { id: `know_${Date.now()}`, content, timestamp: Date.now() }
    const next = [...get().injectedKnowledge, item]
    set({ injectedKnowledge: next })
    chatDB.setKV(KNOWLEDGE_KEY, next).catch(() => {})
  },

  removeKnowledge: (id) => {
    trackEvent('knowledge_removed', { id })
    const next = get().injectedKnowledge.filter((k) => k.id !== id)
    set({ injectedKnowledge: next })
    chatDB.setKV(KNOWLEDGE_KEY, next).catch(() => {})
  },

  clearKnowledge: () => {
    trackEvent('knowledge_cleared')
    set({ injectedKnowledge: [] })
    chatDB.deleteKV(KNOWLEDGE_KEY).catch(() => {})
  },
}))

let _initPromise: Promise<void> | null = null

export async function initStore() {
  if (_initPromise) return _initPromise
  _initPromise = (async () => {
    try {
      const [storedSettings, storedKnowledge] = await Promise.all([
        chatDB.getKV<AppSettings>(SETTINGS_KEY),
        chatDB.getKV<InjectedKnowledge[]>(KNOWLEDGE_KEY),
      ])
      if (storedSettings) {
        useAppStore.setState({ settings: { ...DEFAULT_SETTINGS, ...storedSettings } })
      }
      if (storedKnowledge) {
        useAppStore.setState({ injectedKnowledge: storedKnowledge })
      }
    } catch {
      // ignore init errors — store stays at defaults
    }
  })()
  return _initPromise
}

/** Reset the init guard — for tests only. */
export function _resetInitGuard() {
  _initPromise = null
}

if (typeof window !== 'undefined') {
  initStore()
}

export function useSettings() {
  return useAppStore((state) => state.settings)
}

export function useUpdateSettings() {
  return useAppStore((state) => state.updateSettings)
}

export function useModelReadiness() {
  return useAppStore((state) => state.modelReadiness)
}

export function setModelReadiness(readiness: Partial<ModelReadiness>) {
  useAppStore.getState().setModelReadiness(readiness)
}

export function getKnowledgeContext(): string {
  const state = useAppStore.getState()
  const { customContext } = state.settings
  const { injectedKnowledge } = state
  const allKnowledge = [
    ...(customContext ? [{ content: customContext }] : []),
    ...injectedKnowledge,
  ]
  if (allKnowledge.length === 0) return ''
  return `\n\n[IMPORTANT KNOWLEDGE - Use this information when responding:]\n${allKnowledge.map((k) => `• ${k.content}`).join('\n')}\n[/IMPORTANT KNOWLEDGE]`
}

let _backendSyncing = false

export async function syncWithBackend() {
  if (_backendSyncing) return
  _backendSyncing = true
  try {
    const backend = await settingsController.getAll()
    if (!backend) return
    const current = useAppStore.getState().settings
    const merged: AppSettings = {
      ...current,
      defaultTemp: backend.generation?.temperature ?? current.defaultTemp,
      defaultTopP: backend.generation?.top_p ?? current.defaultTopP,
      defaultTopK: backend.generation?.top_k ?? current.defaultTopK,
      defaultMaxTokens: backend.generation?.max_new_tokens ?? current.defaultMaxTokens,
      // Training: the backend is the source the auto-trainer reads, so the
      // panel must reflect it (the local store was IndexedDB-only before).
      trainingPreferredModel: backend.training?.preferred_model ?? current.trainingPreferredModel,
      trainingPreferredMethod:
        backend.training?.preferred_method ?? current.trainingPreferredMethod,
      trainingMaxCheckpoints: backend.training?.max_checkpoints ?? current.trainingMaxCheckpoints,
      trainingAutoTrain: backend.training?.auto_train ?? current.trainingAutoTrain,
      trainingAutoTrainThreshold:
        backend.training?.auto_train_quality_threshold ?? current.trainingAutoTrainThreshold,
      trainingEnableTracking: backend.training?.enable_tracking ?? current.trainingEnableTracking,
    }
    useAppStore.setState({ settings: merged })
  } catch {
    // backend unreachable — keep local settings
  } finally {
    _backendSyncing = false
  }
}

function _pushToBackend(partial: Partial<AppSettings>) {
  const generationUpdates: Record<string, unknown> = {}
  if ('defaultTemp' in partial) generationUpdates.temperature = partial.defaultTemp
  if ('defaultTopP' in partial) generationUpdates.top_p = partial.defaultTopP
  if ('defaultTopK' in partial) generationUpdates.top_k = partial.defaultTopK
  if ('defaultMaxTokens' in partial) generationUpdates.max_new_tokens = partial.defaultMaxTokens

  // Training lives on the auto-trainer's contract: the panel is the mainstay,
  // so every training edit reaches PATCH /settings/training (the engine reads
  // it live). "Auto-train threshold" is the 0-1 data-quality floor.
  const trainingUpdates: Record<string, unknown> = {}
  if ('trainingPreferredModel' in partial)
    trainingUpdates.preferred_model = partial.trainingPreferredModel
  if ('trainingPreferredMethod' in partial)
    trainingUpdates.preferred_method = partial.trainingPreferredMethod
  if ('trainingMaxCheckpoints' in partial)
    trainingUpdates.max_checkpoints = partial.trainingMaxCheckpoints
  if ('trainingAutoTrain' in partial) trainingUpdates.auto_train = partial.trainingAutoTrain
  if ('trainingAutoTrainThreshold' in partial)
    trainingUpdates.auto_train_quality_threshold = partial.trainingAutoTrainThreshold
  if ('trainingEnableTracking' in partial)
    trainingUpdates.enable_tracking = partial.trainingEnableTracking

  const pushes: Promise<unknown>[] = []
  if (Object.keys(generationUpdates).length > 0)
    pushes.push(settingsController.updateGeneration(generationUpdates))
  if (Object.keys(trainingUpdates).length > 0)
    pushes.push(settingsController.updateTraining(trainingUpdates))
  return pushes.length > 0 ? Promise.all(pushes) : Promise.resolve()
}

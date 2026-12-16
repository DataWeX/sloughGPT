/**
 * Shared startup vocabulary — one declaration, projected by both startup
 * surfaces: the boot overlay (StartupOverlay, ambient card) and the
 * developer startup tab (StartupTimeline, wide chart). Labels live here so
 * the two views can never drift apart; stage kinds stay owned by the
 * live-status store (`useLiveStatus`), this module only names them.
 */
import type { StartupStage } from '@/hooks/useLiveStatus'

export const STAGE_LABELS: Record<StartupStage, string> = {
  init: 'Initializing',
  critical: 'Starting core services',
  ready: 'Loading AI model',
  background: 'Almost ready',
  unknown: 'Connecting',
}

export const STAGE_ORDER: StartupStage[] = ['init', 'critical', 'ready', 'background']

export const HOOK_LABELS: Record<string, string> = {
  db_pool: 'Database',
  model_load: 'AI Model',
  core_routers: 'API Routes',
  model_ready: 'Model Warmup',
  training_restore: 'Training',
  wandb: 'Experiment Tracking',
  multimodal: 'Multimodal',
  metrics: 'Metrics',
  autotrainer: 'Auto Trainer',
  rag_ingest: 'RAG Ingestion',
}

/**
 * App feature components checked at startup: each entry's route module is
 * preloaded during boot and its real load state shown in the startup card
 * (loading → ready/error), the same way backend hooks are checked.
 * `path` is the feature's discovered route (talk rides the chat route).
 */
export interface FeatureComponent {
  id: string
  label: string
  path: string
}

export const FEATURE_COMPONENTS: FeatureComponent[] = [
  { id: 'chat', label: 'Chat', path: '/chat' },
  { id: 'talk', label: 'Talk', path: '/chat' },
  { id: 'training', label: 'Training', path: '/training' },
  { id: 'agents', label: 'Agents', path: '/agents' },
  { id: 'kanban', label: 'Kanban', path: '/kanban' },
  { id: 'knowledge', label: 'Knowledge', path: '/knowledge' },
  { id: 'workspace', label: 'Workspace', path: '/workspace' },
  { id: 'developer', label: 'Developer', path: '/developer' },
]

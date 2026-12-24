/**
 * Strui Component Versioning System
 *
 * Maps every strui component to its corresponding backend feature version.
 * Used for tracking component ↔ backend feature alignment across the stack.
 *
 * Convention:
 *   - Major bump: breaking API change in the component OR backend endpoint
 *   - Minor bump: new feature/prop added to component OR new backend endpoint
 *   - Patch bump: bugfix only
 *
 * State tracking: every feature also carries a lifecycle `state`
 * (stable / beta / experimental / deprecated) and ISO `releasedAt` /
 * `updatedAt` dates. This manifest is the current state, mirrored 1:1
 * by `apps/api/server/version.py` and parity-gated against it
 * (`tests/contract/test_version_registry_parity.py`). Every version or
 * state change is appended to `config/version_history.jsonl` via
 * `record_version_transition()` in version.py — the registry is current
 * state, the ledger is the audit trail. Dates on pre-ledger entries are
 * the ledger introduction date (2026-12-16), not original ship dates.
 */

export const STRUI_VERSION = '0.3.0' as const

/** Lifecycle states a feature version can be in. Mirrors VERSION_STATES in version.py. */
export const VERSION_STATES = ['stable', 'beta', 'experimental', 'deprecated'] as const

/** Lifecycle state of a feature version. */
export type VersionState = (typeof VERSION_STATES)[number]

/**
 * Each entry maps a feature domain to its version and the strui components it owns.
 * The `backend` field is the backend router prefix; `api` is the version string
 * returned by the backend health endpoint for that feature.
 */
export interface FeatureVersion {
  /** Backend router prefix (e.g. "/models", "/training") */
  backend: string
  /** Semantic version of the backend feature */
  api: string
  /** Lifecycle state of this feature version */
  state: VersionState
  /** ISO date (YYYY-MM-DD) this feature entered the current `api` version */
  releasedAt: string
  /** ISO date (YYYY-MM-DD) of the last version/state change */
  updatedAt: string
  /** Strui components that consume this feature */
  components: string[]
}

export const FEATURE_VERSIONS: Record<string, FeatureVersion> = {
  core: {
    backend: '/',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [
      'Button',
      'Badge',
      'Card',
      'Input',
      'NumberField',
      'PasswordField',
      'Textarea',
      'Label',
      'Switch',
      'Separator',
      'Checkbox',
      'Radio',
      'RadioGroup',
      'Progress',
      'Select',
      'Tabs',
      'ToggleGroup',
      'Slider',
      'Dialog',
      'AlertDialog',
      'DropdownMenu',
      'Collapsible',
      'Toast',
      'Tooltip',
      'Popover',
      'Skeleton',
      'LoadingDots',
      'Avatar',
      'Spinner',
      'Divider',
      'CardDeck',
      'SearchField',
      'Pagination',
      'EmptyState',
      'Chip',
      'Chips',
      'TagInput',
      'ErrorPanel',
      'StatCard',
      'KpiGrid',
      'ListRow',
      'ListSection',
      'EmptyCard',
    ],
  },
  chat: {
    backend: '/',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [
      'MessageBubble',
      'ChatThread',
      'PromptComposer',
      'TypingIndicator',
      'StreamingAssistantPlaceholder',
      'ChatLayout',
      'CodeSnippet',
      'ReasoningPanel',
      'AttachmentChip',
      'SourceList',
      'Citation',
    ],
  },
  models: {
    backend: '/models',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: ['ModelPicker', 'ModelStatusPill'],
  },
  training: {
    backend: '/training',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: ['JobStatus', 'TokenMeter'],
  },
  tools: {
    backend: '/agents',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: ['ToolCallCard'],
  },
  knowledge: {
    backend: '/knowledge',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: ['Citation', 'SourceList'],
  },
  layout: {
    backend: '/system',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [
      'AppShell',
      'NavRail',
      'PageHeader',
      'FormField',
      'SettingsRow',
      'InlineBanner',
      'Toolbar',
      'CopyButton',
      'KeyValueList',
      'ProgressBar',
      'StepIndicator',
      'SectionHeader',
      'ScrollPanel',
      'StatusDot',
      'FoldSection',
      'Timeline',
      'Breadcrumbs',
      'Kbd',
      'ThemeColorPicker',
    ],
  },
  health: {
    backend: '/health',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: ['StatusDot', 'StatCard', 'KpiGrid'],
  },
  // Backend features with no strui components yet — listed so the
  // manifest covers the full backend registry (parity-gated); components
  // are mapped when a component actually consumes the feature.
  feedback: {
    backend: '/feedback',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  datasets: {
    backend: '/datasets',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  souls: {
    backend: '/souls',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  memory: {
    backend: '/memory',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  multimodal: {
    backend: '/multimodal',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  vector: {
    backend: '/vector',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  security: {
    backend: '/security',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  vm: {
    backend: '/vm',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  shell: {
    backend: '/shell',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  infer: {
    backend: '/infer',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  tokenizer: {
    backend: '/tokenizer',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  benchmark: {
    backend: '/benchmark',
    api: '1.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [],
  },
  icons: {
    backend: '',
    api: '0.0.0',
    state: 'stable',
    releasedAt: '2026-12-16',
    updatedAt: '2026-12-16',
    components: [
      'IconSearch',
      'IconPlus',
      'IconChevronLeft',
      'IconChevronDown',
      'IconChevronRight',
      'IconChevronUp',
      'IconMenu',
      'IconX',
      'IconCheck',
      'IconChat',
      'IconStar',
      'IconPin',
      'IconClock',
      'IconSettings',
      'IconCopy',
      'IconRefresh',
      'IconTrash',
      'IconEdit',
      'IconMessage',
      'IconSend',
      'IconUser',
      'IconHome',
      'IconCog',
      'IconFolder',
      'IconDocument',
      'IconDownload',
      'IconUpload',
      'IconExternalLink',
      'IconModel',
      'IconModels',
      'IconBrain',
      'IconHeart',
      'IconThumbUp',
      'IconThumbDown',
      'IconInfo',
      'IconAlert',
      'IconCheckCircle',
      'IconError',
      'IconEye',
      'IconFilter',
      'IconSort',
      'IconMore',
      'IconMoon',
      'IconSun',
      'IconActivity',
      'IconCompare',
      'IconTraining',
      'IconBenchmark',
      'IconTokenizer',
      'IconExport',
      'IconLabs',
      'IconAgents',
      'IconLogin',
      'IconVision',
      'IconFile',
      'IconChangelog',
      'IconPlay',
      'IconMapPin',
      'IconBolt',
      'IconChart',
      'IconDot',
      'IconDotOutline',
      'IconSparkle',
      'IconCode',
      'IconBeaker',
      'IconBookmark',
      'IconSpeaker',
      'IconMic',
      'IconMicFilled',
      'IconStop',
      'IconImage',
      'IconGrid',
      'IconCloudOff',
      'IconRewrite',
      'IconExplain',
      'IconTranslate',
    ],
  },
} as const

/** All known component names flattened */
export type FeatureName = keyof typeof FEATURE_VERSIONS

/**
 * Look up which feature a component belongs to.
 * Returns { feature, version } or null if unknown.
 */
export function getComponentFeature(
  componentName: string,
): { feature: string; version: string } | null {
  for (const [feature, info] of Object.entries(FEATURE_VERSIONS)) {
    if (info.components.includes(componentName)) {
      return { feature, version: info.api }
    }
  }
  return null
}

/**
 * Return all features as a flat list for display/debug.
 */
export function listFeatures(): Array<{
  name: string
  backend: string
  api: string
  state: VersionState
  releasedAt: string
  updatedAt: string
  componentCount: number
}> {
  return Object.entries(FEATURE_VERSIONS).map(([name, info]) => ({
    name,
    backend: info.backend,
    api: info.api,
    state: info.state,
    releasedAt: info.releasedAt,
    updatedAt: info.updatedAt,
    componentCount: info.components.length,
  }))
}

/**
 * Lifecycle state of a feature, or null if unknown.
 */
export function getVersionState(feature: string): VersionState | null {
  return FEATURE_VERSIONS[feature]?.state ?? null
}

/** UI ↔ backend alignment for one feature version pair. */
export type VersionAlignment = 'match' | 'mismatch' | 'unknown'

/**
 * Compare a strui feature version against the backend-reported one.
 * Missing or placeholder ('0.0.0') versions are 'unknown', never a match.
 */
export function compareFeatureVersions(
  struiApi: string,
  backendApi: string | null | undefined,
): VersionAlignment {
  if (!struiApi || !backendApi || struiApi === '0.0.0' || backendApi === '0.0.0') return 'unknown'
  return struiApi === backendApi ? 'match' : 'mismatch'
}

/** Aggregate counts over FEATURE_VERSIONS (+ optional backend alignment). */
export interface VersionStateSummary {
  total: number
  byState: Record<VersionState, number>
  matched: number
  mismatched: number
  unknown: number
}

/**
 * Summarize feature state counts and, when backend features are given,
 * UI ↔ backend alignment counts. Without backend data every feature
 * counts as 'unknown' alignment.
 */
export function summarizeVersionState(
  backendFeatures?: Record<string, { api: string }> | null,
): VersionStateSummary {
  const byState: Record<VersionState, number> = {
    stable: 0,
    beta: 0,
    experimental: 0,
    deprecated: 0,
  }
  let matched = 0
  let mismatched = 0
  let unknown = 0
  for (const [name, info] of Object.entries(FEATURE_VERSIONS)) {
    byState[info.state] += 1
    const alignment = backendFeatures
      ? compareFeatureVersions(info.api, backendFeatures[name]?.api)
      : 'unknown'
    if (alignment === 'match') matched += 1
    else if (alignment === 'mismatch') mismatched += 1
    else unknown += 1
  }
  return { total: Object.keys(FEATURE_VERSIONS).length, byState, matched, mismatched, unknown }
}

/** What kind of change a ledger entry records. Mirrors version.py kinds. */
export type VersionTransitionKind = 'register' | 'version' | 'state' | 'version+state'

/**
 * One entry from config/version_history.jsonl (written by
 * `record_version_transition()` in apps/api/server/version.py).
 * `from` is null only for 'register' entries.
 */
export interface VersionTransition {
  /** ISO timestamp the change was recorded */
  at: string
  feature: string
  kind: VersionTransitionKind
  from: { api: string; state: VersionState } | null
  to: { api: string; state: VersionState }
  source: string
  reason?: string
}

/**
 * Recently-launched features shown as "New". Keyed by backend feature name.
 * `isNewFeature` auto-expires each entry once `windowDays` elapse —
 * no flags to flip in markup.
 */
export interface NewFeatureMeta {
  /** ISO date the feature launched (start of the freshness window) */
  releasedAt: string
  /** Days the "New" marker stays visible from release */
  windowDays: number
}

export const NEW_FEATURES: Record<string, NewFeatureMeta> = {
  consciousness: { releasedAt: '2026-09-20T00:00:00Z', windowDays: 30 },
  voice: { releasedAt: '2026-09-20T00:00:00Z', windowDays: 30 },
} as const

/**
 * True while a feature is inside its post-release freshness window.
 * Unknown or expired features return false. Pass `now` for deterministic tests.
 */
export function isNewFeature(feature: string, now: Date = new Date()): boolean {
  const meta = NEW_FEATURES[feature]
  if (!meta) return false
  const released = Date.parse(meta.releasedAt)
  if (Number.isNaN(released)) return false
  const elapsedDays = (now.getTime() - released) / 86_400_000
  return elapsedDays >= 0 && elapsedDays < meta.windowDays
}

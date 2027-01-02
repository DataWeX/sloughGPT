import { memo, useMemo } from 'react'
import { cn } from '../../lib/cn'
import {
  compareFeatureVersions,
  FEATURE_VERSIONS,
  summarizeVersionState,
  VERSION_STATES,
  type VersionAlignment,
  type VersionState,
  type VersionTransition,
} from '../../versions'

export interface FeatureVersionEntry {
  name: string
  backend: string
  state: VersionState
  struiVersion: string
  backendVersion: string | null
  componentCount: number
}

export interface VersionInspectorProps {
  /** Backend feature versions from GET /health/detailed → versions.features */
  backendFeatures?: Record<string, { backend: string; api: string; state?: string }>
  /** Recent ledger entries from GET /health/detailed → versions.transitions */
  transitions?: VersionTransition[]
  /** How many recent transitions to list (default 5) */
  maxTransitions?: number
  className?: string
}

const STATE_BADGE_CLASSES: Record<VersionState, string> = {
  stable: 'bg-success/10 text-success-text',
  beta: 'bg-warning/10 text-warning-text',
  experimental: 'bg-primary/10 text-primary',
  deprecated: 'bg-destructive/10 text-destructive-text',
}

const ALIGNMENT_DOT_CLASSES: Record<VersionAlignment, string> = {
  match: 'bg-success',
  mismatch: 'bg-warning',
  unknown: 'bg-muted-foreground/50',
}

interface VersionRowProps {
  name: string
  backend: string
  state: VersionState
  updatedAt: string
  struiVersion: string
  backendVersion: string | null
  componentCount: number
}

const VersionRow = memo(function VersionRow({
  name,
  backend,
  state,
  updatedAt,
  struiVersion,
  backendVersion,
  componentCount,
}: VersionRowProps) {
  const status = compareFeatureVersions(struiVersion, backendVersion)
  return (
    <div
      className="flex items-center justify-between py-1.5 text-sm font-normal"
      title={`updated ${updatedAt}`}
    >
      <div className="flex items-center gap-2 min-w-0">
        <span
          aria-hidden="true"
          className={cn(
            'inline-block w-2 h-2 rounded-full shrink-0',
            ALIGNMENT_DOT_CLASSES[status],
          )}
        />
        <span className="sr-only">version {status}</span>
        <span className="font-semibold truncate">{name}</span>
        <span className="text-muted-foreground text-xs truncate">{backend}</span>
        <span
          className={cn(
            'rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide shrink-0',
            STATE_BADGE_CLASSES[state],
          )}
        >
          {state}
        </span>
      </div>
      <div className="flex items-center gap-3 shrink-0 text-sm font-mono tabular-nums">
        <span className="text-muted-foreground">ui:{struiVersion}</span>
        <span className="text-muted-foreground">be:{backendVersion ?? '—'}</span>
        <span className="text-muted-foreground">{componentCount}c</span>
      </div>
    </div>
  )
})

interface TransitionRowProps {
  feature: string
  fromLabel: string
  toLabel: string
  dateLabel: string
  source: string
  reason: string
}

const TransitionRow = memo(function TransitionRow({
  feature,
  fromLabel,
  toLabel,
  dateLabel,
  source,
  reason,
}: TransitionRowProps) {
  return (
    <li className="flex items-baseline gap-1.5 text-xs min-w-0">
      <span className="font-semibold shrink-0">{feature}</span>
      <span className="font-mono tabular-nums text-muted-foreground truncate">
        {fromLabel} → {toLabel}
      </span>
      <span className="text-muted-foreground shrink-0">
        · {dateLabel} · {source}
        {reason ? ` · ${reason}` : ''}
      </span>
    </li>
  )
})

/**
 * VersionInspector — displays the alignment between strui component versions
 * and backend feature versions, each feature's lifecycle state, and the
 * most recent version/state transitions from the change ledger.
 */
export function VersionInspector({
  backendFeatures,
  transitions,
  maxTransitions = 5,
  className,
}: VersionInspectorProps) {
  const entries = useMemo(
    () =>
      Object.entries(FEATURE_VERSIONS).map(([name, info]) => ({
        name,
        backend: info.backend,
        state: info.state,
        updatedAt: info.updatedAt,
        struiVersion: info.api,
        backendVersion: backendFeatures?.[name]?.api ?? null,
        componentCount: info.components.length,
      })),
    [backendFeatures],
  )

  const summary = useMemo(
    () => summarizeVersionState(backendFeatures),
    [backendFeatures],
  )

  const recentTransitions = useMemo(
    () => (transitions ? transitions.slice(-maxTransitions).reverse() : []),
    [transitions, maxTransitions],
  )

  const stateParts = VERSION_STATES.filter((s) => summary.byState[s] > 0).map(
    (s) => `${s} ${summary.byState[s]}`,
  )

  return (
    <div className={cn('divide-y divide-border/50', className)}>
      <p
        className="pb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground"
        role="status"
      >
        {summary.total} features · {stateParts.join(' · ')}
        {backendFeatures && (
          <>
            {' '}
            · {summary.matched} matched · {summary.unknown} unknown
            {summary.mismatched > 0 && (
              <>
                {' '}
                ·{' '}
                <span className="text-warning-text font-medium">{summary.mismatched} mismatched</span>
              </>
            )}
          </>
        )}
      </p>
      {entries.map((entry) => (
        <VersionRow
          key={entry.name}
          name={entry.name}
          backend={entry.backend}
          state={entry.state}
          updatedAt={entry.updatedAt}
          struiVersion={entry.struiVersion}
          backendVersion={entry.backendVersion}
          componentCount={entry.componentCount}
        />
      ))}
      {recentTransitions.length > 0 && (
        <div className="pt-2">
          <p className="pb-1 text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Recent version changes
          </p>
          <ul className="space-y-1">
            {recentTransitions.map((t, i) => (
              <TransitionRow
                key={`${i}:${t.at}:${t.feature}:${t.kind}`}
                feature={t.feature}
                fromLabel={t.from ? `${t.from.api}/${t.from.state}` : 'new'}
                toLabel={`${t.to.api}/${t.to.state}`}
                dateLabel={t.at.slice(0, 10)}
                source={t.source}
                reason={t.reason ?? ''}
              />
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

export default VersionInspector

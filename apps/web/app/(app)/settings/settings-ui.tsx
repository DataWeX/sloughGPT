'use client'

/**
 * Shared UI atoms for the Settings page: the version badge, the
 * labelled slider, and the section disclosure. Pure render.
 */

import type { ReactNode } from 'react'
import {
  Badge,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  IconChevronRight,
  Slider,
} from '@sloughgpt/strui'
export const WEB_VERSION = '3.0.0'

export function VersionBadge({ label, version }: { label: string; version?: string | null }) {
  if (!version) return null
  return (
    <Badge
      variant="outline"
      className="text-xs font-mono px-1.5 py-0 h-5 text-muted-foreground border-border/40"
    >
      {label} {version}
    </Badge>
  )
}

export function SettingsSlider({
  label,
  value,
  onChange,
  min,
  max,
  step,
  formatValue,
}: {
  label: string
  value: number | undefined
  onChange: (v: number) => void
  min?: number
  max?: number
  step?: number
  formatValue?: (v: number) => string
}) {
  const safeValue = value ?? 0
  const display = formatValue ? formatValue(safeValue) : `${safeValue}`
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <label className="text-sm font-medium">{label}</label>
        <span className="text-sm text-muted-foreground">{display}</span>
      </div>
      <Slider
        value={[safeValue]}
        onValueChange={([v]: number[]) => onChange(v)}
        min={min}
        max={max}
        step={step}
      />
    </div>
  )
}

/**
 * Section disclosure for the Settings mega-page.
 *
 * The page measured 4,792–5,456px tall with every card visible at once
 * (walkthrough audit 2026-11-24, card 20261123_141032) — a recognition
 * and scan-load problem, not a missing-feature one. This stages it with
 * the 2-level progressive disclosure rule: primary sections open, advanced
 * ones collapsed behind a labelled row.
 *
 * Deliberately rides the surface ladder as an inline widget — no route,
 * no new page. CollapsibleContent keeps its children MOUNTED (grid-rows
 * 0fr/1fr, never unmounts), so existing tests that query card contents
 * keep passing whether a section is open or closed; only `toBeVisible`
 * assertions would care, and the settings suite has none.
 *
 * a11y comes from Collapsible itself: aria-expanded on the trigger,
 * role="region" on the content.
 */
export function SettingsSection({
  title,
  description,
  defaultOpen = false,
  children,
}: {
  title: string
  description?: string
  defaultOpen?: boolean
  children: ReactNode
}) {
  return (
    <Collapsible defaultOpen={defaultOpen}>
      <CollapsibleTrigger className="group flex w-full items-center justify-between gap-3 rounded-lg border border-border/40 bg-card px-4 py-3 text-left transition-colors hover:border-border/70 hover:bg-muted/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50 focus-visible:ring-offset-2">
        <span className="min-w-0">
          <span className="block text-sm font-semibold">{title}</span>
          {description ? (
            <span className="block text-xs text-muted-foreground">{description}</span>
          ) : null}
        </span>
        <IconChevronRight
          aria-hidden="true"
          className="h-4 w-4 shrink-0 text-muted-foreground transition-transform duration-200 group-data-[state=open]:rotate-90"
        />
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="space-y-4 pt-3">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}

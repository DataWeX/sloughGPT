/**
 * SloQML — declarative UI schema for sloughGPT.
 *
 * Single source of truth for UI. Compiled to web (strui + Tailwind) and
 * mobile (Tamagui) TSX by the compiler in compiler.ts.
 *
 * Design rules (enforced by the emitter, not convention):
 *   - Colors resolve to CSS/Tamagui tokens only — never hex, never arbitrary rgb().
 *   - Type scale steps only — never arbitrary px font sizes.
 *   - Spacing from the 4pt grid (gap/padding steps) only.
 *   - Radius from the design-system radius table only.
 */

export type Tone = 'success' | 'warning' | 'destructive' | 'muted' | 'primary' | 'accent'

/** A color value: either a semantic token reference or a literal hex (literal
 *  hex is rejected by the emitter — only tokens are allowed). */
export interface TokenRef { token: string }

export type Color = TokenRef | string

export interface Size { kind: 'scale'; step: 'xs' | 'sm' | 'base' | 'lg' | 'xl' | '2xl' | '3xl' }

export type Gap = 1 | 2 | 3 | 4 | 5 | 6

export type Radius = 'none' | 'sm' | 'md' | 'lg' | 'xl' | '2xl' | 'full'

export interface BaseNode {
  id?: string
  /** Object-spread style overrides applied on top of defaults (emitter-validated). */
  className?: string
}

/** ── Layout ───────────────────────────────────────────────────────────── */

export interface Page extends BaseNode {
  type: 'Page'
  title: string
  subtitle?: string
  sections: Section[]
}

export interface Section extends BaseNode {
  type: 'Section'
  title?: string
  children: Node[]
}

export interface Row extends BaseNode {
  type: 'Row'
  gap?: Gap
  children: Node[]
}

export interface Column extends BaseNode {
  type: 'Column'
  gap?: Gap
  children: Node[]
}

/** ── Primitives ───────────────────────────────────────────────────────── */

export interface Text extends BaseNode {
  type: 'Text'
  content: string
  size?: Size
  tone?: 'muted' | 'foreground' | 'primary' | 'success' | 'warning' | 'destructive'
}

export interface Button extends BaseNode {
  type: 'Button'
  label: string
  variant?: 'primary' | 'ghost' | 'destructive' | 'secondary'
  disabled?: boolean
}

export interface StatusDot extends BaseNode {
  type: 'StatusDot'
  tone: Tone
  pulse?: boolean
  label?: string
}

export interface StatCard extends BaseNode {
  type: 'StatCard'
  label: string
  value: string | number
  trend?: { value: number; positive: boolean }
}

export interface KpiGrid extends BaseNode {
  type: 'KpiGrid'
  columns?: 2 | 3 | 4
  cards: StatCard[]
}

export interface FoldSection extends BaseNode {
  type: 'FoldSection'
  heading: string
  children: Node[]
}

export interface Icon extends BaseNode {
  type: 'Icon'
  name: string
}

export type Node =
  | Page
  | Section
  | Row
  | Column
  | Text
  | Button
  | StatusDot
  | StatCard
  | KpiGrid
  | FoldSection
  | Icon

/** Top-level document. */
export interface Document {
  pages: Page[]
}

export function isPage(n: Node): n is Page { return n.type === 'Page' }
export function isSection(n: Node): n is Section { return n.type === 'Section' }
export function isRow(n: Node): n is Row { return n.type === 'Row' }
export function isColumn(n: Node): n is Column { return n.type === 'Column' }
export function isText(n: Node): n is Text { return n.type === 'Text' }
export function isButton(n: Node): n is Button { return n.type === 'Button' }
export function isStatusDot(n: Node): n is StatusDot { return n.type === 'StatusDot' }
export function isStatCard(n: Node): n is StatCard { return n.type === 'StatCard' }
export function isKpiGrid(n: Node): n is KpiGrid { return n.type === 'KpiGrid' }
export function isFoldSection(n: Node): n is FoldSection { return n.type === 'FoldSection' }
export function isIcon(n: Node): n is Icon { return n.type === 'Icon' }

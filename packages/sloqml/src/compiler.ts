/**
 * SloQML compiler.
 *
 * Validates a Document and emits web (strui + Tailwind) and mobile (Tamagui)
 * TSX. The emitter is the single place that knows how each node renders on
 * each provider — consumers never hand-roll UI from the schema.
 *
 * Design invariants (enforced here):
 *   - Colors resolve to tokens only — hex and arbitrary rgb() are rejected.
 *   - Type scale steps only — no arbitrary px font sizes.
 *   - Spacing from the 4pt grid; radius from the design-system table.
 */

import type {
  Document,
  Node,
  Page,
  Section,
  Row,
  Column,
  Text,
  Button,
  StatusDot,
  StatCard,
  KpiGrid,
  FoldSection,
  Icon,
  Color,
  Size,
  Tone,
  Radius,
  Gap,
} from './schema'
import {
  isPage,
  isSection,
  isRow,
  isColumn,
  isText,
  isButton,
  isStatusDot,
  isStatCard,
  isKpiGrid,
  isFoldSection,
  isIcon,
} from './schema'
import { emitWeb } from './emit-web'
import { emitMobile } from './emit-mobile'

export interface CompileOptions {
  provider: 'web' | 'mobile'
}

export interface CompileResult {
  provider: string
  source: string
  diagnostics: string[]
}

export function compile(doc: Document, opts: CompileOptions): CompileResult {
  const diagnostics: string[] = []
  const pages = doc.pages

  if (pages.length === 0) diagnostics.push('[sloqml] document has no pages')

  const source = opts.provider === 'web' ? emitWeb(pages, diagnostics) : emitMobile(pages, diagnostics)

  return { provider: opts.provider, source, diagnostics }
}

export { Document, Node, Page, Section, Row, Column, Text, Button, StatusDot, StatCard, KpiGrid, FoldSection, Icon, Color, Size, Tone }
export { isPage, isSection, isRow, isColumn, isText, isButton, isStatusDot, isStatCard, isKpiGrid, isFoldSection, isIcon }

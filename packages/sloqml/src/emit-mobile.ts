/**
 * Mobile emitter — produces React Native + Tamagui TSX (as strings).
 *
 * Colors resolve to Tamagui theme tokens ($background, $color, $borderColor,
 * ...) — never hex. Type scale from scales.ts (S/R/T). Spacing from the
 * 4pt grid.
 */

import type { Page, Section, Row, Column, Text, Button, StatusDot, StatCard, KpiGrid, FoldSection, Icon, Node } from './schema'
import { isPage, isSection, isRow, isColumn, isText, isButton, isStatusDot, isStatCard, isKpiGrid, isFoldSection, isIcon } from './schema'

const INDENT = '  '

function esc(s: string): string { return s.replace(/"/g, '\\"') }

function emitNode(node: Node, depth: number): string {
  const pad = INDENT.repeat(depth)
  const inner = INDENT.repeat(depth + 1)

  if (isPage(node)) {
    const sections = node.sections.map((s) => emitNode(s, depth + 1)).join('\n')
    return `${pad}<ScreenShell title="${esc(node.title)}">\n${sections}\n${pad}</ScreenShell>`
  }

  if (isSection(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    const title = node.title
      ? `${inner}<SectionHeader title="${esc(node.title)}" />\n`
      : ''
    return `${pad}<Section className="${esc(String(node.className ?? ''))}">\n${title}${children}${pad}</Section>`
  }

  if (isRow(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    return `${pad}<Row gap="${node.gap ?? 2}">\n${children}\n${pad}</Row>`
  }

  if (isColumn(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    return `${pad}<Column gap="${node.gap ?? 2}">\n${children}\n${pad}</Column>`
  }

  if (isText(node)) {
    return `${pad}<Text size="${node.size?.step ?? 'base'}" tone="${node.tone ?? 'foreground'}">${esc(node.content)}</Text>`
  }

  if (isButton(node)) {
    const disabled = node.disabled ? ' disabled' : ''
    return `${pad}<Button variant="${node.variant ?? 'primary'}"${disabled}>${esc(node.label)}</Button>`
  }

  if (isStatusDot(node)) {
    const pulse = node.pulse ? ' pulse' : ''
    const label = node.label ? ` label="${esc(node.label)}" showLabel` : ''
    return `${pad}<StatusDot tone="${node.tone}"${pulse}${label} />`
  }

  if (isStatCard(node)) {
    const trend = node.trend ? ` trend={{ value: ${node.trend.value}, positive: ${node.trend.positive} }}` : ''
    return `${pad}<StatCard label="${esc(node.label)}" value="${esc(String(node.value))}"${trend} />`
  }

  if (isKpiGrid(node)) {
    const cols = node.columns ?? 4
    const cards = node.cards.map((c) => emitStatCardInline(c, depth + 1)).join('\n')
    return `${pad}<KpiGrid columns={${cols}}>\n${cards}\n${pad}</KpiGrid>`
  }

  if (isFoldSection(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    return `${pad}<FoldSection heading="${esc(node.heading)}">\n${children}\n${pad}</FoldSection>`
  }

  if (isIcon(node)) {
    return `${pad}<Icon name="${esc(node.name)}" />`
  }

  return `${pad}<!-- unknown node ${(node as any).type} -->`
}

function emitStatCardInline(c: StatCard, depth: number): string {
  const pad = INDENT.repeat(depth)
  const trend = c.trend ? ` trend={{ value: ${c.trend.value}, positive: ${c.trend.positive} }}` : ''
  return `${pad}<StatCard label="${esc(c.label)}" value="${esc(String(c.value))}"${trend} />`
}

export function emitMobile(pages: Page[], diagnostics: string[]): string {
  const imports = `import { ScreenShell, Section, Row, Column, Text, Button, StatusDot, StatCard, KpiGrid, SectionHeader, FoldSection, Icon } from '@/components/sloqml'\n\n`
  const body = pages.map((p) => emitNode(p, 0)).join('\n\n')
  return imports + body + '\n'
}

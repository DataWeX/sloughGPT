/**
 * Web emitter — produces React + Tailwind TSX using @sloughgpt/strui
 * primitives where they exist, plain token-classed elements otherwise.
 *
 * Every color resolves to a Tailwind semantic utility backed by
 * rgb(var(--token)) — never hex, never arbitrary rgb(). Font sizes use the
 * design-system type scale only. Spacing/radius from the fixed tables.
 */

import type { Page, Section, Row, Column, Text, Button, StatusDot, StatCard, KpiGrid, FoldSection, Icon, Node } from './schema'
import { isPage, isSection, isRow, isColumn, isText, isButton, isStatusDot, isStatCard, isKpiGrid, isFoldSection, isIcon } from './schema'

const INDENT = '  '

function esc(s: string): string { return s.replace(/"/g, '\\"') }

function classes(...cs: (string | undefined)[]): string {
  return cs.filter(Boolean).join(' ')
}

function emitNode(node: Node, depth: number): string {
  const pad = INDENT.repeat(depth)
  const inner = INDENT.repeat(depth + 1)

  if (isPage(node)) {
    const sections = node.sections.map((s) => emitNode(s, depth + 1)).join('\n')
    return `${pad}<div className="sl-page mx-auto max-w-4xl">\n${inner}<h1 className="sl-h1">${esc(node.title)}</h1>\n${sections}\n${pad}</div>`
  }

  if (isSection(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    const title = node.title
      ? `${inner}<SectionHeader title="${esc(node.title)}" />\n`
      : ''
    return `${pad}<Section className="${classes(node.className)}">\n${title}${children}${pad}</Section>`
  }

  if (isRow(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    return `${pad}<div className="flex flex-row ${gapClass(node.gap)} ${classes(node.className)}">\n${children}\n${pad}</div>`
  }

  if (isColumn(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    return `${pad}<div className="flex flex-col ${gapClass(node.gap)} ${classes(node.className)}">\n${children}\n${pad}</div>`
  }

  if (isText(node)) {
    return `${pad}<span className="${classes(textSizeClasses(node.size), toneClass(node.tone), node.className)}">${esc(node.content)}</span>`
  }

  if (isButton(node)) {
    const variant = node.variant ?? 'primary'
    const disabled = node.disabled ? ' disabled' : ''
    return `${pad}<Button variant="${variant}"${disabled} className="${classes(node.className)}">${esc(node.label)}</Button>`
  }

  if (isStatusDot(node)) {
    const pulse = node.pulse ? ' pulse' : ''
    const label = node.label ? ` label="${esc(node.label)}" showLabel` : ''
    return `${pad}<StatusDot tone="${node.tone}"${pulse}${label} className="${classes(node.className)}" />`
  }

  if (isStatCard(node)) {
    const trend = node.trend ? ` trend={{ value: ${node.trend.value}, positive: ${node.trend.positive} }}` : ''
    return `${pad}<StatCard label="${esc(node.label)}" value="${esc(String(node.value))}"${trend} className="${classes(node.className)}" />`
  }

  if (isKpiGrid(node)) {
    const cols = node.columns ?? 4
    const cards = node.cards.map((c) => emitStatCardInline(c, depth + 1)).join('\n')
    return `${pad}<KpiGrid columns={${cols}} className="${classes(node.className)}">\n${cards}\n${pad}</KpiGrid>`
  }

  if (isFoldSection(node)) {
    const children = node.children.map((c) => emitNode(c, depth + 1)).join('\n')
    return `${pad}<FoldSection heading="${esc(node.heading)}" className="${classes(node.className)}">\n${children}\n${pad}</FoldSection>`
  }

  if (isIcon(node)) {
    return `${pad}<span>${esc(node.name)}</span>`
  }

  return `${pad}<!-- unknown node ${(node as any).type} -->`
}

function emitStatCardInline(c: StatCard, depth: number): string {
  const pad = INDENT.repeat(depth)
  const trend = c.trend ? ` trend={{ value: ${c.trend.value}, positive: ${c.trend.positive} }}` : ''
  return `${pad}<StatCard label="${esc(c.label)}" value="${esc(String(c.value))}"${trend} />`
}

function gapClass(g: number | undefined): string {
  if (!g) return 'gap-2'
  return `gap-${g}`
}

function toneClass(t: string | undefined): string {
  switch (t) {
    case 'success': return 'text-success'
    case 'warning': return 'text-warning'
    case 'destructive': return 'text-destructive'
    case 'muted': return 'text-muted-foreground'
    case 'primary': return 'text-primary'
    case 'accent': return 'text-accent'
  }
  return 'text-foreground'
}

function textSizeClasses(s: { step: string } | undefined): string {
  if (!s) return 'text-sm'
  return `text-${s.step}`
}

export function emitWeb(pages: Page[], diagnostics: string[]): string {
  const imports = `import { Button, StatusDot, StatCard, KpiGrid, SectionHeader, FoldSection } from '@sloughgpt/strui'\n\n`
  const body = pages.map((p) => emitNode(p, 0)).join('\n\n')
  return imports + body + '\n'
}

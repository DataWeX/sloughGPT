import { describe, it, expect } from 'vitest'
import { compile } from './compiler'
import { readFileSync } from 'node:fs'

const example = JSON.parse(
  readFileSync(new URL('../examples/settings-page.json', import.meta.url), 'utf8'),
) as any

describe('SloQML compiler', () => {
  it('emits web TSX with token-only classes and no hex', () => {
    const { source, diagnostics } = compile(example, { provider: 'web' })
    expect(diagnostics).toEqual([])
    expect(source).toContain('sl-page mx-auto max-w-4xl')
    expect(source).toContain('SectionHeader')
    expect(source).toContain('KpiGrid')
    expect(source).toContain('StatCard')
    expect(source).toContain('StatusDot')
    expect(source).toContain('FoldSection')
    // Token-only invariant: no hex colors anywhere in output
    expect(/#[0-9a-fA-F]{3,8}/.test(source)).toBe(false)
    // No arbitrary rgb() either
    expect(/rgba?\(\s*\d/.test(source)).toBe(false)
    // No arbitrary px font sizes
    expect(/text-\[\d/.test(source)).toBe(false)
  })

  it('emits mobile TSX with token-only references and no hex', () => {
    const { source, diagnostics } = compile(example, { provider: 'mobile' })
    expect(diagnostics).toEqual([])
    expect(source).toContain('ScreenShell')
    expect(source).toContain('SectionHeader')
    expect(source).toContain('KpiGrid')
    expect(source).toContain('StatCard')
    expect(source).toContain('StatusDot')
    expect(source).toContain('FoldSection')
    // Token-only invariant: no hex colors anywhere in output
    expect(/#[0-9a-fA-F]{3,8}/.test(source)).toBe(false)
    expect(/rgba?\(\s*\d/.test(source)).toBe(false)
  })

  it('emits no diagnostic for a valid page with empty sections', () => {
    const { diagnostics } = compile(
      { pages: [{ type: 'Page', title: 'Empty', sections: [] }] },
      { provider: 'web' },
    )
    expect(diagnostics).toEqual([])
  })

  it('reports a diagnostic for an empty document', () => {
    const { diagnostics } = compile({ pages: [] }, { provider: 'web' })
    expect(diagnostics).toContain('[sloqml] document has no pages')
  })
})

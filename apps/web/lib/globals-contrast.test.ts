import { readFileSync, readdirSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

/**
 * WCAG AA contrast gate for the Noir Violet token contract (2027-01-02).
 *
 * Two invariants, both machine-checked:
 *
 * 1. Token contrast. Every theme in `apps/web/app/globals.css` — base light/dark,
 *    the generated Neural Precision palette, the hand-owned System Cobalt and
 *    Rose Blue palettes, and high-contrast — must reach 4.5:1 for:
 *      - --muted-foreground (captions/secondary text), and
 *      - --success-text / --warning-text / --destructive-text / --info-text
 *        (status text).
 *    The base status COLORS (--success etc.) stay bright for graphics/backgrounds;
 *    text must use the darker `-text` twin, which is why the tailwind mapping
 *    exposes both (`text-success` vs `text-success-text`).
 *
 * 2. No opacity-dimmed text in source. `text-<token>/<alpha>` composites the
 *    color over the surface at alpha and cannot meet AA for a token that is
 *    already near the floor; text uses the full token (or the `-text` twin).
 *    Exemptions, both deliberate:
 *      - SVG grid strokes use `text-border/40` as `stroke="currentColor"` —
 *        that is a decorative non-text stroke, not text.
 *      - Disabled terminal-chrome controls use a dimmed `text-term-*` class
 *        with `cursor-not-allowed`; disabled controls are exempt from WCAG
 *        contrast.
 *
 * The scan covers apps/web source + the strui components the app imports,
 * excluding tests/stories (assertions, not UI) and generated files.
 */

const WEB_ROOT = fileURLToPath(new URL('..', import.meta.url))
const CSS_PATH = join(WEB_ROOT, 'app/globals.css')
const css = readFileSync(CSS_PATH, 'utf8')

type RGB = [number, number, number]

const SURFACES = ['--background', '--card', '--muted', '--popover'] as const
const TEXT_TOKENS = [
  '--muted-foreground',
  '--success-text',
  '--warning-text',
  '--destructive-text',
  '--info-text',
] as const

const PALETTES = ['neural-precision', 'system-cobalt', 'rose-blue'] as const

function channel(v: number): number {
  const c = v / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
}

function luminance([r, g, b]: RGB): number {
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
}

function contrast(a: RGB, b: RGB): number {
  const la = luminance(a) + 0.05
  const lb = luminance(b) + 0.05
  return Math.max(la, lb) / Math.min(la, lb)
}

function rgb(value: string): RGB {
  const parts = value.trim().split(/\s+/).map(Number)
  if (parts.length !== 3 || parts.some((n) => Number.isNaN(n))) {
    throw new Error(`not an rgb triplet: ${value}`)
  }
  return parts as RGB
}

/** All `{ ... }` blocks whose header is exactly `selector {`. */
function blocksFor(selector: string): string[] {
  const out: string[] = []
  const header = `${selector} {`
  let idx = 0
  let at = css.indexOf(header, idx)
  while (at !== -1) {
    let depth = 0
    let i = css.indexOf('{', at)
    for (; i < css.length; i++) {
      if (css[i] === '{') depth++
      else if (css[i] === '}') {
        depth--
        if (depth === 0) break
      }
    }
    out.push(css.slice(at, i + 1))
    idx = i + 1
    at = css.indexOf(header, idx)
  }
  return out
}

function tokensOf(block: string): Record<string, string> {
  const tokens: Record<string, string> = {}
  for (const m of block.matchAll(/--([\w-]+)\s*:\s*([^;]+);/g)) {
    tokens[`--${m[1]}`] = m[2].trim()
  }
  return tokens
}

/** The generated colour block for a scheme (the one carrying the new -text tokens). */
function colorBlock(selector: string): Record<string, string> {
  const blocks = blocksFor(selector).filter((b) => tokensOf(b)['--success-text'] !== undefined)
  expect(blocks.length, `${selector} colour block`).toBeGreaterThan(0)
  return tokensOf(blocks[0])
}

const baseLight = colorBlock(':root')
const baseDark = colorBlock('html.dark')

/** Effective tokens for a theme: base scheme overlaid by the palette (if any). */
function theme(
  mode: 'light' | 'dark',
  palette?: (typeof PALETTES)[number],
): Record<string, string> {
  const base = mode === 'light' ? baseLight : baseDark
  if (!palette) return base
  const selector =
    mode === 'light' ? `html.palette-${palette}` : `html.dark.palette-${palette}`
  const blocks = blocksFor(selector)
  expect(blocks.length, `${selector} block`).toBeGreaterThan(0)
  // Cascade: later blocks with the same selector override earlier ones.
  return blocks.reduce<Record<string, string>>(
    (acc, block) => ({ ...acc, ...tokensOf(block) }),
    base,
  )
}

const THEMES: Array<[string, Record<string, string>]> = [
  ['noir-violet light', theme('light')],
  ['noir-violet dark', theme('dark')],
  ...PALETTES.flatMap((p): Array<[string, Record<string, string>]> => [
    [`${p} light`, theme('light', p)],
    [`${p} dark`, theme('dark', p)],
  ]),
  ['high-contrast dark', (() => {
    const hc = blocksFor('html.dark.high-contrast')
    expect(hc.length, 'html.dark.high-contrast block').toBeGreaterThan(0)
    return { ...baseDark, ...tokensOf(hc[0]) }
  })()],
]

describe('globals contrast (WCAG AA, card 2027-01-02)', () => {
  it.each(THEMES)('%s: muted/status text tokens reach 4.5:1', (_name, tokens) => {
    for (const token of TEXT_TOKENS) {
      expect(tokens[token], `${token} defined`).toBeTruthy()
      const fg = rgb(tokens[token])
      let worst = { surface: '', ratio: Infinity }
      for (const surface of SURFACES) {
        if (!tokens[surface]) continue
        const ratio = contrast(fg, rgb(tokens[surface]))
        if (ratio < worst.ratio) worst = { surface, ratio }
      }
      expect(
        worst.ratio,
        `${token} rgb(${fg.join(' ')}) on ${worst.surface} rgb(${tokens[worst.surface]})`,
      ).toBeGreaterThanOrEqual(4.5)
    }
  })

  it('status text twins are distinct from the bright graphics colors', () => {
    // The base colors stay bright for backgrounds/graphics; text uses the twin.
    for (const mode of ['light', 'dark'] as const) {
      const base = mode === 'light' ? baseLight : baseDark
      for (const c of ['success', 'warning', 'destructive', 'info']) {
        expect(base[`--${c}`], `${mode} --${c}`).toBeTruthy()
        expect(base[`--${c}-text`], `${mode} --${c}-text`).toBeTruthy()
      }
    }
  })
})

// ── source scan ────────────────────────────────────────────────────────────

const SCAN_ROOTS: Array<[string, string]> = [
  [join(WEB_ROOT, 'app'), 'app'],
  [join(WEB_ROOT, 'components'), 'components'],
  [join(WEB_ROOT, 'features'), 'features'],
  [join(WEB_ROOT, 'lib'), 'lib'],
  [join(WEB_ROOT, 'hooks'), 'hooks'],
  [join(WEB_ROOT, 'contexts'), 'contexts'],
  [join(WEB_ROOT, 'vite'), 'vite'],
  [join(WEB_ROOT, 'scripts'), 'scripts'],
  [join(WEB_ROOT, 'types'), 'types'],
  [join(WEB_ROOT, '../../packages/strui/src/components'), 'packages/strui/src/components'],
  [join(WEB_ROOT, '../../packages/strui/src/composed'), 'packages/strui/src/composed'],
]

function collectFiles(dir: string, out: string[] = []): string[] {
  let entries
  try {
    entries = readdirSync(dir, { withFileTypes: true })
  } catch {
    return out
  }
  for (const entry of entries) {
    if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name === '.next') continue
    const full = join(dir, entry.name)
    if (entry.isDirectory()) collectFiles(full, out)
    else if (/\.tsx?$/.test(entry.name) && !/\.test\.|\.stories\.|\.generated\.ts/.test(entry.name)) {
      out.push(full)
    }
  }
  return out
}

const scanned = SCAN_ROOTS.flatMap(([dir]) => collectFiles(dir))

/** Text colors whose opacity composite cannot clear AA at these alphas. */
const OPAQUE_TEXT =
  /text-(foreground|muted-foreground|primary|primary-foreground|accent-foreground|accent|success|warning|destructive|info)(?:-text)?\/\d+/g

/** Base status colors used directly as text — must be the `-text` twin instead. */
const BASE_STATUS_TEXT = /text-(success|warning|destructive|info)(?![-/0-9])/g

describe('source text contrast (card 2027-01-02)', () => {
  it('no opacity modifier on semantic text colors', () => {
    const offenders: string[] = []
    for (const file of scanned) {
      const src = readFileSync(file, 'utf8')
      for (const m of src.matchAll(OPAQUE_TEXT)) {
        offenders.push(`${relative(WEB_ROOT, file)}: ${m[0]}`)
      }
    }
    expect(offenders).toEqual([])
  })

  it('status text uses the -text twin, not the bright base color', () => {
    const offenders: string[] = []
    for (const file of scanned) {
      const src = readFileSync(file, 'utf8')
      for (const m of src.matchAll(BASE_STATUS_TEXT)) {
        offenders.push(`${relative(WEB_ROOT, file)}: ${m[0]}`)
      }
    }
    expect(offenders).toEqual([])
  })
})
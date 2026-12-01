// @vitest-environment node
/**
 * Off-critical-path gate (docs/PRODUCT_ENGINEERING.md — "Off-critical path —
 * heavy visuals, heavy compute", card `20261108_134212`).
 *
 * Nothing that costs frames runs above the fold on route entry. A route-entry
 * file (`app/** /page.tsx`, `app/** /layout.tsx`) never owns an animation loop
 * and never imports a WebGL renderer statically; animation and scenes belong to
 * a leaf component a visibility gate mounts.
 *
 * The inventory in the doc records today's compliant surfaces. This gate only
 * ratchets the invariant — it does not forbid rAF in leaf components.
 */
import { describe, it, expect } from 'vitest'
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

const WEB_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')
const APP_ROOT = join(WEB_ROOT, 'app')

function walk(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    if (entry.name === 'node_modules' || entry.name.startsWith('.')) return []
    const full = join(dir, entry.name)
    if (entry.isDirectory()) return walk(full)
    return entry.isFile() ? [full] : []
  })
}

const WEB_FILES = walk(WEB_ROOT).filter((file) => /\.tsx?$/.test(file))
const APP_FILES = WEB_FILES.filter((file) => file.startsWith(APP_ROOT))
const ROUTE_ENTRY_FILES = APP_FILES.filter((file) => /(?:^|\/)(?:page|layout)\.tsx$/.test(file))

const rel = (file: string) => relative(WEB_ROOT, file)

describe('off-critical-path gate', () => {
  it('walks the app tree (guards against a silently broken walk)', () => {
    expect(ROUTE_ENTRY_FILES.length).toBeGreaterThan(40)
  })

  it('no route-entry file owns a requestAnimationFrame loop', () => {
    const offenders = ROUTE_ENTRY_FILES.filter((file) =>
      /requestAnimationFrame\s*\(/.test(readFileSync(file, 'utf8')),
    ).map(rel)

    expect(offenders).toEqual([])
  })

  it('no route-entry file imports three statically', () => {
    const offenders = ROUTE_ENTRY_FILES.filter((file) =>
      /(?:\bfrom\s*['"]three['"]|\brequire\(\s*['"]three['"]\s*\))/.test(
        readFileSync(file, 'utf8'),
      ),
    ).map(rel)

    expect(offenders).toEqual([])
  })

  it('route entries never import a three.js scene statically', () => {
    const sceneModules = WEB_FILES.filter((file) =>
      /(?:\bfrom\s*['"]three['"]|\brequire\(\s*['"]three['"]\s*\))/.test(
        readFileSync(file, 'utf8'),
      ),
    )
    expect(sceneModules.length).toBeGreaterThan(0)

    const staticImporters: string[] = []
    for (const scene of sceneModules) {
      // `import X from '…/KanbanScene'` — a static edge a lazy() boundary never makes.
      const sceneName = scene
        .replace(/\.tsx?$/, '')
        .split('/')
        .pop()!
      const staticImport = new RegExp(
        `^\\s*import\\s+(?!type\\b)[^;]*?from\\s*['"][^'"]*\\/${sceneName}['"]`,
        'm',
      )
      for (const route of ROUTE_ENTRY_FILES) {
        if (staticImport.test(readFileSync(route, 'utf8'))) {
          staticImporters.push(`${rel(route)} -> ${rel(scene)}`)
        }
      }
    }

    expect(staticImporters).toEqual([])
  })
})

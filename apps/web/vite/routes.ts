// Auto-wire every App Router page under app/<...>/page.tsx into react-router paths.
// NOTE: Do NOT put (app) in the glob pattern — () is extglob and matches nothing.
// Route groups are stripped in globToRoutePath instead.
// 2026-11-17 (route-companions card): loading.tsx/error.tsx companions are wired
// too — nearest-ancestor resolution per the Next segment rule.
import { lazy, type ComponentType } from 'react'
import { matchPath } from 'react-router-dom'

import type { RouteErrorProps } from './RouteErrorBoundary'

export type PageGlob = { default: ComponentType<Record<string, unknown>> }

/**
 * Structural route contract consumed by the route tree (AppRoutes) and by the
 * path helpers. DiscoveredRoute extends it with the lazy loader.
 */
export interface AppRouteEntry {
  path: string
  Component: ComponentType<Record<string, unknown>>
  /** Nearest loading.tsx at or above the page (Next segment rule). */
  Loading?: ComponentType<Record<string, unknown>>
  /** Nearest error.tsx at or above the page — speaks {error, reset}. */
  ErrorComponent?: ComponentType<RouteErrorProps>
}

/** Vite glob relative to apps/web (this module lives at apps/web/vite/routes.ts). */
const pageModules = import.meta.glob('../app/**/page.tsx') as Record<string, () => Promise<unknown>>

// Companions load EAGERLY: a suspended route's fallback must exist the instant
// its page chunk starts loading (a lazy fallback that suspends renders blank,
// not a skeleton), and an error UI must be present synchronously at catch time.
// 23 + 25 thin wrappers — cheap, and they share PageSkeleton/CustomErrorHandler.
const loadingModules = import.meta.glob('../app/**/loading.tsx', {
  eager: true,
}) as Record<string, { default: ComponentType<Record<string, unknown>> }>
const errorModules = import.meta.glob('../app/**/error.tsx', {
  eager: true,
}) as Record<string, { default: ComponentType<RouteErrorProps> }>

export function globToRoutePath(globPath: string): string {
  // '../app/(app)/settings/page.tsx' | '../app/(app)/page.tsx' | '../app/(app)/training/job/[id]/page.tsx'
  let p = globPath.replace(/^\.\.\/app\//, '')
  // Strip App Router route groups: (app)/, (marketing)/, …
  p = p.replace(/\([^)]+\)\//g, '')
  p = p.replace(/\/page\.tsx$/, '')
  p = p.replace(/^page\.tsx$/, '')
  if (p === '' || p === '.') return '/'
  p = p.replace(/\[([^\]]+)\]/g, ':$1')
  return p.startsWith('/') ? p : `/${p}`
}

export interface DiscoveredRoute extends AppRouteEntry {
  /** Preload the page chunk without rendering (startup feature checks). */
  load: () => Promise<unknown>
}

/** '../app/(app)/chat/loading.tsx' -> '../app/(app)/chat' */
function companionDir(globPath: string): string {
  return globPath.slice(0, globPath.lastIndexOf('/'))
}

function buildCompanionIndex<T>(
  modules: Record<string, { default: ComponentType<T> }>,
): Map<string, ComponentType<T>> {
  const index = new Map<string, ComponentType<T>>()
  for (const [globPath, mod] of Object.entries(modules)) {
    index.set(companionDir(globPath), mod.default)
  }
  return index
}

/** Walk the page's directory chain up to ../app — first companion wins. */
function resolveCompanion<T>(
  pageGlobPath: string,
  index: Map<string, ComponentType<T>>,
): ComponentType<T> | undefined {
  let dir = companionDir(pageGlobPath)
  for (;;) {
    const hit = index.get(dir)
    if (hit) return hit
    if (dir === '../app') return undefined
    const cut = dir.lastIndexOf('/')
    if (cut <= 0) return undefined
    dir = dir.slice(0, cut)
  }
}

function buildRoutes(): DiscoveredRoute[] {
  const loadingIndex = buildCompanionIndex(loadingModules)
  const errorIndex = buildCompanionIndex(errorModules)

  const built = Object.entries(pageModules).map(([globPath, rawLoad]) => {
    const path = globToRoutePath(globPath)
    const load = async () => {
      const mod = (await rawLoad()) as PageGlob
      if (!mod || typeof mod.default !== 'function') {
        throw new Error(`Page module missing default export: ${globPath}`)
      }
      return { default: mod.default }
    }
    return {
      source: globPath,
      route: {
        path,
        Component: lazy(load),
        load,
        Loading: resolveCompanion(globPath, loadingIndex),
        ErrorComponent: resolveCompanion(globPath, errorIndex),
      } satisfies DiscoveredRoute,
    }
  })

  // Fail loud on ambiguity instead of letting the first page win silently:
  // two modules resolving to one path would make matching order-dependent.
  assertUniqueRoutePaths(built.map(({ route, source }) => ({ path: route.path, source })))

  return built
    .map(({ route }) => route)
    .sort((a, b) => a.path.localeCompare(b.path))
}

/**
 * Fail loud on ambiguous route paths: two modules resolving to one path would
 * make matching order-dependent. Runs at module load so the failure is a build
 * error, not a silent first-wins.
 */
export function assertUniqueRoutePaths(
  entries: ReadonlyArray<{ path: string; source: string }>,
): void {
  const owners = new Map<string, string>()
  for (const { path, source } of entries) {
    const owner = owners.get(path)
    if (owner) {
      throw new Error(
        `Duplicate route path "${path}": ${owner} and ${source} both resolve to it.`,
      )
    }
    owners.set(path, source)
  }
}

export const discoveredRoutes: DiscoveredRoute[] = buildRoutes()

export const routePathList: string[] = discoveredRoutes.map((r) => r.path)

if (import.meta.env.DEV && typeof window !== 'undefined') {
  ;(window as unknown as { __vite_routes?: string[] }).__vite_routes = routePathList
}

/** Param names in a route path, in order: `/a/:id/b` → `['id']`. */
export function routeParamNames(path: string): string[] {
  return Array.from(path.matchAll(/:([^/]+)/g), (match) => match[1])
}

/**
 * Build a concrete URL from a route pattern. Throws when a required param is
 * missing/empty so a link cannot silently render `/training/job/undefined`.
 * Values are percent-encoded; extra keys are ignored (forward-compatible).
 */
export function buildRoute(
  path: string,
  params: Record<string, string | number> = {},
): string {
  const missing = routeParamNames(path).filter((name) => {
    const value = params[name]
    return value === undefined || value === null || value === ''
  })
  if (missing.length > 0) {
    throw new Error(`buildRoute(${path}): missing route param(s): ${missing.join(', ')}`)
  }
  return path.replace(/:([^/]+)/g, (_match, name: string) =>
    encodeURIComponent(String(params[name])),
  )
}

interface ScoredMatch {
  route: DiscoveredRoute
  params: Record<string, string>
  /** Static segments beat dynamic ones; path length breaks ties. */
  score: number
}

/**
 * Match a concrete pathname against the route table, preferring static
 * segments over dynamic ones (`/training/job/new` wins over `:id`).
 * Returns the first match in ranking order, or null for a 404 path.
 */
export function resolveRoute(
  pathname: string,
): { route: DiscoveredRoute; params: Record<string, string> } | null {
  let best: ScoredMatch | null = null
  for (const route of discoveredRoutes) {
    const match = matchPath({ path: route.path, end: true }, pathname)
    if (!match) continue
    const segments = route.path.split('/').filter(Boolean)
    const staticSegments = segments.filter((s) => !s.startsWith(':')).length
    const score = staticSegments * 1000 + segments.length
    if (!best || score > best.score) {
      best = { route, params: match.params as Record<string, string>, score }
    }
  }
  return best ? { route: best.route, params: best.params } : null
}

const prefetchedRoutes = new Set<string>()

/**
 * Warm a route's chunk without rendering it — on link hover, never at boot.
 * Deduped per route (a dynamic route is one chunk for every instance), and a
 * failed preload is silent: prefetch must not surface errors.
 */
export function prefetchRoute(to: string): void {
  const path = to.split(/[?#]/, 1)[0] || '/'
  const match = resolveRoute(path)
  if (!match || prefetchedRoutes.has(match.route.path)) return
  prefetchedRoutes.add(match.route.path)
  void match.route.load().catch(() => {
    /* best-effort preload */
  })
}

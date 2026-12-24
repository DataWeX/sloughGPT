// Shared legacy-path redirects — single source of truth for proxy.ts (Next)
// and the Vite dev/static middleware (Phase 4).

export const IGNORE_PATHS = ['/_next', '/favicon', '/sw.js', '/workbox']

export const REDIRECTS: Record<string, string> = {
  '/companion': '/souls',
  '/personality': '/souls',
  '/evaluate': '/benchmark',
  '/compare': '/benchmark',
  '/lora-eval': '/benchmark',
  '/experiments': '/benchmark',
  '/token-tree': '/tokenizer',
  '/meta-weights': '/models',
  '/infer': '/models',
  '/world': '/models',
  '/registry': '/models',
  '/memory': '/knowledge',
  '/kb': '/knowledge',
  '/docstore': '/knowledge',
  '/collections': '/datasets',
  '/self-train': '/training',
  '/learn': '/training',
  '/auto-train': '/training',
  '/rate-limit': '/monitoring',
  '/admin': '/settings',
  '/auth': '/settings',
  '/export': '/settings',
  '/errors': '/monitoring',
  '/security': '/monitoring',
  // Route-map row `/files` <- `/files` + `/images` (card 7839a7c6): the images
  // page was absorbed into /files, so the old path now 307s there. Note that
  // /files itself is a LIVE route — never add it as a redirect source, or the
  // 307 fires before routing and the page becomes unreachable (that exact bug
  // shipped once: both /files and /images pointed at /developer). The entry
  // count and that live-route invariant are pinned in redirect-plugin.test.ts.
  '/images': '/files',
  '/mole': '/plugins-cloud',
  '/session': '/chat',
  '/voice': '/chat?mode=talk',
  '/writing': '/chat?mode=write',
  '/rewrite': '/chat?mode=rewrite',
  '/translate': '/chat?mode=translate',
  '/brainstorm': '/chat?mode=brainstorm',
  '/decide': '/chat?mode=decide',
  '/explain': '/chat?mode=explain',
  '/wellness': '/chat?mode=wellness',
  '/shell': '/developer',
  '/vm': '/developer',
  '/workflow': '/feedback',
  '/tools': '/chat',
  // Workspace consolidation (card 20261201_102959): 13 tenancy pages collapsed
  // into ONE `/workspace` page with five URL-persisted tabs. Every retired path
  // 307s into the tab that absorbed it, so bookmarks and deep links survive.
  // `/workspace` itself is LIVE — never add it as a redirect source.
  '/workspace-dashboard': '/workspace',
  '/workspaces': '/workspace',
  '/users': '/workspace?tab=members',
  '/usage': '/workspace?tab=usage',
  '/audit-trail': '/workspace?tab=usage',
  '/members': '/workspace?tab=members',
  '/permissions': '/workspace?tab=members',
  '/workspace-settings': '/workspace?tab=settings',
  '/api-keys': '/workspace?tab=settings',
  '/notifications': '/workspace?tab=settings',
  '/shared-data': '/workspace?tab=data',
  '/workspace-search': '/workspace?tab=data',
  '/workspace/members': '/workspace?tab=members',
  '/workspace/members/permissions': '/workspace?tab=members',
  '/workspace/data': '/workspace?tab=data',
  '/workspace/data/search': '/workspace?tab=data',
  '/workspace/usage': '/workspace?tab=usage',
  '/workspace/audit': '/workspace?tab=usage',
  '/workspace/settings': '/workspace?tab=settings',
  '/workspace/settings/api-keys': '/workspace?tab=settings',
  '/workspace/settings/notifications': '/workspace?tab=settings',
  '/settings/workspace': '/workspace?tab=settings',
}

export function isIgnoredPath(pathname: string): boolean {
  return IGNORE_PATHS.some((p) => pathname.startsWith(p))
}

/** Exact-path redirect lookup. Target may include `?query`. */
export function resolveRedirect(pathname: string): string | null {
  if (isIgnoredPath(pathname)) return null
  return REDIRECTS[pathname] ?? null
}

/** Split a redirect target into path + search (for react-router `<Navigate to>`). */
export function splitTarget(target: string): { path: string; search: string } {
  const q = target.indexOf('?')
  if (q === -1) return { path: target, search: '' }
  return { path: target.slice(0, q), search: target.slice(q) }
}

export type RedirectIssue =
  | { source: string; target: string; reason: 'live_source' | 'unknown_target' | 'loop' }

/**
 * Validate the legacy redirect table against the live route table.
 *
 * A redirect must not shadow a live route (the /files regression: the 307 fired
 * before routing and the page became unreachable), must terminate at a real
 * route (or at another redirect that does), and must not cycle. Pure and
 * side-effect free so the browser table and the tests share one checker.
 */
export function validateRedirectTable(
  routes: ReadonlyArray<{ path: string }>,
  redirects: Record<string, string> = REDIRECTS,
): RedirectIssue[] {
  const livePaths = new Set(routes.map((route) => splitTarget(route.path).path))
  const issues: RedirectIssue[] = []

  const resolveChain = (
    source: string,
    seen: string[],
  ): { target: string; issues: RedirectIssue[] } | null => {
    if (seen.includes(source)) {
      return { target: source, issues: [{ source, target: source, reason: 'loop' }] }
    }
    const target = redirects[source]
    if (!target) return null
    const targetPath = splitTarget(target).path
    if (livePaths.has(targetPath)) return { target, issues: [] }
    if (targetPath in redirects) {
      const result = resolveChain(targetPath, [...seen, source])
      return result ?? { target, issues: [{ source, target, reason: 'unknown_target' }] }
    }
    return { target, issues: [{ source, target, reason: 'unknown_target' }] }
  }

  for (const source of Object.keys(redirects)) {
    if (livePaths.has(source)) {
      issues.push({ source, target: redirects[source], reason: 'live_source' })
    }
    const result = resolveChain(source, [])
    if (result) issues.push(...result.issues)
  }

  return issues
}

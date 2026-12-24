'use client'

import { usePathname } from '@/vite/next-compat/navigation'
import { useLocale } from '@/hooks/useLocale'
import { NAV_SECTIONS } from '@/lib/navigation'

/**
 * Derives a page kicker (section label) from the current route.
 *
 * Maps the pathname to its nav section's labelKey so every page gets a
 * consistent category label without needing to pass `kicker` explicitly.
 * Returns `undefined` when the route isn't in any nav section.
 */
export function usePageKicker(): string | undefined {
  const pathname = usePathname()
  const { t } = useLocale({ optional: true })

  for (const section of NAV_SECTIONS) {
    for (const route of section.routes) {
      if (pathname === route.path || pathname.startsWith(route.path + '/')) {
        return t(section.labelKey)
      }
    }
  }

  return undefined
}

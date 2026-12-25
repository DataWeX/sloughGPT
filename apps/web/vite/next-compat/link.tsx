import { Link as RouterLink, type LinkProps as RouterLinkProps } from 'react-router-dom'
import type { AnchorHTMLAttributes, MouseEvent, ReactNode } from 'react'

import { prefetchRoute } from '@/vite/routes'

export type LinkProps = Omit<AnchorHTMLAttributes<HTMLAnchorElement>, 'href'> & {
  href: RouterLinkProps['to'] | string | URL
  replace?: boolean
  scroll?: boolean
  /** Warm the target chunk on hover before the click (opt-in, deduped). */
  prefetch?: boolean
  passHref?: boolean
  children?: ReactNode
}

/**
 * next/link → react-router Link (href→to).
 *
 * `prefetch` is app intent, not next/link's: on hover it preloads the target
 * route chunk once (deduped in vite/routes). Off by default so incidental
 * links don't burn bandwidth; primary nav passes it. Click always loads on
 * demand, so keyboard/activation paths never depend on the prefetch.
 */
export default function Link({
  href,
  replace,
  scroll: _scroll,
  prefetch = false,
  passHref: _passHref,
  onMouseEnter,
  ...rest
}: LinkProps) {
  const to = typeof href === 'string' || href instanceof URL ? String(href) : href

  const handleMouseEnter = (event: MouseEvent<HTMLAnchorElement>) => {
    onMouseEnter?.(event)
    if (prefetch && typeof to === 'string') prefetchRoute(to)
  }

  return (
    <RouterLink
      replace={replace}
      to={to}
      onMouseEnter={handleMouseEnter}
      {...(rest as Omit<RouterLinkProps, 'to'>)}
    />
  )
}

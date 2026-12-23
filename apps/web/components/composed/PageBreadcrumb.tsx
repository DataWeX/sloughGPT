'use client'

import { usePathname } from '@/vite/next-compat/navigation'
import Link from '@/vite/next-compat/link'

import { cn } from '@sloughgpt/strui'

interface PageBreadcrumbProps {
  /** Override the auto-generated segments. */
  segments?: { label: string; href?: string }[]
  className?: string
}

/**
 * Auto-generates a breadcrumb trail from the current route path.
 * Each path segment becomes a breadcrumb item linking to its parent.
 */
export function PageBreadcrumb({ segments, className }: PageBreadcrumbProps) {
  const pathname = usePathname()

  const crumbs = segments ?? pathname
    .split('/')
    .filter(Boolean)
    .map((seg, i, arr) => ({
      label: seg.charAt(0).toUpperCase() + seg.slice(1).replace(/-/g, ' '),
      href: i < arr.length - 1 ? '/' + arr.slice(0, i + 1).join('/') : undefined,
    }))

  if (crumbs.length <= 1) return null

  return (
    <nav aria-label="Breadcrumb" className={cn('text-xs text-muted-foreground', className)}>
      <ol className="flex flex-wrap items-center gap-x-1.5 gap-y-1">
        {crumbs.map((crumb, i) => (
          <li key={i} className="flex min-w-0 items-center gap-1.5">
            {i > 0 && (
              <span className="select-none text-border" aria-hidden>/</span>
            )}
            {crumb.href ? (
              <Link href={crumb.href} className="truncate sl-hover-primary underline-offset-2 hover:underline">
                {crumb.label}
              </Link>
            ) : (
              <span className="min-w-0 truncate font-medium text-foreground">{crumb.label}</span>
            )}
          </li>
        ))}
      </ol>
    </nav>
  )
}

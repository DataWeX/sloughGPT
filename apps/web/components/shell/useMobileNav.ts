import { useEffect, useState } from 'react'

import { usePathname } from '@/vite/next-compat/navigation'

/**
 * Mobile drawer open state for the app instance: closes on navigation and
 * when the viewport crosses to desktop (≥1024px, where the drawer markup
 * is display:none and a stale open state would resurrect on resize down).
 */
export function useMobileNav() {
  const pathname = usePathname()
  const [open, setOpen] = useState(false)

  useEffect(() => {
    setOpen(false)
  }, [pathname])

  useEffect(() => {
    const mq = window.matchMedia('(min-width: 1024px)')
    const closeIfDesktop = () => {
      if (mq.matches) setOpen(false)
    }
    closeIfDesktop()
    mq.addEventListener('change', closeIfDesktop)
    return () => mq.removeEventListener('change', closeIfDesktop)
  }, [])

  return {
    open,
    toggle: () => setOpen((v) => !v),
    close: () => setOpen(false),
  }
}

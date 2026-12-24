import { useEffect, useRef } from 'react'
import { useLocation } from 'react-router-dom'

/**
 * Route-changed navigation effects: scroll to top (or the hash target) and
 * move focus to the page region so keyboard/screen-reader users land on the
 * new view, not the control they pressed to navigate.
 *
 * Skipped on the first run so a direct load / restore keeps the browser's
 * scroll position. Hash navigation targets the element instead of the top.
 */
export function RouteNavigationEffects() {
  const { pathname, hash } = useLocation()
  const isFirstRun = useRef(true)

  useEffect(() => {
    if (isFirstRun.current) {
      isFirstRun.current = false
      return
    }

    if (hash) {
      const id = decodeURIComponent(hash.slice(1))
      const target = id ? document.getElementById(id) : null
      if (target) {
        target.scrollIntoView?.({ block: 'start' })
        target.focus({ preventScroll: true })
        return
      }
    }

    window.scrollTo({ top: 0, left: 0 })
    // #main-content is the shell's skip-link target and always rendered.
    document.getElementById('main-content')?.focus({ preventScroll: true })
  }, [pathname, hash])

  return null
}
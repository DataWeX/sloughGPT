import { useEffect, useRef } from 'react'

/**
 * Bridge a window CustomEvent to a toggle callback — the shell's panel
 * toggles (shortcuts dialog, nav sidebar, conv sidebar, what's-new, output
 * panel) all arrive this way, dispatched from hooks/menus elsewhere.
 * The callback rides a ref so the subscription is established once per
 * event name regardless of callback identity churn across renders.
 */
export function useWindowToggle(eventName: string, onToggle: () => void) {
  const ref = useRef(onToggle)
  ref.current = onToggle
  useEffect(() => {
    const handler = () => ref.current()
    window.addEventListener(eventName, handler)
    return () => window.removeEventListener(eventName, handler)
  }, [eventName])
}

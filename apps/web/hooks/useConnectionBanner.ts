import { useEffect, useRef } from 'react'

import { notify, useBannerStore } from '@/lib/notify'
import { useAppStore } from '@/lib/store'
import { probeBackendAndRevalidate } from '@/lib/backend-retry'

/** Hold-off before a non-connected status raises the global drop banner —
 *  one failed poll is a blip, not an outage the user should be told about.
 *  Default only: the live value is the `bannerGraceMs` setting (see below). */
export const OFFLINE_BANNER_GRACE_MS = 5_000

/** How long the green "Backend reconnected" confirmation stays up before it
 *  retires itself — long enough to read, short enough to be gone.
 *  Default only: the live value is the `bannerHoldMs` setting (0 = no
 *  confirmation). */
export const RECOVERY_BANNER_HOLD_MS = 4_000

/**
 * Backend health lives on ONE banner surface (GlobalBanner + useBannerStore).
 * Lifecycle mirrors the CONNECTION, not the request:
 *   offline/error → grace → red "unreachable" (held as long as the drop)
 *   connected     → green "reconnected" confirmation → auto-dismiss
 * The ref records that a drop was actually shown, so (a) booting online
 * never flashes a green banner, and (b) recovery only confirms what the
 * user saw. Same key 'backend-connection' throughout — red and green
 * replace each other in the single slot instead of stacking two rows.
 * Timings are settings-backed flags (bannerGraceMs / bannerHoldMs in
 * lib/store): read via getState() when each timer arms, so editing a flag
 * applies to the NEXT lifecycle event without re-running this effect and
 * re-arming an in-flight grace/hold. Local settings — readable offline,
 * which is exactly when this banner is up.
 */
export function useConnectionBanner(apiStatus: string) {
  const connectionDropRef = useRef(false)
  useEffect(() => {
    const down = apiStatus === 'offline' || apiStatus === 'error'
    if (down) {
      const { bannerGraceMs } = useAppStore.getState().settings
      let id: string | null = null
      const raise = () => {
        id = notify.banner({
          key: 'backend-connection',
          tone: 'destructive',
          title: 'Backend unreachable',
          message: 'The connection dropped — retrying automatically.',
          action: {
            label: 'Retry',
            onAction: () => {
              // GlobalBanner retires the row on action-click, and a FAILED
              // probe changes no status — so without this the user's Retry
              // would silently swallow the outage notice while the backend
              // is still down. Re-raise unless another producer took the
              // slot meanwhile (never displace an unrelated banner).
              void probeBackendAndRevalidate().then((ok) => {
                if (
                  !ok &&
                  !useBannerStore.getState().banners.some((b) => b.key !== 'backend-connection')
                ) {
                  raise()
                }
              })
            },
          },
        })
        connectionDropRef.current = true
      }
      const timer = setTimeout(raise, bannerGraceMs ?? OFFLINE_BANNER_GRACE_MS)
      return () => {
        clearTimeout(timer)
        // A superseded id is a no-op (single-slot store) — another producer's
        // banner is left alone. `id` tracks the latest raise, so a re-raised
        // banner is retired here too when the status moves on.
        if (id) notify.dismissBanner(id)
      }
    }

    // Recovery confirmation: only after a drop the user actually saw, and only
    // once the connection is genuinely back — 'connecting'/'reloading' keep
    // waiting for 'connected' before confirming.
    if (apiStatus !== 'connected' || !connectionDropRef.current) return
    // Never displace an unrelated banner that took the slot meanwhile.
    const current = useBannerStore.getState().banners[0]
    if (current && current.key !== 'backend-connection') {
      connectionDropRef.current = false
      return
    }
    const { bannerHoldMs } = useAppStore.getState().settings
    // 0 disables the recovery confirmation — the drop ref clears silently.
    if ((bannerHoldMs ?? RECOVERY_BANNER_HOLD_MS) <= 0) {
      connectionDropRef.current = false
      return
    }
    const greenId = notify.banner({
      key: 'backend-connection',
      tone: 'success',
      title: 'Backend reconnected',
      message: 'The connection is stable again.',
    })
    // The drop ref clears only when the hold actually completes, so a
    // StrictMode remount (cleanup clears the timer, ref still set) re-raises
    // the banner and re-arms the hold instead of leaving it stuck on screen.
    const timer = setTimeout(() => {
      notify.dismissBanner(greenId)
      connectionDropRef.current = false
    }, bannerHoldMs ?? RECOVERY_BANNER_HOLD_MS)
    return () => {
      clearTimeout(timer)
      // Retire the green banner on re-run/unmount; the drop ref stays set so a
      // StrictMode second pass re-shows it (single slot replaces, never stacks).
      notify.dismissBanner(greenId)
    }
  }, [apiStatus])
}

# apps/web

Vite SPA. Entry: `vite-entry.tsx`; routes discovered from `app/**/page.tsx` via `vite/routes.ts`. Next.js was removed — Next-style imports must go through `vite/next-compat/` shims (see `scripts/codemod-next-imports.mjs`).

## Loading state is an explicit boolean (2026-10-28)

Loading/streaming UI (dots, spinners, skeletons, cursors) is gated by an explicit boolean — `isStreaming` / `isLoading` / `status === 'loading'` — never inferred from content emptiness. An empty `content` means "nothing to show", not "still loading": a persisted empty message or one cleared by an error must render nothing, not a loading placeholder (`MessageContent.tsx`). Content emptiness (`!content.trim()`) is reserved for validation (send/save disabled) and empty-state display.

## Performance patterns (startup / first paint / lists)

- **Non-critical work never competes with first paint.** Route-module preloads and similar warm-up start at browser idle (`requestIdleCallback`, bounded by a timeout; macrotask fallback), with bounded concurrency, per-item timeouts, dedupe by path, and cancellation on unmount (`StartupOverlay.tsx` `preloadFeatureModules`).
- **Constrained connections skip warm-up.** Save-Data or slow-2g/2g → preloads are `skipped`, never fired anyway. Lazy routes still load on navigation.
- **Memoize on primitives.** Rows are `memo` components taking primitive props (status string, duration number), and derivations (`useMemo`) key on their source object — a health push or one row transition must not re-render/re-sort the whole list. Static decoration (skeletons) is a memoized subtree with zero props.
- **Skeleton geometry comes from the real layout's tokens** (e.g. `var(--sidebar-width)`, `var(--app-mobile-header-h)` from `globals.css`, the same vars `AppLayout` uses) — never hand-copied widths/heights, so boot swaps in with no layout shift.
- **Check the build output.** Production chunk sizes are the regression signal for startup work; a new large preload chunk is a budget decision, not a freebie (see root `AGENTS.md` Web performance rule).

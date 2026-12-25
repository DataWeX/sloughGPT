/** Generic route loading skeleton — used when a route has no loading.tsx. */
export function PageFallback() {
  return (
    <div
      className="flex min-h-[40vh] flex-col items-center justify-center gap-3 p-6"
      role="status"
      aria-busy="true"
    >
      <div className="w-full max-w-md space-y-2" aria-hidden>
        <div className="h-4 w-2/3 animate-pulse rounded bg-muted motion-reduce:animate-none" />
        <div className="h-4 w-full animate-pulse rounded bg-muted motion-reduce:animate-none" />
        <div className="h-4 w-1/2 animate-pulse rounded bg-muted motion-reduce:animate-none" />
      </div>
      <span className="text-sm text-muted-foreground">Loading…</span>
    </div>
  )
}
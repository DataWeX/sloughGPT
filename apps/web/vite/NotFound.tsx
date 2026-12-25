import { Link } from 'react-router-dom'

/** 404 body — mirrors app/not-found.tsx (Next 404): h1 + Home/Chat links,
 * asserted by not-found-page.cy.ts in both stacks. */
export function NotFound() {
  return (
    <div className="flex min-h-[50vh] flex-col items-center justify-center gap-4 p-8 text-center">
      <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-primary/10">
        <span className="text-2xl font-bold text-primary">?</span>
      </div>
      <h1 className="text-xl font-semibold">Page not found</h1>
      <p className="text-sm text-muted-foreground text-center max-w-sm">
        The page you&apos;re looking for doesn&apos;t exist or has been moved.
      </p>
      <div className="flex gap-2 mt-2">
        <Link
          to="/"
          className="inline-flex items-center justify-center rounded-md border border-input bg-background px-3 h-8 text-xs font-medium hover:bg-accent hover:text-accent-foreground transition-colors"
        >
          Home
        </Link>
        <Link
          to="/chat"
          className="inline-flex items-center justify-center rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 transition-colors"
        >
          Chat
        </Link>
      </div>
    </div>
  )
}
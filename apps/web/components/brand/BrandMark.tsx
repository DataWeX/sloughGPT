import { cn } from '@/lib/utils'

export const BRAND_NAME = 'sloughGPT'
export const BRAND_FULL_NAME = 'sloughGPT'
export const BRAND_TAGLINE = 'Your personal AI — trained on your own data.'

export function BrandMark({ className, letter = 'S' }: { className?: string; letter?: string }) {
  return (
    <div
      aria-hidden
      data-testid="brand-mark"
      className={cn(
        'flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-primary to-primary/60 font-mono text-[11px] font-bold leading-none tracking-tight text-primary-foreground shadow-sm',
        className,
      )}
    >
      {letter}
    </div>
  )
}

export function BrandLockup({ className }: { className?: string }) {
  return (
    <div data-testid="brand-lockup" className={cn('flex items-center gap-3', className)}>
      <BrandMark className="h-9 w-9 rounded-xl text-sm" />
      <div className="min-w-0">
        <div className="text-sm font-semibold text-foreground">{BRAND_NAME}</div>
        <div className="text-xs text-muted-foreground">{BRAND_TAGLINE}</div>
      </div>
    </div>
  )
}

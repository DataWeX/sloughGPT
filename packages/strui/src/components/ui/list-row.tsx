'use client'

import { type ReactNode } from 'react'
import { cn } from '../../lib/cn'
import { Row } from './row'

export interface ListRowSlotProps {
  children: ReactNode
  className?: string
}

export function ListRowIcon({ children, className }: ListRowSlotProps) {
  return <span className={cn('text-muted-foreground shrink-0', className)}>{children}</span>
}

export function ListRowLabel({ children, className }: ListRowSlotProps) {
  return <span className={cn('text-sm font-semibold truncate', className)}>{children}</span>
}

export function ListRowValue({ children, className }: ListRowSlotProps) {
  return <span className={cn('text-sm text-muted-foreground', className)}>{children}</span>
}

export function ListRowAction({ children, className }: ListRowSlotProps) {
  return <div className={cn('shrink-0', className)}>{children}</div>
}

export interface ListRowProps {
  label?: string
  value?: string | ReactNode
  action?: ReactNode
  icon?: ReactNode
  onClick?: () => void
  children?: ReactNode
  className?: string
}

export function ListRow({ label, value, action, icon, onClick, children, className }: ListRowProps) {
  const Tag = onClick ? 'button' : 'div'
  return (
    <Tag
      type={onClick ? 'button' : undefined}
      onClick={onClick}
      className={cn(
        'flex w-full items-center justify-between py-2 px-3 text-left',
        'transition-colors duration-150',
        onClick && 'cursor-pointer hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40',
        !onClick && 'hover:bg-muted/30',
        className,
      )}
    >
      {children ?? (
        <>
          <Row gap="sm" className="min-w-0">
            {icon && <ListRowIcon>{icon}</ListRowIcon>}
            {label && <ListRowLabel>{label}</ListRowLabel>}
          </Row>
          <Row gap="sm" className="shrink-0 ml-3">
            {value && <ListRowValue>{value}</ListRowValue>}
            {action && <ListRowAction>{action}</ListRowAction>}
          </Row>
        </>
      )}
    </Tag>
  )
}

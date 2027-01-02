import { Card, CardHeader, CardTitle, CardDescription, CardContent, Badge } from '@sloughgpt/strui'

export interface PersonalityConflict {
  type: string
  severity: string
  message: string
  fields: string[]
}

export interface PersonalityConflictWarningsProps {
  conflicts: PersonalityConflict[]
}

export function PersonalityConflictWarnings({ conflicts }: PersonalityConflictWarningsProps) {
  if (conflicts.length === 0) return null

  return (
    <Card className="border-warning/50">
      <CardHeader>
        <CardTitle className="text-warning-text dark:text-warning-text">Personality Conflicts</CardTitle>
        <CardDescription>These settings may work against each other</CardDescription>
      </CardHeader>
      <CardContent className="space-y-2">
        {conflicts.map((c, i) => (
          <div key={i} className="flex items-start gap-2 text-sm p-2 rounded-md bg-warning/5">
            <Badge
              variant={c.severity === 'medium' ? 'destructive' : 'outline'}
              className="text-xs mt-0.5"
            >
              {c.severity}
            </Badge>
            <div>
              <div>{c.message}</div>
              <div className="text-xs text-muted-foreground">{c.fields.join(' + ')}</div>
            </div>
          </div>
        ))}
      </CardContent>
    </Card>
  )
}

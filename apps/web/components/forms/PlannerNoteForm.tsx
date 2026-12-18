/**
 * Example: Form projection for planner.notes.create capability.
 *
 * This is a page-level component that uses the CapabilityForm with the
 * generated contract descriptor. No form schema written — it comes from
 * ToolSpec via gen_ts_contracts.py.
 */

'use client'

import { CapabilityForm } from '@/lib/forms'
import { SectionHeader } from '@sloughgpt/strui/components/composed/section-header'
import { Card, CardContent, CardHeader, CardTitle } from '@sloughgpt/strui/components/ui/card'

// This will be available after running: python scripts/gen_ts_contracts.py
// import { CONTRACTS } from '@/lib/protocol/contracts.gen'
// const NOTES_CREATE = CONTRACTS['planner.notes.create']

/**
 * Once contracts are regenerated, the form is just:
 *
 * export function PlannerNoteForm() {
 *   return (
 *     <Card className="w-full max-w-2xl">
 *       <CardHeader>
 *         <CardTitle>Create Journal Note</CardTitle>
 *       </CardHeader>
 *       <CardContent>
 *         <CapabilityForm
 *           descriptor={NOTES_CREATE}
 *           onSuccess={(data) => { console.log('Note created:', data); /* navigate or refresh */ }}
 *           onError={(error) => { console.error('Failed:', error); /* toast */ }}
 *         />
 *       </CardContent>
 *     </Card>
 *   )
 * }
 */

// For now, a placeholder showing the structure
export function PlannerNoteForm() {
  return (
    <Card className="w-full max-w-2xl">
      <CardHeader>
        <CardTitle>Create Journal Note</CardTitle>
      </CardHeader>
      <CardContent>
        <p className="text-muted-foreground text-sm mb-4">
          Run <code>python scripts/gen_ts_contracts.py</code> to generate contracts,
          then uncomment the import and CapabilityForm usage above.
        </p>

        <SectionHeader title="What this form will have" description="Derived from ToolSpec parameters" />

        <div className="space-y-2 text-sm">
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">title (required, string)</code>
            <span className="text-muted-foreground">Note title</span>
          </div>
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">body (string)</code>
            <span className="text-muted-foreground">Note body (Markdown)</span>
          </div>
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">status (string)</code>
            <span className="text-muted-foreground">Note status (default open)</span>
          </div>
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">tags (array)</code>
            <span className="text-muted-foreground">Tags</span>
          </div>
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">sprint (string)</code>
            <span className="text-muted-foreground">Sprint label</span>
          </div>
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">gh (string)</code>
            <span className="text-muted-foreground">GitHub issue/PR reference</span>
          </div>
          <div className="flex gap-2">
            <code className="px-2 py-1 bg-muted rounded">assignee (string)</code>
            <span className="text-muted-foreground">Assignee session or person</span>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
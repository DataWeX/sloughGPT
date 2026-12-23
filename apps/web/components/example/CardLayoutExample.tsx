'use client'

import {
  PageSection,
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  CardFooter,
  Button,
  StatCard,
  KpiGrid,
} from '@sloughgpt/strui'

export default function CardLayoutExample() {
  return (
    <PageSection
      title="Overview"
      description="Key metrics"
      action={<Button variant="ghost">View all</Button>}
    >
      <KpiGrid>
        <StatCard label="Active jobs" value={42} trend="up" />
        <StatCard label="Failures" value={3} trend="down" variant="destructive" />
        <StatCard label="Success rate" value="98%" />
      </KpiGrid>
    </PageSection>

    <PageSection title="Recent runs" action={<Button>View all</Button>}>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        <Card>
          <CardHeader className="flex items-center justify-between">
            <CardTitle>Training run #104</CardTitle>
            <span className="text-xs font-medium">running</span>
          </CardHeader>
          <CardContent>
            <p className="text-sm">soul-qt_1794741283</p>
          </CardContent>
          <CardFooter>
            <Button size="sm" variant="outline">Stop</Button>
            <Button size="sm">Open logs</Button>
          </CardFooter>
        </Card>

        <Card>
          <CardHeader className="flex items-center justify-between">
            <CardTitle>Eval run #099</CardTitle>
            <span className="text-xs font-medium">done</span>
          </CardHeader>
          <CardContent>
            <p className="text-sm">soul-qt_1794741283</p>
          </CardContent>
          <CardFooter>
            <Button size="sm" variant="outline">Compare</Button>
            <Button size="sm">View results</Button>
          </CardFooter>
        </Card>
      </div>
    </PageSection>
  )
}

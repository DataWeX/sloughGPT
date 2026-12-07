'use client'
import { notify } from '@/lib/notify'

export const dynamic = 'force-dynamic'

import { useState, useEffect, useCallback } from 'react'
import { PageContainer } from '@/components/PageContainer'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Button,
  Input,
  Badge,
  Skeleton,
} from '@sloughgpt/strui'
import { apiGet, apiPost } from '@/lib/http-client'
import { addGlobalError } from '@/lib/error-store'
import { MolePluginPanel } from '@/components/mole/MolePluginPanel'
import { CompanionPluginPanel } from '@/components/companion/CompanionPluginPanel'

interface CloudJob {
  job_id: string
  provider: string
  status: string
  progress: number
  error?: string
}

interface PluginInfo {
  name: string
  version: string
  description: string
  author: string
  enabled: boolean
}

export default function PluginsCloudPage() {
  const [activeTab, setActiveTab] = useState<'cloud' | 'plugins'>('cloud')
  const [cloudJobs, setCloudJobs] = useState<CloudJob[]>([])
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [provider, setProvider] = useState('local')
  const [datasetId, setDatasetId] = useState('')

  const loadData = useCallback(async () => {
    setLoading(true)
    try {
      const [jobsResp, pluginsResp] = await Promise.all([
        apiGet<{ jobs: CloudJob[] }>('/cloud-training/jobs').catch(() => ({ jobs: [] })),
        apiGet<{ plugins: PluginInfo[] }>('/plugins').catch(() => ({ plugins: [] })),
      ])
      setCloudJobs(jobsResp.jobs || [])
      setPlugins(pluginsResp.plugins || [])
    } catch (err) {
      addGlobalError(err, 'PluginsCloud')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadData()
  }, [loadData])

  const startJob = async () => {
    if (!datasetId) {
      notify.toast('Dataset required', { type: 'error' })
      return
    }
    setSubmitting(true)
    try {
      await apiPost('/cloud-training/submit', { provider, dataset_id: datasetId })
      notify.toast('Job submitted', { type: 'success' })
      setDatasetId('')
      loadData()
    } catch (err) {
      notify.toast('Failed to submit', { type: 'error' })
    } finally {
      setSubmitting(false)
    }
  }

  const togglePlugin = async (plugin: PluginInfo) => {
    const action = plugin.enabled ? 'disable' : 'enable'
    try {
      await apiPost(`/plugins/${plugin.name}/${action}`)
      notify.toast(`Plugin ${action}d`, { type: 'success' })
      loadData()
    } catch {
      notify.toast(`Failed to ${action} plugin`, { type: 'error' })
    }
  }

  const reloadPlugins = async () => {
    try {
      await apiPost('/plugins/reload')
      notify.toast('Plugins reloaded', { type: 'success' })
      loadData()
    } catch {
      notify.toast('Failed to reload plugins', { type: 'error' })
    }
  }

  const molePlugin = plugins.find((p) => p.name === 'MolePlugin') ?? null

  return (
    <PageContainer title="Plugins & Cloud Training">
      <div className="border-b border-border/40 mb-6">
        <div className="flex gap-0">
          {(['cloud', 'plugins'] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setActiveTab(tab)}
              className={`relative px-4 py-2.5 text-xs font-medium transition-colors ${
                activeTab === tab ? 'text-primary' : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              {tab === 'cloud' ? 'Cloud Training' : 'Plugins'}
              {activeTab === tab && (
                <span className="absolute bottom-0 left-0 right-0 h-0.5 bg-primary rounded-full" />
              )}
            </button>
          ))}
        </div>
      </div>

      {activeTab === 'cloud' && (
        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Submit Training Job</CardTitle>
              <CardDescription>Train a model on cloud infrastructure</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-sm font-medium">Provider</label>
                  <select
                    value={provider}
                    onChange={(e) => setProvider(e.target.value)}
                    className="w-full border border-border rounded-md px-3 py-2 text-sm bg-background"
                  >
                    <option value="local">Local</option>
                    <option value="aws">AWS SageMaker</option>
                    <option value="gcp">GCP Vertex AI</option>
                  </select>
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium">Dataset ID</label>
                  <Input
                    value={datasetId}
                    onChange={(e) => setDatasetId(e.target.value)}
                    placeholder="e.g. my-dataset"
                  />
                </div>
              </div>
              <Button onClick={startJob} disabled={submitting || !datasetId}>
                {submitting ? 'Submitting...' : 'Submit Job'}
              </Button>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">Training Jobs</CardTitle>
            </CardHeader>
            <CardContent>
              {loading ? (
                <Skeleton className="h-20 w-full" />
              ) : cloudJobs.length === 0 ? (
                <p className="text-sm text-muted-foreground">No training jobs yet.</p>
              ) : (
                <div className="space-y-2">
                  {cloudJobs.map((job) => (
                    <div
                      key={job.job_id}
                      className="flex items-center justify-between p-2 border border-border/40 rounded"
                    >
                      <div>
                        <span className="font-mono text-xs">{job.job_id}</span>
                        <span className="ml-2 text-xs text-muted-foreground">{job.provider}</span>
                      </div>
                      <Badge
                        variant={
                          job.status === 'completed'
                            ? 'default'
                            : job.status === 'failed'
                              ? 'destructive'
                              : 'secondary'
                        }
                      >
                        {job.status}
                      </Badge>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {activeTab === 'plugins' && (
        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Installed Plugins</CardTitle>
              <CardDescription>Manage loaded plugins</CardDescription>
            </CardHeader>
            <CardContent>
              <Button variant="outline" size="sm" className="mb-3" onClick={reloadPlugins}>
                Reload Plugins
              </Button>
              {loading ? (
                <Skeleton className="h-20 w-full" />
              ) : plugins.length === 0 ? (
                <p className="text-sm text-muted-foreground">
                  No plugins installed. Add plugins to the repo plugins/ directory, then hit reload.
                </p>
              ) : (
                <div className="space-y-2">
                  {plugins.map((plugin) => (
                    <div
                      key={plugin.name}
                      className="flex items-center justify-between p-2 border border-border/40 rounded"
                    >
                      <div>
                        <span className="font-medium text-sm">{plugin.name}</span>
                        <span className="ml-2 text-xs text-muted-foreground">
                          v{plugin.version}
                        </span>
                        <span className="ml-2 text-xs text-muted-foreground">
                          by {plugin.author}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <Badge variant={plugin.enabled ? 'default' : 'secondary'}>
                          {plugin.enabled ? 'Enabled' : 'Disabled'}
                        </Badge>
                        <Button variant="outline" size="sm" onClick={() => togglePlugin(plugin)}>
                          {plugin.enabled ? 'Disable' : 'Enable'}
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          {!loading && molePlugin && (
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Mole — Site Checks</CardTitle>
                <CardDescription>
                  Read-only checks across the API, streams and journeys
                </CardDescription>
              </CardHeader>
              <CardContent>
                <MolePluginPanel plugin={molePlugin} />
              </CardContent>
            </Card>
          )}

          {!loading && (
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Companion — Avatar</CardTitle>
                <CardDescription>
                  Built-in companion avatar — personality comes from Personalities, then chat with
                  it in /chat
                </CardDescription>
              </CardHeader>
              <CardContent>
                <CompanionPluginPanel />
              </CardContent>
            </Card>
          )}
        </div>
      )}
    </PageContainer>
  )
}

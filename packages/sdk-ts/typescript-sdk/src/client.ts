export interface ChatMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

export interface GenerateRequest {
  prompt: string;
  max_new_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  personality?: string;
  model?: string;
}

export interface ChatRequest {
  messages: ChatMessage[];
  model?: string;
  temperature?: number;
  max_new_tokens?: number;
  top_p?: number;
  top_k?: number;
}

export interface GenerationResult {
  text: string;
  model: string;
  personality?: string;
  inference_time_ms?: number;
}

export interface ChatResult {
  message: ChatMessage;
  model: string;
  inference_time_ms?: number;
  tokens_generated?: number;
}

export interface HealthStatus {
  status: 'healthy' | 'unhealthy';
  model_loaded: boolean;
  model_type: string;
}

export interface SystemInfo {
  name: string;
  version: string;
  model: { type: string; loaded: boolean };
}

export interface ModelInfo {
  model_id: string;
  name: string;
  description?: string;
  model_type?: string;
}

export interface MetricsData {
  requests_today: number;
  tokens_today: number;
  cache_hit_rate: number;
}

export interface TrainingJob {
  id: string
  name?: string
  model?: string
  dataset?: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  epochs?: number
  current_epoch?: number
  global_step?: number
  loss?: number
  train_loss?: number
  eval_loss?: number
  data_path?: string
  output_checkpoint_stem?: string
  data_source?: string
  checkpoint?: string
  error?: string
}

export interface TrainingStartPayload {
  name: string
  model: string
  dataset?: string
  manifest_uri?: string
  dataset_ref?: { dataset_id: string; version: string; manifest_uri: string }
  epochs?: number
  batch_size?: number
  learning_rate?: number
  n_embed?: number
  n_layer?: number
  n_head?: number
  block_size?: number
  max_steps?: number
  log_interval?: number
  eval_interval?: number
}

export interface Experiment {
  experiment_id: string;
  name: string;
  description?: string;
  metrics?: Record<string, number>;
}

export interface SoulProfile {
  name: string;
  description: string;
  traits?: Record<string, number>;
}

export interface KnowledgeItem {
  id: string;
  content: string;
  topic?: string;
  source?: string;
  importance?: number;
}

export interface KnowledgSearchResult {
  id: string;
  content: string;
  relevance: number;
}

export interface TokenizerStats {
  vocab_size: number;
  num_tokens: number;
  num_merges?: number;
}

export interface SystemMetrics {
  cpu_percent: number;
  memory_percent: number;
  disk_percent: number;
  uptime_seconds: number;
  gpu_available: boolean;
  gpu_percent?: number;
}

export interface WorkflowStatus {
  status: string;
  active: boolean;
  feedback_count: number;
  last_aggregation?: string;
}

export interface FeedbackRecord {
  session_id: string;
  message_id: string;
  score: number;
  tags?: string[];
}

export type LogLevel = 'debug' | 'info' | 'warn' | 'error';

export interface SloughGPTConfig {
  baseUrl?: string;
  apiKey?: string;
  timeout?: number;
  headers?: Record<string, string>;
  onLog?: (level: LogLevel, message: string) => void;
}

export class SloughGPTError extends Error {
  constructor(
    message: string,
    public statusCode?: number,
    public response?: unknown
  ) {
    super(message);
    this.name = 'SloughGPTError';
  }
}

export class SloughGPTClient {
  private baseUrl: string;
  private timeout: number;
  private headers: Record<string, string>;
  private onLog?: (level: LogLevel, message: string) => void;

  constructor(config: SloughGPTConfig = {}) {
    this.baseUrl = (config.baseUrl || 'http://localhost:8000').replace(/\/$/, '');
    this.timeout = config.timeout || 30000;
    this.headers = {
      'Content-Type': 'application/json',
      ...(config.apiKey ? { 'X-API-Key': config.apiKey } : {}),
      ...config.headers,
    };
    this.onLog = config.onLog;
  }

  private log(level: LogLevel, message: string) {
    if (this.onLog) {
      this.onLog(level, message);
    }
  }

  private async request<T>(
    method: string,
    endpoint: string,
    body?: unknown
  ): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`;
    this.log('debug', `${method} ${url}`);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), this.timeout);

    try {
      const response = await fetch(url, {
        method,
        headers: this.headers,
        body: body ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        throw new SloughGPTError(
          `HTTP ${response.status}: ${response.statusText}`,
          response.status
        );
      }

      return await response.json();
    } catch (error: unknown) {
      clearTimeout(timeoutId);
      if ((error as { name?: string }).name === 'AbortError') {
        throw new SloughGPTError('Request timeout', 408);
      }
      throw error;
    }
  }

  private unwrap(data: unknown): unknown {
    if (
      typeof data === 'object' &&
      data !== null &&
      (data as Record<string, unknown>).status === 'success' &&
      'data' in (data as Record<string, unknown>)
    ) {
      return (data as Record<string, unknown>).data;
    }
    return data;
  }

  // ============ Health & Info ============

  async health(): Promise<HealthStatus> {
    const data = await this.request<unknown>('GET', '/health');
    return this.unwrap(data) as HealthStatus;
  }

  async liveness(): Promise<{ status: string }> {
    const data = await this.request<unknown>('GET', '/health/live');
    return this.unwrap(data) as { status: string };
  }

  async readiness(): Promise<{ status: string; model_loaded: boolean }> {
    const data = await this.request<unknown>('GET', '/health/ready');
    return this.unwrap(data) as { status: string; model_loaded: boolean };
  }

  async detailedHealth(): Promise<Record<string, unknown>> {
    const data = await this.request<unknown>('GET', '/health/detailed');
    return this.unwrap(data) as Record<string, unknown>;
  }

  async healthSummary(): Promise<Record<string, unknown>> {
    const data = await this.request<unknown>('GET', '/health/summary');
    return this.unwrap(data) as Record<string, unknown>;
  }

  async *healthStream(): AsyncGenerator<Record<string, unknown>, void, unknown> {
    const url = `${this.baseUrl}/health/stream`;
    this.log('info', 'Streaming health events');

    const response = await fetch(url, {
      method: 'GET',
      headers: this.headers,
    });

    if (!response.ok) {
      throw new SloughGPTError(`HTTP ${response.status}`, response.status);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new SloughGPTError('No response body');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data:')) {
          const payload = line.slice(5).trim();
          if (payload && payload !== '[DONE]') {
            let envelope: Record<string, unknown>;
            try {
              envelope = JSON.parse(payload);
            } catch {
              continue;
            }
            if (envelope && typeof envelope === 'object') {
              yield envelope as Record<string, unknown>;
            }
          }
        }
      }
    }
  }

  async info(): Promise<SystemInfo> {
    const data = await this.request<unknown>('GET', '/info');
    const raw = (this.unwrap(data) as Record<string, unknown>) ?? {};
    const model = (raw.model as Record<string, unknown>) ?? {};
    return {
      version: (raw.api_version as string) ?? (raw.version as string),
      model: {
        type: model.type as string,
        loaded: model.loaded as boolean,
      },
    } as SystemInfo;
  }

  // ============ Inference & Generation ============

  async generate(request: GenerateRequest): Promise<GenerationResult> {
    this.log('info', `Generating: "${request.prompt.slice(0, 50)}..."`);
    return this.request<GenerationResult>('POST', '/inference/generate', {
      prompt: request.prompt,
      max_new_tokens: request.max_new_tokens || 100,
      temperature: request.temperature || 0.8,
      top_k: request.top_k || 50,
      top_p: request.top_p || 0.9,
      personality: request.personality,
      model: request.model,
    });
  }

  async *generateStream(
    request: GenerateRequest
  ): AsyncGenerator<string, void, unknown> {
    const url = `${this.baseUrl}/inference/generate/stream`;
    this.log('info', `Streaming: "${request.prompt.slice(0, 50)}..."`);

    const response = await fetch(url, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify({
        prompt: request.prompt,
        max_new_tokens: request.max_new_tokens || 100,
        temperature: request.temperature || 0.8,
        personality: request.personality,
        model: request.model,
      }),
    });

    if (!response.ok) {
      throw new SloughGPTError(`HTTP ${response.status}`, response.status);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new SloughGPTError('No response body');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data:')) {
          const payload = line.slice(5).trim();
          if (payload && payload !== '[DONE]') {
            let envelope: {
              stream?: string;
              status?: string;
              data?: { token?: string; error?: string };
              message?: string;
            };
            try {
              envelope = JSON.parse(payload);
            } catch {
              continue;
            }
            if (envelope.status === 'error') {
              throw new SloughGPTError(
                envelope.data?.error || envelope.message || 'Stream error',
                500,
              );
            }
            if (envelope.data?.token) {
              yield envelope.data.token;
            }
          }
        }
      }
    }
  }

  async chat(request: ChatRequest): Promise<ChatResult> {
    this.log('info', `Chat: ${request.messages.length} messages`);
    const raw = await this.request<{
      message?: string;
      text?: string;
      model?: string;
      tokens_generated?: number;
      error?: string;
    }>('POST', '/chat', {
      messages: request.messages,
      model: request.model,
      temperature: request.temperature ?? 0.8,
      max_new_tokens: request.max_new_tokens ?? 100,
      top_p: request.top_p ?? 0.9,
      top_k: request.top_k ?? 50,
    });

    const content = raw.message ?? raw.text ?? '';
    if (raw.error && !content) {
      throw new SloughGPTError(raw.error, 400);
    }

    return {
      message: { role: 'assistant', content },
      model: raw.model ?? 'unknown',
      tokens_generated: raw.tokens_generated,
    };
  }

  async *chatStream(
    request: ChatRequest
  ): AsyncGenerator<string, void, unknown> {
    const url = `${this.baseUrl}/chat`;
    this.log('info', `Chat stream: ${request.messages.length} messages`);

    const response = await fetch(url, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify({
        messages: request.messages,
        model: request.model,
        temperature: request.temperature ?? 0.8,
        max_new_tokens: request.max_new_tokens ?? 100,
        top_p: request.top_p ?? 0.9,
        top_k: request.top_k ?? 50,
      }),
    });

    if (!response.ok) {
      throw new SloughGPTError(`HTTP ${response.status}`, response.status);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new SloughGPTError('No response body');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        const trimmed = line.trimEnd();
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const envelope = JSON.parse(payload) as {
            stream?: string;
            phase?: string;
            status?: string;
            data?: { token?: string; error?: string };
            error?: string;
            message?: string;
          };
          if (envelope.status === 'error') {
            throw new SloughGPTError(envelope.data?.error || envelope.message || 'Stream error', 500);
          }
          if (envelope.status === 'complete') {
            return;
          }
          if (envelope.data?.token) {
            yield envelope.data.token;
          }
        } catch (e) {
          if (e instanceof SloughGPTError) {
            throw e;
          }
        }
      }
    }
  }

  // ============ Models ============

  async listModels(): Promise<ModelInfo[]> {
    const data = await this.request<unknown>('GET', '/models');
    const unwrapped = this.unwrap(data);
    if (Array.isArray(unwrapped)) {
      return unwrapped as ModelInfo[];
    }
    const obj = (unwrapped ?? data) as Record<string, unknown>;
    return (obj.models as ModelInfo[]) ?? [];
  }

  async loadModel(modelId: string): Promise<{ status: string }> {
    return this.request('POST', '/models/load', { model_id: modelId });
  }

  async unloadModel(): Promise<{ status: string }> {
    return this.request('POST', '/models/unload');
  }

  async getCurrentModel(): Promise<Record<string, unknown>> {
    return this.request('GET', '/models/current');
  }

  async listHuggingFaceModels(query?: string, limit?: number): Promise<Record<string, unknown>[]> {
    const params = new URLSearchParams();
    if (query) params.set('q', query);
    if (limit) params.set('limit', String(limit));
    const qs = params.toString();
    return this.request<Record<string, unknown>[]>('GET', `/models/hf${qs ? '?' + qs : ''}`);
  }

  // ============ Sessions ============

  async createSession(): Promise<Record<string, unknown>> {
    return this.request('POST', '/chat/sessions');
  }

  async listSessions(): Promise<Record<string, unknown>[]> {
    return this.request<Record<string, unknown>[]>('GET', '/chat/sessions');
  }

  async getSession(sessionId: string): Promise<Record<string, unknown>> {
    return this.request('GET', `/chat/sessions/${sessionId}`);
  }

  async deleteSession(sessionId: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/chat/sessions/${sessionId}`);
  }

  async saveSessionContext(sessionId: string, context: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.request('POST', `/session/${sessionId}/context`, context);
  }

  async getSessionMessages(sessionId: string): Promise<Record<string, unknown>[]> {
    return this.request<Record<string, unknown>[]>('GET', `/session/${sessionId}/messages`);
  }

  async *regenerateStream(sessionId: string): AsyncGenerator<string, void, unknown> {
    const url = `${this.baseUrl}/chat/${sessionId}/regenerate`;
    const response = await fetch(url, { method: 'POST', headers: this.headers });
    if (!response.ok) throw new SloughGPTError(`HTTP ${response.status}`, response.status);

    const reader = response.body?.getReader();
    if (!reader) throw new SloughGPTError('No response body');
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        const trimmed = line.trimEnd();
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const envelope = JSON.parse(payload) as { data?: { token?: string }; status?: string };
          if (envelope.status === 'complete') return;
          if (envelope.data?.token) yield envelope.data.token;
        } catch { /* skip */ }
      }
    }
  }

  // ============ Souls ============

  async listSouls(): Promise<SoulProfile[]> {
    const data = await this.request<unknown>('GET', '/souls');
    const unwrapped = this.unwrap(data);
    if (Array.isArray(unwrapped)) {
      return unwrapped as SoulProfile[];
    }
    const obj = (unwrapped ?? data) as Record<string, unknown>;
    return (obj.souls as SoulProfile[]) ?? [];
  }

  async getCurrentSoul(): Promise<SoulProfile> {
    return this.request<SoulProfile>('GET', '/souls/current');
  }

  async switchSoul(name: string, checkpointName?: string): Promise<Record<string, unknown>> {
    const body: Record<string, unknown> = { name };
    if (checkpointName) body.checkpoint_name = checkpointName;
    return this.request('POST', '/souls/switch', body);
  }

  // ============ Knowledge ============

  async listKnowledge(): Promise<KnowledgeItem[]> {
    return this.request<KnowledgeItem[]>('GET', '/knowledge');
  }

  async addKnowledge(content: string, topic?: string): Promise<KnowledgeItem> {
    return this.request<KnowledgeItem>('POST', '/knowledge', { content, topic });
  }

  async deleteKnowledge(itemId: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/knowledge/${itemId}`);
  }

  async searchKnowledge(query: string): Promise<KnowledgSearchResult[]> {
    return this.request<KnowledgSearchResult[]>('GET', `/knowledge/search?q=${encodeURIComponent(query)}`);
  }

  async getKnowledgeStats(): Promise<Record<string, unknown>> {
    return this.request('GET', '/knowledge/stats');
  }

  async getKnowledgeTopics(): Promise<string[]> {
    return this.request<string[]>('GET', '/knowledge/topics');
  }

  async ingestKnowledgeUrl(url: string): Promise<Record<string, unknown>> {
    return this.request('POST', '/knowledge/ingest-url', { url });
  }

  // ============ Tokenizer ============

  async getTokenizerStats(): Promise<TokenizerStats> {
    return this.request<TokenizerStats>('GET', '/tokenizer/stats');
  }

  async tokenize(text: string): Promise<{ tokens: number[]; token_count: number }> {
    return this.request('POST', '/tokenizer/tokenize', { text });
  }

  async trainTokenizer(text: string, vocabSize?: number): Promise<Record<string, unknown>> {
    return this.request('POST', '/tokenizer/train', { text, vocab_size: vocabSize });
  }

  // ============ System ============

  async getSystemMetrics(): Promise<SystemMetrics> {
    return this.request<SystemMetrics>('GET', '/system/metrics');
  }

  async getSystemInfo(): Promise<Record<string, unknown>> {
    return this.request('GET', '/system/info');
  }

  async getSystemDisk(): Promise<Record<string, unknown>> {
    return this.request('GET', '/system/disk');
  }

  // ============ Companion / Personality ============

  async getPersonalities(): Promise<Array<{ name: string; description: string }>> {
    return this.request('GET', '/personalities');
  }

  async setPersonality(personality: string): Promise<{ status: string }> {
    return this.request('POST', '/companion/personality', { personality });
  }

  async getCompanionPrompt(): Promise<{ prompt: string }> {
    return this.request('GET', '/companion/prompt');
  }

  async listCompanionPresets(): Promise<Record<string, unknown>[]> {
    return this.request<Record<string, unknown>[]>('GET', '/companion/presets');
  }

  // ============ Training ============

  async startTraining(input: TrainingStartPayload): Promise<TrainingJob> {
    return this.request<TrainingJob>('POST', '/training/start', input);
  }

  async getTrainingStatus(jobId: string): Promise<TrainingJob> {
    return this.request<TrainingJob>('GET', `/training/jobs/${jobId}`);
  }

  async listTrainingJobs(): Promise<TrainingJob[]> {
    return this.request<TrainingJob[]>('GET', '/training/jobs');
  }

  async deleteTrainingJob(jobId: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/training/jobs/${jobId}`);
  }

  async stopTraining(): Promise<Record<string, unknown>> {
    return this.request('POST', '/training/control/stop');
  }

  async pauseTraining(): Promise<Record<string, unknown>> {
    return this.request('POST', '/training/control/pause');
  }

  async resumeTraining(): Promise<Record<string, unknown>> {
    return this.request('POST', '/training/control/resume');
  }

  async getTrainingRecoveryStats(): Promise<Record<string, unknown>> {
    return this.request('GET', '/recovery/stats');
  }

  async abandonRecovery(jobId: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/recovery/abandon/${jobId}`);
  }

  // ============ Auto-Train ============

  async startAutoTrain(config: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.request('POST', '/training/start', config);
  }

  async stopAutoTrain(): Promise<Record<string, unknown>> {
    return this.request('POST', '/training/stop');
  }

  async getAutoTrainStatus(): Promise<Record<string, unknown>> {
    return this.request('GET', '/training/status');
  }

  async listAutoTrainCheckpoints(): Promise<Record<string, unknown>[]> {
    return this.request<Record<string, unknown>[]>('GET', '/training/checkpoints');
  }

  async deleteAutoTrainCheckpoint(name: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/training/checkpoints/${name}`);
  }

  async loadAutoTrainCheckpoint(name: string): Promise<Record<string, unknown>> {
    return this.request('POST', `/training/checkpoints/${name}/load`);
  }

  // ============ Feedback ============

  async recordFeedback(feedback: FeedbackRecord): Promise<Record<string, unknown>> {
    return this.request('POST', '/feedback/workflow-record', feedback);
  }

  async getFeedbackStats(): Promise<Record<string, unknown>> {
    return this.request('GET', '/feedback/stats/summary');
  }

  // ============ Workflow ============

  async getWorkflowStatus(): Promise<WorkflowStatus> {
    return this.request<WorkflowStatus>('GET', '/workflow/status');
  }

  // ============ Metrics ============

  async metrics(): Promise<MetricsData> {
    const data = await this.request<unknown>('GET', '/metrics');
    return this.unwrap(data) as MetricsData;
  }

  // ============ Experiments ============

  async createExperiment(
    name: string,
    description?: string
  ): Promise<Experiment> {
    return this.request<Experiment>('POST', '/experiments', { name, description });
  }

  async listExperiments(): Promise<Experiment[]> {
    return this.request<Experiment[]>('GET', '/experiments');
  }

  async getExperiment(experimentId: string): Promise<Experiment> {
    return this.request<Experiment>('GET', `/experiments/${experimentId}`);
  }

  async logMetric(
    experimentId: string,
    metric: string,
    value: number,
    step?: number
  ): Promise<void> {
    await this.request('POST', `/experiments/${experimentId}/log_metric`, {
      metric,
      value,
      step,
    });
  }

  // ============ Datasets ============

  async listDatasets(): Promise<Record<string, unknown>[]> {
    return this.request('GET', '/datasets');
  }

  async getDataset(datasetId: string): Promise<Record<string, unknown>> {
    return this.request('GET', `/datasets/${datasetId}`);
  }

  async getDatasetStats(datasetId: string): Promise<Record<string, unknown>> {
    return this.request('GET', `/datasets/${datasetId}/stats`);
  }

  async importDatasetLocal(path: string, name?: string): Promise<Record<string, unknown>> {
    return this.request('POST', '/datasets/import/local', { path, name });
  }

  async importDatasetGitHub(repo: string, name?: string): Promise<Record<string, unknown>> {
    return this.request('POST', '/datasets/import/github', { repo, name });
  }

  async importDatasetUrl(url: string, name?: string): Promise<Record<string, unknown>> {
    return this.request('POST', '/datasets/import/url', { url, name });
  }

  // ============ Rate Limit ============

  async rateLimitStatus(): Promise<Record<string, unknown>> {
    return this.request('GET', '/rate-limit/status');
  }

  // ============ Security ============

  async getAuditLog(): Promise<Record<string, unknown>[]> {
    const data = await this.request<Record<string, unknown>>('GET', '/security/audit');
    const unwrapped = this.unwrap(data);
    if (Array.isArray(unwrapped)) {
      return unwrapped as Record<string, unknown>[];
    }
    const obj = (unwrapped ?? data) as Record<string, unknown>;
    return (obj.logs as Record<string, unknown>[]) ?? (obj as unknown as Record<string, unknown>[]);
  }

  // ============ Model Registry ============

  async listRegistryModels(): Promise<Record<string, unknown>[]> {
    const data = await this.request<Record<string, unknown>>('GET', '/registry/models');
    const unwrapped = this.unwrap(data);
    if (Array.isArray(unwrapped)) {
      return unwrapped as Record<string, unknown>[];
    }
    const obj = (unwrapped ?? data) as Record<string, unknown>;
    return (obj.models as Record<string, unknown>[]) ?? (obj as unknown as Record<string, unknown>[]);
  }

  async getRegistryModel(modelId: string): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', `/registry/models/${modelId}`);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async getRegistryBest(): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', '/registry/best');
    return this.unwrap(data) as Record<string, unknown>;
  }

  async getRegistryStats(): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', '/registry/stats');
    return this.unwrap(data) as Record<string, unknown>;
  }

  // ============ Auto-train ============

  async getAutoTrainSettingsStatus(): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', '/settings/training/auto-train/status');
    return this.unwrap(data) as Record<string, unknown>;
  }

  async updateAutoTrainSettingsConfig(params: { threshold?: number; interval_s?: number }): Promise<Record<string, unknown>> {
    const qs = new URLSearchParams();
    if (params.threshold !== undefined) qs.set('threshold', String(params.threshold));
    if (params.interval_s !== undefined) qs.set('interval_s', String(params.interval_s));
    const q = qs.toString();
    const data = await this.request<Record<string, unknown>>('PATCH', `/settings/training/auto-train/config${q ? `?${q}` : ''}`);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async getTrainingAnalytics(): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', '/settings/training/analytics');
    return this.unwrap(data) as Record<string, unknown>;
  }

  // ============ Docstore ============

  async listDocstoreDocs(collection: string): Promise<unknown[]> {
    const data = await this.request<Record<string, unknown>>('GET', `/docstore/${collection}`);
    return (data.data ?? data) as unknown[];
  }

  async getDocstoreDoc(collection: string, docId: string): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', `/docstore/${collection}/${docId}`);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async putDocstoreDoc(collection: string, docId: string, docData: Record<string, unknown>): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('PUT', `/docstore/${collection}/${docId}`, docData);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async patchDocstoreDoc(collection: string, docId: string, docData: Record<string, unknown>): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('PATCH', `/docstore/${collection}/${docId}`, docData);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async deleteDocstoreDoc(collection: string, docId: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/docstore/${collection}/${docId}`);
  }

  async clearDocstoreCollection(collection: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/docstore/${collection}`);
  }

  async bulkPutDocstore(collection: string, docs: Record<string, unknown>[]): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('POST', `/docstore/${collection}/bulk`, docs);
    return this.unwrap(data) as Record<string, unknown>;
  }

  // ============ Collections ============

  async listCollections(): Promise<unknown[]> {
    const data = await this.request<Record<string, unknown>>('GET', '/collections');
    return (data.data ?? data) as unknown[];
  }

  async getCollection(collectionId: string): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', `/collections/${collectionId}`);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async createCollection(name: string, options: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('POST', '/collections/create', { name, ...options });
    return this.unwrap(data) as Record<string, unknown>;
  }

  async deleteCollection(collectionId: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/collections/${collectionId}`);
  }

  async runCollection(collectionId: string, options: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('POST', '/collections/run', { pipeline_id: collectionId, ...options });
    return this.unwrap(data) as Record<string, unknown>;
  }

  async collectFromCollection(collectionId: string, options: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('POST', `/collections/${collectionId}/collect`, options);
    return this.unwrap(data) as Record<string, unknown>;
  }

  async getCollectionRecords(collectionId: string): Promise<unknown[]> {
    const data = await this.request<Record<string, unknown>>('GET', `/collections/${collectionId}/records`);
    return (data.data ?? data) as unknown[];
  }

  async getCollectionStats(): Promise<Record<string, unknown>> {
    const data = await this.request<Record<string, unknown>>('GET', '/collections/stats');
    return this.unwrap(data) as Record<string, unknown>;
  }

  // ============ Auth ============

  async getToken(apiKey: string): Promise<unknown> {
    return this.request('POST', '/auth/token', { api_key: apiKey });
  }

  async refreshToken(refreshToken: string): Promise<unknown> {
    return this.request('POST', '/auth/refresh', { refresh_token: refreshToken });
  }

  // ============ Benchmark ============

  async runBenchmark(config: {
    model?: string;
    num_samples?: number;
    dataset?: string;
  }): Promise<Record<string, unknown>> {
    return this.request('POST', '/benchmark/run', config);
  }

  async runPerplexityBenchmark(config: {
    model?: string;
    dataset?: string;
  }): Promise<Record<string, unknown>> {
    return this.request('POST', '/benchmark/perplexity', config);
  }

  async getBenchmarkMetrics(): Promise<Record<string, unknown>[]> {
    return this.request<Record<string, unknown>[]>('GET', '/benchmark/metrics');
  }

  async getBenchmarkStats(): Promise<Record<string, unknown>> {
    return this.request('GET', '/benchmark/stats');
  }

  // ============ Settings ============

  async getSettings(): Promise<Record<string, unknown>> {
    return this.request('GET', '/settings');
  }

  async getGenerationSettings(): Promise<Record<string, unknown>> {
    return this.request('GET', '/settings/generation');
  }

  async updateGenerationSettings(updates: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.request('PATCH', '/settings/generation', updates);
  }

  async getVoiceSettings(): Promise<Record<string, unknown>> {
    return this.request('GET', '/settings/voice');
  }

  async updateVoiceSettings(updates: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.request('PATCH', '/settings/voice', updates);
  }

  async resetSettings(): Promise<Record<string, unknown>> {
    return this.request('POST', '/settings/reset');
  }

  async getAdaptiveInsights(): Promise<Record<string, unknown>> {
    return this.request('GET', '/settings/adaptive/insights');
  }

  async exportTrainingHistory(format: string = 'json', limit: number = 0): Promise<Record<string, unknown>> {
    return this.request('GET', `/settings/training/history/export?format=${format}&limit=${limit}`);
  }

  async generateModelCard(name: string, params: Record<string, unknown> = {}): Promise<{ card: Record<string, unknown>; markdown: string }> {
    return this.request('POST', '/settings/model-card', { name, ...params });
  }

  async getDashboardSummary(): Promise<Record<string, unknown>> {
    return this.request('GET', '/dashboard/summary');
  }

  async compareTrainingRuns(runA: string, runB: string): Promise<Record<string, unknown>> {
    return this.request('GET', `/settings/training/compare?run_a=${runA}&run_b=${runB}`);
  }

  async getBatchTrainingStatus(): Promise<{ jobs: Array<Record<string, unknown>>; summary: { total: number; running: number; queued: number; completed: number; failed: number } }> {
    return this.request('GET', '/settings/training/batch-status');
  }

  async listTrainingPresets(): Promise<{ presets: Array<Record<string, unknown>> }> {
    return this.request('GET', '/settings/training/presets');
  }

  async getTrainingPreset(name: string): Promise<Record<string, unknown>> {
    return this.request('GET', `/settings/training/presets/${name}`);
  }

  async applyTrainingPreset(name: string): Promise<Record<string, unknown>> {
    return this.request('POST', `/settings/training/presets/${name}/apply`);
  }

  async getTrainingRun(runId: string): Promise<Record<string, unknown>> {
    return this.request('GET', `/settings/training/runs/${runId}`);
  }

  async deleteTrainingRun(runId: string): Promise<{ deleted: boolean; run_id: string }> {
    return this.request('DELETE', `/settings/training/runs/${runId}`);
  }

  async filterTrainingRuns(params: {
    model?: string;
    method?: string;
    converged?: boolean;
    min_quality?: number;
    limit?: number;
  } = {}): Promise<{ runs: Array<Record<string, unknown>>; count: number }> {
    const qs = new URLSearchParams();
    if (params.model) qs.set('model', params.model);
    if (params.method) qs.set('method', params.method);
    if (params.converged !== undefined) qs.set('converged', String(params.converged));
    if (params.min_quality !== undefined) qs.set('min_quality', String(params.min_quality));
    if (params.limit) qs.set('limit', String(params.limit));
    return this.request('GET', `/settings/training/runs?${qs.toString()}`);
  }

  async clearTrainingHistory(): Promise<{ cleared: boolean; removed_count: number }> {
    return this.request('POST', '/settings/training/history/clear');
  }

  async addRunTag(runId: string, tag: string): Promise<Record<string, unknown>> {
    return this.request('POST', `/settings/training/runs/${runId}/tags?tag=${encodeURIComponent(tag)}`);
  }

  async removeRunTag(runId: string, tag: string): Promise<Record<string, unknown>> {
    return this.request('DELETE', `/settings/training/runs/${runId}/tags/${encodeURIComponent(tag)}`);
  }

  async setRunNotes(runId: string, notes: string): Promise<Record<string, unknown>> {
    return this.request('PUT', `/settings/training/runs/${runId}/notes?notes=${encodeURIComponent(notes)}`);
  }

  async getAllTags(): Promise<{ tags: string[] }> {
    return this.request('GET', '/settings/training/tags');
  }

  async getRunsByTag(tag: string): Promise<{ runs: Array<Record<string, unknown>>; count: number; tag: string }> {
    return this.request('GET', `/settings/training/tags/${encodeURIComponent(tag)}`);
  }

  async exportTrainingRun(runId: string, format: string = 'json'): Promise<{ run_id: string; format: string; content: string }> {
    return this.request('GET', `/settings/training/runs/${runId}/export?format=${format}`);
  }

  async toggleBookmark(runId: string): Promise<Record<string, unknown>> {
    return this.request('POST', `/settings/training/runs/${runId}/bookmark`);
  }

  async getBookmarkedRuns(): Promise<{ runs: Array<Record<string, unknown>>; count: number }> {
    return this.request('GET', '/settings/training/bookmarks');
  }

  async duplicateTrainingRun(runId: string, newRunId: string = ''): Promise<Record<string, unknown>> {
    const params = newRunId ? `?new_run_id=${encodeURIComponent(newRunId)}` : '';
    return this.request('POST', `/settings/training/runs/${runId}/duplicate${params}`);
  }

  async bulkDeleteRuns(runIds: string[]): Promise<{ deleted_count: number; requested: number }> {
    const ids = runIds.join(',');
    return this.request('POST', `/settings/training/runs/bulk/delete?run_ids=${encodeURIComponent(ids)}`);
  }

  async bulkAddTag(runIds: string[], tag: string): Promise<{ updated_count: number; tag: string }> {
    const ids = runIds.join(',');
    return this.request('POST', `/settings/training/runs/bulk/tag?run_ids=${encodeURIComponent(ids)}&tag=${encodeURIComponent(tag)}`);
  }

  async bulkBookmark(runIds: string[], bookmarked: boolean = true): Promise<{ updated_count: number; bookmarked: boolean }> {
    const ids = runIds.join(',');
    return this.request('POST', `/settings/training/runs/bulk/bookmark?run_ids=${encodeURIComponent(ids)}&bookmarked=${bookmarked}`);
  }

  // ============ VQA ============

  async askQuestion(imageFile: File, question: string): Promise<{ answer: string; question: string; elapsed_ms: number }> {
    const fd = new FormData();
    fd.append('file', imageFile);
    fd.append('question', question);
    return this.request('POST', '/multimodal/ask', fd);
  }

  async detectObjects(imageFile: File): Promise<{ objects: Array<{ label: string; bbox: number[]; confidence: number }> }> {
    const fd = new FormData();
    fd.append('file', imageFile);
    return this.request('POST', '/multimodal/detect', fd);
  }

  async analyzePdf(pdfFile: File, question?: string): Promise<{ analysis: string; filename: string }> {
    const fd = new FormData();
    fd.append('file', pdfFile);
    fd.append('question', question || 'Analyze this document.');
    return this.request('POST', '/multimodal/pdf/upload', fd);
  }

  async processVideo(videoFile: File, numFrames: number = 16): Promise<{ caption: string; num_frames: number }> {
    const fd = new FormData();
    fd.append('file', videoFile);
    fd.append('num_frames', String(numFrames));
    return this.request('POST', '/multimodal/process-video', fd);
  }

  async synthesizeSpeech(text: string): Promise<{ audio: string; text: string; duration_sec: number }> {
    const fd = new FormData();
    fd.append('text', text);
    return this.request('POST', '/multimodal/synthesize-speech', fd);
  }

  // ============ Convenience Methods ============

  async quickGenerate(prompt: string): Promise<string> {
    const result = await this.generate({ prompt });
    return result.text;
  }

  async quickChat(message: string): Promise<string> {
    const result = await this.chat({
      messages: [{ role: 'user', content: message }],
    });
    return result.message.content;
  }

  // ============ Security ============

  async getSecurityKeys(): Promise<any[]> {
    const response = await this.request<any>('GET', '/security/keys');
    return Array.isArray(response) ? response : response.keys || response;
  }

  async createSecurityKey(name: string, scopes?: string[], expiresInDays?: number): Promise<any> {
    const body: any = { name };
    if (scopes) body.scopes = scopes;
    if (expiresInDays !== undefined) body.expires_in_days = expiresInDays;
    return this.request('POST', '/security/keys', body);
  }

  async getSecurityKey(keyId: string): Promise<any> {
    return this.request('GET', `/security/keys/${keyId}`);
  }

  async deleteSecurityKey(keyId: string): Promise<any> {
    return this.request('DELETE', `/security/keys/${keyId}`);
  }

  async rotateSecurityKey(keyId: string): Promise<any> {
    return this.request('POST', `/security/keys/${keyId}/rotate`);
  }

  async validateSecurityKey(key: string): Promise<any> {
    return this.request('POST', '/security/keys/validate', { key });
  }

  // ============ Tenants ============

  async listTenants(): Promise<any[]> {
    const response = await this.request<any>('GET', '/tenants');
    return Array.isArray(response) ? response : response.tenants || response;
  }

  async getTenant(tenantId: string): Promise<any> {
    return this.request('GET', `/tenants/${tenantId}`);
  }

  async createTenant(name: string, options?: Record<string, any>): Promise<any> {
    return this.request('POST', '/tenants', { name, ...options });
  }

  async updateTenant(tenantId: string, options: Record<string, any>): Promise<any> {
    return this.request('PUT', `/tenants/${tenantId}`, options);
  }

  async deleteTenant(tenantId: string): Promise<any> {
    return this.request('DELETE', `/tenants/${tenantId}`);
  }

  async getTenantStats(tenantId: string): Promise<any> {
    return this.request('GET', `/tenants/${tenantId}/stats`);
  }

  // ============ Profiles ============

  async listProfiles(): Promise<any[]> {
    const response = await this.request<any>('GET', '/profiles');
    return Array.isArray(response) ? response : response.profiles || response;
  }

  async getProfile(profileId: string): Promise<any> {
    return this.request('GET', `/profiles/${profileId}`);
  }

  async applyProfile(profileId: string): Promise<any> {
    return this.request('POST', '/profiles/apply', { profile_id: profileId });
  }

  async getActiveProfile(): Promise<any> {
    return this.request('GET', '/profiles/active');
  }

  async recommendProfile(): Promise<any> {
    return this.request('GET', '/profiles/recommend');
  }

  // ============ Workspaces ============

  async listWorkspaces(): Promise<any[]> {
    const response = await this.request<any>('GET', '/workspaces');
    return Array.isArray(response) ? response : response.workspaces || response;
  }

  async getWorkspace(workspaceId: string): Promise<any> {
    return this.request('GET', `/workspaces/${workspaceId}`);
  }

  async createWorkspace(name: string, options?: Record<string, any>): Promise<any> {
    return this.request('POST', '/workspaces', { name, ...options });
  }

  async addWorkspaceMember(workspaceId: string, userId: string, role: string = 'member'): Promise<any> {
    return this.request('POST', `/workspaces/${workspaceId}/members`, { user_id: userId, role });
  }

  async openwebuiDatasets(): Promise<any[]> {
    const response = await this.request<any>('GET', '/openwebui/datasets');
    return response.datasets;
  }

  async openwebuiCheckpoints(): Promise<any[]> {
    const response = await this.request<any>('GET', '/openwebui/checkpoints');
    return response.checkpoints;
  }

  async openwebuiStartTraining(datasetId: string, method: string = 'finetune'): Promise<any> {
    return this.request('POST', '/openwebui/training/start', { dataset_id: datasetId, method });
  }

  async openwebuiStopTraining(): Promise<any> {
    return this.request('POST', '/openwebui/training/stop');
  }

  async openwebuiTrainingStatus(): Promise<any> {
    return this.request('GET', '/openwebui/training/status');
  }

  // ============ Cloud Training ============

  async cloudTrainingJobs(limit: number = 10): Promise<any[]> {
    const response = await this.request<any>('GET', `/cloud-training/jobs?limit=${limit}`);
    return response.jobs;
  }

  async cloudTrainingSubmit(provider: string = 'local', datasetId: string = ''): Promise<any> {
    return this.request('POST', '/cloud-training/submit', { provider, dataset_id: datasetId });
  }

  async cloudTrainingStatus(jobId: string): Promise<any> {
    return this.request('GET', `/cloud-training/${jobId}/status`);
  }

  async cloudTrainingCancel(jobId: string): Promise<any> {
    return this.request('POST', `/cloud-training/${jobId}/cancel`);
  }

  // ============ Plugins ============

  async pluginsList(): Promise<any[]> {
    const response = await this.request<any>('GET', '/plugins');
    return response.plugins;
  }

  async pluginsEnable(pluginName: string): Promise<any> {
    return this.request('POST', `/plugins/${pluginName}/enable`);
  }

  async pluginsDisable(pluginName: string): Promise<any> {
    return this.request('POST', `/plugins/${pluginName}/disable`);
  }

  async pluginsReload(): Promise<any> {
    return this.request('POST', '/plugins/reload');
  }
}

export default SloughGPTClient;

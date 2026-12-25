//! slough-gateway — transport-only edge for the Python core.
//!
//! CCGT Gateway domain: expose + optimize, never understand. This process
//! speaks plain HTTP on loopback — TLS belongs to the deployment layer
//! (the rustls dependency here is the outbound reqwest feature only) —
//! caps request bodies, enforces edge timeouts,
//! relays response bytes untouched (streaming-safe: no buffering, no JSON
//! parsing, no SSE re-chunking), and serves static files. Auth, rate limits,
//! CORS semantics, and error envelopes are owned by Python — see
//! docs/PRODUCT_ENGINEERING.md ("Client / core separation").

use axum::{
    body::{to_bytes, Body},
    extract::{FromRequestParts, Request, State, ws::{Message, WebSocket, WebSocketUpgrade}},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use futures::sink::SinkExt;
use futures::StreamExt;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto;
use reqwest::Client;
use serde::Serialize;
use tokio_tungstenite::connect_async;
use std::{
    convert::Infallible,
    future::Future,
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::RwLock;
use tower::{service_fn as tower_service_fn, Service};
use tower_http::{
    cors::{AllowOrigin, Any, CorsLayer},
    services::ServeDir,
    trace::TraceLayer,
};
use tracing::info;
use uuid::Uuid;

mod compression;
mod filters;

use filters::PathPolicy;

// ── Edge policy (transport only — no model knowledge) ──────────────────────

/// Inbound body cap. Oversize → 413 before Python ever wakes.
const MAX_BODY_BYTES: usize = 1024 * 1024;
/// Streaming relays (SSE) have no total timeout here — Python owns generation
/// timeouts. The reqwest client timeout below remains as a backstop.
const CLIENT_TIMEOUT: Duration = Duration::from_secs(120);

/// Allowed browser origins: any loopback origin, on any port.
///
/// Mirrors `_CORS_LOCAL_ORIGIN_REGEX` in apps/api/server/main.py
/// (`^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$`). The gateway sits in
/// front of the API, so `allow_origin(Any)` here defeated that allowlist no
/// matter how tight it got — the edge was serving any origin that asked.
///
/// The port is deliberately not pinned: vite.config.ts sets
/// `strictPort: false`, so the dev server silently moves 5173 → 5174/5175
/// under contention and a fixed list loses the frontend the moment the port
/// shifts.
fn is_loopback_origin(origin: &HeaderValue) -> bool {
    let Ok(origin) = origin.to_str() else {
        return false;
    };
    let Some(rest) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    // rsplit, not split: bare IPv6 ("[::1]") contains colons that are not a
    // port separator, and only a trailing all-digits tail counts as one.
    let host = match rest.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => host,
        _ => rest,
    };
    matches!(host, "localhost" | "127.0.0.1" | "[::1]")
}

/// Route class — determines per-route timeout, body cap, concurrency limit,
/// and streaming behavior. Classification is by path prefix; the gateway never
/// inspects body content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RouteClass {
    /// Gateway-owned health endpoints — fast, no upstream relay.
    Health,
    /// SPA shell + static assets — served from Vite or dist-vite, no Python.
    Static,
    /// Chat / conversation endpoints (JSON request/response).
    Chat,
    /// LLM generation / streaming (SSE, WebSocket) — long-running, GPU-bound.
    Generation,
    /// Multimodal (image/audio upload, model download) — large bodies.
    Multimodal,
    /// Admin / docs / openapi — pass through to Python.
    Admin,
}

/// Per-route configuration derived from RouteClass.
#[derive(Clone, Copy, Debug)]
struct RouteConfig {
    /// Total edge timeout for buffered requests (0 = no edge timeout).
    timeout_secs: u64,
    /// Max inbound body bytes before 413.
    body_cap_bytes: usize,
    /// Max concurrent in-flight requests (0 = unlimited).
    concurrency_limit: usize,
    /// True when the route is SSE/WebSocket streaming — no edge timeout.
    streaming: bool,
    /// True when the route requires an Authorization/x-api-key header (401 if missing).
    auth_required: bool,
}

/// Rate limiter defaults.
impl RouteConfig {
    const DEFAULT_LIMIT: u64 = 100;   // requests per window
    const DEFAULT_WINDOW: u64 = 60;   // seconds
}

/// Classify a request path into a route class.
///
/// Classification is by path prefix; the gateway never inspects body content.
/// Order matters: first matching prefix wins. More specific patterns must come
/// before general ones (e.g. \`/auth/login\` before \`/auth/*\`).
///
/// Auth boundary: Health, Static, Admin, and Auth-exempt routes are public.
/// Chat, Generation, and Multimodal require \`Authorization\` or \`x-api-key\`.
fn route_class(path: &str) -> RouteClass {
    // Health — public, fast fail.
    if path == "/health" || path.starts_with("/health/") {
        return RouteClass::Health;
    }

    // Auth-exempt — login / token issuance / verification. No credentials needed.
    if path == "/auth/login"
        || path == "/auth/register"
        || path == "/auth/token"
        || path == "/auth/verify"
        || path == "/auth/refresh"
    {
        return RouteClass::Static; // public, no auth gate
    }

    // Generation / streaming — SSE endpoints and WebSocket. No edge timeout;
    // Python owns generation timeouts. Requires auth.
    if path == "/chat"
        || path.starts_with("/inference/generate/stream")
        || path == "/ws/generate"
        || path.starts_with("/ws/")
        || path.starts_with("/training/stream")
        || path.starts_with("/training/from-sessions-stream")
        || path == "/system/stream"
        || path == "/errors/stream"
        || path.starts_with("/knowledge/rag/query")
    {
        return RouteClass::Generation;
    }

    // Chat / conversation — JSON request/response. Requires auth.
    if path.starts_with("/chat")
        || path.starts_with("/v1")
        || path.starts_with("/inference")
        || path.starts_with("/session")
        || path.starts_with("/knowledge")
        || path.starts_with("/memory")
        || path.starts_with("/datasets")
        || path.starts_with("/models")
        || path.starts_with("/souls")
        || path.starts_with("/companion")
        || path.starts_with("/settings")
        || path.starts_with("/workspaces")
        || path.starts_with("/users")
        || path.starts_with("/config")
        || path.starts_with("/tokens")
        || path.starts_with("/security")
        || path.starts_with("/tools")
        || path.starts_with("/plugins")
        || path.starts_with("/agents")
        || path.starts_with("/agent-routines")
        || path.starts_with("/voice")
        || path.starts_with("/files")
        || path.starts_with("/images")
        || path.starts_with("/vector")
        || path.starts_with("/search")
        || path.starts_with("/feedback")
        || path.starts_with("/experiments")
        || path.starts_with("/benchmark")
        || path.starts_with("/contracts")
        || path.starts_with("/mobile")
        || path.starts_with("/meta-weights")
        || path.starts_with("/model-stack")
        || path.starts_with("/registry")
        || path.starts_with("/openwebui")
        || path.starts_with("/personality")
        || path.starts_with("/tenants")
        || path.starts_with("/test-results")
        || path.starts_with("/token-tree")
        || path.starts_with("/tokenizer")
        || path.starts_with("/user-adapters")
        || path.starts_with("/workflow")
        || path.starts_with("/recovery")
        || path.starts_with("/self-train")
        || path.starts_with("/lora-eval")
        || path.starts_with("/cloud-training")
    {
        return RouteClass::Chat;
    }

    // Multimodal — large uploads/downloads. Requires auth.
    // Note: Chat matches `/models*`/`/voice*`/`/files*`/`/images*` first for reads.
    // This block catches known large-upload paths that need the 50MB body cap.
    if path.starts_with("/models/load")
        || path.starts_with("/models/download")
        || path.starts_with("/models/quantize")
        || path.starts_with("/models/dequantize")
        || path.starts_with("/models/precision")
        || path.starts_with("/models/visual-model")
        || path.starts_with("/multimodal")
        || path.starts_with("/audio")
        || path.starts_with("/image")
        || path == "/voice/stt"
        || path.starts_with("/knowledge/ingest-file")
        || path.starts_with("/knowledge/rag/ingest")
        || path.contains("/import/")
    {
        return RouteClass::Multimodal;
    }

    // Admin / docs / openapi — public, pass-through to Python.
    if path.starts_with("/docs")
        || path.starts_with("/redoc")
        || path == "/openapi.json"
        || path.starts_with("/admin")
        || path.starts_with("/system")
        || path == "/status"
        || path == "/ready"
        || path == "/live"
    {
        return RouteClass::Admin;
    }

    // Static / SPA shell — everything else. Public, served by Vite or dist-vite.
    RouteClass::Static
}

/// Route-specific config table.
///
/// Timeout of 0 means "no edge timeout"
/// (Python owns the timeout — used for streaming).
const ROUTE_CONFIGS: [RouteConfig; 6] = [
    // Health — fast fail, public.
    RouteConfig {
        timeout_secs: 5,
        body_cap_bytes: 64 * 1024,
        concurrency_limit: 0,
        streaming: false,
        auth_required: false,
    },
    // Static — served by Vite/dist-vite, no Python, public.
    RouteConfig {
        timeout_secs: 10,
        body_cap_bytes: 1 * 1024 * 1024,
        concurrency_limit: 0,
        streaming: false,
        auth_required: false,
    },
    // Chat — JSON request/response, moderate bodies, requires auth.
    RouteConfig {
        timeout_secs: 60,
        body_cap_bytes: 4 * 1024 * 1024,
        concurrency_limit: 32,
        streaming: false,
        auth_required: true,
    },
    // Generation — LLM streaming, long-running, GPU-bound, requires auth.
    RouteConfig {
        timeout_secs: 0, // no edge timeout; Python owns it
        body_cap_bytes: 16 * 1024 * 1024,
        concurrency_limit: 8,
        streaming: true,
        auth_required: true,
    },
    // Multimodal — large uploads/downloads, requires auth.
    RouteConfig {
        timeout_secs: 120,
        body_cap_bytes: 50 * 1024 * 1024,
        concurrency_limit: 4,
        streaming: false,
        auth_required: true,
    },
    // Admin — pass-through, public (docs/openapi are informational).
    RouteConfig {
        timeout_secs: 30,
        body_cap_bytes: 1 * 1024 * 1024,
        concurrency_limit: 0,
        streaming: false,
        auth_required: false,
    },
];

fn route_config(rc: RouteClass) -> RouteConfig {
    match rc {
        RouteClass::Health => ROUTE_CONFIGS[0],
        RouteClass::Static => ROUTE_CONFIGS[1],
        RouteClass::Chat => ROUTE_CONFIGS[2],
        RouteClass::Generation => ROUTE_CONFIGS[3],
        RouteClass::Multimodal => ROUTE_CONFIGS[4],
        RouteClass::Admin => ROUTE_CONFIGS[5],
    }
}

/// Headers that are hop-by-hop and must never be forwarded upstream→client.
/// `upgrade` is NOT in this list — WebSocket upgrade requests need the
/// `upgrade` header forwarded so the target can perform the protocol switch.
const HOP_HEADERS: [&str; 7] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
];

// ── Config ──────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct GatewayConfig {
    python_core_url: String,
    dev_vite_url: Option<String>,
    static_dir: String,
    listen_addr: SocketAddr,
    policy: PathPolicy,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        let port = std::env::var("MAN_GATEWAY_PORT")
            .unwrap_or_else(|_| "8080".into())
            .parse()
            .unwrap_or(8080);
        Self {
            python_core_url: std::env::var("MAN_CORE_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8000".into()),
            dev_vite_url: std::env::var("MAN_DEV_VITE_URL").ok().filter(|s| !s.is_empty()),
            static_dir: std::env::var("MAN_STATIC_DIR")
                .unwrap_or_else(|_| default_static_dir().into()),
            listen_addr: SocketAddr::from(([0, 0, 0, 0], port)),
            policy: PathPolicy::from_env(),
        }
    }
}

/// Default document root when `MAN_STATIC_DIR` is unset: the Vite build is
/// canonical (`npm run build:vite` → `apps/web/dist-vite`); a Next asset dir
/// is only kept for checkouts that never built with Vite. An explicit
/// `MAN_STATIC_DIR` always wins.
fn default_static_dir() -> &'static str {
    if std::path::Path::new("apps/web/dist-vite").is_dir() {
        "apps/web/dist-vite"
    } else {
        "apps/web/.next/static"
    }
}

// ── Shared State ────────────────────────────────────────────────────────────

#[derive(Clone)]
struct AppState {
    config: GatewayConfig,
    http: Client,
    core_status: Arc<RwLock<CoreStatus>>,
    /// Per-route-class in-flight request counts for GPU overload protection.
    concurrency: Arc<ConcurrencyTracker>,
    /// Circuit breaker per upstream target — fast-fail when Python is down.
    circuit_breaker: Arc<CircuitBreaker>,
    /// Token-bucket rate limiter per client identifier.
    rate_limiter: Arc<RateLimiter>,
    /// Every way a request can enter the edge. One entry today (TCP); the
    /// seam exists so a relay/tunnel provider becomes a second entry, not a
    /// second request path. Reported in `/health/detailed`.
    ingresses: Vec<Arc<IngressMetrics>>,
}

/// Per-ingress state and counters. Atomics because the accept loop mutates
/// them from many tasks while health reads them without blocking.
struct IngressMetrics {
    name: &'static str,
    kind: &'static str,
    addr: Option<String>,
    listening: AtomicBool,
    active_streams: AtomicU64,
    total_streams: AtomicU64,
}

impl IngressMetrics {
    fn tcp(addr: SocketAddr) -> Self {
        Self {
            name: "tcp",
            kind: "tcp",
            addr: Some(addr.to_string()),
            listening: AtomicBool::new(false),
            active_streams: AtomicU64::new(0),
            total_streams: AtomicU64::new(0),
        }
    }

    fn mark_listening(&self) {
        self.listening.store(true, Ordering::SeqCst);
    }

    fn snapshot(&self) -> IngressStatus {
        IngressStatus {
            name: self.name.to_string(),
            kind: self.kind.to_string(),
            addr: self.addr.clone(),
            listening: self.listening.load(Ordering::SeqCst),
            active_streams: self.active_streams.load(Ordering::SeqCst),
            total_streams: self.total_streams.load(Ordering::SeqCst),
        }
    }
}

/// Counts a stream for exactly as long as it lives.
struct StreamGuard {
    metrics: Arc<IngressMetrics>,
}

impl StreamGuard {
    fn new(metrics: Arc<IngressMetrics>) -> Self {
        metrics.active_streams.fetch_add(1, Ordering::SeqCst);
        metrics.total_streams.fetch_add(1, Ordering::SeqCst);
        Self { metrics }
    }
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        self.metrics.active_streams.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Concurrency tracker — per-route-class in-flight request counts.
/// Used to reject requests with 503 when a route class is saturated,
/// protecting GPU-bound inference from overload.
#[derive(Default)]
struct ConcurrencyTracker {
    health: AtomicUsize,
    chat: AtomicUsize,
    generation: AtomicUsize,
    multimodal: AtomicUsize,
    admin: AtomicUsize,
}

impl ConcurrencyTracker {
    /// Try to acquire a slot for `rc`. Returns Err(limit) when over capacity.
    fn acquire(&self, rc: RouteClass) -> Result<(), usize> {
        let (count, limit) = match rc {
            RouteClass::Health => (
                self.health.fetch_add(1, Ordering::AcqRel),
                0, // unlimited
            ),
            RouteClass::Static => (
                0, // static served by Vite, not tracked
                0,
            ),
            RouteClass::Chat => (
                self.chat.fetch_add(1, Ordering::AcqRel),
                32,
            ),
            RouteClass::Generation => (
                self.generation.fetch_add(1, Ordering::AcqRel),
                8,
            ),
            RouteClass::Multimodal => (
                self.multimodal.fetch_add(1, Ordering::AcqRel),
                4,
            ),
            RouteClass::Admin => (
                self.admin.fetch_add(1, Ordering::AcqRel),
                0,
            ),
        };
        if limit > 0 && count >= limit {
            // Over capacity — release and reject.
            self.release(rc);
            return Err(limit);
        }
        Ok(())
    }

    fn release(&self, rc: RouteClass) {
        match rc {
            RouteClass::Health => {
                self.health.fetch_sub(1, Ordering::AcqRel);
            }
            RouteClass::Chat => {
                self.chat.fetch_sub(1, Ordering::AcqRel);
            }
            RouteClass::Generation => {
                self.generation.fetch_sub(1, Ordering::AcqRel);
            }
            RouteClass::Multimodal => {
                self.multimodal.fetch_sub(1, Ordering::AcqRel);
            }
            RouteClass::Admin => {
                self.admin.fetch_sub(1, Ordering::AcqRel);
            }
            RouteClass::Static => {}
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "health": self.health.load(Ordering::Acquire),
            "chat": self.chat.load(Ordering::Acquire),
            "generation": self.generation.load(Ordering::Acquire),
            "multimodal": self.multimodal.load(Ordering::Acquire),
            "admin": self.admin.load(Ordering::Acquire),
        })
    }
}

/// Circuit breaker per upstream target. Tracks consecutive failures;
/// after `max_failures` the circuit opens for `cooldown_secs`, during
/// which requests fail fast with 503 instead of relaying to a down
/// target.
#[derive(Default)]
struct CircuitBreaker {
    failures: AtomicUsize,
    state: AtomicU8, // 0=closed, 1=open, 2=half-open
    opened_at: AtomicU64, // Unix seconds when circuit opened
}

impl CircuitBreaker {
    const MAX_FAILURES: usize = 5;
    const COOLDOWN_SECS: u64 = 30;

    fn is_open(&self) -> bool {
        let state = self.state.load(Ordering::Acquire);
        if state == 1 {
            // Check if cooldown has expired → transition to half-open.
            let opened = self.opened_at.load(Ordering::Acquire);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            if now - opened >= Self::COOLDOWN_SECS {
                self.state.store(2, Ordering::Release); // half-open
                return false; // allow one trial request
            }
            return true;
        }
        false
    }

    fn record_success(&self) {
        self.failures.store(0, Ordering::Release);
        self.state.store(0, Ordering::Release);
    }

    fn record_failure(&self) {
        let f = self.failures.fetch_add(1, Ordering::AcqRel) + 1;
        if f >= Self::MAX_FAILURES {
            self.state.store(1, Ordering::Release);
            self.opened_at.store(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                Ordering::Release,
            );
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "failures": self.failures.load(Ordering::Acquire),
            "state": match self.state.load(Ordering::Acquire) {
                0 => "closed",
                1 => "open",
                _ => "half-open",
            },
        })
    }
}

/// Token-bucket rate limiter per client identifier.
///
/// Simple implementation: each client has a last-request timestamp and a
/// count of requests in the current window. If requests exceed `limit`
/// within `window_secs`, return 503. This is a basic guard against request
/// floods to expensive endpoints — production should use Redis-backed
/// distributed rate limiting.
#[derive(Default)]
struct RateLimiter {
    /// Per-client last request time (epoch seconds).
    clients: DashMap<String, u64>,
    /// Per-client request count in current window.
    counts: DashMap<String, u64>,
}

impl RateLimiter {
    /// Returns Err(remaining_secs) when rate limited.
    fn check(&self, client_id: &str, limit: u64, window_secs: u64) -> Result<(), u64> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let mut count = self.counts.get(client_id).map(|v| *v).unwrap_or(0);
        let last = self.clients.get(client_id).map(|v| *v).unwrap_or(now);

        // Reset window if expired.
        if now - last >= window_secs {
            count = 0;
        }

        if count >= limit {
            // Return seconds until window resets.
            let remaining = window_secs.saturating_sub(now - last);
            return Err(remaining);
        }

        self.clients.insert(client_id.to_string(), now);
        self.counts.insert(client_id.to_string(), count + 1);
        Ok(())
    }
}

use dashmap::DashMap;

#[derive(Clone, Default, Serialize)]
struct CoreStatus {
    healthy: bool,
    last_check: Option<chrono::DateTime<chrono::Utc>>,
    model_loaded: bool,
    model_name: String,
}

#[derive(Serialize)]
struct IngressStatus {
    name: String,
    kind: String,
    addr: Option<String>,
    listening: bool,
    active_streams: u64,
    total_streams: u64,
}

// ── Health models (gateway-owned) ───────────────────────────────────────────

#[derive(Serialize)]
struct HealthResponse {
    status: String,
    gateway: String,
    sidecar: CoreStatus,
    uptime_seconds: u64,
}

// ── Errors ──────────────────────────────────────────────────────────────────

struct GatewayError {
    status: StatusCode,
    message: String,
}

impl std::fmt::Display for GatewayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (status {})", self.message, self.status)
    }
}

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": self.message });
        (self.status, Json(body)).into_response()
    }
}

impl From<reqwest::Error> for GatewayError {
    fn from(e: reqwest::Error) -> Self {
        if e.is_timeout() {
            return GatewayError {
                status: StatusCode::GATEWAY_TIMEOUT,
                message: "Edge timeout waiting for target".into(),
            };
        }
        if e.is_connect() {
            return GatewayError {
                status: StatusCode::BAD_GATEWAY,
                message: "Target unreachable".into(),
            };
        }
        GatewayError {
            status: StatusCode::BAD_GATEWAY,
            message: "Target error".into(),
        }
    }
}

// ── Startup ─────────────────────────────────────────────────────────────────

static START_TIME: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "slough_gateway=info,tower_http=info".into()),
        )
        .init();

    let config = GatewayConfig::default();
    let _ = START_TIME.set(std::time::Instant::now());

    let http = Client::builder()
        .timeout(CLIENT_TIMEOUT)
        .tcp_keepalive(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .expect("Failed to create HTTP client");

    let tcp_ingress = Arc::new(IngressMetrics::tcp(config.listen_addr));
    let state = AppState {
        config: config.clone(),
        http,
        core_status: Arc::new(RwLock::new(CoreStatus::default())),
        concurrency: Arc::new(ConcurrencyTracker::default()),
        circuit_breaker: Arc::new(CircuitBreaker::default()),
        rate_limiter: Arc::new(RateLimiter::default()),
        ingresses: vec![tcp_ingress.clone()],
    };

    // Spawn sidecar health checker
    let health_state = state.clone();
    tokio::spawn(async move {
        loop {
            check_sidecar_health(&health_state).await;
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
    });

    let app = build_router(state)
        .layer(
            CorsLayer::new()
                // Loopback-only, mirroring the API's allowlist. This was
                // `Any`, which let any origin read responses from the edge
                // and silently defeated the stricter policy behind it.
                .allow_origin(AllowOrigin::predicate(|origin, _| {
                    is_loopback_origin(origin)
                }))
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .layer(TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind(config.listen_addr)
        .await
        .expect("Failed to bind");
    tcp_ingress.mark_listening();

    info!("🌐 Gateway listening on {}", config.listen_addr);
    info!("   → Python sidecar at {}", config.python_core_url);
    if config.policy.chat_only {
        info!("   → chat-only edge mode ON (MAN_GATEWAY_CHAT_ONLY)");
    }
    if !config.policy.deny_prefixes.is_empty() {
        info!("   → deny prefixes: {:?}", config.policy.deny_prefixes);
    }

    run_tcp_ingress(listener, app, tcp_ingress).await;
}

/// Assemble the edge: gateway-owned health routes first, then either a dev
/// proxy to the Vite dev server (SPA + assets on :5173) or the built static
/// document root, and a byte-relay to the sidecar for everything else.
/// Dev-mode fallback service: routes SPA reads to Vite, everything else to
/// Python with full infra (rate limit, circuit breaker, concurrency,
/// per-route timeout/body cap, auth passthrough).
#[derive(Clone)]
struct DevFallback {
    vite: Arc<String>,
    python: Arc<String>,
    client: Arc<Client>,
    state: Arc<AppState>,
}

impl Service<Request> for DevFallback {
    type Response = Response;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request) -> Self::Future {
        let vite = self.vite.as_str().to_string();
        let python = self.python.as_str().to_string();
        let client = (*self.client).clone();
        let state = self.state.clone();
        Box::pin(async move {
            let is_read = matches!(
                *req.method(),
                axum::http::Method::GET | axum::http::Method::HEAD
            );
            let path = req.uri().path().to_owned();
            let is_ws = is_websocket_upgrade(&req);
            // WebSocket upgrades always go to Python, never Vite.
            let to_vite = is_read
                && !is_ws
                && !is_api_doc_path(&path)
                && vite_owns_read(&req);

            let mut req = req;
            if to_vite && !req.headers().get(header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|accept| accept.contains("text/html"))
            {
                let _ = req.headers_mut().insert(
                    header::ACCEPT,
                    HeaderValue::from_static("text/html"),
                );
            }

            if is_ws {
                // WebSocket: full infra, proxy frames to Python.
                let rc = route_class(&path);
                let client_id = client_id(&req);
                let cfg = route_config(rc);
                if cfg.auth_required {
                    let has_auth = req.headers().get("authorization").is_some()
                        || req.headers().get("x-api-key").is_some();
                    if !has_auth {
                        return Ok::<_, std::convert::Infallible>(GatewayError {
                            status: StatusCode::UNAUTHORIZED,
                            message: "Authentication required — Authorization or x-api-key header missing".into(),
                        }.into_response());
                    }
                }
                let (mut parts, _body) = req.into_parts();
                Ok::<_, std::convert::Infallible>(match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
                    Ok(ws) => proxy_websocket(&state, &python, rc, &client_id, ws).await,
                    Err(_) => GatewayError {
                        status: StatusCode::BAD_REQUEST,
                        message: "WebSocket upgrade failed".into(),
                    }.into_response(),
                })
            } else if to_vite {
                // Vite-bound: simple proxy, no infra (dev server).
                Ok::<_, std::convert::Infallible>(match proxy_to_simple(&client, &vite, req).await {
                    Ok(resp) => resp,
                    Err(err) => err.into_response(),
                })
            } else {
                // Python-bound: full infra (rate limit, circuit breaker,
                // concurrency, per-route timeout/body cap, auth passthrough).
                let rc = route_class(&path);
                let client_id = client_id(&req);
                Ok::<_, std::convert::Infallible>(match proxy_to(&state, &client, &python, rc, &client_id, req).await {
                    Ok(resp) => resp,
                    Err(err) => err.into_response(),
                })
            }
        })
    }
}

fn build_router(state: AppState) -> Router {
    let mut app = Router::new()
        // Health & info (gateway-owned — the only endpoints understood here)
        .route("/health", get(health_check))
        .route("/health/detailed", get(detailed_health));

    if let Some(vite_url) = &state.config.dev_vite_url {
        // Dev mode: Vite owns the SPA shell + assets + HMR; Python owns all
        // API/data. Reads: SPA shell (text/html) + Vite-owned URLs → Vite;
        // API doc paths + other data → Python (direct, no Vite relay hop).
        // Writes → Python.
        let dev_fallback = DevFallback {
            vite: Arc::new(vite_url.clone()),
            python: Arc::new(state.config.python_core_url.clone()),
            client: Arc::new(state.http.clone()),
            state: Arc::new(state.clone()),
        };
        app = app.fallback_service(dev_fallback);
        return app
            .layer(filters::PathPolicyLayer::new(state.config.policy.clone()))
            .with_state(state);
    }

    // Prod/static mode: serve the SPA from dist-vite, relay data to Python.
    let static_root = state.config.static_dir.clone();
    let static_path = std::path::Path::new(&static_root);
    if static_path.join("index.html").is_file() {
        // Document root: the whole site is static files, so the shell paints
        // without any Node process and with no dependency on the sidecar.
        // A miss falls through to `serve_document`, which routes by request
        // *kind* (navigation vs data) — see `wants_document`.
        info!("serving site document root from {static_root} (SPA + API on one origin)");
        let spa = Router::new()
            .fallback(serve_document)
            .with_state(state.clone());
        // Method gate: tower-http's ServeDir answers 405 to anything that
        // isn't GET/HEAD *without consulting its fallback*, so every mutating
        // API call (POST/PUT/DELETE/PATCH) would die at the static layer.
        // Reads get the static treatment; writes bypass it and relay.
        use tower::Service as _;
        let serve_dir = ServeDir::new(&static_root).fallback(spa);
        let gate_state = state.clone();
        app = app.fallback_service(tower_service_fn(move |req: Request| {
            let mut serve_dir = serve_dir.clone();
            let st = gate_state.clone();
            async move {
                let is_read = matches!(
                    *req.method(),
                    axum::http::Method::GET | axum::http::Method::HEAD
                );
                let resp = if is_read {
                    let path = req.uri().path().to_owned();
                    match serve_dir.call(req).await {
                        // ServeDir's body is its own type — erase it into the
                        // axum body the rest of this service returns.
                        Ok(r) => {
                            let mut r = r.map(axum::body::Body::new);
                            static_asset_headers(&path, r.status(), r.headers_mut());
                            r
                        }
                        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
                    }
                } else {
                    relay(st, req).await
                };
                Ok::<_, std::convert::Infallible>(resp)
            }
        }));
    } else if static_path.is_dir() {
        // Legacy assets-only mode (a Next build's /_next/static): keep the
        // old nesting, relay everything else — no document root to serve.
        info!("serving static assets from {static_root} at /static");
        app = app
            .nest_service("/static", ServeDir::new(&static_root))
            .fallback(proxy_http);
    } else {
        info!("static dir {static_root} absent — no site files (frontend serves itself)");
        app = app.fallback(proxy_http);
    }
    // Edge policy at the outermost router boundary: every request kind —
    // relay, static file, SPA shell — passes the same check. It used to live
    // inside `proxy_http` only, so static files skipped deny/chat-only
    // entirely; a second ingress would have inherited that hole.
    app.layer(filters::PathPolicyLayer::new(state.config.policy.clone()))
        .with_state(state)
}

/// Drive the edge router over *any* duplex byte stream.
///
/// This is the seam every ingress shares: TCP today; a relay, tunnel, or unix
/// socket tomorrow. `auto::Builder` is the same HTTP/1.1 + h2c sniffing the
/// previous `axum::serve` call used, so swapping the listener for this
/// function is behaviour-identical.
async fn serve_connection<I>(io: I, app: Router)
where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    use tower::Service as _;

    let service = service_fn(move |req: Request<Incoming>| {
        let mut app = app.clone();
        async move { Ok::<_, Infallible>(app.call(req).await.expect("router is infallible")) }
    });
    if let Err(err) = auto::Builder::new(TokioExecutor::new())
        .serve_connection(TokioIo::new(io), service)
        .await
    {
        // Normal client disconnects (SSE cancelled, tab closed) land here.
        // The edge stays up and the next stream is independent.
        tracing::debug!("edge connection closed: {err}");
    }
}

/// Accept loop for the TCP ingress. Bound in `main`; every accepted stream is
/// counted and handed to `serve_connection`, the same path any future ingress
/// uses.
async fn run_tcp_ingress(
    listener: tokio::net::TcpListener,
    app: Router,
    metrics: Arc<IngressMetrics>,
) {
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(pair) => pair,
            Err(err) => {
                // Back off instead of spinning on EMFILE / ECONNABORTED.
                tracing::warn!("ingress accept failed: {err}");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let app = app.clone();
        let metrics = metrics.clone();
        tokio::spawn(async move {
            let _guard = StreamGuard::new(metrics);
            tracing::debug!("ingress stream from {peer}");
            serve_connection(stream, app).await;
        });
    }
}

/// The one place a human *navigates* to API surface in a browser: the docs.
/// Path contract, not a heuristic — everything else routes by request kind.
const API_DOC_PATHS: [&str; 3] = ["/docs", "/redoc", "/openapi.json"];

fn is_api_doc_path(path: &str) -> bool {
    API_DOC_PATHS.iter().any(|p| {
        path == *p
            || path
                .strip_prefix(*p)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

/// True when the client is asking for the SPA shell rather than data.
///
/// The SPA and the Python API own the same top-level names (`/training`,
/// `/models`, `/chat` — 600+ API paths at the root), so *path* can never
/// decide: a prefix table would shadow one side for every other client.
/// Request kind can: navigations send `Accept: text/html`, while the app's
/// own traffic (fetch/XHR/SSE) sends `*/*`, `application/json` or
/// `text/event-stream` and must always reach Python.
fn wants_document(headers: &HeaderMap, path: &str) -> bool {
    if is_api_doc_path(path) {
        return false;
    }
    headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|accept| accept.contains("text/html"))
}

/// Vite-owned read: SPA shell navigation (`Accept: text/html`) or a Vite-managed
/// URL (HMR `__vite`, dependency `@`/`/node_modules`). Everything else is data
/// and goes straight to Python — Vite must not sit between the gateway and
/// Python for data traffic.
fn vite_owns_read(req: &Request) -> bool {
    const VITE_PREFIXES: [&str; 3] = ["/@", "/node_modules", "/__vite"];
    let path = req.uri().path();
    // The root is always a SPA navigation (no data equivalent at "/"), so a
    // bare `GET /` with no Accept header still gets the SPA shell.
    if path == "/" {
        return true;
    }
    VITE_PREFIXES.iter().any(|p| path.starts_with(p))
        || req
            .headers()
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|accept| accept.contains("text/html"))
}

/// Serve the SPA shell, else relay to the sidecar.
async fn serve_document(State(state): State<AppState>, req: Request) -> Response {
    if wants_document(req.headers(), req.uri().path()) {
        if let Some(resp) = serve_index(&state).await {
            return resp;
        }
        // index.html vanished at runtime — fall through rather than 404 a
        // navigation that the sidecar might still answer.
    }
    relay(state, req).await
}

/// Extract a client identifier from the request for rate limiting.
/// Tries x-forwarded-for, then x-real-ip, then falls back to "anonymous".
fn client_id(req: &Request) -> String {
    req.headers()
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(',').next().map(|s| s.trim().to_string()))
        .or_else(|| {
            req.headers()
                .get("x-real-ip")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "anonymous".to_string())
}

/// Simple byte-relay proxy without infra — used for Vite-bound requests
/// in dev mode where rate limiting, circuit breaking, and concurrency
/// tracking are unnecessary.
async fn proxy_to_simple(
    client: &reqwest::Client,
    target: &str,
    req: Request,
) -> Result<Response, GatewayError> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let query = req
        .uri()
        .query()
        .map(|q| format!("?{q}"))
        .unwrap_or_default();
    let url = format!("{}{}{}", target, path, query);

    let (parts, body) = req.into_parts();
    let content_type = parts.headers.get("content-type").cloned();

    let body_bytes = to_bytes(body, 16 * 1024 * 1024)
        .await
        .map_err(|_| GatewayError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: "Request body too large".into(),
        })?;

    let mut builder = match method {
        axum::http::Method::GET => client.get(&url),
        axum::http::Method::HEAD => client.head(&url),
        axum::http::Method::POST => client.post(&url),
        axum::http::Method::PUT => client.put(&url),
        axum::http::Method::DELETE => client.delete(&url),
        axum::http::Method::PATCH => client.patch(&url),
        _ => {
            return Err(GatewayError {
                status: StatusCode::METHOD_NOT_ALLOWED,
                message: format!("Method {} not supported", method),
            })
        }
    };
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    if let Some(accept) = parts.headers.get("accept") {
        builder = builder.header("accept", accept);
    }
    for name in ["range", "if-range", "if-none-match", "if-modified-since", "if-match"] {
        if let Some(v) = parts.headers.get(name) {
            builder = builder.header(name, v);
        }
    }
    builder = builder.header("accept-encoding", "identity");
    let request = builder.body(body_bytes).build()?;

    let resp = client.execute(request).await.map_err(|e| {
        if e.is_timeout() {
            GatewayError {
                status: StatusCode::GATEWAY_TIMEOUT,
                message: "Edge timeout waiting for target".into(),
            }
        } else {
            GatewayError {
                status: StatusCode::BAD_GATEWAY,
                message: "Target unreachable".into(),
            }
        }
    })?;

    relay_response(resp, &parts.headers, &method).await
}

/// Generic byte-relay proxy to an arbitrary target URL using a shared client.
///
/// Forwards method + path + query + headers + a size-capped body, then
/// streams the target's response bytes untouched. Works for JSON, SSE, and
/// anything else without understanding any of it.
///
/// Full infra stack applied per request:
///   0. Auth presence check (401 on missing Authorization/x-api-key for protected routes)
///   1. Rate limiting (per client ID)
///   2. Circuit breaker (fast-fail when Python is down)
///   3. Concurrency slot acquire/release (GPU overload protection)
///   4. Per-route body cap (413 on overflow)
///   5. Auth header passthrough (Authorization, x-api-key, Cookie)
///   6. SSE detection from Accept: text/event-stream (no edge timeout)
///   7. Per-route edge timeout (504 on exceed)
///   8. Connection retry with exponential backoff
///   9. Circuit breaker success/failure recording
async fn proxy_to(
    state: &AppState,
    client: &reqwest::Client,
    target: &str,
    rc: RouteClass,
    client_id: &str,
    req: Request,
) -> Result<Response, GatewayError> {
    let cfg = route_config(rc);

    // ── 0. Auth presence check ─────────────────────────────────────────
    // Reject unauthenticated requests to protected routes before consuming
    // any infra slots (rate limit, circuit breaker, concurrency).
    if cfg.auth_required {
        let has_auth = req.headers().get("authorization").is_some()
            || req.headers().get("x-api-key").is_some();
        if !has_auth {
            return Err(GatewayError {
                status: StatusCode::UNAUTHORIZED,
                message: "Authentication required — Authorization or x-api-key header missing".into(),
            });
        }
    }

    // ── 1. Rate limiting ──────────────────────────────────────────────
    if let Err(retry_after) = state.rate_limiter.check(
        client_id,
        RouteConfig::DEFAULT_LIMIT,
        RouteConfig::DEFAULT_WINDOW,
    ) {
        return Err(GatewayError {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: format!("Rate limited — retry after {retry_after}s"),
        });
    }

    // ── 2. Circuit breaker ────────────────────────────────────────────
    if state.circuit_breaker.is_open() {
        return Err(GatewayError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: "Circuit breaker open — upstream temporarily unavailable".into(),
        });
    }

    // ── 3. Concurrency acquire ────────────────────────────────────────
    let _guard = ConcurrencyGuard::new(&state.concurrency, rc)?;

    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let query = req
        .uri()
        .query()
        .map(|q| format!("?{q}"))
        .unwrap_or_default();
    let url = format!("{}{}{}", target, path, query);

    let (parts, body) = req.into_parts();
    let content_type = parts.headers.get("content-type").cloned();

    // ── 4. Per-route body cap ─────────────────────────────────────────
    let body_bytes = to_bytes(body, cfg.body_cap_bytes)
        .await
        .map_err(|_| GatewayError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: "Request body too large".into(),
        })?;

    // ── 5. Build upstream request ─────────────────────────────────────
    let mut builder = match method {
        axum::http::Method::GET => client.get(&url),
        axum::http::Method::HEAD => client.head(&url),
        axum::http::Method::POST => client.post(&url),
        axum::http::Method::PUT => client.put(&url),
        axum::http::Method::DELETE => client.delete(&url),
        axum::http::Method::PATCH => client.patch(&url),
        _ => {
            return Err(GatewayError {
                status: StatusCode::METHOD_NOT_ALLOWED,
                message: format!("Method {} not supported", method),
            })
        }
    };
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    // Correlation ID for end-to-end tracing.
    let request_id = parts
        .headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    builder = builder.header("x-request-id", &request_id);
    // ── Auth header passthrough ───────────────────────────────────────
    // Forward Authorization, x-api-key, and Cookie so Python can authenticate.
    for name in ["authorization", "x-api-key", "cookie"] {
        if let Some(v) = parts.headers.get(name) {
            builder = builder.header(name, v);
        }
    }
    // Forward Accept so the target (Vite in dev mode) can distinguish SPA
    // shell navigations (text/html) from data requests. Also used for SSE
    // detection (text/event-stream).
    if let Some(accept) = parts.headers.get("accept") {
        builder = builder.header("accept", accept);
    }
    // Resume / conditional GET headers.
    for name in [
        "range",
        "if-range",
        "if-none-match",
        "if-modified-since",
        "if-match",
    ] {
        if let Some(v) = parts.headers.get(name) {
            builder = builder.header(name, v);
        }
    }
    // Edge owns compression: target always answers identity.
    builder = builder.header("accept-encoding", "identity");
    let request = builder.body(body_bytes).build()?;

    // ── 6. SSE detection ──────────────────────────────────────────────
    // Streaming if: path suffix indicates SSE/regenerate, OR Accept header
    // contains text/event-stream, OR route class is Generation.
    let accept_header = parts
        .headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_sse = accept_header.contains("text/event-stream");
    let streaming = cfg.streaming
        || path.ends_with("/stream")
        || path.ends_with("/regenerate")
        || is_sse;

    // ── 7. Execute with retry + per-route timeout ─────────────────────
    const MAX_RETRIES: u32 = 2;
    let mut last_err: Option<reqwest::Error> = None;
    let mut resp = None;

    for attempt in 0..=MAX_RETRIES {
        let req_clone = match request.try_clone() {
            Some(r) => r,
            None => {
                return Err(GatewayError {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    message: "Cannot clone request".into(),
                });
            }
        };

        let result = if streaming {
            // Streaming: no edge timeout — Python owns generation timeouts.
            // reqwest CLIENT_TIMEOUT (120s) is the backstop.
            client.execute(req_clone).await
        } else if cfg.timeout_secs > 0 {
            // Buffered: bounded edge timeout → 504.
            match tokio::time::timeout(
                Duration::from_secs(cfg.timeout_secs),
                client.execute(req_clone),
            )
            .await
            {
                Ok(inner_result) => inner_result,
                Err(_) => {
                    return Err(GatewayError {
                        status: StatusCode::GATEWAY_TIMEOUT,
                        message: "Edge timeout waiting for target".into(),
                    });
                }
            }
        } else {
            // Route class with timeout_secs == 0: no edge timeout.
            client.execute(req_clone).await
        };

        match result {
            Ok(r) => {
                resp = Some(r);
                break;
            }
            Err(e) if e.is_connect() && attempt < MAX_RETRIES => {
                last_err = Some(e);
                let backoff = Duration::from_millis(100 * (2u64.pow(attempt)));
                tokio::time::sleep(backoff).await;
            }
            Err(e) => {
                last_err = Some(e);
                break;
            }
        }
    }

    let resp = match resp {
        Some(r) => r,
        None => {
            state.circuit_breaker.record_failure();
            return Err(match last_err {
                Some(e) if e.is_timeout() => GatewayError {
                    status: StatusCode::GATEWAY_TIMEOUT,
                    message: "Edge timeout waiting for target".into(),
                },
                Some(_) => GatewayError {
                    status: StatusCode::BAD_GATEWAY,
                    message: "Target unreachable".into(),
                },
                None => GatewayError {
                    status: StatusCode::BAD_GATEWAY,
                    message: "Target unreachable".into(),
                },
            });
        }
    };

    // ── 8. Record success for circuit breaker ─────────────────────────
    state.circuit_breaker.record_success();

    relay_response(resp, &parts.headers, &method).await
}

/// RAII guard for concurrency slot — releases on drop.
struct ConcurrencyGuard<'a> {
    tracker: &'a ConcurrencyTracker,
    rc: RouteClass,
}

impl<'a> ConcurrencyGuard<'a> {
    fn new(tracker: &'a ConcurrencyTracker, rc: RouteClass) -> Result<Self, GatewayError> {
        match tracker.acquire(rc) {
            Ok(()) => Ok(Self { tracker, rc }),
            Err(limit) => Err(GatewayError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                message: format!("Route class {rc:?} saturated — max {limit} concurrent requests"),
            }),
        }
    }
}

impl<'a> Drop for ConcurrencyGuard<'a> {
    fn drop(&mut self) {
        self.tracker.release(self.rc);
    }
}

/// Convert an HTTP(S) base URL to WS(S) for WebSocket upstream connections.
fn http_to_ws(url: &str) -> String {
    if url.starts_with("https://") {
        format!("wss://{}", &url[8..])
    } else {
        format!("ws://{}", &url[7..])
    }
}

/// Convert a tungstenite message to an axum ws::Message.
fn tm_to_axum(msg: tokio_tungstenite::tungstenite::protocol::Message) -> Message {
    match msg {
        tokio_tungstenite::tungstenite::protocol::Message::Text(t) => Message::Text(t),
        tokio_tungstenite::tungstenite::protocol::Message::Binary(b) => Message::Binary(b),
        tokio_tungstenite::tungstenite::protocol::Message::Ping(p) => Message::Ping(p),
        tokio_tungstenite::tungstenite::protocol::Message::Pong(p) => Message::Pong(p),
        tokio_tungstenite::tungstenite::protocol::Message::Close(_) => Message::Close(None),
        tokio_tungstenite::tungstenite::protocol::Message::Frame(_) => Message::Close(None),
    }
}

/// Forward WebSocket frames bidirectionally between client and upstream.
/// Releases the concurrency slot when both directions complete.
async fn proxy_ws_frames(
    client: WebSocket,
    upstream_url: String,
    state: AppState,
    _rc: RouteClass,
) {
    let connect_result = connect_async(&upstream_url).await;

    let upstream = match connect_result {
        Ok((ws, _)) => {
            state.circuit_breaker.record_success();
            ws
        }
        Err(e) => {
            state.circuit_breaker.record_failure();
            tracing::warn!("websocket upstream connect failed: {e}");
            return;
        }
    };

    let (client_tx, client_rx) = client.split();
    let (upstream_tx, upstream_rx) = upstream.split();

    let client_to_upstream = async move {
        let mut client_rx = client_rx;
        let mut upstream_tx = upstream_tx;
        while let Some(msg) = client_rx.next().await {
            match msg {
                Ok(Message::Text(t)) => {
                    if upstream_tx
                        .send(tokio_tungstenite::tungstenite::protocol::Message::Text(t))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(Message::Binary(b)) => {
                    if upstream_tx
                        .send(tokio_tungstenite::tungstenite::protocol::Message::Binary(b))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(Message::Ping(p)) => {
                    let _ = upstream_tx
                        .send(tokio_tungstenite::tungstenite::protocol::Message::Ping(p))
                        .await;
                }
                Ok(Message::Pong(p)) => {
                    let _ = upstream_tx
                        .send(tokio_tungstenite::tungstenite::protocol::Message::Pong(p))
                        .await;
                }
                Ok(Message::Close(_)) => {
                    let _ = upstream_tx
                        .send(tokio_tungstenite::tungstenite::protocol::Message::Close(None))
                        .await;
                    break;
                }
                Err(_) => break,
            }
        }
    };

    let upstream_to_client = async move {
        let mut upstream_rx = upstream_rx;
        let mut client_tx = client_tx;
        while let Some(msg) = upstream_rx.next().await {
            match msg {
                Ok(msg) => {
                    if client_tx.send(tm_to_axum(msg)).await.is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    };

    tokio::join!(client_to_upstream, upstream_to_client);
}

/// WebSocket proxy entry point: performs infra checks (auth, rate limit,
/// circuit breaker, concurrency) then upgrades the client connection and
/// proxies frames bidirectionally to the upstream WebSocket endpoint.
async fn proxy_websocket(
    state: &AppState,
    target: &str,
    rc: RouteClass,
    client_id: &str,
    ws: WebSocketUpgrade,
) -> Response {
    // ── 1. Rate limiting ──
    if let Err(retry_after) = state.rate_limiter.check(
        client_id,
        RouteConfig::DEFAULT_LIMIT,
        RouteConfig::DEFAULT_WINDOW,
    ) {
        return GatewayError {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: format!("Rate limited — retry after {retry_after}s"),
        }
        .into_response();
    }

    // ── 2. Circuit breaker ──
    if state.circuit_breaker.is_open() {
        return GatewayError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: "Circuit breaker open — upstream temporarily unavailable".into(),
        }
        .into_response();
    }

    // ── 3. Concurrency acquire ──
    let _guard = match ConcurrencyGuard::new(&state.concurrency, rc) {
        Ok(g) => g,
        Err(limit) => {
            return GatewayError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                message: format!("Route class {rc:?} saturated — max {limit} concurrent requests"),
            }
            .into_response();
        }
    };

    let target_ws = http_to_ws(target);
    let state = state.clone();
    let rc_clone = rc;

    ws.on_upgrade(move |socket| {
        let target_ws = target_ws.clone();
        let state = state.clone();
        async move {
            proxy_ws_frames(socket, target_ws, state, rc_clone).await;
        }
    })
}

/// Relay to the Python sidecar (the production data path).
async fn proxy_http(State(state): State<AppState>, req: Request) -> Result<Response, GatewayError> {
    let path = req.uri().path().to_string();
    let rc = route_class(&path);
    let client_id = client_id(&req);

    // WebSocket upgrades bypass reqwest-based proxy_to.
    if is_websocket_upgrade(&req) {
        let cfg = route_config(rc);
        // Auth presence check for protected WebSocket routes.
        if cfg.auth_required {
            let has_auth = req.headers().get("authorization").is_some()
                || req.headers().get("x-api-key").is_some();
            if !has_auth {
                return Err(GatewayError {
                    status: StatusCode::UNAUTHORIZED,
                    message: "Authentication required — Authorization or x-api-key header missing".into(),
                });
            }
        }
        let (mut parts, _body) = req.into_parts();
        let ws = match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
            Ok(ws) => ws,
            Err(_) => {
                return Err(GatewayError {
                    status: StatusCode::BAD_REQUEST,
                    message: "WebSocket upgrade failed".into(),
                })
            }
        };
        return Ok(proxy_websocket(
            &state,
            &state.config.python_core_url,
            rc,
            &client_id,
            ws,
        )
        .await);
    }

    proxy_to(&state, &state.http, &state.config.python_core_url, rc, &client_id, req).await
}

/// `relay` wraps `proxy_http` with the gateway error envelope — the data half
/// of every miss (also the sole path for POST/PUT/DELETE/PATCH, which never
/// see the static layer; see the method gate in `build_router`).
async fn relay(state: AppState, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let rc = route_class(&path);
    let client_id = client_id(&req);

    if is_websocket_upgrade(&req) {
        let cfg = route_config(rc);
        // Auth presence check for protected WebSocket routes.
        if cfg.auth_required {
            let has_auth = req.headers().get("authorization").is_some()
                || req.headers().get("x-api-key").is_some();
            if !has_auth {
                return GatewayError {
                    status: StatusCode::UNAUTHORIZED,
                    message: "Authentication required — Authorization or x-api-key header missing".into(),
                }
                .into_response();
            }
        }
        let (mut parts, _body) = req.into_parts();
        let ws = match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
            Ok(ws) => ws,
            Err(_) => {
                return GatewayError {
                    status: StatusCode::BAD_REQUEST,
                    message: "WebSocket upgrade failed".into(),
                }
                .into_response();
            }
        };
        return proxy_websocket(
            &state,
            &state.config.python_core_url,
            rc,
            &client_id,
            ws,
        )
        .await;
    }

    match proxy_to(&state, &state.http, &state.config.python_core_url, rc, &client_id, req).await {
        Ok(resp) => resp,
        Err(err) => err.into_response(),
    }
}

/// Detect a WebSocket upgrade request by the `Upgrade: websocket` header.
fn is_websocket_upgrade(req: &Request) -> bool {
    req.headers()
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|u| u.eq_ignore_ascii_case("websocket"))
}

/// Cache + hygiene headers for gateway-served static files.
///
/// Hashed build assets (`/assets/*` from Vite — content-addressed filenames)
/// are safe to pin for a year; every other path stays revalidated so a
/// redeploy is visible on the next navigation. Only 2xx responses are
/// touched: a 304 already carries the representation's own headers, and a
/// miss has no representation to cache.
fn static_asset_headers(path: &str, status: StatusCode, headers: &mut HeaderMap) {
    if !status.is_success() {
        return;
    }
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    if path.starts_with("/assets/") {
        headers.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=31536000, immutable"),
        );
    } else if !headers.contains_key(header::CACHE_CONTROL) {
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    }
}

/// `index.html` with no-cache: the document is the build's entry point and
/// must never outlive the assets it names (hashed filenames do the caching).
async fn serve_index(state: &AppState) -> Option<Response> {
    let path = std::path::Path::new(&state.config.static_dir).join("index.html");
    let bytes = tokio::fs::read(path).await.ok()?;
    Response::builder()
        .header(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .body(Body::from(bytes))
        .ok()
        .map(IntoResponse::into_response)
}

// ── Health Handlers ─────────────────────────────────────────────────────────

async fn health_check(State(state): State<AppState>) -> Json<HealthResponse> {
    let sidecar = state.core_status.read().await.clone();
    let uptime = START_TIME.get().map(|t| t.elapsed().as_secs()).unwrap_or(0);

    Json(HealthResponse {
        status: if sidecar.healthy {
            "ok".into()
        } else {
            "degraded".into()
        },
        gateway: "rust".into(),
        sidecar,
        uptime_seconds: uptime,
    })
}

async fn detailed_health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let sidecar = state.core_status.read().await.clone();
    let uptime = START_TIME.get().map(|t| t.elapsed().as_secs()).unwrap_or(0);

    Json(serde_json::json!({
        "gateway": {
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_seconds": uptime,
            "mode": "transport-relay",
            "max_body_bytes": MAX_BODY_BYTES,
            "chat_only": state.config.policy.chat_only,
            "deny_prefixes": state.config.policy.deny_prefixes,
            "ingresses": state
                .ingresses
                .iter()
                .map(|m| m.snapshot())
                .collect::<Vec<_>>(),
        },
        "sidecar": sidecar,
    }))
}

/// Unwrap the API health envelope. FastAPI answers either a bare object or
/// `{ "status": "success", "data": { ... } }` — read fields from whichever
/// level actually holds them so model_name/model_loaded aren't stuck empty.
fn parse_sidecar_health(health: &serde_json::Value) -> (bool, String) {
    let root = health.get("data").unwrap_or(health);
    let model_loaded = root
        .get("model_loaded")
        .or_else(|| health.get("model_loaded"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model_name = root
        .get("model_type")
        .or_else(|| root.get("model_name"))
        .or_else(|| root.get("model"))
        .or_else(|| health.get("model_type"))
        .or_else(|| health.get("model_name"))
        .or_else(|| health.get("model"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string();
    (model_loaded, model_name)
}

async fn check_sidecar_health(state: &AppState) {
    let url = format!("{}/health", state.config.python_core_url);
    let (healthy, model_loaded, model_name) = match state.http.get(&url).send().await {
        Ok(resp) => match resp.json::<serde_json::Value>().await {
            Ok(health) => {
                let (loaded, name) = parse_sidecar_health(&health);
                (true, loaded, name)
            }
            Err(_) => (false, false, String::new()),
        },
        Err(_) => (false, false, String::new()),
    };

    // Read first: skip the write lock entirely when nothing changed.
    {
        let status = state.core_status.read().await;
        if status.healthy == healthy
            && status.model_loaded == model_loaded
            && status.model_name == model_name
        {
            return;
        }
    }
    let mut status = state.core_status.write().await;
    status.healthy = healthy;
    status.last_check = Some(chrono::Utc::now());
    status.model_loaded = model_loaded;
    status.model_name = model_name;
}

async fn relay_response(
    resp: reqwest::Response,
    req_headers: &HeaderMap,
    req_method: &axum::http::Method,
) -> Result<Response, GatewayError> {
    let status =
        StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

    let mut headers = HeaderMap::new();
    for (key, value) in resp.headers() {
        if HOP_HEADERS.contains(&key.as_str()) {
            continue;
        }
        if let Ok(name) = key.as_str().parse::<axum::http::HeaderName>() {
            headers.append(name, value.clone());
        }
    }

    // Byte stream straight through: no buffering, no UTF-8 assumption,
    // safe for JSON, SSE, and binary alike.
    let stream = resp
        .bytes_stream()
        .map(|chunk| chunk.map_err(axum::Error::new));
    let mut out = Body::from_stream(stream).into_response();
    *out.status_mut() = status;
    out.headers_mut().extend(headers);

    // Stateless edge compression: negotiate from the *client* Accept-Encoding,
    // stream-encode, identity passthrough on skip rules. No disk, no full-body
    // buffer — reduces egress without the sidecar knowing.
    //
    // HEAD must stay identity: the body is empty while Content-Length still
    // advertises the identity size — compressing would either emit a frame
    // header alone or break zstd's pledged-size check.
    let codec = if req_method == axum::http::Method::HEAD {
        None
    } else {
        compression::negotiate(req_headers.get("accept-encoding"))
    };
    let out = compression::maybe_compress_response(out, codec, req_headers);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tower::ServiceExt;

    #[test]
    fn parses_bare_health_object() {
        let v = serde_json::json!({
            "status": "healthy",
            "model_loaded": true,
            "model": "Qwen/Qwen2.5-0.5B-Instruct"
        });
        let (loaded, name) = parse_sidecar_health(&v);
        assert!(loaded);
        assert_eq!(name, "Qwen/Qwen2.5-0.5B-Instruct");
    }

    #[test]
    fn parses_wrapped_api_envelope() {
        let v = serde_json::json!({
            "status": "success",
            "data": {
                "status": "healthy",
                "model_loaded": true,
                "model_type": "Qwen/Qwen2.5-0.5B-Instruct",
                "device": "cpu"
            }
        });
        let (loaded, name) = parse_sidecar_health(&v);
        assert!(loaded, "model_loaded must come from data envelope");
        assert_eq!(name, "Qwen/Qwen2.5-0.5B-Instruct");
    }

    #[test]
    fn empty_name_falls_back_to_unknown() {
        let v = serde_json::json!({ "data": { "model_loaded": false, "model_type": "" } });
        let (loaded, name) = parse_sidecar_health(&v);
        assert!(!loaded);
        assert_eq!(name, "unknown");
    }

    // ── Static document root (SPA + API on one origin) ──────────────────────

    fn temp_site(files: &[(&str, &str)]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("slo-gw-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        for (name, content) in files {
            std::fs::write(dir.join(name), content).expect("temp file");
        }
        dir
    }

    fn test_state(dir: &std::path::Path) -> AppState {
        test_state_with_policy(dir, PathPolicy::default())
    }

    fn test_state_with_policy(dir: &std::path::Path, policy: PathPolicy) -> AppState {
        let ingress = Arc::new(IngressMetrics::tcp("127.0.0.1:0".parse().unwrap()));
        ingress.mark_listening();
        AppState {
            config: GatewayConfig {
                // Nothing listens on :9, so a relay attempt fails fast (502)
                // — exactly how these tests tell "proxied" from "served".
                python_core_url: "http://127.0.0.1:9".into(),
                dev_vite_url: None,
                static_dir: dir.to_string_lossy().into(),
                listen_addr: "127.0.0.1:0".parse().unwrap(),
                policy,
            },
            http: Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .expect("client"),
            core_status: Arc::new(RwLock::new(CoreStatus::default())),
            concurrency: Arc::new(ConcurrencyTracker::default()),
            circuit_breaker: Arc::new(CircuitBreaker::default()),
            rate_limiter: Arc::new(RateLimiter::default()),
            ingresses: vec![ingress],
        }
    }

    fn get(path: &str, accept: &str) -> Request {
        Request::builder()
            .uri(path)
            .header(axum::http::header::ACCEPT, accept)
            .body(Body::empty())
            .expect("request")
    }

    async fn body_text(resp: Response) -> String {
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.expect("body");
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[tokio::test]
    async fn navigation_gets_the_spa_shell_without_the_sidecar() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(get("/training", "text/html,application/xhtml+xml"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .map(|v| v.to_str().unwrap()),
            Some("text/html; charset=utf-8")
        );
        assert!(body_text(resp).await.contains("SPA-SHELL"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn data_requests_relay_to_the_sidecar_never_the_shell() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/models")
                    .header(axum::http::header::ACCEPT, "application/json")
                    .header("authorization", "Bearer test-token")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .unwrap();
        // Sidecar absent → the relay must be attempted (502), not shadowed by HTML.
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert!(!body_text(resp).await.contains("SPA-SHELL"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn protected_route_without_auth_returns_401() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(axum::http::header::ACCEPT, "application/json")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn protected_route_with_auth_proceeds() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(axum::http::header::ACCEPT, "application/json")
                    .header("authorization", "Bearer test-token")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .unwrap();
        // Sidecar absent → relay attempted (502), not 401.
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn auth_exempt_route_without_auth_proceeds() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/auth/login")
                    .header(axum::http::header::ACCEPT, "application/json")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .unwrap();
        // Auth-exempt → not 401, proceeds to relay (502 since sidecar absent).
        assert_ne!(resp.status(), StatusCode::UNAUTHORIZED);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn sse_requests_relay_to_the_sidecar() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(get("/health/stream", "text/event-stream"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn static_assets_served_from_document_root() {
        let dir = temp_site(&[
            ("index.html", "<html>SPA-SHELL</html>"),
            ("app.css", "body{}"),
        ]);
        let app = build_router(test_state(&dir));
        let resp = app.oneshot(get("/app.css", "*/*")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(ct.contains("text/css"), "got content-type {ct}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn hashed_assets_are_immutable_and_nosniff() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        std::fs::create_dir_all(dir.join("assets")).expect("assets dir");
        std::fs::write(dir.join("assets/app-Ab12.js"), "console.log(1)").expect("asset");
        let app = build_router(test_state(&dir));
        let resp = app
            .oneshot(get("/assets/app-Ab12.js", "*/*"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let cc = resp
            .headers()
            .get(axum::http::header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok());
        assert_eq!(
            cc,
            Some("public, max-age=31536000, immutable"),
            "asset cache-control"
        );
        let nosniff = resp
            .headers()
            .get(axum::http::header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok());
        assert_eq!(nosniff, Some("nosniff"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn unhashed_static_files_stay_revalidated() {
        let dir = temp_site(&[
            ("index.html", "<html>SPA-SHELL</html>"),
            ("favicon.svg", "<svg/>"),
        ]);
        let app = build_router(test_state(&dir));
        let resp = app.oneshot(get("/favicon.svg", "*/*")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let cc = resp
            .headers()
            .get(axum::http::header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok());
        assert_eq!(cc, Some("no-cache"), "unhashed files must revalidate");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn health_stays_gateway_owned_even_with_a_document_root() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app.oneshot(get("/health", "text/html")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(body_text(resp).await.contains("\"gateway\""));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn browser_docs_stay_on_the_sidecar() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app.oneshot(get("/docs", "text/html")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn assets_only_dir_keeps_legacy_relay_behaviour() {
        // No index.html → not a document root: navigations relay like before.
        let dir = temp_site(&[("chunk.js", "1")]);
        let app = build_router(test_state(&dir));
        let resp = app.oneshot(get("/training", "text/html")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn request_kind_decides_document_vs_api() {
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::ACCEPT,
            "text/html,application/xhtml+xml,image/webp"
                .parse()
                .unwrap(),
        );
        assert!(wants_document(&headers, "/training"));

        headers.insert(axum::http::header::ACCEPT, "*/*".parse().unwrap());
        assert!(
            !wants_document(&headers, "/training"),
            "fetch must reach Python"
        );

        headers.insert(
            axum::http::header::ACCEPT,
            "application/json".parse().unwrap(),
        );
        assert!(!wants_document(&headers, "/models"));

        headers.insert(
            axum::http::header::ACCEPT,
            "text/event-stream".parse().unwrap(),
        );
        assert!(!wants_document(&headers, "/health/stream"));

        let empty = HeaderMap::new();
        assert!(!wants_document(&empty, "/training"), "no Accept → API");

        let mut html = HeaderMap::new();
        html.insert(axum::http::header::ACCEPT, "text/html".parse().unwrap());
        for path in ["/docs", "/docs/", "/redoc", "/openapi.json"] {
            assert!(!wants_document(&html, path), "{path} is API surface");
        }
    }

    #[tokio::test]
    async fn writes_relay_through_the_document_root() {
        // Regression guard: ServeDir 405s non-GET/HEAD without consulting its
        // fallback — POST/PUT/DELETE/PATCH must bypass it (live symptom was
        // POST /errors/logs/ingest -> 405 through the gateway vs 422 direct).
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        for (method, path) in [
            ("POST", "/errors/logs/ingest"),
            ("PUT", "/models/load"),
            ("DELETE", "/memory/kv/x"),
            ("PATCH", "/settings/profile"),
        ] {
            let req = Request::builder()
                .uri(path)
                .method(method)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .header("authorization", "Bearer test-token")
                .body(Body::from("{}"))
                .expect("request");
            let resp = app.clone().oneshot(req).await.expect("call");
            assert_eq!(
                resp.status(),
                StatusCode::BAD_GATEWAY,
                "{method} {path} must relay (dead sidecar -> 502), not die at ServeDir"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    // ── Composable ingress seam ─────────────────────────────────────────────

    #[tokio::test]
    async fn seam_serves_the_router_over_an_arbitrary_stream() {
        // The point of the seam: any duplex byte stream drives the same
        // router, so a tunnel/unix/relay provider needs no second request
        // path. Nothing here touches a TCP listener.
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let (server_io, mut client_io) = tokio::io::duplex(64 * 1024);
        let served = tokio::spawn(serve_connection(server_io, app));
        client_io
            .write_all(
                b"GET /training HTTP/1.1\r\nHost: edge\r\nAccept: text/html\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("write request");
        let mut response = String::new();
        client_io
            .read_to_string(&mut response)
            .await
            .expect("read response");
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("SPA-SHELL"));
        served.await.expect("connection task");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn policy_layer_blocks_static_files() {
        // Regression guard: the policy used to live only in `proxy_http`, so
        // `/shell` would have been served from disk as the SPA shell.
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let policy = PathPolicy {
            chat_only: false,
            deny_prefixes: vec!["/shell".into()],
        };
        let app = build_router(test_state_with_policy(&dir, policy));
        let resp = app.oneshot(get("/shell", "text/html")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(!body_text(resp).await.contains("SPA-SHELL"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn policy_layer_blocks_relay_paths() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let policy = PathPolicy {
            chat_only: false,
            deny_prefixes: vec!["/models".into()],
        };
        let app = build_router(test_state_with_policy(&dir, policy));
        let resp = app
            .oneshot(get("/models", "application/json"))
            .await
            .unwrap();
        // 403 (denied), not 502 (relayed to the dead sidecar).
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(body_text(resp).await.contains("denied"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn gateway_health_stays_reachable_under_chat_only() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let policy = PathPolicy {
            chat_only: true,
            deny_prefixes: vec![],
        };
        let app = build_router(test_state_with_policy(&dir, policy));
        let resp = app.oneshot(get("/health", "text/html")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(body_text(resp).await.contains("\"gateway\""));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stream_guard_counts_active_and_total() {
        let metrics = Arc::new(IngressMetrics::tcp("127.0.0.1:8080".parse().unwrap()));
        assert_eq!(metrics.snapshot().active_streams, 0);
        {
            let _a = StreamGuard::new(metrics.clone());
            let _b = StreamGuard::new(metrics.clone());
            assert_eq!(metrics.snapshot().active_streams, 2);
        }
        let snap = metrics.snapshot();
        assert_eq!(snap.active_streams, 0, "guards release on drop");
        assert_eq!(snap.total_streams, 2, "total is monotonic");
    }

    #[tokio::test]
    async fn detailed_health_reports_ingresses() {
        let dir = temp_site(&[("index.html", "<html>SPA-SHELL</html>")]);
        let app = build_router(test_state(&dir));
        let resp = app.oneshot(get("/health/detailed", "*/*")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_text(resp).await;
        let v: serde_json::Value = serde_json::from_str(&body).expect("health json");
        let ingress = &v["gateway"]["ingresses"][0];
        assert_eq!(ingress["kind"], "tcp");
        assert_eq!(ingress["listening"], true);
        assert_eq!(ingress["active_streams"], 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn origin(v: &str) -> HeaderValue {
        HeaderValue::from_str(v).expect("static test origin is valid")
    }

    #[test]
    fn loopback_origin_accepts_any_local_port() {
        // vite.config.ts sets strictPort:false, so the dev server silently
        // moves 5173 -> 5174/5175 under contention. Pinning a port would lose
        // the frontend the moment it shifted, which is how the original
        // :3000 freeze broke the stack after the Next.js -> Vite migration.
        for o in [
            "http://localhost:5173",
            "http://localhost:3000", // kept intentionally (2706eb1fc)
            "http://localhost:5174",
            "http://localhost:5175",
            "http://127.0.0.1:8000",
            "http://[::1]:5173",
            "https://localhost:5173",
            "http://localhost", // no port at all
        ] {
            assert!(is_loopback_origin(&origin(o)), "{o} should be allowed");
        }
    }

    #[test]
    fn loopback_origin_refuses_everything_else() {
        for o in [
            "https://evil.example.com",
            "http://localhost.evil.com:5173", // prefix spoof
            "http://sub.localhost:5173",
            "http://192.168.1.10:5173",
            "http://[::1].evil.com:5173",
            "null",                       // sandboxed frames send the literal string "null"
            "http://localhost:5173/path", // origins carry no path
            "not-a-url",
        ] {
            assert!(!is_loopback_origin(&origin(o)), "{o} should be refused");
        }
    }
}

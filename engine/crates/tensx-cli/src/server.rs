//! Servidor HTTP de produção compatível com Ollama (`/`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`)
//! e OpenAI (`/v1/chat/completions`, `/v1/models`) + `/health` + `/metrics` (Prometheus),
//! com cancelamento instantâneo de geração, `stop` sequences, `max_completion_tokens`, fila limitada (`--max-queue`),
//! autenticação opcional (`--api-key`), shutdown gracioso (`SIGINT`/`SIGTERM`), multi-modelo sob demanda (`--models-dir`)
//! e Chat Web multimodal com botão Parar embutido em `GET /`.

use crate::agent_runtime::{
    delete_artifact, delete_mcp_server, diff_artifact_versions, import_mcp_json, list_artifacts,
    list_mcp_servers, mcp_templates, optimize_all_mcp_servers, read_artifact, save_artifact,
    set_mcp_server_disabled, test_mcp_server, upsert_mcp_server, AgentRunManager,
    ApprovalDecisionReq, McpServerEntry, StartAgentRunReq,
};
use crate::agent_tools::{execute_chat_web_grounding, extract_uploaded_document_text};
use crate::browser_ctrl::BrowserController;
use crate::harness::ContextOptions;
use crate::mcp_client::{default_mcp_config_path, McpPool};
use crate::context_cache::{default_context_cache_path, estimate_tokens, hash_text, ContextCacheDb};
use crate::hub::{
    delete_model_with_source, download_hf_model, fetch_remote_catalog, sanitize_model_name,
    DownloadManager,
};
use crate::remote_access::RemoteAccessManager;
use crate::storage::{default_db_path, ConversationConflict, ConversationMetaUpdate, StudioDb, UpsertConversationInput};
use crate::studio_features::{
    build_active_rules_prompt, collect_workspace_git_diff, curated_skill_templates,
    default_global_skills_dir, delete_hook, delete_rule, delete_schedule, delete_skill_by_id,
    delete_workflow, detect_project_rules, due_schedules, export_customization_bundle,
    import_customization_bundle, list_all_skills, list_checkpoints, list_hooks, list_rules,
    list_schedules, list_workflow_runs, list_workflows, mark_schedule_result,
    read_workspace_file_snippet, restore_checkpoint, run_workflow_shell_steps, save_skill_md,
    toggle_rule, toggle_schedule, upsert_hook, upsert_rule, upsert_schedule, upsert_workflow,
    CheckpointManager, CustomizationBundle, RuleSkillEntry, ScheduledTask, StudioHook,
    WorkflowDefinition,
};
use crate::updater::{perform_self_update, UpdateManager, CURRENT_VERSION};
use crate::workspace_ops::{
    browse_directories, create_directory_at, delete_workspace, git_apply_hunk, git_revert_file,
    git_workspace_review, list_directory_tree, list_workspaces, read_explorer_file,
    search_workspace_content, search_workspace_files, upsert_workspace, write_workspace_file,
    BackgroundTaskManager, PtyManager, StartSwarmReq, SwarmManager, WorkspaceProfile,
};
use anyhow::{anyhow, bail, Result};
use axum::body::Bytes;
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, options, patch, post};
use axum::{Json, Router};
use base64::Engine as _;
use flate2::write::GzEncoder;
use flate2::Compression;
use futures_util::{SinkExt, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::sync::{broadcast, mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tensx_model::qwen4_vision::decode_image_source;
use tensx_model::{AnyTensxModel, ModelMetrics, SamplingParams};

#[path = "server_responses.rs"]
mod responses;

// Interface TensX Studio modularizada em `studio_ui.rs` + `studio_ui/*` (HTML/CSS/JS embutidos em Rust).
const STUDIO_ICON_SVG: &str = include_str!("../../../../packaging/linux/tensx-studio.svg");
const STUDIO_ICON_192_PNG: &[u8] = include_bytes!("../../../../packaging/icons/icon-192.png");
const STUDIO_ICON_512_PNG: &[u8] = include_bytes!("../../../../packaging/icons/icon-512.png");

const PWA_SW_JS: &str = r#"const CACHE_NAME = 'tensx-studio-v3.0.13-kimi-deepseek';
const STATIC_ASSETS = ['/manifest.json', '/icon.svg', '/icon-192.png', '/icon-512.png', '/apple-touch-icon.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k.startsWith('tensx-studio-') && k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  // A interface contém o código da versão atual. Nunca reutilize um HTML antigo
  // durante o reinício, mesmo quando a conexão estiver temporariamente indisponível.
  if (req.mode === 'navigate' || url.pathname === '/') return;
  // Nunca cacheia APIs dinâmicas ou streams
  if (
    url.pathname.startsWith('/api/') ||
    url.pathname.startsWith('/v1/') ||
    url.pathname === '/health' ||
    url.pathname === '/metrics' ||
    url.pathname === '/pair'
  ) {
    return;
  }
  if (!STATIC_ASSETS.includes(url.pathname)) return;
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, clone)).catch(() => {});
        }
        return res;
      })
      .catch(() => caches.open(CACHE_NAME).then((cache) => cache.match(req)))
  );
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  event.waitUntil(
    clients.matchAll({ type: 'window', includeUncontrolled: true }).then((list) => {
      for (const c of list) {
        if ('focus' in c) return c.focus();
      }
      if (clients.openWindow) return clients.openWindow('/');
    })
  );
});
"#;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub spec_k: usize,
    pub max_seq: usize,
    pub expert_cache: usize,
    pub prewarm: bool,
    pub inference_only: bool,
    pub headless: bool,
    pub verify: bool,
    pub api_key: Option<String>,
    pub max_queue: usize,
    pub db_path: Option<PathBuf>,
    pub models_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub family: String,
    pub supported: bool,
    pub vision: bool,
    pub reasoning: bool,
}

fn thinking_mode(family: &str, reasoning: bool) -> &'static str {
    if reasoning {
        "always"
    } else if tensx_architectures::find(family).is_some_and(|a| a.capabilities.thinking) {
        "switchable"
    } else {
        "unsupported"
    }
}

/// Descobre pacotes `.tensx` (arquivos `.tensx` ou diretórios com `model.tensx.json`) dentro de um diretório.
pub fn discover_models_in_dir(dir: &Path) -> Result<Vec<DiscoveredModel>> {
    if !dir.is_dir() {
        bail!("Diretório de modelos inválido: {}", dir.display());
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let is_tensx_file = path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("tensx");
        let is_tensx_dir = path.is_dir() && path.join("model.tensx.json").is_file();
        if !is_tensx_file && !is_tensx_dir {
            continue;
        }
        let Ok(bundle) = tensx_format::TensxBundle::open(&path) else {
            continue;
        };
        if bundle.read_config_resource().is_err()
            || (bundle.read_resource("tokenizer.json").is_err()
                && bundle.read_resource("tiktoken.model").is_err()
                && bundle.read_resource("tekken.json").is_err())
        {
            continue;
        }
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tensx-model")
            .to_string();
        let family = bundle
            .read_config_resource()
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .and_then(|cfg| tensx_architectures::model_type(&cfg).ok().map(str::to_owned))
            .unwrap_or_else(|| "unknown".to_string());
        let supported = tensx_model::validation::validate_package(&bundle).is_ok();
        let vision = tensx_architectures::has_vision(&family, |name| bundle.segment(name).is_some());
        let reasoning = family == "mistral3" && bundle.read_resource("chat_template.jinja")
            .ok().and_then(|bytes| tensx_model::ministral::reasoning_system_prompt(&bytes).map(|_| ()))
            .is_some();
        let size_bytes = bundle.total_stored_bytes();
        found.push(DiscoveredModel {
            name,
            path,
            size_bytes,
            family,
            supported,
            vision,
            reasoning,
        });
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(found)
}

pub struct ActiveModelSlot {
    pub name: String,
    pub model: Option<AnyTensxModel>,
}

/// Snapshot lock-free do modelo ativo para `/health`, `/metrics`, `/api/ps`, `/api/show` e `/api/studio/models`.
/// Impede que endpoints de telemetria bloqueiem worker threads do Tokio enquanto a GPU executa prefill/geração.
#[derive(Clone)]
pub struct ActiveModelSnapshot {
    pub name: String,
    pub loaded: bool,
    pub max_seq: usize,
    pub gpu_name: String,
    pub vram_bytes: usize,
    pub family: String,
    pub has_vision: bool,
    pub metrics: ModelMetrics,
}

impl ActiveModelSnapshot {
    fn from_slot(slot: &ActiveModelSlot, fallback_max_seq: usize) -> Self {
        if let Some(m) = &slot.model {
            Self {
                name: slot.name.clone(),
                loaded: true,
                max_seq: m.max_seq(),
                gpu_name: m.gpu_name().to_string(),
                vram_bytes: m.vram_bytes(),
                family: m.family().to_string(),
                has_vision: m.has_vision(),
                metrics: m.metrics_snapshot(),
            }
        } else {
            Self {
                name: slot.name.clone(),
                loaded: false,
                max_seq: fallback_max_seq,
                gpu_name: "NVIDIA CUDA".to_string(),
                vram_bytes: 0,
                family: String::new(),
                has_vision: false,
                metrics: ModelMetrics::default(),
            }
        }
    }
}

pub struct ServerMetrics {
    pub started_at: Instant,
    pub requests_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub cancelled_total: AtomicU64,
    pub queue_rejected_total: AtomicU64,
    pub queue_in_flight: AtomicUsize,
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub local_auth: crate::local_auth::LocalAuth,
    pub catalog: RwLock<BTreeMap<String, DiscoveredModel>>,
    pub default_model: RwLock<String>,
    pub active: Mutex<ActiveModelSlot>,
    pub active_snapshot: RwLock<ActiveModelSnapshot>,
    pub queue_sem: Arc<Semaphore>,
    pub metrics: ServerMetrics,
    pub db: Arc<StudioDb>,
    pub context_cache: Arc<ContextCacheDb>,
    pub downloads: Arc<DownloadManager>,
    pub updater: Arc<UpdateManager>,
    pub agent: Arc<AgentRunManager>,
    pub browser: Arc<Mutex<BrowserController>>,
    pub mcp_pool: Arc<Mutex<McpPool>>,
    pub remote: Arc<RemoteAccessManager>,
    pub bg_tasks: Arc<BackgroundTaskManager>,
    pub pty: Arc<PtyManager>,
    pub swarm: Arc<SwarmManager>,
    pub sync_tx: broadcast::Sender<String>,
    pub shutdown_tx: watch::Sender<bool>,
}

impl AppState {
    pub fn broadcast_sync_event(&self, payload: Value) {
        let _ = self.sync_tx.send(payload.to_string());
    }

    pub fn broadcast_notification(&self, title: &str, body: &str, tag: &str, conv_id: Option<&str>) {
        self.broadcast_sync_event(json!({
            "type": "notification",
            "title": title,
            "body": body,
            "tag": tag,
            "conv_id": conv_id,
        }));
    }

    pub fn refresh_active_snapshot(&self, slot: &ActiveModelSlot) {
        let snap = ActiveModelSnapshot::from_slot(slot, self.cfg.max_seq);
        *self.active_snapshot.write().unwrap_or_else(|e| e.into_inner()) = snap;
    }

    /// Lê estado do modelo sem NUNCA bloquear o runtime Tokio: se a GPU estiver ociosa, atualiza em tempo real via `try_lock()`;
    /// se a GPU estiver ocupada gerando/fazendo prefill, retorna imediatamente o último snapshot válido.
    pub fn snapshot_active(&self) -> ActiveModelSnapshot {
        if let Ok(slot) = self.active.try_lock() {
            let snap = ActiveModelSnapshot::from_slot(&slot, self.cfg.max_seq);
            *self.active_snapshot.write().unwrap_or_else(|e| e.into_inner()) = snap.clone();
            return snap;
        }
        self.active_snapshot.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Resolve apenas o alias explícito "auto". Modelos manuais seguem o despacho existente.
fn resolve_requested_model(
    state: &AppState,
    requested: Option<&str>,
    text: &str,
    history_chars: usize,
    needs: crate::auto_routing::Requirements,
) -> Result<Option<String>> {
    if !crate::auto_routing::is_auto(requested) {
        return Ok(requested.map(str::to_owned));
    }
    let tier = crate::auto_routing::classify(text, history_chars);
    resolve_model_at_tier(state, tier, needs)
}

fn resolve_model_at_tier(
    state: &AppState, tier: crate::auto_routing::Tier, needs: crate::auto_routing::Requirements,
) -> Result<Option<String>> {
    let prefs = crate::auto_routing::read_preferences(&state.cfg.models_dir)?;
    let catalog = state.catalog.read().unwrap_or_else(|e| e.into_inner());
    let candidates: Vec<_> = catalog.values().filter(|m| m.supported).map(|m| {
        let thinking = thinking_mode(&m.family, m.reasoning);
        crate::auto_routing::Candidate {
            name: &m.name,
            size: m.size_bytes,
            vision: m.vision,
            tools: tensx_architectures::find(&m.family).is_some_and(|a| a.capabilities.tools),
            thinking: thinking != "unsupported",
            always_thinking: thinking == "always",
        }
    }).collect();
    let snapshot = state.active_snapshot.read().unwrap_or_else(|e| e.into_inner());
    let active = snapshot.loaded.then_some(snapshot.name.as_str());
    let name = crate::auto_routing::select(&candidates, tier, needs, &prefs, active)?;
    Ok(Some(name.to_owned()))
}

fn resolve_chat_model(
    state: &AppState, requested: Option<&str>, messages: &[ChatMessage], tools: bool, thinking: Option<bool>,
) -> Result<(Option<String>, bool)> {
    if !crate::auto_routing::is_auto(requested) {
        return Ok((requested.map(str::to_owned), thinking.unwrap_or(false)));
    }
    let last = messages.iter().rev().find(|m| m.role == "user").map(ChatMessage::content_text).unwrap_or_default();
    let last = crate::harness::remove_legacy_clock(&last);
    let history_chars = messages.iter().map(|m| m.content_text().chars().count()).sum();
    let vision = messages.iter().any(|m| !m.image_sources().is_empty());
    let tools = tools || messages.iter().any(|m| m.role == "tool" || m.tool_calls.as_ref().is_some_and(|t| !t.is_empty()));
    let tier = crate::auto_routing::classify(last, history_chars);
    let thinking_available = tier == crate::auto_routing::Tier::Quality && thinking.is_none()
        && state.catalog.read().unwrap_or_else(|e| e.into_inner()).values().any(|m|
                m.supported && (!vision || m.vision)
                    && (!tools || tensx_architectures::find(&m.family).is_some_and(|a| a.capabilities.tools))
                    && thinking_mode(&m.family, m.reasoning) != "unsupported");
    let auto_thinking = crate::auto_routing::read_preferences(&state.cfg.models_dir)?.quality_thinking;
    let prefer_thinking = crate::auto_routing::choose_thinking(tier, thinking, thinking_available, auto_thinking);
    let model = resolve_requested_model(state, requested, last, history_chars,
        crate::auto_routing::Requirements { vision, tools, thinking: prefer_thinking })?;
    Ok((model, prefer_thinking))
}

fn routing_error(e: anyhow::Error) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response()
}

impl AppState {
    /// Reescaneia `cfg.models_dir` e atualiza o catálogo dinâmico sem reiniciar o servidor.
    pub fn rescan_catalog(&self) -> Vec<DiscoveredModel> {
        let found = discover_models_in_dir(&self.cfg.models_dir).unwrap_or_default();
        let mut cat = self.catalog.write().unwrap_or_else(|e| e.into_inner());
        cat.clear();
        for item in &found {
            cat.insert(item.name.clone(), item.clone());
        }
        let mut def = self.default_model.write().unwrap_or_else(|e| e.into_inner());
        if !cat.get(def.as_str()).is_some_and(|m| m.supported) {
            *def = cat
                .values()
                .find(|m| m.supported)
                .map(|m| m.name.clone())
                .unwrap_or_default();
        }
        found
    }

    /// Garante que o modelo solicitado esteja carregado na GPU (fazendo unload + load limpo em modo `--models-dir`).
    fn ensure_model_loaded<'a>(
        &self,
        slot: &'a mut ActiveModelSlot,
        requested: Option<&str>,
    ) -> Result<(&'a AnyTensxModel, String)> {
        // Chamadas internas sem contexto também aceitam o alias e usam a classificação padrão.
        let resolved;
        let requested = if crate::auto_routing::is_auto(requested) {
            resolved = resolve_requested_model(self, requested, "", 0, Default::default())?;
            resolved.as_deref()
        } else { requested };
        let (target, info_opt) = {
            let cat = self.catalog.read().unwrap_or_else(|e| e.into_inner());
            if cat.is_empty() {
                bail!("Nenhum modelo .tensx instalado. Use o botão 'Modelos' no TensX Studio para baixar do Hugging Face.");
            }
            let def = self.default_model.read().unwrap_or_else(|e| e.into_inner()).clone();
            let t = match requested.map(str::trim).filter(|s| !s.is_empty()) {
                Some(req_name) if cat.contains_key(req_name) => req_name.to_string(),
                Some(req_name) if cat.len() == 1 => {
                    let _ = req_name;
                    cat.values()
                        .find(|m| m.supported)
                        .map(|m| m.name.clone())
                        .unwrap_or(def)
                }
                Some(req_name) => {
                    bail!(
                        "Modelo '{}' não encontrado. Disponíveis: {}",
                        req_name,
                        cat.keys().cloned().collect::<Vec<_>>().join(", ")
                    );
                }
                None => {
                    if !def.is_empty() && cat.contains_key(&def) {
                        def
                    } else {
                        cat.values()
                            .find(|m| m.supported)
                            .map(|m| m.name.clone())
                            .unwrap_or_default()
                    }
                }
            };
            let info = cat.get(&t).cloned();
            (t, info)
        };

        if slot.model.is_none() || slot.name != target {
            let info =
                info_opt.ok_or_else(|| anyhow!("Modelo '{}' ausente no catálogo", target))?;
            tensx_architectures::require(&info.family)?;
            if !info.supported {
                bail!("Pacote '{}' incompatível com o executor registrado", target);
            }
            // Libera o modelo anterior ANTES de alocar o próximo para não estourar os 12 GiB de VRAM!
            slot.model = None;
            eprintln!(
                "[tensx-server] Carregando modelo '{}' ({})...",
                info.name,
                info.path.display()
            );
            let loaded = match AnyTensxModel::load(
                &info.path,
                self.cfg.max_seq,
                self.cfg.verify,
                true,
                self.cfg.expert_cache,
                self.cfg.prewarm,
            ) {
                Ok(m) => m,
                Err(err) => {
                    eprintln!(
                        "[tensx-server] Falha ao carregar modelo '{}': {err:#}",
                        info.name
                    );
                    slot.name.clear();
                    self.refresh_active_snapshot(slot);
                    return Err(err);
                }
            };
            slot.name = info.name.clone();
            slot.model = Some(loaded);
            self.refresh_active_snapshot(slot);
        }
        let name = slot.name.clone();
        Ok((slot.model.as_ref().unwrap(), name))
    }
}

/// Garante que requisições canceladas/abortadas ENQUANTO aguardam na fila (`ready_rx.await`)
/// sinalizem `cancel = true` imediatamente, evitando desperdício de GPU após o cliente desconectar.
struct PendingCancelGuard {
    cancel: Arc<AtomicBool>,
    state: Arc<AppState>,
    armed: bool,
}

impl PendingCancelGuard {
    fn new(cancel: Arc<AtomicBool>, state: Arc<AppState>) -> Self {
        Self {
            cancel,
            state,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingCancelGuard {
    fn drop(&mut self) {
        if self.armed && !self.cancel.swap(true, Ordering::Relaxed) {
            self.state.metrics.cancelled_total.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Wrapper de stream que dispara `cancel = true` imediatamente se o cliente fechar a conexão HTTP (ou clicar Parar).
struct CancelOnDropStreamGlobal<T> {
    inner: UnboundedReceiverStream<T>,
    cancel: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    state: Arc<AppState>,
}

// Mark the worker finished on every exit, including errors and panics. Dropping
// the sender also wakes the heartbeat so it cannot keep the response open.
struct ChatStreamCompletion {
    finished: Arc<AtomicBool>,
    _signal: watch::Sender<()>,
}

impl Drop for ChatStreamCompletion {
    fn drop(&mut self) {
        self.finished.store(true, Ordering::Relaxed);
    }
}

fn send_chat_stream_error(tx: &mpsc::UnboundedSender<String>, code: StatusCode, message: String) {
    let _ = tx.send(json!({
        "error": { "message": message, "status": code.as_u16() },
        "done": true
    }).to_string() + "\n");
}

fn spawn_chat_heartbeat(
    tx: mpsc::UnboundedSender<String>,
    model: String,
    cancel: Arc<AtomicBool>,
    mut completion: watch::Receiver<()>,
    interval: std::time::Duration,
) {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.tick().await;
        loop {
            tokio::select! {
                _ = completion.changed() => break,
                _ = tx.closed() => break,
                _ = ticker.tick() => {
                    if cancel.load(Ordering::Relaxed) ||
                        tx.send(json!({
                            "model": model, "message": {"role": "assistant", "content": ""},
                            "done": false, "heartbeat": true
                        }).to_string() + "\n").is_err() {
                        break;
                    }
                }
            }
        }
    });
}

impl<T> Stream for CancelOnDropStreamGlobal<T> {
    type Item = std::result::Result<T, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(item)) => Poll::Ready(Some(Ok(item))),
            Poll::Ready(None) => {
                self.finished.store(true, Ordering::Relaxed);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<T> Drop for CancelOnDropStreamGlobal<T> {
    fn drop(&mut self) {
        if !self.finished.load(Ordering::Relaxed) {
            if !self.cancel.swap(true, Ordering::Relaxed) {
                self.state.metrics.cancelled_total.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

struct InFlightGuard {
    _permit: OwnedSemaphorePermit,
    state: Arc<AppState>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.state.metrics.queue_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

fn acquire_queue_slot(state: &Arc<AppState>) -> std::result::Result<InFlightGuard, Response> {
    match Arc::clone(&state.queue_sem).try_acquire_owned() {
        Ok(permit) => {
            state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
            state.metrics.queue_in_flight.fetch_add(1, Ordering::Relaxed);
            Ok(InFlightGuard {
                _permit: permit,
                state: Arc::clone(state),
            })
        }
        Err(_) => {
            state.metrics.queue_rejected_total.fetch_add(1, Ordering::Relaxed);
            Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": format!("Servidor ocupado: limite de fila atingido ({} requisições)", state.cfg.max_queue),
                        "type": "server_busy"
                    }
                })),
            )
                .into_response())
        }
    }
}

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);
static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id() -> String {
    let seq = TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_tensx_{:08x}", seq)
}

fn next_completion_id() -> String {
    let seq = COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-tensx-{:08x}", seq)
}

fn unix_timestamp_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub images: Option<Vec<String>>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    #[allow(dead_code)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub thinking: Option<String>,
}

impl ChatMessage {
    pub(crate) fn content_text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| {
                    if p.get("type").and_then(|t| t.as_str()) == Some("text") || p.get("text").is_some() {
                        p.get("text").and_then(|t| t.as_str())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join(""),
            Some(other) => other.to_string(),
        }
    }

    pub(crate) fn image_sources(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(imgs) = &self.images {
            for s in imgs {
                if !s.trim().is_empty() {
                    out.push(s.clone());
                }
            }
        }
        if let Some(Value::Array(parts)) = &self.content {
            for p in parts {
                if p.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                    if let Some(url) = p.get("image_url").and_then(|u| u.get("url")).and_then(|s| s.as_str()) {
                        out.push(url.to_string());
                    } else if let Some(url) = p.get("image_url").and_then(|s| s.as_str()) {
                        out.push(url.to_string());
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateReq {
    model: Option<String>,
    prompt: String,
    #[serde(default = "default_true")]
    stream: bool,
    #[serde(default)]
    options: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default = "default_true")]
    stream: bool,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    tensx_context: Option<ContextOptions>,
    #[serde(default)]
    options: Option<Value>,
}

fn ollama_json_mode(format: Option<&Value>) -> Result<bool, &'static str> {
    match format {
        None | Some(Value::Null) => Ok(false),
        Some(Value::String(s)) if s == "json" => Ok(true),
        _ => Err("format deve ser \"json\"; schemas ainda não são suportados neste endpoint"),
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiChatReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tensx_context: Option<ContextOptions>,
    /// Solicita ao stream interno o texto final decodificado integralmente.
    #[serde(default)]
    tensx_final_content: bool,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stream_options: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Debug, Serialize)]
struct TagModel {
    name: String,
    model: String,
    size: u64,
    details: Value,
}

fn default_true() -> bool {
    true
}

fn parse_json_lenient<T: for<'de> Deserialize<'de>>(body: &Bytes) -> std::result::Result<T, Response> {
    serde_json::from_slice::<T>(body).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("JSON inválido: {}", e), "type": "invalid_request_error"}})),
        )
            .into_response()
    })
}

fn extract_stop_sequences(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Verifica se `text` contém alguma sequência de parada; se sim, retorna `(texto_cortado_antes_da_primeira_stop, true)`.
pub(crate) fn trim_stop_sequences(text: &str, stops: &[String]) -> (String, bool) {
    if stops.is_empty() {
        return (text.to_string(), false);
    }
    let mut earliest: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            earliest = Some(match earliest {
                Some(cur) => cur.min(pos),
                None => pos,
            });
        }
    }
    match earliest {
        Some(pos) => (text[..pos].to_string(), true),
        None => (text.to_string(), false),
    }
}

/// Extrai o próximo delta seguro em UTF-8 durante streaming token-a-token:
/// - Retém bytes UTF-8 incompletos (`\u{FFFD}`, ex.: emojis 4-byte divididos entre 2 tokens BPE) até o próximo token completar o caractere;
/// - Retém prefixos parciais de `stop` sequences;
/// - Nunca dá panic em fronteiras de bytes UTF-8.
pub(crate) fn next_safe_stream_delta<'a>(
    text: &'a str,
    emitted_len: &mut usize,
    stops: &[String],
    flush_all: bool,
) -> Option<&'a str> {
    let mut end = if flush_all {
        text.len()
    } else {
        let base = text.find('\u{FFFD}').unwrap_or(text.len());
        let hold = partial_stop_suffix_len(&text[..base], stops);
        base.saturating_sub(hold)
    };
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut start = (*emitted_len).min(end);
    while start < end && !text.is_char_boundary(start) {
        start += 1;
    }
    if end > start {
        *emitted_len = end;
        text.get(start..end)
    } else {
        None
    }
}

/// Comprimento do maior sufixo de `text` que pode ser o início de uma das `stops` (para reter delta seguro no streaming).
fn partial_stop_suffix_len(text: &str, stops: &[String]) -> usize {
    let mut max_keep = 0usize;
    for s in stops {
        let max_k = s.len().saturating_sub(1).min(text.len());
        for k in (1..=max_k).rev() {
            if text.is_char_boundary(text.len() - k) && s.is_char_boundary(k) && text.ends_with(&s[..k]) {
                max_keep = max_keep.max(k);
                break;
            }
        }
    }
    max_keep
}

fn parse_tool_arguments_value(raw: &Value) -> Value {
    match raw {
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::Object(Default::default())),
        other => other.clone(),
    }
}

fn lookup_param_schema_type<'a>(tools: Option<&'a [Value]>, fn_name: &str, param_name: &str) -> Option<&'a str> {
    let tools = tools?;
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        if f.get("name").and_then(|v| v.as_str()) == Some(fn_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get(param_name))
                .and_then(|schema| schema.get("type"))
                .and_then(|ty| ty.as_str());
        }
    }
    None
}

fn strip_single_protocol_newlines(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

// Mantém a ordem histórica dos objetos nos prompts das outras famílias.
fn sorted_prompt_json(value: &Value) -> String {
    let mut sorted = value.clone();
    sorted.sort_all_objects();
    sorted.to_string()
}

fn ministral_text(message: &ChatMessage) -> String {
    match &message.content {
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => message.content_text(),
    }
}

/// Formata mensagens + ferramentas no template oficial ChatML do Qwen3 ou Qwen4.
pub(crate) fn format_chat_prompt(
    family: &str,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    json_mode: bool,
) -> (String, bool) {
    if matches!(
        tensx_architectures::find(family).map(|a| a.chat_format),
        Some(tensx_architectures::ChatFormat::Mistral5)
    ) {
        let texts: Vec<String> = messages.iter().map(|m| m.content_text()).collect();
        let ml5_msgs: Vec<crate::mistral5_tools::Mistral5Message<'_>> = messages
            .iter()
            .zip(texts.iter())
            .map(|(m, text)| crate::mistral5_tools::Mistral5Message {
                role: m.role.as_str(),
                content: text.as_str(),
                reasoning: m.reasoning_content.as_deref().or(m.reasoning.as_deref()),
                tool_call_id: m.tool_call_id.as_deref(),
                tool_calls: m.tool_calls.as_deref().unwrap_or(&[]),
                image_count: m.image_sources().len(),
            })
            .collect();
        return crate::mistral5_tools::format_chat_prompt(&ml5_msgs, tools, enable_thinking, json_mode);
    }
    if matches!(
        tensx_architectures::find(family).map(|a| a.chat_format),
        Some(tensx_architectures::ChatFormat::KimiK25)
    ) {
        let texts: Vec<String> = messages.iter().map(|m| m.content_text()).collect();
        let kimi_msgs: Vec<crate::kimi_tools::KimiMessage<'_>> = messages
            .iter()
            .zip(texts.iter())
            .map(|(m, text)| crate::kimi_tools::KimiMessage {
                role: m.role.as_str(),
                name: m.name.as_deref(),
                content: text.as_str(),
                reasoning: m.reasoning_content.as_deref().or(m.reasoning.as_deref()),
                tool_call_id: m.tool_call_id.as_deref(),
                tool_calls: m.tool_calls.as_deref().unwrap_or(&[]),
                image_count: m.image_sources().len(),
            })
            .collect();
        return crate::kimi_tools::format_chat_prompt(&kimi_msgs, tools, enable_thinking, json_mode);
    }
    if matches!(
        tensx_architectures::find(family).map(|a| a.chat_format),
        Some(tensx_architectures::ChatFormat::DeepseekV41)
    ) {
        let texts: Vec<String> = messages.iter().map(|m| m.content_text()).collect();
        let ds_msgs: Vec<crate::deepseek_tools::DeepseekMessage<'_>> = messages
            .iter()
            .zip(texts.iter())
            .map(|(m, text)| crate::deepseek_tools::DeepseekMessage {
                role: m.role.as_str(),
                content: text.as_str(),
                reasoning: m.reasoning_content.as_deref().or(m.reasoning.as_deref()),
                tool_call_id: m.tool_call_id.as_deref(),
                tool_calls: m.tool_calls.as_deref().unwrap_or(&[]),
                image_count: m.image_sources().len(),
            })
            .collect();
        return crate::deepseek_tools::format_chat_prompt(&ds_msgs, tools, enable_thinking, json_mode);
    }
    if matches!(
        tensx_architectures::find(family).map(|a| a.chat_format),
        Some(tensx_architectures::ChatFormat::Mistral3)
    ) {
        let mut prompt = String::from("<s>");
        if json_mode {
            prompt.push_str("[SYSTEM_PROMPT]Return only valid JSON. Do not include Markdown fences or text outside JSON.[/SYSTEM_PROMPT]");
        }
        let available = tools.map(crate::mistral_tools::available_tools).unwrap_or_default();
        let mut tools_emitted = false;
        let mut img_counter = 0usize;
        let mut index = 0;
        while index < messages.len() {
            let message = &messages[index];
            let mut end = index + 1;
            if matches!(message.role.as_str(), "user" | "assistant") {
                while end < messages.len() && messages[end].role == message.role {
                    end += 1;
                }
            }
            let content = messages[index..end]
                .iter()
                .map(ministral_text)
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            match message.role.as_str() {
                "system" | "developer" => {
                    prompt.push_str("[SYSTEM_PROMPT]");
                    prompt.push_str(&content);
                    prompt.push_str("[/SYSTEM_PROMPT]");
                }
                "user" => {
                    if !tools_emitted {
                        prompt.push_str(&available);
                        tools_emitted = true;
                    }
                    prompt.push_str("[INST]");
                    for um in &messages[index..end] {
                        for _ in 0..um.image_sources().len() {
                            prompt.push_str(&format!("\u{E000}TENSX_IMG_{}\u{E001}", img_counter));
                            img_counter += 1;
                        }
                    }
                    prompt.push_str(&content);
                    prompt.push_str("[/INST]");
                }
                "assistant" => {
                    prompt.push_str(&content);
                    for call in messages[index..end]
                        .iter()
                        .filter_map(|m| m.tool_calls.as_ref())
                        .flatten()
                    {
                        let function = call.get("function").unwrap_or(call);
                        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                        prompt.push_str(crate::mistral_tools::CALL);
                        prompt.push_str(name);
                        prompt.push_str("[ARGS]");
                        match function.get("arguments") {
                            Some(Value::String(args)) if !args.is_empty() => prompt.push_str(args),
                            Some(args) if !args.is_null() && !args.is_string() => {
                                prompt.push_str(&crate::mistral_tools::template_json(args));
                            }
                            _ => prompt.push_str("{}"),
                        }
                    }
                    prompt.push_str("</s>");
                }
                "tool" => {
                    prompt.push_str("[TOOL_RESULTS]");
                    prompt.push_str(&content);
                    prompt.push_str("[/TOOL_RESULTS]");
                }
                _ => {}
            }
            index = end;
        }
        return (prompt, false);
    }
    let mut prompt = String::new();
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let is_qwen4 = match tensx_architectures::find(family).map(|a| a.chat_format) {
        Some(tensx_architectures::ChatFormat::Qwen4) => true,
        Some(tensx_architectures::ChatFormat::Qwen3) => false,
        Some(
            tensx_architectures::ChatFormat::Mistral3
            | tensx_architectures::ChatFormat::Mistral5
            | tensx_architectures::ChatFormat::KimiK25
            | tensx_architectures::ChatFormat::DeepseekV41,
        ) => unreachable!(),
        None => unreachable!("Executor sem formato de chat registrado: {family}"),
    };

    let mut start_idx = 0usize;
    if is_qwen4 {
        let effort = if enable_thinking { "high" } else { "off" };
        let mut sys = format!("Reasoning effort is set to {}.", effort);
        if let Some(first) = messages.first() {
            if first.role == "system" || first.role == "developer" {
                let extra = first.content_text();
                if !extra.trim().is_empty() {
                    sys.push_str("\n\n");
                    sys.push_str(&extra);
                }
                start_idx = 1;
            }
        }
        if json_mode {
            sys.push_str("\n\nReturn only valid JSON, without Markdown fences or text outside JSON.");
        }
        if has_tools {
            sys.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tools.unwrap() {
                sys.push_str(&sorted_prompt_json(t));
                sys.push('\n');
            }
            sys.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(&sys);
        prompt.push_str("<|im_end|>\n");
    } else if has_tools || json_mode {
        let mut sys = String::new();
        if let Some(first) = messages.first() {
            if first.role == "system" || first.role == "developer" {
                sys.push_str(&first.content_text());
                sys.push_str("\n\n");
                start_idx = 1;
            }
        }
        if json_mode {
            sys.push_str("Return only valid JSON, without Markdown fences or text outside JSON.\n\n");
        }
        if has_tools {
            sys.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tools.unwrap() {
                sys.push_str(&sorted_prompt_json(t));
                sys.push('\n');
            }
            sys.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(&sys);
        prompt.push_str("<|im_end|>\n");
    }

    let mut img_counter = 0usize;
    let slice = &messages[start_idx..];
    let mut i = 0usize;
    while i < slice.len() {
        let m = &slice[i];
        if m.role == "tool" {
            if is_qwen4 {
                prompt.push_str("<|im_start|>tool\n");
                let n_imgs = m.image_sources().len();
                for _ in 0..n_imgs {
                    prompt.push_str(&format!("\u{E000}TENSX_IMG_{}\u{E001}", img_counter));
                    img_counter += 1;
                }
                prompt.push_str(&m.content_text());
                prompt.push_str("\n<|im_end|>\n");
                i += 1;
            } else {
                // Qwen3 agrupa múltiplos `role: "tool"` consecutivos em um único turno `<|im_start|>user`
                prompt.push_str("<|im_start|>user\n");
                while i < slice.len() && slice[i].role == "tool" {
                    let tm = &slice[i];
                    prompt.push_str("<tool_response>\n");
                    let n_imgs = tm.image_sources().len();
                    for _ in 0..n_imgs {
                        prompt.push_str(&format!("\u{E000}TENSX_IMG_{}\u{E001}", img_counter));
                        img_counter += 1;
                    }
                    prompt.push_str(&tm.content_text());
                    prompt.push_str("\n</tool_response>");
                    i += 1;
                    if i < slice.len() && slice[i].role == "tool" {
                        prompt.push('\n');
                    }
                }
                prompt.push_str("<|im_end|>\n");
            }
            continue;
        }

        let role_name = if m.role == "developer" { "system" } else { m.role.as_str() };
        prompt.push_str("<|im_start|>");
        prompt.push_str(role_name);
        prompt.push('\n');

        let n_imgs = m.image_sources().len();
        for _ in 0..n_imgs {
            prompt.push_str(&format!("\u{E000}TENSX_IMG_{}\u{E001}", img_counter));
            img_counter += 1;
        }

        if is_qwen4 && role_name == "assistant" {
            let reason = m
                .reasoning_content
                .as_deref()
                .or(m.reasoning.as_deref())
                .or(m.thinking.as_deref())
                .unwrap_or("")
                .trim();
            prompt.push_str("<think>");
            if !reason.is_empty() {
                prompt.push_str(reason);
            }
            prompt.push_str("</think>");
        }

        let text = m.content_text();
        prompt.push_str(&text);

        if let Some(tcs) = &m.tool_calls {
            let mut need_nl = !text.is_empty();
            for tc in tcs {
                let f = tc.get("function").unwrap_or(tc);
                let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if name.is_empty() {
                    continue;
                }
                let mut args = f
                    .get("arguments")
                    .map(parse_tool_arguments_value)
                    .unwrap_or_else(|| json!({}));
                args.sort_all_objects();
                if need_nl {
                    prompt.push('\n');
                }
                if is_qwen4 {
                    prompt.push_str("<tool_call>\n<function=");
                    prompt.push_str(name);
                    prompt.push_str(">\n");
                    if let Some(obj) = args.as_object() {
                        for (k, v) in obj {
                            prompt.push_str("<parameter=");
                            prompt.push_str(k);
                            prompt.push_str(">\n");
                            match v {
                                Value::String(s) => prompt.push_str(s),
                                other => prompt.push_str(&other.to_string()),
                            }
                            prompt.push_str("\n</parameter>\n");
                        }
                    }
                    prompt.push_str("</function>\n</tool_call>");
                } else {
                    prompt.push_str("<tool_call>\n");
                    prompt.push_str(&sorted_prompt_json(&json!({"name": name, "arguments": args})));
                    prompt.push_str("\n</tool_call>");
                }
                need_nl = true;
            }
        }
        prompt.push_str("<|im_end|>\n");
        i += 1;
    }

    let started_inside_think = if is_qwen4 {
        if enable_thinking {
            prompt.push_str("<|im_start|>assistant\n<think>");
            true
        } else {
            prompt.push_str("<|im_start|>assistant\n<think></think>");
            false
        }
    } else if !enable_thinking {
        prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n");
        false
    } else {
        prompt.push_str("<|im_start|>assistant\n");
        false
    };
    (prompt, started_inside_think)
}

fn apply_ministral_system(
    prompt: &mut String,
    messages: &[ChatMessage],
    reasoning: Option<&str>,
    default: Option<&tensx_model::ministral::DefaultSystemTemplate>,
) {
    const SYSTEM: &str = "<s>[SYSTEM_PROMPT]";
    if let Some(system) = reasoning {
        if prompt.starts_with(SYSTEM) {
            prompt.insert_str(SYSTEM.len(), &format!("{system}\n\n"));
        } else {
            prompt.insert_str("<s>".len(), &format!("[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]"));
        }
    } else if let Some(template) = default {
        if messages.first().is_some_and(|m| m.role != "system" && m.role != "developer") {
            let today = chrono::Local::now().date_naive();
            let yesterday = today.pred_opt().unwrap_or(today);
            let system = template.render(&today.to_string(), &yesterday.to_string());
            if prompt.starts_with(SYSTEM) {
                prompt.insert_str(SYSTEM.len(), &format!("{system}\n\n"));
            } else {
                prompt.insert_str("<s>".len(), &format!("[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]"));
            }
        }
    }
}

fn format_validated_chat_prompt(
    model: &AnyTensxModel,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    thinking: bool,
    json_mode: bool,
) -> Result<(String, bool)> {
    if model.family() == "mistral3" {
        for call in messages.iter().filter_map(|m| m.tool_calls.as_ref()).flatten() {
            let function = call.get("function").unwrap_or(call);
            let name = function.get("name").and_then(Value::as_str).unwrap_or("");
            let args = function.get("arguments").map(parse_tool_arguments_value).unwrap_or_else(|| json!({}));
            if name.is_empty() || !args.is_object()
                || function.get("arguments").and_then(Value::as_str)
                    .is_some_and(|s| serde_json::from_str::<Value>(s).is_err()) {
                bail!("Histórico de ferramenta Ministral inválido");
            }
        }
    }
    let (mut prompt, started_think) = format_chat_prompt(
        model.family(),
        messages,
        tools,
        thinking,
        json_mode,
    );
    apply_ministral_system(&mut prompt, messages, model.mistral_reasoning_system(), model.mistral_default_system());
    Ok((prompt, started_think))
}

fn strip_stop_tags(s: &str) -> String {
    s.replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
        .replace("<|im_start|>", "")
        .replace("<｜end▁of▁sentence｜>", "")
        .replace("[EOS]", "")
        .replace("[EOT]", "")
}

fn split_thinking(raw: &str, started_inside_think: bool) -> (String, String) {
    let s = strip_stop_tags(raw);
    if let Some(start) = s.find("[THINK]") {
        let before = &s[..start];
        let after = &s[start + "[THINK]".len()..];
        if let Some(end) = after.find("[/THINK]") {
            return (
                after[..end].trim().to_string(),
                format!("{before}{}", &after[end + "[/THINK]".len()..]).trim_start().to_string(),
            );
        }
        let tag = vec!["[/THINK]".to_string()];
        let keep = after.len() - partial_stop_suffix_len(after, &tag);
        return (after[..keep].trim().to_string(), before.trim().to_string());
    }
    let tag = vec!["[THINK]".to_string()];
    let keep = s.len() - partial_stop_suffix_len(&s, &tag);
    if keep < s.len() {
        return (String::new(), s[..keep].to_string());
    }
    if started_inside_think {
        if let Some(end) = s.find("</think>") {
            let think = s[..end].trim().to_string();
            let content = s[end + "</think>".len()..].trim_start().to_string();
            return (think, content);
        }
        return (s.trim().to_string(), String::new());
    }
    if let Some(start) = s.find("<think>") {
        let before = &s[..start];
        let after = &s[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            let think = after[..end].trim().to_string();
            let rest = format!("{}{}", before, &after[end + "</think>".len()..]);
            return (think, rest.trim_start().to_string());
        }
        return (after.trim().to_string(), before.trim().to_string());
    }
    (String::new(), s)
}

/// Retorna a porção de `content` anterior ao início de um bloco `<tool_call>` (com holdback para prefixo parcial),
/// impedindo vazamento de XML/JSON bruto para `delta.content` quando `tools` está ativo.
fn streamable_content_before_tool_call(s: &str, tools_enabled: bool, is_final: bool) -> &str {
    if !tools_enabled {
        return s;
    }
    if let Some(pos) = s.find("<tool_call>") {
        return &s[..pos];
    }
    if is_final {
        return s;
    }
    const TAG: &str = "<tool_call>";
    let max_hold = s.len().min(TAG.len() - 1);
    for len in (1..=max_hold).rev() {
        let start = s.len() - len;
        if s.is_char_boundary(start) && TAG.starts_with(&s[start..]) {
            return &s[..start];
        }
    }
    s
}

fn parse_qwen_tool_calls(raw: &str, tools: Option<&[Value]>) -> (String, Vec<Value>, Vec<Value>) {
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    if !has_tools {
        return (raw.trim().to_string(), Vec::new(), Vec::new());
    }

    let mut clean = String::new();
    let mut openai_calls = Vec::new();
    let mut ollama_calls = Vec::new();
    let mut rest = raw;

    let mut push_call = |name: String, args: Value| {
        if name.trim().is_empty() {
            return;
        }
        let args_obj = parse_tool_arguments_value(&args);
        openai_calls.push(json!({
            "id": next_tool_call_id(),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args_obj.to_string()
            }
        }));
        ollama_calls.push(json!({
            "function": {
                "name": name,
                "arguments": args_obj
            }
        }));
    };

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = after[..end].trim();
            if body.starts_with("<function=") {
                // Formato XML nativo do Qwen4 (somente dentro de <tool_call>...</tool_call>)
                let mut r = body;
                let mut parsed_any = false;
                while let Some(fstart) = r.find("<function=") {
                    let after_tag = &r[fstart + "<function=".len()..];
                    let Some(gt) = after_tag.find('>') else { break };
                    let fname = after_tag[..gt].trim().to_string();
                    let body_start = &after_tag[gt + 1..];
                    let Some(fend) = body_start.find("\n</function>").or_else(|| body_start.find("</function>")) else {
                        break;
                    };
                    let fbody = &body_start[..fend];
                    let mut map = serde_json::Map::new();
                    let mut pr = fbody;
                    while let Some(ps) = pr.find("<parameter=") {
                        let pa = &pr[ps + "<parameter=".len()..];
                        let Some(pgt) = pa.find('>') else { break };
                        let pname = pa[..pgt].trim().to_string();
                        let pval_start = &pa[pgt + 1..];
                        let pend = pval_start
                            .find("\n</parameter>")
                            .map(|p| (p, p + "\n</parameter>".len()))
                            .or_else(|| pval_start.find("</parameter>").map(|p| (p, p + "</parameter>".len())));
                        let Some((val_end, next_off)) = pend else { break };
                        let pval_str = strip_single_protocol_newlines(&pval_start[..val_end]);
                        let schema_ty = lookup_param_schema_type(tools, &fname, &pname);
                        let pval = if schema_ty == Some("string") {
                            Value::String(pval_str.to_string())
                        } else {
                            serde_json::from_str::<Value>(pval_str.trim())
                                .unwrap_or_else(|_| Value::String(pval_str.to_string()))
                        };
                        map.insert(pname, pval);
                        pr = &pval_start[next_off..];
                    }
                    push_call(fname, Value::Object(map));
                    parsed_any = true;
                    let advance = if body_start[fend..].starts_with("\n</function>") {
                        fend + "\n</function>".len()
                    } else {
                        fend + "</function>".len()
                    };
                    r = &body_start[advance..];
                }
                if !parsed_any {
                    clean.push_str(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]);
                }
            } else if let Ok(parsed) = serde_json::from_str::<Value>(body) {
                let name = parsed.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let args = parsed.get("arguments").cloned().unwrap_or_else(|| json!({}));
                push_call(name, args);
            } else {
                // Bloco inválido: preserva texto em vez de descartar silenciosamente
                clean.push_str(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]);
            }
            rest = &after[end + "</tool_call>".len()..];
        } else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);

    (clean.trim().to_string(), openai_calls, ollama_calls)
}

fn parse_tool_calls_for_family(
    family: &str, raw: &str, tools: Option<&[Value]>,
) -> (String, Vec<Value>, Vec<Value>) {
    let wrap = |text: &str, calls: Vec<(String, Value)>| {
        let mut openai = Vec::new();
        let mut ollama = Vec::new();
        for (name, args) in calls {
            openai.push(json!({"id": next_tool_call_id(), "type": "function",
                "function": {"name": name, "arguments": args.to_string()}}));
            ollama.push(json!({"function": {"name": name, "arguments": args}}));
        }
        (text.to_string(), openai, ollama)
    };
    match tensx_architectures::find(family).map(|a| a.chat_format) {
        Some(tensx_architectures::ChatFormat::Mistral3) => {
            let (text, calls) = crate::mistral_tools::parse(raw, tools);
            wrap(text, calls)
        }
        Some(tensx_architectures::ChatFormat::Mistral5) => {
            let (text, calls) = crate::mistral5_tools::parse(raw, tools);
            wrap(text, calls)
        }
        Some(tensx_architectures::ChatFormat::KimiK25) => {
            let (text, calls) = crate::kimi_tools::parse(raw, tools);
            wrap(text, calls)
        }
        Some(tensx_architectures::ChatFormat::DeepseekV41) => {
            let (text, calls) = crate::deepseek_tools::parse(raw, tools);
            wrap(text, calls)
        }
        _ => parse_qwen_tool_calls(raw, tools),
    }
}

fn streamable_for_family<'a>(family: &str, text: &'a str, tools: bool, final_chunk: bool) -> &'a str {
    if !tools {
        return text;
    }
    match tensx_architectures::find(family).map(|a| a.chat_format) {
        Some(tensx_architectures::ChatFormat::Mistral3) => {
            crate::mistral_tools::streamable(text, final_chunk)
        }
        Some(tensx_architectures::ChatFormat::Mistral5) => {
            crate::mistral5_tools::streamable(text, final_chunk)
        }
        Some(tensx_architectures::ChatFormat::KimiK25) => {
            crate::kimi_tools::streamable(text, final_chunk)
        }
        Some(tensx_architectures::ChatFormat::DeepseekV41) => {
            crate::deepseek_tools::streamable(text, final_chunk)
        }
        _ => streamable_content_before_tool_call(text, tools, final_chunk),
    }
}

fn extract_num_predict(options: &Option<Value>, default_val: usize) -> usize {
    options
        .as_ref()
        .and_then(|o| o.get("num_predict"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default_val)
}

fn extract_sampling_ollama(options: &Option<Value>) -> SamplingParams {
    let mut p = SamplingParams::greedy();
    if let Some(o) = options {
        if let Some(v) = o.get("temperature").and_then(|x| x.as_f64()) {
            p.temperature = v as f32;
        }
        if let Some(v) = o.get("top_p").and_then(|x| x.as_f64()) {
            p.top_p = v as f32;
        }
        if let Some(v) = o.get("top_k").and_then(|x| x.as_u64()) {
            p.top_k = v as usize;
        }
        if let Some(v) = o.get("min_p").and_then(|x| x.as_f64()) {
            p.min_p = v as f32;
        }
        if let Some(v) = o.get("presence_penalty").and_then(|x| x.as_f64()) {
            p.presence_penalty = v as f32;
        }
        if let Some(v) = o
            .get("repeat_penalty")
            .or_else(|| o.get("repetition_penalty"))
            .and_then(|x| x.as_f64())
        {
            p.repetition_penalty = v as f32;
        }
        if let Some(v) = o.get("seed").and_then(|x| x.as_u64()) {
            p.seed = v;
        }
    }
    p
}

fn extract_sampling_openai(req: &OpenAiChatReq) -> SamplingParams {
    let mut p = SamplingParams::greedy();
    if let Some(v) = req.temperature {
        p.temperature = v;
    }
    if let Some(v) = req.top_p {
        p.top_p = v;
    }
    if let Some(v) = req.top_k {
        p.top_k = v;
    }
    if let Some(v) = req.min_p {
        p.min_p = v;
    }
    if let Some(v) = req.presence_penalty {
        p.presence_penalty = v;
    }
    if let Some(v) = req.repetition_penalty {
        p.repetition_penalty = v;
    }
    if let Some(v) = req.seed {
        p.seed = v;
    }
    p
}

/// Tokeniza o prompt e codifica imagens com grade `(grid_h, grid_w)` para 3D M-RoPE oficial.
fn encode_prompt_and_images(
    model: &AnyTensxModel,
    prompt: &str,
    image_sources: &[String],
) -> Result<(Vec<u32>, Vec<Vec<u16>>, Vec<(usize, usize)>)> {
    if image_sources.is_empty() {
        let enc = model
            .tokenizer()
            .encode(prompt, false)
            .map_err(|e| anyhow!("{}", e))?;
        return Ok((enc.get_ids().to_vec(), Vec::new(), Vec::new()));
    }
    let mut all_embeds: Vec<Vec<u16>> = Vec::new();
    let mut img_counts: Vec<usize> = Vec::with_capacity(image_sources.len());
    let mut img_grids: Vec<(usize, usize)> = Vec::with_capacity(image_sources.len());
    for src in image_sources {
        let raw = decode_image_source(src)?;
        let (embeds, gh, gw) = model.encode_image_bytes_with_grid(&raw)?;
        img_counts.push(embeds.len());
        img_grids.push((gh, gw));
        all_embeds.extend(embeds);
    }

    let mut ids: Vec<u32> = Vec::new();
    let mut rest = prompt;
    for (idx, &count) in img_counts.iter().enumerate() {
        let marker = format!("\u{E000}TENSX_IMG_{}\u{E001}", idx);
        if let Some(pos) = rest.find(&marker) {
            let before = &rest[..pos];
            if !before.is_empty() {
                let enc = model
                    .tokenizer()
                    .encode(before, false)
                    .map_err(|e| anyhow!("{}", e))?;
                ids.extend_from_slice(enc.get_ids());
            }
            let (gh, gw) = img_grids[idx];
            ids.extend(model.expand_image_placeholder_ids(count, gh, gw));
            rest = &rest[pos + marker.len()..];
        }
    }
    if !rest.is_empty() {
        let enc = model
            .tokenizer()
            .encode(rest, false)
            .map_err(|e| anyhow!("{}", e))?;
        ids.extend_from_slice(enc.get_ids());
    }
    Ok((ids, all_embeds, img_grids))
}

// Inference clients may supply image bytes, but cannot read server-local paths.
fn restrict_image_sources(cfg: &ServerConfig, mut sources: Vec<String>) -> Vec<String> {
    if cfg.inference_only {
        for source in &mut sources {
            let trimmed = source.trim();
            if !trimmed.starts_with("data:") {
                *source = format!("data:;base64,{}", trimmed);
            }
        }
    }
    sources
}

fn check_context_limit(prompt_len: usize, max_seq: usize) -> std::result::Result<(), (StatusCode, String)> {
    if prompt_len >= max_seq {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "Contexto excedido: o prompt tem {} tokens, mas o limite configurado é max_seq={}.",
                prompt_len, max_seq
            ),
        ));
    }
    Ok(())
}

fn validate_output_budget(cfg: &ServerConfig, requested: usize) -> Option<Response> {
    if cfg.inference_only && (requested == 0 || requested >= cfg.max_seq) {
        return Some((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "Limite de geração fora do contexto configurado"}})),
        ).into_response());
    }
    None
}

fn default_output_budget(cfg: &ServerConfig, default: usize) -> usize {
    if cfg.inference_only { default.min(cfg.max_seq.saturating_sub(1)) } else { default }
}

async fn local_studio_origin_guard(
    State(state): State<Arc<AppState>>,
    req: axum::http::Request<axum::body::Body>,
    next: Next,
) -> Response {
    let configured = state.cfg.host.trim_matches(['[', ']']);
    let wildcard = matches!(configured, "0.0.0.0" | "::");
    let allowed = crate::remote_access::browser_origin_allowed(req.headers(), |host| {
        let host = host.trim_matches(['[', ']']);
        host.eq_ignore_ascii_case("localhost")
            || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
            || (!wildcard && host.eq_ignore_ascii_case(configured))
            || (wildcard && host.parse::<std::net::IpAddr>().is_ok())
    });
    if !allowed {
        return (StatusCode::FORBIDDEN, Json(json!({"error": "Origem não autorizada."}))).into_response();
    }
    let sensitive = req.uri().path().starts_with("/api/studio/remote/");
    let mut response = next.run(req).await;
    if sensitive { response.headers_mut().insert(header::CACHE_CONTROL, "no-store".parse().unwrap()); }
    response.headers_mut().insert("x-frame-options", "DENY".parse().unwrap());
    response.headers_mut().insert("x-content-type-options", "nosniff".parse().unwrap());
    response
}

async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    req: axum::http::Request<axum::body::Body>,
    next: Next,
) -> Response {
    // The remote listener has already authenticated this device's session.
    if req.extensions().get::<crate::remote_access::RemoteSessionGuard>().is_some_and(|g| g.valid()) {
        return next.run(req).await;
    }
    if req.uri().path() == "/api/studio/auth/login" && req.method() == Method::POST
        || state.local_auth.valid(req.headers()) {
        return next.run(req).await;
    }
    let Some(expected) = &state.cfg.api_key else {
        return next.run(req).await;
    };
    let path = req.uri().path();
    if req.method() == Method::OPTIONS
        || path == "/"
        || path == "/health"
        || path == "/icon.svg"
        || path == "/icon-192.png"
        || path == "/icon-512.png"
        || path == "/apple-touch-icon.png"
        || path == "/manifest.json"
        || path == "/sw.js"
    {
        return next.run(req).await;
    }
    let bearer_ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .is_some_and(|tok| tok == expected);
    let xkey_ok = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|tok| tok == expected);
    let ws_query_ok = path.ends_with("/ws")
        && req.uri().query().is_some_and(|q| {
            q.split('&').any(|kv| {
                let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
                (k == "token" || k == "api_key") && v == expected
            })
        });
    if bearer_ok || xkey_ok || ws_query_ok {
        next.run(req).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "API key inválida ou ausente", "type": "authentication_error"}})),
        )
            .into_response()
    }
}

#[cfg(feature = "bundled-studio")]
static CHAT_UI_GZIP_ETAG: OnceLock<(Vec<u8>, String)> = OnceLock::new();
static ICON_SVG_ETAG: OnceLock<String> = OnceLock::new();
static ICON_192_ETAG: OnceLock<String> = OnceLock::new();
static ICON_512_ETAG: OnceLock<String> = OnceLock::new();
static MANIFEST_ASSET: OnceLock<(Vec<u8>, String)> = OnceLock::new();

fn compute_short_etag(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    format!("\"{}\"", hex::encode(&digest[..8]))
}

#[cfg(feature = "bundled-studio")]
fn chat_ui_gzip_and_etag() -> &'static (Vec<u8>, String) {
    CHAT_UI_GZIP_ETAG.get_or_init(|| {
        let raw = crate::studio_ui::html().as_bytes();
        let etag = compute_short_etag(raw);
        let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 4), Compression::best());
        let gz = if enc.write_all(raw).is_ok() {
            enc.finish().unwrap_or_default()
        } else {
            Vec::new()
        };
        (gz, etag)
    })
}

fn accepts_gzip(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ae| ae.to_ascii_lowercase().contains("gzip"))
}

fn if_none_match_matches(headers: &HeaderMap, etag: &str) -> bool {
    headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            raw.split(',').any(|part| {
                let candidate = part.trim().strip_prefix("W/").unwrap_or(part.trim());
                candidate == "*" || candidate == etag
            })
        })
}

fn static_asset_response(
    headers: &HeaderMap,
    content_type: &'static str,
    bytes: &'static [u8],
    etag: &str,
    cache_control: &'static str,
) -> Response {
    let etag_val = HeaderValue::from_str(etag).unwrap_or_else(|_| HeaderValue::from_static("\"tensx\""));
    if if_none_match_matches(headers, etag) {
        return (
            StatusCode::NOT_MODIFIED,
            [
                (header::ETAG, etag_val),
                (header::CACHE_CONTROL, HeaderValue::from_static(cache_control)),
            ],
        )
            .into_response();
    }
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static(content_type)),
            (header::CACHE_CONTROL, HeaderValue::from_static(cache_control)),
            (header::ETAG, etag_val),
        ],
        Bytes::from_static(bytes),
    )
        .into_response()
}

fn json_response_maybe_gzip<T: Serialize>(headers: &HeaderMap, value: &T) -> Response {
    let raw = match serde_json::to_vec(value) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("Erro ao serializar JSON: {}", e) })),
            )
                .into_response();
        }
    };
    if accepts_gzip(headers) && raw.len() > 4096 {
        let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 3), Compression::fast());
        if enc.write_all(&raw).is_ok() {
            if let Ok(gz) = enc.finish() {
                if gz.len() < raw.len() {
                    return (
                        StatusCode::OK,
                        [
                            (header::CONTENT_TYPE, HeaderValue::from_static("application/json")),
                            (header::CONTENT_ENCODING, HeaderValue::from_static("gzip")),
                            (header::VARY, HeaderValue::from_static("Accept-Encoding")),
                        ],
                        gz,
                    )
                        .into_response();
                }
            }
        }
    }
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/json")),
            (header::VARY, HeaderValue::from_static("Accept-Encoding")),
        ],
        raw,
    )
        .into_response()
}

async fn icon_svg_handler(headers: HeaderMap) -> Response {
    let etag = ICON_SVG_ETAG.get_or_init(|| compute_short_etag(STUDIO_ICON_SVG.as_bytes()));
    static_asset_response(
        &headers,
        "image/svg+xml; charset=utf-8",
        STUDIO_ICON_SVG.as_bytes(),
        etag,
        "public, max-age=86400",
    )
}

async fn icon_192_handler(headers: HeaderMap) -> Response {
    let etag = ICON_192_ETAG.get_or_init(|| compute_short_etag(STUDIO_ICON_192_PNG));
    static_asset_response(
        &headers,
        "image/png",
        STUDIO_ICON_192_PNG,
        etag,
        "public, max-age=86400",
    )
}

async fn icon_512_handler(headers: HeaderMap) -> Response {
    let etag = ICON_512_ETAG.get_or_init(|| compute_short_etag(STUDIO_ICON_512_PNG));
    static_asset_response(
        &headers,
        "image/png",
        STUDIO_ICON_512_PNG,
        etag,
        "public, max-age=86400",
    )
}

async fn sw_js_handler() -> Response {
    (
        [
            (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::HeaderName::from_static("service-worker-allowed"), "/"),
        ],
        PWA_SW_JS,
    )
        .into_response()
}

async fn manifest_json_handler(headers: HeaderMap) -> Response {
    let (bytes, etag) = MANIFEST_ASSET.get_or_init(|| {
        let body = json!({
            "id": "/",
            "name": "TensX Studio",
            "short_name": "TensX Studio",
            "description": "Motor nativo Rust + CUDA BF16 sem perdas, Agente Local, Navegador Interno, MCPs e Controle Remoto",
            "start_url": "/",
            "scope": "/",
            "display": "standalone",
            "display_override": ["window-controls-overlay", "standalone"],
            "orientation": "any",
            "background_color": "#070709",
            "theme_color": "#070709",
            "categories": ["developer", "productivity", "utilities"],
            "icons": [
                {
                    "src": "/icon-192.png?v=2.2.0",
                    "sizes": "192x192",
                    "type": "image/png",
                    "purpose": "any"
                },
                {
                    "src": "/icon-192.png?v=2.2.0",
                    "sizes": "192x192",
                    "type": "image/png",
                    "purpose": "maskable"
                },
                {
                    "src": "/icon-512.png?v=2.2.0",
                    "sizes": "512x512",
                    "type": "image/png",
                    "purpose": "any"
                },
                {
                    "src": "/icon-512.png?v=2.2.0",
                    "sizes": "512x512",
                    "type": "image/png",
                    "purpose": "maskable"
                },
                {
                    "src": "/icon.svg?v=2.2.0",
                    "sizes": "any",
                    "type": "image/svg+xml",
                    "purpose": "any"
                }
            ]
        });
        let raw = body.to_string().into_bytes();
        let etag = compute_short_etag(&raw);
        (raw, etag)
    });
    static_asset_response(
        &headers,
        "application/manifest+json; charset=utf-8",
        bytes.as_slice(),
        etag,
        "public, max-age=86400",
    )
}

/// Rota raiz `GET /`: navegador recebe Chat Web embutido (Gzip pré-computado + ETag/304); clientes Ollama/curl recebem "Ollama is running".
async fn root_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let wants_html = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("text/html"));
    if !wants_html {
        return "Ollama is running".into_response();
    }
    if state.cfg.headless || !crate::components::studio_available() {
        return (StatusCode::NOT_FOUND, "TensX Studio não instalado ou desativado").into_response();
    }
    if let Some(html) = crate::components::external_studio_html() {
        let etag = compute_short_etag(html.as_bytes());
        if if_none_match_matches(&headers, &etag) {
            return (StatusCode::NOT_MODIFIED, [(header::ETAG, etag)]).into_response();
        }
        return ([(header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache")], html).into_response();
    }
    #[cfg(feature = "bundled-studio")]
    {
    let (gz_bytes, etag) = chat_ui_gzip_and_etag();
    let etag_val = HeaderValue::from_str(etag).unwrap_or_else(|_| HeaderValue::from_static("\"tensx-ui\""));
    if if_none_match_matches(&headers, etag) {
        return (
            StatusCode::NOT_MODIFIED,
            [
                (header::ETAG, etag_val),
                (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
                (header::VARY, HeaderValue::from_static("Accept-Encoding")),
            ],
        )
            .into_response();
    }
    if accepts_gzip(&headers) && !gz_bytes.is_empty() {
        return (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
                (header::CONTENT_ENCODING, HeaderValue::from_static("gzip")),
                (header::VARY, HeaderValue::from_static("Accept-Encoding")),
                (header::ETAG, etag_val),
                (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
            ],
            Bytes::from_static(gz_bytes.as_slice()),
        )
            .into_response();
    }
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (header::VARY, HeaderValue::from_static("Accept-Encoding")),
            (header::ETAG, etag_val),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        crate::studio_ui::html(),
    )
        .into_response()
    }
    #[cfg(not(feature = "bundled-studio"))]
    (StatusCode::NOT_FOUND, "Studio indisponível").into_response()
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    let snap = state.snapshot_active();
    let (active_name, max_seq, gpu_name, metrics) = (snap.name, snap.max_seq, snap.gpu_name, snap.metrics);
    let available: Vec<String> = state
        .catalog
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .keys()
        .cloned()
        .collect();
    let storage_stats = state.db.stats().ok();
    Json(json!({
        "status": "ok",
        "local_voice_transcription": crate::agent_tools::faster_whisper_configured(),
        "harness_version": 1,
        "version": CURRENT_VERSION,
        "gpu_name": gpu_name,
        "active_model": active_name,
        "loaded": snap.loaded,
        "available_models": available,
        "max_seq": max_seq,
        "spec_k": state.cfg.spec_k,
        "queue_in_flight": state.metrics.queue_in_flight.load(Ordering::Relaxed),
        "queue_max": state.cfg.max_queue,
        "vram_free_mb": (metrics.vram_free_bytes as f64 / (1024.0 * 1024.0)).round(),
        "vram_total_mb": (metrics.vram_total_bytes as f64 / (1024.0 * 1024.0)).round(),
        "uptime_seconds": state.metrics.started_at.elapsed().as_secs(),
        "storage": storage_stats
    }))
}

// ---------- TensX Studio SQLite Persistence API ----------

async fn studio_list_conversations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let db = Arc::clone(&state.db);
    match tokio::task::spawn_blocking(move || db.list_conversations()).await {
        Ok(Ok(list)) => json_response_maybe_gzip(&headers, &json!({ "conversations": list })),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao listar conversas: {}", e) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao listar conversas: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_get_conversation(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let db = Arc::clone(&state.db);
    match tokio::task::spawn_blocking(move || db.get_conversation(&id)).await {
        Ok(Ok(Some(conv))) => json_response_maybe_gzip(&headers, &conv),
        Ok(Ok(None)) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Conversa não encontrada" })),
        )
            .into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao carregar conversa: {}", e) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao carregar conversa: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_upsert_conversation(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
    Json(payload): Json<UpsertConversationInput>,
) -> Response {
    if id.trim().is_empty() || id.len() > 128 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "ID de conversa inválido" })),
        )
            .into_response();
    }
    let expected_revision = match headers.get("x-tensx-revision") {
        Some(value) => match value.to_str().ok().and_then(|s| s.parse::<i64>().ok()) {
            Some(n) if n >= 0 => Some(n),
            _ => return (StatusCode::BAD_REQUEST, Json(json!({ "error": "Revisão inválida" }))).into_response(),
        },
        None => None,
    };
    let client_id = headers
        .get("x-tensx-client-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let db = Arc::clone(&state.db);
    let id_for_db = id.clone();
    match tokio::task::spawn_blocking(move || db.upsert_conversation_checked(&id_for_db, payload, expected_revision)).await {
        Ok(Ok(saved)) => {
            state.broadcast_sync_event(json!({
                "type": "conversation_updated",
                "id": saved.id,
                "title": saved.title,
                "model": saved.model,
                "updated_at": saved.updated_at,
                "message_count": saved.messages.len(),
                "client_id": client_id,
            }));
            Json(saved).into_response()
        }
        Ok(Err(e)) if e.downcast_ref::<ConversationConflict>().is_some() => (
            StatusCode::CONFLICT,
            Json(json!({ "error": e.to_string() })),
        ).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("Erro ao salvar conversa: {}", e) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao salvar conversa: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_delete_conversation(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let client_id = headers
        .get("x-tensx-client-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let db = Arc::clone(&state.db);
    let id_for_db = id.clone();
    match tokio::task::spawn_blocking(move || db.delete_conversation(&id_for_db)).await {
        Ok(Ok(deleted)) => {
            if deleted {
                state.broadcast_sync_event(json!({
                    "type": "conversation_deleted",
                    "id": id,
                    "client_id": client_id,
                }));
            }
            Json(json!({ "deleted": deleted, "id": id })).into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao remover conversa: {}", e) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao remover conversa: {}", e) })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct StudioSyncLiveReq {
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    thinking: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    meta: String,
    #[serde(default)]
    done: bool,
}

async fn studio_sync_live(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<StudioSyncLiveReq>,
) -> Response {
    if req.id.trim().is_empty() || req.id.len() > 128 {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let client_id = headers
        .get("x-tensx-client-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    state.broadcast_sync_event(json!({
        "type": "conversation_stream",
        "id": req.id,
        "title": req.title,
        "model": req.model,
        "thinking": req.thinking,
        "content": req.content,
        "meta": req.meta,
        "done": req.done,
        "client_id": client_id,
    }));
    Json(json!({ "ok": true })).into_response()
}

async fn studio_sync_events(State(state): State<Arc<AppState>>) -> Response {
    let mut bcast_rx = state.sync_tx.subscribe();
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    if !*shutdown_rx.borrow() {
        let _ = tx.send(Ok(Event::default().data(
            json!({ "type": "connected", "ts": chrono_like_now_ms() }).to_string(),
        )));

        tokio::spawn(async move {
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = tx.closed() => break,
                    recv = bcast_rx.recv() => {
                        match recv {
                            Ok(msg) => {
                                if tx.send(Ok(Event::default().data(msg))).is_err() {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(_)) => {
                                if tx
                                    .send(Ok(Event::default()
                                        .data(json!({ "type": "resync" }).to_string())))
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }
            }
        });
    }

    let stream = UnboundedReceiverStream::new(rx);
    let mut resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(std::time::Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response();
    let h = resp.headers_mut();
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    h.insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

fn chrono_like_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

async fn studio_get_attachment(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.db.get_attachment(&id) {
        Ok(Some(blob)) => {
            let mut resp = Response::new(axum::body::Body::from(blob.data));
            let headers = resp.headers_mut();
            let mime = HeaderValue::from_str(&blob.mime_type)
                .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
            headers.insert(header::CONTENT_TYPE, mime);
            headers.insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("public, max-age=31536000, immutable"),
            );
            let safe_name: String = blob
                .filename
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
                .collect();
            if !safe_name.is_empty() {
                if let Ok(cd) = HeaderValue::from_str(&format!("inline; filename=\"{}\"", safe_name)) {
                    headers.insert(header::CONTENT_DISPOSITION, cd);
                }
            }
            resp
        }
        Ok(None) => StatusCode::NOT_FOUND.into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao ler anexo: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_stats(State(state): State<Arc<AppState>>) -> Response {
    match state.db.stats() {
        Ok(s) => Json(s).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao ler stats SQLite: {}", e) })),
        )
            .into_response(),
    }
}

// ---------- TensX Studio Models Manager (Hugging Face Download + Delete) ----------

async fn studio_models_catalog(State(state): State<Arc<AppState>>) -> Response {
    state.rescan_catalog();
    let remote = fetch_remote_catalog().await;
    let installed_map: BTreeMap<String, DiscoveredModel> = state
        .catalog
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let active_name = {
        let snap = state.snapshot_active();
        if snap.loaded {
            snap.name
        } else {
            String::new()
        }
    };
    let downloads = state.downloads.snapshot();

    let mut seen = std::collections::HashSet::new();
    let mut models_out = Vec::new();

    for entry in remote {
        seen.insert(entry.id.clone());
        let local = installed_map.get(&entry.id);
        let dl = downloads.get(&entry.id).cloned();
        let family = local.map(|l| l.family.as_str()).unwrap_or(&entry.family);
        let profile = crate::hub::model_profile(&entry.id, family);
        models_out.push(json!({
            "id": entry.id,
            "repo_id": entry.repo_id,
            "source_only": entry.repo_id.is_none(),
            "display_name": entry.display_name,
            "params": entry.params,
            "family": local.map(|l| l.family.clone()).unwrap_or_else(|| entry.family.clone()),
            "supported": local.map(|l| l.supported).unwrap_or_else(|| tensx_architectures::find(&entry.family).is_some()),
            "experimental": tensx_architectures::find(local.map(|l| l.family.as_str()).unwrap_or(&entry.family)).is_some_and(|a| a.experimental),
            "thinking_mode": local.map(|l| thinking_mode(&l.family, l.reasoning)).unwrap_or("unsupported"),
            "vision": local.map(|l| l.vision).unwrap_or(entry.vision),
            "approx_size_bytes": local.map(|l| l.size_bytes).unwrap_or(entry.approx_size_bytes),
            "installed_size_bytes": local.map(|l| l.size_bytes),
            "description": profile.as_ref().map(|p| p.description).unwrap_or(&entry.description),
            "use_cases": profile.as_ref().map(|p| p.use_cases).unwrap_or(&[]),
            "hf_url": entry.hf_url,
            "installed": local.is_some(),
            "active": local.is_some() && active_name == entry.id,
            "download": dl
        }));
    }

    // Inclui modelos locais personalizados que não estão no catálogo oficial do Hugging Face
    for (name, local) in installed_map {
        if seen.contains(&name) {
            continue;
        }
        let vision = local.vision;
        let dl = downloads.get(&name).cloned();
        let profile = crate::hub::model_profile(&name, &local.family);
        models_out.push(json!({
            "id": name,
            "repo_id": Value::Null,
            "display_name": name,
            "params": if vision { "Local · Visão" } else { "Local · Texto" },
            "family": local.family,
            "supported": local.supported,
            "experimental": tensx_architectures::find(&local.family).is_some_and(|a| a.experimental),
            "thinking_mode": thinking_mode(&local.family, local.reasoning),
            "vision": vision,
            "approx_size_bytes": local.size_bytes,
            "installed_size_bytes": local.size_bytes,
            "description": profile.as_ref().map(|p| p.description).unwrap_or("Modelo TensX local. Consulte a documentação do checkpoint para conhecer suas especialidades."),
            "use_cases": profile.as_ref().map(|p| p.use_cases).unwrap_or(&[]),
            "hf_url": Value::Null,
            "installed": true,
            "active": active_name == name,
            "download": dl
        }));
    }

    Json(json!({
        "models_dir": state.cfg.models_dir.display().to_string(),
        "active_model": active_name,
        "models": models_out
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct StudioLoadModelReq {
    model: String,
}

async fn studio_load_model(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: StudioLoadModelReq = match parse_json_lenient(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let model_name = req.model.trim().to_string();
    if model_name.is_empty() || model_name.eq_ignore_ascii_case("auto") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Informe um nome de modelo válido para carregar." })),
        )
            .into_response();
    }
    if state.metrics.queue_in_flight.load(Ordering::Relaxed) > 0 {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Há uma geração em andamento na GPU. Aguarde ou interrompa antes de trocar o modelo." })),
        )
            .into_response();
    }
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };
    let st = Arc::clone(&state);
    let target = model_name.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<ActiveModelSnapshot> {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.ensure_model_loaded(&mut slot, Some(&target))?;
        Ok(ActiveModelSnapshot::from_slot(&slot, st.cfg.max_seq))
    })
    .await;
    match res {
        Ok(Ok(snap)) => Json(json!({
            "ok": true,
            "active_model": snap.name,
            "loaded": snap.loaded,
            "gpu_name": snap.gpu_name,
            "vram_free_mb": (snap.metrics.vram_free_bytes as f64 / (1024.0 * 1024.0)).round(),
            "vram_total_mb": (snap.metrics.vram_total_bytes as f64 / (1024.0 * 1024.0)).round(),
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao carregar modelo: {e}") })),
        )
            .into_response(),
    }
}

async fn studio_unload_model(State(state): State<Arc<AppState>>) -> Response {
    if state.metrics.queue_in_flight.load(Ordering::Relaxed) > 0 {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Há uma geração em andamento na GPU. Interrompa ou aguarde antes de descarregar o modelo." })),
        )
            .into_response();
    }
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };
    let st = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || -> (bool, String) {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
        let prev_name = slot.name.clone();
        let was_loaded = slot.model.is_some();
        slot.model = None;
        slot.name.clear();
        st.refresh_active_snapshot(&slot);
        if was_loaded {
            eprintln!(
                "[tensx-server] Modelo '{}' descarregado da VRAM/RAM pelo usuário.",
                prev_name
            );
        }
        (was_loaded, prev_name)
    })
    .await;
    match res {
        Ok((was_loaded, prev_name)) => Json(json!({
            "ok": true,
            "unloaded": was_loaded,
            "previous_model": prev_name,
            "active_model": "",
            "loaded": false,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao descarregar modelo: {e}") })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct DownloadModelReq {
    repo_id: String,
    local_name: Option<String>,
}

async fn studio_download_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DownloadModelReq>,
) -> Response {
    let repo_id = req.repo_id.trim().to_string();
    let default_name = repo_id
        .split('/')
        .last()
        .unwrap_or("tensx-model")
        .to_lowercase();
    let raw_name = req.local_name.unwrap_or(default_name);
    let local_name = match sanitize_model_name(&raw_name) {
        Ok(n) => n,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response();
        }
    };

    let cancel = match state.downloads.start_job(&local_name, &repo_id) {
        Ok(c) => c,
        Err(e) => {
            return (StatusCode::CONFLICT, Json(json!({ "error": e.to_string() }))).into_response();
        }
    };

    let state_bg = Arc::clone(&state);
    let name_bg = local_name.clone();
    let repo_bg = repo_id.clone();
    tokio::spawn(async move {
        let models_dir = state_bg.cfg.models_dir.clone();
        let mgr = Arc::clone(&state_bg.downloads);
        match download_hf_model(models_dir, name_bg.clone(), repo_bg, mgr, cancel).await {
            Ok(path) => {
                eprintln!("[tensx-hub] Modelo '{}' baixado com sucesso em {}", name_bg, path.display());
                state_bg.rescan_catalog();
            }
            Err(e) => {
                eprintln!("[tensx-hub] Download '{}' encerrado: {}", name_bg, e);
            }
        }
    });

    Json(json!({
        "started": true,
        "id": local_name,
        "repo_id": repo_id
    }))
    .into_response()
}

async fn studio_hf_search(q: Query<crate::hf_install::SearchQuery>) -> Response {
    crate::hf_install::search(q).await
}

async fn studio_hf_inspect(q: Query<crate::hf_install::InspectQuery>) -> Response {
    crate::hf_install::inspect(q).await
}

async fn studio_hf_install(
    state: State<Arc<AppState>>,
    req: Json<crate::hf_install::InstallRequest>,
) -> Response {
    crate::hf_install::install(state, req).await
}

async fn studio_list_downloads(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({ "downloads": state.downloads.snapshot() })).into_response()
}

async fn studio_cancel_download(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let ok = state.downloads.cancel(&id);
    Json(json!({ "cancelled": ok, "id": id })).into_response()
}

async fn studio_delete_model(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let clean_name = match sanitize_model_name(&name) {
        Ok(n) => n,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response();
        }
    };
    if state.downloads.is_active(&clean_name) {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Cancele o download em andamento antes de excluir este modelo." })),
        )
            .into_response();
    }
    if state.metrics.queue_in_flight.load(Ordering::Relaxed) > 0 {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Há uma geração em andamento na GPU. Interrompa ou aguarde antes de excluir." })),
        )
            .into_response();
    }

    let (target_path, other_models) = {
        let cat = state.catalog.read().unwrap_or_else(|e| e.into_inner());
        (
            cat.get(&clean_name).map(|d| d.path.clone()),
            cat.iter().filter(|(name, _)| *name != &clean_name)
                .map(|(_, d)| d.path.clone()).collect::<Vec<_>>(),
        )
    };
    let Some(path) = target_path else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Modelo '{}' não está instalado.", clean_name) })),
        )
            .into_response();
    };

    // Descarrega o modelo da GPU se ele estiver ativo antes de remover os arquivos mmap do disco (sem bloquear Tokio)
    {
        let st_unload = Arc::clone(&state);
        let target_name = clean_name.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let mut slot = st_unload.active.lock().unwrap_or_else(|e| e.into_inner());
            if slot.name == target_name {
                slot.model = None;
                slot.name.clear();
                st_unload.refresh_active_snapshot(&slot);
                eprintln!("[tensx-hub] Modelo '{}' descarregado da VRAM para exclusão.", target_name);
            }
        })
        .await;
    }

    let delete_models_dir = state.cfg.models_dir.clone();
    let delete_path = path.clone();
    let delete_res = tokio::task::spawn_blocking(move || {
        delete_model_with_source(&delete_models_dir, &delete_path, &other_models)
    })
    .await
    .map_err(|e| anyhow::anyhow!("Falha interna na tarefa de exclusão: {}", e))
    .and_then(|r| r);
    let (source_deleted, warning) = match delete_res {
        Ok(result) => result,
        Err(e) => return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha ao excluir modelo: {}", e) })),
        )
            .into_response(),
    };

    eprintln!("[tensx-hub] Modelo '{}' removido de {}", clean_name, path.display());
    let remaining = state.rescan_catalog();
    Json(json!({
        "deleted": true,
        "source_deleted": source_deleted,
        "warning": warning,
        "id": clean_name,
        "remaining_models": remaining.into_iter().map(|m| m.name).collect::<Vec<_>>()
    }))
    .into_response()
}

// ---------- TensX Studio Version & Self-Updater (GitHub Releases) ----------

#[derive(Debug, Deserialize)]
struct UpdateCheckQuery {
    #[serde(default)]
    force: bool,
}

async fn studio_update_check(
    State(state): State<Arc<AppState>>,
    Query(q): Query<UpdateCheckQuery>,
) -> Response {
    let info = state.updater.check(q.force).await;
    let job = state.updater.job_status();
    ([(header::CACHE_CONTROL, "no-store")], Json(json!({
        "info": info,
        "job": job
    })))
    .into_response()
}

async fn studio_update_status(State(state): State<Arc<AppState>>) -> Response {
    ([(header::CACHE_CONTROL, "no-store")], Json(json!({
        "current_version": CURRENT_VERSION,
        "job": state.updater.job_status()
    })))
    .into_response()
}

async fn studio_update_apply(State(state): State<Arc<AppState>>) -> Response {
    if state.updater.is_busy() {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Atualização já está em andamento." })),
        )
            .into_response();
    }
    if state.metrics.queue_in_flight.load(Ordering::Relaxed) > 0 {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Há uma geração ativa na GPU. Aguarde ou interrompa antes de atualizar." })),
        )
            .into_response();
    }

    let info = state.updater.check(true).await;
    if let Some(err) = info.check_error {
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": err })),
        )
            .into_response();
    }
    if !info.update_available {
        return Json(json!({
            "started": false,
            "message": format!("Você já está na versão mais recente (v{}).", info.current_version)
        }))
        .into_response();
    }
    if !info.can_self_update {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": "Esta instalação deve ser atualizada pelo instalador correspondente.",
                "info": info
            })),
        )
            .into_response();
    }

    let mgr = Arc::clone(&state.updater);
    let target_ver = info.latest_version.clone();
    mgr.set_job(|st| {
        st.state = "downloading".to_string();
        st.target_version = target_ver.clone();
        st.bytes_downloaded = 0;
        st.bytes_total = 0;
        st.message = format!("Iniciando download da v{}...", target_ver);
        st.error = None;
    });

    tokio::spawn(async move {
        if let Err(e) = perform_self_update(Arc::clone(&mgr), info).await {
            eprintln!("[tensx-updater] Falha na atualização: {}", e);
            mgr.set_job(|st| {
                st.state = "error".to_string();
                st.error = Some(e.to_string());
                st.message = "Falha na atualização".to_string();
            });
        }
    });

    Json(json!({
        "started": true,
        "target_version": target_ver
    }))
    .into_response()
}

// ---------- TensX Studio: Gerenciador de MCPs (~/.config/tensx/mcp.json) ----------

async fn studio_list_mcps(State(state): State<Arc<AppState>>) -> Response {
    let pool_status = state
        .mcp_pool
        .try_lock()
        .map(|p| p.status_json())
        .unwrap_or_else(|_| json!({ "warm": true, "busy": true }));
    match list_mcp_servers() {
        Ok((path, servers)) => Json(json!({
            "config_path": path.display().to_string(),
            "servers": servers,
            "templates": mcp_templates(),
            "pool": pool_status,
            "auto_optimize": true,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_upsert_mcp(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let entry: McpServerEntry = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let pool = Arc::clone(&state.mcp_pool);
    match tokio::task::spawn_blocking(move || {
        let res = upsert_mcp_server(entry)?;
        if let Ok(mut p) = pool.lock() {
            p.invalidate();
        }
        Ok::<_, anyhow::Error>(res)
    })
    .await
    {
        Ok(Ok((servers, optimizations))) => Json(json!({
            "ok": true,
            "servers": servers,
            "optimizations": optimizations,
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao salvar MCP: {}", e) })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ToggleMcpReq {
    disabled: bool,
}

async fn studio_toggle_mcp(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: ToggleMcpReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match set_mcp_server_disabled(&name, req.disabled) {
        Ok(servers) => {
            let pool = Arc::clone(&state.mcp_pool);
            tokio::task::spawn_blocking(move || {
                if let Ok(mut p) = pool.lock() {
                    p.invalidate();
                }
            });
            Json(json!({ "ok": true, "servers": servers })).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_delete_mcp(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    match delete_mcp_server(&name) {
        Ok(servers) => {
            let pool = Arc::clone(&state.mcp_pool);
            tokio::task::spawn_blocking(move || {
                if let Ok(mut p) = pool.lock() {
                    p.invalidate();
                }
            });
            Json(json!({ "ok": true, "servers": servers })).into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ImportMcpReq {
    raw_json: String,
}

async fn studio_import_mcp_json(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: ImportMcpReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let pool = Arc::clone(&state.mcp_pool);
    match tokio::task::spawn_blocking(move || {
        let servers = import_mcp_json(&req.raw_json)?;
        if let Ok(mut p) = pool.lock() {
            p.invalidate();
        }
        Ok::<_, anyhow::Error>(servers)
    })
    .await
    {
        Ok(Ok(servers)) => Json(json!({
            "ok": true,
            "servers": servers,
            "optimized": true,
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna ao importar MCPs: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_optimize_mcps(State(state): State<Arc<AppState>>) -> Response {
    let pool = Arc::clone(&state.mcp_pool);
    match tokio::task::spawn_blocking(move || {
        let (servers, report) = optimize_all_mcp_servers()?;
        let pool_status = {
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            p.invalidate();
            let cfg_path = default_mcp_config_path();
            let _ = p.ensure_loaded(&cfg_path);
            p.status_json()
        };
        Ok::<_, anyhow::Error>((servers, report, pool_status))
    })
    .await
    {
        Ok(Ok((servers, report, pool_status))) => Json(json!({
            "ok": true,
            "servers": servers,
            "report": report,
            "pool": pool_status,
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha ao otimizar MCPs: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_test_mcp(body: Bytes) -> Response {
    let entry: McpServerEntry = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match tokio::task::spawn_blocking(move || test_mcp_server(&entry)).await {
        Ok(val) => Json(val).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("Falha interna ao testar MCP: {}", e) })),
        )
            .into_response(),
    }
}

// ---------- TensX Studio: Modo Agente Local (estilo Codex) ----------

#[derive(Deserialize)]
struct AgentEventsQuery {
    #[serde(default)]
    after: usize,
}

#[derive(Deserialize)]
struct AgentAuditQuery {
    #[serde(default)]
    limit: Option<usize>,
}

async fn studio_agent_info() -> Response {
    let default_cwd = std::env::current_dir()
        .or_else(|_| std::env::var("HOME").map(PathBuf::from))
        .unwrap_or_else(|_| PathBuf::from("."))
        .display()
        .to_string();
    let (mcp_path, mcps) = list_mcp_servers().unwrap_or_else(|_| (PathBuf::from("mcp.json"), Vec::new()));
    let enabled_mcps = mcps.iter().filter(|m| !m.disabled).count();
    Json(json!({
        "default_cwd": default_cwd,
        "mcp_config_path": mcp_path.display().to_string(),
        "mcp_total": mcps.len(),
        "mcp_enabled": enabled_mcps,
    }))
    .into_response()
}

async fn studio_agent_run(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: StartAgentRunReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if req.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "O prompt do agente não pode estar vazio." })),
        )
            .into_response();
    }
    if let Some(region) = req.client_region.as_ref() {
        if let Err(error) = region.line() {
            return (StatusCode::BAD_REQUEST, Json(json!({"error":error.to_string()}))).into_response();
        }
    }
    // Uma execução de agente mantém o mesmo modelo em todos os passos. O tamanho
    // crescente das respostas de ferramentas não deve disparar trocas de modelo.
    let mut req = req;
    if crate::auto_routing::is_auto(req.model.as_deref()) {
        match resolve_requested_model(&state, Some("auto"), &req.prompt, req.prompt.chars().count(),
            crate::auto_routing::Requirements { tools: true, thinking: req.enable_thinking, vision: false }) {
            Ok(model) => req.model = model,
            Err(e) => return routing_error(e),
        }
    }
    let resolved_model = req.model.clone();
    let host = if state.cfg.host == "0.0.0.0" || state.cfg.host == "::" {
        "127.0.0.1"
    } else {
        state.cfg.host.as_str()
    };
    let base_url = format!("http://{}:{}", host, state.cfg.port);
    let run_id = state.agent.start_run(
        base_url,
        state.cfg.api_key.clone(),
        Some(Arc::clone(&state.browser)),
        Some(Arc::clone(&state.mcp_pool)),
        req,
        Some(Arc::clone(&state.db)),
    );
    Json(json!({ "run_id": run_id, "resolved_model": resolved_model })).into_response()
}

#[derive(Deserialize, Default)]
struct ResumeAgentRequest {
    prompt: Option<String>,
    approval_mode: Option<String>,
}

async fn studio_agent_resume(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let options: ResumeAgentRequest = if body.is_empty() {
        Default::default()
    } else {
        match parse_json_lenient(&body) {
            Ok(v) => v,
            Err(r) => return r,
        }
    };
    let journal = match crate::session_journal::load_studio(&id) {
        Ok(j) => j,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":e.to_string()})),
            )
                .into_response()
        }
    };
    let model = journal.model.clone();
    let req = StartAgentRunReq {
        prompt: options.prompt.filter(|s| !s.trim().is_empty()).unwrap_or_else(||
            "Retome a tarefa anterior. Confira o estado atual antes de continuar. Não repita ações com resultado desconhecido sem verificá-las.".into()),
        model: Some(model.clone()), cwd: Some(journal.cwd.to_string_lossy().into_owned()),
        approval_mode: Some(options.approval_mode.unwrap_or_else(|| "ask".into())),
        enable_browser: false, enable_mcp: true, enable_thinking: true, max_steps: None,
        session_id: None, conv_id: None, history: journal.messages, goal_mode: false,
        verification_command: None, grill_mode: false, client_datetime: None,
        client_region: None, active_skills: Vec::new(), routing_tool_groups: None,
    };
    let host = if state.cfg.host == "0.0.0.0" || state.cfg.host == "::" {
        "127.0.0.1"
    } else {
        &state.cfg.host
    };
    let base = format!("http://{}:{}", host, state.cfg.port);
    let run_id = state.agent.start_run(
        base,
        state.cfg.api_key.clone(),
        Some(Arc::clone(&state.browser)),
        Some(Arc::clone(&state.mcp_pool)),
        req,
        Some(Arc::clone(&state.db)),
    );
    Json(json!({"run_id":run_id,"resolved_model":model})).into_response()
}

// ---------- TensX Studio: Navegador Interno ao Vivo (Chrome CDP compartilhado) ----------

async fn studio_browser_frame(State(state): State<Arc<AppState>>) -> Response {
    let browser = Arc::clone(&state.browser);
    match tokio::task::spawn_blocking(move || {
        let mut guard = browser.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_running() {
            return Ok(json!({ "active": false }));
        }
        match guard.capture_frame(74) {
            Ok(mut val) => {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("active".to_string(), json!(true));
                }
                Ok(val)
            }
            Err(e) => Err(e.to_string()),
        }
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => Json(json!({ "active": false, "error": e })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "active": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct BrowserNavReq {
    url: String,
}

async fn studio_browser_navigate(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: BrowserNavReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let browser = Arc::clone(&state.browser);
    match tokio::task::spawn_blocking(move || {
        let mut guard = browser.lock().unwrap_or_else(|e| e.into_inner());
        guard.navigate_url(&req.url)?;
        let mut frame = guard.capture_frame(74)?;
        if let Some(obj) = frame.as_object_mut() {
            obj.insert("active".to_string(), json!(true));
        }
        Ok::<Value, anyhow::Error>(frame)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}


#[derive(Deserialize)]
struct BrowserClickReq {
    x: f64,
    y: f64,
}

async fn studio_browser_click(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: BrowserClickReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let browser = Arc::clone(&state.browser);
    match tokio::task::spawn_blocking(move || {
        let mut guard = browser.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_running() {
            return Ok(json!({ "active": false }));
        }
        guard.click_xy(req.x, req.y)?;
        std::thread::sleep(std::time::Duration::from_millis(180));
        let mut frame = guard.capture_frame(74)?;
        if let Some(obj) = frame.as_object_mut() {
            obj.insert("active".to_string(), json!(true));
        }
        Ok::<Value, anyhow::Error>(frame)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}


#[derive(Deserialize)]
struct BrowserKeyReq {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    key: Option<String>,
}

async fn studio_browser_key(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: BrowserKeyReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let browser = Arc::clone(&state.browser);
    match tokio::task::spawn_blocking(move || {
        let mut guard = browser.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_running() {
            return Ok(json!({ "active": false }));
        }
        guard.key_press(req.text.as_deref(), req.key.as_deref())?;
        std::thread::sleep(std::time::Duration::from_millis(120));
        let mut frame = guard.capture_frame(74)?;
        if let Some(obj) = frame.as_object_mut() {
            obj.insert("active".to_string(), json!(true));
        }
        Ok::<Value, anyhow::Error>(frame)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}


#[derive(Deserialize)]
struct BrowserScrollReq {
    delta_y: f64,
    #[serde(default)]
    x: f64,
    #[serde(default)]
    y: f64,
}

async fn studio_browser_scroll(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: BrowserScrollReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let browser = Arc::clone(&state.browser);
    match tokio::task::spawn_blocking(move || {
        let mut guard = browser.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_running() {
            return Ok(json!({ "active": false }));
        }
        guard.scroll_wheel(req.delta_y, req.x, req.y)?;
        std::thread::sleep(std::time::Duration::from_millis(100));
        let mut frame = guard.capture_frame(74)?;
        if let Some(obj) = frame.as_object_mut() {
            obj.insert("active".to_string(), json!(true));
        }
        Ok::<Value, anyhow::Error>(frame)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}


#[derive(Deserialize)]
struct BrowserActionReq {
    action: String,
}

async fn studio_browser_action(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: BrowserActionReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let browser = Arc::clone(&state.browser);
    match tokio::task::spawn_blocking(move || {
        let mut guard = browser.lock().unwrap_or_else(|e| e.into_inner());
        match req.action.as_str() {
            "close" => {
                guard.shutdown();
                return Ok(json!({ "active": false, "closed": true }));
            }
            "back" => {
                if !guard.is_running() {
                    return Ok(json!({ "active": false }));
                }
                guard.navigate_back()?;
            }
            "forward" => {
                if !guard.is_running() {
                    return Ok(json!({ "active": false }));
                }
                guard.navigate_forward()?;
            }
            "reload" => {
                if !guard.is_running() {
                    return Ok(json!({ "active": false }));
                }
                guard.reload()?;
            }
            "screenshot" => {
                if !guard.is_running() {
                    return Ok(json!({ "active": false }));
                }
                let mut frame = guard.capture_frame(90)?;
                if let Some(obj) = frame.as_object_mut() {
                    obj.insert("active".to_string(), json!(true));
                }
                return Ok(frame);
            }
            other => anyhow::bail!("Ação de navegador desconhecida: {}", other),
        }
        let mut frame = guard.capture_frame(74)?;
        if let Some(obj) = frame.as_object_mut() {
            obj.insert("active".to_string(), json!(true));
        }
        Ok::<Value, anyhow::Error>(frame)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

// ---------- TensX Studio: Cache Inteligente de Contexto (SQLite WAL + FTS5 BM25) ----------

#[derive(Deserialize)]
struct CacheQuery {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn studio_cache_stats(State(state): State<Arc<AppState>>) -> Response {
    match state.context_cache.stats() {
        Ok(st) => Json(st).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_cache_list_memories(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CacheQuery>,
) -> Response {
    let lim = q.limit.unwrap_or(80).clamp(1, 300);
    match state.context_cache.list_memories(q.q.as_deref(), lim) {
        Ok(items) => Json(json!({ "memories": items })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct StoreMemoryReq {
    #[serde(default = "default_global_scope")]
    scope: String,
    #[serde(default = "default_fact_kind")]
    kind: String,
    #[serde(default)]
    title: String,
    content: String,
    #[serde(default)]
    pinned: bool,
}

fn default_global_scope() -> String {
    "global".to_string()
}

fn default_fact_kind() -> String {
    "fact".to_string()
}

async fn studio_cache_store_memory(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: StoreMemoryReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state
        .context_cache
        .store_memory(&req.scope, &req.kind, &req.title, &req.content, req.pinned)
    {
        Ok(chunk) => Json(json!({ "ok": true, "memory": chunk })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_cache_delete_memory(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Response {
    match state.context_cache.delete_memory(id) {
        Ok(deleted) => Json(json!({ "ok": true, "deleted": deleted })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct PinMemoryReq {
    pinned: bool,
}

async fn studio_cache_pin_memory(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
    body: Bytes,
) -> Response {
    let req: PinMemoryReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.context_cache.toggle_pin(id, req.pinned) {
        Ok(updated) => Json(json!({ "ok": true, "updated": updated })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_cache_clear(State(state): State<Arc<AppState>>) -> Response {
    match state.context_cache.clear_unpinned() {
        Ok(removed) => Json(json!({ "ok": true, "removed": removed })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct RecallReq {
    query: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

async fn studio_cache_recall(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: RecallReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let budget = req.max_tokens.unwrap_or(1400).clamp(200, 4000);
    let block = state
        .context_cache
        .build_recalled_context_block(&req.query, req.scope.as_deref(), budget);
    let rules = build_active_rules_prompt();
    Json(json!({
        "recalled_block": block,
        "rules_block": rules,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct CompactReq {
    conversation_id: String,
    messages: Vec<Value>,
    #[serde(default)]
    focus: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    stream: bool,
}

fn build_compaction_result_json(
    state: &AppState,
    conversation_id: &str,
    src_hash: &str,
    effective_focus: &str,
    auto_focus: bool,
    summary: String,
    msg_count: usize,
    orig_tokens: usize,
) -> Value {
    match state
        .context_cache
        .put_compaction(conversation_id, src_hash, &summary, msg_count, orig_tokens)
    {
        Ok(rec) => json!({
            "done": true,
            "ok": true,
            "cache_hit": false,
            "focus": effective_focus,
            "auto_focus": auto_focus,
            "summary": rec.summary,
            "original_messages": rec.original_messages,
            "original_tokens_est": rec.original_tokens_est,
            "compacted_tokens_est": rec.compacted_tokens_est,
            "tokens_saved": rec.tokens_saved,
        }),
        Err(e) => json!({
            "done": true,
            "ok": true,
            "cache_hit": false,
            "focus": effective_focus,
            "auto_focus": auto_focus,
            "summary": summary,
            "original_messages": msg_count,
            "original_tokens_est": orig_tokens,
            "compacted_tokens_est": estimate_tokens(&summary),
            "tokens_saved": orig_tokens.saturating_sub(estimate_tokens(&summary)),
            "warn": e.to_string(),
        }),
    }
}

fn run_compaction_inference_blocking(
    state: &AppState,
    req_model: Option<&str>,
    messages: &[ChatMessage],
    cancel: Option<&AtomicBool>,
    prefill_prog: Option<&tensx_model::PrefillProgress>,
    gen_tokens_counter: Option<&AtomicUsize>,
) -> std::result::Result<String, (StatusCode, String)> {
    let (resolved, _) = resolve_chat_model(state, req_model, messages, false, Some(false))
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let req_model = resolved.as_deref();
    let mut slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
    let (model, _mname) = match state.ensure_model_loaded(&mut slot, req_model) {
        Ok(pair) => pair,
        Err(_) if req_model.is_some() => state
            .ensure_model_loaded(&mut slot, None)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?,
        Err(e) => return Err((StatusCode::BAD_REQUEST, e.to_string())),
    };
    model
        .bind_current_thread()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let (mut prompt, started_think) = format_chat_prompt(model.family(), messages, None, false, false);
    apply_ministral_system(&mut prompt, messages, model.mistral_reasoning_system(), model.mistral_default_system());
    let (prompt_ids, vis_embeds, img_grids) = encode_prompt_and_images(model, &prompt, &[])
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    check_context_limit(prompt_ids.len(), model.max_seq())?;
    let ve = if vis_embeds.is_empty() {
        None
    } else {
        Some(vis_embeds.as_slice())
    };
    let mut sampling = SamplingParams::greedy();
    sampling.temperature = 0.1;
    let gen = model
        .generate_controlled_with_progress(
            &prompt_ids,
            ve,
            &img_grids,
            512,
            true,
            state.cfg.spec_k,
            &sampling,
            cancel,
            prefill_prog,
            |_tid| {
                if let Some(cnt) = gen_tokens_counter {
                    cnt.fetch_add(1, Ordering::Relaxed);
                }
                true
            },
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    state
        .metrics
        .tokens_generated_total
        .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
    let raw = model
        .tokenizer()
        .decode(&gen.generated_ids, false)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let (thinking, body_text) = split_thinking(&raw, started_think);
    let summary = if !body_text.trim().is_empty() {
        body_text.trim().to_string()
    } else {
        thinking.trim().to_string()
    };
    if summary.is_empty() {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            "O modelo retornou um resumo vazio.".to_string(),
        ));
    }
    Ok(summary)
}

async fn studio_cache_compact(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: CompactReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if req.messages.len() < 2 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Conversa muito curta para compactar (envie pelo menos 2 mensagens)." })),
        )
            .into_response();
    }
    let mut transcript = String::new();
    for m in &req.messages {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = m.get("content").and_then(Value::as_str).unwrap_or("");
        if content.trim().is_empty() {
            continue;
        }
        transcript.push_str(&format!("[{}]: {}\n\n", role, content.chars().take(2400).collect::<String>()));
    }
    if transcript.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Nenhuma mensagem com texto disponível para compactar." })),
        )
            .into_response();
    }
    let explicit_focus = req.focus.as_deref().unwrap_or("").trim();
    let (effective_focus, auto_focus) = if explicit_focus.is_empty() {
        (crate::context_cache::infer_auto_compaction_focus(&req.messages), true)
    } else {
        (explicit_focus.to_string(), false)
    };
    let source_key = format!("{}||{}", effective_focus, transcript);
    let src_hash = hash_text(&source_key);
    let orig_tokens = estimate_tokens(&transcript);

    // 1. Tenta cache instantâneo por SHA-256 (0 ms na GPU!)
    let st_cache = Arc::clone(&state);
    let cid_cache = req.conversation_id.clone();
    let hash_cache = src_hash.clone();
    if let Ok(Ok(Some(cached))) = tokio::task::spawn_blocking(move || {
        st_cache.context_cache.get_compaction(&cid_cache, &hash_cache)
    })
    .await
    {
        return Json(json!({
            "done": true,
            "ok": true,
            "cache_hit": true,
            "focus": effective_focus,
            "auto_focus": auto_focus,
            "summary": cached.summary,
            "original_messages": cached.original_messages,
            "original_tokens_est": cached.original_tokens_est,
            "compacted_tokens_est": cached.compacted_tokens_est,
            "tokens_saved": cached.tokens_saved,
        }))
        .into_response();
    }

    // 2. Gera resumo compacto diretamente no motor local em processo (sem loopback HTTP)
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };

    let mut prompt = "Compacte a conversa abaixo em um resumo estruturado e denso em português (máximo 250 palavras), preservando: 1) objetivo principal; 2) decisões técnicas tomadas; 3) arquivos/código/comandos relevantes; 4) próximos passos pendentes.".to_string();
    if auto_focus {
        prompt.push_str(&format!(
            " Foco detectado automaticamente a partir do contexto: {}. Priorize esse foco e mantenha os fatos essenciais para continuar exatamente de onde paramos.",
            effective_focus
        ));
    } else {
        prompt.push_str(&format!(" Dê prioridade especial ao foco indicado pelo usuário: {}.", effective_focus));
    }
    prompt.push_str("\n\n--- CONVERSA ---\n");
    prompt.push_str(&transcript.chars().take(18_000).collect::<String>());

    let chat_msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(
                "Você é um especialista em compactação de contexto técnico. Responda apenas com o resumo estruturado em Markdown limpo.".to_string(),
            )),
            images: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning: None,
            thinking: None,
        },
        ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(prompt)),
            images: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning: None,
            thinking: None,
        },
    ];
    let req_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let msg_count = req.messages.len();
    let conversation_id = req.conversation_id;

    if req.stream {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let cancel = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let prefill_prog = Arc::new(tensx_model::PrefillProgress::default());
        let gen_tokens = Arc::new(AtomicUsize::new(0));

        // Emite frame inicial imediatamente para evitar timeout de proxy/Cloudflare (524)
        let _ = tx.send(
            json!({
                "done": false,
                "phase": "starting",
                "focus": effective_focus,
                "auto_focus": auto_focus,
            })
            .to_string()
                + "\n",
        );

        let ka_tx = tx.clone();
        let ka_fin = Arc::clone(&finished);
        let ka_cancel = Arc::clone(&cancel);
        let ka_prog = Arc::clone(&prefill_prog);
        let ka_gen = Arc::clone(&gen_tokens);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(1200));
            ticker.tick().await;
            loop {
                ticker.tick().await;
                if ka_fin.load(Ordering::Relaxed) || ka_cancel.load(Ordering::Relaxed) {
                    break;
                }
                let toks = ka_gen.load(Ordering::Relaxed);
                let line = if toks > 0 {
                    json!({ "done": false, "phase": "generating", "tokens": toks }).to_string() + "\n"
                } else {
                    let p_done = ka_prog.done.load(Ordering::Relaxed);
                    let p_total = ka_prog.total.load(Ordering::Relaxed);
                    json!({ "done": false, "phase": "prefill", "prefill_done": p_done, "prefill_total": p_total }).to_string() + "\n"
                };
                if ka_tx.send(line).is_err() {
                    break;
                }
            }
        });

        let st_bg = Arc::clone(&state);
        let cancel_bg = Arc::clone(&cancel);
        let fin_bg = Arc::clone(&finished);
        let prog_bg = Arc::clone(&prefill_prog);
        let gen_bg = Arc::clone(&gen_tokens);
        tokio::task::spawn_blocking(move || {
            let _g = guard;
            let res = run_compaction_inference_blocking(
                &st_bg,
                req_model.as_deref(),
                &chat_msgs,
                Some(&cancel_bg),
                Some(&prog_bg),
                Some(&gen_bg),
            );
            fin_bg.store(true, Ordering::Relaxed);
            match res {
                Ok(summary) => {
                    let payload = build_compaction_result_json(
                        &st_bg,
                        &conversation_id,
                        &src_hash,
                        &effective_focus,
                        auto_focus,
                        summary,
                        msg_count,
                        orig_tokens,
                    );
                    let _ = tx.send(payload.to_string() + "\n");
                }
                Err((_code, msg)) => {
                    let _ = tx.send(json!({ "done": true, "error": msg }).to_string() + "\n");
                }
            }
        });

        let stream = CancelOnDropStreamGlobal {
            inner: UnboundedReceiverStream::new(rx),
            cancel,
            finished,
            state: Arc::clone(&state),
        };
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .body(axum::body::Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let st_bg = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || {
        let _g = guard;
        let summary = run_compaction_inference_blocking(
            &st_bg,
            req_model.as_deref(),
            &chat_msgs,
            None,
            None,
            None,
        )?;
        Ok::<Value, (StatusCode, String)>(build_compaction_result_json(
            &st_bg,
            &conversation_id,
            &src_hash,
            &effective_focus,
            auto_focus,
            summary,
            msg_count,
            orig_tokens,
        ))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err((code, msg))) => (code, Json(json!({ "error": msg }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha interna na compactação: {}", e) })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct AutoIndexReq {
    #[serde(default = "default_global_scope")]
    scope: String,
    user_prompt: String,
    assistant_reply: String,
}

async fn studio_cache_auto_index(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: AutoIndexReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let indexed = state
        .context_cache
        .auto_extract_and_index(&req.scope, &req.user_prompt, &req.assistant_reply)
        .unwrap_or(0);
    Json(json!({ "ok": true, "indexed": indexed })).into_response()
}

// ---------- TensX Studio: @arquivos, Explorador, Git Diff, Regras, Checkpoints, Agendamentos, Workspaces ----------

fn resolve_studio_cwd(raw: Option<&str>) -> PathBuf {
    if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(s);
        if p.is_dir() {
            return p;
        }
    }
    std::env::current_dir()
        .or_else(|_| std::env::var("HOME").map(PathBuf::from))
        .unwrap_or_else(|_| PathBuf::from("."))
}

#[derive(Deserialize)]
struct FileSearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn studio_files_search(Query(q): Query<FileSearchQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    let limit = q.limit.unwrap_or(20);
    let query = q.q;
    match tokio::task::spawn_blocking(move || search_workspace_files(&cwd, &query, limit)).await {
        Ok(items) => Json(json!({ "files": items })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct FileReadReq {
    path: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    max_chars: Option<usize>,
}

async fn studio_files_read(headers: HeaderMap, body: Bytes) -> Response {
    let req: FileReadReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let max_c = req.max_chars.unwrap_or(6_000).clamp(512, 24_000);
    let path = req.path;
    match tokio::task::spawn_blocking(move || read_workspace_file_snippet(&cwd, &path, max_c)).await
    {
        Ok(Ok(v)) => json_response_maybe_gzip(&headers, &v),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ExplorerTreeQuery {
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    path: Option<String>,
}

async fn studio_files_tree(Query(q): Query<ExplorerTreeQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    match list_directory_tree(&cwd, q.path.as_deref()) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_files_view(Query(q): Query<ExplorerTreeQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    let Some(rel) = q.path.as_deref().filter(|s| !s.trim().is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Parâmetro 'path' obrigatório." })),
        )
            .into_response();
    };
    match read_explorer_file(&cwd, rel, 0) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_git_diff(Query(q): Query<ExplorerTreeQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    match tokio::task::spawn_blocking(move || collect_workspace_git_diff(&cwd, 14_000)).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

// Regras & Skills (/learn)
async fn studio_list_rules() -> Response {
    match list_rules() {
        Ok((path, rules)) => Json(json!({
            "config_path": path.display().to_string(),
            "rules": rules,
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_upsert_rule(body: Bytes) -> Response {
    let entry: RuleSkillEntry = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match upsert_rule(entry) {
        Ok(rules) => Json(json!({ "ok": true, "rules": rules })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ToggleEnabledReq {
    enabled: bool,
}

async fn studio_toggle_rule(AxumPath(id): AxumPath<String>, body: Bytes) -> Response {
    let req: ToggleEnabledReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match toggle_rule(&id, req.enabled) {
        Ok(rules) => Json(json!({ "ok": true, "rules": rules })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_delete_rule(AxumPath(id): AxumPath<String>) -> Response {
    match delete_rule(&id) {
        Ok(rules) => Json(json!({ "ok": true, "rules": rules })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

// Checkpoints / Desfazer 1-clique
async fn studio_list_checkpoints() -> Response {
    Json(json!({ "checkpoints": list_checkpoints(50) })).into_response()
}

async fn studio_restore_checkpoint(AxumPath(id): AxumPath<String>) -> Response {
    match restore_checkpoint(&id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

// Automações Agendadas (/schedule)
async fn studio_list_schedules() -> Response {
    match list_schedules() {
        Ok(tasks) => Json(json!({ "schedules": tasks })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_upsert_schedule(body: Bytes) -> Response {
    let task: ScheduledTask = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match upsert_schedule(task) {
        Ok(tasks) => Json(json!({ "ok": true, "schedules": tasks })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_toggle_schedule(AxumPath(id): AxumPath<String>, body: Bytes) -> Response {
    let req: ToggleEnabledReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match toggle_schedule(&id, req.enabled) {
        Ok(tasks) => Json(json!({ "ok": true, "schedules": tasks })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_delete_schedule(AxumPath(id): AxumPath<String>) -> Response {
    match delete_schedule(&id) {
        Ok(tasks) => Json(json!({ "ok": true, "schedules": tasks })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

fn spawn_scheduled_task_execution(state: Arc<AppState>, task: ScheduledTask) -> String {
    let host = if state.cfg.host == "0.0.0.0" || state.cfg.host == "::" {
        "127.0.0.1"
    } else {
        state.cfg.host.as_str()
    };
    let base_url = format!("http://{}:{}", host, state.cfg.port);
    mark_schedule_result(&task.id, "running", "Executando tarefa agendada...");
    let run_id = state.agent.start_run(
        base_url,
        state.cfg.api_key.clone(),
        Some(Arc::clone(&state.browser)),
        Some(Arc::clone(&state.mcp_pool)),
        StartAgentRunReq {
            prompt: task.prompt.clone(),
            model: task.model.clone(),
            approval_mode: Some(task.approval_mode.clone()),
            cwd: task.cwd.clone(),
            enable_browser: task.enable_browser,
            enable_mcp: true,
            enable_thinking: false,
            max_steps: Some(12),
            session_id: Some(format!("sched_{}", task.id)),
            history: Vec::new(),
            ..Default::default()
        },
        Some(Arc::clone(&state.db)),
    );
    let st = Arc::clone(&state);
    let tid = task.id.clone();
    let tname = task.name.clone();
    let rid = run_id.clone();
    tokio::spawn(async move {
        let mut after = 0usize;
        let mut final_text = String::new();
        for _ in 0..900 {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            let Some(poll) = st.agent.poll_events(&rid, after) else {
                mark_schedule_result(&tid, "error", "Execução perdida.");
                return;
            };
            after = poll["next_seq"].as_u64().unwrap_or(after as u64) as usize;
            if let Some(evts) = poll["events"].as_array() {
                for ev in evts {
                    if ev["type"] == "done" {
                        if let Some(ft) = ev["final_text"].as_str() {
                            final_text = ft.to_string();
                        }
                    } else if ev["type"] == "error" {
                        if let Some(m) = ev["message"].as_str() {
                            final_text = m.to_string();
                        }
                    }
                }
            }
            let status = poll["status"].as_str().unwrap_or("running");
            if matches!(status, "done" | "error" | "stopped") {
                mark_schedule_result(&tid, if status == "done" { "ok" } else { "error" }, &final_text);
                let preview: String = final_text.chars().take(160).collect();
                st.broadcast_notification(
                    &format!("Agendamento concluído: {}", tname),
                    if preview.is_empty() { "Execução finalizada." } else { &preview },
                    &format!("sched_{}", tid),
                    None,
                );
                return;
            }
        }
        mark_schedule_result(&tid, "error", "Timeout da automação agendada.");
    });
    run_id
}

async fn studio_run_schedule_now(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let tasks = list_schedules().unwrap_or_default();
    let Some(task) = tasks.into_iter().find(|t| t.id == id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Automação '{}' não encontrada.", id) })),
        )
            .into_response();
    };
    let run_id = spawn_scheduled_task_execution(state, task);
    Json(json!({ "ok": true, "run_id": run_id })).into_response()
}

// Perfis de Workspace
async fn studio_list_workspaces() -> Response {
    match list_workspaces() {
        Ok(list) => Json(json!({ "workspaces": list })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_upsert_workspace(body: Bytes) -> Response {
    let prof: WorkspaceProfile = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match upsert_workspace(prof) {
        Ok(list) => Json(json!({ "ok": true, "workspaces": list })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_delete_workspace(AxumPath(id): AxumPath<String>) -> Response {
    match delete_workspace(&id) {
        Ok(list) => Json(json!({ "ok": true, "workspaces": list })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

// Navegador visual de pastas do PC (para escolher projetos)
#[derive(Deserialize)]
struct FsBrowseQuery {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    hidden: Option<bool>,
}

async fn studio_fs_browse(Query(q): Query<FsBrowseQuery>) -> Response {
    let show_hidden = q.hidden.unwrap_or(false);
    let path_opt = q.path.clone();
    let filter_opt = q.q.clone();
    match tokio::task::spawn_blocking(move || {
        browse_directories(path_opt.as_deref(), filter_opt.as_deref(), show_hidden)
    })
    .await
    {
        Ok(Ok(res)) => Json(res).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct FsMkdirReq {
    parent: String,
    name: String,
}

async fn studio_fs_mkdir(body: Bytes) -> Response {
    let req: FsMkdirReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match create_directory_at(&req.parent, &req.name) {
        Ok(p) => Json(json!({ "ok": true, "path": p.to_string_lossy() })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

// O seletor semântico é opcional e nunca concede permissões de execução.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoutingSettingsReq {
    router_model: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoutingPlanReq {
    prompt: String,
    #[serde(default)]
    history: Vec<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    agent: bool,
    #[serde(default)]
    browser: bool,
    #[serde(default)]
    mcp: bool,
    #[serde(default)]
    web: bool,
    #[serde(default)]
    vision: bool,
    #[serde(default)]
    thinking: Option<bool>,
}

async fn studio_routing_settings(State(state): State<Arc<AppState>>) -> Response {
    match crate::auto_routing::read_preferences(&state.cfg.models_dir) {
        Ok(prefs) => {
            let catalog = state.catalog.read().unwrap_or_else(|e| e.into_inner());
            let mut models: Vec<_> = catalog.values().filter(|m| m.supported).map(|m| m.name.clone()).collect();
            models.sort();
            Json(json!({"router_model":prefs.router_model,"models":models})).into_response()
        }
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":"Configuração de roteamento inválida."}))).into_response(),
    }
}

async fn studio_set_routing_settings(State(state): State<Arc<AppState>>, Json(req): Json<RoutingSettingsReq>) -> Response {
    static SETTINGS_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = SETTINGS_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner());
    let model = req.router_model.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
    if let Some(ref name) = model {
        let catalog = state.catalog.read().unwrap_or_else(|e| e.into_inner());
        if !catalog.values().any(|m| m.supported && m.name == *name) {
            return (StatusCode::BAD_REQUEST, Json(json!({"error":"Selecione um modelo local instalado e compatível."}))).into_response();
        }
    }
    let mut prefs = match crate::auto_routing::read_preferences(&state.cfg.models_dir) {
        Ok(p) => p,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":"Configuração de roteamento inválida."}))).into_response(),
    };
    prefs.router_model = model;
    let saved = serde_json::to_string_pretty(&prefs).map_err(anyhow::Error::from)
        .and_then(|s| crate::studio_features::atomic_write_string(&state.cfg.models_dir.join("auto-routing.json"), &s));
    match saved {
        Ok(()) => Json(json!({"ok":true,"router_model":prefs.router_model})).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":"Não foi possível salvar a configuração."}))).into_response(),
    }
}

async fn studio_routing_plan(State(state): State<Arc<AppState>>, Json(req): Json<RoutingPlanReq>) -> Response {
    let fallback = || Json(json!({"source":"local"})).into_response();
    if req.prompt.trim().is_empty() || req.prompt.len() > 65536 { return fallback(); }
    if crate::semantic_routing::is_simple_greeting(&req.prompt) {
        return Json(json!({"source":"local","reason":"simple_greeting"})).into_response();
    }
    if !req.agent && !req.web && !req.vision
        && crate::semantic_routing::is_simple_chat(&req.prompt, &req.history) {
        return Json(json!({"source":"local","reason":"simple_chat"})).into_response();
    }
    let prefs = match crate::auto_routing::read_preferences(&state.cfg.models_dir) {
        Ok(p) => p, Err(_) => return fallback(),
    };
    let Some(model) = prefs.router_model.as_deref() else { return fallback() };
    if !state.catalog.read().unwrap_or_else(|e| e.into_inner()).values().any(|m| m.supported && m.name == model) {
        return fallback();
    }
    if let Some(groups) = crate::semantic_routing::clear_local_groups(
        &req.prompt, req.agent, req.browser, req.mcp, req.web
    ) {
        return Json(json!({"source":"rules","tool_groups":groups})).into_response();
    }
    let cwd = req.cwd.clone();
    let skills = tokio::task::spawn_blocking(move || list_all_skills(cwd.as_deref())).await.unwrap_or_default();
    let host = if state.cfg.host == "0.0.0.0" || state.cfg.host == "::" { "127.0.0.1" } else { state.cfg.host.as_str() };
    let base_url = format!("http://{}:{}", host, state.cfg.port);
    let decision = crate::semantic_routing::decide_interactive(&base_url, state.cfg.api_key.as_deref(), model,
        &req.prompt, &req.history, &skills, req.agent, req.browser, req.mcp, req.web).await;
    let Ok((decision, cached)) = decision else { return fallback() };
    // O nível efetivo usa regras locais calibráveis. O modelo fornece uma sugestão adicional.
    let tier = crate::auto_routing::classify(&req.prompt, req.history.iter().map(|s| s.chars().count()).sum());
    let auto = crate::auto_routing::is_auto(req.model.as_deref());
    let thinking = if auto {
        let available = state.catalog.read().unwrap_or_else(|e| e.into_inner()).values()
            .any(|m| m.supported && (!req.vision || m.vision)
                && (!req.agent || tensx_architectures::find(&m.family).is_some_and(|a| a.capabilities.tools))
                && thinking_mode(&m.family, m.reasoning) != "unsupported");
        Some(crate::auto_routing::choose_thinking(tier, req.thinking, available, prefs.quality_thinking))
    } else { req.thinking };
    let selected = if auto {
        resolve_model_at_tier(&state, tier, crate::auto_routing::Requirements {
            vision: req.vision, tools: req.agent, thinking: thinking.unwrap_or(false),
        }).ok().flatten()
    } else { None };
    let groups = crate::semantic_routing::ground_tool_groups(&req.prompt, &decision.tool_groups);
    let effective_tier = match tier {
        crate::auto_routing::Tier::Fast => "fast",
        crate::auto_routing::Tier::Balanced => "balanced",
        crate::auto_routing::Tier::Quality => "quality",
    };
    Json(json!({"source":"semantic","cached":cached,"tier":effective_tier,
        "suggested_tier":decision.tier,"skills":decision.skills,
        "tool_groups":groups,"model":selected,"thinking":thinking})).into_response()
}

// Gerenciador de Skills (3 níveis: Conversa · Projeto · Global)
#[derive(Deserialize)]
struct SkillsScopeQuery {
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    scope: Option<String>,
}

async fn studio_list_skills(Query(q): Query<SkillsScopeQuery>) -> Response {
    let cwd = q.cwd.clone();
    let project_dir = cwd
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| PathBuf::from(s).join(".tensx").join("skills").to_string_lossy().to_string());
    let skills = tokio::task::spawn_blocking(move || list_all_skills(cwd.as_deref()))
        .await
        .unwrap_or_default();
    Json(json!({
        "skills": skills,
        "templates": curated_skill_templates(),
        "global_dir": default_global_skills_dir().to_string_lossy(),
        "project_dir": project_dir,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct SaveSkillMdReq {
    #[serde(default)]
    id: String,
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    trigger: String,
    content: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
}

async fn studio_save_skill(body: Bytes) -> Response {
    let req: SaveSkillMdReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let scope = req.scope.unwrap_or_else(|| "global".to_string());
    match save_skill_md(
        &scope,
        req.cwd.as_deref(),
        &req.id,
        &req.name,
        &req.description,
        &req.trigger,
        &req.content,
    ) {
        Ok(skill) => {
            let skills = list_all_skills(req.cwd.as_deref());
            Json(json!({ "ok": true, "skill": skill, "skills": skills })).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

async fn studio_delete_skill(
    AxumPath(id): AxumPath<String>,
    Query(q): Query<SkillsScopeQuery>,
) -> Response {
    let scope = q.scope.unwrap_or_else(|| "global".to_string());
    match delete_skill_by_id(&scope, q.cwd.as_deref(), &id) {
        Ok(removed) => {
            let skills = list_all_skills(q.cwd.as_deref());
            Json(json!({ "ok": removed, "skills": skills })).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

// Background Tasks & Terminal Integrado
#[derive(Deserialize)]
struct StartBgTaskReq {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
}

#[derive(Deserialize)]
struct TaskLogsQuery {
    #[serde(default)]
    after: usize,
}

#[derive(Deserialize)]
struct TaskInputReq {
    input: String,
}

async fn studio_tasks_list(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({ "tasks": state.bg_tasks.list_tasks() })).into_response()
}

async fn studio_tasks_start(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: StartBgTaskReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    match state.bg_tasks.start_task(&req.command, &cwd) {
        Ok(task) => Json(json!({ "ok": true, "task": task })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_tasks_logs(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<TaskLogsQuery>,
) -> Response {
    match state.bg_tasks.get_logs(&id, q.after) {
        Some(v) => Json(v).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Tarefa '{}' não encontrada.", id) })),
        )
            .into_response(),
    }
}

async fn studio_tasks_input(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: TaskInputReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.bg_tasks.send_input(&id, &req.input) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_tasks_kill(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    Json(json!({ "killed": state.bg_tasks.kill_task(&id) })).into_response()
}

// Orquestrador Multi-Agente Visual (Swarm)
async fn studio_swarm_start(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: StartSwarmReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let host = if state.cfg.host == "0.0.0.0" || state.cfg.host == "::" {
        "127.0.0.1"
    } else {
        state.cfg.host.as_str()
    };
    let base_url = format!("http://{}:{}", host, state.cfg.port);
    match state.swarm.start_swarm(
        base_url,
        state.cfg.api_key.clone(),
        Arc::clone(&state.agent),
        Arc::clone(&state.browser),
        Some(Arc::clone(&state.db)),
        req,
    ) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_swarm_status(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.swarm.get_swarm(&id) {
        Some(v) => Json(v).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Swarm '{}' não encontrado.", id) })),
        )
            .into_response(),
    }
}

async fn studio_swarm_stop(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    Json(json!({ "stopped": state.swarm.stop_swarm(&id) })).into_response()
}

// Controle Remoto Mobile (QR Code + LAN/Tailscale/Cloudflared)
#[derive(Deserialize)]
struct RemoteEnableReq {
    #[serde(default)]
    port: Option<u16>,
}

async fn studio_remote_status(State(state): State<Arc<AppState>>) -> Response {
    Json(state.remote.status()).into_response()
}

async fn studio_remote_enable(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: RemoteEnableReq = if body.is_empty() {
        RemoteEnableReq { port: None }
    } else {
        match parse_json_lenient(&body) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };
    let router = build_app_router(Arc::clone(&state));
    match state.remote.enable(req.port, router).await {
        Ok(st) => Json(st).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_remote_disable(State(state): State<Arc<AppState>>) -> Response {
    match state.remote.disable() {
        Ok(st) => Json(st).into_response(),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": error.to_string()}))).into_response(),
    }
}

#[derive(Deserialize, Default)]
struct RemoteRegenerateReq {
    session_duration_hours: Option<u32>,
}

async fn studio_remote_regenerate(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: RemoteRegenerateReq = if body.is_empty() {
        RemoteRegenerateReq::default()
    } else {
        match parse_json_lenient(&body) {
            Ok(req) => req,
            Err(response) => return response,
        }
    };
    if req.session_duration_hours.is_some_and(|h| h > 8760) {
        return (StatusCode::BAD_REQUEST, Json(json!({"error":"Duração inválida. Use até 8760 horas ou 0 para nunca expirar."}))).into_response();
    }
    match state.remote.regenerate_token(req.session_duration_hours) {
        Ok(st) => Json(st).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_remote_revoke(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.remote.revoke_session(&id) {
        Ok(st) => Json(st).into_response(),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": error.to_string()}))).into_response(),
    }
}

async fn studio_remote_tunnel_start(State(state): State<Arc<AppState>>) -> Response {
    let remote = Arc::clone(&state.remote);
    match tokio::task::spawn_blocking(move || remote.start_tunnel()).await {
        Ok(Ok(st)) => Json(st).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_remote_tunnel_stop(State(state): State<Arc<AppState>>) -> Response {
    Json(state.remote.stop_tunnel()).into_response()
}

async fn studio_agent_events(
    State(state): State<Arc<AppState>>,
    AxumPath(run_id): AxumPath<String>,
    Query(q): Query<AgentEventsQuery>,
) -> Response {
    match state.agent.poll_events(&run_id, q.after) {
        Some(payload) => Json(payload).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Execução de agente '{}' não encontrada.", run_id) })),
        )
            .into_response(),
    }
}

async fn studio_agent_approve(
    State(state): State<Arc<AppState>>,
    AxumPath(run_id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: ApprovalDecisionReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.agent.submit_approval(&run_id, &req.call_id, &req.decision) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_agent_stop(
    State(state): State<Arc<AppState>>,
    AxumPath(run_id): AxumPath<String>,
) -> Response {
    let stopped = state.agent.stop_run(&run_id);
    Json(json!({ "stopped": stopped })).into_response()
}

async fn studio_agent_audit(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AgentAuditQuery>,
) -> Response {
    let limit = q.limit.unwrap_or(50);
    match state.db.list_agent_audit(limit) {
        Ok(entries) => Json(json!({ "entries": entries })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

// ---------- TensX Studio v2.3.0: Questions, Artifacts, Docs, FTS5 Search, PTY, Review, Workflows, Hooks, Bundles ----------

#[derive(Deserialize)]
struct AgentQuestionAnswerReq {
    question_id: String,
    answers: Value,
}

async fn studio_agent_answer_question(
    State(state): State<Arc<AppState>>,
    AxumPath(run_id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: AgentQuestionAnswerReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state
        .agent
        .answer_question(&run_id, &req.question_id, req.answers)
        .await
    {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

#[derive(Deserialize)]
struct ArtifactFeedbackReq {
    artifact_id: String,
    approved: bool,
    #[serde(default)]
    comment: Option<String>,
}

async fn studio_agent_artifact_feedback(
    State(state): State<Arc<AppState>>,
    AxumPath(run_id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: ArtifactFeedbackReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state
        .agent
        .respond_artifact_feedback(&run_id, &req.artifact_id, req.approved, req.comment)
        .await
    {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

#[derive(Deserialize)]
struct ArtifactsQuery {
    #[serde(default)]
    conv_id: Option<String>,
}

async fn studio_list_artifacts(Query(q): Query<ArtifactsQuery>) -> Response {
    let conv_id = q.conv_id.unwrap_or_else(|| "*".to_string());
    match tokio::task::spawn_blocking(move || list_artifacts(&conv_id)).await {
        Ok(artifacts) => Json(json!({ "artifacts": artifacts })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct SaveArtifactReq {
    #[serde(default)]
    conv_id: String,
    title: String,
    #[serde(default = "default_artifact_kind")]
    kind: String,
    content: String,
    #[serde(default)]
    artifact_id: Option<String>,
}

fn default_artifact_kind() -> String {
    "report".to_string()
}

async fn studio_save_artifact(body: Bytes) -> Response {
    let req: SaveArtifactReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let conv_id = if req.conv_id.trim().is_empty() {
        "global".to_string()
    } else {
        req.conv_id
    };
    match tokio::task::spawn_blocking(move || {
        save_artifact(
            &conv_id,
            &req.title,
            &req.kind,
            &req.content,
            req.artifact_id.as_deref(),
        )
    })
    .await
    {
        Ok(Ok(doc)) => Json(doc).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_get_artifact(AxumPath((conv_id, artifact_id)): AxumPath<(String, String)>) -> Response {
    match tokio::task::spawn_blocking(move || read_artifact(&conv_id, &artifact_id)).await {
        Ok(Ok(doc)) => Json(doc).into_response(),
        Ok(Err(e)) => (StatusCode::NOT_FOUND, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_delete_artifact(
    AxumPath((conv_id, artifact_id)): AxumPath<(String, String)>,
) -> Response {
    match tokio::task::spawn_blocking(move || delete_artifact(&conv_id, &artifact_id)).await {
        Ok(Ok(())) => Json(json!({ "ok": true })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ArtifactDiffQuery {
    from: u32,
    to: u32,
}

async fn studio_diff_artifact(
    AxumPath((conv_id, artifact_id)): AxumPath<(String, String)>,
    Query(q): Query<ArtifactDiffQuery>,
) -> Response {
    match tokio::task::spawn_blocking(move || {
        diff_artifact_versions(&conv_id, &artifact_id, q.from, q.to)
    })
    .await
    {
        Ok(Ok(diff)) => Json(json!({ "diff": diff })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ExtractDocumentReq {
    filename: String,
    content_base64: String,
}

// Only a browser on the same machine may request the server's system location.
// The remote-access proxy separately denies this route.
fn local_location_origin(headers: &HeaderMap) -> bool {
    if headers.contains_key("x-forwarded-for") || headers.contains_key("x-forwarded-host")
        || headers.contains_key("forwarded") {
        return false;
    }
    let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Ok(authority) = host.parse::<axum::http::uri::Authority>() else {
        return false;
    };
    if !matches!(authority.host(), "localhost" | "127.0.0.1" | "[::1]" | "::1") {
        return false;
    }
    headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())
        .is_some_and(|origin| origin == format!("http://{host}"))
}

async fn studio_system_location(
    axum::extract::ConnectInfo(peer): axum::extract::ConnectInfo<std::net::SocketAddr>,
    headers: HeaderMap,
) -> Response {
    if !peer.ip().is_loopback() || !local_location_origin(&headers) {
        return (StatusCode::FORBIDDEN, Json(json!({"error":"Localização do sistema disponível apenas no computador local."}))).into_response();
    }
    #[cfg(target_os = "linux")]
    {
        static LOCATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        let Ok(_guard) = LOCATION_LOCK.try_lock() else {
            return (StatusCode::TOO_MANY_REQUESTS, Json(json!({"error":"Consulta de localização em andamento."}))).into_response();
        };
        let mut command = tokio::process::Command::new("/usr/bin/python3");
        command.args(["-c", include_str!("system_location.py")])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        if let Ok(Ok(output)) = tokio::time::timeout(
            std::time::Duration::from_secs(18), command.output()
        ).await {
            if output.status.success() {
                if let Ok(value) = serde_json::from_slice::<Value>(&output.stdout) {
                    if value["latitude"].as_f64().is_some_and(|v| v.abs() <= 90.0)
                        && value["longitude"].as_f64().is_some_and(|v| v.abs() <= 180.0) {
                        return Json(value).into_response();
                    }
                }
            }
        }
    }
    (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error":"O serviço de localização do sistema não forneceu posição."}))).into_response()
}

async fn studio_extract_document(body: Bytes) -> Response {
    let req: ExtractDocumentReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let b64_clean = req
        .content_base64
        .split_once(";base64,")
        .map(|(_, rhs)| rhs)
        .unwrap_or(req.content_base64.as_str())
        .trim();
    let bytes = match base64::engine::general_purpose::STANDARD.decode(b64_clean) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("Base64 inválido: {}", e) })),
            )
                .into_response();
        }
    };
    let filename = req.filename;
    match tokio::task::spawn_blocking(move || extract_uploaded_document_text(&filename, &bytes))
        .await
    {
        Ok(Ok(doc)) => Json(doc).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct StudioWebSearchReq {
    query: String,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    fetch_top: Option<bool>,
}

async fn studio_web_search(body: Bytes) -> Response {
    let req: StudioWebSearchReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let query = req.query.trim().to_string();
    if query.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Campo 'query' é obrigatório" })),
        )
            .into_response();
    }
    let limit = req.limit.unwrap_or(5).clamp(1, 8);
    let fetch_top = req.fetch_top.unwrap_or(true);
    match execute_chat_web_grounding(&query, limit, fetch_top).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ConversationSearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    limit: Option<usize>,
}

async fn studio_search_conversations(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ConversationSearchQuery>,
) -> Response {
    let db = Arc::clone(&state.db);
    let query = q.q;
    let limit = q.limit.unwrap_or(30).clamp(1, 100);
    match tokio::task::spawn_blocking(move || db.search_messages_fts(&query, limit)).await {
        Ok(Ok(hits)) => Json(json!({ "hits": hits })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_update_conversation_meta(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let patch: ConversationMetaUpdate = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let client_id = headers
        .get("x-tensx-client-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let db = Arc::clone(&state.db);
    let id_for_db = id.clone();
    match tokio::task::spawn_blocking(move || db.update_conversation_meta(&id_for_db, patch)).await {
        Ok(Ok(updated)) => {
            if updated {
                state.broadcast_sync_event(json!({
                    "type": "conversation_updated",
                    "id": id,
                    "client_id": client_id,
                }));
                Json(json!({ "ok": true, "id": id })).into_response()
            } else {
                (
                    StatusCode::NOT_FOUND,
                    Json(json!({ "error": "Conversa não encontrada." })),
                )
                    .into_response()
            }
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ExportConvQuery {
    #[serde(default)]
    format: Option<String>,
}

async fn studio_export_conversation(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<ExportConvQuery>,
) -> Response {
    let fmt = q.format.unwrap_or_else(|| "md".to_string()).to_lowercase();
    let db = Arc::clone(&state.db);
    let is_json = fmt == "json";
    match tokio::task::spawn_blocking(move || {
        if is_json {
            db.export_conversation_json(&id)
        } else {
            db.export_conversation_markdown(&id)
        }
    })
    .await
    {
        Ok(Ok(Some((filename, content)))) => {
            let ct = if is_json {
                "application/json; charset=utf-8"
            } else {
                "text/markdown; charset=utf-8"
            };
            let mut resp = Response::new(axum::body::Body::from(content));
            let h = resp.headers_mut();
            h.insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
            if let Ok(disp) = HeaderValue::from_str(&format!("attachment; filename=\"{}\"", filename.replace('"', ""))) {
                h.insert(header::CONTENT_DISPOSITION, disp);
            }
            resp
        }
        Ok(Ok(None)) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Conversa não encontrada." })),
        )
            .into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct WorkspaceFileWriteReq {
    #[serde(default)]
    cwd: Option<String>,
    path: String,
    content: String,
}

async fn studio_files_write(body: Bytes) -> Response {
    let req: WorkspaceFileWriteReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match tokio::task::spawn_blocking(move || {
        let cp = CheckpointManager::new();
        write_workspace_file(&cwd_str, &req.path, &req.content, Some(&cp))
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct WorkspaceGrepQuery {
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    q: String,
    #[serde(default)]
    limit: Option<usize>,
}

async fn studio_files_grep(Query(q): Query<WorkspaceGrepQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    let query = q.q;
    let limit = q.limit.unwrap_or(100).clamp(1, 300);
    match tokio::task::spawn_blocking(move || search_workspace_content(&cwd_str, &query, limit))
        .await
    {
        Ok(Ok(hits)) => Json(json!({ "hits": hits })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_git_review(Query(q): Query<ExplorerTreeQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match tokio::task::spawn_blocking(move || git_workspace_review(&cwd_str)).await {
        Ok(Ok(summary)) => Json(summary).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct GitHunkReq {
    #[serde(default)]
    cwd: Option<String>,
    file: String,
    hunk_index: usize,
    action: String,
}

async fn studio_git_hunk(body: Bytes) -> Response {
    let req: GitHunkReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match tokio::task::spawn_blocking(move || {
        git_apply_hunk(&cwd_str, &req.file, req.hunk_index, &req.action)
    })
    .await
    {
        Ok(Ok(message)) => Json(json!({ "ok": true, "message": message })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct GitRevertFileReq {
    #[serde(default)]
    cwd: Option<String>,
    file: String,
}

async fn studio_git_revert_file(body: Bytes) -> Response {
    let req: GitRevertFileReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match tokio::task::spawn_blocking(move || git_revert_file(&cwd_str, &req.file)).await {
        Ok(Ok(message)) => Json(json!({ "ok": true, "message": message })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct PtyCreateReq {
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    cols: Option<u16>,
    #[serde(default)]
    rows: Option<u16>,
}

async fn studio_pty_create(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: PtyCreateReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    let cols = req.cols.unwrap_or(100).clamp(20, 400);
    let rows = req.rows.unwrap_or(28).clamp(5, 200);
    match state.pty.create_session(&cwd_str, cols, rows) {
        Ok(info) => Json(info).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn studio_pty_list(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({ "sessions": state.pty.list_sessions() })).into_response()
}

async fn studio_pty_kill(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.pty.kill_session(&id) {
        Ok(killed) => Json(json!({ "ok": killed })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn studio_pty_ws(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    ws: WebSocketUpgrade,
    guard: Option<axum::extract::Extension<crate::remote_access::RemoteSessionGuard>>,
) -> Response {
    let (scrollback, rx) = match state.pty.get_scrollback_and_subscribe(&id) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::NOT_FOUND, Json(json!({ "error": e }))).into_response();
        }
    };
    ws.on_upgrade(move |socket| handle_pty_ws_socket(socket, state, id, scrollback, rx, guard.map(|g| g.0)))
}

async fn handle_pty_ws_socket(
    socket: WebSocket,
    state: Arc<AppState>,
    id: String,
    scrollback: String,
    mut rx: broadcast::Receiver<String>,
    guard: Option<crate::remote_access::RemoteSessionGuard>,
) {
    let (mut sender, mut receiver) = socket.split();
    if !scrollback.is_empty() {
        let init_msg = json!({ "type": "output", "data": scrollback }).to_string();
        if sender.send(WsMessage::Text(init_msg)).await.is_err() {
            return;
        }
    }

    let send_guard = guard.clone();
    let send_task = tokio::spawn(async move {
        loop {
            if send_guard.as_ref().is_some_and(|g| !g.valid()) { break; }
            let received = tokio::select! {
                result = rx.recv() => result,
                _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => continue,
            };
            match received {
                Ok(chunk) => {
                    let msg = json!({ "type": "output", "data": chunk }).to_string();
                    if sender.send(WsMessage::Text(msg)).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    loop {
        if guard.as_ref().is_some_and(|g| !g.valid()) { break; }
        let msg = tokio::select! {
            msg = receiver.next() => msg,
            _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => continue,
        };
        let Some(Ok(msg)) = msg else { break; };
        match msg {
            WsMessage::Text(txt) => {
                if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                    let kind = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if kind == "input" {
                        if let Some(data) = val.get("data").and_then(|v| v.as_str()) {
                            let _ = state.pty.write_input(&id, data.as_bytes());
                        }
                    } else if kind == "resize" {
                        let cols = val.get("cols").and_then(|v| v.as_u64()).unwrap_or(100) as u16;
                        let rows = val.get("rows").and_then(|v| v.as_u64()).unwrap_or(28) as u16;
                        let _ = state.pty.resize(&id, cols.clamp(20, 400), rows.clamp(5, 200));
                    }
                } else {
                    let _ = state.pty.write_input(&id, txt.as_bytes());
                }
            }
            WsMessage::Binary(bin) => {
                let _ = state.pty.write_input(&id, &bin);
            }
            WsMessage::Close(_) => break,
            _ => {}
        }
    }
    send_task.abort();
}

async fn studio_list_hooks() -> Response {
    Json(json!({ "hooks": list_hooks() })).into_response()
}

async fn studio_upsert_hook(body: Bytes) -> Response {
    let hook: StudioHook = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match upsert_hook(hook) {
        Ok(saved) => Json(saved).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn studio_delete_hook(AxumPath(id): AxumPath<String>) -> Response {
    match delete_hook(&id) {
        Ok(deleted) => Json(json!({ "ok": deleted })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn studio_project_detected_rules(Query(q): Query<ExplorerTreeQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match tokio::task::spawn_blocking(move || detect_project_rules(&cwd_str)).await {
        Ok(rules) => Json(json!({ "rules": rules })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_bundles_export() -> Response {
    match tokio::task::spawn_blocking(export_customization_bundle).await {
        Ok(Ok(bundle)) => Json(bundle).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct BundleImportReq {
    bundle: CustomizationBundle,
    #[serde(default)]
    merge: Option<bool>,
}

async fn studio_bundles_import(body: Bytes) -> Response {
    let req: BundleImportReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let merge = req.merge.unwrap_or(true);
    match tokio::task::spawn_blocking(move || import_customization_bundle(req.bundle, merge)).await {
        Ok(Ok(res)) => Json(json!({ "ok": true, "imported": res })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_list_workflows(Query(q): Query<ExplorerTreeQuery>) -> Response {
    let cwd = resolve_studio_cwd(q.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match tokio::task::spawn_blocking(move || {
        let workflows = list_workflows(Some(&cwd_str));
        let runs = list_workflow_runs(20);
        json!({ "workflows": workflows, "runs": runs })
    })
    .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_upsert_workflow(body: Bytes) -> Response {
    let wf: WorkflowDefinition = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match upsert_workflow(wf) {
        Ok(saved) => Json(saved).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn studio_delete_workflow(AxumPath(id): AxumPath<String>) -> Response {
    match delete_workflow(&id) {
        Ok(deleted) => Json(json!({ "ok": deleted })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

#[derive(Deserialize, Default)]
struct RunWorkflowReq {
    #[serde(default)]
    cwd: Option<String>,
}

async fn studio_run_workflow(
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: RunWorkflowReq = if body.is_empty() {
        RunWorkflowReq::default()
    } else {
        match parse_json_lenient(&body) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let cwd_str = cwd.to_string_lossy().to_string();
    match run_workflow_shell_steps(&id, &cwd_str).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

#[derive(Deserialize, Default)]
struct NotifyTestReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    body: Option<String>,
}

async fn studio_notify_test(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: NotifyTestReq = if body.is_empty() {
        NotifyTestReq::default()
    } else {
        match parse_json_lenient(&body) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };
    let title = req.title.unwrap_or_else(|| "TensX Studio".to_string());
    let msg = req
        .body
        .unwrap_or_else(|| "Notificações ao vivo ativas neste navegador.".to_string());
    state.broadcast_notification(&title, &msg, "tensx_test", None);
    Json(json!({ "ok": true })).into_response()
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Response {
    let mm = state.snapshot_active().metrics;
    let body = format!(
        concat!(
            "# HELP tensx_requests_total Total de requisições de inferência aceitas\n",
            "# TYPE tensx_requests_total counter\n",
            "tensx_requests_total {}\n",
            "# HELP tensx_tokens_generated_total Total de tokens gerados\n",
            "# TYPE tensx_tokens_generated_total counter\n",
            "tensx_tokens_generated_total {}\n",
            "# HELP tensx_cancelled_total Total de gerações canceladas por desconexão do cliente\n",
            "# TYPE tensx_cancelled_total counter\n",
            "tensx_cancelled_total {}\n",
            "# HELP tensx_queue_rejected_total Total de requisições rejeitadas (503 fila cheia)\n",
            "# TYPE tensx_queue_rejected_total counter\n",
            "tensx_queue_rejected_total {}\n",
            "# HELP tensx_queue_in_flight Requisições em execução ou aguardando GPU\n",
            "# TYPE tensx_queue_in_flight gauge\n",
            "tensx_queue_in_flight {}\n",
            "# HELP tensx_vram_free_bytes Memória VRAM livre na GPU\n",
            "# TYPE tensx_vram_free_bytes gauge\n",
            "tensx_vram_free_bytes {}\n",
            "# HELP tensx_vram_total_bytes Memória VRAM total da GPU\n",
            "# TYPE tensx_vram_total_bytes gauge\n",
            "tensx_vram_total_bytes {}\n",
            "# HELP tensx_moe_cache_hits_total Acertos no cache LRU de especialistas MoE na VRAM\n",
            "# TYPE tensx_moe_cache_hits_total counter\n",
            "tensx_moe_cache_hits_total {}\n",
            "# HELP tensx_moe_cache_misses_total Faltas no cache LRU de especialistas MoE na VRAM\n",
            "# TYPE tensx_moe_cache_misses_total counter\n",
            "tensx_moe_cache_misses_total {}\n",
            "# HELP tensx_prefix_cache_hits_total Acertos no Prefix Cache (VRAM + RAM multi-conversa)\n",
            "# TYPE tensx_prefix_cache_hits_total counter\n",
            "tensx_prefix_cache_hits_total {}\n",
            "# HELP tensx_prefix_cache_tokens_saved_total Tokens de prefill poupados pelo Prefix Cache\n",
            "# TYPE tensx_prefix_cache_tokens_saved_total counter\n",
            "tensx_prefix_cache_tokens_saved_total {}\n",
            "# HELP tensx_uptime_seconds Tempo de atividade do servidor TensX\n",
            "# TYPE tensx_uptime_seconds gauge\n",
            "tensx_uptime_seconds {}\n",
        ),
        state.metrics.requests_total.load(Ordering::Relaxed),
        state.metrics.tokens_generated_total.load(Ordering::Relaxed),
        state.metrics.cancelled_total.load(Ordering::Relaxed),
        state.metrics.queue_rejected_total.load(Ordering::Relaxed),
        state.metrics.queue_in_flight.load(Ordering::Relaxed),
        mm.vram_free_bytes,
        mm.vram_total_bytes,
        mm.moe_hits,
        mm.moe_misses,
        mm.prefix_hits,
        mm.prefix_tokens_saved,
        state.metrics.started_at.elapsed().as_secs(),
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

async fn api_tags(State(state): State<Arc<AppState>>) -> Json<Value> {
    let models: Vec<TagModel> = state
        .catalog
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|d| d.supported)
        .map(|d| TagModel {
            name: d.name.clone(),
            model: d.name.clone(),
            size: d.size_bytes,
            details: json!({
                "format": "tensx-v1",
                "family": d.family,
                "experimental": tensx_architectures::find(&d.family).is_some_and(|a| a.experimental),
                "thinking_mode": thinking_mode(&d.family, d.reasoning),
                "capabilities": {
                    "vision": d.vision,
                    "tools": tensx_architectures::find(&d.family).is_some_and(|a| a.capabilities.tools),
                    "thinking": thinking_mode(&d.family, d.reasoning) != "unsupported"
                },
                "quantization_level": "BF16-lossless-WXE1"
            }),
        })
        .collect();
    Json(json!({ "models": models }))
}

async fn api_ps(State(state): State<Arc<AppState>>) -> Json<Value> {
    let snap = state.snapshot_active();
    if snap.loaded {
        Json(json!({
            "models": [{
                "name": snap.name,
                "model": snap.name,
                "size": snap.vram_bytes,
                "size_vram": snap.vram_bytes,
                "details": {
                    "format": "tensx-v1",
                    "family": snap.family,
                    "quantization_level": "BF16-lossless-WXE1"
                }
            }]
        }))
    } else {
        Json(json!({ "models": [] }))
    }
}

async fn api_show(State(state): State<Arc<AppState>>) -> Json<Value> {
    let snap = state.snapshot_active();
    let reasoning = state.catalog.read().unwrap_or_else(|e| e.into_inner())
        .get(&snap.name).is_some_and(|m| m.reasoning);
    let mut caps = vec!["completion"];
    if let Some(arch) = tensx_architectures::find(&snap.family) {
        if arch.capabilities.tools {
            caps.push("tools");
        }
        if thinking_mode(&snap.family, reasoning) != "unsupported" {
            caps.push("thinking");
        }
    }
    if snap.has_vision {
        caps.push("vision");
    }
    Json(json!({
        "model": snap.name,
        "format": "tensx-v1",
        "quantization_level": "BF16-lossless-WXE1",
        "thinking_mode": thinking_mode(&snap.family, reasoning),
        "capabilities": caps
    }))
}

async fn v1_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let data: Vec<Value> = state
        .catalog
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|d| {
            json!({
                "id": d.name,
                "object": "model",
                "owned_by": "tensx"
            })
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data
    }))
}

async fn api_generate(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: OllamaGenerateReq = match parse_json_lenient(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };
    let max_tokens = extract_num_predict(&req.options, default_output_budget(&state.cfg, 512));
    if let Some(resp) = validate_output_budget(&state.cfg, max_tokens) { return resp; }
    let sampling = extract_sampling_ollama(&req.options);
    let stops = extract_stop_sequences(req.options.as_ref().and_then(|o| o.get("stop")));
    let spec_k = state.cfg.spec_k;
    let req_model = match resolve_requested_model(&state, req.model.as_deref(), &req.prompt, req.prompt.chars().count(), Default::default()) {
        Ok(model) => model,
        Err(e) => return routing_error(e),
    };
    let prompt = req.prompt;

    if !req.stream {
        let st = Arc::clone(&state);
        let res = tokio::task::spawn_blocking(move || -> std::result::Result<(String, String, usize, f64), (StatusCode, String)> {
            let _g = guard;
            let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
            let (model, mname) = st
                .ensure_model_loaded(&mut slot, req_model.as_deref())
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            model.bind_current_thread().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let enc = model
                .tokenizer()
                .encode(prompt.as_str(), false)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            check_context_limit(enc.get_ids().len(), model.max_seq())?;
            let mut acc_ids: Vec<u32> = Vec::new();
            let gen = model
                .generate_controlled(enc.get_ids(), None, &[], max_tokens, true, spec_k, &sampling, None, |tid| {
                    acc_ids.push(tid);
                    if !stops.is_empty() {
                        if let Ok(cur) = model.tokenizer().decode(&acc_ids, true) {
                            let (_, hit) = trim_stop_sequences(&cur, &stops);
                            if hit {
                                return false;
                            }
                        }
                    }
                    true
                })
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            st.metrics
                .tokens_generated_total
                .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
            let raw = model
                .tokenizer()
                .decode(&gen.generated_ids, true)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let (text, _) = trim_stop_sequences(&raw, &stops);
            Ok((mname, text, gen.generated_ids.len(), gen.decode_seconds))
        })
        .await;
        return match res {
            Ok(Ok((mname, text, count, dec_s))) => Json(json!({
                "model": mname,
                "response": text,
                "done": true,
                "eval_count": count,
                "eval_duration": (dec_s * 1e9) as u64
            }))
            .into_response(),
            Ok(Err((code, msg))) => (code, Json(json!({"error": {"message": msg}}))).into_response(),
            Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro na geração").into_response(),
        };
    }

    let (ready_tx, ready_rx) = oneshot::channel::<std::result::Result<(), (StatusCode, String)>>();
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let mut pending_guard = PendingCancelGuard::new(Arc::clone(&cancel), Arc::clone(&state));
    let st = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
        if cancel_bg.load(Ordering::Relaxed) {
            finished_bg.store(true, Ordering::Relaxed);
            return;
        }
        let (model, mname) = match st.ensure_model_loaded(&mut slot, req_model.as_deref()) {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err((StatusCode::BAD_REQUEST, e.to_string())));
                return;
            }
        };
        if let Err(e) = model.bind_current_thread() {
            let _ = ready_tx.send(Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())));
            return;
        }
        let enc = match model.tokenizer().encode(prompt.as_str(), false) {
            Ok(e) => e,
            Err(e) => {
                let _ = ready_tx.send(Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())));
                return;
            }
        };
        if let Err(err) = check_context_limit(enc.get_ids().len(), model.max_seq()) {
            let _ = ready_tx.send(Err(err));
            return;
        }
        let _ = ready_tx.send(Ok(()));
        // Envia chunk inicial imediato + keepalive a cada 10s durante prefill longo para evitar timeout HTTP/3 QUIC (Cloudflare)
        let first_emitted = Arc::new(AtomicBool::new(false));
        let keepalive_tx = tx.clone();
        let keepalive_model = mname.clone();
        let keepalive_first = Arc::clone(&first_emitted);
        let keepalive_done = Arc::clone(&finished_bg);
        let keepalive_cancel = Arc::clone(&cancel_bg);
        let prefill_prog = Arc::new(tensx_model::PrefillProgress::default());
        let keepalive_prog = Arc::clone(&prefill_prog);
        let _ = tx.send(
            json!({
                "model": mname,
                "response": "",
                "done": false,
                "prefill_done": 0,
                "prefill_total": enc.get_ids().len(),
                "prefix_cached": 0
            })
            .to_string()
                + "\n",
        );
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(800));
            ticker.tick().await;
            let mut last_sent = (usize::MAX, usize::MAX, usize::MAX);
            let mut idle_ticks = 0u32;
            loop {
                ticker.tick().await;
                if keepalive_first.load(Ordering::Relaxed)
                    || keepalive_done.load(Ordering::Relaxed)
                    || keepalive_cancel.load(Ordering::Relaxed)
                {
                    break;
                }
                let cur = (
                    keepalive_prog.done.load(Ordering::Relaxed),
                    keepalive_prog.total.load(Ordering::Relaxed),
                    keepalive_prog.cached.load(Ordering::Relaxed),
                );
                idle_ticks += 1;
                if cur == last_sent && idle_ticks < 10 {
                    continue;
                }
                last_sent = cur;
                idle_ticks = 0;
                let ka = json!({
                    "model": keepalive_model,
                    "response": "",
                    "done": false,
                    "prefill_done": cur.0,
                    "prefill_total": cur.1,
                    "prefix_cached": cur.2
                })
                .to_string()
                    + "\n";
                if keepalive_tx.send(ka).is_err() {
                    break;
                }
            }
        });

        let mut acc_ids: Vec<u32> = Vec::new();
        let mut emitted_len = 0usize;
        let res = model.generate_controlled_with_progress(
            enc.get_ids(),
            None,
            &[],
            max_tokens,
            true,
            spec_k,
            &sampling,
            Some(&cancel_bg),
            Some(&prefill_prog),
            |tid| {
                first_emitted.store(true, Ordering::Relaxed);
                acc_ids.push(tid);
                if let Ok(cur) = model.tokenizer().decode(&acc_ids, true) {
                    let (trimmed, hit_stop) = trim_stop_sequences(&cur, &stops);
                    if let Some(delta) = next_safe_stream_delta(&trimmed, &mut emitted_len, &stops, hit_stop) {
                        let line = json!({
                            "model": mname,
                            "response": delta,
                            "done": false
                        })
                        .to_string()
                            + "\n";
                        if tx.send(line).is_err() {
                            return false;
                        }
                    }
                    if hit_stop {
                        return false;
                    }
                }
                true
            },
        );
        if let Ok(gen) = res {
            st.metrics
                .tokens_generated_total
                .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
            if !cancel_bg.load(Ordering::Relaxed) {
                if let Ok(cur) = model.tokenizer().decode(&acc_ids, true) {
                    let (trimmed, _) = trim_stop_sequences(&cur, &stops);
                    if let Some(delta) = next_safe_stream_delta(&trimmed, &mut emitted_len, &stops, true) {
                        let line = json!({
                            "model": mname,
                            "response": delta,
                            "done": false
                        })
                        .to_string()
                            + "\n";
                        let _ = tx.send(line);
                    }
                }
                let done_line = json!({
                    "model": mname,
                    "response": "",
                    "done": true,
                    "eval_count": gen.generated_ids.len(),
                    "eval_duration": (gen.decode_seconds * 1e9) as u64
                })
                .to_string()
                    + "\n";
                let _ = tx.send(done_line);
            }
        }
        st.refresh_active_snapshot(&slot);
        finished_bg.store(true, Ordering::Relaxed);
    });

    match ready_rx.await {
        Ok(Ok(())) => {
            pending_guard.disarm();
            let stream = CancelOnDropStreamGlobal {
                inner: UnboundedReceiverStream::new(rx),
                cancel,
                finished,
                state: Arc::clone(&state),
            };
            (
                [
                    (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
                    (header::CACHE_CONTROL, "no-cache, no-transform"),
                    (header::HeaderName::from_static("x-accel-buffering"), "no"),
                ],
                axum::body::Body::from_stream(stream),
            )
                .into_response()
        }
        Ok(Err((code, msg))) => {
            pending_guard.disarm();
            (code, Json(json!({"error": {"message": msg}}))).into_response()
        }
        Err(_) => {
            pending_guard.disarm();
            (StatusCode::INTERNAL_SERVER_ERROR, "Erro ao inicializar geração").into_response()
        }
    }
}

async fn api_chat(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: OllamaChatReq = match parse_json_lenient(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let json_mode = match ollama_json_mode(req.format.as_ref()) {
        Ok(mode) => mode,
        Err(message) => return (StatusCode::BAD_REQUEST, Json(json!({
            "error": {"message": message}
        }))).into_response(),
    };
    if json_mode && req.tools.as_ref().is_some_and(|t| !t.is_empty()) {
        return (StatusCode::BAD_REQUEST, Json(json!({
            "error": {"message": "format=json não pode ser combinado com tools"}
        }))).into_response();
    }
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };
    let image_sources = restrict_image_sources(
        &state.cfg, req.messages.iter().flat_map(|m| m.image_sources()).collect(),
    );
    let max_tokens = extract_num_predict(&req.options, default_output_budget(&state.cfg, 2048));
    if let Some(resp) = validate_output_budget(&state.cfg, max_tokens) { return resp; }
    let sampling = extract_sampling_ollama(&req.options);
    let stops = extract_stop_sequences(req.options.as_ref().and_then(|o| o.get("stop")));
    let spec_k = state.cfg.spec_k;
    let (req_model, enable_thinking) = match resolve_chat_model(&state, req.model.as_deref(), &req.messages, req.tools.as_ref().is_some_and(|t| !t.is_empty()), req.think) {
        Ok(result) => result,
        Err(e) => return routing_error(e),
    };
    // Direct location lookups use the authorized local reference rather than
    // asking a language model to reverse-geocode coordinates.
    if !json_mode && req.tools.as_ref().is_none_or(|tools| tools.is_empty())
        && req.messages.last().is_some_and(|m| m.role == "user" && m.image_sources().is_empty()
            && crate::harness::direct_location_question(&m.content_text()))
    {
        if let Some(context) = req.tensx_context.as_ref() {
            let answer = match context.region.as_ref() {
                Some(region) => match region.location_answer() {
                    Ok(answer) => answer,
                    Err(error) => return routing_error(error),
                },
                None => "Não consegui obter a localização neste pedido. Verifique se a localização está ativada no Studio.".into(),
            };
            let model = req_model.clone().unwrap_or_else(|| {
                state.default_model.read().unwrap_or_else(|e| e.into_inner()).clone()
            });
            let response = json!({"model":model, "message":{"role":"assistant", "content":answer},
                "done":true, "done_reason":"stop", "eval_count":0, "eval_duration":0});
            if req.stream {
                return ([(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
                    (header::CACHE_CONTROL, "no-cache, no-transform")],
                    response.to_string() + "\n").into_response();
            }
            return Json(response).into_response();
        }
    }
    let messages = match crate::harness::prepare(req.messages, req.tensx_context.as_ref()) {
        Ok(messages) => messages,
        Err(e) => return routing_error(e),
    };
    let tools = req.tools;

    if !req.stream {
        let st = Arc::clone(&state);
        let stops_bg = stops.clone();
        let tools_bg = tools.clone();
        let res = tokio::task::spawn_blocking(
            move || -> std::result::Result<(String, String, String, bool, usize, f64), (StatusCode, String)> {
                let _g = guard;
                let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
                let (model, mname) = st
                    .ensure_model_loaded(&mut slot, req_model.as_deref())
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                model
                    .bind_current_thread()
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                let (prompt, started_think) =
                    format_validated_chat_prompt(model, &messages, tools_bg.as_deref(), enable_thinking, json_mode)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                let (prompt_ids, vis_embeds, img_grids) = encode_prompt_and_images(model, &prompt, &image_sources)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                check_context_limit(prompt_ids.len(), model.max_seq())?;
                let ve = if vis_embeds.is_empty() {
                    None
                } else {
                    Some(vis_embeds.as_slice())
                };
                let mut acc_ids: Vec<u32> = Vec::new();
                let gen = model
                    .generate_controlled(
                        &prompt_ids,
                        ve,
                        &img_grids,
                        max_tokens,
                        true,
                        spec_k,
                        &sampling,
                        None,
                        |tid| {
                            acc_ids.push(tid);
                            if !stops_bg.is_empty() {
                                if let Ok(raw) = model.tokenizer().decode(&acc_ids, false) {
                                    let (_th, ct) = split_thinking(&raw, started_think);
                                    let (_, hit) = trim_stop_sequences(&ct, &stops_bg);
                                    if hit {
                                        return false;
                                    }
                                }
                            }
                            true
                        },
                    )
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                st.metrics
                    .tokens_generated_total
                    .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
                let raw = model
                    .tokenizer()
                    .decode(&gen.generated_ids, false)
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                Ok((model.family().to_string(), mname, raw, started_think, gen.generated_ids.len(), gen.decode_seconds))
            },
        )
        .await;
        return match res {
            Ok(Ok((family, mname, raw, started_think, count, dec_s))) => {
                let (thinking, body_text) = split_thinking(&raw, started_think);
                let (body_trimmed, _) = trim_stop_sequences(&body_text, &stops);
                let (clean, _oai, ollama_tcs) = parse_tool_calls_for_family(&family, &body_trimmed, tools.as_deref());
                let clean = if json_mode {
                    match crate::harness::normalize_json_output(&clean) {
                        Some(valid) => valid.to_owned(),
                        None => return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({
                            "error": {"message": "O modelo não produziu JSON válido"}
                        }))).into_response(),
                    }
                } else { clean };
                let mut msg = json!({"role": "assistant", "content": clean});
                if !thinking.is_empty() {
                    msg["thinking"] = Value::String(thinking);
                }
                if !ollama_tcs.is_empty() {
                    msg["tool_calls"] = Value::Array(ollama_tcs);
                }
                Json(json!({
                    "model": mname,
                    "message": msg,
                    "done": true,
                    "done_reason": if count >= max_tokens && msg.get("tool_calls").is_none() { "length" } else { "stop" },
                    "eval_count": count,
                    "eval_duration": (dec_s * 1e9) as u64
                }))
                .into_response()
            }
            Ok(Err((code, msg))) => (code, Json(json!({"error": {"message": msg}}))).into_response(),
            Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro no chat").into_response(),
        };
    }

    // Send the first chunk before waiting for the model lock or loading weights.
    // A cold start can otherwise exceed the reverse proxy's response timeout.
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let (completion_tx, completion_rx) = watch::channel(());
    let stream_model = req_model.clone().unwrap_or_else(|| {
        state.default_model.read().unwrap_or_else(|e| e.into_inner()).clone()
    });
    let _ = tx.send(json!({
        "model": stream_model,
        "message": {"role": "assistant", "content": ""},
        "done": false, "stage": "waiting"
    }).to_string() + "\n");
    spawn_chat_heartbeat(
        tx.clone(), stream_model.clone(), Arc::clone(&cancel), completion_rx,
        std::time::Duration::from_secs(10),
    );
    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let st = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _completion = ChatStreamCompletion {
            finished: Arc::clone(&finished_bg),
            _signal: completion_tx,
        };
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
        if cancel_bg.load(Ordering::Relaxed) {
            return;
        }
        let _ = tx.send(json!({
            "model": stream_model,
            "message": {"role": "assistant", "content": ""},
            "done": false, "stage": "preparing"
        }).to_string() + "\n");
        let (model, mname) = match st.ensure_model_loaded(&mut slot, req_model.as_deref()) {
            Ok(v) => v,
            Err(e) => {
                send_chat_stream_error(&tx, StatusCode::BAD_REQUEST, e.to_string());
                return;
            }
        };
        if cancel_bg.load(Ordering::Relaxed) {
            st.refresh_active_snapshot(&slot);
            return;
        }
        if let Err(e) = model.bind_current_thread() {
            send_chat_stream_error(&tx, StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            return;
        }
        let (prompt, started_think) = match format_validated_chat_prompt(
            model,
            &messages,
            tools.as_deref(),
            enable_thinking,
            json_mode,
        ) {
            Ok(p) => p,
            Err(e) => {
                send_chat_stream_error(&tx, StatusCode::BAD_REQUEST, e.to_string());
                return;
            }
        };
        let (prompt_ids, vis_embeds, img_grids) =
            match encode_prompt_and_images(model, &prompt, &image_sources) {
                Ok(v) => v,
                Err(e) => {
                    send_chat_stream_error(&tx, StatusCode::BAD_REQUEST, e.to_string());
                    return;
                }
            };
        if let Err(err) = check_context_limit(prompt_ids.len(), model.max_seq()) {
            send_chat_stream_error(&tx, err.0, err.1);
            return;
        }
        // Envia chunk inicial imediato + keepalive a cada 10s durante prefill longo para evitar timeout HTTP/3 QUIC (Cloudflare)
        let first_emitted = Arc::new(AtomicBool::new(false));
        let keepalive_tx = tx.clone();
        let keepalive_model = mname.clone();
        let keepalive_first = Arc::clone(&first_emitted);
        let keepalive_done = Arc::clone(&finished_bg);
        let keepalive_cancel = Arc::clone(&cancel_bg);
        let _ = tx.send(
            json!({
                "model": mname,
                "message": {"role": "assistant", "content": ""},
                "done": false,
                "prefill_done": 0,
                "prefill_total": prompt_ids.len(),
                "prefix_cached": 0
            })
            .to_string()
                + "\n",
        );
        let prefill_prog = Arc::new(tensx_model::PrefillProgress::default());
        let keepalive_prog = Arc::clone(&prefill_prog);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(800));
            ticker.tick().await;
            let mut last_sent = (usize::MAX, usize::MAX, usize::MAX);
            let mut idle_ticks = 0u32;
            loop {
                ticker.tick().await;
                if keepalive_first.load(Ordering::Relaxed)
                    || keepalive_done.load(Ordering::Relaxed)
                    || keepalive_cancel.load(Ordering::Relaxed)
                {
                    break;
                }
                let cur = (
                    keepalive_prog.done.load(Ordering::Relaxed),
                    keepalive_prog.total.load(Ordering::Relaxed),
                    keepalive_prog.cached.load(Ordering::Relaxed),
                );
                idle_ticks += 1;
                if cur == last_sent && idle_ticks < 10 {
                    continue;
                }
                last_sent = cur;
                idle_ticks = 0;
                let ka = json!({
                    "model": keepalive_model,
                    "message": {"role": "assistant", "content": ""},
                    "done": false,
                    "prefill_done": cur.0,
                    "prefill_total": cur.1,
                    "prefix_cached": cur.2
                })
                .to_string()
                    + "\n";
                if keepalive_tx.send(ka).is_err() {
                    break;
                }
            }
        });

        let ve = if vis_embeds.is_empty() {
            None
        } else {
            Some(vis_embeds.as_slice())
        };
        let has_tools = tools.as_deref().is_some_and(|t| !t.is_empty());
        let mut acc_ids: Vec<u32> = Vec::new();
        let mut emitted_think_len = 0usize;
        let mut emitted_content_len = 0usize;
        let mut last_content_full = String::new();
        let res = model.generate_controlled_with_progress(
            &prompt_ids,
            ve,
            &img_grids,
            max_tokens,
            true,
            spec_k,
            &sampling,
            Some(&cancel_bg),
            Some(&prefill_prog),
            |tid| {
                first_emitted.store(true, Ordering::Relaxed);
                acc_ids.push(tid);
                if let Ok(raw) = model.tokenizer().decode(&acc_ids, false) {
                    let (cur_think, cur_content_raw) = split_thinking(&raw, started_think);
                    if let Some(delta) = next_safe_stream_delta(&cur_think, &mut emitted_think_len, &[], false) {
                        let line = json!({
                            "model": mname,
                            "message": {"role": "assistant", "content": "", "thinking": delta},
                            "done": false
                        })
                        .to_string()
                            + "\n";
                        if tx.send(line).is_err() {
                            return false;
                        }
                    }
                    let (trimmed, hit_stop) = trim_stop_sequences(&cur_content_raw, &stops);
                    last_content_full = trimmed.clone();
                    let safe_text = streamable_for_family(model.family(), &trimmed, has_tools, false);
                    if let Some(delta) = (!json_mode).then(|| next_safe_stream_delta(safe_text, &mut emitted_content_len, &stops, hit_stop && !has_tools)).flatten() {
                        let line = json!({
                            "model": mname,
                            "message": {"role": "assistant", "content": delta},
                            "done": false
                        })
                        .to_string()
                            + "\n";
                        if tx.send(line).is_err() {
                            return false;
                        }
                    }
                    if hit_stop {
                        return false;
                    }
                }
                true
            },
        );
        if let Err(ref e) = res {
            if !cancel_bg.load(Ordering::Relaxed) {
                send_chat_stream_error(&tx, StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        }
        if let Ok(gen) = res {
            st.metrics
                .tokens_generated_total
                .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
            if !cancel_bg.load(Ordering::Relaxed) {
                let (clean_final, _oai, ollama_tcs) = parse_tool_calls_for_family(model.family(), &last_content_full, tools.as_deref());
                let normalized_json = if json_mode {
                    match crate::harness::normalize_json_output(&clean_final) {
                        Some(valid) => Some(valid),
                        None => {
                            let _ = tx.send(json!({"error": "O modelo não produziu JSON válido"}).to_string() + "\n");
                            st.refresh_active_snapshot(&slot);
                            finished_bg.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                } else { None };
                let final_flush_src = streamable_for_family(model.family(), &last_content_full, has_tools, true);
                let flush_target = if let Some(valid) = normalized_json {
                    valid
                } else if ollama_tcs.is_empty() && !has_tools {
                    final_flush_src
                } else if ollama_tcs.is_empty() {
                    clean_final.as_str()
                } else {
                    final_flush_src
                };
                if let Some(delta) = next_safe_stream_delta(flush_target, &mut emitted_content_len, &stops, true) {
                    let line = json!({
                        "model": mname,
                        "message": {"role": "assistant", "content": delta},
                        "done": false
                    })
                    .to_string()
                        + "\n";
                    let _ = tx.send(line);
                }
                let mut msg = json!({"role": "assistant", "content": ""});
                if !ollama_tcs.is_empty() {
                    msg["tool_calls"] = Value::Array(ollama_tcs);
                }
                let cached_toks = prefill_prog.cached.load(Ordering::Relaxed);
                let done_line = json!({
                    "model": mname,
                    "message": msg,
                    "done": true,
                    "done_reason": if gen.generated_ids.len() >= max_tokens && msg.get("tool_calls").is_none() { "length" } else { "stop" },
                    "prefix_cached": cached_toks,
                    "eval_count": gen.generated_ids.len(),
                    "eval_duration": (gen.decode_seconds * 1e9) as u64
                })
                .to_string()
                    + "\n";
                let _ = tx.send(done_line);
            }
        }
        st.refresh_active_snapshot(&slot);
        finished_bg.store(true, Ordering::Relaxed);
    });

    let stream = CancelOnDropStreamGlobal {
        inner: UnboundedReceiverStream::new(rx),
        cancel,
        finished,
        state,
    };
    (
        [
            (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache, no-transform"),
            (header::HeaderName::from_static("x-accel-buffering"), "no"),
        ],
        axum::body::Body::from_stream(stream),
    )
        .into_response()
}

async fn v1_chat_completions(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: OpenAiChatReq = match parse_json_lenient(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };
    let thinking = match (req.enable_thinking, req.reasoning_effort.as_deref()) {
        (Some(b), _) => Some(b),
        (None, Some("off")) => Some(false),
        (None, Some(_)) => Some(true),
        (None, None) => None,
    };
    let json_mode = req
        .response_format
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .is_some_and(|t| t == "json_object" || t == "json_schema");
    let image_sources = restrict_image_sources(
        &state.cfg, req.messages.iter().flat_map(|m| m.image_sources()).collect(),
    );
    let max_tokens = req.max_completion_tokens.or(req.max_tokens)
        .unwrap_or_else(|| default_output_budget(&state.cfg, 2048));
    if let Some(resp) = validate_output_budget(&state.cfg, max_tokens) { return resp; }
    let sampling = extract_sampling_openai(&req);
    let stops = extract_stop_sequences(req.stop.as_ref());
    let spec_k = state.cfg.spec_k;
    let wants_tools = !req.tool_choice.as_ref().and_then(Value::as_str).is_some_and(|s| s.eq_ignore_ascii_case("none"))
        && req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let (req_model, enable_thinking) = match resolve_chat_model(&state, req.model.as_deref(), &req.messages, wants_tools, thinking) {
        Ok(result) => result,
        Err(e) => return routing_error(e),
    };
    let messages = match crate::harness::prepare(req.messages, req.tensx_context.as_ref()) {
        Ok(messages) => messages,
        Err(e) => return routing_error(e),
    };
    let tool_choice_none = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let tools = if tool_choice_none { None } else { req.tools };
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let cmpl_id = next_completion_id();
    let created_ts = unix_timestamp_secs();

    if !req.stream {
        let st = Arc::clone(&state);
        let stops_bg = stops.clone();
        let tools_bg = tools.clone();
        let res = tokio::task::spawn_blocking(
            move || -> std::result::Result<(String, String, String, bool, usize, usize, bool), (StatusCode, String)> {
                let _g = guard;
                let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
                let (model, mname) = st
                    .ensure_model_loaded(&mut slot, req_model.as_deref())
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                model
                    .bind_current_thread()
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                let (prompt, started_think) =
                    format_validated_chat_prompt(model, &messages, tools_bg.as_deref(), enable_thinking, json_mode)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                let (prompt_ids, vis_embeds, img_grids) = encode_prompt_and_images(model, &prompt, &image_sources)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                check_context_limit(prompt_ids.len(), model.max_seq())?;
                let p_len = prompt_ids.len();
                let ve = if vis_embeds.is_empty() {
                    None
                } else {
                    Some(vis_embeds.as_slice())
                };
                let mut acc_ids: Vec<u32> = Vec::new();
                let mut hit_stop_seq = false;
                let gen = model
                    .generate_controlled(
                        &prompt_ids,
                        ve,
                        &img_grids,
                        max_tokens,
                        true,
                        spec_k,
                        &sampling,
                        None,
                        |tid| {
                            acc_ids.push(tid);
                            if !stops_bg.is_empty() {
                                if let Ok(raw) = model.tokenizer().decode(&acc_ids, false) {
                                    let (_th, ct) = split_thinking(&raw, started_think);
                                    let (_, hit) = trim_stop_sequences(&ct, &stops_bg);
                                    if hit {
                                        hit_stop_seq = true;
                                        return false;
                                    }
                                }
                            }
                            true
                        },
                    )
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                st.metrics
                    .tokens_generated_total
                    .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
                let raw = model
                    .tokenizer()
                    .decode(&gen.generated_ids, false)
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                Ok((model.family().to_string(), mname, raw, started_think, p_len, gen.generated_ids.len(), hit_stop_seq))
            },
        )
        .await;
        return match res {
            Ok(Ok((family, mname, raw, started_think, p_len, c_len, hit_stop_seq))) => {
                let (thinking, body_text) = split_thinking(&raw, started_think);
                let (body_trimmed, _) = trim_stop_sequences(&body_text, &stops);
                let (clean, openai_tcs, _oll) = parse_tool_calls_for_family(&family, &body_trimmed, tools.as_deref());
                let has_tc = !openai_tcs.is_empty();
                let content_val = if has_tc && clean.is_empty() {
                    Value::Null
                } else {
                    Value::String(clean)
                };
                let mut msg = json!({"role": "assistant", "content": content_val});
                if !thinking.is_empty() {
                    msg["reasoning_content"] = Value::String(thinking);
                }
                if has_tc {
                    msg["tool_calls"] = Value::Array(openai_tcs);
                }
                let finish_reason = if has_tc {
                    "tool_calls"
                } else if !hit_stop_seq && c_len >= max_tokens {
                    "length"
                } else {
                    "stop"
                };
                Json(json!({
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": mname,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": p_len,
                        "completion_tokens": c_len,
                        "total_tokens": p_len + c_len
                    }
                }))
                .into_response()
            }
            Ok(Err((code, msg))) => (
                code,
                Json(json!({"error": {"message": msg, "type": "invalid_request_error"}})),
            )
                .into_response(),
            Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro no chat OpenAI").into_response(),
        };
    }

    let (ready_tx, ready_rx) = oneshot::channel::<std::result::Result<(), (StatusCode, String)>>();
    let (tx, rx) = mpsc::unbounded_channel::<Event>();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let mut pending_guard = PendingCancelGuard::new(Arc::clone(&cancel), Arc::clone(&state));
    let st = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
        if cancel_bg.load(Ordering::Relaxed) {
            finished_bg.store(true, Ordering::Relaxed);
            return;
        }
        let (model, mname) = match st.ensure_model_loaded(&mut slot, req_model.as_deref()) {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err((StatusCode::BAD_REQUEST, e.to_string())));
                return;
            }
        };
        if let Err(e) = model.bind_current_thread() {
            let _ = ready_tx.send(Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())));
            return;
        }
        let (prompt, started_think) = match format_validated_chat_prompt(
            model,
            &messages,
            tools.as_deref(),
            enable_thinking,
            json_mode,
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = ready_tx.send(Err((StatusCode::BAD_REQUEST, e.to_string())));
                return;
            }
        };
        let (prompt_ids, vis_embeds, img_grids) =
            match encode_prompt_and_images(model, &prompt, &image_sources) {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready_tx.send(Err((StatusCode::BAD_REQUEST, e.to_string())));
                    return;
                }
            };
        if let Err(err) = check_context_limit(prompt_ids.len(), model.max_seq()) {
            let _ = ready_tx.send(Err(err));
            return;
        }
        let _ = ready_tx.send(Ok(()));

        let p_len = prompt_ids.len();
        let ve = if vis_embeds.is_empty() {
            None
        } else {
            Some(vis_embeds.as_slice())
        };
        // Primeiro chunk OpenAI compatível com SDKs / Cline / Roo / Continue: anuncia role="assistant"
        let role_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": mname,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
        })
        .to_string();
        let _ = tx.send(Event::default().data(role_chunk));

        let has_tools = tools.as_deref().is_some_and(|t| !t.is_empty());
        let mut acc_ids: Vec<u32> = Vec::new();
        let mut emitted_think_len = 0usize;
        let mut emitted_content_len = 0usize;
        let mut last_content_full = String::new();
        let mut hit_stop_seq = false;
        let res = model.generate_controlled(
            &prompt_ids,
            ve,
            &img_grids,
            max_tokens,
            true,
            spec_k,
            &sampling,
            Some(&cancel_bg),
            |tid| {
                acc_ids.push(tid);
                if let Ok(raw) = model.tokenizer().decode(&acc_ids, false) {
                    let (cur_think, cur_content_raw) = split_thinking(&raw, started_think);
                    if let Some(delta) = next_safe_stream_delta(&cur_think, &mut emitted_think_len, &[], false) {
                        let chunk = json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": mname,
                            "choices": [{"index": 0, "delta": {"reasoning_content": delta}, "finish_reason": null}]
                        })
                        .to_string();
                        if tx.send(Event::default().data(chunk)).is_err() {
                            return false;
                        }
                    }
                    let (trimmed, hit_stop) = trim_stop_sequences(&cur_content_raw, &stops);
                    last_content_full = trimmed.clone();
                    if hit_stop {
                        hit_stop_seq = true;
                    }
                    let safe_text = streamable_for_family(model.family(), &trimmed, has_tools, false);
                    if let Some(delta) =
                        next_safe_stream_delta(safe_text, &mut emitted_content_len, &stops, hit_stop && !has_tools)
                    {
                        let chunk = json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": mname,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                        })
                        .to_string();
                        if tx.send(Event::default().data(chunk)).is_err() {
                            return false;
                        }
                    }
                    if hit_stop {
                        return false;
                    }
                }
                true
            },
        );
        let c_len = match &res {
            Ok(gen) => {
                st.metrics
                    .tokens_generated_total
                    .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
                gen.generated_ids.len()
            }
            Err(_) => acc_ids.len(),
        };
        if !cancel_bg.load(Ordering::Relaxed) {
            let (clean_final, openai_tcs, _oll) = parse_tool_calls_for_family(model.family(), &last_content_full, tools.as_deref());
            let flush_target = if has_tools {
                if openai_tcs.is_empty() {
                    clean_final.as_str()
                } else {
                    streamable_for_family(model.family(), &last_content_full, true, true)
                }
            } else {
                last_content_full.as_str()
            };
            if let Some(delta) = next_safe_stream_delta(flush_target, &mut emitted_content_len, &stops, true) {
                let chunk = json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": mname,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                })
                .to_string();
                let _ = tx.send(Event::default().data(chunk));
            }
            let finish_reason = if !openai_tcs.is_empty() {
                // Spec OpenAI SSE: cada tool_call com campo `index` e `finish_reason: null`,
                // seguido de chunk final com `delta: {}` e `finish_reason: "tool_calls"`.
                let indexed_tcs: Vec<Value> = openai_tcs
                    .into_iter()
                    .enumerate()
                    .map(|(idx, mut tc)| {
                        if let Some(obj) = tc.as_object_mut() {
                            obj.insert("index".to_string(), json!(idx));
                        }
                        tc
                    })
                    .collect();
                let tc_chunk = json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": mname,
                    "choices": [{"index": 0, "delta": {"tool_calls": indexed_tcs}, "finish_reason": null}]
                })
                .to_string();
                let _ = tx.send(Event::default().data(tc_chunk));
                "tool_calls"
            } else if !hit_stop_seq && c_len >= max_tokens {
                "length"
            } else {
                "stop"
            };
            let mut end_chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": mname,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
            });
            if req.tensx_final_content {
                end_chunk["tensx_final_content"] = Value::String(clean_final);
            }
            let _ = tx.send(Event::default().data(end_chunk.to_string()));
            if include_usage {
                let usage_chunk = json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": mname,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": p_len,
                        "completion_tokens": c_len,
                        "total_tokens": p_len + c_len
                    }
                })
                .to_string();
                let _ = tx.send(Event::default().data(usage_chunk));
            }
            let _ = tx.send(Event::default().data("[DONE]"));
        }
        st.refresh_active_snapshot(&slot);
        finished_bg.store(true, Ordering::Relaxed);
    });

    match ready_rx.await {
        Ok(Ok(())) => {
            pending_guard.disarm();
            let stream = CancelOnDropStreamGlobal {
                inner: UnboundedReceiverStream::new(rx),
                cancel,
                finished,
                state: Arc::clone(&state),
            };
            Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
        }
        Ok(Err((code, msg))) => {
            pending_guard.disarm();
            (
                code,
                Json(json!({"error": {"message": msg, "type": "invalid_request_error"}})),
            )
                .into_response()
        }
        Err(_) => {
            pending_guard.disarm();
            (StatusCode::INTERNAL_SERVER_ERROR, "Erro ao inicializar stream OpenAI").into_response()
        }
    }
}

async fn shutdown_signal(shutdown_tx: watch::Sender<bool>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => { eprintln!("[tensx-server] Recebido SIGINT, encerrando graciosamente..."); }
        _ = terminate => { eprintln!("[tensx-server] Recebido SIGTERM, encerrando graciosamente..."); }
    }
    let _ = shutdown_tx.send(true);
}

pub async fn serve_http(
    initial_model: Option<(String, AnyTensxModel)>,
    catalog: Vec<DiscoveredModel>,
    cfg: ServerConfig,
) -> Result<()> {
    let mut cat_map = BTreeMap::new();
    for item in catalog {
        cat_map.insert(item.name.clone(), item);
    }
    let (default_model, active_slot) = match initial_model {
        Some((name, model)) => (
            name.clone(),
            ActiveModelSlot {
                name,
                model: Some(model),
            },
        ),
        None => {
            let first = cat_map
                .values()
                .find(|m| m.supported)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            (
                first.clone(),
                ActiveModelSlot {
                    name: first,
                    model: None,
                },
            )
        }
    };
    let max_queue = cfg.max_queue.max(1);
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let auth_label = if cfg.api_key.is_some() { "ativa" } else { "desativada" };
    let spec_k = cfg.spec_k;
    let model_list = if cat_map.is_empty() {
        "(nenhum — baixe via TensX Studio)".to_string()
    } else {
        cat_map.keys().cloned().collect::<Vec<_>>().join(", ")
    };

    let db_path = cfg.db_path.clone().unwrap_or_else(default_db_path);
    let db = Arc::new(StudioDb::open(&db_path)?);
    let db_display = db.path().display().to_string();
    let cache_path = default_context_cache_path();
    let context_cache = Arc::new(ContextCacheDb::open(&cache_path)?);

    let initial_snapshot = ActiveModelSnapshot::from_slot(&active_slot, cfg.max_seq);

    let (shutdown_tx, _shutdown_rx) = watch::channel(false);

    let state = Arc::new(AppState {
        cfg,
        local_auth: crate::local_auth::LocalAuth::default(),
        catalog: RwLock::new(cat_map),
        default_model: RwLock::new(default_model),
        active: Mutex::new(active_slot),
        active_snapshot: RwLock::new(initial_snapshot),
        queue_sem: Arc::new(Semaphore::new(max_queue)),
        metrics: ServerMetrics {
            started_at: Instant::now(),
            requests_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            cancelled_total: AtomicU64::new(0),
            queue_rejected_total: AtomicU64::new(0),
            queue_in_flight: AtomicUsize::new(0),
        },
        db,
        context_cache,
        downloads: Arc::new(DownloadManager::default()),
        updater: Arc::new(UpdateManager::default()),
        agent: Arc::new(AgentRunManager::new()),
        browser: Arc::new(Mutex::new(BrowserController::new())),
        mcp_pool: Arc::new(Mutex::new(McpPool::new())),
        remote: Arc::new(RemoteAccessManager::new()),
        bg_tasks: Arc::new(BackgroundTaskManager::new()),
        pty: Arc::new(PtyManager::new()),
        swarm: Arc::new(SwarmManager::new()),
        sync_tx: broadcast::channel(256).0,
        shutdown_tx: shutdown_tx.clone(),
    });

    if !state.cfg.inference_only {
        // Scheduler de automações locais em background (verifica a cada 30s)
        let sched_state = Arc::clone(&state);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(30));
            interval.tick().await;
            loop {
                interval.tick().await;
                let due = due_schedules();
                for task in due {
                    eprintln!("[tensx-schedule] Disparando automação '{}' ({})", task.name, task.id);
                    let _ = spawn_scheduled_task_execution(Arc::clone(&sched_state), task);
                }
            }
        });
    }

    let app = if state.cfg.inference_only {
        build_inference_router(Arc::clone(&state))
    } else {
        build_app_router(Arc::clone(&state))
            .layer(middleware::from_fn_with_state(Arc::clone(&state), local_studio_origin_guard))
    };

    if !state.cfg.inference_only && state.remote.should_auto_enable() {
        let remote_router = build_app_router(Arc::clone(&state));
        if let Err(e) = state.remote.enable(None, remote_router).await {
            eprintln!("[tensx-remote] Aviso ao auto-ativar acesso remoto: {}", e);
        }
    }

    if !state.cfg.inference_only {
        // Pré-aquecimento automático do McpPool em background (2s após subir o servidor)
        let mcp_warmup_state = Arc::clone(&state);
        tokio::spawn(async move {
            let mut srx = mcp_warmup_state.shutdown_tx.subscribe();
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                _ = srx.changed() => {
                    if *srx.borrow() {
                        return;
                    }
                }
            }
            if *srx.borrow() {
                return;
            }
            let pool = Arc::clone(&mcp_warmup_state.mcp_pool);
            let _ = tokio::task::spawn_blocking(move || {
                let Ok((cfg_path, servers)) = list_mcp_servers() else {
                    return;
                };
                let enabled_count = servers.iter().filter(|s| !s.disabled).count();
                if enabled_count == 0 {
                    return;
                }
                if let Ok(mut guard) = pool.lock() {
                    let _ = guard.ensure_loaded(&cfg_path);
                    let st = guard.status_json();
                    let tools = st["tools_count"].as_u64().unwrap_or(0);
                    eprintln!(
                        "[tensx-mcp] Pool pré-aquecido em background: {} servidor(es) ativo(s), {} ferramenta(s) prontas.",
                        enabled_count, tools
                    );
                }
            })
            .await;
        });
    }

    println!(
        "TensX Server v6 pronto em http://{} (modelos: [{}], spec_k={}, max_queue={}, auth={}, sqlite={}, /health, /metrics)",
        addr, model_list, spec_k, max_queue, auth_label, db_display
    );
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    let cleanup_state = Arc::clone(&state);
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
        .with_graceful_shutdown(shutdown_signal(shutdown_tx))
        .await?;
    cleanup_state.remote.shutdown();
    cleanup_state.bg_tasks.shutdown();
    cleanup_state.pty.shutdown();
    if let Ok(mut b) = cleanup_state.browser.lock() {
        b.shutdown();
    }
    if let Ok(mut m) = cleanup_state.mcp_pool.lock() {
        m.shutdown();
    }
    Ok(())
}

fn build_inference_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/api/tags", get(api_tags))
        .route("/api/ps", get(api_ps))
        .route("/api/show", post(api_show))
        .route("/api/generate", post(api_generate))
        .route("/api/chat", post(api_chat))
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/responses", post(responses::create))
        .route(
            "/v1/responses/:id",
            get(responses::retrieve).delete(responses::remove),
        )
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), auth_middleware))
        .with_state(state)
}

fn build_app_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(root_handler))
        .route("/api/studio/auth/login", post(crate::local_auth::login))
        .route("/api/studio/auth/logout", post(crate::local_auth::logout))
        .route("/icon.svg", get(icon_svg_handler))
        .route("/icon-192.png", get(icon_192_handler))
        .route("/icon-512.png", get(icon_512_handler))
        .route("/apple-touch-icon.png", get(icon_192_handler))
        .route("/sw.js", get(sw_js_handler))
        .route("/manifest.json", get(manifest_json_handler))
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/api/tags", get(api_tags))
        .route("/api/ps", get(api_ps))
        .route("/api/show", post(api_show))
        .route("/api/generate", post(api_generate))
        .route("/api/chat", post(api_chat))
        .route("/api/studio/conversations", get(studio_list_conversations))
        .route("/api/studio/conversations/search", get(studio_search_conversations))
        .route("/api/studio/sync/events", get(studio_sync_events))
        .route("/api/studio/sync/live", post(studio_sync_live))
        .route("/api/studio/notify/test", post(studio_notify_test))
        .route(
            "/api/studio/conversations/:id",
            get(studio_get_conversation)
                .put(studio_upsert_conversation)
                .delete(studio_delete_conversation),
        )
        .route("/api/studio/conversations/:id/meta", patch(studio_update_conversation_meta))
        .route("/api/studio/conversations/:id/export", get(studio_export_conversation))
        .route("/api/studio/attachments/:id", get(studio_get_attachment))
        .route("/api/studio/documents/extract", post(studio_extract_document))
        .route("/api/studio/location/system", post(studio_system_location))
        .route("/api/studio/web/search", post(studio_web_search))
        .route("/api/studio/stats", get(studio_stats))
        .route("/api/studio/models/catalog", get(studio_models_catalog))
        .route("/api/studio/models/load", post(studio_load_model))
        .route("/api/studio/models/unload", post(studio_unload_model))
        .route("/api/studio/models/hf/search", get(studio_hf_search))
        .route("/api/studio/models/hf/inspect", get(studio_hf_inspect))
        .route("/api/studio/models/hf/install", post(studio_hf_install))
        .route("/api/studio/models/download", post(studio_download_model))
        .route("/api/studio/models/downloads", get(studio_list_downloads))
        .route("/api/studio/models/downloads/:id/cancel", post(studio_cancel_download))
        .route("/api/studio/models/:name", delete(studio_delete_model))
        .route("/api/studio/update/check", get(studio_update_check))
        .route("/api/studio/update/status", get(studio_update_status))
        .route("/api/studio/update/apply", post(studio_update_apply))
        .route("/api/studio/mcps", get(studio_list_mcps).post(studio_upsert_mcp))
        .route("/api/studio/mcps/import", post(studio_import_mcp_json))
        .route("/api/studio/mcps/optimize", post(studio_optimize_mcps))
        .route("/api/studio/mcps/test", post(studio_test_mcp))
        .route("/api/studio/mcps/:name/toggle", post(studio_toggle_mcp))
        .route("/api/studio/mcps/:name", delete(studio_delete_mcp))
        .route("/api/studio/agent/info", get(studio_agent_info))
        .route("/api/studio/agent/run", post(studio_agent_run))
        .route("/api/studio/agent/resume/:id", post(studio_agent_resume))
        .route("/api/studio/agent/events/:id", get(studio_agent_events))
        .route("/api/studio/agent/approve/:id", post(studio_agent_approve))
        .route("/api/studio/agent/question/:id", post(studio_agent_answer_question))
        .route("/api/studio/agent/artifact-feedback/:id", post(studio_agent_artifact_feedback))
        .route("/api/studio/agent/stop/:id", post(studio_agent_stop))
        .route("/api/studio/agent/audit", get(studio_agent_audit))
        .route("/api/studio/artifacts", get(studio_list_artifacts).post(studio_save_artifact))
        .route(
            "/api/studio/artifacts/:conv_id/:artifact_id",
            get(studio_get_artifact).delete(studio_delete_artifact),
        )
        .route("/api/studio/artifacts/:conv_id/:artifact_id/diff", get(studio_diff_artifact))
        .route("/api/studio/browser/frame", get(studio_browser_frame))
        .route("/api/studio/browser/navigate", post(studio_browser_navigate))
        .route("/api/studio/browser/click", post(studio_browser_click))
        .route("/api/studio/browser/key", post(studio_browser_key))
        .route("/api/studio/browser/scroll", post(studio_browser_scroll))
        .route("/api/studio/browser/action", post(studio_browser_action))
        .route("/api/studio/cache/stats", get(studio_cache_stats))
        .route("/api/studio/cache/memories", get(studio_cache_list_memories).post(studio_cache_store_memory))
        .route("/api/studio/cache/memories/:id", delete(studio_cache_delete_memory))
        .route("/api/studio/cache/memories/:id/pin", post(studio_cache_pin_memory))
        .route("/api/studio/cache/clear", post(studio_cache_clear))
        .route("/api/studio/cache/recall", post(studio_cache_recall))
        .route("/api/studio/cache/compact", post(studio_cache_compact))
        .route("/api/studio/cache/index", post(studio_cache_auto_index))
        .route("/api/studio/files/search", get(studio_files_search))
        .route("/api/studio/files/grep", get(studio_files_grep))
        .route("/api/studio/files/read", post(studio_files_read))
        .route("/api/studio/files/write", post(studio_files_write))
        .route("/api/studio/files/tree", get(studio_files_tree))
        .route("/api/studio/files/view", get(studio_files_view))
        .route("/api/studio/git/diff", get(studio_git_diff))
        .route("/api/studio/git/review", get(studio_git_review))
        .route("/api/studio/git/hunk", post(studio_git_hunk))
        .route("/api/studio/git/revert-file", post(studio_git_revert_file))
        .route("/api/studio/rules", get(studio_list_rules).post(studio_upsert_rule))
        .route("/api/studio/rules/project-detected", get(studio_project_detected_rules))
        .route("/api/studio/rules/:id/toggle", post(studio_toggle_rule))
        .route("/api/studio/rules/:id", delete(studio_delete_rule))
        .route("/api/studio/hooks", get(studio_list_hooks).post(studio_upsert_hook))
        .route("/api/studio/hooks/:id", delete(studio_delete_hook))
        .route("/api/studio/bundles/export", get(studio_bundles_export))
        .route("/api/studio/bundles/import", post(studio_bundles_import))
        .route("/api/studio/workflows", get(studio_list_workflows).post(studio_upsert_workflow))
        .route("/api/studio/workflows/:id", delete(studio_delete_workflow))
        .route("/api/studio/workflows/:id/run", post(studio_run_workflow))
        .route("/api/studio/pty/create", post(studio_pty_create))
        .route("/api/studio/pty/list", get(studio_pty_list))
        .route("/api/studio/pty/:id", delete(studio_pty_kill))
        .route("/api/studio/pty/:id/ws", get(studio_pty_ws))
        .route("/api/studio/checkpoints", get(studio_list_checkpoints))
        .route("/api/studio/checkpoints/:id/restore", post(studio_restore_checkpoint))
        .route("/api/studio/schedules", get(studio_list_schedules).post(studio_upsert_schedule))
        .route("/api/studio/schedules/:id/toggle", post(studio_toggle_schedule))
        .route("/api/studio/schedules/:id/run", post(studio_run_schedule_now))
        .route("/api/studio/schedules/:id", delete(studio_delete_schedule))
        .route("/api/studio/workspaces", get(studio_list_workspaces).post(studio_upsert_workspace))
        .route("/api/studio/workspaces/:id", delete(studio_delete_workspace))
        .route("/api/studio/fs/browse", get(studio_fs_browse))
        .route("/api/studio/fs/mkdir", post(studio_fs_mkdir))
        .route("/api/studio/routing/settings", get(studio_routing_settings).post(studio_set_routing_settings))
        .route("/api/studio/routing/plan", post(studio_routing_plan))
        .route("/api/studio/skills", get(studio_list_skills).post(studio_save_skill))
        .route("/api/studio/skills/:id", delete(studio_delete_skill))
        .route("/api/studio/tasks", get(studio_tasks_list).post(studio_tasks_start))
        .route("/api/studio/tasks/:id/logs", get(studio_tasks_logs))
        .route("/api/studio/tasks/:id/input", post(studio_tasks_input))
        .route("/api/studio/tasks/:id/kill", post(studio_tasks_kill))
        .route("/api/studio/swarm/start", post(studio_swarm_start))
        .route("/api/studio/swarm/:id", get(studio_swarm_status))
        .route("/api/studio/swarm/:id/stop", post(studio_swarm_stop))
        .route("/api/studio/remote/status", get(studio_remote_status))
        .route("/api/studio/remote/enable", post(studio_remote_enable))
        .route("/api/studio/remote/disable", post(studio_remote_disable))
        .route("/api/studio/remote/regenerate", post(studio_remote_regenerate))
        .route("/api/studio/remote/sessions/:id", axum::routing::delete(studio_remote_revoke))
        .route("/api/studio/remote/tunnel/start", post(studio_remote_tunnel_start))
        .route("/api/studio/remote/tunnel/stop", post(studio_remote_tunnel_stop))
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/responses", post(responses::create))
        .route(
            "/v1/responses/:id",
            get(responses::retrieve).delete(responses::remove),
        )
        .route("/*path", options(|| async { StatusCode::NO_CONTENT }))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), auth_middleware))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_location_requires_direct_local_origin() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, "127.0.0.1:19475".parse().unwrap());
        headers.insert(header::ORIGIN, "http://127.0.0.1:19475".parse().unwrap());
        assert!(local_location_origin(&headers));
        headers.insert("x-forwarded-for", "127.0.0.1".parse().unwrap());
        assert!(!local_location_origin(&headers));
        headers.remove("x-forwarded-for");
        headers.insert(header::ORIGIN, "https://example.com".parse().unwrap());
        assert!(!local_location_origin(&headers));
        headers.insert(header::HOST, "example.com".parse().unwrap());
        assert!(!local_location_origin(&headers));
    }

    #[tokio::test]
    async fn chat_heartbeat_stops_when_worker_finishes() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (signal, completion) = watch::channel(());
        let finished = Arc::new(AtomicBool::new(false));
        let worker = ChatStreamCompletion {
            finished: Arc::clone(&finished),
            _signal: signal,
        };
        spawn_chat_heartbeat(
            tx.clone(),
            "test".into(),
            Arc::new(AtomicBool::new(false)),
            completion,
            std::time::Duration::from_millis(10),
        );
        let line = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await.unwrap().unwrap();
        assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["heartbeat"], true);
        drop(worker);
        drop(tx);
        assert!(finished.load(Ordering::Relaxed));
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while rx.recv().await.is_some() {}
        }).await.unwrap();
    }

    #[tokio::test]
    async fn chat_stream_errors_are_valid_ndjson() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        send_chat_stream_error(&tx, StatusCode::BAD_REQUEST, "Contexto excedido".into());
        let line = rx.recv().await.unwrap();
        assert!(line.ends_with('\n'));
        let value: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(value["error"]["status"], 400);
        assert_eq!(value["error"]["message"], "Contexto excedido");
        assert_eq!(value["done"], true);
    }

    #[test]
    #[ignore = "Renderiza uma entrada sintética de diagnóstico quando solicitado"]
    fn render_ministral_parity_fixture() {
        let path = std::env::var("TENSX_PARITY_FIXTURE").expect("defina TENSX_PARITY_FIXTURE");
        let value: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let messages: Vec<ChatMessage> = serde_json::from_value(value["messages"].clone()).unwrap();
        let tools = value["tools"].as_array().map(Vec::as_slice);
        let (mut prompt, _) = format_chat_prompt("mistral3", &messages, tools, false, false);
        if let Ok(path) = std::env::var("TENSX_PARITY_TEMPLATE") {
            let template = std::fs::read(path).unwrap();
            let default = tensx_model::ministral::DefaultSystemTemplate::parse(&template);
            apply_ministral_system(&mut prompt, &messages, None, default.as_ref());
        }
        println!("PARITY_PROMPT={}", json!(prompt));
    }

    #[test]
    fn qwen_tool_prompts_keep_sorted_json() {
        let tools: Vec<Value> = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"string"}}}}}]"#,
        ).unwrap();
        let mut sorted_tools = tools.clone();
        sorted_tools[0].sort_all_objects();
        let messages: Vec<ChatMessage> = serde_json::from_str(
            r#"[{"role":"user","content":"Lookup"},{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"lookup","arguments":{"z":"last","a":"first"}}}]}]"#,
        ).unwrap();
        let mut sorted_messages: Vec<ChatMessage> = serde_json::from_str(
            r#"[{"role":"user","content":"Lookup"},{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"lookup","arguments":{"a":"first","z":"last"}}}]}]"#,
        ).unwrap();
        sorted_messages[1].tool_calls.as_mut().unwrap()[0].sort_all_objects();
        for family in ["qwen3", "qwen4_moe"] {
            let (actual, _) = format_chat_prompt(family, &messages, Some(&tools), false, false);
            let (expected, _) = format_chat_prompt(family, &sorted_messages, Some(&sorted_tools), false, false);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn ministral_tool_history_uses_native_protocol() {
        let tools = [json!({"type":"function", "function":{"name":"weather", "description":"Weather", "parameters":{"type":"object"}}})];
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"user", "content":"Weather?"},
            {"role":"assistant", "content":null, "tool_calls":[{"id":"call_1", "type":"function", "function":{"name":"weather", "arguments":"{\"city\":\"Recife\"}"}}]},
            {"role":"tool", "tool_call_id":"call_1", "content":"Sunny"},
            {"role":"user", "content":"Thanks"}
        ])).unwrap();
        let (prompt, _) = format_chat_prompt("mistral3", &messages, Some(&tools), false, false);
        assert_eq!(prompt.matches("[AVAILABLE_TOOLS]").count(), 1);
        assert!(prompt.contains("[/AVAILABLE_TOOLS][INST]Weather?[/INST]"));
        assert!(prompt.contains("[TOOL_CALLS]weather[ARGS]{\"city\":\"Recife\"}</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS]"));
        let (_, calls, ollama) = parse_tool_calls_for_family("mistral3", "[TOOL_CALLS]weather[ARGS]{\"city\":\"Recife\"}", Some(&tools));
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Recife\"}");
        assert_eq!(ollama[0]["function"]["arguments"]["city"], "Recife");
    }

    #[test]
    fn mistral3_chat_prompt_emits_image_markers_before_text() {
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"user", "content":[
                {"type":"text", "text":"What color is this?"},
                {"type":"image_url", "image_url":{"url":"data:image/png;base64,AAAA"}}
            ]}
        ])).unwrap();
        let (prompt, _) = format_chat_prompt("mistral3", &messages, None, false, false);
        assert_eq!(prompt, "<s>[INST]\u{E000}TENSX_IMG_0\u{E001}What color is this?[/INST]");
        let expanded = tensx_model::ministral_vision::expand_image_tokens(10, 2, 2);
        assert_eq!(expanded, vec![10, 10, 12, 10, 10, 13]);
    }

    #[test]
    fn mistral5_chat_prompt_and_v15_tool_parsing() {
        let tools = [json!({"type":"function","function":{"name":"clima","description":"Clima","parameters":{"type":"object"}}})];
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"user", "content":[
                {"type":"text", "text":"Veja a imagem"},
                {"type":"image_url", "image_url":{"url":"data:image/png;base64,AAAA"}}
            ]}
        ])).unwrap();
        let (prompt, started_think) = format_chat_prompt("mistral_large5", &messages, Some(&tools), true, false);
        assert!(!started_think);
        assert!(prompt.starts_with("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"));
        assert!(prompt.contains("[AVAILABLE_TOOLS]"));
        assert!(prompt.contains("[INST]\u{E000}TENSX_IMG_0\u{E001}Veja a imagem[/INST]"));

        let (text, calls, ollama) = parse_tool_calls_for_family(
            "mistral_large5",
            "Consultando [TOOL_CALLS]clima[CALL_ID]abc123456[ARGS]{\"cidade\":\"Recife\"}[/ARGS]",
            Some(&tools),
        );
        assert_eq!(text, "Consultando");
        assert_eq!(calls.len(), 1);
        assert_eq!(ollama[0]["function"]["name"], "clima");
        assert_eq!(ollama[0]["function"]["arguments"]["cidade"], "Recife");
        assert_eq!(streamable_for_family("mistral_large5", "Ok [TOOL_", true, false), "Ok ");
    }

    #[test]
    fn ollama_json_mode_accepts_only_supported_formats() {
        assert_eq!(ollama_json_mode(None), Ok(false));
        assert_eq!(ollama_json_mode(Some(&Value::Null)), Ok(false));
        assert_eq!(ollama_json_mode(Some(&json!("json"))), Ok(true));
        assert!(ollama_json_mode(Some(&json!({"type": "object"}))).is_err());
        assert!(ollama_json_mode(Some(&json!("xml"))).is_err());
    }

    #[test]
    fn model_thinking_modes_and_ministral_markers() {
        assert_eq!(thinking_mode("mistral3", false), "unsupported");
        assert_eq!(thinking_mode("mistral3", true), "always");
        assert_eq!(thinking_mode("qwen3", false), "switchable");
        assert_eq!(split_thinking("[THINK]draft[/THINK]answer", false),
            ("draft".to_string(), "answer".to_string()));
        assert_eq!(split_thinking("[THINK]draft[/TH", false),
            ("draft".to_string(), String::new()));
        assert_eq!(split_thinking("[THI", false), (String::new(), String::new()));
    }

    #[test]
    fn discovery_uses_config_and_visual_tensor_instead_of_filename() {
        struct TestDir(PathBuf);
        impl Drop for TestDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let path = std::env::temp_dir().join(format!(
            "tensx-discovery-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        let root = TestDir(path);
        let source = root.0.join("source");
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("tokenizer.json"), "{}").unwrap();
        for (name, family, tensor) in [
            (
                "qwen4-vision",
                "future_arch",
                "model.visual.patch_embed.proj.weight",
            ),
            ("text", "qwen4_moe", "weight"),
            (
                "multimodal",
                "qwen4_moe",
                "model.visual.patch_embed.proj.weight",
            ),
        ] {
            std::fs::write(
                source.join("config.json"),
                serde_json::to_vec(&json!({"model_type": family})).unwrap(),
            )
            .unwrap();
            let header = serde_json::to_vec(&json!({
                (tensor): {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
            }))
            .unwrap();
            let mut weights = (header.len() as u64).to_le_bytes().to_vec();
            weights.extend_from_slice(&header);
            weights.extend_from_slice(&[0x80, 0x3f]);
            std::fs::write(source.join("model.safetensors"), weights).unwrap();
            tensx_format::compiler::compile_model(
                &source,
                &root.0.join(format!("{name}.tensx")),
                None,
                None,
                None,
            )
            .unwrap();
        }
        let valid_source = root.0.join("valid-source");
        std::fs::create_dir(&valid_source).unwrap();
        crate::hf_test_fixture::tests::write_dense_checkpoint(&valid_source).unwrap();
        crate::supported_compile::compile(
            &valid_source, &root.0.join("valid.tensx"), None, None, None,
        ).unwrap();
        let found = discover_models_in_dir(&root.0).unwrap();
        let lookup = |name: &str| found.iter().find(|m| m.name == name).unwrap();
        assert!(!lookup("qwen4-vision").supported);
        assert!(!lookup("qwen4-vision").vision);
        assert_eq!(lookup("text").family, "qwen4_moe");
        assert!(!lookup("text").supported);
        assert!(!lookup("text").vision);
        assert!(!lookup("multimodal").supported);
        assert!(lookup("multimodal").vision);
        assert!(lookup("valid").supported);
    }

    #[test]
    fn test_trim_stop_sequences_earliest_match() {
        let stops = vec!["END".to_string(), "STOP".to_string()];
        let (out, hit) = trim_stop_sequences("Ola mundo STOP depois END", &stops);
        assert!(hit);
        assert_eq!(out, "Ola mundo ");

        let (out2, hit2) = trim_stop_sequences("Sem parada aqui", &stops);
        assert!(!hit2);
        assert_eq!(out2, "Sem parada aqui");
    }

    #[test]
    fn test_partial_stop_suffix_holdback() {
        let stops = vec!["</tool>".to_string()];
        assert_eq!(partial_stop_suffix_len("texto normal </to", &stops), 4);
        assert_eq!(partial_stop_suffix_len("texto normal", &stops), 0);
    }

    #[test]
    fn test_utf8_emoji_split_stream_never_panics() {
        // Simula emoji 4-byte '😊' partido entre 2 tokens BPE: 1º passo emite '\u{FFFD}', 2º completa '😊!'
        let mut emitted = 0usize;
        let d1 = next_safe_stream_delta("Olá! \u{FFFD}", &mut emitted, &[], false);
        assert_eq!(d1, Some("Olá! "));
        let d2 = next_safe_stream_delta("Olá! 😊!", &mut emitted, &[], false);
        assert_eq!(d2, Some("😊!"));
        let d3 = next_safe_stream_delta("Olá! 😊!", &mut emitted, &[], true);
        assert_eq!(d3, None);
    }

    #[test]
    fn test_parse_qwen4_xml_preserves_indentation_and_string_schema() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                        "line": {"type": "integer"}
                    }
                }
            }
        })];
        let raw = "Vou editar agora.\n<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=old_text>\n    let x = 1;\n</parameter>\n<parameter=new_text>\n    let x = 2;\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>";
        let (clean, oai, _oll) = parse_qwen_tool_calls(raw, Some(&tools));
        assert_eq!(clean, "Vou editar agora.");
        assert_eq!(oai.len(), 1);
        assert_eq!(oai[0]["function"]["name"], "edit_file");
        let args: Value = serde_json::from_str(oai[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "src/lib.rs");
        assert_eq!(args["old_text"], "    let x = 1;");
        assert_eq!(args["new_text"], "    let x = 2;");
        assert_eq!(args["line"], 42);
    }

    #[test]
    fn test_streamable_content_before_tool_call_holdback() {
        assert_eq!(streamable_content_before_tool_call("Vou rodar <tool", true, false), "Vou rodar ");
        assert_eq!(
            streamable_content_before_tool_call("Vou rodar <tool_call><function=x></function></tool_call>", true, false),
            "Vou rodar "
        );
        assert_eq!(streamable_content_before_tool_call("Texto normal", true, false), "Texto normal");
        assert_eq!(streamable_content_before_tool_call("a < b", true, true), "a < b");
    }

    #[test]
    fn test_format_chat_prompt_qwen4_tool_history() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Executa comando",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(json!("Liste os arquivos")),
                images: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning: None,
                thinking: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(json!("")),
                images: None,
                tool_calls: Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_command", "arguments": "{\"command\":\"ls\"}"}
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: Some("Vou listar".into()),
                reasoning: None,
                thinking: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(json!("README.md\nsrc/")),
                images: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: Some("run_command".into()),
                reasoning_content: None,
                reasoning: None,
                thinking: None,
            },
        ];
        let (prompt, _) = format_chat_prompt("qwen4_moe", &msgs, Some(&tools), true, false);
        assert!(prompt.contains("<function=run_command>"));
        assert!(prompt.contains("<parameter=command>\nls\n</parameter>"));
        assert!(prompt.contains("<|im_start|>tool\nREADME.md\nsrc/\n<|im_end|>"));

        let (prompt3, _) = format_chat_prompt("qwen3", &msgs, Some(&tools), true, false);
        assert!(prompt3.contains("<tool_response>\nREADME.md\nsrc/\n</tool_response>"));
    }
}

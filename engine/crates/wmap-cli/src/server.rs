//! Servidor HTTP de produção compatível com Ollama (`/`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`)
//! e OpenAI (`/v1/chat/completions`, `/v1/models`) + `/health` + `/metrics` (Prometheus),
//! com cancelamento instantâneo de geração, `stop` sequences, `max_completion_tokens`, fila limitada (`--max-queue`),
//! autenticação opcional (`--api-key`), shutdown gracioso (`SIGINT`/`SIGTERM`), multi-modelo sob demanda (`--models-dir`)
//! e Chat Web multimodal com botão Parar embutido em `GET /`.

use crate::agent_runtime::{
    delete_mcp_server, import_mcp_json, list_mcp_servers, mcp_templates, set_mcp_server_disabled,
    test_mcp_server, upsert_mcp_server, AgentRunManager, ApprovalDecisionReq, McpServerEntry,
    StartAgentRunReq,
};
use crate::browser_ctrl::BrowserController;
use crate::context_cache::{default_context_cache_path, estimate_tokens, hash_text, ContextCacheDb};
use crate::hub::{
    download_hf_model, fetch_remote_catalog, safe_delete_model_path, sanitize_model_name,
    DownloadManager,
};
use crate::remote_access::RemoteAccessManager;
use crate::storage::{default_db_path, StudioDb, UpsertConversationInput};
use crate::studio_features::{
    build_active_rules_prompt, collect_workspace_git_diff, delete_rule, delete_schedule,
    due_schedules, list_checkpoints, list_rules, list_schedules, mark_schedule_result,
    read_workspace_file_snippet, restore_checkpoint, search_workspace_files, toggle_rule,
    toggle_schedule, upsert_rule, upsert_schedule, RuleSkillEntry, ScheduledTask,
};
use crate::updater::{perform_self_update, UpdateManager, CURRENT_VERSION};
use crate::workspace_ops::{
    delete_workspace, list_directory_tree, list_workspaces, read_explorer_file, upsert_workspace,
    BackgroundTaskManager, StartSwarmReq, SwarmManager, WorkspaceProfile,
};
use anyhow::{anyhow, bail, Result};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, options, post};
use axum::{Json, Router};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::sync::{broadcast, mpsc, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::UnboundedReceiverStream;
use wmap_model::qwen4_vision::{
    decode_image_source, IMAGE_PAD_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID,
};
use wmap_model::{AnyWmapModel, SamplingParams};

const CHAT_UI_HTML: &str = include_str!("chat_ui.html");
const STUDIO_ICON_SVG: &str = include_str!("../../../../packaging/linux/wmap-studio.svg");
const STUDIO_ICON_192_PNG: &[u8] = include_bytes!("../../../../packaging/icons/icon-192.png");
const STUDIO_ICON_512_PNG: &[u8] = include_bytes!("../../../../packaging/icons/icon-512.png");

const PWA_SW_JS: &str = r#"const CACHE_NAME = 'wmap-studio-v2.1.7';
const STATIC_ASSETS = ['/', '/manifest.json', '/icon.svg', '/icon-192.png', '/icon-512.png', '/apple-touch-icon.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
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
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, clone)).catch(() => {});
        }
        return res;
      })
      .catch(() => caches.match(req))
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
}

/// Descobre pacotes `.wmap` (arquivos `.wmap` ou diretórios com `model.wmap.json`) dentro de um diretório.
pub fn discover_models_in_dir(dir: &Path) -> Result<Vec<DiscoveredModel>> {
    if !dir.is_dir() {
        bail!("Diretório de modelos inválido: {}", dir.display());
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let is_wmap_file = path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("wmap");
        let is_wmap_dir = path.is_dir() && path.join("model.wmap.json").is_file();
        if !is_wmap_file && !is_wmap_dir {
            continue;
        }
        let Ok(bundle) = wmap_format::WmapBundle::open(&path) else {
            continue;
        };
        if bundle.read_resource("config.json").is_err() || bundle.read_resource("tokenizer.json").is_err() {
            continue;
        }
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("wmap-model")
            .to_string();
        let family = wmap_model::detect_model_type(&path).unwrap_or_else(|_| "qwen3".to_string());
        let size_bytes = bundle.total_stored_bytes();
        found.push(DiscoveredModel {
            name,
            path,
            size_bytes,
            family,
        });
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(found)
}

pub struct ActiveModelSlot {
    pub name: String,
    pub model: Option<AnyWmapModel>,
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
    pub catalog: RwLock<BTreeMap<String, DiscoveredModel>>,
    pub default_model: RwLock<String>,
    pub active: Mutex<ActiveModelSlot>,
    pub queue_sem: Arc<Semaphore>,
    pub metrics: ServerMetrics,
    pub db: Arc<StudioDb>,
    pub context_cache: Arc<ContextCacheDb>,
    pub downloads: Arc<DownloadManager>,
    pub updater: Arc<UpdateManager>,
    pub agent: Arc<AgentRunManager>,
    pub browser: Arc<Mutex<BrowserController>>,
    pub remote: Arc<RemoteAccessManager>,
    pub bg_tasks: Arc<BackgroundTaskManager>,
    pub swarm: Arc<SwarmManager>,
    pub sync_tx: broadcast::Sender<String>,
}

impl AppState {
    pub fn broadcast_sync_event(&self, payload: Value) {
        let _ = self.sync_tx.send(payload.to_string());
    }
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
        if def.is_empty() || !cat.contains_key(def.as_str()) {
            *def = cat.keys().next().cloned().unwrap_or_default();
        }
        found
    }

    /// Garante que o modelo solicitado esteja carregado na GPU (fazendo unload + load limpo em modo `--models-dir`).
    fn ensure_model_loaded<'a>(
        &self,
        slot: &'a mut ActiveModelSlot,
        requested: Option<&str>,
    ) -> Result<(&'a AnyWmapModel, String)> {
        let (target, info_opt) = {
            let cat = self.catalog.read().unwrap_or_else(|e| e.into_inner());
            if cat.is_empty() {
                bail!("Nenhum modelo .wmap instalado. Use o botão 'Modelos' no WMap Studio para baixar do Hugging Face.");
            }
            let def = self.default_model.read().unwrap_or_else(|e| e.into_inner()).clone();
            let t = match requested.map(str::trim).filter(|s| !s.is_empty()) {
                Some(req_name) if cat.contains_key(req_name) => req_name.to_string(),
                Some(req_name) if cat.len() == 1 => {
                    let _ = req_name;
                    cat.keys().next().cloned().unwrap_or(def)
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
                        cat.keys().next().cloned().unwrap_or_default()
                    }
                }
            };
            let info = cat.get(&t).cloned();
            (t, info)
        };

        if slot.model.is_none() || slot.name != target {
            // Libera o modelo anterior ANTES de alocar o próximo para não estourar os 12 GiB de VRAM!
            slot.model = None;
            let info = info_opt.ok_or_else(|| anyhow!("Modelo '{}' ausente no catálogo", target))?;
            eprintln!("[wmap-server] Carregando modelo '{}' ({})...", info.name, info.path.display());
            let loaded = AnyWmapModel::load(
                &info.path,
                self.cfg.max_seq,
                self.cfg.verify,
                true,
                self.cfg.expert_cache,
                self.cfg.prewarm,
            )?;
            slot.name = info.name.clone();
            slot.model = Some(loaded);
        }
        let name = slot.name.clone();
        Ok((slot.model.as_ref().unwrap(), name))
    }
}

/// Wrapper de stream que dispara `cancel = true` imediatamente se o cliente fechar a conexão HTTP (ou clicar Parar).
struct CancelOnDropStreamGlobal<T> {
    inner: UnboundedReceiverStream<T>,
    cancel: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    state: Arc<AppState>,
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
    format!("call_wmap_{:08x}", seq)
}

fn next_completion_id() -> String {
    let seq = COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-wmap-{:08x}", seq)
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
    fn content_text(&self) -> String {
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

    fn image_sources(&self) -> Vec<String> {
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
    options: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiChatReq {
    model: Option<String>,
    messages: Vec<ChatMessage>,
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

/// Formata mensagens + ferramentas no template oficial ChatML do Qwen3 ou Qwen4.
fn format_chat_prompt(
    family: &str,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    json_mode: bool,
) -> (String, bool) {
    let mut prompt = String::new();
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let is_qwen4 = family == "qwen4_moe";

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
            sys.push_str("\n\nAlways respond with a valid JSON object only, without markdown fences.");
        }
        if has_tools {
            sys.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tools.unwrap() {
                sys.push_str(&t.to_string());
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
            sys.push_str("Always respond with a valid JSON object only, without markdown fences.\n\n");
        }
        if has_tools {
            sys.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tools.unwrap() {
                sys.push_str(&t.to_string());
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
                    prompt.push_str(&format!("\u{E000}WMAP_IMG_{}\u{E001}", img_counter));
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
                        prompt.push_str(&format!("\u{E000}WMAP_IMG_{}\u{E001}", img_counter));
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
            prompt.push_str(&format!("\u{E000}WMAP_IMG_{}\u{E001}", img_counter));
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
                let args = f
                    .get("arguments")
                    .map(parse_tool_arguments_value)
                    .unwrap_or_else(|| json!({}));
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
                    prompt.push_str(&json!({"name": name, "arguments": args}).to_string());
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

fn strip_stop_tags(s: &str) -> String {
    s.replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
        .replace("<|im_start|>", "")
}

fn split_thinking(raw: &str, started_inside_think: bool) -> (String, String) {
    let s = strip_stop_tags(raw);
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
    model: &AnyWmapModel,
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
        let marker = format!("\u{E000}WMAP_IMG_{}\u{E001}", idx);
        if let Some(pos) = rest.find(&marker) {
            let before = &rest[..pos];
            if !before.is_empty() {
                let enc = model
                    .tokenizer()
                    .encode(before, false)
                    .map_err(|e| anyhow!("{}", e))?;
                ids.extend_from_slice(enc.get_ids());
            }
            ids.push(VISION_START_TOKEN_ID);
            ids.extend(std::iter::repeat(IMAGE_PAD_TOKEN_ID).take(count));
            ids.push(VISION_END_TOKEN_ID);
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

async fn add_cors(req: axum::http::Request<axum::body::Body>, next: Next) -> Response {
    let mut res = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let h = res.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("*"));
    res
}

async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    req: axum::http::Request<axum::body::Body>,
    next: Next,
) -> Response {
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
    if bearer_ok || xkey_ok {
        next.run(req).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "API key inválida ou ausente", "type": "authentication_error"}})),
        )
            .into_response()
    }
}

async fn icon_svg_handler() -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/svg+xml; charset=utf-8"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        STUDIO_ICON_SVG,
    )
        .into_response()
}

async fn icon_192_handler() -> Response {
    (
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        STUDIO_ICON_192_PNG,
    )
        .into_response()
}

async fn icon_512_handler() -> Response {
    (
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        STUDIO_ICON_512_PNG,
    )
        .into_response()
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

async fn manifest_json_handler() -> Response {
    let body = json!({
        "id": "/",
        "name": "WMap Studio",
        "short_name": "WMap Studio",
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
                "src": "/icon-192.png?v=2.1.7",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "any"
            },
            {
                "src": "/icon-192.png?v=2.1.7",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "maskable"
            },
            {
                "src": "/icon-512.png?v=2.1.7",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any"
            },
            {
                "src": "/icon-512.png?v=2.1.7",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "maskable"
            },
            {
                "src": "/icon.svg?v=2.1.7",
                "sizes": "any",
                "type": "image/svg+xml",
                "purpose": "any"
            }
        ]
    });
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/manifest+json; charset=utf-8")],
        body.to_string(),
    )
        .into_response()
}

/// Rota raiz `GET /`: navegador recebe Chat Web embutido; clientes Ollama/curl recebem "Ollama is running".
async fn root_handler(headers: HeaderMap) -> Response {
    let wants_html = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("text/html"));
    if wants_html {
        Html(CHAT_UI_HTML).into_response()
    } else {
        "Ollama is running".into_response()
    }
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (active_name, max_seq, gpu_name, metrics) = {
        let slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
        let (ms, gn, mm) = slot
            .model
            .as_ref()
            .map(|m| (m.max_seq(), m.gpu_name().to_string(), m.metrics_snapshot()))
            .unwrap_or((state.cfg.max_seq, "NVIDIA CUDA".to_string(), Default::default()));
        (slot.name.clone(), ms, gn, mm)
    };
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
        "version": CURRENT_VERSION,
        "gpu_name": gpu_name,
        "active_model": active_name,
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

// ---------- WMap Studio SQLite Persistence API ----------

async fn studio_list_conversations(State(state): State<Arc<AppState>>) -> Response {
    match state.db.list_conversations() {
        Ok(list) => Json(json!({ "conversations": list })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao listar conversas: {}", e) })),
        )
            .into_response(),
    }
}

async fn studio_get_conversation(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.db.get_conversation(&id) {
        Ok(Some(conv)) => Json(conv).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Conversa não encontrada" })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao carregar conversa: {}", e) })),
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
    let client_id = headers
        .get("x-wmap-client-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    match state.db.upsert_conversation(&id, payload) {
        Ok(saved) => {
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
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("Erro ao salvar conversa: {}", e) })),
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
        .get("x-wmap-client-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    match state.db.delete_conversation(&id) {
        Ok(deleted) => {
            if deleted {
                state.broadcast_sync_event(json!({
                    "type": "conversation_deleted",
                    "id": id,
                    "client_id": client_id,
                }));
            }
            Json(json!({ "deleted": deleted, "id": id })).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao remover conversa: {}", e) })),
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
        .get("x-wmap-client-id")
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
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let _ = tx.send(Ok(Event::default().data(
        json!({ "type": "connected", "ts": chrono_like_now_ms() }).to_string(),
    )));

    tokio::spawn(async move {
        loop {
            match bcast_rx.recv().await {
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
    });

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

// ---------- WMap Studio Models Manager (Hugging Face Download + Delete) ----------

async fn studio_models_catalog(State(state): State<Arc<AppState>>) -> Response {
    state.rescan_catalog();
    let remote = fetch_remote_catalog().await;
    let installed_map: BTreeMap<String, DiscoveredModel> = state
        .catalog
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let active_name = {
        let slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
        if slot.model.is_some() {
            slot.name.clone()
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
        models_out.push(json!({
            "id": entry.id,
            "repo_id": entry.repo_id,
            "display_name": entry.display_name,
            "params": entry.params,
            "family": local.map(|l| l.family.clone()).unwrap_or(entry.family),
            "vision": entry.vision,
            "approx_size_bytes": local.map(|l| l.size_bytes).unwrap_or(entry.approx_size_bytes),
            "installed_size_bytes": local.map(|l| l.size_bytes),
            "description": entry.description,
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
        let lower = name.to_lowercase();
        let vision = local.family == "qwen4_moe" || lower.contains("qwen4") || lower.contains("vl");
        let dl = downloads.get(&name).cloned();
        models_out.push(json!({
            "id": name,
            "repo_id": Value::Null,
            "display_name": name,
            "params": if vision { "Local · Visão" } else { "Local · BF16" },
            "family": local.family,
            "vision": vision,
            "approx_size_bytes": local.size_bytes,
            "installed_size_bytes": local.size_bytes,
            "description": "Modelo .wmap local encontrado na pasta configurada.",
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
        .unwrap_or("wmap-model")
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
                eprintln!("[wmap-hub] Modelo '{}' baixado com sucesso em {}", name_bg, path.display());
                state_bg.rescan_catalog();
            }
            Err(e) => {
                eprintln!("[wmap-hub] Download '{}' encerrado: {}", name_bg, e);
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

    let target_path = {
        let cat = state.catalog.read().unwrap_or_else(|e| e.into_inner());
        cat.get(&clean_name).map(|d| d.path.clone())
    };
    let Some(path) = target_path else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Modelo '{}' não está instalado.", clean_name) })),
        )
            .into_response();
    };

    // Descarrega o modelo da GPU se ele estiver ativo antes de remover os arquivos mmap do disco
    {
        let mut slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
        if slot.name == clean_name {
            slot.model = None;
            slot.name.clear();
            eprintln!("[wmap-hub] Modelo '{}' descarregado da VRAM para exclusão.", clean_name);
        }
    }

    if let Err(e) = safe_delete_model_path(&state.cfg.models_dir, &path) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Falha ao excluir modelo: {}", e) })),
        )
            .into_response();
    }

    eprintln!("[wmap-hub] Modelo '{}' removido de {}", clean_name, path.display());
    let remaining = state.rescan_catalog();
    Json(json!({
        "deleted": true,
        "id": clean_name,
        "remaining_models": remaining.into_iter().map(|m| m.name).collect::<Vec<_>>()
    }))
    .into_response()
}

// ---------- WMap Studio Version & Self-Updater (GitHub Releases) ----------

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
    Json(json!({
        "info": info,
        "job": job
    }))
    .into_response()
}

async fn studio_update_status(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({
        "current_version": CURRENT_VERSION,
        "job": state.updater.job_status()
    }))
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
                "error": "Instalação de sistema (.deb em /usr/bin/wmap) requer sudo apt install para atualizar.",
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
            eprintln!("[wmap-updater] Falha na atualização: {}", e);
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

// ---------- WMap Studio: Gerenciador de MCPs (~/.config/wmap/mcp.json) ----------

async fn studio_list_mcps() -> Response {
    match list_mcp_servers() {
        Ok((path, servers)) => Json(json!({
            "config_path": path.display().to_string(),
            "servers": servers,
            "templates": mcp_templates(),
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_upsert_mcp(body: Bytes) -> Response {
    let entry: McpServerEntry = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match upsert_mcp_server(entry) {
        Ok(servers) => Json(json!({ "ok": true, "servers": servers })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ToggleMcpReq {
    disabled: bool,
}

async fn studio_toggle_mcp(AxumPath(name): AxumPath<String>, body: Bytes) -> Response {
    let req: ToggleMcpReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match set_mcp_server_disabled(&name, req.disabled) {
        Ok(servers) => Json(json!({ "ok": true, "servers": servers })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn studio_delete_mcp(AxumPath(name): AxumPath<String>) -> Response {
    match delete_mcp_server(&name) {
        Ok(servers) => Json(json!({ "ok": true, "servers": servers })).into_response(),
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

async fn studio_import_mcp_json(body: Bytes) -> Response {
    let req: ImportMcpReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match import_mcp_json(&req.raw_json) {
        Ok(servers) => Json(json!({ "ok": true, "servers": servers })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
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

// ---------- WMap Studio: Modo Agente Local (estilo Codex) ----------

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
        req,
        Some(Arc::clone(&state.db)),
    );
    Json(json!({ "run_id": run_id })).into_response()
}

// ---------- WMap Studio: Navegador Interno ao Vivo (Chrome CDP compartilhado) ----------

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

// ---------- WMap Studio: Cache Inteligente de Contexto (SQLite WAL + FTS5 BM25) ----------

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
    let focus_str = req.focus.as_deref().unwrap_or("").trim();
    let source_key = format!("{}||{}", focus_str, transcript);
    let src_hash = hash_text(&source_key);
    let orig_tokens = estimate_tokens(&transcript);

    // 1. Tenta cache instantâneo por SHA-256 (0 ms na GPU!)
    if let Ok(Some(cached)) = state.context_cache.get_compaction(&req.conversation_id, &src_hash) {
        return Json(json!({
            "ok": true,
            "cache_hit": true,
            "summary": cached.summary,
            "original_messages": cached.original_messages,
            "original_tokens_est": cached.original_tokens_est,
            "compacted_tokens_est": cached.compacted_tokens_est,
            "tokens_saved": cached.tokens_saved,
        }))
        .into_response();
    }

    // 2. Gera resumo compacto via /v1/chat/completions local
    let host = if state.cfg.host == "0.0.0.0" || state.cfg.host == "::" {
        "127.0.0.1"
    } else {
        state.cfg.host.as_str()
    };
    let url = format!("http://{}:{}/v1/chat/completions", host, state.cfg.port);
    let mut prompt = "Compacte a conversa abaixo em um resumo estruturado e denso em português (máximo 250 palavras), preservando: 1) objetivo principal; 2) decisões técnicas tomadas; 3) arquivos/código/comandos relevantes; 4) próximos passos pendentes.".to_string();
    if !focus_str.is_empty() {
        prompt.push_str(&format!(" Dê prioridade especial ao foco: {}.", focus_str));
    }
    prompt.push_str("\n\n--- CONVERSA ---\n");
    prompt.push_str(&transcript.chars().take(18_000).collect::<String>());

    let mut payload = json!({
        "messages": [
            {"role": "system", "content": "Você é um especialista em compactação de contexto técnico. Responda apenas com o resumo estruturado em Markdown limpo."},
            {"role": "user", "content": prompt}
        ],
        "stream": false,
        "temperature": 0.1,
        "max_tokens": 900,
        "enable_thinking": false
    });
    if let Some(m) = req.model.as_deref().filter(|s| !s.trim().is_empty()) {
        payload["model"] = json!(m);
    }

    let mut cb = reqwest::Client::builder().timeout(std::time::Duration::from_secs(180));
    if let Some(key) = state.cfg.api_key.as_deref().filter(|k| !k.is_empty()) {
        let mut hdrs = reqwest::header::HeaderMap::new();
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", key)) {
            hdrs.insert(reqwest::header::AUTHORIZATION, v);
        }
        cb = cb.default_headers(hdrs);
    }
    let client = match cb.build() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response()
        }
    };

    let resp = match client.post(&url).json(&payload).send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Falha ao chamar motor local para compactação: {}", e) })),
            )
                .into_response()
        }
    };
    let val: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("Resposta inválida na compactação: {}", e) })),
            )
                .into_response()
        }
    };
    let summary = val
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if summary.is_empty() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "O modelo retornou um resumo vazio." })),
        )
            .into_response();
    }

    match state.context_cache.put_compaction(
        &req.conversation_id,
        &src_hash,
        &summary,
        req.messages.len(),
        orig_tokens,
    ) {
        Ok(rec) => Json(json!({
            "ok": true,
            "cache_hit": false,
            "summary": rec.summary,
            "original_messages": rec.original_messages,
            "original_tokens_est": rec.original_tokens_est,
            "compacted_tokens_est": rec.compacted_tokens_est,
            "tokens_saved": rec.tokens_saved,
        }))
        .into_response(),
        Err(e) => Json(json!({
            "ok": true,
            "cache_hit": false,
            "summary": summary,
            "original_messages": req.messages.len(),
            "original_tokens_est": orig_tokens,
            "compacted_tokens_est": estimate_tokens(&summary),
            "tokens_saved": orig_tokens.saturating_sub(estimate_tokens(&summary)),
            "warn": e.to_string(),
        }))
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

// ---------- WMap Studio: @arquivos, Explorador, Git Diff, Regras, Checkpoints, Agendamentos, Workspaces ----------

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

async fn studio_files_read(body: Bytes) -> Response {
    let req: FileReadReq = match parse_json_lenient(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cwd = resolve_studio_cwd(req.cwd.as_deref());
    let max_c = req.max_chars.unwrap_or(12_000);
    match read_workspace_file_snippet(&cwd, &req.path, max_c) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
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
        },
        Some(Arc::clone(&state.db)),
    );
    let st = Arc::clone(&state);
    let tid = task.id.clone();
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
    Json(state.remote.disable()).into_response()
}

async fn studio_remote_regenerate(State(state): State<Arc<AppState>>) -> Response {
    match state.remote.regenerate_token() {
        Ok(st) => Json(st).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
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

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Response {
    let mm = {
        let slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
        slot.model.as_ref().map(|m| m.metrics_snapshot()).unwrap_or_default()
    };
    let body = format!(
        concat!(
            "# HELP wmap_requests_total Total de requisições de inferência aceitas\n",
            "# TYPE wmap_requests_total counter\n",
            "wmap_requests_total {}\n",
            "# HELP wmap_tokens_generated_total Total de tokens gerados\n",
            "# TYPE wmap_tokens_generated_total counter\n",
            "wmap_tokens_generated_total {}\n",
            "# HELP wmap_cancelled_total Total de gerações canceladas por desconexão do cliente\n",
            "# TYPE wmap_cancelled_total counter\n",
            "wmap_cancelled_total {}\n",
            "# HELP wmap_queue_rejected_total Total de requisições rejeitadas (503 fila cheia)\n",
            "# TYPE wmap_queue_rejected_total counter\n",
            "wmap_queue_rejected_total {}\n",
            "# HELP wmap_queue_in_flight Requisições em execução ou aguardando GPU\n",
            "# TYPE wmap_queue_in_flight gauge\n",
            "wmap_queue_in_flight {}\n",
            "# HELP wmap_vram_free_bytes Memória VRAM livre na GPU\n",
            "# TYPE wmap_vram_free_bytes gauge\n",
            "wmap_vram_free_bytes {}\n",
            "# HELP wmap_vram_total_bytes Memória VRAM total da GPU\n",
            "# TYPE wmap_vram_total_bytes gauge\n",
            "wmap_vram_total_bytes {}\n",
            "# HELP wmap_moe_cache_hits_total Acertos no cache LRU de especialistas MoE na VRAM\n",
            "# TYPE wmap_moe_cache_hits_total counter\n",
            "wmap_moe_cache_hits_total {}\n",
            "# HELP wmap_moe_cache_misses_total Faltas no cache LRU de especialistas MoE na VRAM\n",
            "# TYPE wmap_moe_cache_misses_total counter\n",
            "wmap_moe_cache_misses_total {}\n",
            "# HELP wmap_prefix_cache_hits_total Acertos no Prefix Cache (VRAM + RAM multi-conversa)\n",
            "# TYPE wmap_prefix_cache_hits_total counter\n",
            "wmap_prefix_cache_hits_total {}\n",
            "# HELP wmap_prefix_cache_tokens_saved_total Tokens de prefill poupados pelo Prefix Cache\n",
            "# TYPE wmap_prefix_cache_tokens_saved_total counter\n",
            "wmap_prefix_cache_tokens_saved_total {}\n",
            "# HELP wmap_uptime_seconds Tempo de atividade do servidor WMap\n",
            "# TYPE wmap_uptime_seconds gauge\n",
            "wmap_uptime_seconds {}\n",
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
        .map(|d| TagModel {
            name: d.name.clone(),
            model: d.name.clone(),
            size: d.size_bytes,
            details: json!({
                "format": "wmap-v1",
                "family": d.family,
                "quantization_level": "BF16-lossless-WXE1"
            }),
        })
        .collect();
    Json(json!({ "models": models }))
}

async fn api_ps(State(state): State<Arc<AppState>>) -> Json<Value> {
    let slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = &slot.model {
        let size = m.vram_bytes();
        let family = m.family();
        Json(json!({
            "models": [{
                "name": slot.name,
                "model": slot.name,
                "size": size,
                "size_vram": size,
                "details": {
                    "format": "wmap-v1",
                    "family": family,
                    "quantization_level": "BF16-lossless-WXE1"
                }
            }]
        }))
    } else {
        Json(json!({ "models": [] }))
    }
}

async fn api_show(State(state): State<Arc<AppState>>) -> Json<Value> {
    let slot = state.active.lock().unwrap_or_else(|e| e.into_inner());
    let has_vis = slot.model.as_ref().is_some_and(|m| m.has_vision());
    let mut caps = vec!["completion", "tools", "thinking"];
    if has_vis {
        caps.push("vision");
    }
    Json(json!({
        "model": slot.name,
        "format": "wmap-v1",
        "quantization_level": "BF16-lossless-WXE1",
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
                "owned_by": "wmap"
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
    let max_tokens = extract_num_predict(&req.options, 512);
    let sampling = extract_sampling_ollama(&req.options);
    let stops = extract_stop_sequences(req.options.as_ref().and_then(|o| o.get("stop")));
    let spec_k = state.cfg.spec_k;
    let req_model = req.model;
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
    let st = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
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

        let mut acc_ids: Vec<u32> = Vec::new();
        let mut emitted_len = 0usize;
        let res = model.generate_controlled(
            enc.get_ids(),
            None,
            &[],
            max_tokens,
            true,
            spec_k,
            &sampling,
            Some(&cancel_bg),
            |tid| {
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
        finished_bg.store(true, Ordering::Relaxed);
    });

    match ready_rx.await {
        Ok(Ok(())) => {
            let stream = CancelOnDropStreamGlobal {
                inner: UnboundedReceiverStream::new(rx),
                cancel,
                finished,
                state: Arc::clone(&state),
            };
            axum::body::Body::from_stream(stream).into_response()
        }
        Ok(Err((code, msg))) => (code, Json(json!({"error": {"message": msg}}))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro ao inicializar geração").into_response(),
    }
}

async fn api_chat(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: OllamaChatReq = match parse_json_lenient(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let guard = match acquire_queue_slot(&state) {
        Ok(g) => g,
        Err(resp) => return resp,
    };
    let enable_thinking = req.think.unwrap_or(false);
    let image_sources: Vec<String> = req.messages.iter().flat_map(|m| m.image_sources()).collect();
    let max_tokens = extract_num_predict(&req.options, 2048);
    let sampling = extract_sampling_ollama(&req.options);
    let stops = extract_stop_sequences(req.options.as_ref().and_then(|o| o.get("stop")));
    let spec_k = state.cfg.spec_k;
    let req_model = req.model;
    let messages = req.messages;
    let tools = req.tools;

    if !req.stream {
        let st = Arc::clone(&state);
        let stops_bg = stops.clone();
        let tools_bg = tools.clone();
        let res = tokio::task::spawn_blocking(
            move || -> std::result::Result<(String, String, bool, usize, f64), (StatusCode, String)> {
                let _g = guard;
                let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
                let (model, mname) = st
                    .ensure_model_loaded(&mut slot, req_model.as_deref())
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                model
                    .bind_current_thread()
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                let (prompt, started_think) =
                    format_chat_prompt(model.family(), &messages, tools_bg.as_deref(), enable_thinking, false);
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
                Ok((mname, raw, started_think, gen.generated_ids.len(), gen.decode_seconds))
            },
        )
        .await;
        return match res {
            Ok(Ok((mname, raw, started_think, count, dec_s))) => {
                let (thinking, body_text) = split_thinking(&raw, started_think);
                let (body_trimmed, _) = trim_stop_sequences(&body_text, &stops);
                let (clean, _oai, ollama_tcs) = parse_qwen_tool_calls(&body_trimmed, tools.as_deref());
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
                    "eval_count": count,
                    "eval_duration": (dec_s * 1e9) as u64
                }))
                .into_response()
            }
            Ok(Err((code, msg))) => (code, Json(json!({"error": {"message": msg}}))).into_response(),
            Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro no chat").into_response(),
        };
    }

    let (ready_tx, ready_rx) = oneshot::channel::<std::result::Result<(), (StatusCode, String)>>();
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let st = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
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
        let (prompt, started_think) =
            format_chat_prompt(model.family(), &messages, tools.as_deref(), enable_thinking, false);
        let (prompt_ids, vis_embeds, img_grids) = match encode_prompt_and_images(model, &prompt, &image_sources) {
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
                    let safe_text = streamable_content_before_tool_call(&trimmed, has_tools, false);
                    if let Some(delta) = next_safe_stream_delta(safe_text, &mut emitted_content_len, &stops, hit_stop && !has_tools) {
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
        if let Ok(gen) = res {
            st.metrics
                .tokens_generated_total
                .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
            if !cancel_bg.load(Ordering::Relaxed) {
                let (clean_final, _oai, ollama_tcs) = parse_qwen_tool_calls(&last_content_full, tools.as_deref());
                let final_flush_src = streamable_content_before_tool_call(&last_content_full, has_tools, true);
                let flush_target = if ollama_tcs.is_empty() && !has_tools {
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
                let done_line = json!({
                    "model": mname,
                    "message": msg,
                    "done": true,
                    "eval_count": gen.generated_ids.len(),
                    "eval_duration": (gen.decode_seconds * 1e9) as u64
                })
                .to_string()
                    + "\n";
                let _ = tx.send(done_line);
            }
        }
        finished_bg.store(true, Ordering::Relaxed);
    });

    match ready_rx.await {
        Ok(Ok(())) => {
            let stream = CancelOnDropStreamGlobal {
                inner: UnboundedReceiverStream::new(rx),
                cancel,
                finished,
                state: Arc::clone(&state),
            };
            axum::body::Body::from_stream(stream).into_response()
        }
        Ok(Err((code, msg))) => (code, Json(json!({"error": {"message": msg}}))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro ao inicializar chat").into_response(),
    }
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
    let enable_thinking = match (req.enable_thinking, req.reasoning_effort.as_deref()) {
        (Some(b), _) => b,
        (None, Some("off")) => false,
        (None, Some(_)) => true,
        (None, None) => false,
    };
    let json_mode = req
        .response_format
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .is_some_and(|t| t == "json_object" || t == "json_schema");
    let image_sources: Vec<String> = req.messages.iter().flat_map(|m| m.image_sources()).collect();
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(2048);
    let sampling = extract_sampling_openai(&req);
    let stops = extract_stop_sequences(req.stop.as_ref());
    let spec_k = state.cfg.spec_k;
    let req_model = req.model;
    let messages = req.messages;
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
            move || -> std::result::Result<(String, String, bool, usize, usize, bool), (StatusCode, String)> {
                let _g = guard;
                let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
                let (model, mname) = st
                    .ensure_model_loaded(&mut slot, req_model.as_deref())
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                model
                    .bind_current_thread()
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                let (prompt, started_think) =
                    format_chat_prompt(model.family(), &messages, tools_bg.as_deref(), enable_thinking, json_mode);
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
                Ok((mname, raw, started_think, p_len, gen.generated_ids.len(), hit_stop_seq))
            },
        )
        .await;
        return match res {
            Ok(Ok((mname, raw, started_think, p_len, c_len, hit_stop_seq))) => {
                let (thinking, body_text) = split_thinking(&raw, started_think);
                let (body_trimmed, _) = trim_stop_sequences(&body_text, &stops);
                let (clean, openai_tcs, _oll) = parse_qwen_tool_calls(&body_trimmed, tools.as_deref());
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
    let st = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _g = guard;
        let mut slot = st.active.lock().unwrap_or_else(|e| e.into_inner());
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
        let (prompt, started_think) =
            format_chat_prompt(model.family(), &messages, tools.as_deref(), enable_thinking, json_mode);
        let (prompt_ids, vis_embeds, img_grids) = match encode_prompt_and_images(model, &prompt, &image_sources) {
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
                    let safe_text = streamable_content_before_tool_call(&trimmed, has_tools, false);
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
            let (clean_final, openai_tcs, _oll) = parse_qwen_tool_calls(&last_content_full, tools.as_deref());
            let flush_target = if has_tools {
                if openai_tcs.is_empty() {
                    clean_final.as_str()
                } else {
                    streamable_content_before_tool_call(&last_content_full, true, true)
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
            let end_chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": mname,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
            })
            .to_string();
            let _ = tx.send(Event::default().data(end_chunk));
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
        finished_bg.store(true, Ordering::Relaxed);
    });

    match ready_rx.await {
        Ok(Ok(())) => {
            let stream = CancelOnDropStreamGlobal {
                inner: UnboundedReceiverStream::new(rx),
                cancel,
                finished,
                state: Arc::clone(&state),
            };
            Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
        }
        Ok(Err((code, msg))) => (
            code,
            Json(json!({"error": {"message": msg, "type": "invalid_request_error"}})),
        )
            .into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Erro ao inicializar stream OpenAI").into_response(),
    }
}

async fn shutdown_signal() {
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
        _ = ctrl_c => { eprintln!("[wmap-server] Recebido SIGINT, encerrando graciosamente..."); }
        _ = terminate => { eprintln!("[wmap-server] Recebido SIGTERM, encerrando graciosamente..."); }
    }
}

pub async fn serve_http(
    initial_model: Option<(String, AnyWmapModel)>,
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
            let first = cat_map.keys().next().cloned().unwrap_or_default();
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
        "(nenhum — baixe via WMap Studio)".to_string()
    } else {
        cat_map.keys().cloned().collect::<Vec<_>>().join(", ")
    };

    let db_path = cfg.db_path.clone().unwrap_or_else(default_db_path);
    let db = Arc::new(StudioDb::open(&db_path)?);
    let db_display = db.path().display().to_string();
    let cache_path = default_context_cache_path();
    let context_cache = Arc::new(ContextCacheDb::open(&cache_path)?);

    let state = Arc::new(AppState {
        cfg,
        catalog: RwLock::new(cat_map),
        default_model: RwLock::new(default_model),
        active: Mutex::new(active_slot),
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
        remote: Arc::new(RemoteAccessManager::new()),
        bg_tasks: Arc::new(BackgroundTaskManager::new()),
        swarm: Arc::new(SwarmManager::new()),
        sync_tx: broadcast::channel(256).0,
    });

    // Scheduler de automações locais em background (verifica a cada 30s)
    let sched_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(30));
        interval.tick().await;
        loop {
            interval.tick().await;
            let due = due_schedules();
            for task in due {
                eprintln!("[wmap-schedule] Disparando automação '{}' ({})", task.name, task.id);
                let _ = spawn_scheduled_task_execution(Arc::clone(&sched_state), task);
            }
        }
    });

    let app = build_app_router(Arc::clone(&state));

    if state.remote.should_auto_enable() {
        let remote_router = build_app_router(Arc::clone(&state));
        if let Err(e) = state.remote.enable(None, remote_router).await {
            eprintln!("[wmap-remote] Aviso ao auto-ativar acesso remoto: {}", e);
        }
    }

    println!(
        "WMap Server v6 pronto em http://{} (modelos: [{}], spec_k={}, max_queue={}, auth={}, sqlite={}, /health, /metrics)",
        addr, model_list, spec_k, max_queue, auth_label, db_display
    );
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    let cleanup_state = Arc::clone(&state);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    cleanup_state.remote.shutdown();
    cleanup_state.bg_tasks.shutdown();
    if let Ok(mut b) = cleanup_state.browser.lock() {
        b.shutdown();
    }
    Ok(())
}

fn build_app_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(root_handler))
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
        .route("/api/studio/sync/events", get(studio_sync_events))
        .route("/api/studio/sync/live", post(studio_sync_live))
        .route(
            "/api/studio/conversations/:id",
            get(studio_get_conversation)
                .put(studio_upsert_conversation)
                .delete(studio_delete_conversation),
        )
        .route("/api/studio/attachments/:id", get(studio_get_attachment))
        .route("/api/studio/stats", get(studio_stats))
        .route("/api/studio/models/catalog", get(studio_models_catalog))
        .route("/api/studio/models/download", post(studio_download_model))
        .route("/api/studio/models/downloads", get(studio_list_downloads))
        .route("/api/studio/models/downloads/:id/cancel", post(studio_cancel_download))
        .route("/api/studio/models/:name", delete(studio_delete_model))
        .route("/api/studio/update/check", get(studio_update_check))
        .route("/api/studio/update/status", get(studio_update_status))
        .route("/api/studio/update/apply", post(studio_update_apply))
        .route("/api/studio/mcps", get(studio_list_mcps).post(studio_upsert_mcp))
        .route("/api/studio/mcps/import", post(studio_import_mcp_json))
        .route("/api/studio/mcps/test", post(studio_test_mcp))
        .route("/api/studio/mcps/:name/toggle", post(studio_toggle_mcp))
        .route("/api/studio/mcps/:name", delete(studio_delete_mcp))
        .route("/api/studio/agent/info", get(studio_agent_info))
        .route("/api/studio/agent/run", post(studio_agent_run))
        .route("/api/studio/agent/events/:id", get(studio_agent_events))
        .route("/api/studio/agent/approve/:id", post(studio_agent_approve))
        .route("/api/studio/agent/stop/:id", post(studio_agent_stop))
        .route("/api/studio/agent/audit", get(studio_agent_audit))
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
        .route("/api/studio/files/read", post(studio_files_read))
        .route("/api/studio/files/tree", get(studio_files_tree))
        .route("/api/studio/files/view", get(studio_files_view))
        .route("/api/studio/git/diff", get(studio_git_diff))
        .route("/api/studio/rules", get(studio_list_rules).post(studio_upsert_rule))
        .route("/api/studio/rules/:id/toggle", post(studio_toggle_rule))
        .route("/api/studio/rules/:id", delete(studio_delete_rule))
        .route("/api/studio/checkpoints", get(studio_list_checkpoints))
        .route("/api/studio/checkpoints/:id/restore", post(studio_restore_checkpoint))
        .route("/api/studio/schedules", get(studio_list_schedules).post(studio_upsert_schedule))
        .route("/api/studio/schedules/:id/toggle", post(studio_toggle_schedule))
        .route("/api/studio/schedules/:id/run", post(studio_run_schedule_now))
        .route("/api/studio/schedules/:id", delete(studio_delete_schedule))
        .route("/api/studio/workspaces", get(studio_list_workspaces).post(studio_upsert_workspace))
        .route("/api/studio/workspaces/:id", delete(studio_delete_workspace))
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
        .route("/api/studio/remote/tunnel/start", post(studio_remote_tunnel_start))
        .route("/api/studio/remote/tunnel/stop", post(studio_remote_tunnel_stop))
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/*path", options(|| async { StatusCode::NO_CONTENT }))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), auth_middleware))
        .layer(middleware::from_fn(add_cors))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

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

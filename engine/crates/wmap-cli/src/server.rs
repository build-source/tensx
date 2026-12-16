//! Servidor HTTP de produção compatível com Ollama (`/`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`)
//! e OpenAI (`/v1/chat/completions`, `/v1/models`) + `/health` + `/metrics` (Prometheus),
//! com cancelamento instantâneo de geração, `stop` sequences, `max_completion_tokens`, fila limitada (`--max-queue`),
//! autenticação opcional (`--api-key`), shutdown gracioso (`SIGINT`/`SIGTERM`), multi-modelo sob demanda (`--models-dir`)
//! e Chat Web multimodal com botão Parar embutido em `GET /`.

use crate::hub::{
    download_hf_model, fetch_remote_catalog, safe_delete_model_path, sanitize_model_name,
    DownloadManager,
};
use crate::storage::{default_db_path, StudioDb, UpsertConversationInput};
use crate::updater::{perform_self_update, UpdateManager, CURRENT_VERSION};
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
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::UnboundedReceiverStream;
use wmap_model::qwen4_vision::{
    decode_image_source, IMAGE_PAD_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID,
};
use wmap_model::{AnyWmapModel, SamplingParams};

const CHAT_UI_HTML: &str = include_str!("chat_ui.html");
const STUDIO_ICON_SVG: &str = include_str!("../../../../packaging/linux/wmap-studio.svg");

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
    pub downloads: Arc<DownloadManager>,
    pub updater: Arc<UpdateManager>,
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

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub images: Option<Vec<String>>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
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
        if json_mode {
            sys.push_str(" Always respond with a valid JSON object only, without markdown fences.");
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
            if first.role == "system" {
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
    for m in &messages[start_idx..] {
        if m.role == "tool" {
            if is_qwen4 {
                prompt.push_str("<|im_start|>tool\n");
                prompt.push_str(&m.content_text());
                prompt.push_str("\n<|im_end|>\n");
            } else {
                prompt.push_str("<|im_start|>user\n<tool_response>\n");
                prompt.push_str(&m.content_text());
                prompt.push_str("\n</tool_response><|im_end|>\n");
            }
            continue;
        }
        prompt.push_str("<|im_start|>");
        prompt.push_str(&m.role);
        prompt.push('\n');
        let n_imgs = m.image_sources().len();
        for _ in 0..n_imgs {
            prompt.push_str(&format!("\u{E000}WMAP_IMG_{}\u{E001}", img_counter));
            img_counter += 1;
        }
        prompt.push_str(&m.content_text());
        if let Some(tcs) = &m.tool_calls {
            for tc in tcs {
                if let Some(f) = tc.get("function") {
                    let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let args = f.get("arguments").cloned().unwrap_or(json!({}));
                    prompt.push_str("\n<tool_call>\n");
                    prompt.push_str(&json!({"name": name, "arguments": args}).to_string());
                    prompt.push_str("\n</tool_call>");
                }
            }
        }
        prompt.push_str("<|im_end|>\n");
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

fn parse_qwen_tool_calls(raw: &str) -> (String, Vec<Value>, Vec<Value>) {
    let mut clean = String::new();
    let mut openai_calls = Vec::new();
    let mut ollama_calls = Vec::new();
    let mut rest = raw;
    let mut idx = 0usize;

    let mut push_call = |name: String, args: Value| {
        openai_calls.push(json!({
            "id": format!("call_wmap_{}", idx),
            "type": "function",
            "function": {
                "name": name,
                "arguments": if args.is_string() { args.as_str().unwrap().to_string() } else { args.to_string() }
            }
        }));
        ollama_calls.push(json!({
            "function": {
                "name": name,
                "arguments": args
            }
        }));
        idx += 1;
    };

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = after[..end].trim();
            if body.contains("<function=") {
                clean.push_str(body);
            } else if let Ok(parsed) = serde_json::from_str::<Value>(body) {
                let name = parsed.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let args = parsed.get("arguments").cloned().unwrap_or(json!({}));
                push_call(name, args);
            }
            rest = &after[end + "</tool_call>".len()..];
        } else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);

    if clean.contains("<function=") {
        let src = std::mem::take(&mut clean);
        let mut r = src.as_str();
        while let Some(start) = r.find("<function=") {
            clean.push_str(&r[..start]);
            let after_tag = &r[start + "<function=".len()..];
            if let Some(gt) = after_tag.find('>') {
                let fname = after_tag[..gt].trim().to_string();
                let body_start = &after_tag[gt + 1..];
                if let Some(end) = body_start.find("</function>") {
                    let body = &body_start[..end];
                    let mut map = serde_json::Map::new();
                    let mut pr = body;
                    while let Some(ps) = pr.find("<parameter=") {
                        let pa = &pr[ps + "<parameter=".len()..];
                        if let Some(pgt) = pa.find('>') {
                            let pname = pa[..pgt].trim().to_string();
                            let pval_start = &pa[pgt + 1..];
                            if let Some(pend) = pval_start.find("</parameter>") {
                                let pval_str = pval_start[..pend].trim();
                                let pval = serde_json::from_str::<Value>(pval_str)
                                    .unwrap_or_else(|_| Value::String(pval_str.to_string()));
                                map.insert(pname, pval);
                                pr = &pval_start[pend + "</parameter>".len()..];
                                continue;
                            }
                        }
                        break;
                    }
                    push_call(fname, Value::Object(map));
                    r = &body_start[end + "</function>".len()..];
                    continue;
                }
            }
            clean.push_str(&r[start..]);
            r = "";
            break;
        }
        clean.push_str(r);
    }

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
        || path == "/manifest.json"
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

async fn manifest_json_handler() -> Response {
    let body = json!({
        "name": "WMap Studio",
        "short_name": "WMap Studio",
        "description": "Motor nativo Rust + CUDA BF16 sem perdas e Chat Web Multimodal",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#10141a",
        "theme_color": "#10141a",
        "icons": [
            {
                "src": "/icon.svg",
                "sizes": "any",
                "type": "image/svg+xml",
                "purpose": "any maskable"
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
    Json(payload): Json<UpsertConversationInput>,
) -> Response {
    if id.trim().is_empty() || id.len() > 128 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "ID de conversa inválido" })),
        )
            .into_response();
    }
    match state.db.upsert_conversation(&id, payload) {
        Ok(saved) => Json(saved).into_response(),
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
) -> Response {
    match state.db.delete_conversation(&id) {
        Ok(deleted) => Json(json!({ "deleted": deleted, "id": id })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Erro ao remover conversa: {}", e) })),
        )
            .into_response(),
    }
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
    let max_tokens = extract_num_predict(&req.options, 512);
    let sampling = extract_sampling_ollama(&req.options);
    let stops = extract_stop_sequences(req.options.as_ref().and_then(|o| o.get("stop")));
    let spec_k = state.cfg.spec_k;
    let req_model = req.model;
    let messages = req.messages;
    let tools = req.tools;

    if !req.stream {
        let st = Arc::clone(&state);
        let stops_bg = stops.clone();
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
                    format_chat_prompt(model.family(), &messages, tools.as_deref(), enable_thinking, false);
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
                let (clean, _oai, ollama_tcs) = parse_qwen_tool_calls(&body_trimmed);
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
                    if let Some(delta) = next_safe_stream_delta(&trimmed, &mut emitted_content_len, &stops, hit_stop) {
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
                if let Some(delta) = next_safe_stream_delta(&last_content_full, &mut emitted_content_len, &stops, true) {
                    let line = json!({
                        "model": mname,
                        "message": {"role": "assistant", "content": delta},
                        "done": false
                    })
                    .to_string()
                        + "\n";
                    let _ = tx.send(line);
                }
                let (_clean, _oai, ollama_tcs) = parse_qwen_tool_calls(&last_content_full);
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
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(512);
    let sampling = extract_sampling_openai(&req);
    let stops = extract_stop_sequences(req.stop.as_ref());
    let spec_k = state.cfg.spec_k;
    let req_model = req.model;
    let messages = req.messages;
    let tools = req.tools;

    if !req.stream {
        let st = Arc::clone(&state);
        let stops_bg = stops.clone();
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
                    format_chat_prompt(model.family(), &messages, tools.as_deref(), enable_thinking, json_mode);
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
                let (clean, openai_tcs, _oll) = parse_qwen_tool_calls(&body_trimmed);
                let has_tc = !openai_tcs.is_empty();
                let mut msg = json!({"role": "assistant", "content": clean});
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
                    "id": "chatcmpl-wmap",
                    "object": "chat.completion",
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

        let ve = if vis_embeds.is_empty() {
            None
        } else {
            Some(vis_embeds.as_slice())
        };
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
                        let chunk = json!({
                            "id": "chatcmpl-wmap",
                            "object": "chat.completion.chunk",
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
                    if let Some(delta) = next_safe_stream_delta(&trimmed, &mut emitted_content_len, &stops, hit_stop) {
                        let chunk = json!({
                            "id": "chatcmpl-wmap",
                            "object": "chat.completion.chunk",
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
        if let Ok(gen) = res {
            st.metrics
                .tokens_generated_total
                .fetch_add(gen.generated_ids.len() as u64, Ordering::Relaxed);
        }
        if !cancel_bg.load(Ordering::Relaxed) {
            if let Some(delta) = next_safe_stream_delta(&last_content_full, &mut emitted_content_len, &stops, true) {
                let chunk = json!({
                    "id": "chatcmpl-wmap",
                    "object": "chat.completion.chunk",
                    "model": mname,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                })
                .to_string();
                let _ = tx.send(Event::default().data(chunk));
            }
            let (_clean, openai_tcs, _oll) = parse_qwen_tool_calls(&last_content_full);
            if !openai_tcs.is_empty() {
                let tc_chunk = json!({
                    "id": "chatcmpl-wmap",
                    "object": "chat.completion.chunk",
                    "model": mname,
                    "choices": [{"index": 0, "delta": {"tool_calls": openai_tcs}, "finish_reason": "tool_calls"}]
                })
                .to_string();
                let _ = tx.send(Event::default().data(tc_chunk));
            } else {
                let end_chunk = json!({
                    "id": "chatcmpl-wmap",
                    "object": "chat.completion.chunk",
                    "model": mname,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                })
                .to_string();
                let _ = tx.send(Event::default().data(end_chunk));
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
        downloads: Arc::new(DownloadManager::default()),
        updater: Arc::new(UpdateManager::default()),
    });

    let app = Router::new()
        .route("/", get(root_handler))
        .route("/icon.svg", get(icon_svg_handler))
        .route("/manifest.json", get(manifest_json_handler))
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/api/tags", get(api_tags))
        .route("/api/ps", get(api_ps))
        .route("/api/show", post(api_show))
        .route("/api/generate", post(api_generate))
        .route("/api/chat", post(api_chat))
        .route("/api/studio/conversations", get(studio_list_conversations))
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
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/*path", options(|| async { StatusCode::NO_CONTENT }))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), auth_middleware))
        .layer(middleware::from_fn(add_cors))
        .with_state(state);

    println!(
        "WMap Server v6 pronto em http://{} (modelos: [{}], spec_k={}, max_queue={}, auth={}, sqlite={}, /health, /metrics)",
        addr, model_list, spec_k, max_queue, auth_label, db_display
    );
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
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
}

//! Operações de Workspace para o TensX Studio:
//! 1. Gerenciador de Tarefas em Segundo Plano + Terminal Interativo (`BackgroundTaskManager`)
//! 2. Explorador de Arquivos & Visualizador de Código seguro
//! 3. Perfis de Workspace (`~/.config/tensx/workspaces.json`)
//! 4. Orquestrador Multi-Agente Visual (`SwarmManager`: Planejador → Implementador → Revisor → QA)
//! 5. Terminal PTY Interativo nativo (`PtyManager` via `portable-pty`)
//! 6. Edição Segura com Auto-Checkpoint & Busca Global (`Ctrl+Shift+F`)
//! 7. Revisão Git Hunk-a-Hunk (`git_workspace_review`, `git_apply_hunk`, `git_revert_file`)

#![allow(dead_code)]

use anyhow::{anyhow, bail, Context, Result};
use futures_util::future::join_all;
use portable_pty::{native_pty_system, ChildKiller, CommandBuilder, MasterPty, PtySize};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

use crate::agent_runtime::{AgentRunManager, StartAgentRunReq};
use crate::browser_ctrl::BrowserController;
use crate::storage::StudioDb;

const MAX_LOG_LINES: usize = 600;
const MAX_STORED_TASKS: usize = 25;
const MAX_EXPLORER_FILE_BYTES: usize = 128 * 1024;
const PTY_SCROLLBACK_MAX_BYTES: usize = 64 * 1024;
const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_WORKTREE_DIFF_CHARS: usize = 16_000;

static TASK_SEQ: AtomicU64 = AtomicU64::new(1);
static SWARM_SEQ: AtomicU64 = AtomicU64::new(1);
static PTY_SEQ: AtomicU64 = AtomicU64::new(1);
static WRITE_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// 1. Background Tasks & Integrated Terminal
// ============================================================================

struct BgTaskInner {
    id: String,
    command: String,
    cwd: String,
    status: String, // "running" | "exited" | "killed"
    exit_code: Option<i32>,
    started_at: i64,
    ended_at: Option<i64>,
    total_lines: usize,
    logs: VecDeque<(usize, String)>,
    stdin: Option<ChildStdin>,
    child_pid: u32,
}

struct BgTaskHandle {
    inner: Arc<Mutex<BgTaskInner>>,
    child: Arc<Mutex<Option<Child>>>,
}

pub struct BackgroundTaskManager {
    tasks: Arc<Mutex<HashMap<String, Arc<BgTaskHandle>>>>,
    order: Arc<Mutex<Vec<String>>>,
}

impl Default for BackgroundTaskManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BackgroundTaskManager {
    pub fn new() -> Self {
        Self {
            tasks: Arc::new(Mutex::new(HashMap::new())),
            order: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn start_task(&self, command_str: &str, cwd: &Path) -> Result<Value> {
        let trimmed = command_str.trim();
        if trimmed.is_empty() {
            bail!("Comando vazio.");
        }
        if !cwd.is_dir() {
            bail!("Diretório de trabalho inválido: {}", cwd.display());
        }

        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("bash");
            c.arg("-lc").arg(trimmed);
            c
        };
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("powershell");
            c.args(["-NoProfile", "-Command", trimmed]);
            c
        };

        cmd.current_dir(cwd)
            .env("PATH", crate::mcp_client::enriched_path_env())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Falha ao iniciar processo: {}", trimmed))?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let id = format!("bg_{}_{}", now_ms(), TASK_SEQ.fetch_add(1, Ordering::Relaxed));
        let started_at = now_ms();
        let inner = Arc::new(Mutex::new(BgTaskInner {
            id: id.clone(),
            command: trimmed.to_string(),
            cwd: cwd.display().to_string(),
            status: "running".to_string(),
            exit_code: None,
            started_at,
            ended_at: None,
            total_lines: 0,
            logs: VecDeque::with_capacity(128),
            stdin,
            child_pid: pid,
        }));
        let child_slot = Arc::new(Mutex::new(Some(child)));
        let handle = Arc::new(BgTaskHandle {
            inner: Arc::clone(&inner),
            child: Arc::clone(&child_slot),
        });

        let push_line = |target: &Arc<Mutex<BgTaskInner>>, line: String| {
            let mut g = target.lock().unwrap_or_else(|e| e.into_inner());
            g.total_lines += 1;
            let n = g.total_lines;
            g.logs.push_back((n, line));
            while g.logs.len() > MAX_LOG_LINES {
                g.logs.pop_front();
            }
        };

        if let Some(out) = stdout {
            let target = Arc::clone(&inner);
            std::thread::spawn(move || {
                let reader = BufReader::new(out);
                for line in reader.lines().map_while(Result::ok) {
                    push_line(&target, line);
                }
            });
        }
        if let Some(err) = stderr {
            let target = Arc::clone(&inner);
            std::thread::spawn(move || {
                let reader = BufReader::new(err);
                for line in reader.lines().map_while(Result::ok) {
                    push_line(&target, format!("[stderr] {}", line));
                }
            });
        }

        // Thread monitora término do processo sem travar o Tokio
        let wait_inner = Arc::clone(&inner);
        let wait_child = Arc::clone(&child_slot);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(120));
            let mut cg = wait_child.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ch) = cg.as_mut() else {
                break;
            };
            match ch.try_wait() {
                Ok(Some(st)) => {
                    let mut ig = wait_inner.lock().unwrap_or_else(|e| e.into_inner());
                    if ig.status == "running" {
                        ig.status = "exited".to_string();
                    }
                    ig.exit_code = st.code();
                    ig.ended_at = Some(now_ms());
                    ig.stdin = None;
                    *cg = None;
                    break;
                }
                Ok(None) => {}
                Err(_) => {
                    let mut ig = wait_inner.lock().unwrap_or_else(|e| e.into_inner());
                    ig.status = "exited".to_string();
                    ig.ended_at = Some(now_ms());
                    ig.stdin = None;
                    *cg = None;
                    break;
                }
            }
        });

        {
            let mut map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            let mut ord = self.order.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(id.clone(), Arc::clone(&handle));
            ord.push(id.clone());
            while ord.len() > MAX_STORED_TASKS {
                let oldest = ord.remove(0);
                if let Some(h) = map.get(&oldest) {
                    let is_running = h.inner.lock().map(|g| g.status == "running").unwrap_or(false);
                    if !is_running {
                        map.remove(&oldest);
                    }
                }
            }
        }

        Ok(task_summary_json(&inner))
    }

    pub fn list_tasks(&self) -> Vec<Value> {
        let map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        let ord = self.order.lock().unwrap_or_else(|e| e.into_inner());
        ord.iter()
            .rev()
            .filter_map(|id| map.get(id))
            .map(|h| task_summary_json(&h.inner))
            .collect()
    }

    pub fn get_logs(&self, id: &str, after_line: usize) -> Option<Value> {
        let handle = {
            let map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            map.get(id).cloned()
        }?;
        let g = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
        let lines: Vec<Value> = g
            .logs
            .iter()
            .filter(|(n, _)| *n > after_line)
            .map(|(n, text)| json!({ "n": n, "text": text }))
            .collect();
        Some(json!({
            "id": g.id,
            "command": g.command,
            "cwd": g.cwd,
            "status": g.status,
            "exit_code": g.exit_code,
            "pid": g.child_pid,
            "started_at": g.started_at,
            "ended_at": g.ended_at,
            "next_line": g.total_lines,
            "lines": lines,
        }))
    }

    pub fn send_input(&self, id: &str, input: &str) -> Result<()> {
        let handle = {
            let map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            map.get(id).cloned()
        }
        .ok_or_else(|| anyhow!("Tarefa '{}' não encontrada.", id))?;
        let mut g = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
        let stdin = g
            .stdin
            .as_mut()
            .ok_or_else(|| anyhow!("Processo '{}' não está mais aceitando entrada.", id))?;
        stdin.write_all(input.as_bytes())?;
        if !input.ends_with('\n') {
            stdin.write_all(b"\n")?;
        }
        stdin.flush()?;
        Ok(())
    }

    pub fn kill_task(&self, id: &str) -> bool {
        let handle = {
            let map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            map.get(id).cloned()
        };
        let Some(h) = handle else {
            return false;
        };
        if let Ok(mut cg) = h.child.lock() {
            if let Some(ch) = cg.as_mut() {
                let _ = ch.kill();
                let _ = ch.wait();
                *cg = None;
            }
        }
        if let Ok(mut ig) = h.inner.lock() {
            ig.status = "killed".to_string();
            ig.ended_at = Some(now_ms());
            ig.stdin = None;
        }
        true
    }

    pub fn shutdown(&self) {
        let ids: Vec<String> = {
            let map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            map.keys().cloned().collect()
        };
        for id in ids {
            self.kill_task(&id);
        }
    }
}

impl Drop for BackgroundTaskManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn task_summary_json(inner: &Arc<Mutex<BgTaskInner>>) -> Value {
    let g = inner.lock().unwrap_or_else(|e| e.into_inner());
    let tail = g
        .logs
        .back()
        .map(|(_, s)| s.clone())
        .unwrap_or_default();
    json!({
        "id": g.id,
        "command": g.command,
        "cwd": g.cwd,
        "status": g.status,
        "exit_code": g.exit_code,
        "pid": g.child_pid,
        "started_at": g.started_at,
        "ended_at": g.ended_at,
        "total_lines": g.total_lines,
        "last_line": tail,
    })
}

// ============================================================================
// 2. Project File Explorer Tree & Safe Code Viewer
// ============================================================================

fn safe_join_inside_root(root: &Path, rel: &str) -> Result<PathBuf> {
    let root_canon = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let rel_clean = rel.trim().trim_start_matches('/').trim_start_matches('\\');
    if rel_clean.is_empty() || rel_clean == "." {
        return Ok(root_canon);
    }
    let rel_p = Path::new(rel_clean);
    for comp in rel_p.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            bail!("Caminho fora do workspace não permitido: {}", rel);
        }
    }
    let joined = root_canon.join(rel_p);
    let canon = joined.canonicalize().unwrap_or_else(|_| joined.clone());
    if !canon.starts_with(&root_canon) {
        bail!("Caminho escapa do diretório raiz do workspace.");
    }
    Ok(canon)
}

pub fn list_directory_tree(cwd: &Path, rel_path: Option<&str>) -> Result<Value> {
    let rel_str = rel_path.unwrap_or("").trim().trim_matches('/');
    let target = safe_join_inside_root(cwd, rel_str)?;
    if !target.is_dir() {
        bail!("Não é um diretório: {}", target.display());
    }
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&target)?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            ".git" | "node_modules" | "target" | "__pycache__" | ".venv" | ".venv-cuda"
        ) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let child_rel = if rel_str.is_empty() {
            name.clone()
        } else {
            format!("{}/{}", rel_str, name)
        };
        let ext = entry
            .path()
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let item = json!({
            "name": name,
            "rel_path": child_rel,
            "is_dir": meta.is_dir(),
            "size_bytes": if meta.is_dir() { 0 } else { meta.len() },
            "ext": ext,
        });
        if meta.is_dir() {
            dirs.push((name.to_ascii_lowercase(), item));
        } else {
            files.push((name.to_ascii_lowercase(), item));
        }
    }
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut entries: Vec<Value> = dirs.into_iter().map(|(_, v)| v).collect();
    entries.extend(files.into_iter().map(|(_, v)| v));
    Ok(json!({
        "cwd": cwd.display().to_string(),
        "rel_path": rel_str,
        "entries": entries,
    }))
}

pub fn read_explorer_file(cwd: &Path, rel_path: &str, max_bytes: usize) -> Result<Value> {
    let target = safe_join_inside_root(cwd, rel_path)?;
    if !target.is_file() {
        bail!("Arquivo não encontrado: {}", rel_path);
    }
    let meta = std::fs::metadata(&target)?;
    let cap = if max_bytes == 0 {
        MAX_EXPLORER_FILE_BYTES
    } else {
        max_bytes.min(512 * 1024)
    };
    let bytes = std::fs::read(&target)?;
    let truncated = bytes.len() > cap;
    let slice = &bytes[..bytes.len().min(cap)];
    let is_binary = slice.iter().take(4096).any(|&b| b == 0);
    let ext = target
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let language = match ext.as_str() {
        "rs" => "rust",
        "py" => "python",
        "js" | "mjs" | "cjs" => "javascript",
        "ts" | "tsx" => "typescript",
        "html" | "htm" => "html",
        "css" => "css",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "md" => "markdown",
        "sh" | "bash" => "bash",
        "cu" | "c" | "cpp" | "h" => "cpp",
        "sql" => "sql",
        _ => "plaintext",
    };
    if is_binary {
        return Ok(json!({
            "rel_path": rel_path,
            "language": language,
            "content": "",
            "lines": 0,
            "size_bytes": meta.len(),
            "truncated": false,
            "is_binary": true,
        }));
    }
    let content = String::from_utf8_lossy(slice).to_string();
    let lines = content.lines().count();
    Ok(json!({
        "rel_path": rel_path,
        "language": language,
        "content": content,
        "lines": lines,
        "size_bytes": meta.len(),
        "truncated": truncated,
        "is_binary": false,
    }))
}

fn is_skipped_search_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "node_modules"
            | "target"
            | "__pycache__"
            | ".cache"
            | ".next"
            | ".nuxt"
            | ".pytest_cache"
            | ".mypy_cache"
            | "dist"
            | "build"
    ) || name.starts_with(".venv")
}

fn is_binary_search_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "tensx"
            | "safetensors"
            | "gguf"
            | "bin"
            | "pt"
            | "pth"
            | "onnx"
            | "so"
            | "dll"
            | "dylib"
            | "exe"
            | "o"
            | "a"
            | "rlib"
            | "rmeta"
            | "pyc"
            | "pyo"
            | "class"
            | "wasm"
            | "zip"
            | "tar"
            | "gz"
            | "xz"
            | "zst"
            | "7z"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "ico"
            | "bmp"
            | "mp3"
            | "mp4"
            | "mov"
            | "avi"
            | "pdf"
            | "woff"
            | "woff2"
            | "ttf"
            | "otf"
            | "db"
            | "sqlite"
            | "sqlite3"
    )
}

/// Busca rápida `.gitignore`-aware de arquivos e pastas no workspace `cwd` usando `ignore::WalkBuilder`,
/// otimizada para autocomplete `@arquivo` e Command Palette (`Ctrl+K`) mesmo em monorepos grandes.
pub fn search_workspace_files(cwd: &Path, query: &str, limit: usize) -> Vec<Value> {
    const MAX_WALK_DEPTH: usize = 6;
    const MAX_SCANNED_ENTRIES: usize = 20_000;
    const MAX_MATCHED_ITEMS: usize = 2_000;

    let clamped_limit = limit.clamp(1, 50);
    if !cwd.exists() || !cwd.is_dir() {
        return Vec::new();
    }

    struct FoundItem {
        rank: u8,
        depth: usize,
        rel_path: String,
        rel_lower: String,
        is_dir: bool,
        size_bytes: u64,
    }

    let q = query.trim().to_ascii_lowercase();
    let mut matched: Vec<FoundItem> = Vec::with_capacity(clamped_limit.min(64));
    let mut scanned = 0usize;

    let walker = ignore::WalkBuilder::new(cwd)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .follow_links(false)
        .max_depth(Some(MAX_WALK_DEPTH))
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                let name = entry.file_name().to_string_lossy();
                if is_skipped_search_dir(&name) {
                    return false;
                }
            }
            true
        })
        .build();

    for entry_res in walker {
        if scanned >= MAX_SCANNED_ENTRIES || matched.len() >= MAX_MATCHED_ITEMS {
            break;
        }
        let Ok(entry) = entry_res else { continue };
        let depth = entry.depth();
        if depth == 0 {
            continue;
        }
        scanned += 1;

        let Some(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let is_dir = ft.is_dir();
        if !is_dir && !ft.is_file() {
            continue;
        }
        let path = entry.path();
        if !is_dir && is_binary_search_ext(path) {
            continue;
        }

        let Ok(rel_raw) = path.strip_prefix(cwd) else {
            continue;
        };
        let rel_path = rel_raw.to_string_lossy().replace('\\', "/");
        if rel_path.is_empty() {
            continue;
        }
        let rel_lower = rel_path.to_ascii_lowercase();
        let base_lower = entry.file_name().to_string_lossy().to_ascii_lowercase();

        let rank = if q.is_empty() {
            0
        } else if !rel_lower.contains(&q) {
            continue;
        } else if base_lower == q {
            0
        } else if base_lower.starts_with(&q) {
            1
        } else if rel_lower.starts_with(&q) {
            2
        } else if base_lower.contains(&q) {
            3
        } else {
            4
        };

        let size_bytes = if is_dir {
            0
        } else {
            entry.metadata().map(|m| m.len()).unwrap_or(0)
        };

        matched.push(FoundItem {
            rank,
            depth,
            rel_path,
            rel_lower,
            is_dir,
            size_bytes,
        });
    }

    matched.sort_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then_with(|| a.depth.cmp(&b.depth))
            .then_with(|| a.rel_path.len().cmp(&b.rel_path.len()))
            .then_with(|| a.rel_lower.cmp(&b.rel_lower))
    });

    matched
        .into_iter()
        .take(clamped_limit)
        .map(|item| {
            json!({
                "path": item.rel_path,
                "is_dir": item.is_dir,
                "size_bytes": item.size_bytes,
            })
        })
        .collect()
}

// ============================================================================
// 3. Perfis por Projeto (Workspaces)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceProfile {
    pub id: String,
    pub name: String,
    pub cwd: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_approval_str")]
    pub approval_mode: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub created_at: i64,
}

fn default_approval_str() -> String {
    "workspace".to_string()
}

pub fn default_workspaces_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("tensx").join("workspaces.json");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("workspaces.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".config").join("tensx").join("workspaces.json");
            }
        }
    }
    PathBuf::from("workspaces.json")
}

pub fn list_workspaces_at(path: &Path) -> Result<Vec<WorkspaceProfile>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(path)?;
    let list: Vec<WorkspaceProfile> = serde_json::from_str(&raw).unwrap_or_default();
    Ok(list)
}

pub fn list_workspaces() -> Result<Vec<WorkspaceProfile>> {
    list_workspaces_at(&default_workspaces_path())
}

pub fn upsert_workspace_at(path: &Path, mut prof: WorkspaceProfile) -> Result<Vec<WorkspaceProfile>> {
    prof.id = prof.id.trim().to_ascii_lowercase();
    if prof.id.is_empty()
        || prof.id.len() > 64
        || !prof
            .id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        bail!("ID de workspace inválido '{}': use letras, dígitos, '_' ou '-'.", prof.id);
    }
    if prof.name.trim().is_empty() || prof.cwd.trim().is_empty() {
        bail!("Nome e pasta do workspace são obrigatórios.");
    }
    if prof.created_at == 0 {
        prof.created_at = now_ms();
    }
    let mut list = list_workspaces_at(path)?;
    if let Some(pos) = list.iter().position(|w| w.id == prof.id) {
        list[pos] = prof;
    } else {
        list.push(prof);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&list)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(list)
}

pub fn upsert_workspace(prof: WorkspaceProfile) -> Result<Vec<WorkspaceProfile>> {
    upsert_workspace_at(&default_workspaces_path(), prof)
}

pub fn delete_workspace_at(path: &Path, id: &str) -> Result<Vec<WorkspaceProfile>> {
    let mut list = list_workspaces_at(path)?;
    list.retain(|w| w.id != id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&list)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(list)
}

pub fn delete_workspace(id: &str) -> Result<Vec<WorkspaceProfile>> {
    delete_workspace_at(&default_workspaces_path(), id)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FsDirectoryEntry {
    pub name: String,
    pub path: String,
    pub is_git: bool,
    pub has_skills: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FsBrowseResponse {
    pub current_path: String,
    pub parent_path: Option<String>,
    pub home_path: String,
    pub quick_roots: Vec<FsDirectoryEntry>,
    pub directories: Vec<FsDirectoryEntry>,
}

pub fn user_home_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(p) = std::env::var("USERPROFILE") {
            let t = p.trim();
            if !t.is_empty() {
                return PathBuf::from(t);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(p) = std::env::var("HOME") {
            let t = p.trim();
            if !t.is_empty() {
                return PathBuf::from(t);
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn dir_entry_flags(path: &Path) -> (bool, bool) {
    let is_git = path.join(".git").exists();
    let has_skills = path.join(".tensx").join("skills").is_dir()
        || path.join(".agents").join("skills").is_dir()
        || path.join(".claude").join("skills").is_dir();
    (is_git, has_skills)
}

pub fn browse_directories(
    requested: Option<&str>,
    filter: Option<&str>,
    show_hidden: bool,
) -> Result<FsBrowseResponse> {
    let home_raw = user_home_dir();
    let home_path_buf = std::fs::canonicalize(&home_raw).unwrap_or(home_raw);

    let resolved_req: Option<PathBuf> = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            if raw == "~" {
                home_path_buf.clone()
            } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
                home_path_buf.join(rest)
            } else {
                PathBuf::from(raw)
            }
        });

    let mut target = match resolved_req {
        Some(p) if p.is_dir() => p,
        _ => home_path_buf.clone(),
    };
    if let Ok(canon) = std::fs::canonicalize(&target) {
        target = canon;
    }

    let parent_path = target.parent().map(|p| p.to_string_lossy().to_string());
    let filter_lower = filter
        .map(|f| f.trim().to_ascii_lowercase())
        .filter(|f| !f.is_empty());

    let mut dirs: Vec<FsDirectoryEntry> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&target) {
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if !show_hidden && name.starts_with('.') {
                continue;
            }
            if let Some(ref f) = filter_lower {
                if !name.to_ascii_lowercase().contains(f) {
                    continue;
                }
            }
            let (is_git, has_skills) = dir_entry_flags(&path);
            dirs.push(FsDirectoryEntry {
                name,
                path: path.to_string_lossy().to_string(),
                is_git,
                has_skills,
            });
        }
    }
    dirs.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    dirs.truncate(200);

    let mut quick_roots: Vec<FsDirectoryEntry> = Vec::new();
    let mut seen_roots: HashSet<String> = HashSet::new();
    let mut push_root = |label: String, p: PathBuf| {
        if !p.is_dir() {
            return;
        }
        let canon = std::fs::canonicalize(&p).unwrap_or(p);
        let key = canon.to_string_lossy().to_string();
        if seen_roots.insert(key.clone()) {
            let (is_git, has_skills) = dir_entry_flags(&canon);
            quick_roots.push(FsDirectoryEntry {
                name: label,
                path: key,
                is_git,
                has_skills,
            });
        }
    };

    push_root("Home".to_string(), home_path_buf.clone());
    if let Ok(cwd_now) = std::env::current_dir() {
        let lbl = cwd_now
            .file_name()
            .map(|n| format!("Atual ({})", n.to_string_lossy()))
            .unwrap_or_else(|| "Workspace Atual".to_string());
        push_root(lbl, cwd_now);
    }
    for sub in [
        "Desktop",
        "Documents",
        "Documentos",
        "Projects",
        "Projetos",
        "Computadores",
        "dev",
        "workspace",
    ] {
        let p = home_path_buf.join(sub);
        if p.is_dir() {
            push_root(sub.to_string(), p);
        }
    }
    if let Ok(saved) = list_workspaces() {
        for ws in saved {
            push_root(ws.name, PathBuf::from(ws.cwd));
        }
    }

    Ok(FsBrowseResponse {
        current_path: target.to_string_lossy().to_string(),
        parent_path,
        home_path: home_path_buf.to_string_lossy().to_string(),
        quick_roots,
        directories: dirs,
    })
}

pub fn create_directory_at(parent: &str, name: &str) -> Result<PathBuf> {
    let parent_path = PathBuf::from(parent.trim());
    if !parent_path.is_dir() {
        bail!("Diretório pai inválido: '{}'", parent);
    }
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.len() > 120
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        bail!("Nome de pasta inválido: '{}'", name);
    }
    let dest = parent_path.join(trimmed);
    std::fs::create_dir_all(&dest)
        .with_context(|| format!("Falha ao criar pasta '{}'", dest.display()))?;
    Ok(dest)
}

// ============================================================================
// 4. Orquestrador Multi-Agente Visual (`SwarmManager`)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct StartSwarmReq {
    pub goal: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub approval_mode: Option<String>,
    #[serde(default = "default_swarm_roles")]
    pub roles: Vec<String>, // ex: ["planner", "coder", "reviewer", "qa"]
    #[serde(default)]
    pub enable_browser: bool,
    #[serde(default = "default_true_val")]
    pub enable_mcp: bool,
    #[serde(default)]
    pub parallel: bool,
    #[serde(default)]
    pub use_worktrees: bool,
}

fn default_swarm_roles() -> Vec<String> {
    vec!["planner".into(), "coder".into(), "reviewer".into()]
}

fn default_true_val() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct SwarmAgentCard {
    pub role_id: String,
    pub title: String,
    pub badge: String,
    pub status: String, // "pending" | "running" | "waiting_approval" | "done" | "error" | "stopped"
    pub run_id: Option<String>,
    pub output: String,
    pub steps: usize,
    pub pending_approval: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worktree_diff: Option<String>,
}

struct SwarmStateInner {
    swarm_id: String,
    goal: String,
    status: String, // "running" | "done" | "error" | "stopped"
    created_at: i64,
    parallel: bool,
    use_worktrees: bool,
    agents: Vec<SwarmAgentCard>,
    board_messages: Vec<Value>,
}

struct SwarmHandle {
    inner: Arc<Mutex<SwarmStateInner>>,
    cancelled: Arc<AtomicBool>,
}

fn is_git_repo_with_head(cwd: &str) -> bool {
    let dir = Path::new(cwd);
    if !dir.is_dir() {
        return false;
    }
    let inside = Command::new("git")
        .args(["rev-parse", "--is-inside-work-tree"])
        .current_dir(dir)
        .output()
        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "true")
        .unwrap_or(false);
    if !inside {
        return false;
    }
    Command::new("git")
        .args(["rev-parse", "--verify", "HEAD"])
        .current_dir(dir)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn create_temp_worktree(repo_cwd: &str, swarm_id: &str, role_id: &str, idx: usize) -> Option<PathBuf> {
    if !is_git_repo_with_head(repo_cwd) {
        return None;
    }
    let safe_role: String = role_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let wt_dir = std::env::temp_dir().join(format!(
        "tensx_wt_{}_{}_{}_{}",
        swarm_id,
        safe_role,
        idx,
        std::process::id()
    ));
    let wt_str = wt_dir.to_string_lossy().to_string();
    let out = Command::new("git")
        .args(["worktree", "add", "--detach", &wt_str, "HEAD"])
        .current_dir(repo_cwd)
        .output()
        .ok()?;
    if out.status.success() && wt_dir.is_dir() {
        Some(wt_dir)
    } else {
        let _ = std::fs::remove_dir_all(&wt_dir);
        None
    }
}

fn capture_worktree_diff(wt_path: &Path) -> Option<String> {
    let status = Command::new("git")
        .args(["-c", "core.quotepath=false", "status", "--short"])
        .current_dir(wt_path)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let diff = Command::new("git")
        .args(["-c", "core.quotepath=false", "diff", "HEAD"])
        .current_dir(wt_path)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    if status.is_empty() && diff.is_empty() {
        return None;
    }
    let combined = match (status.is_empty(), diff.is_empty()) {
        (false, false) => format!("{}\n\n{}", status, diff),
        (false, true) => status,
        (true, false) => diff,
        (true, true) => String::new(),
    };
    let clipped: String = combined.chars().take(MAX_WORKTREE_DIFF_CHARS).collect();
    Some(clipped)
}

// Uma árvore com alterações deve permanecer disponível para revisão e integração.
fn cleanup_clean_worktree(repo_cwd: &str, wt_path: &Path) {
    let clean = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=all"])
        .current_dir(wt_path)
        .output()
        .is_ok_and(|o| o.status.success() && o.stdout.is_empty());
    if clean {
        let _ = Command::new("git")
            .args(["worktree", "remove"])
            .arg(wt_path)
            .current_dir(repo_cwd)
            .output();
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_swarm_role(
    idx: usize,
    role_id: String,
    swarm_id: String,
    goal: String,
    shared_context: String,
    model: Option<String>,
    base_cwd: Option<String>,
    approval_mode: String,
    enable_browser: bool,
    enable_mcp: bool,
    use_worktrees: bool,
    base_url: String,
    api_key: Option<String>,
    agent_mgr: Arc<AgentRunManager>,
    shared_browser: Arc<Mutex<BrowserController>>,
    db: Option<Arc<StudioDb>>,
    run_inner: Arc<Mutex<SwarmStateInner>>,
    run_cancel: Arc<AtomicBool>,
) -> (usize, String, String, String) {
    let (title, _) = role_meta(&role_id);
    if run_cancel.load(Ordering::Relaxed) {
        let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
        g.agents[idx].status = "stopped".to_string();
        return (idx, title.to_string(), "stopped".to_string(), String::new());
    }

    let created_worktree: Option<(String, PathBuf)> = if use_worktrees {
        if let Some(ref repo_cwd) = base_cwd {
            let repo_clone = repo_cwd.clone();
            let sid_clone = swarm_id.clone();
            let role_clone = role_id.clone();
            let wt = tokio::task::spawn_blocking(move || {
                create_temp_worktree(&repo_clone, &sid_clone, &role_clone, idx)
            })
            .await
            .ok()
            .flatten();
            wt.map(|p| (repo_cwd.clone(), p))
        } else {
            None
        }
    } else {
        None
    };

    let effective_cwd = created_worktree
        .as_ref()
        .map(|(_, p)| p.to_string_lossy().to_string())
        .or_else(|| base_cwd.clone());

    let agent_prompt = build_swarm_role_prompt(&role_id, &goal, &shared_context);
    let role_approval = if role_id == "planner" || role_id == "reviewer" {
        "ask".to_string()
    } else {
        approval_mode
    };
    let start_req = StartAgentRunReq {
        prompt: agent_prompt,
        model,
        approval_mode: Some(role_approval),
        cwd: effective_cwd.clone(),
        enable_browser: enable_browser && role_id == "qa",
        enable_mcp,
        enable_thinking: false,
        max_steps: Some(12),
        session_id: Some(format!("{}_{}_{}", swarm_id, role_id, idx)),
        history: Vec::new(),
        ..Default::default()
    };
    let rid = agent_mgr.start_run(
        base_url,
        api_key,
        Some(shared_browser),
        None,
        start_req,
        db,
    );
    {
        let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
        g.agents[idx].status = "running".to_string();
        g.agents[idx].run_id = Some(rid.clone());
        g.agents[idx].worktree_path = created_worktree
            .as_ref()
            .map(|(_, p)| p.to_string_lossy().to_string());
        let start_msg = if created_worktree.is_some() {
            "Iniciou execução em git worktree isolado..."
        } else {
            "Iniciou execução da etapa..."
        };
        g.board_messages.push(json!({
            "from": title,
            "text": start_msg,
            "ts": now_ms(),
        }));
    }

    let mut after_seq = 0usize;
    let mut acc_text = String::new();
    let final_status: String;
    loop {
        if run_cancel.load(Ordering::Relaxed) {
            agent_mgr.stop_run(&rid);
            final_status = "stopped".to_string();
            break;
        }
        tokio::time::sleep(Duration::from_millis(220)).await;
        let Some(poll) = agent_mgr.poll_events(&rid, after_seq) else {
            final_status = "error".to_string();
            break;
        };
        after_seq = poll["next_seq"].as_u64().unwrap_or(after_seq as u64) as usize;
        if let Some(evts) = poll["events"].as_array() {
            for ev in evts {
                match ev["type"].as_str().unwrap_or("") {
                    "content_delta" => {
                        if let Some(d) = ev["delta"].as_str() {
                            acc_text.push_str(d);
                        }
                    }
                    "done" => {
                        if let Some(ft) = ev["final_text"].as_str() {
                            if !ft.trim().is_empty() {
                                acc_text = ft.to_string();
                            }
                        }
                    }
                    "error" => {
                        if let Some(m) = ev["message"].as_str() {
                            acc_text = format!("Erro: {}", m);
                        }
                    }
                    _ => {}
                }
            }
        }
        let st = poll["status"].as_str().unwrap_or("running").to_string();
        let pending = poll
            .get("pending_approval")
            .cloned()
            .filter(|v| !v.is_null());
        {
            let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
            g.agents[idx].status = st.clone();
            g.agents[idx].output = acc_text.clone();
            g.agents[idx].pending_approval = pending;
            if let Some(evts) = poll["events"].as_array() {
                for ev in evts {
                    if let Some(s) = ev["step"].as_u64() {
                        g.agents[idx].steps = g.agents[idx].steps.max(s as usize);
                    }
                }
            }
        }
        if matches!(st.as_str(), "done" | "error" | "stopped") {
            final_status = st;
            break;
        }
    }

    let wt_diff = if let Some((repo_cwd, wt_path)) = created_worktree {
        tokio::task::spawn_blocking(move || {
            let diff = capture_worktree_diff(&wt_path);
            cleanup_clean_worktree(&repo_cwd, &wt_path);
            diff
        })
        .await
        .ok()
        .flatten()
    } else {
        None
    };

    {
        let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
        g.agents[idx].status = final_status.clone();
        g.agents[idx].pending_approval = None;
        g.agents[idx].worktree_diff = wt_diff;
        g.board_messages.push(json!({
            "from": title,
            "text": format!(
                "Concluiu ({}): {}",
                final_status,
                acc_text.chars().take(240).collect::<String>()
            ),
            "ts": now_ms(),
        }));
    }

    (idx, title.to_string(), final_status, acc_text)
}

pub struct SwarmManager {
    swarms: Arc<Mutex<HashMap<String, Arc<SwarmHandle>>>>,
}

impl Default for SwarmManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SwarmManager {
    pub fn new() -> Self {
        Self {
            swarms: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn start_swarm(
        &self,
        base_url: String,
        api_key: Option<String>,
        agent_mgr: Arc<AgentRunManager>,
        shared_browser: Arc<Mutex<BrowserController>>,
        db: Option<Arc<StudioDb>>,
        req: StartSwarmReq,
    ) -> Result<Value> {
        if req.goal.trim().is_empty() {
            bail!("Informe o objetivo do Swarm Multi-Agente.");
        }
        let roles = if req.roles.is_empty() {
            default_swarm_roles()
        } else {
            req.roles.clone()
        };
        let cards: Vec<SwarmAgentCard> = roles
            .iter()
            .map(|r| {
                let (title, badge) = role_meta(r);
                SwarmAgentCard {
                    role_id: r.clone(),
                    title: title.to_string(),
                    badge: badge.to_string(),
                    status: "pending".to_string(),
                    run_id: None,
                    output: String::new(),
                    steps: 0,
                    pending_approval: None,
                    worktree_path: None,
                    worktree_diff: None,
                }
            })
            .collect();

        let swarm_id = format!("swarm_{}_{}", now_ms(), SWARM_SEQ.fetch_add(1, Ordering::Relaxed));
        let inner = Arc::new(Mutex::new(SwarmStateInner {
            swarm_id: swarm_id.clone(),
            goal: req.goal.clone(),
            status: "running".to_string(),
            created_at: now_ms(),
            parallel: req.parallel,
            use_worktrees: req.use_worktrees,
            agents: cards,
            board_messages: vec![json!({
                "from": "Coordenador",
                "text": format!(
                    "Objetivo da equipe ({}{}): {}",
                    if req.parallel { "paralelo" } else { "sequencial" },
                    if req.use_worktrees { " + worktrees" } else { "" },
                    req.goal
                ),
                "ts": now_ms(),
            })],
        }));
        let cancelled = Arc::new(AtomicBool::new(false));
        let handle = Arc::new(SwarmHandle {
            inner: Arc::clone(&inner),
            cancelled: Arc::clone(&cancelled),
        });
        {
            let mut map = self.swarms.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(swarm_id.clone(), Arc::clone(&handle));
        }

        let snap = swarm_snapshot(&inner);
        let run_inner = Arc::clone(&inner);
        let run_cancel = Arc::clone(&cancelled);
        tokio::spawn(async move {
            let approval_mode = req.approval_mode.clone().unwrap_or_else(|| "workspace".into());

            if req.parallel {
                let mut handles = Vec::with_capacity(roles.len());
                for (idx, role_id) in roles.into_iter().enumerate() {
                    let h = tokio::spawn(execute_swarm_role(
                        idx,
                        role_id,
                        swarm_id.clone(),
                        req.goal.clone(),
                        String::new(),
                        req.model.clone(),
                        req.cwd.clone(),
                        approval_mode.clone(),
                        req.enable_browser,
                        req.enable_mcp,
                        req.use_worktrees,
                        base_url.clone(),
                        api_key.clone(),
                        Arc::clone(&agent_mgr),
                        Arc::clone(&shared_browser),
                        db.clone(),
                        Arc::clone(&run_inner),
                        Arc::clone(&run_cancel),
                    ));
                    handles.push(h);
                }

                let results = join_all(handles).await;
                let any_stopped = run_cancel.load(Ordering::Relaxed)
                    || results
                        .iter()
                        .any(|r| matches!(r, Ok((_, _, st, _)) if st == "stopped"));
                let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                g.status = if any_stopped {
                    "stopped".to_string()
                } else {
                    "done".to_string()
                };
                g.board_messages.push(json!({
                    "from": "Coordenador",
                    "text": if any_stopped {
                        "Swarm Multi-Agente paralelo interrompido."
                    } else {
                        "Todas as etapas paralelas do Swarm Multi-Agente foram concluídas!"
                    },
                    "ts": now_ms(),
                }));
            } else {
                let mut shared_context = String::new();
                for (idx, role_id) in roles.into_iter().enumerate() {
                    if run_cancel.load(Ordering::Relaxed) {
                        let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                        g.status = "stopped".to_string();
                        for a in &mut g.agents[idx..] {
                            a.status = "stopped".to_string();
                        }
                        return;
                    }
                    let (_, title, final_status, acc_text) = execute_swarm_role(
                        idx,
                        role_id,
                        swarm_id.clone(),
                        req.goal.clone(),
                        shared_context.clone(),
                        req.model.clone(),
                        req.cwd.clone(),
                        approval_mode.clone(),
                        req.enable_browser,
                        req.enable_mcp,
                        req.use_worktrees,
                        base_url.clone(),
                        api_key.clone(),
                        Arc::clone(&agent_mgr),
                        Arc::clone(&shared_browser),
                        db.clone(),
                        Arc::clone(&run_inner),
                        Arc::clone(&run_cancel),
                    )
                    .await;

                    let excerpt: String = acc_text.chars().take(1800).collect();
                    shared_context
                        .push_str(&format!("\n### Saída do agente [{}]:\n{}\n", title, excerpt));

                    if final_status == "stopped" {
                        let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                        g.status = "stopped".to_string();
                        return;
                    }
                }

                let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                g.status = "done".to_string();
                g.board_messages.push(json!({
                    "from": "Coordenador",
                    "text": "Todas as etapas do Swarm Multi-Agente foram concluídas!",
                    "ts": now_ms(),
                }));
            }
        });

        Ok(snap)
    }

    pub fn get_swarm(&self, swarm_id: &str) -> Option<Value> {
        let map = self.swarms.lock().unwrap_or_else(|e| e.into_inner());
        map.get(swarm_id).map(|h| swarm_snapshot(&h.inner))
    }

    pub fn stop_swarm(&self, swarm_id: &str) -> bool {
        let map = self.swarms.lock().unwrap_or_else(|e| e.into_inner());
        let Some(h) = map.get(swarm_id) else {
            return false;
        };
        h.cancelled.store(true, Ordering::Relaxed);
        true
    }
}

fn swarm_snapshot(inner: &Arc<Mutex<SwarmStateInner>>) -> Value {
    let g = inner.lock().unwrap_or_else(|e| e.into_inner());
    json!({
        "swarm_id": g.swarm_id,
        "goal": g.goal,
        "status": g.status,
        "created_at": g.created_at,
        "parallel": g.parallel,
        "use_worktrees": g.use_worktrees,
        "agents": g.agents,
        "board_messages": g.board_messages,
    })
}

fn role_meta(role_id: &str) -> (&'static str, &'static str) {
    match role_id {
        "planner" => ("Planejador", "Arquitetura & Plano"),
        "coder" => ("Implementador", "Código & Edições"),
        "reviewer" => ("Revisor", "Qualidade & Segurança"),
        "qa" => ("QA Navegador", "Testes & Chrome CDP"),
        _ => ("Especialista", "Execução"),
    }
}

fn build_swarm_role_prompt(role_id: &str, goal: &str, prev_ctx: &str) -> String {
    let prev = if prev_ctx.trim().is_empty() {
        String::new()
    } else {
        format!("\nContexto produzido pelos agentes anteriores:{}\n", prev_ctx)
    };
    match role_id {
        "planner" => format!(
            "Você é o agente PLANEJADOR de uma equipe multi-agente.\nObjetivo: {}\nInspecione o workspace (somente leitura) e produza um plano objetivo em português com passos claros, arquivos envolvidos e critérios de validação. NÃO modifique arquivos nesta etapa.{}",
            goal, prev
        ),
        "coder" => format!(
            "Você é o agente IMPLEMENTADOR de uma equipe multi-agente.\nObjetivo: {}\n{}Execute as alterações necessárias nos arquivos do workspace seguindo o plano acima e teste o resultado com comandos reais. Responda resumindo o que foi alterado e verificado.",
            goal, prev
        ),
        "reviewer" => format!(
            "Você é o agente REVISOR de código de uma equipe multi-agente.\nObjetivo: {}\n{}Inspecione os arquivos modificados ou rode checagens somente-leitura, verifique bugs, segurança e clareza, e entregue um parecer conciso em português.",
            goal, prev
        ),
        "qa" => format!(
            "Você é o agente QA de validação final.\nObjetivo: {}\n{}Valide o resultado final executando testes ou inspecionando a página no navegador Chrome (se aplicável) e entregue o veredito final.",
            goal, prev
        ),
        _ => format!("Objetivo: {}\n{}", goal, prev),
    }
}

// ============================================================================
// 5. Real Interactive PTY Manager (`PtyManager` via `portable-pty`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtySessionInfo {
    pub id: String,
    pub cwd: String,
    pub shell: String,
    pub cols: u16,
    pub rows: u16,
    pub alive: bool,
    pub created_at: u64,
}

struct PtySession {
    id: String,
    cwd: String,
    shell: String,
    cols: AtomicU16,
    rows: AtomicU16,
    alive: Arc<AtomicBool>,
    created_at: u64,
    master: Mutex<Box<dyn MasterPty + Send>>,
    writer: Mutex<Box<dyn Write + Send>>,
    killer: Mutex<Box<dyn ChildKiller + Send + Sync>>,
    scrollback: Arc<Mutex<String>>,
    tx: broadcast::Sender<String>,
}

impl PtySession {
    fn info(&self) -> PtySessionInfo {
        PtySessionInfo {
            id: self.id.clone(),
            cwd: self.cwd.clone(),
            shell: self.shell.clone(),
            cols: self.cols.load(Ordering::Relaxed),
            rows: self.rows.load(Ordering::Relaxed),
            alive: self.alive.load(Ordering::Relaxed),
            created_at: self.created_at,
        }
    }
}

fn append_scrollback(buf: &mut String, chunk: &str, max_bytes: usize) {
    buf.push_str(chunk);
    if buf.len() > max_bytes {
        let mut cut = buf.len() - max_bytes;
        while cut < buf.len() && !buf.is_char_boundary(cut) {
            cut += 1;
        }
        buf.drain(..cut);
    }
}

fn resolve_default_shell() -> String {
    #[cfg(unix)]
    {
        if let Ok(sh) = std::env::var("SHELL") {
            let trimmed = sh.trim();
            if !trimmed.is_empty() && Path::new(trimmed).exists() {
                return trimmed.to_string();
            }
        }
        if Path::new("/bin/bash").exists() {
            return "/bin/bash".to_string();
        }
        "/bin/sh".to_string()
    }
    #[cfg(windows)]
    {
        if let Ok(comspec) = std::env::var("COMSPEC") {
            if !comspec.trim().is_empty() {
                return comspec;
            }
        }
        "powershell.exe".to_string()
    }
}

pub struct PtyManager {
    sessions: Arc<Mutex<HashMap<String, Arc<PtySession>>>>,
    order: Arc<Mutex<Vec<String>>>,
}

impl Default for PtyManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PtyManager {
    pub fn new() -> Self {
        Self {
            sessions: Arc::new(Mutex::new(HashMap::new())),
            order: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn create_session(
        &self,
        cwd: &str,
        cols: u16,
        rows: u16,
    ) -> std::result::Result<PtySessionInfo, String> {
        let resolved_cwd = if cwd.trim().is_empty() {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| ".".to_string())
        } else {
            cwd.trim().to_string()
        };
        if !Path::new(&resolved_cwd).is_dir() {
            return Err(format!("Diretório de trabalho inválido: {}", resolved_cwd));
        }

        let norm_cols = if cols == 0 { 80 } else { cols.clamp(20, 400) };
        let norm_rows = if rows == 0 { 24 } else { rows.clamp(5, 200) };
        let shell = resolve_default_shell();

        let pty_system = native_pty_system();
        let portable_pty::PtyPair { slave, master } = pty_system
            .openpty(PtySize {
                rows: norm_rows,
                cols: norm_cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| format!("Falha ao abrir PTY nativo: {}", e))?;

        let mut cmd = CommandBuilder::new(&shell);
        cmd.cwd(&resolved_cwd);
        cmd.env("TERM", "xterm-256color");
        cmd.env("COLORTERM", "truecolor");
        cmd.env("PATH", crate::mcp_client::enriched_path_env());

        let mut child = slave
            .spawn_command(cmd)
            .map_err(|e| format!("Falha ao iniciar shell '{}' no PTY: {}", shell, e))?;
        drop(slave);

        let killer = child.clone_killer();
        let mut reader = master
            .try_clone_reader()
            .map_err(|e| format!("Falha ao clonar leitor do PTY: {}", e))?;
        let writer = master
            .take_writer()
            .map_err(|e| format!("Falha ao obter escritor do PTY: {}", e))?;

        let (tx, _) = broadcast::channel::<String>(256);
        let scrollback = Arc::new(Mutex::new(String::new()));
        let alive = Arc::new(AtomicBool::new(true));

        let reader_sb = Arc::clone(&scrollback);
        let reader_tx = tx.clone();
        let reader_alive = Arc::clone(&alive);
        std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let chunk = String::from_utf8_lossy(&buf[..n]).to_string();
                        {
                            let mut sb = reader_sb.lock().unwrap_or_else(|e| e.into_inner());
                            append_scrollback(&mut sb, &chunk, PTY_SCROLLBACK_MAX_BYTES);
                        }
                        let _ = reader_tx.send(chunk);
                    }
                    Err(_) => break,
                }
            }
            reader_alive.store(false, Ordering::SeqCst);
        });

        let waiter_alive = Arc::clone(&alive);
        std::thread::spawn(move || {
            let _ = child.wait();
            waiter_alive.store(false, Ordering::SeqCst);
        });

        let id = format!("pty_{}_{}", now_ms(), PTY_SEQ.fetch_add(1, Ordering::Relaxed));
        let created_at = now_secs();
        let session = Arc::new(PtySession {
            id: id.clone(),
            cwd: resolved_cwd,
            shell,
            cols: AtomicU16::new(norm_cols),
            rows: AtomicU16::new(norm_rows),
            alive,
            created_at,
            master: Mutex::new(master),
            writer: Mutex::new(writer),
            killer: Mutex::new(killer),
            scrollback,
            tx,
        });

        let info = session.info();
        {
            let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let mut ord = self.order.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(id.clone(), session);
            ord.push(id);
        }

        Ok(info)
    }

    pub fn list_sessions(&self) -> Vec<PtySessionInfo> {
        let map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let ord = self.order.lock().unwrap_or_else(|e| e.into_inner());
        ord.iter()
            .filter_map(|id| map.get(id))
            .map(|s| s.info())
            .collect()
    }

    pub fn get_scrollback_and_subscribe(
        &self,
        id: &str,
    ) -> std::result::Result<(String, broadcast::Receiver<String>), String> {
        let session = {
            let map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            map.get(id).cloned()
        }
        .ok_or_else(|| format!("Sessão PTY '{}' não encontrada.", id))?;

        let sb = session.scrollback.lock().unwrap_or_else(|e| e.into_inner());
        let rx = session.tx.subscribe();
        Ok((sb.clone(), rx))
    }

    pub fn write_input(&self, id: &str, data: &[u8]) -> std::result::Result<(), String> {
        let session = {
            let map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            map.get(id).cloned()
        }
        .ok_or_else(|| format!("Sessão PTY '{}' não encontrada.", id))?;

        let mut writer = session.writer.lock().unwrap_or_else(|e| e.into_inner());
        writer
            .write_all(data)
            .and_then(|_| writer.flush())
            .map_err(|e| format!("Falha ao enviar entrada ao PTY '{}': {}", id, e))
    }

    pub fn resize(&self, id: &str, cols: u16, rows: u16) -> std::result::Result<(), String> {
        let session = {
            let map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            map.get(id).cloned()
        }
        .ok_or_else(|| format!("Sessão PTY '{}' não encontrada.", id))?;

        let norm_cols = cols.clamp(20, 400);
        let norm_rows = rows.clamp(5, 200);
        let master = session.master.lock().unwrap_or_else(|e| e.into_inner());
        master
            .resize(PtySize {
                rows: norm_rows,
                cols: norm_cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| format!("Falha ao redimensionar PTY '{}': {}", id, e))?;
        session.cols.store(norm_cols, Ordering::Relaxed);
        session.rows.store(norm_rows, Ordering::Relaxed);
        Ok(())
    }

    pub fn kill_session(&self, id: &str) -> std::result::Result<bool, String> {
        let removed = {
            let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let mut ord = self.order.lock().unwrap_or_else(|e| e.into_inner());
            ord.retain(|x| x != id);
            map.remove(id)
        };
        let Some(session) = removed else {
            return Ok(false);
        };
        if let Ok(mut killer) = session.killer.lock() {
            let _ = killer.kill();
        }
        session.alive.store(false, Ordering::SeqCst);
        Ok(true)
    }

    pub fn shutdown(&self) {
        let ids: Vec<String> = {
            let map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            map.keys().cloned().collect()
        };
        for id in ids {
            let _ = self.kill_session(&id);
        }
    }
}

impl Drop for PtyManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// 6. Workspace File Write (Auto-Checkpoint) & Global Content Search (Ctrl+Shift+F)
// ============================================================================

fn safe_resolve_write_target(
    cwd: &Path,
    rel_path: &str,
) -> std::result::Result<(PathBuf, String), String> {
    if !cwd.is_dir() {
        return Err(format!("Diretório de workspace inválido: {}", cwd.display()));
    }
    let root_canon = cwd
        .canonicalize()
        .map_err(|e| format!("Falha ao resolver workspace '{}': {}", cwd.display(), e))?;
    let trimmed = rel_path.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Err("Caminho relativo de arquivo não pode ficar vazio.".to_string());
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err(format!(
            "Caminho absoluto não permitido fora do workspace: {}",
            rel_path
        ));
    }
    let rel_p = Path::new(trimmed);
    let mut clean_parts: Vec<String> = Vec::new();
    for comp in rel_p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => clean_parts.push(seg.to_string_lossy().to_string()),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Caminho fora do workspace não permitido: {}",
                    rel_path
                ));
            }
        }
    }
    if clean_parts.is_empty() {
        return Err("Caminho relativo de arquivo inválido.".to_string());
    }

    let clean_rel = clean_parts.join("/");
    let joined = root_canon.join(&clean_rel);

    // Verifica que o ancestral existente mais próximo permanece dentro de root_canon
    let mut anc = joined.parent();
    while let Some(p) = anc {
        if p.exists() {
            let anc_canon = p
                .canonicalize()
                .map_err(|e| format!("Falha ao resolver diretório pai: {}", e))?;
            if !anc_canon.starts_with(&root_canon) {
                return Err("Caminho escapa do diretório raiz do workspace.".to_string());
            }
            break;
        }
        anc = p.parent();
    }

    if joined.exists() {
        let canon = joined
            .canonicalize()
            .map_err(|e| format!("Falha ao resolver arquivo destino: {}", e))?;
        if !canon.starts_with(&root_canon) {
            return Err("Caminho escapa do diretório raiz do workspace.".to_string());
        }
        if canon.is_dir() {
            return Err(format!("Destino '{}' é um diretório.", clean_rel));
        }
        return Ok((canon, clean_rel));
    }

    Ok((joined, clean_rel))
}

pub fn write_workspace_file(
    cwd: &str,
    rel_path: &str,
    content: &str,
    checkpoints: Option<&crate::studio_features::CheckpointManager>,
) -> std::result::Result<Value, String> {
    let (target, clean_rel) = safe_resolve_write_target(Path::new(cwd), rel_path)?;

    let checkpoint_id = if target.exists() {
        checkpoints.and_then(|mgr| mgr.capture(&target, "studio_editor").map(|c| c.id))
    } else {
        None
    };

    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Falha ao criar diretório '{}': {}", parent.display(), e))?;
        }
    }

    let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp_name = format!(".{}.tensxtmp.{}.{}", fname, std::process::id(), seq);
    let tmp_path = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("Falha ao criar arquivo temporário: {}", e))?;
        f.write_all(content.as_bytes())
            .map_err(|e| format!("Falha ao gravar arquivo temporário: {}", e))?;
        let _ = f.sync_all();
    }

    if let Err(err) = std::fs::rename(&tmp_path, &target) {
        #[cfg(windows)]
        {
            let _ = std::fs::remove_file(&target);
            if std::fs::rename(&tmp_path, &target).is_ok() {
                return Ok(json!({
                    "path": clean_rel,
                    "bytes": content.len(),
                    "checkpoint_id": checkpoint_id,
                }));
            }
        }
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Falha ao salvar arquivo '{}': {}", clean_rel, err));
    }

    Ok(json!({
        "path": clean_rel,
        "bytes": content.len(),
        "checkpoint_id": checkpoint_id,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceSearchHit {
    pub path: String,
    pub line: usize,
    pub col: usize,
    pub preview: String,
}

pub fn search_workspace_content(
    cwd: &str,
    query: &str,
    max_results: usize,
) -> std::result::Result<Vec<WorkspaceSearchHit>, String> {
    let root = Path::new(cwd.trim());
    if !root.is_dir() {
        return Err(format!("Diretório de workspace inválido: {}", cwd));
    }
    let q_trimmed = query.trim();
    if q_trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let q_lower = q_trimmed.to_lowercase();
    let cap = if max_results == 0 {
        200
    } else {
        max_results.min(2000)
    };

    let walker = ignore::WalkBuilder::new(root)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .follow_links(false)
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                let name = entry.file_name().to_string_lossy();
                if is_skipped_search_dir(&name) {
                    return false;
                }
            }
            true
        })
        .build();

    let mut hits: Vec<WorkspaceSearchHit> = Vec::new();
    for entry_res in walker {
        if hits.len() >= cap.saturating_mul(2) {
            break;
        }
        let Ok(entry) = entry_res else { continue };
        if entry.depth() == 0 {
            continue;
        }
        let Some(ft) = entry.file_type() else { continue };
        if ft.is_symlink() || !ft.is_file() {
            continue;
        }
        let path = entry.path();
        if is_binary_search_ext(path) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.len() == 0 || meta.len() > MAX_SEARCH_FILE_BYTES {
            continue;
        }
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        if bytes.iter().take(4096).any(|&b| b == 0) {
            continue;
        }
        let Ok(rel_raw) = path.strip_prefix(root) else {
            continue;
        };
        let rel_path = rel_raw.to_string_lossy().replace('\\', "/");
        let text = String::from_utf8_lossy(&bytes);

        for (line_idx, line) in text.lines().enumerate() {
            let line_lower = line.to_lowercase();
            if let Some(byte_pos) = line_lower.find(&q_lower) {
                let col = line_lower[..byte_pos].chars().count() + 1;
                let preview: String = line.trim().chars().take(240).collect();
                hits.push(WorkspaceSearchHit {
                    path: rel_path.clone(),
                    line: line_idx + 1,
                    col,
                    preview,
                });
                if hits.len() >= cap.saturating_mul(2) {
                    break;
                }
            }
        }
    }

    hits.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.col.cmp(&b.col))
    });
    hits.truncate(cap);
    Ok(hits)
}

// ============================================================================
// 7. Git Review Changes (Hunk-by-Hunk Diff, Stage, Unstage, Revert)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GitDiffHunk {
    pub hunk_index: usize,
    pub header: String,
    pub old_start: usize,
    pub new_start: usize,
    pub lines: Vec<String>,
    pub raw_patch: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GitReviewFile {
    pub path: String,
    pub status: String,
    pub staged: bool,
    pub additions: usize,
    pub deletions: usize,
    pub hunks: Vec<GitDiffHunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GitReviewSummary {
    pub is_git_repo: bool,
    pub branch: String,
    pub files: Vec<GitReviewFile>,
}

fn parse_hunk_header(header: &str) -> (usize, usize) {
    let inner = header
        .strip_prefix("@@")
        .and_then(|rest| rest.split("@@").next())
        .unwrap_or("");
    let mut old_start = 0usize;
    let mut new_start = 0usize;
    for tok in inner.split_whitespace() {
        if let Some(rest) = tok.strip_prefix('-') {
            if let Some(num) = rest.split(',').next().and_then(|s| s.parse::<usize>().ok()) {
                old_start = num;
            }
        } else if let Some(rest) = tok.strip_prefix('+') {
            if let Some(num) = rest.split(',').next().and_then(|s| s.parse::<usize>().ok()) {
                new_start = num;
            }
        }
    }
    (old_start, new_start)
}

fn clean_diff_path(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"');
    trimmed
        .strip_prefix("a/")
        .or_else(|| trimmed.strip_prefix("b/"))
        .unwrap_or(trimmed)
        .to_string()
}

/// Faz o parsing de um `git diff` unificado em arquivos e hunks individuais,
/// gerando `raw_patch` completo e pronto para `git apply` em cada hunk.
pub fn parse_unified_diff_files(diff_text: &str, staged: bool) -> Vec<GitReviewFile> {
    let mut files: Vec<GitReviewFile> = Vec::new();
    let lines: Vec<&str> = diff_text.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        if !lines[i].starts_with("diff --git ") {
            i += 1;
            continue;
        }
        let block_start = i;
        i += 1;
        while i < lines.len() && !lines[i].starts_with("diff --git ") {
            i += 1;
        }
        let block = &lines[block_start..i];
        if block.is_empty() {
            continue;
        }

        let mut file_headers: Vec<String> = Vec::new();
        let mut cursor = 0usize;
        let mut old_path: Option<String> = None;
        let mut new_path: Option<String> = None;
        let mut inferred_status = "M".to_string();

        while cursor < block.len() && !block[cursor].starts_with("@@ ") {
            let l = block[cursor];
            file_headers.push(l.to_string());
            if l.starts_with("new file mode") {
                inferred_status = "A".to_string();
            } else if l.starts_with("deleted file mode") {
                inferred_status = "D".to_string();
            } else if l.starts_with("rename to ") {
                inferred_status = "R".to_string();
                new_path = Some(l.trim_start_matches("rename to ").trim().to_string());
            } else if let Some(rest) = l.strip_prefix("--- ") {
                let p = rest.trim();
                if p == "/dev/null" {
                    inferred_status = "A".to_string();
                } else {
                    old_path = Some(clean_diff_path(p));
                }
            } else if let Some(rest) = l.strip_prefix("+++ ") {
                let p = rest.trim();
                if p == "/dev/null" {
                    inferred_status = "D".to_string();
                } else {
                    new_path = Some(clean_diff_path(p));
                }
            }
            cursor += 1;
        }

        let path = new_path
            .or(old_path)
            .unwrap_or_else(|| {
                block[0]
                    .strip_prefix("diff --git ")
                    .and_then(|rest| rest.split_whitespace().last())
                    .map(clean_diff_path)
                    .unwrap_or_default()
            });
        if path.is_empty() {
            continue;
        }

        let mut hunks: Vec<GitDiffHunk> = Vec::new();
        let mut additions = 0usize;
        let mut deletions = 0usize;

        while cursor < block.len() {
            if !block[cursor].starts_with("@@ ") {
                cursor += 1;
                continue;
            }
            let hunk_header = block[cursor].to_string();
            let (old_start, new_start) = parse_hunk_header(&hunk_header);
            cursor += 1;

            let mut hunk_lines: Vec<String> = Vec::new();
            while cursor < block.len() && !block[cursor].starts_with("@@ ") {
                let hl = block[cursor];
                if hl.starts_with('+') && !hl.starts_with("+++") {
                    additions += 1;
                } else if hl.starts_with('-') && !hl.starts_with("---") {
                    deletions += 1;
                }
                hunk_lines.push(hl.to_string());
                cursor += 1;
            }

            let mut raw_patch = String::new();
            for fh in &file_headers {
                raw_patch.push_str(fh);
                raw_patch.push('\n');
            }
            raw_patch.push_str(&hunk_header);
            raw_patch.push('\n');
            for hl in &hunk_lines {
                raw_patch.push_str(hl);
                raw_patch.push('\n');
            }

            hunks.push(GitDiffHunk {
                hunk_index: hunks.len(),
                header: hunk_header,
                old_start,
                new_start,
                lines: hunk_lines,
                raw_patch,
            });
        }

        files.push(GitReviewFile {
            path,
            status: inferred_status,
            staged,
            additions,
            deletions,
            hunks,
        });
    }

    files
}

fn validate_git_rel_file(cwd: &Path, file: &str) -> std::result::Result<(PathBuf, String), String> {
    safe_resolve_write_target(cwd, file)
}

pub fn git_workspace_review(cwd: &str) -> std::result::Result<GitReviewSummary, String> {
    let root = Path::new(cwd.trim());
    if !root.is_dir() {
        return Err(format!("Diretório inválido: {}", cwd));
    }

    let is_git = Command::new("git")
        .args(["rev-parse", "--is-inside-work-tree"])
        .current_dir(root)
        .output()
        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "true")
        .unwrap_or(false);

    if !is_git {
        return Ok(GitReviewSummary {
            is_git_repo: false,
            branch: String::new(),
            files: Vec::new(),
        });
    }

    let branch = Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            Command::new("git")
                .args(["symbolic-ref", "--short", "HEAD"])
                .current_dir(root)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        })
        .unwrap_or_default();

    let status_out = Command::new("git")
        .args(["-c", "core.quotepath=false", "status", "--porcelain=v1", "-uall"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("Falha ao executar git status: {}", e))?;
    let status_str = String::from_utf8_lossy(&status_out.stdout);

    let mut staged_status_map: HashMap<String, String> = HashMap::new();
    let mut unstaged_status_map: HashMap<String, String> = HashMap::new();
    let mut untracked_files: Vec<String> = Vec::new();

    for line in status_str.lines() {
        if line.len() < 4 {
            continue;
        }
        let bytes = line.as_bytes();
        let x = bytes[0] as char;
        let y = bytes[1] as char;
        let raw_path = line[3..].trim();
        let path = if let Some((_, rhs)) = raw_path.split_once(" -> ") {
            rhs.trim().trim_matches('"').to_string()
        } else {
            raw_path.trim_matches('"').to_string()
        };
        if x == '?' && y == '?' {
            untracked_files.push(path);
        } else {
            if x != ' ' && x != '?' {
                staged_status_map.insert(path.clone(), x.to_string());
            }
            if y != ' ' && y != '?' {
                unstaged_status_map.insert(path, y.to_string());
            }
        }
    }

    let unstaged_diff = Command::new("git")
        .args(["-c", "core.quotepath=false", "diff", "--no-color", "--no-ext-diff"])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();

    let staged_diff = Command::new("git")
        .args([
            "-c",
            "core.quotepath=false",
            "diff",
            "--cached",
            "--no-color",
            "--no-ext-diff",
        ])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();

    let mut files = Vec::new();
    for mut f in parse_unified_diff_files(&staged_diff, true) {
        if let Some(st) = staged_status_map.get(&f.path) {
            f.status = st.clone();
        }
        files.push(f);
    }
    for mut f in parse_unified_diff_files(&unstaged_diff, false) {
        if let Some(st) = unstaged_status_map.get(&f.path) {
            f.status = st.clone();
        }
        files.push(f);
    }

    // Inclui arquivos untracked (??) com hunk sintético para arquivos texto pequenos
    for rel in untracked_files {
        let full = root.join(&rel);
        let mut hunks = Vec::new();
        let mut additions = 0usize;
        if let Ok(meta) = std::fs::metadata(&full) {
            if meta.is_file() && meta.len() <= MAX_EXPLORER_FILE_BYTES as u64 {
                if let Ok(bytes) = std::fs::read(&full) {
                    if !bytes.iter().take(4096).any(|&b| b == 0) {
                        let text = String::from_utf8_lossy(&bytes);
                        let plus_lines: Vec<String> =
                            text.lines().map(|l| format!("+{}", l)).collect();
                        additions = plus_lines.len();
                        if !plus_lines.is_empty() {
                            let header = format!("@@ -0,0 +1,{} @@", additions);
                            let mut raw_patch = format!(
                                "diff --git a/{0} b/{0}\nnew file mode 100644\n--- /dev/null\n+++ b/{0}\n{1}\n",
                                rel, header
                            );
                            for pl in &plus_lines {
                                raw_patch.push_str(pl);
                                raw_patch.push('\n');
                            }
                            hunks.push(GitDiffHunk {
                                hunk_index: 0,
                                header,
                                old_start: 0,
                                new_start: 1,
                                lines: plus_lines,
                                raw_patch,
                            });
                        }
                    }
                }
            }
        }
        files.push(GitReviewFile {
            path: rel,
            status: "??".to_string(),
            staged: false,
            additions,
            deletions: 0,
            hunks,
        });
    }

    files.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.staged.cmp(&b.staged)));

    Ok(GitReviewSummary {
        is_git_repo: true,
        branch,
        files,
    })
}

pub fn git_apply_hunk(
    cwd: &str,
    file: &str,
    hunk_index: usize,
    action: &str,
) -> std::result::Result<String, String> {
    let root = Path::new(cwd.trim());
    let (target_path, clean_rel) = validate_git_rel_file(root, file)?;
    let act = action.trim().to_ascii_lowercase();
    if !matches!(act.as_str(), "stage" | "unstage" | "revert") {
        return Err(format!(
            "Ação '{}' inválida: use 'stage', 'unstage' ou 'revert'.",
            action
        ));
    }

    let review = git_workspace_review(cwd)?;
    if !review.is_git_repo {
        return Err("Diretório não é um repositório Git.".to_string());
    }

    let want_staged = act == "unstage";
    let review_file = review
        .files
        .into_iter()
        .find(|f| f.path == clean_rel && f.staged == want_staged)
        .ok_or_else(|| {
            format!(
                "Nenhuma alteração {} encontrada para '{}'.",
                if want_staged { "staged" } else { "unstaged" },
                clean_rel
            )
        })?;

    // Caso especial para arquivo untracked (??)
    if review_file.status == "??" {
        if act == "stage" {
            let out = Command::new("git")
                .args(["add", "--", &clean_rel])
                .current_dir(root)
                .output()
                .map_err(|e| format!("Falha ao executar git add: {}", e))?;
            if !out.status.success() {
                return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
            }
            return Ok(format!("Arquivo untracked '{}' adicionado ao stage.", clean_rel));
        } else if act == "revert" {
            if target_path.is_file() {
                std::fs::remove_file(&target_path)
                    .map_err(|e| format!("Falha ao remover arquivo '{}': {}", clean_rel, e))?;
            }
            return Ok(format!("Arquivo untracked '{}' removido.", clean_rel));
        }
    }

    let hunk = review_file
        .hunks
        .into_iter()
        .find(|h| h.hunk_index == hunk_index)
        .ok_or_else(|| {
            format!(
                "Hunk #{} não encontrado para '{}'.",
                hunk_index, clean_rel
            )
        })?;

    let args: Vec<&str> = match act.as_str() {
        "stage" => vec!["apply", "--cached", "--whitespace=nowarn", "-"],
        "unstage" => vec!["apply", "--cached", "-R", "--whitespace=nowarn", "-"],
        "revert" => vec!["apply", "-R", "--whitespace=nowarn", "-"],
        _ => unreachable!(),
    };

    let mut child = Command::new("git")
        .args(&args)
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Falha ao iniciar git apply: {}", e))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(hunk.raw_patch.as_bytes())
            .map_err(|e| format!("Falha ao enviar patch ao git apply: {}", e))?;
    }

    let out = child
        .wait_with_output()
        .map_err(|e| format!("Falha ao aguardar git apply: {}", e))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("git apply falhou com código {:?}.", out.status.code())
        } else {
            stderr
        });
    }

    Ok(format!(
        "Hunk #{} ({}) aplicado com sucesso em '{}'.",
        hunk_index, act, clean_rel
    ))
}

pub fn git_revert_file(cwd: &str, file: &str) -> std::result::Result<String, String> {
    let root = Path::new(cwd.trim());
    let (target_path, clean_rel) = validate_git_rel_file(root, file)?;

    let st_out = Command::new("git")
        .args([
            "-c",
            "core.quotepath=false",
            "status",
            "--porcelain=v1",
            "--",
            &clean_rel,
        ])
        .current_dir(root)
        .output()
        .map_err(|e| format!("Falha ao consultar git status: {}", e))?;
    let st_line = String::from_utf8_lossy(&st_out.stdout).to_string();

    if st_line.starts_with("?? ") {
        if target_path.is_file() {
            std::fs::remove_file(&target_path)
                .map_err(|e| format!("Falha ao remover arquivo untracked '{}': {}", clean_rel, e))?;
        }
        return Ok(format!("Arquivo untracked '{}' removido.", clean_rel));
    }

    if st_line.starts_with("A ") || st_line.starts_with("AM") {
        let _ = Command::new("git")
            .args(["reset", "HEAD", "--", &clean_rel])
            .current_dir(root)
            .output();
        if target_path.is_file() {
            std::fs::remove_file(&target_path)
                .map_err(|e| format!("Falha ao remover arquivo adicionado '{}': {}", clean_rel, e))?;
        }
        return Ok(format!("Arquivo adicionado '{}' revertido.", clean_rel));
    }

    let out = Command::new("git")
        .args(["checkout", "--", &clean_rel])
        .current_dir(root)
        .output()
        .map_err(|e| format!("Falha ao executar git checkout: {}", e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("Falha ao reverter '{}'.", clean_rel)
        } else {
            stderr
        });
    }

    Ok(format!("Alterações em '{}' revertidas.", clean_rel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bg_task_manager_runs_and_captures_output() {
        let mgr = BackgroundTaskManager::new();
        let tmp = std::env::temp_dir();
        let started = mgr.start_task("echo TENSX_BG_OK", &tmp).expect("start");
        let id = started["id"].as_str().unwrap().to_string();
        // O PowerShell pode levar vários segundos para iniciar em runners Windows.
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            let logs = mgr.get_logs(&id, 0).unwrap();
            if logs["status"] == "exited" {
                assert_eq!(logs["exit_code"], 0);
                let joined: String = logs["lines"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|l| l["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                // A leitura de stdout ocorre em uma thread independente.
                if joined.contains("TENSX_BG_OK") {
                    return;
                }
            }
        }
        let logs = mgr.get_logs(&id, 0);
        mgr.kill_task(&id);
        panic!("bg task did not finish or capture output in time: {:?}", logs);
    }

    #[test]
    fn test_explorer_blocks_parent_traversal_and_reads_file() {
        let dir = std::env::temp_dir().join(format!("tensx_exp_test_{}", now_ms()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hello.rs"), "fn main() {}\n").unwrap();

        let tree = list_directory_tree(&dir, None).unwrap();
        assert_eq!(tree["entries"].as_array().unwrap().len(), 1);
        let file = read_explorer_file(&dir, "hello.rs", 0).unwrap();
        assert_eq!(file["language"], "rust");
        assert!(file["content"].as_str().unwrap().contains("fn main"));
        assert!(read_explorer_file(&dir, "../etc/passwd", 0).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_workspaces_crud() {
        let p = std::env::temp_dir().join(format!("tensx_ws_test_{}.json", now_ms()));
        let _ = std::fs::remove_file(&p);
        let list = upsert_workspace_at(
            &p,
            WorkspaceProfile {
                id: "meu-app".into(),
                name: "Meu App".into(),
                cwd: "/tmp".into(),
                model: None,
                approval_mode: "workspace".into(),
                description: "Projeto teste".into(),
                created_at: 0,
            },
        )
        .unwrap();
        assert_eq!(list.len(), 1);
        let after = delete_workspace_at(&p, "meu-app").unwrap();
        assert!(after.is_empty());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_search_workspace_files_respects_gitignore_and_skips_heavy_dirs() {
        let dir = std::env::temp_dir().join(format!("tensx_search_test_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(dir.join("target/debug")).unwrap();
        std::fs::create_dir_all(dir.join(".venv-cuda/lib")).unwrap();
        std::fs::create_dir_all(dir.join("ignored_dir")).unwrap();

        std::fs::write(dir.join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir.join("src/debug.log"), "secret\n").unwrap();
        std::fs::write(dir.join("ignored_dir/main.rs"), "ignored\n").unwrap();
        std::fs::write(dir.join("node_modules/pkg/main.js"), "ignored\n").unwrap();
        std::fs::write(dir.join("target/debug/main.rs"), "ignored\n").unwrap();
        std::fs::write(dir.join(".venv-cuda/lib/main.py"), "ignored\n").unwrap();

        let results = search_workspace_files(&dir, "main", 20);
        let paths: Vec<&str> = results.iter().filter_map(|v| v["path"].as_str()).collect();
        assert_eq!(paths, vec!["src/main.rs"]);

        let logs = search_workspace_files(&dir, "debug.log", 20);
        assert!(logs.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_write_workspace_file_checkpoint_and_traversal_guard() {
        let dir = std::env::temp_dir().join(format!(
            "tensx_write_test_{}_{}",
            now_ms(),
            WRITE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let cwd = dir.to_string_lossy().to_string();
        let chk_store = dir.join("checkpoints.json");
        let chk_mgr = crate::studio_features::CheckpointManager::with_path(chk_store);

        // Bloqueia traversal e caminho absoluto
        assert!(write_workspace_file(&cwd, "../escape.txt", "bad", Some(&chk_mgr)).is_err());
        assert!(write_workspace_file(&cwd, "/tmp/escape.txt", "bad", Some(&chk_mgr)).is_err());

        // Criação de novo arquivo (sem checkpoint prévio)
        let created =
            write_workspace_file(&cwd, "src/app.rs", "fn v1() {}\n", Some(&chk_mgr)).unwrap();
        assert_eq!(created["path"], json!("src/app.rs"));
        assert!(created["checkpoint_id"].is_null());

        // Sobrescrita de arquivo existente cria checkpoint automaticamente
        let updated =
            write_workspace_file(&cwd, "src/app.rs", "fn v2() {}\n", Some(&chk_mgr)).unwrap();
        let chk_id = updated["checkpoint_id"].as_str().expect("checkpoint_id");
        assert!(chk_id.starts_with("chk_"));
        assert_eq!(
            std::fs::read_to_string(dir.join("src/app.rs")).unwrap(),
            "fn v2() {}\n"
        );

        // Restaura checkpoint para confirmar conteúdo original
        chk_mgr.restore(chk_id).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("src/app.rs")).unwrap(),
            "fn v1() {}\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_search_workspace_content_grep() {
        let dir = std::env::temp_dir().join(format!(
            "tensx_grep_test_{}_{}",
            now_ms(),
            WRITE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn hello_world() {\n    println!(\"TensX Studio\");\n}\n",
        )
        .unwrap();
        std::fs::write(dir.join("target/ignored.rs"), "TensX Studio ignored\n").unwrap();
        std::fs::write(dir.join("src/bin.dat"), [0u8, b'W', b'M', b'a', b'p']).unwrap();

        let cwd = dir.to_string_lossy().to_string();
        let hits = search_workspace_content(&cwd, "tensx studio", 50).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "src/lib.rs");
        assert_eq!(hits[0].line, 2);
        assert!(hits[0].preview.contains("TensX Studio"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_unified_diff_hunks_and_git_review() {
        let sample = "\
diff --git a/src/demo.rs b/src/demo.rs
index 1111111..2222222 100644
--- a/src/demo.rs
+++ b/src/demo.rs
@@ -1,3 +1,4 @@ fn main() {
 fn main() {
-    let a = 1;
+    let a = 2;
+    let b = 3;
 }
@@ -20,2 +21,2 @@ fn end() {
-    old();
+    new();
 }
";
        let files = parse_unified_diff_files(sample, false);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "src/demo.rs");
        assert_eq!(files[0].status, "M");
        assert_eq!(files[0].additions, 3);
        assert_eq!(files[0].deletions, 2);
        assert_eq!(files[0].hunks.len(), 2);
        assert_eq!(files[0].hunks[0].old_start, 1);
        assert_eq!(files[0].hunks[0].new_start, 1);
        assert_eq!(files[0].hunks[1].old_start, 20);
        assert_eq!(files[0].hunks[1].new_start, 21);
        assert!(files[0].hunks[1].raw_patch.starts_with("diff --git a/src/demo.rs b/src/demo.rs\n"));
        assert!(files[0].hunks[1].raw_patch.contains("@@ -20,2 +21,2 @@"));
        assert!(!files[0].hunks[1].raw_patch.contains("let a = 2;"));

        // Teste integrado com git real (se disponível)
        let dir = std::env::temp_dir().join(format!(
            "tensx_git_hunk_test_{}_{}",
            now_ms(),
            WRITE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cwd = dir.to_string_lossy().to_string();

        let non_git = git_workspace_review(&cwd).unwrap();
        assert!(!non_git.is_git_repo);

        if Command::new("git")
            .args(["init"])
            .current_dir(&dir)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            let _ = Command::new("git")
                .args(["config", "core.autocrlf", "false"])
                .current_dir(&dir)
                .output();
            let _ = Command::new("git")
                .args(["config", "user.email", "test@tensx.local"])
                .current_dir(&dir)
                .output();
            let _ = Command::new("git")
                .args(["config", "user.name", "TensX Test"])
                .current_dir(&dir)
                .output();

            std::fs::write(dir.join("notes.txt"), "l1\nl2\nl3\n").unwrap();
            let _ = Command::new("git").args(["add", "notes.txt"]).current_dir(&dir).output();
            let _ = Command::new("git")
                .args(["-c", "commit.gpgsign=false", "commit", "-m", "init"])
                .current_dir(&dir)
                .output();

            std::fs::write(dir.join("notes.txt"), "l1\nl2_mod\nl3\n").unwrap();
            let rev = git_workspace_review(&cwd).unwrap();
            assert!(rev.is_git_repo);
            assert_eq!(rev.files.len(), 1);
            assert!(!rev.files[0].staged);
            assert_eq!(rev.files[0].hunks.len(), 1);

            // Stage hunk #0
            git_apply_hunk(&cwd, "notes.txt", 0, "stage").unwrap();
            let rev_staged = git_workspace_review(&cwd).unwrap();
            assert!(rev_staged.files.iter().any(|f| f.path == "notes.txt" && f.staged));

            // Unstage hunk #0
            git_apply_hunk(&cwd, "notes.txt", 0, "unstage").unwrap();
            let rev_unstaged = git_workspace_review(&cwd).unwrap();
            assert!(rev_unstaged.files.iter().any(|f| f.path == "notes.txt" && !f.staged));

            // Revert hunk #0
            git_apply_hunk(&cwd, "notes.txt", 0, "revert").unwrap();
            assert_eq!(
                std::fs::read_to_string(dir.join("notes.txt"))
                    .unwrap()
                    .replace("\r\n", "\n"),
                "l1\nl2\nl3\n"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pty_manager_create_write_resize_and_kill() {
        let mgr = PtyManager::new();
        let cwd = std::env::temp_dir().to_string_lossy().to_string();
        let info = mgr.create_session(&cwd, 80, 24).expect("create PTY session");
        assert!(info.id.starts_with("pty_"));
        assert_eq!(info.cols, 80);
        assert_eq!(info.rows, 24);
        assert!(mgr.list_sessions().iter().any(|s| s.id == info.id));

        mgr.resize(&info.id, 100, 30).expect("resize PTY");
        let (mut captured, mut rx) = mgr
            .get_scrollback_and_subscribe(&info.id)
            .expect("subscribe PTY");

        mgr.write_input(&info.id, b"echo TENSX_PTY_OK\r\n")
            .expect("write to PTY");

        let mut saw_marker = captured.contains("TENSX_PTY_OK");
        for _ in 0..150 {
            if saw_marker {
                break;
            }
            while let Ok(chunk) = rx.try_recv() {
                captured.push_str(&chunk);
                if captured.contains("TENSX_PTY_OK") {
                    saw_marker = true;
                }
            }
            if !saw_marker {
                std::thread::sleep(Duration::from_millis(30));
            }
        }
        assert!(saw_marker, "expected PTY output to contain TENSX_PTY_OK, got: {}", captured);

        assert!(mgr.kill_session(&info.id).unwrap());
        assert!(!mgr.list_sessions().iter().any(|s| s.id == info.id));
    }

    #[test]
    fn test_browse_directories_and_mkdir() {
        let tmp = std::env::temp_dir().join(format!("tensx_fs_browse_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let proj = tmp.join("meu-projeto");
        std::fs::create_dir_all(proj.join(".git")).unwrap();
        std::fs::create_dir_all(proj.join(".tensx").join("skills")).unwrap();
        std::fs::create_dir_all(tmp.join(".oculta")).unwrap();
        std::fs::write(tmp.join("arquivo.txt"), "ignorar").unwrap();

        let resp = browse_directories(
            Some(&tmp.to_string_lossy()),
            None,
            false,
        )
        .expect("browse");
        assert_eq!(resp.directories.len(), 1);
        assert_eq!(resp.directories[0].name, "meu-projeto");
        assert!(resp.directories[0].is_git);
        assert!(resp.directories[0].has_skills);

        let hidden_resp = browse_directories(
            Some(&tmp.to_string_lossy()),
            Some("ocul"),
            true,
        )
        .expect("browse hidden");
        assert_eq!(hidden_resp.directories.len(), 1);
        assert_eq!(hidden_resp.directories[0].name, ".oculta");

        let created = create_directory_at(&tmp.to_string_lossy(), "nova_pasta").expect("mkdir");
        assert!(created.is_dir());
        assert!(create_directory_at(&tmp.to_string_lossy(), "../ruim").is_err());
        assert!(create_directory_at(&tmp.to_string_lossy(), "a/b").is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

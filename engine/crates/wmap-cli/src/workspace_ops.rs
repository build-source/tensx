//! Operações de Workspace para o WMap Studio:
//! 1. Gerenciador de Tarefas em Segundo Plano + Terminal Interativo (`BackgroundTaskManager`)
//! 2. Explorador de Arquivos & Visualizador de Código seguro
//! 3. Perfis de Workspace (`~/.config/wmap/workspaces.json`)
//! 4. Orquestrador Multi-Agente Visual (`SwarmManager`: Planejador → Implementador → Revisor → QA)

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::agent_runtime::{AgentRunManager, StartAgentRunReq};
use crate::browser_ctrl::BrowserController;
use crate::storage::StudioDb;

const MAX_LOG_LINES: usize = 600;
const MAX_STORED_TASKS: usize = 25;
const MAX_EXPLORER_FILE_BYTES: usize = 128 * 1024;

static TASK_SEQ: AtomicU64 = AtomicU64::new(1);
static SWARM_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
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
                return PathBuf::from(appdata).join("wmap").join("workspaces.json");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("wmap").join("workspaces.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".config").join("wmap").join("workspaces.json");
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
}

struct SwarmStateInner {
    swarm_id: String,
    goal: String,
    status: String, // "running" | "done" | "error" | "stopped"
    created_at: i64,
    agents: Vec<SwarmAgentCard>,
    board_messages: Vec<Value>,
}

struct SwarmHandle {
    inner: Arc<Mutex<SwarmStateInner>>,
    cancelled: Arc<AtomicBool>,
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
                }
            })
            .collect();

        let swarm_id = format!("swarm_{}_{}", now_ms(), SWARM_SEQ.fetch_add(1, Ordering::Relaxed));
        let inner = Arc::new(Mutex::new(SwarmStateInner {
            swarm_id: swarm_id.clone(),
            goal: req.goal.clone(),
            status: "running".to_string(),
            created_at: now_ms(),
            agents: cards,
            board_messages: vec![json!({
                "from": "Coordenador",
                "text": format!("Objetivo da equipe: {}", req.goal),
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
            let mut shared_context = String::new();
            let approval_mode = req.approval_mode.clone().unwrap_or_else(|| "workspace".into());

            for idx in 0..roles.len() {
                if run_cancel.load(Ordering::Relaxed) {
                    let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                    g.status = "stopped".to_string();
                    for a in &mut g.agents[idx..] {
                        a.status = "stopped".to_string();
                    }
                    return;
                }
                let role_id = roles[idx].clone();
                let (title, _) = role_meta(&role_id);
                let agent_prompt = build_swarm_role_prompt(&role_id, &req.goal, &shared_context);
                let role_approval = if role_id == "planner" || role_id == "reviewer" {
                    "ask".to_string()
                } else {
                    approval_mode.clone()
                };
                let start_req = StartAgentRunReq {
                    prompt: agent_prompt,
                    model: req.model.clone(),
                    approval_mode: Some(role_approval),
                    cwd: req.cwd.clone(),
                    enable_browser: req.enable_browser && role_id == "qa",
                    enable_mcp: req.enable_mcp,
                    enable_thinking: false,
                    max_steps: Some(12),
                    session_id: Some(format!("{}_{}", swarm_id, role_id)),
                    history: Vec::new(),
                };
                let rid = agent_mgr.start_run(
                    base_url.clone(),
                    api_key.clone(),
                    Some(Arc::clone(&shared_browser)),
                    start_req,
                    db.clone(),
                );
                {
                    let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                    g.agents[idx].status = "running".to_string();
                    g.agents[idx].run_id = Some(rid.clone());
                    g.board_messages.push(json!({
                        "from": title,
                        "text": "Iniciou execução da etapa...",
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
                    let pending = poll.get("pending_approval").cloned().filter(|v| !v.is_null());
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

                let excerpt: String = acc_text.chars().take(1800).collect();
                shared_context.push_str(&format!("\n### Saída do agente [{}]:\n{}\n", title, excerpt));
                {
                    let mut g = run_inner.lock().unwrap_or_else(|e| e.into_inner());
                    g.agents[idx].status = final_status.clone();
                    g.agents[idx].pending_approval = None;
                    g.board_messages.push(json!({
                        "from": title,
                        "text": format!("Concluiu ({}): {}", final_status, acc_text.chars().take(240).collect::<String>()),
                        "ts": now_ms(),
                    }));
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bg_task_manager_runs_and_captures_output() {
        let mgr = BackgroundTaskManager::new();
        let tmp = std::env::temp_dir();
        let started = mgr.start_task("echo WMAP_BG_OK", &tmp).expect("start");
        let id = started["id"].as_str().unwrap().to_string();
        for _ in 0..200 {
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
                assert!(joined.contains("WMAP_BG_OK"));
                return;
            }
        }
        panic!("bg task did not finish in time");
    }

    #[test]
    fn test_explorer_blocks_parent_traversal_and_reads_file() {
        let dir = std::env::temp_dir().join(format!("wmap_exp_test_{}", now_ms()));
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
        let p = std::env::temp_dir().join(format!("wmap_ws_test_{}.json", now_ms()));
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
}

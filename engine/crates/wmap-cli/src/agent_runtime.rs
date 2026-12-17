//! Runtime assíncrono do Modo Agente e Gerenciador Visual de servidores MCP
//! (`~/.config/wmap/mcp.json`) para o servidor HTTP do WMap Studio (`server.rs`).

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{oneshot, Notify};

use crate::agent_tools::{
    builtin_tool_schemas, classify_tool_risk, execute_tool, needs_approval, preview_action,
    ApprovalMode, ToolExecResult, ToolRisk,
};
use crate::browser_ctrl::BrowserController;
use crate::mcp_client::{default_mcp_config_path, McpRegistry};
use crate::storage::StudioDb;

const MAX_STORED_RUNS: usize = 20;
const FINISHED_RUN_TTL: Duration = Duration::from_secs(30 * 60);
const APPROVAL_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const DEFAULT_MAX_STEPS: usize = 20;
const MIN_MAX_STEPS: usize = 1;
const MAX_MAX_STEPS: usize = 50;

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn default_true() -> bool {
    true
}

// ============================================================================
// Parte 1: Gerenciador Visual de MCPs (~/.config/wmap/mcp.json) & Live Tester
// ============================================================================

/// Entrada de servidor MCP gerenciada no arquivo `mcp.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerEntry {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub disabled: bool,
}

/// Template curado de servidor MCP instalável em 1 clique no WMap Studio.
#[derive(Debug, Clone, Serialize)]
pub struct McpTemplate {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub category: &'static str,
    pub command: &'static str,
    pub args: &'static [&'static str],
    pub env_hints: &'static [&'static str],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredMcpServer {
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "is_false")]
    disabled: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct StoredMcpConfig {
    #[serde(rename = "mcpServers", default)]
    mcp_servers: BTreeMap<String, StoredMcpServer>,
}

/// Retorna 8 templates curados de servidores MCP reais prontos para uso com 1 clique.
pub fn mcp_templates() -> Vec<McpTemplate> {
    vec![
        McpTemplate {
            id: "filesystem",
            name: "Filesystem",
            description: "Leitura, escrita, busca e manipulação segura de arquivos e diretórios locais.",
            category: "Arquivos",
            command: "npx",
            args: &["-y", "@modelcontextprotocol/server-filesystem", "."],
            env_hints: &[],
        },
        McpTemplate {
            id: "github",
            name: "GitHub",
            description: "Gerencie repositórios, issues, pull requests, branches e buscas de código no GitHub.",
            category: "Desenvolvimento",
            command: "npx",
            args: &["-y", "@modelcontextprotocol/server-github"],
            env_hints: &["GITHUB_PERSONAL_ACCESS_TOKEN"],
        },
        McpTemplate {
            id: "playwright",
            name: "Playwright",
            description: "Automação avançada de navegador via Playwright com acessibilidade, cliques e screenshots.",
            category: "Navegador",
            command: "npx",
            args: &["-y", "@playwright/mcp@latest"],
            env_hints: &[],
        },
        McpTemplate {
            id: "fetch",
            name: "Fetch (Web)",
            description: "Busca páginas web e converte conteúdo HTML em Markdown limpo para leitura pelo modelo.",
            category: "Web",
            command: "uvx",
            args: &["mcp-server-fetch"],
            env_hints: &[],
        },
        McpTemplate {
            id: "memory",
            name: "Memory (Knowledge Graph)",
            description: "Memória persistente em grafo de conhecimento para lembrar entidades e fatos entre sessões.",
            category: "Memória",
            command: "npx",
            args: &["-y", "@modelcontextprotocol/server-memory"],
            env_hints: &[],
        },
        McpTemplate {
            id: "sqlite",
            name: "SQLite",
            description: "Consultas SQL, inspeção de tabelas e análise de dados em bancos SQLite locais.",
            category: "Banco de Dados",
            command: "uvx",
            args: &["mcp-server-sqlite", "--db-path", "./data.db"],
            env_hints: &[],
        },
        McpTemplate {
            id: "postgres",
            name: "PostgreSQL",
            description: "Inspeção de esquemas e consultas somente-leitura em bancos de dados PostgreSQL.",
            category: "Banco de Dados",
            command: "npx",
            args: &[
                "-y",
                "@modelcontextprotocol/server-postgres",
                "postgresql://localhost/mydb",
            ],
            env_hints: &[],
        },
        McpTemplate {
            id: "sequential-thinking",
            name: "Sequential Thinking",
            description: "Ferramenta estruturada de raciocínio passo a passo para problemas complexos de planejamento.",
            category: "Raciocínio",
            command: "npx",
            args: &["-y", "@modelcontextprotocol/server-sequential-thinking"],
            env_hints: &[],
        },
        McpTemplate {
            id: "context7",
            name: "Context7 Docs",
            description: "Consulta documentação atualizada e exemplos de código de bibliotecas e frameworks ao vivo.",
            category: "Documentação",
            command: "npx",
            args: &["-y", "@upstash/context7-mcp"],
            env_hints: &[],
        },
        McpTemplate {
            id: "git",
            name: "Git",
            description: "Inspeção de commits, diffs, branches, status e histórico em repositórios Git locais.",
            category: "Desenvolvimento",
            command: "uvx",
            args: &["mcp-server-git", "--repository", "."],
            env_hints: &[],
        },
        McpTemplate {
            id: "brave-search",
            name: "Brave Search",
            description: "Busca na web e pesquisa local em tempo real via API oficial do Brave Search.",
            category: "Web",
            command: "npx",
            args: &["-y", "@modelcontextprotocol/server-brave-search"],
            env_hints: &["BRAVE_API_KEY"],
        },
        McpTemplate {
            id: "time",
            name: "Time & Fuso Horário",
            description: "Hora exata atual e conversão de fusos horários IANA em qualquer lugar do mundo.",
            category: "Utilitários",
            command: "uvx",
            args: &["mcp-server-time"],
            env_hints: &[],
        },
    ]
}

fn validate_server_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        bail!(
            "Nome de servidor MCP inválido '{}': deve ter entre 1 e 64 caracteres.",
            name
        );
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        bail!(
            "Nome de servidor MCP inválido '{}': use apenas letras ASCII, dígitos, '_' ou '-'.",
            trimmed
        );
    }
    Ok(trimmed.to_string())
}

fn validate_command(command: &str) -> Result<String> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        bail!("O campo 'command' do servidor MCP não pode estar vazio.");
    }
    Ok(trimmed.to_string())
}

fn map_to_entries(servers: &BTreeMap<String, StoredMcpServer>) -> Vec<McpServerEntry> {
    servers
        .iter()
        .map(|(name, cfg)| McpServerEntry {
            name: name.clone(),
            command: cfg.command.clone(),
            args: cfg.args.clone(),
            env: cfg.env.clone(),
            disabled: cfg.disabled,
        })
        .collect()
}

fn read_mcp_config_at(path: &Path) -> Result<StoredMcpConfig> {
    if !path.exists() {
        return Ok(StoredMcpConfig::default());
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Falha ao ler configuração MCP em {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(StoredMcpConfig::default());
    }
    let cfg: StoredMcpConfig = serde_json::from_str(&raw)
        .with_context(|| format!("JSON inválido na configuração MCP em {}", path.display()))?;
    Ok(cfg)
}

fn write_mcp_config_atomic(path: &Path, cfg: &StoredMcpConfig) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Falha ao criar diretório de configuração MCP: {}",
                    parent.display()
                )
            })?;
        }
    }

    let mut json_str = serde_json::to_string_pretty(cfg)
        .context("Falha ao serializar configuração MCP em JSON")?;
    json_str.push('\n');

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mcp.json");
    let tmp_name = format!(".{}.tmp.{}.{}.{}", file_name, std::process::id(), now_ms(), seq);
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    std::fs::write(&tmp_path, json_str.as_bytes()).with_context(|| {
        format!(
            "Falha ao gravar arquivo temporário MCP em {}",
            tmp_path.display()
        )
    })?;

    if let Err(rename_err) = std::fs::rename(&tmp_path, path) {
        // Fallback seguro no Windows onde rename sobre arquivo existente pode falhar.
        #[cfg(windows)]
        {
            if path.exists() {
                let _ = std::fs::remove_file(path);
                if std::fs::rename(&tmp_path, path).is_ok() {
                    return Ok(());
                }
            }
        }
        let _ = std::fs::remove_file(&tmp_path);
        return Err(rename_err).with_context(|| {
            format!(
                "Falha ao substituir atomicamente configuração MCP em {}",
                path.display()
            )
        });
    }

    Ok(())
}

fn list_mcp_servers_at(path: &Path) -> Result<Vec<McpServerEntry>> {
    let cfg = read_mcp_config_at(path)?;
    Ok(map_to_entries(&cfg.mcp_servers))
}

fn upsert_mcp_server_at(path: &Path, entry: McpServerEntry) -> Result<Vec<McpServerEntry>> {
    let name = validate_server_name(&entry.name)?;
    let command = validate_command(&entry.command)?;

    let mut cfg = read_mcp_config_at(path)?;
    cfg.mcp_servers.insert(
        name,
        StoredMcpServer {
            command,
            args: entry.args,
            env: entry.env,
            disabled: entry.disabled,
        },
    );
    write_mcp_config_atomic(path, &cfg)?;
    Ok(map_to_entries(&cfg.mcp_servers))
}

fn delete_mcp_server_at(path: &Path, name: &str) -> Result<Vec<McpServerEntry>> {
    let target = name.trim();
    if target.is_empty() {
        bail!("Nome do servidor MCP a remover não pode estar vazio.");
    }
    let mut cfg = read_mcp_config_at(path)?;
    if cfg.mcp_servers.remove(target).is_some() {
        write_mcp_config_atomic(path, &cfg)?;
    }
    Ok(map_to_entries(&cfg.mcp_servers))
}

fn set_mcp_server_disabled_at(
    path: &Path,
    name: &str,
    disabled: bool,
) -> Result<Vec<McpServerEntry>> {
    let target = name.trim();
    let mut cfg = read_mcp_config_at(path)?;
    let srv = cfg
        .mcp_servers
        .get_mut(target)
        .ok_or_else(|| anyhow!("Servidor MCP '{}' não encontrado.", target))?;
    srv.disabled = disabled;
    write_mcp_config_atomic(path, &cfg)?;
    Ok(map_to_entries(&cfg.mcp_servers))
}

fn parse_import_mcp_entries(raw_json: &str) -> Result<Vec<(String, StoredMcpServer)>> {
    let root: Value = serde_json::from_str(raw_json)
        .context("JSON inválido ao importar configuração MCP")?;
    let root_obj = root
        .as_object()
        .ok_or_else(|| anyhow!("O JSON de importação MCP deve ser um objeto JSON."))?;

    let map_obj = if let Some(inner) = root_obj.get("mcpServers") {
        inner
            .as_object()
            .ok_or_else(|| anyhow!("O campo 'mcpServers' deve ser um objeto JSON."))?
    } else {
        root_obj
    };

    if map_obj.is_empty() {
        bail!("Nenhum servidor MCP encontrado no JSON informado.");
    }

    let mut parsed = Vec::with_capacity(map_obj.len());
    for (raw_name, raw_cfg) in map_obj {
        let name = validate_server_name(raw_name)?;
        let mut stored: StoredMcpServer = serde_json::from_value(raw_cfg.clone()).with_context(
            || {
                format!(
                    "Configuração inválida para o servidor MCP '{}' (esperado objeto com campo 'command').",
                    name
                )
            },
        )?;
        stored.command = validate_command(&stored.command)?;
        parsed.push((name, stored));
    }

    Ok(parsed)
}

fn import_mcp_json_at(path: &Path, raw_json: &str) -> Result<Vec<McpServerEntry>> {
    let entries = parse_import_mcp_entries(raw_json)?;
    let mut cfg = read_mcp_config_at(path)?;
    for (name, stored) in entries {
        cfg.mcp_servers.insert(name, stored);
    }
    write_mcp_config_atomic(path, &cfg)?;
    Ok(map_to_entries(&cfg.mcp_servers))
}

/// Lista todos os servidores MCP configurados em `default_mcp_config_path()`.
/// Se o arquivo não existir, retorna lista vazia sem erro.
pub fn list_mcp_servers() -> Result<(PathBuf, Vec<McpServerEntry>)> {
    let path = default_mcp_config_path();
    let entries = list_mcp_servers_at(&path)?;
    Ok((path, entries))
}

/// Adiciona ou atualiza um servidor MCP em `default_mcp_config_path()` de forma atômica.
pub fn upsert_mcp_server(entry: McpServerEntry) -> Result<Vec<McpServerEntry>> {
    let path = default_mcp_config_path();
    upsert_mcp_server_at(&path, entry)
}

/// Remove um servidor MCP pelo nome em `default_mcp_config_path()`.
pub fn delete_mcp_server(name: &str) -> Result<Vec<McpServerEntry>> {
    let path = default_mcp_config_path();
    delete_mcp_server_at(&path, name)
}

/// Alterna o estado `disabled` de um servidor MCP existente.
pub fn set_mcp_server_disabled(name: &str, disabled: bool) -> Result<Vec<McpServerEntry>> {
    let path = default_mcp_config_path();
    set_mcp_server_disabled_at(&path, name, disabled)
}

/// Importa e mescla servidores MCP a partir de JSON bruto (aceita `{"mcpServers": {...}}` ou mapa direto).
pub fn import_mcp_json(raw_json: &str) -> Result<Vec<McpServerEntry>> {
    let path = default_mcp_config_path();
    import_mcp_json_at(&path, raw_json)
}

/// Testa conexão real com um servidor MCP iniciando-o temporariamente via stdio,
/// descobrindo suas ferramentas, medindo latência e encerrando o processo limpo.
pub fn test_mcp_server(entry: &McpServerEntry) -> Value {
    let name = match validate_server_name(&entry.name) {
        Ok(n) => n,
        Err(err) => {
            return json!({
                "ok": false,
                "server": entry.name,
                "tools_count": 0,
                "tools": [],
                "latency_ms": 0,
                "error": err.to_string(),
            });
        }
    };
    let command = match validate_command(&entry.command) {
        Ok(c) => c,
        Err(err) => {
            return json!({
                "ok": false,
                "server": name,
                "tools_count": 0,
                "tools": [],
                "latency_ms": 0,
                "error": err.to_string(),
            });
        }
    };

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "wmap-mcp-test-{}-{}-{}.json",
        std::process::id(),
        now_ms(),
        seq
    ));

    let test_cfg = json!({
        "mcpServers": {
            &name: {
                "command": command,
                "args": entry.args,
                "env": entry.env,
                "disabled": false,
            }
        }
    });

    if let Err(err) = std::fs::write(&tmp_path, test_cfg.to_string()) {
        return json!({
            "ok": false,
            "server": name,
            "tools_count": 0,
            "tools": [],
            "latency_ms": 0,
            "error": format!("Falha ao criar arquivo temporário de teste MCP: {}", err),
        });
    }

    let started = Instant::now();
    let mut reg = McpRegistry::load_from_path(&tmp_path);
    let latency_ms = started.elapsed().as_millis() as u64;

    let connected = !reg.server_names().is_empty();
    let name_prefix = format!("mcp__{}__", name);
    let desc_prefix = format!("[MCP:{}] ", name);

    let tools: Vec<Value> = reg
        .tool_schemas()
        .into_iter()
        .map(|schema| {
            let func = schema.get("function").unwrap_or(&schema);
            let qualified = func
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let tool_name = qualified
                .strip_prefix(&name_prefix)
                .unwrap_or(&qualified)
                .to_string();
            let raw_desc = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let description = raw_desc
                .strip_prefix(&desc_prefix)
                .unwrap_or(raw_desc)
                .to_string();

            json!({
                "name": tool_name,
                "qualified_name": qualified,
                "description": description,
            })
        })
        .collect();

    reg.shutdown();
    let _ = std::fs::remove_file(&tmp_path);

    let err_opt: Option<String> = if connected {
        None
    } else {
        Some(format!(
            "Não foi possível conectar ou concluir o handshake JSON-RPC MCP com '{}' (comando: '{}'). \
             Verifique se o executável existe no PATH, os argumentos estão corretos e o servidor fala MCP via stdio.",
            name, command
        ))
    };

    json!({
        "ok": connected,
        "server": name,
        "tools_count": tools.len(),
        "tools": tools,
        "latency_ms": latency_ms,
        "error": err_opt,
    })
}

// ============================================================================
// Parte 2: WMap Studio Agent Mode Runner (Loop Multi-Turno + Aprovação HTTP)
// ============================================================================

/// Requisição para iniciar uma execução assíncrona no Modo Agente do WMap Studio.
#[derive(Debug, Clone, Deserialize)]
pub struct StartAgentRunReq {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub approval_mode: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub enable_browser: bool,
    #[serde(default = "default_true")]
    pub enable_mcp: bool,
    #[serde(default = "default_true")]
    pub enable_thinking: bool,
    #[serde(default)]
    pub max_steps: Option<usize>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub history: Vec<Value>,
}

/// Decisão do usuário para uma chamada de ferramenta aguardando aprovação.
#[derive(Debug, Clone, Deserialize)]
pub struct ApprovalDecisionReq {
    pub call_id: String,
    pub decision: String,
}

struct PendingApproval {
    call_id: String,
    payload: Value,
    tx: oneshot::Sender<String>,
}

struct AgentRunInner {
    status: String, // "running" | "waiting_approval" | "done" | "error" | "stopped"
    events: Vec<Value>,
    pending_approval: Option<PendingApproval>,
}

struct AgentRunState {
    run_id: String,
    created_at: Instant,
    finished_at: Mutex<Option<Instant>>,
    inner: Mutex<AgentRunInner>,
    cancelled: AtomicBool,
    cancel_notify: Notify,
}

impl AgentRunState {
    fn new(run_id: String) -> Self {
        Self {
            run_id,
            created_at: Instant::now(),
            finished_at: Mutex::new(None),
            inner: Mutex::new(AgentRunInner {
                status: "running".to_string(),
                events: Vec::new(),
                pending_approval: None,
            }),
            cancelled: AtomicBool::new(false),
            cancel_notify: Notify::new(),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn emit(&self, event_type: &str, mut body: Value) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let seq = inner.events.len() + 1;
        if let Some(obj) = body.as_object_mut() {
            obj.insert("seq".to_string(), json!(seq));
            obj.insert("type".to_string(), json!(event_type));
            obj.insert("ts_ms".to_string(), json!(now_ms()));
        } else {
            body = json!({
                "seq": seq,
                "type": event_type,
                "ts_ms": now_ms(),
                "data": body,
            });
        }
        inner.events.push(body);
    }

    fn mark_finished(&self, final_status: &str) {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.status = final_status.to_string();
            inner.pending_approval = None;
        }
        let mut fin = self.finished_at.lock().unwrap_or_else(|e| e.into_inner());
        *fin = Some(Instant::now());
    }

    fn finished_elapsed(&self) -> Option<Duration> {
        let fin = self.finished_at.lock().unwrap_or_else(|e| e.into_inner());
        fin.map(|t| t.elapsed())
    }
}

/// Gerenciador de execuções assíncronas do Modo Agente no WMap Studio.
#[derive(Clone, Default)]
pub struct AgentRunManager {
    runs: Arc<Mutex<HashMap<String, Arc<AgentRunState>>>>,
}

impl AgentRunManager {
    pub fn new() -> Self {
        Self {
            runs: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Inicia uma nova execução assíncrona do agente e retorna seu `run_id`.
    pub fn start_run(
        &self,
        base_url: String,
        api_key: Option<String>,
        shared_browser: Option<Arc<Mutex<BrowserController>>>,
        req: StartAgentRunReq,
        db: Option<Arc<StudioDb>>,
    ) -> String {
        let seq = RUN_SEQ.fetch_add(1, Ordering::Relaxed);
        let run_id = format!("agent_{}_{}", now_ms(), seq);
        let state = Arc::new(AgentRunState::new(run_id.clone()));

        {
            let mut runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            cleanup_old_runs(&mut runs);
            runs.insert(run_id.clone(), Arc::clone(&state));
        }

        let task_state = Arc::clone(&state);
        tokio::spawn(async move {
            run_agent_loop(task_state, base_url, api_key, shared_browser, req, db).await;
        });

        run_id
    }

    /// Consulta eventos gerados após `after_seq` (incremental) e eventual aprovação pendente.
    pub fn poll_events(&self, run_id: &str, after_seq: usize) -> Option<Value> {
        let run = {
            let runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            runs.get(run_id).cloned()
        }?;

        let inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
        let start = after_seq.min(inner.events.len());
        let events: Vec<Value> = inner.events[start..].to_vec();
        let next_seq = inner.events.len();
        let pending_approval = inner
            .pending_approval
            .as_ref()
            .map(|p| p.payload.clone());

        Some(json!({
            "run_id": run.run_id,
            "status": inner.status,
            "next_seq": next_seq,
            "pending_approval": pending_approval,
            "events": events,
        }))
    }

    /// Envia a decisão interativa do usuário (`allow` | `allow_tool` | `allow_all` | `deny`)
    /// para uma chamada de ferramenta pausada aguardando aprovação.
    pub fn submit_approval(&self, run_id: &str, call_id: &str, decision: &str) -> Result<()> {
        let norm = normalize_decision(decision)?;

        let run = {
            let runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            runs.get(run_id).cloned()
        }
        .ok_or_else(|| anyhow!("Execução de agente '{}' não encontrada.", run_id))?;

        let pending = {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            match inner.pending_approval.as_ref() {
                None => bail!("Nenhuma aprovação pendente para a execução '{}'.", run_id),
                Some(p) if !call_id.trim().is_empty() && p.call_id != call_id.trim() => {
                    bail!(
                        "call_id '{}' não corresponde à aprovação pendente '{}'.",
                        call_id,
                        p.call_id
                    );
                }
                Some(_) => {
                    let p = inner.pending_approval.take().unwrap();
                    if !run.is_cancelled() {
                        inner.status = "running".to_string();
                    }
                    p
                }
            }
        };

        pending
            .tx
            .send(norm.to_string())
            .map_err(|_| anyhow!("A solicitação de aprovação já expirou ou foi cancelada."))?;
        Ok(())
    }

    /// Solicita o cancelamento imediato de uma execução em andamento.
    pub fn stop_run(&self, run_id: &str) -> bool {
        let run = {
            let runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            runs.get(run_id).cloned()
        };
        let Some(run) = run else {
            return false;
        };

        run.cancelled.store(true, Ordering::SeqCst);
        run.cancel_notify.notify_waiters();

        // Libera eventual aprovação pendente imediatamente.
        {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            let _ = inner.pending_approval.take();
            if inner.status == "running" || inner.status == "waiting_approval" {
                inner.status = "stopped".to_string();
            }
        }

        true
    }
}

fn cleanup_old_runs(runs: &mut HashMap<String, Arc<AgentRunState>>) {
    runs.retain(|_, st| match st.finished_elapsed() {
        Some(elapsed) => elapsed <= FINISHED_RUN_TTL,
        None => true,
    });

    if runs.len() < MAX_STORED_RUNS {
        return;
    }

    let mut finished_keys: Vec<(String, Instant)> = runs
        .iter()
        .filter_map(|(id, st)| st.finished_elapsed().map(|_| (id.clone(), st.created_at)))
        .collect();
    finished_keys.sort_by_key(|(_, created)| *created);

    for (id, _) in finished_keys {
        if runs.len() < MAX_STORED_RUNS {
            break;
        }
        runs.remove(&id);
    }
}

fn normalize_decision(decision: &str) -> Result<&'static str> {
    match decision.trim().to_ascii_lowercase().as_str() {
        "allow" | "approve" | "yes" | "once" => Ok("allow"),
        "allow_tool" | "tool" | "always_tool" => Ok("allow_tool"),
        "allow_all" | "all" | "session" => Ok("allow_all"),
        "deny" | "reject" | "no" => Ok("deny"),
        other => bail!(
            "Decisão de aprovação inválida '{}'. Use: allow, allow_tool, allow_all ou deny.",
            other
        ),
    }
}

fn risk_label(risk: ToolRisk) -> &'static str {
    match risk {
        ToolRisk::ReadOnly => "read_only",
        ToolRisk::WorkspaceWrite => "workspace_write",
        ToolRisk::ExternalOrDangerous => "external_or_dangerous",
    }
}

fn resolve_workspace_cwd(requested: Option<&str>) -> PathBuf {
    if let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "~" {
            if let Some(home) = home_dir() {
                return home;
            }
        } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
            if let Some(home) = home_dir() {
                return home.join(rest);
            }
        }
        return PathBuf::from(raw);
    }
    if let Ok(cwd) = std::env::current_dir() {
        return cwd;
    }
    if let Some(home) = home_dir() {
        return home;
    }
    PathBuf::from(".")
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(v) = std::env::var("USERPROFILE") {
            if !v.trim().is_empty() {
                return Some(PathBuf::from(v));
            }
        }
    }
    if let Ok(v) = std::env::var("HOME") {
        if !v.trim().is_empty() {
            return Some(PathBuf::from(v));
        }
    }
    None
}

async fn wait_for_cancel(run: &AgentRunState) {
    loop {
        let notified = run.cancel_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if run.is_cancelled() {
            return;
        }
        notified.await;
    }
}

fn build_agent_system_prompt(
    cwd: &Path,
    approval_mode: ApprovalMode,
    enable_browser: bool,
    mcp_servers: &[String],
    tools_count: usize,
) -> String {
    let os_info = format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH);
    let browser_line = if enable_browser {
        "- Navegador visível Chrome/Chromium via CDP (`browser_navigate`, `browser_read_page`, `browser_click`, `browser_type`, `browser_screenshot`, etc.) está ATIVADO."
    } else {
        "- Controle de navegador CDP está desativado nesta execução."
    };
    let mcp_line = if mcp_servers.is_empty() {
        "- Nenhum servidor MCP externo conectado nesta execução.".to_string()
    } else {
        format!(
            "- Servidores MCP conectados ({}): {}. Suas ferramentas usam prefixo `mcp__<servidor>__<ferramenta>`.",
            mcp_servers.len(),
            mcp_servers.join(", ")
        )
    };

    format!(
        "Você é o **WMap Studio Agent**, um engenheiro de software autônomo e assistente local estilo Codex executando na máquina do usuário.\n\
         \n\
         ### Ambiente Atual\n\
         - Diretório de trabalho (workspace): `{}`\n\
         - Sistema operacional: {}\n\
         - Modo de aprovação ativo: `{}`\n\
         - Ferramentas disponíveis: {} no total (arquivos locais: `list_dir`, `search_code`, `read_file`, `edit_file`, `write_file`; shell: `run_command`)\n\
         {}\n\
         {}\n\
         \n\
         ### Diretrizes de Trabalho\n\
         1. Inspecione antes de alterar: use `list_dir`, `search_code` e `read_file` para entender o contexto real do projeto.\n\
         2. Prefira edições cirúrgicas com `edit_file` em vez de reescrever arquivos inteiros com `write_file`.\n\
         3. Valide suas mudanças com testes, linters ou comandos pertinentes via `run_command` quando fizer sentido.\n\
         4. Se o usuário negar uma aprovação de ferramenta, respeite a recusa, não repita a mesma ação sem motivo e proponha uma alternativa segura.\n\
         5. Ao usar `browser_screenshot`, analise visualmente a imagem retornada antes de decidir o próximo passo.\n\
         6. Responda em português do Brasil (pt-BR) de forma clara, objetiva e estruturada, salvo se o usuário escrever em outro idioma.",
        cwd.display(),
        os_info,
        approval_mode,
        tools_count,
        browser_line,
        mcp_line
    )
}

#[derive(Default)]
struct StreamedToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

struct StreamStepOutcome {
    thinking: String,
    content: String,
    tool_calls: Vec<(String, String, String)>, // (id, name, raw_args)
    cancelled: bool,
}

/// Remove blocos literais `<tool_call>...</tool_call>` do texto visível do assistente
/// para evitar duplicação ao reenviar histórico estruturado com `tool_calls`.
fn strip_tool_call_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            rest = &after[end + "</tool_call>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

fn parse_tool_args_json(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(other) => json!({ "input": other }),
        Err(_) => json!({ "_raw": trimmed }),
    }
}

async fn stream_chat_completion_step(
    client: &reqwest::Client,
    url: &str,
    payload: &Value,
    run: &AgentRunState,
    step: usize,
) -> Result<StreamStepOutcome> {
    let send_fut = client.post(url).json(payload).send();
    let resp = tokio::select! {
        biased;
        _ = wait_for_cancel(run) => {
            return Ok(StreamStepOutcome {
                thinking: String::new(),
                content: String::new(),
                tool_calls: Vec::new(),
                cancelled: true,
            });
        }
        res = send_fut => res.with_context(|| format!("Falha ao conectar em {}", url))?,
    };

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        let short_body: String = body.chars().take(600).collect();
        bail!(
            "Erro HTTP {} ao chamar {}: {}",
            status.as_u16(),
            url,
            short_body
        );
    }

    let mut stream = resp.bytes_stream();
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut step_thinking = String::new();
    let mut step_content = String::new();
    let mut tc_acc: BTreeMap<usize, StreamedToolCallAcc> = BTreeMap::new();
    let mut next_unindexed_base: usize = 0;
    let mut done_marker = false;

    loop {
        let next_chunk = tokio::select! {
            biased;
            _ = wait_for_cancel(run) => {
                return Ok(StreamStepOutcome {
                    thinking: step_thinking,
                    content: step_content,
                    tool_calls: Vec::new(),
                    cancelled: true,
                });
            }
            chunk = stream.next() => chunk,
        };

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.context("Erro de leitura durante streaming SSE")?;
        raw_buf.extend_from_slice(&chunk);

        while let Some(nl_pos) = raw_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = raw_buf.drain(..=nl_pos).collect();
            let line_str = String::from_utf8_lossy(&line_bytes);
            let line = line_str.trim_end_matches(&['\r', '\n'][..]).trim();

            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(data_raw) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data_raw.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                done_marker = true;
                break;
            }

            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                continue;
            };

            if let Some(err_msg) = ev
                .get("error")
                .and_then(|e| e.get("message").and_then(Value::as_str).or_else(|| e.as_str()))
            {
                bail!("Erro retornado pelo servidor de inferência: {}", err_msg);
            }

            let Some(choice) = ev
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            else {
                continue;
            };
            let Some(delta) = choice.get("delta") else {
                continue;
            };

            if let Some(think_delta) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .or_else(|| delta.get("thinking"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                step_thinking.push_str(think_delta);
                run.emit(
                    "thinking_delta",
                    json!({
                        "step": step,
                        "delta": think_delta,
                    }),
                );
            }

            if let Some(content_delta) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                step_content.push_str(content_delta);
                run.emit(
                    "content_delta",
                    json!({
                        "step": step,
                        "delta": content_delta,
                    }),
                );
            }

            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                let mut had_unindexed = false;
                for (arr_pos, tc) in tcs.iter().enumerate() {
                    let idx = match tc.get("index").and_then(Value::as_u64) {
                        Some(v) => v as usize,
                        None => {
                            had_unindexed = true;
                            next_unindexed_base + arr_pos
                        }
                    };
                    let entry = tc_acc.entry(idx).or_default();

                    if let Some(id) = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
                    {
                        entry.id = id.to_string();
                    }
                    let func = tc.get("function").unwrap_or(tc);
                    if let Some(name) = func
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        if entry.name.is_empty() {
                            entry.name = name.to_string();
                        } else if tc.get("index").is_some() {
                            entry.name.push_str(name);
                        } else {
                            entry.name = name.to_string();
                        }
                    }
                    if let Some(args_v) = func.get("arguments") {
                        match args_v {
                            Value::String(s) => entry.arguments.push_str(s),
                            Value::Null => {}
                            other => {
                                if let Ok(s) = serde_json::to_string(other) {
                                    entry.arguments.push_str(&s);
                                }
                            }
                        }
                    }
                }
                if had_unindexed {
                    next_unindexed_base += tcs.len();
                }
            }
        }

        if done_marker {
            break;
        }
    }

    // Processa eventual linha final sem '\n'
    if !done_marker && !raw_buf.is_empty() {
        let tail = String::from_utf8_lossy(&raw_buf);
        let line = tail.trim();
        if let Some(data_raw) = line.strip_prefix("data:") {
            let data = data_raw.trim();
            if data != "[DONE]" {
                if let Ok(ev) = serde_json::from_str::<Value>(data) {
                    if let Some(delta) = ev
                        .get("choices")
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(|c| c.get("delta"))
                    {
                        if let Some(content_delta) = delta
                            .get("content")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            step_content.push_str(content_delta);
                            run.emit(
                                "content_delta",
                                json!({ "step": step, "delta": content_delta }),
                            );
                        }
                    }
                }
            }
        }
    }

    let tool_calls = tc_acc
        .into_iter()
        .filter(|(_, acc)| !acc.name.trim().is_empty())
        .map(|(idx, acc)| {
            let id = if acc.id.trim().is_empty() {
                format!("call_{}_{}_{}", step, idx, now_ms())
            } else {
                acc.id
            };
            (id, acc.name.trim().to_string(), acc.arguments)
        })
        .collect();

    Ok(StreamStepOutcome {
        thinking: step_thinking,
        content: step_content,
        tool_calls,
        cancelled: false,
    })
}

async fn log_audit_async(
    db: Option<Arc<StudioDb>>,
    session_id: String,
    tool_name: String,
    approval_mode: String,
    decision: String,
    args_preview: String,
    ok: bool,
    output_preview: String,
) {
    let Some(db) = db else {
        return;
    };
    let _ = tokio::task::spawn_blocking(move || {
        let _ = db.log_agent_action(
            &session_id,
            &tool_name,
            &approval_mode,
            &decision,
            &args_preview,
            ok,
            &output_preview,
        );
    })
    .await;
}

async fn shutdown_resources(
    browser: Arc<Mutex<BrowserController>>,
    mcp: Arc<Mutex<McpRegistry>>,
    keep_browser_alive: bool,
) {
    let _ = tokio::task::spawn_blocking(move || {
        if !keep_browser_alive {
            if let Ok(mut b) = browser.lock() {
                b.shutdown();
            }
        }
        if let Ok(mut m) = mcp.lock() {
            m.shutdown();
        }
    })
    .await;
}

async fn run_agent_loop(
    run: Arc<AgentRunState>,
    base_url: String,
    api_key: Option<String>,
    shared_browser: Option<Arc<Mutex<BrowserController>>>,
    req: StartAgentRunReq,
    db: Option<Arc<StudioDb>>,
) {
    if req.prompt.trim().is_empty() {
        run.emit(
            "error",
            json!({
                "message": "O prompt do agente não pode estar vazio.",
                "steps": 0,
            }),
        );
        run.mark_finished("error");
        return;
    }

    let approval_mode = ApprovalMode::from_str_lossy(
        req.approval_mode.as_deref().unwrap_or("ask"),
    );
    let approval_mode_str = approval_mode.to_string();
    let cwd = resolve_workspace_cwd(req.cwd.as_deref());
    let max_steps = req
        .max_steps
        .unwrap_or(DEFAULT_MAX_STEPS)
        .clamp(MIN_MAX_STEPS, MAX_MAX_STEPS);
    let session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&run.run_id)
        .to_string();

    let keep_browser_alive = shared_browser.is_some();
    let browser = shared_browser.unwrap_or_else(|| Arc::new(Mutex::new(BrowserController::new())));

    // Carrega servidores MCP sem bloquear threads do Tokio.
    let mcp_registry = if req.enable_mcp {
        run.emit(
            "status",
            json!({
                "message": "Inicializando ferramentas e servidores MCP...",
                "cwd": cwd.display().to_string(),
                "approval_mode": approval_mode_str,
                "browser_enabled": req.enable_browser,
            }),
        );
        let load_res = tokio::select! {
            biased;
            _ = wait_for_cancel(&run) => {
                run.emit("done", json!({ "final_text": "", "steps": 0, "stopped": true }));
                run.mark_finished("stopped");
                return;
            }
            res = tokio::task::spawn_blocking(|| {
                let path = default_mcp_config_path();
                McpRegistry::load_from_path(&path)
            }) => res,
        };
        match load_res {
            Ok(reg) => reg,
            Err(_) => McpRegistry::empty(),
        }
    } else {
        McpRegistry::empty()
    };

    let mcp_servers = mcp_registry.server_names();
    let mut tool_schemas = builtin_tool_schemas(req.enable_browser);
    tool_schemas.extend(mcp_registry.tool_schemas());
    let tools_count = tool_schemas.len();
    let mcp = Arc::new(Mutex::new(mcp_registry));

    run.emit(
        "status",
        json!({
            "message": format!(
                "Agente pronto ({} ferramentas ativas{})",
                tools_count,
                if mcp_servers.is_empty() {
                    String::new()
                } else {
                    format!(", {} MCP(s): {}", mcp_servers.len(), mcp_servers.join(", "))
                }
            ),
            "cwd": cwd.display().to_string(),
            "approval_mode": approval_mode_str,
            "tools_count": tools_count,
            "mcp_servers": mcp_servers,
            "browser_enabled": req.enable_browser,
        }),
    );

    let mut system_prompt = build_agent_system_prompt(
        &cwd,
        approval_mode,
        req.enable_browser,
        &mcp_servers,
        tools_count,
    );
    let active_rules = crate::studio_features::build_active_rules_prompt();
    if !active_rules.is_empty() {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&active_rules);
    }
    if let Ok(cache) = crate::context_cache::ContextCacheDb::open(&crate::context_cache::default_context_cache_path()) {
        let scope = cwd.display().to_string();
        let recalled = cache.build_recalled_context_block(&req.prompt, Some(&scope), 1200);
        if !recalled.is_empty() {
            system_prompt.push_str("\n\n");
            system_prompt.push_str(&recalled);
        }
    }

    let mut messages: Vec<Value> = Vec::with_capacity(req.history.len() + 2);
    messages.push(json!({
        "role": "system",
        "content": system_prompt,
    }));

    for item in &req.history {
        let Some(role) = item.get("role").and_then(Value::as_str) else {
            continue;
        };
        if !matches!(role, "user" | "assistant" | "tool") {
            continue;
        }
        messages.push(item.clone());
    }

    messages.push(json!({
        "role": "user",
        "content": req.prompt,
    }));

    let mut client_builder = reqwest::Client::builder().connect_timeout(Duration::from_secs(15));
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", key)) {
            headers.insert(reqwest::header::AUTHORIZATION, val);
        }
        client_builder = client_builder.default_headers(headers);
    }
    let client = match client_builder.build() {
        Ok(c) => c,
        Err(err) => {
            shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
            run.emit(
                "error",
                json!({
                    "message": format!("Falha ao inicializar cliente HTTP: {}", err),
                    "steps": 0,
                }),
            );
            run.mark_finished("error");
            return;
        }
    };

    let completions_url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let mut allowed_tools: HashSet<String> = HashSet::new();
    let mut session_allow_all = false;
    let mut last_final_text = String::new();
    let mut completed_steps: usize = 0;

    for step in 1..=max_steps {
        if run.is_cancelled() {
            shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
            run.emit(
                "done",
                json!({
                    "final_text": last_final_text,
                    "steps": completed_steps,
                    "stopped": true,
                }),
            );
            run.mark_finished("stopped");
            return;
        }

        completed_steps = step;
        run.emit(
            "step_start",
            json!({
                "step": step,
                "max_steps": max_steps,
            }),
        );

        let mut payload = json!({
            "messages": messages,
            "tools": tool_schemas,
            "stream": true,
            "temperature": 0.2,
            "max_tokens": 2048,
            "enable_thinking": req.enable_thinking,
        });
        if let Some(m) = req.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            payload["model"] = Value::String(m.to_string());
        }

        let outcome = match stream_chat_completion_step(
            &client,
            &completions_url,
            &payload,
            &run,
            step,
        )
        .await
        {
            Ok(o) => o,
            Err(err) => {
                shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
                run.emit(
                    "error",
                    json!({
                        "message": format!("{:#}", err),
                        "steps": completed_steps,
                    }),
                );
                run.mark_finished("error");
                return;
            }
        };

        if outcome.cancelled || run.is_cancelled() {
            shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
            run.emit(
                "done",
                json!({
                    "final_text": strip_tool_call_blocks(&outcome.content),
                    "steps": completed_steps,
                    "stopped": true,
                }),
            );
            run.mark_finished("stopped");
            return;
        }

        let clean_content = strip_tool_call_blocks(&outcome.content);
        if !clean_content.is_empty() {
            last_final_text = clean_content.clone();
        }

        // Sem chamadas de ferramenta -> resposta final do agente!
        if outcome.tool_calls.is_empty() {
            shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
            run.emit(
                "done",
                json!({
                    "final_text": clean_content,
                    "steps": completed_steps,
                    "stopped": false,
                }),
            );
            run.mark_finished("done");
            return;
        }

        // Registra a mensagem do assistente com `tool_calls` estruturados no histórico.
        let openai_tool_calls: Vec<Value> = outcome
            .tool_calls
            .iter()
            .map(|(id, name, raw_args)| {
                let args_val = parse_tool_args_json(raw_args);
                json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args_val.to_string(),
                    }
                })
            })
            .collect();

        let mut assistant_msg = json!({
            "role": "assistant",
            "content": clean_content,
            "tool_calls": openai_tool_calls,
        });
        if !outcome.thinking.trim().is_empty() {
            assistant_msg["reasoning_content"] = Value::String(outcome.thinking.clone());
        }
        messages.push(assistant_msg);

        // Executa cada chamada de ferramenta solicitada neste turno.
        for (call_id, tool_name, raw_args) in outcome.tool_calls {
            if run.is_cancelled() {
                shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
                run.emit(
                    "done",
                    json!({
                        "final_text": last_final_text,
                        "steps": completed_steps,
                        "stopped": true,
                    }),
                );
                run.mark_finished("stopped");
                return;
            }

            let args_val = parse_tool_args_json(&raw_args);
            let risk = classify_tool_risk(&tool_name, &args_val, &cwd);
            let risk_str = risk_label(risk);
            let preview = preview_action(&tool_name, &args_val, &cwd);

            run.emit(
                "tool_call",
                json!({
                    "step": step,
                    "call_id": call_id,
                    "name": tool_name,
                    "arguments": args_val,
                    "risk": risk_str,
                    "preview": preview,
                }),
            );

            let require_approval = needs_approval(
                approval_mode,
                risk,
                session_allow_all,
                &allowed_tools,
                &tool_name,
            );

            let (approved, audit_decision, denial_reason) = if !require_approval {
                (true, "auto".to_string(), None)
            } else {
                let (tx, rx) = oneshot::channel::<String>();
                let approval_payload = json!({
                    "call_id": call_id,
                    "step": step,
                    "name": tool_name,
                    "arguments": args_val,
                    "risk": risk_str,
                    "preview": preview,
                });

                {
                    let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.status = "waiting_approval".to_string();
                    inner.pending_approval = Some(PendingApproval {
                        call_id: call_id.clone(),
                        payload: approval_payload.clone(),
                        tx,
                    });
                }
                run.emit("approval_required", approval_payload);

                let decision_opt: Option<Result<String, &'static str>> = tokio::select! {
                    biased;
                    _ = wait_for_cancel(&run) => None,
                    res = rx => Some(res.map_err(|_| "closed")),
                    _ = tokio::time::sleep(APPROVAL_TIMEOUT) => Some(Err("timeout")),
                };

                // Limpa pendência e restaura status caso ainda não tenha sido cancelado.
                {
                    let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.pending_approval = None;
                    if !run.is_cancelled() {
                        inner.status = "running".to_string();
                    }
                }

                let Some(decision_res) = decision_opt else {
                    shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
                    run.emit(
                        "done",
                        json!({
                            "final_text": last_final_text,
                            "steps": completed_steps,
                            "stopped": true,
                        }),
                    );
                    run.mark_finished("stopped");
                    return;
                };

                match decision_res {
                    Ok(dec) => {
                        let norm = normalize_decision(&dec).unwrap_or("deny");
                        run.emit(
                            "approval_resolved",
                            json!({
                                "call_id": call_id,
                                "name": tool_name,
                                "decision": norm,
                            }),
                        );
                        match norm {
                            "allow" => (true, "approved".to_string(), None),
                            "allow_tool" => {
                                allowed_tools.insert(tool_name.clone());
                                (true, "approved".to_string(), None)
                            }
                            "allow_all" => {
                                session_allow_all = true;
                                (true, "approved".to_string(), None)
                            }
                            _ => (
                                false,
                                "denied".to_string(),
                                Some(format!(
                                    "Ação '{}' negada pelo usuário. Não repita esta chamada sem permissão; informe o usuário ou proponha uma alternativa.",
                                    tool_name
                                )),
                            ),
                        }
                    }
                    Err("timeout") => {
                        run.emit(
                            "approval_resolved",
                            json!({
                                "call_id": call_id,
                                "name": tool_name,
                                "decision": "deny",
                                "timeout": true,
                            }),
                        );
                        (
                            false,
                            "denied".to_string(),
                            Some(format!(
                                "Aprovação para '{}' expirou após 10 minutos sem resposta do usuário.",
                                tool_name
                            )),
                        )
                    }
                    Err(_) => {
                        if run.is_cancelled() {
                            shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
                            run.emit(
                                "done",
                                json!({
                                    "final_text": last_final_text,
                                    "steps": completed_steps,
                                    "stopped": true,
                                }),
                            );
                            run.mark_finished("stopped");
                            return;
                        }
                        (
                            false,
                            "denied".to_string(),
                            Some(format!("Aprovação para '{}' foi cancelada.", tool_name)),
                        )
                    }
                }
            };

            if !approved {
                let deny_msg = denial_reason
                    .unwrap_or_else(|| format!("Ferramenta '{}' negada pelo usuário.", tool_name));
                log_audit_async(
                    db.clone(),
                    session_id.clone(),
                    tool_name.clone(),
                    approval_mode_str.clone(),
                    "denied".to_string(),
                    preview.clone(),
                    false,
                    deny_msg.clone(),
                )
                .await;

                run.emit(
                    "tool_result",
                    json!({
                        "step": step,
                        "call_id": call_id,
                        "name": tool_name,
                        "ok": false,
                        "decision": "denied",
                        "output": deny_msg,
                        "diff_preview": Value::Null,
                        "image_base64": Value::Null,
                        "duration_ms": 0,
                    }),
                );

                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": deny_msg,
                }));
                continue;
            }

            // Executa a ferramenta dentro de `spawn_blocking` sem travar workers do Tokio.
            let exec_started = Instant::now();
            let b_arc = Arc::clone(&browser);
            let m_arc = Arc::clone(&mcp);
            let t_name = tool_name.clone();
            let t_args = args_val.clone();
            let t_cwd = cwd.clone();

            let mut exec_join = tokio::task::spawn_blocking(move || {
                let mut b_guard = b_arc.lock().unwrap_or_else(|e| e.into_inner());
                let mut m_guard = m_arc.lock().unwrap_or_else(|e| e.into_inner());
                execute_tool(&t_name, &t_args, &t_cwd, &mut b_guard, &mut m_guard)
            });

            let exec_opt = tokio::select! {
                biased;
                _ = wait_for_cancel(&run) => None,
                joined = &mut exec_join => Some(joined),
            };

            let exec_res: ToolExecResult = match exec_opt {
                None => {
                    // Recursos serão limpos ao finalizar o blocking task em segundo plano.
                    tokio::spawn(async move {
                        let _ = exec_join.await;
                        shutdown_resources(browser, mcp, keep_browser_alive).await;
                    });
                    run.emit(
                        "done",
                        json!({
                            "final_text": last_final_text,
                            "steps": completed_steps,
                            "stopped": true,
                        }),
                    );
                    run.mark_finished("stopped");
                    return;
                }
                Some(Ok(r)) => r,
                Some(Err(err)) => ToolExecResult {
                    ok: false,
                    output: format!("Falha interna ao executar ferramenta '{}': {}", tool_name, err),
                    image_base64: None,
                    diff_preview: None,
                },
            };

            let duration_ms = exec_started.elapsed().as_millis() as u64;

            log_audit_async(
                db.clone(),
                session_id.clone(),
                tool_name.clone(),
                approval_mode_str.clone(),
                audit_decision.clone(),
                preview.clone(),
                exec_res.ok,
                exec_res.output.clone(),
            )
            .await;

            run.emit(
                "tool_result",
                json!({
                    "step": step,
                    "call_id": call_id,
                    "name": tool_name,
                    "ok": exec_res.ok,
                    "decision": audit_decision,
                    "output": exec_res.output,
                    "diff_preview": exec_res.diff_preview,
                    "image_base64": exec_res.image_base64,
                    "duration_ms": duration_ms,
                }),
            );

            // Anexa resultado ao histórico; inclui `image_url` data URI se houver screenshot PNG
            // para modelos multimodais (ex.: Qwen4 Vision) inspecionarem o Chrome visualmente.
            if let Some(b64) = exec_res
                .image_base64
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let data_uri = if b64.starts_with("data:") {
                    b64.to_string()
                } else {
                    format!("data:image/png;base64,{}", b64)
                };
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": [
                        { "type": "text", "text": exec_res.output },
                        { "type": "image_url", "image_url": { "url": data_uri } }
                    ]
                }));
            } else {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": exec_res.output,
                }));
            }
        }
    }

    // Atingiu o limite máximo de passos (`max_steps`).
    shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive).await;
    let final_text = if last_final_text.is_empty() {
        format!(
            "Limite máximo de {} passos atingido antes de concluir a resposta final.",
            max_steps
        )
    } else {
        last_final_text
    };
    run.emit(
        "done",
        json!({
            "final_text": final_text,
            "steps": completed_steps,
            "stopped": false,
            "max_steps_reached": true,
        }),
    );
    run.mark_finished("done");
}

// ============================================================================
// Testes Unitários
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_mcp_path(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "wmap_agent_runtime_test_{}_{}_{}_{}.json",
            tag,
            std::process::id(),
            now_ms(),
            seq
        ))
    }

    #[test]
    fn test_mcp_templates_has_all_curated_entries() {
        let templates = mcp_templates();
        assert_eq!(templates.len(), 12);

        let ids: Vec<&str> = templates.iter().map(|t| t.id).collect();
        assert_eq!(
            ids,
            vec![
                "filesystem",
                "github",
                "playwright",
                "fetch",
                "memory",
                "sqlite",
                "postgres",
                "sequential-thinking",
                "context7",
                "git",
                "brave-search",
                "time",
            ]
        );

        let gh = templates.iter().find(|t| t.id == "github").unwrap();
        assert!(gh.env_hints.contains(&"GITHUB_PERSONAL_ACCESS_TOKEN"));

        let fs = templates.iter().find(|t| t.id == "filesystem").unwrap();
        assert_eq!(fs.command, "npx");
        assert_eq!(fs.args, &["-y", "@modelcontextprotocol/server-filesystem", "."]);

        let fetch = templates.iter().find(|t| t.id == "fetch").unwrap();
        assert_eq!(fetch.command, "uvx");
        assert_eq!(fetch.args, &["mcp-server-fetch"]);
    }

    #[test]
    fn test_mcp_crud_upsert_list_toggle_delete_atomic() {
        let path = temp_mcp_path("crud");
        let _ = std::fs::remove_file(&path);

        // Arquivo inexistente -> lista vazia sem erro
        let initial = list_mcp_servers_at(&path).expect("list missing file");
        assert!(initial.is_empty());

        // Validações de nome e comando
        assert!(upsert_mcp_server_at(
            &path,
            McpServerEntry {
                name: "bad name!".to_string(),
                command: "npx".to_string(),
                args: vec![],
                env: BTreeMap::new(),
                disabled: false,
            }
        )
        .is_err());

        assert!(upsert_mcp_server_at(
            &path,
            McpServerEntry {
                name: "valid_name".to_string(),
                command: "   ".to_string(),
                args: vec![],
                env: BTreeMap::new(),
                disabled: false,
            }
        )
        .is_err());

        // Upsert 1
        let mut env = BTreeMap::new();
        env.insert("TOKEN".to_string(), "secret".to_string());
        let list = upsert_mcp_server_at(
            &path,
            McpServerEntry {
                name: "github".to_string(),
                command: "npx".to_string(),
                args: vec!["-y".to_string(), "@modelcontextprotocol/server-github".to_string()],
                env: env.clone(),
                disabled: false,
            },
        )
        .expect("upsert github");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "github");
        assert_eq!(list[0].env, env);
        assert!(!list[0].disabled);

        // Upsert 2 (atualiza existente)
        let list = upsert_mcp_server_at(
            &path,
            McpServerEntry {
                name: "filesystem".to_string(),
                command: "npx".to_string(),
                args: vec![
                    "-y".to_string(),
                    "@modelcontextprotocol/server-filesystem".to_string(),
                    ".".to_string(),
                ],
                env: BTreeMap::new(),
                disabled: false,
            },
        )
        .expect("upsert filesystem");
        assert_eq!(list.len(), 2);

        // Toggle disabled
        let list = set_mcp_server_disabled_at(&path, "github", true).expect("disable github");
        let gh = list.iter().find(|s| s.name == "github").unwrap();
        assert!(gh.disabled);

        // Toggle servidor inexistente deve falhar
        assert!(set_mcp_server_disabled_at(&path, "nao_existe", true).is_err());

        // Re-leitura do disco confirma persistência
        let reloaded = list_mcp_servers_at(&path).expect("reload");
        assert_eq!(reloaded.len(), 2);
        assert!(reloaded.iter().find(|s| s.name == "github").unwrap().disabled);

        // Delete
        let after_del = delete_mcp_server_at(&path, "github").expect("delete github");
        assert_eq!(after_del.len(), 1);
        assert_eq!(after_del[0].name, "filesystem");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_mcp_import_both_formats_and_merge() {
        let path = temp_mcp_path("import");
        let _ = std::fs::remove_file(&path);

        // Formato 1: envelope {"mcpServers": {...}}
        let wrapped = r#"{
            "mcpServers": {
                "fetch": {
                    "command": "uvx",
                    "args": ["mcp-server-fetch"]
                }
            }
        }"#;
        let list = import_mcp_json_at(&path, wrapped).expect("import wrapped");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "fetch");
        assert_eq!(list[0].command, "uvx");

        // Formato 2: mapa direto {"name": {"command": ...}} deve mesclar sem apagar `fetch`
        let direct = r#"{
            "memory": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-memory"],
                "disabled": true
            }
        }"#;
        let list2 = import_mcp_json_at(&path, direct).expect("import direct");
        assert_eq!(list2.len(), 2);
        assert!(list2.iter().any(|s| s.name == "fetch" && !s.disabled));
        assert!(list2.iter().any(|s| s.name == "memory" && s.disabled));

        // JSON com entrada inválida não deve corromper o arquivo existente
        let bad = r#"{
            "good-srv": { "command": "npx" },
            "bad name!": { "command": "npx" }
        }"#;
        assert!(import_mcp_json_at(&path, bad).is_err());
        let unchanged = list_mcp_servers_at(&path).expect("unchanged");
        assert_eq!(unchanged.len(), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_mcp_live_test_reports_failure_for_missing_binary() {
        let entry = McpServerEntry {
            name: "missing_srv".to_string(),
            command: "wmap_nonexistent_mcp_binary_xyz_999".to_string(),
            args: vec![],
            env: BTreeMap::new(),
            disabled: false,
        };
        let res = test_mcp_server(&entry);
        assert_eq!(res.get("ok").and_then(Value::as_bool), Some(false));
        assert_eq!(res.get("server").and_then(Value::as_str), Some("missing_srv"));
        assert_eq!(res.get("tools_count").and_then(Value::as_u64), Some(0));
        assert!(res
            .get("error")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()));
    }

    #[test]
    fn test_strip_tool_call_blocks_and_decision_normalization() {
        let raw = "Vou verificar os arquivos.\n<tool_call>\n<function=list_dir>\n</function>\n</tool_call>\n";
        assert_eq!(strip_tool_call_blocks(raw), "Vou verificar os arquivos.");

        assert_eq!(normalize_decision("allow").unwrap(), "allow");
        assert_eq!(normalize_decision("ALLOW_TOOL").unwrap(), "allow_tool");
        assert_eq!(normalize_decision("allow_all").unwrap(), "allow_all");
        assert_eq!(normalize_decision("deny").unwrap(), "deny");
        assert!(normalize_decision("maybe").is_err());
    }

    #[test]
    fn test_poll_events_and_stop_run_state() {
        let mgr = AgentRunManager::new();
        let state = Arc::new(AgentRunState::new("agent_test_1".to_string()));
        state.emit("status", json!({ "message": "ok" }));
        state.emit("content_delta", json!({ "delta": "Olá" }));
        {
            let mut runs = mgr.runs.lock().unwrap();
            runs.insert("agent_test_1".to_string(), Arc::clone(&state));
        }

        let p1 = mgr.poll_events("agent_test_1", 0).expect("poll 0");
        assert_eq!(p1["next_seq"], 2);
        assert_eq!(p1["events"].as_array().unwrap().len(), 2);
        assert_eq!(p1["events"][0]["seq"], 1);
        assert_eq!(p1["events"][1]["seq"], 2);

        let p2 = mgr.poll_events("agent_test_1", 1).expect("poll 1");
        assert_eq!(p2["next_seq"], 2);
        assert_eq!(p2["events"].as_array().unwrap().len(), 1);
        assert_eq!(p2["events"][0]["seq"], 2);

        assert!(mgr.stop_run("agent_test_1"));
        assert!(!mgr.stop_run("agent_nonexistent"));
        let p3 = mgr.poll_events("agent_test_1", 2).expect("poll 2");
        assert_eq!(p3["status"], "stopped");
        assert!(p3["events"].as_array().unwrap().is_empty());
    }
}

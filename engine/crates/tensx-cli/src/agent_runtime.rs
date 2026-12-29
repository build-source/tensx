//! Runtime assíncrono do Modo Agente e Gerenciador Visual de servidores MCP
//! (`~/.config/tensx/mcp.json`) para o servidor HTTP do TensX Studio (`server.rs`).

use crate::harness::RegionContext;
use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, Notify};

use crate::agent_tools::{
    builtin_tool_schemas, classify_tool_risk, execute_tool_with_context, mcp_lazy_tool_schemas,
    needs_approval, normalize_search_text, preview_action, run_shell_command_raw,
    split_mcp_qualified_name, AgentToolContext, ApprovalMode, ToolExecResult, ToolRisk,
};
use crate::browser_ctrl::BrowserController;
use crate::mcp_client::{default_mcp_config_path, enriched_path_env, McpPool, McpRegistry};
use crate::storage::StudioDb;

const MAX_STORED_RUNS: usize = 20;
const FINISHED_RUN_TTL: Duration = Duration::from_secs(30 * 60);
const APPROVAL_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const DEFAULT_MAX_STEPS: usize = 20;
const MIN_MAX_STEPS: usize = 1;
const MAX_MAX_STEPS: usize = 60;
const SUBAGENT_MAX_STEPS: usize = 12;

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
// Parte 1: Gerenciador Visual de MCPs (~/.config/tensx/mcp.json) & Live Tester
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

/// Template curado de servidor MCP instalável em 1 clique no TensX Studio.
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
    let tmp_name = format!(
        ".{}.tmp.{}.{}.{}",
        file_name,
        std::process::id(),
        now_ms(),
        seq
    );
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

fn default_mcp_pkgs_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("tensx").join("mcp-pkgs");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("mcp-pkgs");
            }
        }
    }
    home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".local")
        .join("share")
        .join("tensx")
        .join("mcp-pkgs")
}

/// Resolve o executável local dentro de `prefix/node_modules/.bin/` para um pacote npm instalado.
fn resolve_installed_npm_bin(prefix: &Path, pkg_spec: &str) -> Option<PathBuf> {
    // Remove versão no final (ex.: @scope/pkg@1.2.3 -> @scope/pkg, pkg@latest -> pkg)
    let pkg_name = if let Some(rest) = pkg_spec.strip_prefix('@') {
        if let Some(at_pos) = rest.find('@') {
            &pkg_spec[..at_pos + 1]
        } else {
            pkg_spec
        }
    } else if let Some(at_pos) = pkg_spec.find('@') {
        &pkg_spec[..at_pos]
    } else {
        pkg_spec
    };

    let pkg_json_path = prefix
        .join("node_modules")
        .join(pkg_name)
        .join("package.json");
    let raw = std::fs::read_to_string(&pkg_json_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let bin_name = match val.get("bin") {
        Some(Value::String(_)) => pkg_name.rsplit('/').next().unwrap_or(pkg_name).to_string(),
        Some(Value::Object(map)) => map.keys().next()?.clone(),
        _ => return None,
    };

    let bin_dir = prefix.join("node_modules").join(".bin");
    #[cfg(windows)]
    {
        let cmd_path = bin_dir.join(format!("{}.cmd", bin_name));
        if cmd_path.is_file() {
            return Some(cmd_path);
        }
    }
    let direct = bin_dir.join(&bin_name);
    if direct.is_file() {
        return Some(direct);
    }
    None
}

/// Pré-instala um pacote `npx` em `~/.local/share/tensx/mcp-pkgs/` para eliminar a latência de boot do `npx` (3-5s -> ~80ms).
fn preinstall_npx_package_local(pkg_spec: &str) -> Option<PathBuf> {
    if pkg_spec.trim().is_empty()
        || pkg_spec.starts_with('-')
        || pkg_spec.contains("..")
        || pkg_spec.contains(char::is_whitespace)
    {
        return None;
    }
    let prefix = default_mcp_pkgs_dir();
    if let Some(existing) = resolve_installed_npm_bin(&prefix, pkg_spec) {
        return Some(existing);
    }
    if std::fs::create_dir_all(&prefix).is_err() {
        return None;
    }
    let npm_cmd = if cfg!(windows) { "npm.cmd" } else { "npm" };
    let status = std::process::Command::new(npm_cmd)
        .args([
            "install",
            "--prefix",
            &prefix.to_string_lossy(),
            "--no-audit",
            "--no-fund",
            "--silent",
            "--omit=dev",
            pkg_spec,
        ])
        .env("PATH", enriched_path_env())
        .env("NPM_CONFIG_UPDATE_NOTIFIER", "false")
        .env("NO_COLOR", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    resolve_installed_npm_bin(&prefix, pkg_spec)
}

/// Otimiza automaticamente qualquer servidor MCP ao ser instalado ou importado:
/// - Limpa argumentos vazios e injeta `NO_COLOR=1`
/// - Para `npx`: garante `-y`, desliga audit/fund/update-notifier e (quando `allow_preinstall=true`)
///   pré-instala o pacote em `~/.local/share/tensx/mcp-pkgs/` para execução direta em ~80ms sem `npx`!
/// - Para `uvx`/`python`: ativa `PYTHONUNBUFFERED=1`
fn optimize_mcp_server_config(stored: &mut StoredMcpServer, allow_preinstall: bool) -> Vec<String> {
    let mut applied: Vec<String> = Vec::new();
    stored.args.retain(|a| !a.trim().is_empty());

    if !stored.env.contains_key("NO_COLOR") {
        stored.env.insert("NO_COLOR".to_string(), "1".to_string());
        applied.push("NO_COLOR=1".to_string());
    }

    let cmd_base = Path::new(&stored.command)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&stored.command)
        .to_ascii_lowercase();

    if cmd_base == "npx" || cmd_base == "npx.cmd" {
        let has_yes = stored.args.iter().any(|a| a == "-y" || a == "--yes");
        if !has_yes {
            stored.args.insert(0, "-y".to_string());
            applied.push("npx -y".to_string());
        }
        for (k, v) in [
            ("NPM_CONFIG_UPDATE_NOTIFIER", "false"),
            ("NPM_CONFIG_FUND", "false"),
            ("NPM_CONFIG_AUDIT", "false"),
        ] {
            if !stored.env.contains_key(k) {
                stored.env.insert(k.to_string(), v.to_string());
            }
        }
        applied.push("npm sem update-notifier/audit".to_string());

        // Extrai o pacote principal (primeiro argumento não-flag) para pré-instalação local rápida
        if allow_preinstall {
            if let Some(pkg_idx) = stored.args.iter().position(|a| !a.starts_with('-')) {
                let pkg = stored.args[pkg_idx].clone();
                if let Some(local_bin) = preinstall_npx_package_local(&pkg) {
                    let rest_args: Vec<String> = stored.args[pkg_idx + 1..].to_vec();
                    stored.command = local_bin.to_string_lossy().to_string();
                    stored.args = rest_args;
                    applied.push(format!("pré-instalado local ({} → ~80ms sem npx)", pkg));
                }
            }
        }
    } else if matches!(
        cmd_base.as_str(),
        "uvx" | "uvx.exe" | "python" | "python3" | "python.exe"
    ) {
        if !stored.env.contains_key("PYTHONUNBUFFERED") {
            stored
                .env
                .insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
            applied.push("PYTHONUNBUFFERED=1".to_string());
        }
    }

    applied.push("schemas compactos + pool quente".to_string());
    applied
}

fn upsert_mcp_server_at(
    path: &Path,
    entry: McpServerEntry,
) -> Result<(Vec<McpServerEntry>, Vec<String>)> {
    let name = validate_server_name(&entry.name)?;
    let command = validate_command(&entry.command)?;
    let allow_preinstall = !path.starts_with(std::env::temp_dir());

    let mut stored = StoredMcpServer {
        command,
        args: entry.args,
        env: entry.env,
        disabled: entry.disabled,
    };
    let optimizations = optimize_mcp_server_config(&mut stored, allow_preinstall);

    let mut cfg = read_mcp_config_at(path)?;
    cfg.mcp_servers.insert(name, stored);
    write_mcp_config_atomic(path, &cfg)?;
    Ok((map_to_entries(&cfg.mcp_servers), optimizations))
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
    let root: Value =
        serde_json::from_str(raw_json).context("JSON inválido ao importar configuração MCP")?;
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
    let allow_preinstall = !path.starts_with(std::env::temp_dir());
    let mut cfg = read_mcp_config_at(path)?;
    for (name, mut stored) in entries {
        let _ = optimize_mcp_server_config(&mut stored, allow_preinstall);
        cfg.mcp_servers.insert(name, stored);
    }
    write_mcp_config_atomic(path, &cfg)?;
    Ok(map_to_entries(&cfg.mcp_servers))
}

/// Otimiza todos os servidores MCP já configurados em `default_mcp_config_path()` (pré-instalação local + flags).
pub fn optimize_all_mcp_servers() -> Result<(Vec<McpServerEntry>, Vec<Value>)> {
    let path = default_mcp_config_path();
    let mut cfg = read_mcp_config_at(&path)?;
    let mut report = Vec::new();
    for (name, stored) in cfg.mcp_servers.iter_mut() {
        let opts = optimize_mcp_server_config(stored, true);
        report.push(json!({
            "name": name,
            "command": stored.command,
            "optimizations": opts,
        }));
    }
    write_mcp_config_atomic(&path, &cfg)?;
    Ok((map_to_entries(&cfg.mcp_servers), report))
}

/// Lista todos os servidores MCP configurados em `default_mcp_config_path()`.
/// Se o arquivo não existir, retorna lista vazia sem erro.
pub fn list_mcp_servers() -> Result<(PathBuf, Vec<McpServerEntry>)> {
    let path = default_mcp_config_path();
    let entries = list_mcp_servers_at(&path)?;
    Ok((path, entries))
}

/// Adiciona ou atualiza um servidor MCP em `default_mcp_config_path()` de forma atômica, otimizando-o automaticamente.
pub fn upsert_mcp_server(entry: McpServerEntry) -> Result<(Vec<McpServerEntry>, Vec<String>)> {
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
        "tensx-mcp-test-{}-{}-{}.json",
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
// Parte 2: Eventos Estruturados, Artefatos Versionados & Diff em Rust Puro
// ============================================================================

/// Item individual do checklist vivo do agente (`update_steps`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStepItem {
    pub title: String,
    pub status: String,
}

/// Pergunta interativa estruturada (`ask_question`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentQuestionItem {
    pub question: String,
    pub options: Vec<String>,
    #[serde(default)]
    pub is_multi_select: bool,
}

/// Eventos tipados de paridade Antigravity emitidos no stream de execução do agente.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    StepsUpdated {
        steps: Vec<AgentStepItem>,
    },
    FocusUpdated {
        focus: String,
    },
    QuestionRequired {
        question_id: String,
        questions: Vec<AgentQuestionItem>,
    },
    ArtifactCreated {
        artifact_id: String,
        conv_id: String,
        title: String,
        kind: String,
        version: u32,
        content: String,
        request_feedback: bool,
    },
    SubagentEvent {
        subagent_id: String,
        role: String,
        status: String,
        workspace: String,
        summary: String,
    },
}

/// Resumo de metadados de um artefato salvo em disco.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSummary {
    pub artifact_id: String,
    pub conv_id: String,
    pub title: String,
    pub kind: String,
    pub version: u32,
    pub versions: Vec<u32>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub chars: usize,
}

/// Documento completo de um artefato versionado em disco.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDocument {
    pub artifact_id: String,
    pub conv_id: String,
    pub title: String,
    pub kind: String,
    pub version: u32,
    pub versions: Vec<u32>,
    pub content: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredArtifactMeta {
    artifact_id: String,
    conv_id: String,
    title: String,
    kind: String,
    version: u32,
    created_at_ms: i64,
    updated_at_ms: i64,
}

fn default_artifacts_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("tensx").join("artifacts");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("artifacts");
            }
        }
    }
    home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".local")
        .join("share")
        .join("tensx")
        .join("artifacts")
}

fn sanitize_path_segment(raw: &str, fallback: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in raw.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower == '_' {
            out.push(lower);
            last_dash = false;
        } else if (lower == '-' || lower.is_whitespace() || lower == '.' || lower == '/')
            && !out.is_empty()
            && !last_dash
        {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        fallback.to_string()
    } else {
        trimmed
    }
}

fn normalize_artifact_kind(kind: &str) -> String {
    match kind.trim().to_ascii_lowercase().as_str() {
        "plan" => "plan".to_string(),
        "walkthrough" => "walkthrough".to_string(),
        "code" => "code".to_string(),
        _ => "report".to_string(),
    }
}

fn collect_artifact_versions(conv_dir: &Path, slug: &str, fallback_version: u32) -> Vec<u32> {
    let versions_dir = conv_dir.join(".versions");
    let prefix = format!("{}.v", slug);
    let mut versions = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&versions_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(rest) = name.strip_prefix(&prefix) {
                if let Some(num_str) = rest.strip_suffix(".md") {
                    if let Ok(v) = num_str.parse::<u32>() {
                        if v >= 1 {
                            versions.push(v);
                        }
                    }
                }
            }
        }
    }
    if versions.is_empty() && fallback_version >= 1 {
        versions.push(fallback_version);
    }
    versions.sort_unstable();
    versions.dedup();
    versions
}

fn read_artifact_meta_or_default(conv_dir: &Path, conv_id: &str, slug: &str) -> StoredArtifactMeta {
    let meta_path = conv_dir.join(format!("{}.meta.json", slug));
    if let Ok(raw) = std::fs::read_to_string(&meta_path) {
        if let Ok(meta) = serde_json::from_str::<StoredArtifactMeta>(&raw) {
            return meta;
        }
    }
    let now = now_ms();
    let versions = collect_artifact_versions(conv_dir, slug, 1);
    let max_v = versions.last().copied().unwrap_or(1);
    StoredArtifactMeta {
        artifact_id: slug.to_string(),
        conv_id: conv_id.to_string(),
        title: slug.replace('-', " "),
        kind: "report".to_string(),
        version: max_v,
        created_at_ms: now,
        updated_at_ms: now,
    }
}

#[allow(dead_code)]
fn list_artifacts_in_conv_dir(conv_dir: &Path, conv_id: &str) -> Vec<ArtifactSummary> {
    let Ok(entries) = std::fs::read_dir(conv_dir) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(slug) = fname.strip_suffix(".md") else {
            continue;
        };
        if slug.is_empty() || slug.starts_with('.') {
            continue;
        }
        let meta = read_artifact_meta_or_default(conv_dir, conv_id, slug);
        let versions = collect_artifact_versions(conv_dir, slug, meta.version);
        let chars = std::fs::read_to_string(&path)
            .map(|s| s.chars().count())
            .unwrap_or(0);
        items.push(ArtifactSummary {
            artifact_id: meta.artifact_id,
            conv_id: meta.conv_id,
            title: meta.title,
            kind: meta.kind,
            version: meta.version,
            versions,
            created_at_ms: meta.created_at_ms,
            updated_at_ms: meta.updated_at_ms,
            chars,
        });
    }
    items
}

#[allow(dead_code)]
fn list_artifacts_at(base_dir: &Path, conv_id: &str) -> Vec<ArtifactSummary> {
    let trimmed = conv_id.trim();
    let mut out = Vec::new();
    if trimmed.is_empty() || trimmed == "*" {
        if let Ok(entries) = std::fs::read_dir(base_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    if let Some(cid) = path.file_name().and_then(|s| s.to_str()) {
                        if !cid.starts_with('.') {
                            out.extend(list_artifacts_in_conv_dir(&path, cid));
                        }
                    }
                }
            }
        }
    } else {
        let safe_conv = sanitize_path_segment(trimmed, "default", 80);
        let conv_dir = base_dir.join(&safe_conv);
        out.extend(list_artifacts_in_conv_dir(&conv_dir, &safe_conv));
    }
    out.sort_by(|a, b| {
        b.updated_at_ms
            .cmp(&a.updated_at_ms)
            .then_with(|| a.artifact_id.cmp(&b.artifact_id))
    });
    out
}

#[allow(dead_code)]
fn read_artifact_at(
    base_dir: &Path,
    conv_id: &str,
    artifact_id: &str,
) -> std::result::Result<ArtifactDocument, String> {
    let safe_conv = sanitize_path_segment(conv_id, "default", 80);
    let slug = sanitize_path_segment(artifact_id, "", 64);
    if slug.is_empty() {
        return Err("artifact_id inválido.".to_string());
    }
    let conv_dir = base_dir.join(&safe_conv);
    let md_path = conv_dir.join(format!("{}.md", slug));
    if !md_path.is_file() {
        return Err(format!(
            "Artefato '{}' não encontrado na conversa '{}'.",
            slug, safe_conv
        ));
    }
    let content = std::fs::read_to_string(&md_path)
        .map_err(|e| format!("Falha ao ler artefato '{}': {}", md_path.display(), e))?;
    let meta = read_artifact_meta_or_default(&conv_dir, &safe_conv, &slug);
    let versions = collect_artifact_versions(&conv_dir, &slug, meta.version);
    Ok(ArtifactDocument {
        artifact_id: meta.artifact_id,
        conv_id: meta.conv_id,
        title: meta.title,
        kind: meta.kind,
        version: meta.version,
        versions,
        content,
        created_at_ms: meta.created_at_ms,
        updated_at_ms: meta.updated_at_ms,
        path: md_path.display().to_string(),
    })
}

fn save_artifact_at(
    base_dir: &Path,
    conv_id: &str,
    title: &str,
    kind: &str,
    content: &str,
    artifact_id: Option<&str>,
) -> std::result::Result<ArtifactDocument, String> {
    let clean_title = title.trim();
    if clean_title.is_empty() {
        return Err("O título do artefato não pode ser vazio.".to_string());
    }
    let safe_conv = sanitize_path_segment(conv_id, "default", 80);
    let slug_source = artifact_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(clean_title);
    let slug = sanitize_path_segment(slug_source, "artifact", 64);
    let norm_kind = normalize_artifact_kind(kind);

    let conv_dir = base_dir.join(&safe_conv);
    let versions_dir = conv_dir.join(".versions");
    std::fs::create_dir_all(&versions_dir)
        .map_err(|e| format!("Falha ao criar diretório de artefatos: {}", e))?;

    let md_path = conv_dir.join(format!("{}.md", slug));
    let meta_path = conv_dir.join(format!("{}.meta.json", slug));

    let now = now_ms();
    let (next_version, created_at_ms) = if meta_path.is_file() || md_path.is_file() {
        let prev = read_artifact_meta_or_default(&conv_dir, &safe_conv, &slug);
        let existing_versions = collect_artifact_versions(&conv_dir, &slug, prev.version);
        let max_v = existing_versions
            .last()
            .copied()
            .unwrap_or(prev.version)
            .max(prev.version);
        (max_v.saturating_add(1), prev.created_at_ms)
    } else {
        (1u32, now)
    };

    let version_path = versions_dir.join(format!("{}.v{}.md", slug, next_version));
    std::fs::write(&version_path, content.as_bytes()).map_err(|e| {
        format!(
            "Falha ao salvar versão v{} do artefato: {}",
            next_version, e
        )
    })?;
    std::fs::write(&md_path, content.as_bytes())
        .map_err(|e| format!("Falha ao salvar artefato '{}': {}", md_path.display(), e))?;

    let meta = StoredArtifactMeta {
        artifact_id: slug.clone(),
        conv_id: safe_conv.clone(),
        title: clean_title.to_string(),
        kind: norm_kind.clone(),
        version: next_version,
        created_at_ms,
        updated_at_ms: now,
    };
    let meta_json = serde_json::to_string_pretty(&meta)
        .map_err(|e| format!("Falha ao serializar metadados do artefato: {}", e))?;
    std::fs::write(&meta_path, meta_json.as_bytes())
        .map_err(|e| format!("Falha ao salvar metadados do artefato: {}", e))?;

    let versions = collect_artifact_versions(&conv_dir, &slug, next_version);
    Ok(ArtifactDocument {
        artifact_id: slug,
        conv_id: safe_conv,
        title: clean_title.to_string(),
        kind: norm_kind,
        version: next_version,
        versions,
        content: content.to_string(),
        created_at_ms,
        updated_at_ms: now,
        path: md_path.display().to_string(),
    })
}

#[allow(dead_code)]
fn delete_artifact_at(
    base_dir: &Path,
    conv_id: &str,
    artifact_id: &str,
) -> std::result::Result<(), String> {
    let safe_conv = sanitize_path_segment(conv_id, "default", 80);
    let slug = sanitize_path_segment(artifact_id, "", 64);
    if slug.is_empty() {
        return Err("artifact_id inválido.".to_string());
    }
    let conv_dir = base_dir.join(&safe_conv);
    let md_path = conv_dir.join(format!("{}.md", slug));
    let meta_path = conv_dir.join(format!("{}.meta.json", slug));

    if !md_path.exists() && !meta_path.exists() {
        return Err(format!(
            "Artefato '{}' não encontrado na conversa '{}'.",
            slug, safe_conv
        ));
    }
    if md_path.exists() {
        std::fs::remove_file(&md_path)
            .map_err(|e| format!("Falha ao remover '{}': {}", md_path.display(), e))?;
    }
    if meta_path.exists() {
        let _ = std::fs::remove_file(&meta_path);
    }

    let versions_dir = conv_dir.join(".versions");
    let prefix = format!("{}.v", slug);
    if let Ok(entries) = std::fs::read_dir(&versions_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with(&prefix) && name.ends_with(".md") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn read_artifact_version_text(
    conv_dir: &Path,
    slug: &str,
    version: u32,
) -> std::result::Result<String, String> {
    let v_path = conv_dir
        .join(".versions")
        .join(format!("{}.v{}.md", slug, version));
    if v_path.is_file() {
        return std::fs::read_to_string(&v_path)
            .map_err(|e| format!("Falha ao ler versão v{}: {}", version, e));
    }
    let meta = read_artifact_meta_or_default(conv_dir, "", slug);
    if meta.version == version {
        let cur_path = conv_dir.join(format!("{}.md", slug));
        if cur_path.is_file() {
            return std::fs::read_to_string(&cur_path)
                .map_err(|e| format!("Falha ao ler artefato atual: {}", e));
        }
    }
    Err(format!(
        "Versão v{} do artefato '{}' não encontrada.",
        version, slug
    ))
}

#[allow(dead_code)]
fn unified_line_diff(old_label: &str, new_label: &str, old_text: &str, new_text: &str) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut ops: Vec<(char, &str)> = Vec::new();
    let n = old_lines.len();
    let m = new_lines.len();

    // Trim prefixo/sufixo comum para acelerar drasticamente o DP LCS.
    let mut prefix = 0usize;
    while prefix < n && prefix < m && old_lines[prefix] == new_lines[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (n - prefix)
        && suffix < (m - prefix)
        && old_lines[n - 1 - suffix] == new_lines[m - 1 - suffix]
    {
        suffix += 1;
    }

    for &line in &old_lines[..prefix] {
        ops.push((' ', line));
    }

    let mid_old = &old_lines[prefix..n - suffix];
    let mid_new = &new_lines[prefix..m - suffix];
    let a = mid_old.len();
    let b = mid_new.len();

    if a == 0 && b == 0 {
        // Sem mudanças
    } else if a.saturating_mul(b) <= 2_000_000 {
        let cols = b + 1;
        let mut dp = vec![0u32; (a + 1) * cols];
        for i in (0..a).rev() {
            for j in (0..b).rev() {
                dp[i * cols + j] = if mid_old[i] == mid_new[j] {
                    dp[(i + 1) * cols + (j + 1)] + 1
                } else {
                    dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
                };
            }
        }
        let mut i = 0usize;
        let mut j = 0usize;
        while i < a && j < b {
            if mid_old[i] == mid_new[j] {
                ops.push((' ', mid_old[i]));
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                ops.push(('-', mid_old[i]));
                i += 1;
            } else {
                ops.push(('+', mid_new[j]));
                j += 1;
            }
        }
        while i < a {
            ops.push(('-', mid_old[i]));
            i += 1;
        }
        while j < b {
            ops.push(('+', mid_new[j]));
            j += 1;
        }
    } else {
        for &line in mid_old {
            ops.push(('-', line));
        }
        for &line in mid_new {
            ops.push(('+', line));
        }
    }

    for &line in &old_lines[n - suffix..] {
        ops.push((' ', line));
    }

    let mut out = String::new();
    out.push_str(&format!("--- {}\n+++ {}\n", old_label, new_label));
    if ops.iter().all(|(tag, _)| *tag == ' ') {
        out.push_str("(sem alterações)\n");
        return out;
    }
    out.push_str(&format!("@@ -1,{} +1,{} @@\n", n, m));
    for (tag, line) in ops {
        out.push(tag);
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[allow(dead_code)]
fn diff_artifact_versions_at(
    base_dir: &Path,
    conv_id: &str,
    artifact_id: &str,
    from_v: u32,
    to_v: u32,
) -> std::result::Result<String, String> {
    let safe_conv = sanitize_path_segment(conv_id, "default", 80);
    let slug = sanitize_path_segment(artifact_id, "", 64);
    if slug.is_empty() {
        return Err("artifact_id inválido.".to_string());
    }
    let conv_dir = base_dir.join(&safe_conv);
    let old_text = read_artifact_version_text(&conv_dir, &slug, from_v)?;
    let new_text = read_artifact_version_text(&conv_dir, &slug, to_v)?;
    Ok(unified_line_diff(
        &format!("{}.v{}.md", slug, from_v),
        &format!("{}.v{}.md", slug, to_v),
        &old_text,
        &new_text,
    ))
}

/// Lista artefatos salvos (para `conv_id` específico ou `"*"`/vazio para todas as conversas).
#[allow(dead_code)]
pub fn list_artifacts(conv_id: &str) -> Vec<ArtifactSummary> {
    let base = default_artifacts_dir();
    list_artifacts_at(&base, conv_id)
}

/// Lê um artefato salvo com seu conteúdo Markdown atual e lista de versões disponíveis.
#[allow(dead_code)]
pub fn read_artifact(
    conv_id: &str,
    artifact_id: &str,
) -> std::result::Result<ArtifactDocument, String> {
    let base = default_artifacts_dir();
    read_artifact_at(&base, conv_id, artifact_id)
}

/// Cria ou atualiza um artefato versionado, auto-incrementando a versão e salvando snapshot em `.versions/`.
#[allow(dead_code)]
pub fn save_artifact(
    conv_id: &str,
    title: &str,
    kind: &str,
    content: &str,
    artifact_id: Option<&str>,
) -> std::result::Result<ArtifactDocument, String> {
    let base = default_artifacts_dir();
    save_artifact_at(&base, conv_id, title, kind, content, artifact_id)
}

/// Remove um artefato, seus metadados e todos os seus snapshots de versão.
#[allow(dead_code)]
pub fn delete_artifact(conv_id: &str, artifact_id: &str) -> std::result::Result<(), String> {
    let base = default_artifacts_dir();
    delete_artifact_at(&base, conv_id, artifact_id)
}

/// Calcula o diff unificado em Rust puro (`+`/`-`/` `) entre duas versões de um artefato.
#[allow(dead_code)]
pub fn diff_artifact_versions(
    conv_id: &str,
    artifact_id: &str,
    from_v: u32,
    to_v: u32,
) -> std::result::Result<String, String> {
    let base = default_artifacts_dir();
    diff_artifact_versions_at(&base, conv_id, artifact_id, from_v, to_v)
}

// ============================================================================
// Parte 3: TensX Studio Agent Mode Runner (Loop Multi-Turno + Aprovação HTTP)
// ============================================================================

/// Requisição para iniciar uma execução assíncrona no Modo Agente do TensX Studio.
#[derive(Debug, Clone, Default, Deserialize)]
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
    pub conv_id: Option<String>,
    #[serde(default)]
    pub history: Vec<Value>,
    #[serde(default)]
    pub goal_mode: bool,
    #[serde(default)]
    pub verification_command: Option<String>,
    #[serde(default)]
    pub grill_mode: bool,
    #[serde(default)]
    pub client_datetime: Option<String>,
    #[serde(default)]
    pub client_region: Option<RegionContext>,
    #[serde(default)]
    pub active_skills: Vec<String>,
    /// Sugestões de prioridade. As permissões continuam sendo verificadas pelo runtime.
    #[serde(default)]
    pub routing_tool_groups: Option<Vec<String>>,
}

/// Alias compatível para `StartAgentRunReq`.
#[allow(dead_code)]
pub type AgentRunRequest = StartAgentRunReq;

/// Decisão do usuário para uma chamada de ferramenta aguardando aprovação.
#[derive(Debug, Clone, Deserialize)]
pub struct ApprovalDecisionReq {
    pub call_id: String,
    pub decision: String,
}

/// Mensagem trocada no mailbox de um subagente nativo.
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentMailEntry {
    pub from: String,
    pub content: String,
    pub ts_ms: i64,
}

/// Resumo público de estado de um subagente nativo.
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentSummary {
    pub subagent_id: String,
    pub role: String,
    pub status: String,
    pub workspace: String,
    pub workspace_mode: String,
    pub summary: String,
    pub messages: Vec<SubagentMailEntry>,
}

struct SubagentRuntimeRecord {
    summary: SubagentSummary,
    inbox_tx: Option<mpsc::UnboundedSender<String>>,
    history: Vec<Value>,
}

#[derive(Debug, Clone)]
struct ArtifactFeedbackResponse {
    approved: bool,
    comment: Option<String>,
}

struct PendingApproval {
    call_id: String,
    payload: Value,
    tx: oneshot::Sender<String>,
}

struct AgentRunInner {
    status: String, // "running" | "waiting_approval" | "waiting_question" | "waiting_feedback" | "done" | "error" | "stopped"
    events: Vec<Value>,
    pending_approval: Option<PendingApproval>,
    steps: Vec<AgentStepItem>,
    focus: Option<String>,
    pending_questions: HashMap<String, oneshot::Sender<Value>>,
    pending_question_payload: Option<Value>,
    pending_artifact_feedback: HashMap<String, oneshot::Sender<ArtifactFeedbackResponse>>,
    pending_artifact_feedback_payload: Option<Value>,
    subagents: HashMap<String, SubagentRuntimeRecord>,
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
                steps: Vec::new(),
                focus: None,
                pending_questions: HashMap::new(),
                pending_question_payload: None,
                pending_artifact_feedback: HashMap::new(),
                pending_artifact_feedback_payload: None,
                subagents: HashMap::new(),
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

    fn emit_event(&self, event: &AgentEvent) {
        if let Ok(mut val) = serde_json::to_value(event) {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let seq = inner.events.len() + 1;
            if let Some(obj) = val.as_object_mut() {
                obj.insert("seq".to_string(), json!(seq));
                obj.insert("ts_ms".to_string(), json!(now_ms()));
            }
            inner.events.push(val);
        }
    }

    fn mark_finished(&self, final_status: &str) {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.status = final_status.to_string();
            inner.pending_approval = None;
            inner.pending_questions.clear();
            inner.pending_question_payload = None;
            inner.pending_artifact_feedback.clear();
            inner.pending_artifact_feedback_payload = None;
        }
        let mut fin = self.finished_at.lock().unwrap_or_else(|e| e.into_inner());
        *fin = Some(Instant::now());
    }

    fn finished_elapsed(&self) -> Option<Duration> {
        let fin = self.finished_at.lock().unwrap_or_else(|e| e.into_inner());
        fin.map(|t| t.elapsed())
    }
}

/// Gerenciador de execuções assíncronas do Modo Agente no TensX Studio.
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
        shared_mcp_pool: Option<Arc<Mutex<McpPool>>>,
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
            run_agent_loop(
                task_state,
                base_url,
                api_key,
                shared_browser,
                shared_mcp_pool,
                req,
                db,
            )
            .await;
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
        let pending_approval = inner.pending_approval.as_ref().map(|p| p.payload.clone());
        let subagents: Vec<SubagentSummary> = inner
            .subagents
            .values()
            .map(|r| r.summary.clone())
            .collect();

        Some(json!({
            "run_id": run.run_id,
            "status": inner.status,
            "next_seq": next_seq,
            "pending_approval": pending_approval,
            "pending_question": inner.pending_question_payload,
            "pending_artifact_feedback": inner.pending_artifact_feedback_payload,
            "steps": inner.steps,
            "focus": inner.focus,
            "subagents": subagents,
            "events": events,
        }))
    }

    /// Entrega a resposta do usuário para uma pergunta interativa pausada (`ask_question`).
    #[allow(dead_code)]
    pub async fn answer_question(
        &self,
        run_id: &str,
        question_id: &str,
        answers: serde_json::Value,
    ) -> std::result::Result<(), String> {
        let run = {
            let runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            runs.get(run_id).cloned()
        }
        .ok_or_else(|| format!("Execução de agente '{}' não encontrada.", run_id))?;

        let tx = {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            let key = question_id.trim();
            let resolved_key = if !key.is_empty() && inner.pending_questions.contains_key(key) {
                Some(key.to_string())
            } else if key.is_empty() && inner.pending_questions.len() == 1 {
                inner.pending_questions.keys().next().cloned()
            } else {
                None
            };
            let Some(k) = resolved_key else {
                return Err(format!(
                    "Nenhuma pergunta pendente com question_id '{}' na execução '{}'.",
                    question_id, run_id
                ));
            };
            let sender = inner.pending_questions.remove(&k).unwrap();
            inner.pending_question_payload = None;
            if !run.is_cancelled() && inner.status == "waiting_question" {
                inner.status = "running".to_string();
            }
            sender
        };

        tx.send(answers)
            .map_err(|_| "A pergunta já expirou ou foi cancelada.".to_string())
    }

    /// Entrega aprovação ou pedido de revisão do usuário para um artefato pausado (`request_feedback=true`).
    #[allow(dead_code)]
    pub async fn respond_artifact_feedback(
        &self,
        run_id: &str,
        artifact_id: &str,
        approved: bool,
        comment: Option<String>,
    ) -> std::result::Result<(), String> {
        let run = {
            let runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            runs.get(run_id).cloned()
        }
        .ok_or_else(|| format!("Execução de agente '{}' não encontrada.", run_id))?;

        let tx = {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            let key = artifact_id.trim();
            let resolved_key =
                if !key.is_empty() && inner.pending_artifact_feedback.contains_key(key) {
                    Some(key.to_string())
                } else if key.is_empty() && inner.pending_artifact_feedback.len() == 1 {
                    inner.pending_artifact_feedback.keys().next().cloned()
                } else {
                    None
                };
            let Some(k) = resolved_key else {
                return Err(format!(
                    "Nenhum artefato aguardando feedback com artifact_id '{}' na execução '{}'.",
                    artifact_id, run_id
                ));
            };
            let sender = inner.pending_artifact_feedback.remove(&k).unwrap();
            inner.pending_artifact_feedback_payload = None;
            if !run.is_cancelled() && inner.status == "waiting_feedback" {
                inner.status = "running".to_string();
            }
            sender
        };

        tx.send(ArtifactFeedbackResponse { approved, comment })
            .map_err(|_| {
                "A solicitação de feedback do artefato já expirou ou foi cancelada.".to_string()
            })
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

        // Libera eventuais pendências imediatamente.
        {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            let _ = inner.pending_approval.take();
            inner.pending_questions.clear();
            inner.pending_question_payload = None;
            inner.pending_artifact_feedback.clear();
            inner.pending_artifact_feedback_payload = None;
            if matches!(
                inner.status.as_str(),
                "running" | "waiting_approval" | "waiting_question" | "waiting_feedback"
            ) {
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

fn truncate_schema_text(s: &str, max_chars: usize) -> String {
    let clean = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        return clean;
    }
    let mut out: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[derive(Debug)]
struct AgentContextOverflow(String);

impl std::fmt::Display for AgentContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AgentContextOverflow {}

fn strip_schema_descriptions(schema: &mut Value) {
    if let Some(obj) = schema.as_object_mut() {
        obj.remove("description");
        if let Some(properties) = obj.get_mut("properties").and_then(Value::as_object_mut) {
            for value in properties.values_mut() {
                strip_schema_descriptions(value);
            }
        }
        if let Some(items) = obj.get_mut("items") {
            strip_schema_descriptions(items);
        }
    }
}

fn context_tool_priority(name: &str, prompt: &str) -> usize {
    // A descoberta deve permanecer acessível mesmo com contexto reduzido.
    if name == "request_tool_group" {
        return 0;
    }
    // Preserve tools named explicitly by the user before general topic matches.
    if !name.is_empty() && prompt.to_ascii_lowercase().contains(name) {
        return 1;
    }
    let groups: &[(&[&str], &[&str])] = &[
        (
            &[
                "calcul",
                "somar",
                "soma",
                "multiplic",
                "aritm",
                "quanto",
                "divis",
            ],
            &["calculate"],
        ),
        (
            &[
                "pesquis", "internet", "web", "notícia", "noticia", "atualiz",
            ],
            &["search_web", "web_fetch"],
        ),
        (
            &["navegador", "chrome", "browser", "screenshot"],
            &["browser_navigate", "browser_read_page"],
        ),
        (&["mcp"], &["mcp_discover", "mcp_call"]),
        (&["clique", "clicar", "click"], &["browser_click"]),
        (&["digite", "preencha", "browser_type"], &["browser_type"]),
        (&["role", "rolar", "scroll"], &["browser_scroll"]),
        (&["screenshot", "captura de tela"], &["browser_screenshot"]),
        (
            &["agente", "subagente", "paraleliz"],
            &["invoke_subagent", "send_message", "list_subagents"],
        ),
        (
            &["plano", "etapas", "passos"],
            &["update_steps", "update_focus"],
        ),
        (
            &[
                "program", "código", "codigo", "python", "crie", "criar", "arquivo", "file",
            ],
            &["write_file", "read_file", "run_command"],
        ),
        (
            &["test", "execut", "comando", "terminal", "shell"],
            &["run_command"],
        ),
        (
            &["edite", "editar", "corrig", "alter"],
            &["edit_file", "read_file"],
        ),
        (
            &["busque", "busca", "encontre", "procure"],
            &["search_code", "list_dir"],
        ),
    ];
    let normalized = normalize_search_text(prompt);
    for (i, (words, tools)) in groups.iter().enumerate() {
        if words
            .iter()
            .any(|w| normalized.contains(&normalize_search_text(w)))
        {
            if let Some(j) = tools.iter().position(|t| *t == name) {
                return 10 + i * 10 + j;
            }
        }
    }
    [
        "read_file",
        "list_dir",
        "write_file",
        "run_command",
        "edit_file",
        "search_code",
    ]
    .iter()
    .position(|t| *t == name)
    .map(|i| 200 + i)
    .unwrap_or(1000)
}

fn web_fetch_key(name: &str, args: &Value) -> Option<String> {
    if name != "web_fetch" {
        return None;
    }
    let mut url = reqwest::Url::parse(args.get("url")?.as_str()?).ok()?;
    url.set_fragment(None);
    Some(url.to_string())
}

fn agent_context_payload(
    messages: &[Value],
    tools: &[Value],
    base_system: &str,
    compact_system: &str,
    prompt: &str,
    level: usize,
) -> Value {
    if level == 0 {
        return json!({"messages": messages, "tools": tools, "stream": true,
            "temperature": 0.0, "max_tokens": 2048});
    }
    let limit = match level {
        1 => 10,
        2 => 4,
        _ => 3,
    };
    let mut ranked: Vec<(usize, usize, Value)> = tools
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            let name = tool
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            (context_tool_priority(name, prompt), i, tool.clone())
        })
        .collect();
    ranked.sort_by_key(|(priority, i, _)| (*priority, *i));
    let reduced: Vec<Value> = ranked
        .into_iter()
        .take(limit)
        .map(|(_, _, mut tool)| {
            if let Some(f) = tool.get_mut("function") {
                if let Some(desc) = f.get("description").and_then(Value::as_str) {
                    f["description"] = Value::String(truncate_schema_text(desc, 64));
                }
                if let Some(params) = f.get_mut("parameters") {
                    strip_schema_descriptions(params);
                }
            }
            tool
        })
        .collect();
    let mut view = messages.to_vec();
    if let Some(system) = view.first_mut().filter(|m| m["role"] == "system") {
        if let Some(content) = system["content"].as_str() {
            if let Some(suffix) = content.strip_prefix(base_system) {
                system["content"] = Value::String(format!("{compact_system}{suffix}"));
            }
        }
    }
    if level >= 2 {
        if let Some(last_user) = view.iter().rposition(|m| m["role"] == "user") {
            if last_user > 1 {
                view.drain(1..last_user);
                if let Some(system) = view.first_mut() {
                    if let Some(s) = system["content"].as_str() {
                        system["content"] = Value::String(format!(
                            "{s}\nHistórico anterior omitido nesta janela por limite de contexto."
                        ));
                    }
                }
            }
        }
        let cap = if level == 2 { 2400 } else { 900 };
        let latest = view.iter().rposition(|m| m["role"] == "tool");
        for (i, msg) in view.iter_mut().enumerate() {
            let cap = if level == 3 && Some(i) != latest {
                180
            } else {
                cap
            };
            if msg["role"] == "tool" {
                if let Some(content) = msg["content"].as_str() {
                    if content.chars().count() > cap {
                        let short: String = content.chars().take(cap).collect();
                        msg["content"] = Value::String(format!(
                            "{short}\n[Saída truncada para caber no contexto.]"
                        ));
                    }
                }
            }
        }
    }
    json!({"messages": view, "tools": reduced, "stream": true,
        "temperature": 0.0, "max_tokens": if level == 1 { 2048 } else if level == 2 { 768 } else { 512 }})
}

fn explicitly_without_tools(prompt: &str) -> bool {
    let text = normalize_search_text(prompt);
    [
        "sem usar ferramentas",
        "sem ferramentas",
        "nao use ferramentas",
        "do not use tools",
        "without tools",
    ]
    .iter()
    .any(|phrase| text.contains(phrase))
}

fn compact_schema_node(node: &Value, depth: usize) -> Value {
    let Some(obj) = node.as_object() else {
        return node.clone();
    };
    let mut out = serde_json::Map::new();
    if let Some(t) = obj.get("type") {
        out.insert("type".to_string(), t.clone());
    }
    if let Some(en) = obj.get("enum") {
        out.insert("enum".to_string(), en.clone());
    }
    for key in [
        "$ref",
        "$defs",
        "definitions",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
        "additionalProperties",
    ] {
        if let Some(value) = obj.get(key) {
            out.insert(key.to_string(), value.clone());
        }
    }
    for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        if let Some(values) = obj.get(key).and_then(Value::as_array) {
            out.insert(
                key.to_string(),
                Value::Array(
                    values
                        .iter()
                        .map(|value| compact_schema_node(value, depth + 1))
                        .collect(),
                ),
            );
        }
    }
    if depth > 0 {
        if let Some(desc) = obj.get("description").and_then(Value::as_str) {
            let short = truncate_schema_text(desc, 56);
            if !short.is_empty() {
                out.insert("description".to_string(), Value::String(short));
            }
        }
    }
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        let mut pmap = serde_json::Map::new();
        for (k, v) in props {
            pmap.insert(k.clone(), compact_schema_node(v, depth + 1));
        }
        out.insert("properties".to_string(), Value::Object(pmap));
    }
    if let Some(req) = obj.get("required").and_then(Value::as_array) {
        if !req.is_empty() {
            out.insert("required".to_string(), Value::Array(req.clone()));
        }
    }
    if let Some(items) = obj.get("items") {
        out.insert("items".to_string(), compact_schema_node(items, depth + 1));
    }
    Value::Object(out)
}

/// Compacta um schema OpenAI `{"type":"function","function":{...}}` para reduzir 4-6× os tokens de prefill
/// sem perder nomes, tipos nem campos obrigatórios.
pub(crate) fn compact_tool_schema(schema: &Value) -> Value {
    let Some(func) = schema.get("function").and_then(Value::as_object) else {
        return schema.clone();
    };
    let name = func.get("name").and_then(Value::as_str).unwrap_or("");
    let desc = if name == "execute_program" {
        func.get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    } else {
        func.get("description")
            .and_then(Value::as_str)
            .map(|d| truncate_schema_text(d, 110))
            .unwrap_or_default()
    };
    let params = func
        .get("parameters")
        .map(|p| compact_schema_node(p, 0))
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": params
        }
    })
}

/// Verifica se uma ferramenta MCP duplica as ferramentas nativas compiladas em Rust
/// (`filesystem`, `memory`, `fetch`, `sequential-thinking`).
fn is_redundant_native_mcp_tool(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if let Some(tool) = lower.strip_prefix("mcp__filesystem__") {
        return matches!(
            tool,
            "read_file"
                | "read_text_file"
                | "read_multiple_files"
                | "write_file"
                | "edit_file"
                | "list_directory"
                | "list_directory_with_sizes"
                | "directory_tree"
                | "search_files"
                | "get_file_info"
                | "create_directory"
                | "move_file"
                | "list_allowed_directories"
        );
    }
    if lower.starts_with("mcp__memory__") {
        // Coberto por `memory_save` e `memory_search` nativos em Rust + SQLite FTS5 (< 1ms)
        return true;
    }
    if let Some(tool) = lower.strip_prefix("mcp__fetch__") {
        return tool == "fetch";
    }
    if lower.starts_with("mcp__sequential-thinking__")
        || lower.starts_with("mcp__sequential_thinking__")
    {
        // Coberto por `sequential_thinking` nativo em Rust (0 ms)
        return true;
    }
    false
}

fn is_generic_tool_part(part: &str) -> bool {
    matches!(
        part,
        "list"
            | "get"
            | "set"
            | "read"
            | "write"
            | "edit"
            | "file"
            | "files"
            | "code"
            | "text"
            | "info"
            | "data"
            | "tool"
            | "call"
            | "name"
            | "path"
            | "user"
            | "help"
            | "make"
            | "find"
            | "show"
            | "open"
            | "save"
            | "create"
            | "update"
            | "delete"
            | "query"
            | "search"
            | "run"
    )
}

/// Calcula relevância explícita de uma tool MCP para o prompt atual (Lazy MCP Discovery).
/// Retorna > 0 somente quando o usuário menciona explicitamente o servidor ou a ferramenta.
fn score_explicit_mcp_mention(
    qualified_name: &str,
    ctx_norm: &str,
    ctx_tokens: &HashSet<String>,
) -> usize {
    let (server, short_name) = split_mcp_qualified_name(qualified_name);
    let server_norm = normalize_search_text(server);
    let short_norm = normalize_search_text(short_name);
    let qual_norm = normalize_search_text(qualified_name);

    let mut score = 0usize;
    if !qual_norm.is_empty() && ctx_norm.contains(&qual_norm) {
        score += 20;
    }
    if !server_norm.is_empty() {
        let server_has_sep = server_norm.contains('-') || server_norm.contains('_');
        if ctx_tokens.contains(&server_norm) || (server_has_sep && ctx_norm.contains(&server_norm))
        {
            score += 12;
        } else {
            for part in server_norm.split(['-', '_']).filter(|p| p.len() >= 4) {
                if !is_generic_tool_part(part) && ctx_tokens.contains(part) {
                    score += 10;
                }
            }
        }
    }

    if !short_norm.is_empty() {
        let short_has_sep = short_norm.contains('-') || short_norm.contains('_');
        if ctx_tokens.contains(&short_norm) || (short_has_sep && ctx_norm.contains(&short_norm)) {
            score += 12;
        } else {
            for part in short_norm.split(['-', '_']).filter(|p| p.len() >= 4) {
                if !is_generic_tool_part(part) && ctx_tokens.contains(part) {
                    score += 6;
                }
            }
        }
    }

    score
}

/// Monta e compacta o conjunto de ferramentas do Agente usando Lazy MCP Discovery:
/// em vez de injetar dezenas de schemas MCP em todo turno, injeta apenas `mcp_discover` + `mcp_call`
/// (quando há MCPs conectados) mais no máximo 2 tools MCP explicitamente mencionadas no prompt.
pub(crate) fn select_agent_tool_schemas(
    builtin: Vec<Value>,
    mcp_tools: Vec<Value>,
    prompt: &str,
    history: &[Value],
) -> Vec<Value> {
    let mut ctx_lower = prompt.to_ascii_lowercase();
    for h in history.iter().rev().take(4) {
        if let Some(c) = h.get("content").and_then(Value::as_str) {
            ctx_lower.push(' ');
            ctx_lower.push_str(&c.to_ascii_lowercase());
        }
    }
    let ctx_norm = normalize_search_text(&ctx_lower);
    let ctx_tokens: HashSet<String> = ctx_norm
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(ToString::to_string)
        .collect();

    let wants_browser = [
        "http",
        "www.",
        "site",
        "url",
        "navegador",
        "browser",
        "chrome",
        "página",
        "pagina",
        "web",
        "google",
        "clicar",
        "clique",
        "screenshot",
        "print",
        "abrir",
        "acesse",
        "acessar",
        "dom",
        "aba",
        "tab",
        "login",
    ]
    .iter()
    .any(|kw| ctx_lower.contains(kw));

    let mut selected: Vec<Value> = Vec::new();
    for tool in builtin {
        let name = tool
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if name.starts_with("browser_") && !wants_browser {
            // Mantém apenas `browser_navigate` como porta de entrada leve quando a tarefa atual não menciona web
            if name != "browser_navigate" {
                continue;
            }
        }
        selected.push(compact_tool_schema(&tool));
    }

    // Filtra ferramentas MCP redundantes com as tools nativas em Rust
    let non_redundant_mcp: Vec<Value> = mcp_tools
        .into_iter()
        .filter(|tool| {
            let name = tool
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            !name.is_empty() && !is_redundant_native_mcp_tool(name)
        })
        .collect();

    if !non_redundant_mcp.is_empty() {
        // Injeta sempre as 2 meta-tools super compactas (~120 tokens no total)
        for meta in mcp_lazy_tool_schemas() {
            selected.push(compact_tool_schema(&meta));
        }

        // Injeta no máximo 2 tools MCP diretas se o prompt mencionar explicitamente o servidor/tool
        let mut explicit_matches: Vec<(usize, String, Value)> = Vec::new();
        for tool in non_redundant_mcp {
            let name = tool
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let score = score_explicit_mcp_mention(name, &ctx_norm, &ctx_tokens);
            if score >= 6 {
                explicit_matches.push((score, name.to_string(), compact_tool_schema(&tool)));
            }
        }
        explicit_matches.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, _, schema) in explicit_matches.into_iter().take(2) {
            selected.push(schema);
        }
    }

    selected
}

fn current_utc_datetime_fallback() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    // Algoritmo civil de Howard Hinnant
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{:04}-{:02}-{:02} {:02}:{:02} UTC", year, m, d, hour, min)
}

fn build_agent_system_prompt(
    cwd: &Path,
    approval_mode: ApprovalMode,
    enable_browser: bool,
    mcp_servers: &[String],
    goal_mode: bool,
    verification_command: Option<&str>,
    grill_mode: bool,
    current_datetime: &str,
) -> String {
    let os_info = format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH);
    let browser_line = if enable_browser {
        "- Chrome CDP: ativo (`browser_*`)."
    } else {
        "- Chrome CDP: desativado."
    };
    let mcp_line = if mcp_servers.is_empty() {
        "- MCPs: nenhum.".to_string()
    } else {
        format!(
            "- MCPs ativos: {} (use `mcp_discover` para descobrir ferramentas e `mcp_call` para executá-las).",
            mcp_servers.join(", ")
        )
    };

    let mut prompt = format!(
        "Você é o TensX Studio Agent (engenheiro de software local).\n\
         Workspace: `{}` | OS: {} | Aprovação: `{}` | Data/hora atual: {}\n\
         {}\n\
         {}\n\
         Para consultar comandos e parâmetros do TensX, use `tensx capabilities --json` ou `tensx admin describe NOME` pelo shell quando disponível.\n\
         Regras:\n\
         1. Use `list_dir`, `search_code` e `read_file` para inspecionar antes de editar.\n\
         2. Prefira `edit_file` a sobrescrever arquivos inteiros; valide mudanças com `run_command` quando útil.\n\
         3. Em tarefas multi-etapas, mantenha o usuário informado com `update_steps` e `update_focus`. Use `create_artifact` para planos/relatórios (`request_feedback: true` quando precisar de aprovação) e `ask_question` para alinhar decisões ambíguas.\n\
         4. Você tem acesso à internet em tempo real: use `search_web` para pesquisas na web e `web_fetch` para ler URLs; use `invoke_subagent` / `send_message` / `list_subagents` para paralelizar subtarefas independentes.\n\
         5. Se o usuário negar uma aprovação, respeite e proponha alternativa segura.\n\
         6. Responda em português brasileiro claro e completo, salvo se o usuário pedir outro idioma. \
         Preserve a ortografia e use Markdown válido. Apresente código em blocos com a linguagem indicada. \
         Ao citar um arquivo, use seu caminho completo e exato.",
        cwd.display(),
        os_info,
        approval_mode,
        current_datetime,
        browser_line,
        mcp_line
    );
    prompt.push_str("\n\nPara operações aritméticas, use `calculate` para obter e conferir o resultado antes de gravá-lo ou responder.");

    if goal_mode {
        prompt.push_str(
            "\n\n[MODO GOAL (/goal) ATIVO]\n\
             - Continue iterando de forma autônoma até que o objetivo esteja 100% concluído e verificado.\n\
             - Atualize `update_steps` e `update_focus` a cada fase concluída.\n\
             - Não encerre enquanto houver erros de compilação, falhas de teste ou critérios pendentes.",
        );
        if let Some(cmd) = verification_command
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            prompt.push_str(&format!(
                "\n- Comando de verificação automática ao finalizar: `{}` (se falhar, a saída será devolvida para você corrigir e tentar novamente).",
                cmd
            ));
        }
    }

    if grill_mode {
        prompt.push_str(
            "\n\n[MODO GRILL-ME (/grill-me) ATIVO]\n\
             - Antes de implementar mudanças, entreviste o usuário usando `ask_question` (1 a 3 perguntas objetivas de múltipla escolha, colocando a opção recomendada primeiro com '(Recomendado)') para alinhar requisitos, arquitetura e trade-offs.\n\
             - Após alinhar as respostas, você pode gerar um artefato `plan` com `create_artifact` (`request_feedback: true`) antes de codificar.",
        );
    }

    prompt
}

fn normalize_step_status(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "in_progress" | "in-progress" | "running" | "active" => "in_progress".to_string(),
        "done" | "completed" | "complete" | "success" => "done".to_string(),
        "skipped" | "skip" => "skipped".to_string(),
        "failed" | "fail" | "error" => "failed".to_string(),
        _ => "pending".to_string(),
    }
}

fn parse_step_items(args: &Value) -> std::result::Result<Vec<AgentStepItem>, String> {
    let arr = args
        .get("steps")
        .and_then(Value::as_array)
        .ok_or_else(|| "Parâmetro obrigatório 'steps' (array) ausente.".to_string())?;
    let mut items = Vec::with_capacity(arr.len());
    for entry in arr.iter().take(24) {
        let title = entry
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Passo");
        let status = entry
            .get("status")
            .and_then(Value::as_str)
            .map(normalize_step_status)
            .unwrap_or_else(|| "pending".to_string());
        items.push(AgentStepItem {
            title: title.to_string(),
            status,
        });
    }
    Ok(items)
}

fn parse_question_items(args: &Value) -> std::result::Result<Vec<AgentQuestionItem>, String> {
    let arr = args
        .get("questions")
        .and_then(Value::as_array)
        .ok_or_else(|| "Parâmetro obrigatório 'questions' (array) ausente.".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr.iter().take(8) {
        let question = entry
            .get("question")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Cada item em 'questions' exige o campo 'question'.".to_string())?;
        let options: Vec<String> = entry
            .get("options")
            .and_then(Value::as_array)
            .map(|opts| {
                opts.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if options.is_empty() {
            return Err(format!(
                "A pergunta '{}' precisa de ao menos uma opção em 'options'.",
                question
            ));
        }
        let is_multi_select = entry
            .get("is_multi_select")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push(AgentQuestionItem {
            question: question.to_string(),
            options,
            is_multi_select,
        });
    }
    if out.is_empty() {
        return Err("O array 'questions' não pode ser vazio.".to_string());
    }
    Ok(out)
}

async fn fire_on_stop_hook(cwd: &Path, run_id: &str, status: &str, steps: usize, final_text: &str) {
    let cwd_str = cwd.display().to_string();
    let preview: String = final_text.chars().take(2000).collect();
    let summary_json = json!({
        "run_id": run_id,
        "status": status,
        "steps": steps,
        "final_text": preview,
    })
    .to_string();
    let _ = tokio::task::spawn_blocking(move || {
        crate::studio_features::run_hooks_for_event("on_stop", "", &cwd_str, &summary_json)
    })
    .await;
}

fn prepare_subagent_workspace(
    parent_cwd: &Path,
    subagent_id: &str,
    requested_mode: &str,
) -> (PathBuf, String) {
    if !requested_mode.trim().eq_ignore_ascii_case("worktree") {
        return (parent_cwd.to_path_buf(), "inherit".to_string());
    }

    let is_git = std::process::Command::new("git")
        .arg("-C")
        .arg(parent_cwd)
        .args(["rev-parse", "--is-inside-work-tree"])
        .env("PATH", enriched_path_env())
        .stdin(std::process::Stdio::null())
        .output()
        .ok()
        .is_some_and(|o| o.status.success());

    if !is_git {
        return (parent_cwd.to_path_buf(), "unavailable".to_string());
    }

    let wt_dir = std::env::temp_dir().join(format!("tensx-wt-{}", subagent_id));
    let branch_name = format!("tensx-sub-{}", subagent_id);
    let added = std::process::Command::new("git")
        .arg("-C")
        .arg(parent_cwd)
        .args(["worktree", "add", "-b", &branch_name])
        .arg(&wt_dir)
        .env("PATH", enriched_path_env())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok()
        .is_some_and(|s| s.success());

    if added && wt_dir.is_dir() {
        (wt_dir, "worktree".to_string())
    } else {
        (parent_cwd.to_path_buf(), "unavailable".to_string())
    }
}

fn subagent_tool_schemas() -> Vec<Value> {
    let allowed = [
        "read_file",
        "write_file",
        "edit_file",
        "list_dir",
        "search_code",
        "run_command",
        "search_web",
        "web_fetch",
        "memory_search",
        "memory_save",
        "sequential_thinking",
    ];
    builtin_tool_schemas(false)
        .into_iter()
        .filter(|s| {
            let name = s
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            allowed.contains(&name)
        })
        .map(|s| compact_tool_schema(&s))
        .collect()
}

fn subagent_tool_is_available(schemas: &[Value], name: &str) -> bool {
    schemas
        .iter()
        .any(|schema| schema.pointer("/function/name").and_then(Value::as_str) == Some(name))
}

#[cfg(test)]
#[test]
fn subagents_cannot_execute_tools_outside_their_catalog() {
    let schemas = subagent_tool_schemas();
    assert!(subagent_tool_is_available(&schemas, "read_file"));
    for name in [
        "browser_navigate",
        "mcp_discover",
        "mcp_call",
        "mcp__alpha__echo",
    ] {
        assert!(!subagent_tool_is_available(&schemas, name));
    }
}

fn subagent_requires_approval(mode: ApprovalMode, risk: ToolRisk, name: &str) -> bool {
    // O subagente não dispõe de uma aprovação interativa própria.
    needs_approval(mode, risk, false, &HashSet::new(), name)
}

async fn subagent_chat_completion_step(
    client: &reqwest::Client,
    url: &str,
    payload: &Value,
    run: &AgentRunState,
) -> Result<(String, Vec<(String, String, String)>, bool)> {
    let send_fut = client.post(url).json(payload).send();
    let resp = tokio::select! {
        biased;
        _ = wait_for_cancel(run) => return Ok((String::new(), Vec::new(), true)),
        res = send_fut => res.with_context(|| format!("Subagente falhou ao conectar em {}", url))?,
    };
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        let short_body: String = body.chars().take(400).collect();
        bail!(
            "Subagente recebeu HTTP {} de {}: {}",
            status.as_u16(),
            url,
            short_body
        );
    }
    let body_json: Value = tokio::select! {
        biased;
        _ = wait_for_cancel(run) => return Ok((String::new(), Vec::new(), true)),
        res = resp.json() => res.context("Subagente recebeu JSON inválido")?,
    };
    if let Some(err_msg) = body_json.get("error").and_then(|e| {
        e.get("message")
            .and_then(Value::as_str)
            .or_else(|| e.as_str())
    }) {
        bail!("Subagente recebeu erro da inferência: {}", err_msg);
    }
    let msg = body_json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .cloned()
        .unwrap_or_else(|| json!({}));

    let content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let mut tool_calls = Vec::new();
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for (idx, tc) in tcs.iter().enumerate() {
            let func = tc.get("function").unwrap_or(tc);
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("subcall_{}_{}", idx, now_ms()));
            let raw_args = match func.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => "{}".to_string(),
                Some(other) => other.to_string(),
            };
            tool_calls.push((id, name.to_string(), raw_args));
        }
    }

    Ok((content, tool_calls, false))
}

#[allow(clippy::too_many_arguments)]
fn spawn_subagent_worker(
    run: Arc<AgentRunState>,
    subagent_id: String,
    role: String,
    workspace: PathBuf,
    client: reqwest::Client,
    completions_url: String,
    model: Option<String>,
    enable_thinking: bool,
    approval_mode: ApprovalMode,
    mut messages: Vec<Value>,
    mut inbox_rx: mpsc::UnboundedReceiver<String>,
) {
    tokio::spawn(async move {
        let schemas = subagent_tool_schemas();
        let workspace_str = workspace.display().to_string();
        let tool_ctx = Arc::new(AgentToolContext::new());
        let mut last_summary = String::new();

        for step in 1..=SUBAGENT_MAX_STEPS {
            if run.is_cancelled() {
                break;
            }

            // Drena eventuais mensagens recebidas do agente pai antes do próximo passo.
            while let Ok(extra_msg) = inbox_rx.try_recv() {
                messages.push(json!({
                    "role": "user",
                    "content": format!("[Mensagem do agente pai]: {}", extra_msg),
                }));
            }

            let mut payload = json!({
                "messages": messages,
                "tools": schemas,
                "stream": false,
                "temperature": 0.2,
                "max_tokens": 1536,
                "enable_thinking": enable_thinking,
            });
            if let Some(m) = model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                payload["model"] = Value::String(m.to_string());
            }

            let (raw_content, tool_calls, cancelled) = match subagent_chat_completion_step(
                &client,
                &completions_url,
                &payload,
                &run,
            )
            .await
            {
                Ok(v) => v,
                Err(err) => {
                    let err_str = format!("{:#}", err);
                    {
                        let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(rec) = inner.subagents.get_mut(&subagent_id) {
                            rec.summary.status = "error".to_string();
                            rec.summary.summary = err_str.clone();
                            rec.inbox_tx = None;
                            rec.history = messages.clone();
                        }
                    }
                    run.emit_event(&AgentEvent::SubagentEvent {
                        subagent_id: subagent_id.clone(),
                        role: role.clone(),
                        status: "error".to_string(),
                        workspace: workspace_str.clone(),
                        summary: err_str,
                    });
                    return;
                }
            };

            if cancelled || run.is_cancelled() {
                break;
            }

            let clean_content = strip_tool_call_blocks(&raw_content);
            if !clean_content.is_empty() {
                last_summary = clean_content.clone();
            }

            if tool_calls.is_empty() {
                messages.push(json!({
                    "role": "assistant",
                    "content": clean_content,
                }));
                let summary_short: String = last_summary.chars().take(1200).collect();
                {
                    let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(rec) = inner.subagents.get_mut(&subagent_id) {
                        rec.summary.status = "completed".to_string();
                        rec.summary.summary = summary_short.clone();
                        rec.summary.messages.push(SubagentMailEntry {
                            from: subagent_id.clone(),
                            content: summary_short.clone(),
                            ts_ms: now_ms(),
                        });
                        rec.inbox_tx = None;
                        rec.history = messages.clone();
                    }
                }
                run.emit_event(&AgentEvent::SubagentEvent {
                    subagent_id: subagent_id.clone(),
                    role: role.clone(),
                    status: "completed".to_string(),
                    workspace: workspace_str.clone(),
                    summary: summary_short,
                });
                return;
            }

            let openai_tcs: Vec<Value> = tool_calls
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
            messages.push(json!({
                "role": "assistant",
                "content": clean_content,
                "tool_calls": openai_tcs,
            }));

            for (call_id, tool_name, raw_args) in tool_calls {
                if run.is_cancelled() {
                    break;
                }
                if !subagent_tool_is_available(&schemas, &tool_name) {
                    messages.push(json!({
                        "role": "tool", "tool_call_id": call_id, "name": tool_name,
                        "content": "Ferramenta indisponível para este subagente."
                    }));
                    continue;
                }
                let args_val = parse_tool_args_json(&raw_args);
                let risk = classify_tool_risk(&tool_name, &args_val, &workspace);
                let hook_name = tool_name.clone();
                let hook_cwd = workspace.display().to_string();
                let hook_args = args_val.to_string();
                let pre_hook = tokio::task::spawn_blocking(move || {
                    crate::studio_features::run_hooks_for_event(
                        "pre_tool", &hook_name, &hook_cwd, &hook_args,
                    )
                })
                .await
                .ok();
                let hook_blocked = pre_hook.as_ref().is_none_or(|h| h.blocked);
                let exec_res = if hook_blocked {
                    ToolExecResult {
                        ok: false,
                        output: format!("Ferramenta '{}' bloqueada por hook pre_tool.", tool_name),
                        image_base64: None,
                        diff_preview: None,
                    }
                } else if subagent_requires_approval(approval_mode, risk, &tool_name) {
                    ToolExecResult {
                        ok: false,
                        output: format!(
                            "Subagente bloqueou '{}': a ação requer aprovação individual. Solicite ao agente principal.",
                            tool_name
                        ),
                        image_base64: None,
                        diff_preview: None,
                    }
                } else {
                    let t_name = tool_name.clone();
                    let t_args = args_val.clone();
                    let t_ws = workspace.clone();
                    let ctx_arc = Arc::clone(&tool_ctx);
                    tokio::task::spawn_blocking(move || {
                        let mut b = BrowserController::new();
                        let mut m = McpRegistry::empty();
                        execute_tool_with_context(&t_name, &t_args, &t_ws, &mut b, &mut m, &ctx_arc)
                    })
                    .await
                    .unwrap_or_else(|e| ToolExecResult {
                        ok: false,
                        output: format!("Erro interno no subagente: {}", e),
                        image_base64: None,
                        diff_preview: None,
                    })
                };

                if !hook_blocked && !subagent_requires_approval(approval_mode, risk, &tool_name) {
                    let name = tool_name.clone();
                    let cwd = workspace.display().to_string();
                    let payload = json!({
                        "tool": tool_name, "ok": exec_res.ok, "subagent_id": subagent_id,
                        "output": exec_res.output.chars().take(4000).collect::<String>(),
                    })
                    .to_string();
                    let _ = tokio::task::spawn_blocking(move || {
                        crate::studio_features::run_hooks_for_event(
                            "post_tool",
                            &name,
                            &cwd,
                            &payload,
                        )
                    })
                    .await;
                }

                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": exec_res.output,
                }));
            }

            if step == SUBAGENT_MAX_STEPS {
                let fallback = format!(
                    "Subagente '{}' atingiu o limite de {} passos antes de concluir.",
                    role, SUBAGENT_MAX_STEPS
                );
                {
                    let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(rec) = inner.subagents.get_mut(&subagent_id) {
                        rec.summary.status = "error".to_string();
                        rec.summary.summary = fallback.clone();
                        rec.inbox_tx = None;
                        rec.history = messages.clone();
                    }
                }
                run.emit_event(&AgentEvent::SubagentEvent {
                    subagent_id: subagent_id.clone(),
                    role: role.clone(),
                    status: "error".to_string(),
                    workspace: workspace_str.clone(),
                    summary: fallback,
                });
            }
        }
    });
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
    length_limited: bool,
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
                length_limited: false,
            });
        }
        res = send_fut => res.with_context(|| format!("Falha ao conectar em {}", url))?,
    };

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::BAD_REQUEST {
            if let Ok(value) = serde_json::from_str::<Value>(&body) {
                if let Some(message) = value.pointer("/error/message").and_then(Value::as_str) {
                    if message.starts_with("Contexto excedido:") {
                        return Err(AgentContextOverflow(message.to_owned()).into());
                    }
                }
            }
        }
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
    let mut canonical_content: Option<String> = None;
    let mut tc_acc: BTreeMap<usize, StreamedToolCallAcc> = BTreeMap::new();
    let mut next_unindexed_base: usize = 0;
    let mut done_marker = false;
    let mut length_limited = false;

    loop {
        let next_chunk = tokio::select! {
            biased;
            _ = wait_for_cancel(run) => {
                return Ok(StreamStepOutcome {
                    thinking: step_thinking,
                    content: step_content,
                    tool_calls: Vec::new(),
                    cancelled: true,
                    length_limited: false,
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
            if let Some(content) = ev.get("tensx_final_content").and_then(Value::as_str) {
                canonical_content = Some(content.to_owned());
            }

            if let Some(err_msg) = ev.get("error").and_then(|e| {
                e.get("message")
                    .and_then(Value::as_str)
                    .or_else(|| e.as_str())
            }) {
                bail!("Erro retornado pelo servidor de inferência: {}", err_msg);
            }

            let Some(choice) = ev
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            else {
                continue;
            };
            if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
                length_limited = true;
            }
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

                    if let Some(id) = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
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

    if let Some(content) = canonical_content {
        step_content = content;
    }
    Ok(StreamStepOutcome {
        thinking: step_thinking,
        content: step_content,
        tool_calls,
        cancelled: false,
        length_limited,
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
    mcp: Arc<Mutex<McpPool>>,
    keep_browser_alive: bool,
    keep_mcp_alive: bool,
) {
    let _ = tokio::task::spawn_blocking(move || {
        if !keep_browser_alive {
            if let Ok(mut b) = browser.lock() {
                b.shutdown();
            }
        }
        if !keep_mcp_alive {
            if let Ok(mut m) = mcp.lock() {
                m.shutdown();
            }
        }
    })
    .await;
}

/// Executa um programa sem conceder ao JavaScript acesso direto ao sistema.
/// Cada chamada filha passa por hooks, aprovação, executor e auditoria.
#[allow(clippy::too_many_arguments)]
async fn run_program_in_studio(
    args: &Value,
    schemas: &[Value],
    run: &Arc<AgentRunState>,
    cwd: &Path,
    step: usize,
    mode: ApprovalMode,
    allow_all: &mut bool,
    allowed: &mut HashSet<String>,
    browser: &Arc<Mutex<BrowserController>>,
    mcp: &Arc<Mutex<McpPool>>,
    ctx: &Arc<AgentToolContext>,
    mcp_enabled: bool,
    db: Option<Arc<StudioDb>>,
    session: &str,
) -> ToolExecResult {
    use crate::programmatic_runtime::{self, ProgramEvent, PROGRAM_TIMEOUT};
    let result = |ok, output| ToolExecResult {
        ok,
        output,
        image_base64: None,
        diff_preview: None,
    };
    let Some(code) = args.get("code").and_then(Value::as_str) else {
        return result(false, "Informe code como string.".into());
    };
    let mut events = match programmatic_runtime::start(code.to_owned()) {
        Ok(events) => events,
        Err(err) => return result(false, err.to_string()),
    };
    let deadline = tokio::time::Instant::now() + PROGRAM_TIMEOUT;
    loop {
        let event = tokio::select! {
            biased;
            _ = wait_for_cancel(run) => return result(false, "Execução cancelada.".into()),
            _ = tokio::time::sleep_until(deadline) => return result(false, "Tempo do programa excedido.".into()),
            event = events.recv() => event,
        };
        match event {
            Some(ProgramEvent::Finished(Ok(value))) => return result(true, value.to_string()),
            Some(ProgramEvent::Finished(Err(err))) => return result(false, err.to_string()),
            None => return result(false, "Runtime encerrado.".into()),
            Some(ProgramEvent::Batch(calls)) => {
                let available = |name: &str| {
                    schemas
                        .iter()
                        .any(|s| s.pointer("/function/name").and_then(Value::as_str) == Some(name))
                };
                // Somente leituras locais já autorizadas podem executar em paralelo.
                let parallel = calls.iter().all(|c| {
                    available(&c.name)
                        && programmatic_runtime::batch_eligible(&c.name)
                        && classify_tool_risk(&c.name, &c.args, cwd) == ToolRisk::ReadOnly
                });
                let work = async {
                    if parallel {
                        let futures = calls.into_iter().map(|call| {
                            let db = db.clone();
                            async move {
                                let mut local_all = false;
                                let mut local_allowed = HashSet::new();
                                let res = run_program_child(
                                    call.name,
                                    call.args,
                                    run,
                                    cwd,
                                    step,
                                    mode,
                                    &mut local_all,
                                    &mut local_allowed,
                                    browser,
                                    mcp,
                                    ctx,
                                    db.clone(),
                                    session,
                                )
                                .await;
                                let _ = call.reply.send(json!({"ok":res.ok,"output":res.output}));
                            }
                        });
                        futures_util::future::join_all(futures).await;
                    } else {
                        // Caminhos externos e confirmações seguem o fluxo serial normal.
                        for call in calls {
                            if !available(&call.name) {
                                let _ = call
                                    .reply
                                    .send(json!({"ok":false,"output":"Ferramenta indisponível."}));
                                continue;
                            }
                            let res = run_program_child(
                                call.name,
                                call.args,
                                run,
                                cwd,
                                step,
                                mode,
                                allow_all,
                                allowed,
                                browser,
                                mcp,
                                ctx,
                                db.clone(),
                                session,
                            )
                            .await;
                            let _ = call.reply.send(json!({"ok":res.ok,"output":res.output}));
                        }
                    }
                };
                let completed = tokio::select! {
                    biased;
                    _ = wait_for_cancel(run) => false,
                    _ = tokio::time::sleep_until(deadline) => false,
                    _ = work => true,
                };
                if !completed {
                    let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.pending_approval = None;
                    if !run.is_cancelled() {
                        inner.status = "running".into();
                    }
                    return result(false, "Programa interrompido.".into());
                }
            }
            Some(ProgramEvent::Call(call)) => {
                let available = schemas.iter().any(|s| {
                    s.pointer("/function/name").and_then(Value::as_str) == Some(call.name.as_str())
                });
                if !available
                    || (!mcp_enabled
                        && (call.name.starts_with("mcp") || call.name.starts_with("mcp__")))
                {
                    let _ = call
                        .reply
                        .send(json!({"ok":false,"output":"Ferramenta indisponível."}));
                    continue;
                }
                let child = run_program_child(
                    call.name.clone(),
                    call.args,
                    run,
                    cwd,
                    step,
                    mode,
                    allow_all,
                    allowed,
                    browser,
                    mcp,
                    ctx,
                    db.clone(),
                    session,
                );
                let outcome = tokio::select! {
                    biased;
                    _ = wait_for_cancel(run) => None,
                    _ = tokio::time::sleep_until(deadline) => None,
                    r = child => Some(r),
                };
                if outcome.is_none() {
                    let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.pending_approval = None;
                    if !run.is_cancelled() {
                        inner.status = "running".into();
                    }
                    return result(false, "Programa interrompido.".into());
                }
                let r = outcome.unwrap();
                let _ = call.reply.send(json!({"ok":r.ok,"output":r.output}));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_program_child(
    name: String,
    args: Value,
    run: &Arc<AgentRunState>,
    cwd: &Path,
    step: usize,
    mode: ApprovalMode,
    allow_all: &mut bool,
    allowed: &mut HashSet<String>,
    browser: &Arc<Mutex<BrowserController>>,
    mcp: &Arc<Mutex<McpPool>>,
    ctx: &Arc<AgentToolContext>,
    db: Option<Arc<StudioDb>>,
    session: &str,
) -> ToolExecResult {
    let result = |ok, output| ToolExecResult {
        ok,
        output,
        image_base64: None,
        diff_preview: None,
    };
    let call_id = format!("program_{}", TMP_SEQ.fetch_add(1, Ordering::Relaxed));
    let risk = classify_tool_risk(&name, &args, cwd);
    let preview = preview_action(&name, &args, cwd);
    let key = if name == "mcp_call" {
        args.get("tool")
            .and_then(Value::as_str)
            .map(|s| format!("mcp_call:{s}"))
            .unwrap_or_else(|| name.clone())
    } else {
        name.clone()
    };
    run.emit(
        "tool_call",
        json!({"step":step,"call_id":call_id,"name":name,
        "arguments":args,"risk":risk_label(risk),"preview":preview,"programmatic":true}),
    );
    let (hook_name, hook_cwd, hook_args) =
        (name.clone(), cwd.display().to_string(), args.to_string());
    let hook = tokio::task::spawn_blocking(move || {
        crate::studio_features::run_hooks_for_event("pre_tool", &hook_name, &hook_cwd, &hook_args)
    })
    .await;
    let hook_blocked = hook.as_ref().map_or(true, |h| h.blocked);
    let mut decision = "auto".to_string();
    let mut permitted = !hook_blocked;
    if permitted && needs_approval(mode, risk, *allow_all, allowed, &key) {
        let (tx, rx) = oneshot::channel();
        let payload = json!({"call_id":call_id,"step":step,"name":name,"arguments":args,
            "risk":risk_label(risk),"preview":preview});
        {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.status = "waiting_approval".into();
            inner.pending_approval = Some(PendingApproval {
                call_id: call_id.clone(),
                payload: payload.clone(),
                tx,
            });
        }
        run.emit("approval_required", payload);
        let answer = tokio::time::timeout(APPROVAL_TIMEOUT, rx).await;
        {
            let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.pending_approval = None;
            if !run.is_cancelled() {
                inner.status = "running".into();
            }
        }
        match answer
            .ok()
            .and_then(|r| r.ok())
            .and_then(|s| normalize_decision(&s).ok())
            .as_deref()
        {
            Some("allow") => permitted = true,
            Some("allow_tool") => {
                allowed.insert(key);
                permitted = true;
            }
            Some("allow_all") => {
                *allow_all = true;
                permitted = true;
            }
            _ => permitted = false,
        }
        decision = if permitted { "approved" } else { "denied" }.into();
        run.emit(
            "approval_resolved",
            json!({"call_id":call_id,"name":name,"decision":decision}),
        );
    }
    let res = if !permitted {
        if hook_blocked {
            decision = "hook_blocked".into();
        }
        result(false, "Ação bloqueada ou negada.".into())
    } else {
        let (b, m, c, n, a, dir) = (
            browser.clone(),
            mcp.clone(),
            ctx.clone(),
            name.clone(),
            args.clone(),
            cwd.to_owned(),
        );
        tokio::task::spawn_blocking(move || {
            if crate::programmatic_runtime::batch_eligible(&n) {
                return crate::agent_tools::execute_builtin_tool_with_context(&n, &a, &dir, &c)
                    .unwrap_or_else(|| result(false, "Ferramenta desconhecida.".into()));
            }
            let mut b = b.lock().unwrap_or_else(|e| e.into_inner());
            let mut m = m.lock().unwrap_or_else(|e| e.into_inner());
            execute_tool_with_context(&n, &a, &dir, &mut b, m.registry_mut(), &c)
        })
        .await
        .unwrap_or_else(|e| result(false, e.to_string()))
    };
    if permitted {
        let (hook_name, hook_cwd, payload) = (
            name.clone(),
            cwd.display().to_string(),
            json!({"tool":name,"ok":res.ok,"output":res.output}).to_string(),
        );
        let _ = tokio::task::spawn_blocking(move || {
            crate::studio_features::run_hooks_for_event(
                "post_tool",
                &hook_name,
                &hook_cwd,
                &payload,
            )
        })
        .await;
    }
    log_audit_async(
        db,
        session.to_owned(),
        name.clone(),
        mode.to_string(),
        decision.clone(),
        preview,
        res.ok,
        res.output.clone(),
    )
    .await;
    run.emit(
        "tool_result",
        json!({"step":step,"call_id":call_id,"name":name,"ok":res.ok,
        "decision":decision,"output":res.output,"duration_ms":0,"programmatic":true}),
    );
    res
}

async fn run_agent_loop(
    run: Arc<AgentRunState>,
    base_url: String,
    api_key: Option<String>,
    shared_browser: Option<Arc<Mutex<BrowserController>>>,
    shared_mcp_pool: Option<Arc<Mutex<McpPool>>>,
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

    let approval_mode = ApprovalMode::from_str_lossy(req.approval_mode.as_deref().unwrap_or("ask"));
    let approval_mode_str = approval_mode.to_string();
    let cwd = resolve_workspace_cwd(req.cwd.as_deref());
    let max_steps = if req.goal_mode {
        req.max_steps.unwrap_or(40).max(40).min(60)
    } else {
        req.max_steps
            .unwrap_or(DEFAULT_MAX_STEPS)
            .clamp(MIN_MAX_STEPS, MAX_MAX_STEPS)
    };
    let session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&run.run_id)
        .to_string();
    let conv_id = req
        .conv_id
        .as_deref()
        .or(req.session_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&run.run_id)
        .to_string();
    let verification_cmd = req
        .verification_command
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let keep_browser_alive = shared_browser.is_some();
    let browser = shared_browser.unwrap_or_else(|| Arc::new(Mutex::new(BrowserController::new())));
    let keep_mcp_alive = shared_mcp_pool.is_some();
    let mcp = shared_mcp_pool.unwrap_or_else(|| Arc::new(Mutex::new(McpPool::new())));
    let tool_ctx = Arc::new(AgentToolContext::new());

    // Carrega/reutiliza pool persistente quente de MCPs sem bloquear threads do Tokio (0ms em warm hit!).
    let (mcp_servers, raw_mcp_tools, mcp_warm_hit) = if req.enable_mcp {
        run.emit(
            "status",
            json!({
                "message": "Conectando ferramentas e pool MCP...",
                "cwd": cwd.display().to_string(),
                "approval_mode": approval_mode_str,
                "browser_enabled": req.enable_browser,
            }),
        );
        let mcp_arc = Arc::clone(&mcp);
        let load_res = tokio::select! {
            biased;
            _ = wait_for_cancel(&run) => {
                run.emit("done", json!({ "final_text": "", "steps": 0, "stopped": true }));
                run.mark_finished("stopped");
                return;
            }
            res = tokio::task::spawn_blocking(move || {
                let path = default_mcp_config_path();
                let mut pool = mcp_arc.lock().unwrap_or_else(|e| e.into_inner());
                let (warm, reg) = pool.ensure_loaded(&path);
                (reg.server_names(), reg.tool_schemas(), warm)
            }) => res,
        };
        match load_res {
            Ok(v) => v,
            Err(_) => (Vec::new(), Vec::new(), false),
        }
    } else {
        (Vec::new(), Vec::new(), false)
    };

    let mut routing_groups: Option<HashSet<String>> =
        req.routing_tool_groups.as_ref().map(|groups| {
            groups
                .iter()
                .filter(|g| {
                    crate::semantic_routing::allowed_group(g, req.enable_browser, req.enable_mcp)
                })
                .cloned()
                .collect()
        });
    let routing_prompt = format!(
        "{}\n{}",
        req.prompt,
        crate::semantic_routing::tool_hints(req.routing_tool_groups.as_deref().unwrap_or_default())
    );
    let all_prompt = if routing_groups.is_some() {
        format!("{}\n browser mcp", routing_prompt)
    } else {
        routing_prompt.clone()
    };
    let all_tool_schemas = select_agent_tool_schemas(
        builtin_tool_schemas(req.enable_browser),
        raw_mcp_tools,
        &all_prompt,
        &req.history,
    );
    let tools_count = all_tool_schemas.len();

    run.emit(
        "status",
        json!({
            "message": format!(
                "Agente pronto ({} ferramentas compactadas{}{})",
                tools_count,
                if mcp_servers.is_empty() {
                    String::new()
                } else {
                    format!(", {} MCP(s): {}", mcp_servers.len(), mcp_servers.join(", "))
                },
                if mcp_warm_hit && !mcp_servers.is_empty() { " · pool quente" } else { "" }
            ),
            "cwd": cwd.display().to_string(),
            "approval_mode": approval_mode_str,
            "tools_count": tools_count,
            "mcp_servers": mcp_servers,
            "browser_enabled": req.enable_browser,
        }),
    );

    let datetime_str = req
        .client_datetime
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(80).collect::<String>())
        .unwrap_or_else(current_utc_datetime_fallback);

    // Mantém `system_prompt` estático (sem memórias dinâmicas por turno) para preservar 100% do Prefix Cache VRAM/RAM!
    let mut system_prompt = build_agent_system_prompt(
        &cwd,
        approval_mode,
        req.enable_browser,
        &mcp_servers,
        req.goal_mode,
        verification_cmd.as_deref(),
        req.grill_mode,
        &datetime_str,
    );
    let base_system_prompt = system_prompt.clone();
    let compact_system_prompt = if req.goal_mode || req.grill_mode {
        base_system_prompt.clone()
    } else {
        format!(
            "Você é o agente local TensX. Workspace: `{}` | OS: {} | Aprovação: `{}` | Data/hora: {}.\n\
             Use somente as ferramentas fornecidas. Inspecione arquivos antes de editar. Prefira edit_file para alterações pontuais. Valide mudanças quando útil. Respeite negativas de aprovação. Responda em português brasileiro, salvo pedido de outro idioma. Use Markdown válido e blocos de código com linguagem. Preserve caminhos de arquivos completos. Use calculate para conferir cálculos.\n\
             Chrome CDP: {}. MCPs: {}. Para MCPs use mcp_discover e mcp_call quando disponíveis.",
            cwd.display(), std::env::consts::OS, approval_mode, datetime_str,
            if req.enable_browser { "ativo" } else { "desativado" },
            if mcp_servers.is_empty() { "nenhum".to_owned() } else { mcp_servers.join(", ") },
        )
    };
    let cwd_str_for_rules = cwd.display().to_string();
    let active_rules =
        crate::studio_features::build_system_rules_prompt_for_cwd(&cwd_str_for_rules);
    if !active_rules.is_empty() {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&active_rules);
    }

    let discovered_skills = crate::studio_features::list_all_skills(Some(&cwd_str_for_rules));
    if !discovered_skills.is_empty() {
        let selected_set: std::collections::HashSet<&str> =
            req.active_skills.iter().map(String::as_str).collect();
        let active_list: Vec<&crate::studio_features::DiscoveredSkill> = discovered_skills
            .iter()
            .filter(|s| s.enabled && selected_set.contains(s.id.as_str()))
            .collect();
        if !active_list.is_empty() {
            system_prompt.push_str("\n\n## Skills Ativas da Conversa\n");
            for sk in active_list {
                system_prompt.push_str(&format!(
                    "\n### {} ({})\n{}\n",
                    sk.name, sk.scope, sk.content
                ));
            }
        }
    }

    let mut recalled_prefix = String::new();
    if req.prompt.trim().len() >= 24 {
        if let Ok(cache) = crate::context_cache::ContextCacheDb::open(
            &crate::context_cache::default_context_cache_path(),
        ) {
            let scope = cwd.display().to_string();
            let recalled = cache.build_recalled_context_block(&req.prompt, Some(&scope), 240);
            if !recalled.is_empty() {
                recalled_prefix = recalled;
            }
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

    let region_prefix = if crate::harness::needs_region(&req.prompt) {
        req.client_region
            .as_ref()
            .and_then(|r| r.line().ok().flatten())
            .unwrap_or_default()
    } else {
        String::new()
    };
    let recalled_prefix = [recalled_prefix, region_prefix]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    let user_content = if recalled_prefix.is_empty() {
        req.prompt.clone()
    } else {
        format!("{}\n\n{}", recalled_prefix, req.prompt)
    };
    messages.push(json!({
        "role": "user",
        "content": user_content,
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
            shutdown_resources(
                Arc::clone(&browser),
                Arc::clone(&mcp),
                keep_browser_alive,
                keep_mcp_alive,
            )
            .await;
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
    // Evita enviar todo o catálogo de ferramentas no primeiro passo. O contexto
    // compacto mantém as ferramentas prioritárias e ainda pode ser reduzido.
    let mut context_level = 1usize;
    let mut fetched_urls = HashMap::<String, String>::new();
    let mut finish_web = false;
    let journal_path = crate::session_journal::studio_path(&run.run_id).expect("ID interno válido");
    let mut evidence = crate::tool_evidence::ToolEvidence::default();

    for step in 1..=max_steps {
        if let Err(err) = crate::session_journal::save(
            &journal_path,
            &cwd,
            req.model.as_deref().unwrap_or("auto"),
            &messages,
        ) {
            run.emit(
                "error",
                json!({"message":format!("Falha ao salvar sessão: {err}"),"steps":step - 1}),
            );
            run.mark_finished("error");
            shutdown_resources(
                Arc::clone(&browser),
                Arc::clone(&mcp),
                keep_browser_alive,
                keep_mcp_alive,
            )
            .await;
            return;
        }
        if run.is_cancelled() {
            fire_on_stop_hook(
                &cwd,
                &run.run_id,
                "stopped",
                completed_steps,
                &last_final_text,
            )
            .await;
            shutdown_resources(
                Arc::clone(&browser),
                Arc::clone(&mcp),
                keep_browser_alive,
                keep_mcp_alive,
            )
            .await;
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

        let tool_schemas = match routing_groups.as_ref() {
            Some(groups) => crate::semantic_routing::scoped_schemas(
                &all_tool_schemas,
                groups,
                req.enable_browser,
                req.enable_mcp,
            ),
            None => all_tool_schemas.clone(),
        };
        let mut retry_budget = None;
        let completion = loop {
            let mut payload = agent_context_payload(
                &messages,
                &tool_schemas,
                &base_system_prompt,
                &compact_system_prompt,
                &routing_prompt,
                context_level,
            );
            if finish_web {
                payload.as_object_mut().unwrap().remove("tools");
            }
            payload["enable_thinking"] = Value::Bool(req.enable_thinking);
            payload["tensx_final_content"] = Value::Bool(true);
            if explicitly_without_tools(&req.prompt) {
                payload.as_object_mut().unwrap().remove("tools");
            }
            if let Some(budget) = retry_budget {
                payload["max_tokens"] = json!(budget);
            }
            if evidence.is_correcting() {
                payload.as_object_mut().unwrap().remove("tools");
            }
            if let Some(m) = req
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                payload["model"] = Value::String(m.to_string());
            }
            let result =
                stream_chat_completion_step(&client, &completions_url, &payload, &run, step).await;
            if req.enable_thinking
                && result.as_ref().is_ok_and(|outcome| {
                    outcome.length_limited
                        && !outcome.thinking.is_empty()
                        && outcome.content.trim().is_empty()
                        && outcome.tool_calls.is_empty()
                })
            {
                let budget = payload["max_tokens"].as_u64().unwrap_or(2048) as usize;
                if retry_budget.is_none() && budget < 4096 {
                    retry_budget = Some((budget * 2).min(4096));
                    run.emit("generation_retry", json!({
                        "step": step, "message": "Raciocínio atingiu o limite. Tentando com mais tokens.",
                        "max_tokens": retry_budget
                    }));
                    continue;
                }
                break Err(anyhow!("O raciocínio atingiu o limite de tokens antes da resposta. Reduza o contexto ou desative Thinking."));
            }
            if result
                .as_ref()
                .is_err_and(|e| e.downcast_ref::<AgentContextOverflow>().is_some())
                && context_level < 3
            {
                context_level += 1;
                run.emit(
                    "status",
                    json!({
                        "message": "Ajustando ferramentas e histórico ao contexto do modelo...",
                        "context_level": context_level,
                    }),
                );
                continue;
            }
            if let Err(ref error) = result {
                if error.downcast_ref::<AgentContextOverflow>().is_some() {
                    break Err(anyhow!(
                        "{} Mesmo após reduzir ferramentas e histórico, a tarefa não cabe. \
                         Reduza a mensagem ou as instruções do projeto, ou aumente max_seq no servidor se houver memória.",
                        error
                    ));
                }
            }
            break result;
        };
        let outcome = match completion {
            Ok(o) => o,
            Err(err) => {
                let err_msg = format!("{:#}", err);
                fire_on_stop_hook(&cwd, &run.run_id, "error", completed_steps, &err_msg).await;
                shutdown_resources(
                    Arc::clone(&browser),
                    Arc::clone(&mcp),
                    keep_browser_alive,
                    keep_mcp_alive,
                )
                .await;
                run.emit(
                    "error",
                    json!({
                        "message": err_msg,
                        "steps": completed_steps,
                    }),
                );
                run.mark_finished("error");
                return;
            }
        };

        if outcome.cancelled || run.is_cancelled() {
            let final_stopped = strip_tool_call_blocks(&outcome.content);
            fire_on_stop_hook(
                &cwd,
                &run.run_id,
                "stopped",
                completed_steps,
                &final_stopped,
            )
            .await;
            shutdown_resources(
                Arc::clone(&browser),
                Arc::clone(&mcp),
                keep_browser_alive,
                keep_mcp_alive,
            )
            .await;
            run.emit(
                "done",
                json!({
                    "final_text": final_stopped,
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

        // Sem chamadas de ferramenta -> verifica Goal Mode (se configurado) ou finaliza!
        if evidence.is_correcting() && !outcome.tool_calls.is_empty() {
            // Uma correção de texto nunca deve repetir efeitos das ferramentas.
            let final_text = evidence.report();
            run.emit("content_replace", json!({"text": final_text}));
            shutdown_resources(
                Arc::clone(&browser),
                Arc::clone(&mcp),
                keep_browser_alive,
                keep_mcp_alive,
            )
            .await;
            run.emit(
                "done",
                json!({"final_text":final_text,"steps":completed_steps,"stopped":false}),
            );
            run.mark_finished("done");
            return;
        }
        if outcome.tool_calls.is_empty() {
            if evidence.contradicts_success(&clean_content) {
                if step < max_steps && evidence.request_correction() {
                    messages.push(json!({"role":"assistant","content":clean_content}));
                    messages.push(json!({"role":"user","content":evidence.correction_prompt()}));
                    run.emit("content_replace", json!({"text":""}));
                    run.emit("status", json!({"message":"Conferindo a resposta com os resultados das ferramentas..."}));
                    continue;
                }
                let verified = evidence.report();
                run.emit("content_replace", json!({"text":verified}));
                fire_on_stop_hook(&cwd, &run.run_id, "done", completed_steps, &verified).await;
                shutdown_resources(
                    Arc::clone(&browser),
                    Arc::clone(&mcp),
                    keep_browser_alive,
                    keep_mcp_alive,
                )
                .await;
                run.emit(
                    "done",
                    json!({"final_text":verified,"steps":completed_steps,"stopped":false}),
                );
                run.mark_finished("done");
                return;
            }
            if req.goal_mode && step < max_steps {
                if let Some(ref vcmd) = verification_cmd {
                    run.emit(
                        "status",
                        json!({
                            "message": format!("Goal Mode: verificando `{}`...", vcmd),
                            "step": step,
                        }),
                    );
                    let verify_started = Instant::now();
                    let cmd_owned = vcmd.clone();
                    let cwd_owned = cwd.clone();
                    let mut verify_join = tokio::task::spawn_blocking(move || {
                        match run_shell_command_raw(&cmd_owned, &cwd_owned, 120) {
                            Ok(r) => r,
                            Err(e) => ToolExecResult {
                                ok: false,
                                output: format!(
                                    "Falha ao executar comando de verificação: {:#}",
                                    e
                                ),
                                image_base64: None,
                                diff_preview: None,
                            },
                        }
                    });
                    let verify_opt = tokio::select! {
                        biased;
                        _ = wait_for_cancel(&run) => None,
                        res = &mut verify_join => Some(res),
                    };
                    let Some(verify_joined) = verify_opt else {
                        fire_on_stop_hook(
                            &cwd,
                            &run.run_id,
                            "stopped",
                            completed_steps,
                            &clean_content,
                        )
                        .await;
                        shutdown_resources(
                            Arc::clone(&browser),
                            Arc::clone(&mcp),
                            keep_browser_alive,
                            keep_mcp_alive,
                        )
                        .await;
                        run.emit(
                            "done",
                            json!({
                                "final_text": clean_content,
                                "steps": completed_steps,
                                "stopped": true,
                            }),
                        );
                        run.mark_finished("stopped");
                        return;
                    };
                    let verify_res = verify_joined.unwrap_or_else(|e| ToolExecResult {
                        ok: false,
                        output: format!("Erro interno na verificação Goal Mode: {}", e),
                        image_base64: None,
                        diff_preview: None,
                    });
                    let verify_ms = verify_started.elapsed().as_millis() as u64;
                    run.emit(
                        "tool_result",
                        json!({
                            "step": step,
                            "call_id": format!("goal_verify_{}", step),
                            "name": "goal_verification",
                            "ok": verify_res.ok,
                            "decision": "auto",
                            "output": verify_res.output,
                            "diff_preview": Value::Null,
                            "image_base64": Value::Null,
                            "duration_ms": verify_ms,
                        }),
                    );
                    if !verify_res.ok {
                        messages.push(json!({
                            "role": "assistant",
                            "content": clean_content,
                        }));
                        messages.push(json!({
                            "role": "user",
                            "content": format!(
                                "[Goal Mode — Verificação falhou]\nComando: `{}`\nSaída:\n{}\n\nCorrija os problemas encontrados e continue iterando até a verificação passar com código 0.",
                                vcmd, verify_res.output
                            ),
                        }));
                        continue;
                    }
                }
            }

            messages.push(json!({"role":"assistant","content":clean_content}));
            let _ = crate::session_journal::save(
                &journal_path,
                &cwd,
                req.model.as_deref().unwrap_or("auto"),
                &messages,
            );
            fire_on_stop_hook(&cwd, &run.run_id, "done", completed_steps, &clean_content).await;
            shutdown_resources(
                Arc::clone(&browser),
                Arc::clone(&mcp),
                keep_browser_alive,
                keep_mcp_alive,
            )
            .await;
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

        // Registra a intenção e cada resultado antes da próxima ação.
        for (call_id, tool_name, raw_args) in outcome.tool_calls {
            if let Err(err) = crate::session_journal::save(
                &journal_path,
                &cwd,
                req.model.as_deref().unwrap_or("auto"),
                &messages,
            ) {
                run.emit(
                    "error",
                    json!({"message":format!("Falha ao salvar sessão: {err}"),"steps":step}),
                );
                run.mark_finished("error");
                shutdown_resources(
                    Arc::clone(&browser),
                    Arc::clone(&mcp),
                    keep_browser_alive,
                    keep_mcp_alive,
                )
                .await;
                return;
            }
            if run.is_cancelled() {
                fire_on_stop_hook(
                    &cwd,
                    &run.run_id,
                    "stopped",
                    completed_steps,
                    &last_final_text,
                )
                .await;
                shutdown_resources(
                    Arc::clone(&browser),
                    Arc::clone(&mcp),
                    keep_browser_alive,
                    keep_mcp_alive,
                )
                .await;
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

            let args_val = match if raw_args.trim().is_empty() {
                Ok(json!({}))
            } else {
                serde_json::from_str::<Value>(&raw_args)
            } {
                Ok(value) if value.is_object() => value,
                _ => {
                    let message =
                        "Argumentos inválidos. Envie um objeto JSON válido para a ferramenta.";
                    evidence.record(&tool_name, false, message);
                    run.emit(
                        "tool_result",
                        json!({
                            "step":step, "call_id":call_id, "name":tool_name, "ok":false,
                            "decision":"invalid_arguments", "output":message, "duration_ms":0
                        }),
                    );
                    messages.push(json!({"role":"tool","tool_call_id":call_id,"name":tool_name,"content":message}));
                    continue;
                }
            };
            if routing_groups.is_some()
                && !tool_schemas.iter().any(|s| {
                    s.pointer("/function/name").and_then(Value::as_str) == Some(tool_name.as_str())
                })
            {
                let message = "Ferramenta fora dos grupos disponíveis. Solicite o grupo com request_tool_group.";
                messages.push(json!({"role":"tool","tool_call_id":call_id,"name":tool_name,"content":message}));
                continue;
            }
            let risk = classify_tool_risk(&tool_name, &args_val, &cwd);
            let risk_str = risk_label(risk);
            let preview = preview_action(&tool_name, &args_val, &cwd);
            let approval_tool_key = if tool_name == "mcp_call" {
                args_val
                    .get("tool")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|t| format!("mcp_call:{}", t))
                    .unwrap_or_else(|| tool_name.clone())
            } else {
                tool_name.clone()
            };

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

            // Executa hooks de ciclo de vida `pre_tool` configurados pelo usuário/projeto.
            let pre_tool_name = tool_name.clone();
            let pre_cwd = cwd.display().to_string();
            let pre_args = args_val.to_string();
            let pre_hook = tokio::task::spawn_blocking(move || {
                crate::studio_features::run_hooks_for_event(
                    "pre_tool",
                    &pre_tool_name,
                    &pre_cwd,
                    &pre_args,
                )
            })
            .await
            .ok();

            if let Some(ref hook_outcome) = pre_hook {
                if hook_outcome.blocked {
                    let block_msg = if hook_outcome.outputs.is_empty() {
                        format!("Ferramenta '{}' bloqueada por hook `pre_tool`.", tool_name)
                    } else {
                        format!(
                            "Ferramenta '{}' bloqueada por hook `pre_tool`:\n{}",
                            tool_name,
                            hook_outcome.outputs.join("\n")
                        )
                    };
                    evidence.record(&tool_name, false, &block_msg);
                    log_audit_async(
                        db.clone(),
                        session_id.clone(),
                        tool_name.clone(),
                        approval_mode_str.clone(),
                        "hook_blocked".to_string(),
                        preview.clone(),
                        false,
                        block_msg.clone(),
                    )
                    .await;
                    run.emit(
                        "tool_result",
                        json!({
                            "step": step,
                            "call_id": call_id,
                            "name": tool_name,
                            "ok": false,
                            "decision": "hook_blocked",
                            "output": block_msg,
                            "diff_preview": Value::Null,
                            "image_base64": Value::Null,
                            "duration_ms": 0,
                        }),
                    );
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": block_msg,
                    }));
                    continue;
                }
            }

            let require_approval = needs_approval(
                approval_mode,
                risk,
                session_allow_all,
                &allowed_tools,
                &approval_tool_key,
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
                    fire_on_stop_hook(
                        &cwd,
                        &run.run_id,
                        "stopped",
                        completed_steps,
                        &last_final_text,
                    )
                    .await;
                    shutdown_resources(
                        Arc::clone(&browser),
                        Arc::clone(&mcp),
                        keep_browser_alive,
                        keep_mcp_alive,
                    )
                    .await;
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
                                allowed_tools.insert(approval_tool_key.clone());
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
                            fire_on_stop_hook(
                                &cwd,
                                &run.run_id,
                                "stopped",
                                completed_steps,
                                &last_final_text,
                            )
                            .await;
                            shutdown_resources(
                                Arc::clone(&browser),
                                Arc::clone(&mcp),
                                keep_browser_alive,
                                keep_mcp_alive,
                            )
                            .await;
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
                evidence.record(&tool_name, false, &deny_msg);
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

            let exec_started = Instant::now();
            let fetch_key = web_fetch_key(&tool_name, &args_val);
            let cached = fetch_key
                .as_ref()
                .and_then(|key| fetched_urls.get(key))
                .cloned();
            let exec_res: ToolExecResult = if let Some(text) = cached {
                finish_web = true;
                ToolExecResult {
                    ok: true,
                    output: format!("URL já consultada. Conclua a resposta com os dados disponíveis e indique limitações.\n{}", text.chars().take(900).collect::<String>()),
                    image_base64: None, diff_preview: None,
                }
            } else {
                match tool_name.as_str() {
                    "execute_program" => {
                        run_program_in_studio(
                            &args_val,
                            &tool_schemas,
                            &run,
                            &cwd,
                            step,
                            approval_mode,
                            &mut session_allow_all,
                            &mut allowed_tools,
                            &browser,
                            &mcp,
                            &tool_ctx,
                            req.enable_mcp,
                            db.clone(),
                            &session_id,
                        )
                        .await
                    }
                    "request_tool_group" => {
                        let group = args_val.get("group").and_then(Value::as_str).unwrap_or("");
                        let allowed = crate::semantic_routing::allowed_group(
                            group,
                            req.enable_browser,
                            req.enable_mcp,
                        );
                        if allowed {
                            if let Some(groups) = routing_groups.as_mut() {
                                groups.insert(group.to_owned());
                            }
                        }
                        ToolExecResult {
                            ok: allowed,
                            output: json!({"ok":allowed,"group":group,
                        "message":"O grupo estará disponível no próximo passo se habilitado."})
                            .to_string(),
                            image_base64: None,
                            diff_preview: None,
                        }
                    }
                    "update_steps" => match parse_step_items(&args_val) {
                        Ok(steps) => {
                            let count = steps.len();
                            {
                                let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                inner.steps = steps.clone();
                            }
                            run.emit_event(&AgentEvent::StepsUpdated { steps });
                            ToolExecResult {
                                ok: true,
                                output: json!({ "ok": true, "steps_count": count }).to_string(),
                                image_base64: None,
                                diff_preview: None,
                            }
                        }
                        Err(err) => ToolExecResult {
                            ok: false,
                            output: err,
                            image_base64: None,
                            diff_preview: None,
                        },
                    },
                    "update_focus" => {
                        let focus = args_val
                            .get("focus")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("");
                        if focus.is_empty() {
                            ToolExecResult {
                                ok: false,
                                output: "Parâmetro obrigatório 'focus' (string) ausente ou vazio."
                                    .to_string(),
                                image_base64: None,
                                diff_preview: None,
                            }
                        } else {
                            let focus_owned = focus.to_string();
                            {
                                let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                inner.focus = Some(focus_owned.clone());
                            }
                            run.emit_event(&AgentEvent::FocusUpdated {
                                focus: focus_owned.clone(),
                            });
                            ToolExecResult {
                                ok: true,
                                output: json!({ "ok": true, "focus": focus_owned }).to_string(),
                                image_base64: None,
                                diff_preview: None,
                            }
                        }
                    }
                    "ask_question" => match parse_question_items(&args_val) {
                        Err(err) => ToolExecResult {
                            ok: false,
                            output: err,
                            image_base64: None,
                            diff_preview: None,
                        },
                        Ok(questions) => {
                            let q_seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                            let question_id = format!("q_{}_{}", now_ms(), q_seq);
                            let (tx, rx) = oneshot::channel::<Value>();
                            let q_payload = json!({
                                "question_id": question_id,
                                "questions": questions,
                            });
                            {
                                let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                inner.status = "waiting_question".to_string();
                                inner.pending_questions.insert(question_id.clone(), tx);
                                inner.pending_question_payload = Some(q_payload);
                            }
                            run.emit_event(&AgentEvent::QuestionRequired {
                                question_id: question_id.clone(),
                                questions,
                            });

                            let answer_opt: Option<std::result::Result<Value, &'static str>> = tokio::select! {
                                biased;
                                _ = wait_for_cancel(&run) => None,
                                res = rx => Some(res.map_err(|_| "closed")),
                                _ = tokio::time::sleep(APPROVAL_TIMEOUT) => Some(Err("timeout")),
                            };

                            {
                                let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                inner.pending_questions.remove(&question_id);
                                inner.pending_question_payload = None;
                                if !run.is_cancelled() && inner.status == "waiting_question" {
                                    inner.status = "running".to_string();
                                }
                            }

                            let Some(ans_res) = answer_opt else {
                                fire_on_stop_hook(
                                    &cwd,
                                    &run.run_id,
                                    "stopped",
                                    completed_steps,
                                    &last_final_text,
                                )
                                .await;
                                shutdown_resources(
                                    Arc::clone(&browser),
                                    Arc::clone(&mcp),
                                    keep_browser_alive,
                                    keep_mcp_alive,
                                )
                                .await;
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

                            match ans_res {
                            Ok(answers) => {
                                run.emit(
                                    "question_resolved",
                                    json!({
                                        "question_id": question_id,
                                        "answers": answers,
                                    }),
                                );
                                ToolExecResult {
                                    ok: true,
                                    output: json!({
                                        "question_id": question_id,
                                        "answers": answers,
                                    })
                                    .to_string(),
                                    image_base64: None,
                                    diff_preview: None,
                                }
                            }
                            Err("timeout") => ToolExecResult {
                                ok: false,
                                output: format!(
                                    "Pergunta '{}' expirou após 10 minutos sem resposta do usuário.",
                                    question_id
                                ),
                                image_base64: None,
                                diff_preview: None,
                            },
                            Err(_) => {
                                if run.is_cancelled() {
                                    fire_on_stop_hook(&cwd, &run.run_id, "stopped", completed_steps, &last_final_text).await;
                                    shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive, keep_mcp_alive).await;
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
                                ToolExecResult {
                                    ok: false,
                                    output: "Pergunta cancelada antes da resposta do usuário."
                                        .to_string(),
                                    image_base64: None,
                                    diff_preview: None,
                                }
                            }
                        }
                        }
                    },
                    "create_artifact" => {
                        let title = args_val
                            .get("title")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("")
                            .to_string();
                        let kind = args_val
                            .get("kind")
                            .and_then(Value::as_str)
                            .unwrap_or("report")
                            .to_string();
                        let content = args_val
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let request_feedback = args_val
                            .get("request_feedback")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let existing_id = args_val
                            .get("artifact_id")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string);

                        let cid = conv_id.clone();
                        let save_res = tokio::task::spawn_blocking(move || {
                            save_artifact(&cid, &title, &kind, &content, existing_id.as_deref())
                        })
                        .await
                        .unwrap_or_else(|e| {
                            Err(format!("Falha interna ao salvar artefato: {}", e))
                        });

                        match save_res {
                            Err(err) => ToolExecResult {
                                ok: false,
                                output: err,
                                image_base64: None,
                                diff_preview: None,
                            },
                            Ok(doc) => {
                                run.emit_event(&AgentEvent::ArtifactCreated {
                                    artifact_id: doc.artifact_id.clone(),
                                    conv_id: doc.conv_id.clone(),
                                    title: doc.title.clone(),
                                    kind: doc.kind.clone(),
                                    version: doc.version,
                                    content: doc.content.clone(),
                                    request_feedback,
                                });

                                if !request_feedback {
                                    ToolExecResult {
                                        ok: true,
                                        output: json!({
                                            "artifact_id": doc.artifact_id,
                                            "conv_id": doc.conv_id,
                                            "title": doc.title,
                                            "kind": doc.kind,
                                            "version": doc.version,
                                            "saved": true,
                                        })
                                        .to_string(),
                                        image_base64: None,
                                        diff_preview: None,
                                    }
                                } else {
                                    let (tx, rx) = oneshot::channel::<ArtifactFeedbackResponse>();
                                    let fb_payload = json!({
                                        "artifact_id": doc.artifact_id,
                                        "conv_id": doc.conv_id,
                                        "title": doc.title,
                                        "kind": doc.kind,
                                        "version": doc.version,
                                    });
                                    {
                                        let mut inner =
                                            run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                        inner.status = "waiting_feedback".to_string();
                                        inner
                                            .pending_artifact_feedback
                                            .insert(doc.artifact_id.clone(), tx);
                                        inner.pending_artifact_feedback_payload = Some(fb_payload);
                                    }

                                    let fb_opt: Option<
                                        std::result::Result<ArtifactFeedbackResponse, &'static str>,
                                    > = tokio::select! {
                                        biased;
                                        _ = wait_for_cancel(&run) => None,
                                        res = rx => Some(res.map_err(|_| "closed")),
                                        _ = tokio::time::sleep(APPROVAL_TIMEOUT) => Some(Err("timeout")),
                                    };

                                    {
                                        let mut inner =
                                            run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                        inner.pending_artifact_feedback.remove(&doc.artifact_id);
                                        inner.pending_artifact_feedback_payload = None;
                                        if !run.is_cancelled() && inner.status == "waiting_feedback"
                                        {
                                            inner.status = "running".to_string();
                                        }
                                    }

                                    let Some(fb_res) = fb_opt else {
                                        fire_on_stop_hook(
                                            &cwd,
                                            &run.run_id,
                                            "stopped",
                                            completed_steps,
                                            &last_final_text,
                                        )
                                        .await;
                                        shutdown_resources(
                                            Arc::clone(&browser),
                                            Arc::clone(&mcp),
                                            keep_browser_alive,
                                            keep_mcp_alive,
                                        )
                                        .await;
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

                                    match fb_res {
                                    Ok(resp) => {
                                        run.emit(
                                            "artifact_feedback_resolved",
                                            json!({
                                                "artifact_id": doc.artifact_id,
                                                "version": doc.version,
                                                "approved": resp.approved,
                                                "comment": resp.comment,
                                            }),
                                        );
                                        ToolExecResult {
                                            ok: true,
                                            output: json!({
                                                "artifact_id": doc.artifact_id,
                                                "version": doc.version,
                                                "approved": resp.approved,
                                                "comment": resp.comment,
                                            })
                                            .to_string(),
                                            image_base64: None,
                                            diff_preview: None,
                                        }
                                    }
                                    Err("timeout") => ToolExecResult {
                                        ok: false,
                                        output: json!({
                                            "artifact_id": doc.artifact_id,
                                            "approved": false,
                                            "comment": "Tempo limite de 10 minutos excedido aguardando aprovação do artefato.",
                                        })
                                        .to_string(),
                                        image_base64: None,
                                        diff_preview: None,
                                    },
                                    Err(_) => {
                                        if run.is_cancelled() {
                                            fire_on_stop_hook(&cwd, &run.run_id, "stopped", completed_steps, &last_final_text).await;
                                            shutdown_resources(Arc::clone(&browser), Arc::clone(&mcp), keep_browser_alive, keep_mcp_alive).await;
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
                                        ToolExecResult {
                                            ok: false,
                                            output: json!({
                                                "artifact_id": doc.artifact_id,
                                                "approved": false,
                                                "comment": "Aprovação do artefato cancelada.",
                                            })
                                            .to_string(),
                                            image_base64: None,
                                            diff_preview: None,
                                        }
                                    }
                                }
                                }
                            }
                        }
                    }
                    "invoke_subagent" => {
                        let role = args_val
                            .get("role")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("Subagente")
                            .to_string();
                        let sub_prompt = args_val
                            .get("prompt")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("")
                            .to_string();
                        let req_mode = args_val
                            .get("workspace_mode")
                            .and_then(Value::as_str)
                            .unwrap_or("inherit")
                            .to_string();

                        if sub_prompt.is_empty() {
                            ToolExecResult {
                                ok: false,
                                output: "Parâmetro obrigatório 'prompt' (string) ausente ou vazio."
                                    .to_string(),
                                image_base64: None,
                                diff_preview: None,
                            }
                        } else {
                            let sub_seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                            let subagent_id = format!("sub_{}_{}", now_ms(), sub_seq);
                            let parent_cwd = cwd.clone();
                            let sid_clone = subagent_id.clone();
                            let mode_clone = req_mode.clone();
                            let (sub_ws, actual_mode) = tokio::task::spawn_blocking(move || {
                                prepare_subagent_workspace(&parent_cwd, &sid_clone, &mode_clone)
                            })
                            .await
                            .unwrap_or_else(|_| (cwd.clone(), "unavailable".to_string()));

                            if actual_mode == "unavailable" {
                                ToolExecResult { ok: false,
                                output: "Não foi possível criar o worktree isolado. A execução foi cancelada.".into(),
                                image_base64: None, diff_preview: None }
                            } else {
                                let ws_str = sub_ws.display().to_string();
                                let (inbox_tx, inbox_rx) = mpsc::unbounded_channel::<String>();
                                let sub_sys = format!(
                            "Você é um subagente especializado do TensX Studio com papel '{}'.\n\
                             Workspace: `{}` (modo: {}).\n\
                             Conclua a subtarefa atribuída com rigor técnico usando as ferramentas disponíveis e retorne um resumo claro e objetivo dos resultados e arquivos alterados.",
                            role, ws_str, actual_mode
                        );
                                let initial_msgs = vec![
                                    json!({ "role": "system", "content": sub_sys }),
                                    json!({ "role": "user", "content": sub_prompt }),
                                ];
                                let initial_summary =
                                    format!("Iniciado ({}) em {}", actual_mode, ws_str);

                                {
                                    let mut inner =
                                        run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                    inner.subagents.insert(
                                        subagent_id.clone(),
                                        SubagentRuntimeRecord {
                                            summary: SubagentSummary {
                                                subagent_id: subagent_id.clone(),
                                                role: role.clone(),
                                                status: "started".to_string(),
                                                workspace: ws_str.clone(),
                                                workspace_mode: actual_mode.clone(),
                                                summary: initial_summary.clone(),
                                                messages: vec![SubagentMailEntry {
                                                    from: "parent".to_string(),
                                                    content: sub_prompt.clone(),
                                                    ts_ms: now_ms(),
                                                }],
                                            },
                                            inbox_tx: Some(inbox_tx),
                                            history: initial_msgs.clone(),
                                        },
                                    );
                                }

                                run.emit_event(&AgentEvent::SubagentEvent {
                                    subagent_id: subagent_id.clone(),
                                    role: role.clone(),
                                    status: "started".to_string(),
                                    workspace: ws_str.clone(),
                                    summary: initial_summary,
                                });

                                spawn_subagent_worker(
                                    Arc::clone(&run),
                                    subagent_id.clone(),
                                    role.clone(),
                                    sub_ws,
                                    client.clone(),
                                    completions_url.clone(),
                                    req.model.clone(),
                                    req.enable_thinking,
                                    approval_mode,
                                    initial_msgs,
                                    inbox_rx,
                                );

                                ToolExecResult {
                                    ok: true,
                                    output: json!({
                                        "subagent_id": subagent_id,
                                        "role": role,
                                        "status": "started",
                                        "workspace": ws_str,
                                        "workspace_mode": actual_mode,
                                    })
                                    .to_string(),
                                    image_base64: None,
                                    diff_preview: None,
                                }
                            }
                        }
                    }
                    "send_message" => {
                        let target_id = args_val
                            .get("subagent_id")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("")
                            .to_string();
                        let msg_text = args_val
                            .get("message")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("")
                            .to_string();

                        if target_id.is_empty() || msg_text.is_empty() {
                            ToolExecResult {
                                ok: false,
                                output:
                                    "Parâmetros obrigatórios 'subagent_id' e 'message' ausentes."
                                        .to_string(),
                                image_base64: None,
                                diff_preview: None,
                            }
                        } else {
                            let maybe_continue: Option<(
                                String,
                                PathBuf,
                                Vec<Value>,
                                mpsc::UnboundedReceiver<String>,
                            )>;
                            let mut delivered = false;
                            let mut role_out = String::new();
                            let mut ws_out = String::new();
                            let mut not_found = false;

                            {
                                let mut inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(rec) = inner.subagents.get_mut(&target_id) {
                                    role_out = rec.summary.role.clone();
                                    ws_out = rec.summary.workspace.clone();
                                    rec.summary.messages.push(SubagentMailEntry {
                                        from: "parent".to_string(),
                                        content: msg_text.clone(),
                                        ts_ms: now_ms(),
                                    });

                                    if let Some(ref tx) = rec.inbox_tx {
                                        if tx.send(msg_text.clone()).is_ok() {
                                            delivered = true;
                                        }
                                    }

                                    if delivered {
                                        maybe_continue = None;
                                    } else {
                                        // Subagente já havia concluído turno anterior: retoma com histórico + nova mensagem.
                                        let (new_tx, new_rx) = mpsc::unbounded_channel::<String>();
                                        rec.history.push(json!({
                                        "role": "user",
                                        "content": format!("[Mensagem do agente pai]: {}", msg_text),
                                    }));
                                        rec.summary.status = "started".to_string();
                                        rec.inbox_tx = Some(new_tx);
                                        delivered = true;
                                        maybe_continue = Some((
                                            rec.summary.role.clone(),
                                            PathBuf::from(&rec.summary.workspace),
                                            rec.history.clone(),
                                            new_rx,
                                        ));
                                    }
                                } else {
                                    not_found = true;
                                    maybe_continue = None;
                                }
                            }

                            if not_found {
                                ToolExecResult {
                                    ok: false,
                                    output: format!("Subagente '{}' não encontrado.", target_id),
                                    image_base64: None,
                                    diff_preview: None,
                                }
                            } else {
                                let summary_msg: String = msg_text.chars().take(300).collect();
                                run.emit_event(&AgentEvent::SubagentEvent {
                                    subagent_id: target_id.clone(),
                                    role: role_out,
                                    status: "message".to_string(),
                                    workspace: ws_out,
                                    summary: summary_msg,
                                });
                                if let Some((cont_role, cont_ws, cont_history, cont_rx)) =
                                    maybe_continue
                                {
                                    spawn_subagent_worker(
                                        Arc::clone(&run),
                                        target_id.clone(),
                                        cont_role,
                                        cont_ws,
                                        client.clone(),
                                        completions_url.clone(),
                                        req.model.clone(),
                                        req.enable_thinking,
                                        approval_mode,
                                        cont_history,
                                        cont_rx,
                                    );
                                }
                                ToolExecResult {
                                    ok: true,
                                    output: json!({
                                        "ok": true,
                                        "subagent_id": target_id,
                                        "delivered": delivered,
                                    })
                                    .to_string(),
                                    image_base64: None,
                                    diff_preview: None,
                                }
                            }
                        }
                    }
                    "list_subagents" => {
                        let list: Vec<SubagentSummary> = {
                            let inner = run.inner.lock().unwrap_or_else(|e| e.into_inner());
                            let mut v: Vec<SubagentSummary> = inner
                                .subagents
                                .values()
                                .map(|r| r.summary.clone())
                                .collect();
                            v.sort_by(|a, b| a.subagent_id.cmp(&b.subagent_id));
                            v
                        };
                        ToolExecResult {
                            ok: true,
                            output: serde_json::to_string_pretty(&json!({
                                "count": list.len(),
                                "subagents": list,
                            }))
                            .unwrap_or_else(|_| "[]".to_string()),
                            image_base64: None,
                            diff_preview: None,
                        }
                    }
                    _ => {
                        // Executa a ferramenta dentro de `spawn_blocking` sem travar workers do Tokio.
                        let b_arc = Arc::clone(&browser);
                        let m_arc = Arc::clone(&mcp);
                        let ctx_arc = Arc::clone(&tool_ctx);
                        let t_name = tool_name.clone();
                        let t_args = args_val.clone();
                        let t_cwd = cwd.clone();
                        let mcp_enabled = req.enable_mcp;
                        let browser_enabled = req.enable_browser;

                        let mut exec_join = tokio::task::spawn_blocking(move || {
                            if !browser_enabled && t_name.starts_with("browser_") {
                                return ToolExecResult {
                                    ok: false,
                                    output: "Navegador desativado nesta execução.".to_string(),
                                    image_base64: None,
                                    diff_preview: None,
                                };
                            }
                            if !mcp_enabled
                                && (t_name == "mcp_discover"
                                    || t_name == "mcp_call"
                                    || t_name.starts_with("mcp__"))
                            {
                                return ToolExecResult {
                                    ok: false,
                                    output: "Servidores MCP estão desativados nesta execução."
                                        .to_string(),
                                    image_base64: None,
                                    diff_preview: None,
                                };
                            }
                            let mut b_guard = b_arc.lock().unwrap_or_else(|e| e.into_inner());
                            let mut m_guard = m_arc.lock().unwrap_or_else(|e| e.into_inner());
                            execute_tool_with_context(
                                &t_name,
                                &t_args,
                                &t_cwd,
                                &mut b_guard,
                                m_guard.registry_mut(),
                                &ctx_arc,
                            )
                        });

                        let exec_opt = tokio::select! {
                            biased;
                            _ = wait_for_cancel(&run) => None,
                            joined = &mut exec_join => Some(joined),
                        };

                        match exec_opt {
                            None => {
                                fire_on_stop_hook(
                                    &cwd,
                                    &run.run_id,
                                    "stopped",
                                    completed_steps,
                                    &last_final_text,
                                )
                                .await;
                                // Recursos serão limpos ao finalizar o blocking task em segundo plano.
                                tokio::spawn(async move {
                                    let _ = exec_join.await;
                                    shutdown_resources(
                                        browser,
                                        mcp,
                                        keep_browser_alive,
                                        keep_mcp_alive,
                                    )
                                    .await;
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
                                output: format!(
                                    "Falha interna ao executar ferramenta '{}': {}",
                                    tool_name, err
                                ),
                                image_base64: None,
                                diff_preview: None,
                            },
                        }
                    }
                }
            };

            if !finish_web && exec_res.ok {
                if let Some(key) = fetch_key {
                    fetched_urls.insert(key, exec_res.output.clone());
                }
            }
            let duration_ms = exec_started.elapsed().as_millis() as u64;

            // Executa hooks de ciclo de vida `post_tool`.
            let post_tool_name = tool_name.clone();
            let post_cwd = cwd.display().to_string();
            let post_payload = json!({
                "tool": tool_name,
                "ok": exec_res.ok,
                "duration_ms": duration_ms,
                "output": exec_res.output.chars().take(4000).collect::<String>(),
            })
            .to_string();
            let _ = tokio::task::spawn_blocking(move || {
                crate::studio_features::run_hooks_for_event(
                    "post_tool",
                    &post_tool_name,
                    &post_cwd,
                    &post_payload,
                )
            })
            .await;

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

            evidence.record(&tool_name, exec_res.ok, &exec_res.output);
            let tool_text =
                crate::tool_evidence::tool_result_text(&tool_name, exec_res.ok, &exec_res.output);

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
                        { "type": "text", "text": tool_text },
                        { "type": "image_url", "image_url": { "url": data_uri } }
                    ]
                }));
            } else {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": tool_text,
                }));
            }
        }
    }

    // Atingiu o limite máximo de passos (`max_steps`).
    let final_text = if last_final_text.is_empty() {
        format!(
            "Limite máximo de {} passos atingido antes de concluir a resposta final.",
            max_steps
        )
    } else {
        last_final_text
    };
    fire_on_stop_hook(&cwd, &run.run_id, "done", completed_steps, &final_text).await;
    shutdown_resources(
        Arc::clone(&browser),
        Arc::clone(&mcp),
        keep_browser_alive,
        keep_mcp_alive,
    )
    .await;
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

    #[tokio::test]
    #[ignore = "Requer servidor de inferência local e ambiente HOME isolado"]
    async fn live_agent_context_and_tools() {
        let base = std::env::var("TENSX_TEST_AGENT_LIVE").expect("defina TENSX_TEST_AGENT_LIVE");
        assert!(
            base.starts_with("http://127.0.0.1:"),
            "use somente inferência local"
        );
        let root = std::env::temp_dir().join(format!(
            "tensx-live-agent-{}-{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&root).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        std::fs::write(root.join("sample.txt"), "TensX teste local\n").unwrap();
        std::fs::write(root.join("sample_edit.txt"), "antes\n").unwrap();
        let cases = [
            ("imagem", "Faça um programa em python para dar um oi", &[][..]),
            ("calculo", "Use calculate para calcular 123 * 456 e informe o resultado.", &["calculate"][..]),
            ("arquivo", "Leia sample.txt usando read_file e informe seu conteúdo.", &["read_file"][..]),
            ("busca", "Use search_code para encontrar TensX em sample.txt.", &["search_code"][..]),
            ("terminal", "Use run_command para executar exatamente python3 --version e informe a versão.", &["run_command"][..]),
            ("web", "Use search_web para pesquisar a documentação oficial de print em Python.", &["search_web"][..]),
            ("edicao", "Use edit_file para trocar antes por depois em sample_edit.txt e leia o arquivo.", &["edit_file", "read_file"][..]),
            ("fetch", "Use web_fetch para ler https://docs.python.org/3/library/functions.html e explicar print.", &["web_fetch"][..]),
            ("combinado", "Use calculate para calcular 12 * 12. Crie o arquivo combo.py com write_file contendo print(144). Depois leia com read_file e busque 144 com search_code.", &["calculate", "write_file", "read_file", "search_code"][..]),
        ];
        let manager = AgentRunManager::new();
        let mut failures = Vec::new();
        let selected = std::env::var("TENSX_TEST_AGENT_CASES").unwrap_or_default();
        for (label, prompt, required) in cases {
            if !selected.is_empty() && !selected.split(',').any(|s| s == label) {
                continue;
            }
            let id = manager.start_run(
                base.clone(),
                None,
                None,
                None,
                StartAgentRunReq {
                    prompt: prompt.into(),
                    model: Some("qwen4-35b-a3b".into()),
                    approval_mode: Some("ask".into()),
                    cwd: Some(root.display().to_string()),
                    enable_browser: true,
                    enable_mcp: true,
                    enable_thinking: false,
                    max_steps: Some(8),
                    ..Default::default()
                },
                None,
            );
            let deadline = Instant::now() + Duration::from_secs(180);
            let snapshot = loop {
                let snapshot = manager.poll_events(&id, 0).unwrap();
                if let Some(pending) = snapshot.get("pending_approval").filter(|v| !v.is_null()) {
                    let name = pending["name"].as_str().unwrap_or("");
                    let args = &pending["arguments"];
                    let safe_command = name == "run_command"
                        && args["command"]
                            .as_str()
                            .is_some_and(|s| s.trim() == "python3 --version")
                        && args
                            .get("cwd")
                            .and_then(Value::as_str)
                            .is_none_or(|s| s == ".");
                    let path = args.get("path").and_then(Value::as_str).map(Path::new);
                    let safe_write = name == "write_file"
                        && path.is_some_and(|p| {
                            let direct = if p.is_absolute() {
                                p.parent() == Some(root.as_path())
                            } else {
                                p.components().count() == 1
                            };
                            direct
                                && p.extension().is_some_and(|e| e == "py")
                                && args["content"].as_str().is_some_and(|s| s.len() < 8192)
                        });
                    let safe_edit = name == "edit_file"
                        && path.is_some_and(|p| {
                            p == Path::new("sample_edit.txt") || p == root.join("sample_edit.txt")
                        });
                    let safe_fetch = name == "web_fetch"
                        && args["url"]
                            .as_str()
                            .and_then(|s| reqwest::Url::parse(s).ok())
                            .is_some_and(|u| {
                                u.scheme() == "https" && u.host_str() == Some("docs.python.org")
                            });
                    let decision = if safe_command || safe_write || safe_edit || safe_fetch {
                        "allow"
                    } else {
                        "deny"
                    };
                    let _ = manager.submit_approval(
                        &id,
                        pending["call_id"].as_str().unwrap_or(""),
                        decision,
                    );
                }
                if matches!(
                    snapshot["status"].as_str(),
                    Some("done" | "error" | "stopped")
                ) {
                    break snapshot;
                }
                if Instant::now() >= deadline {
                    manager.stop_run(&id);
                    break snapshot;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            };
            let events = snapshot["events"].as_array().unwrap();
            let results: Vec<_> = events
                .iter()
                .filter(|e| e["type"] == "tool_result")
                .map(|e| (e["name"].as_str().unwrap_or("").to_owned(), e["ok"] == true))
                .collect();
            let adjusted = events
                .iter()
                .any(|e| e["context_level"].as_u64().is_some_and(|n| n > 0));
            println!(
                "case={label} status={} adjusted={adjusted} tools={results:?}",
                snapshot["status"]
            );
            if let Some(done) = events.iter().find(|e| e["type"] == "done") {
                let text: String = done["final_text"]
                    .as_str()
                    .unwrap_or("")
                    .chars()
                    .take(300)
                    .collect();
                println!("case={label} resposta={text:?}");
            }
            for event in events
                .iter()
                .filter(|e| e["type"] == "tool_call" && e["name"] == "web_fetch")
            {
                println!("case={label} fetch_url={}", event["arguments"]["url"]);
            }
            for event in events.iter().filter(|e| e["type"] == "error") {
                println!("case={label} error={}", event["message"]);
            }
            if snapshot["status"] != "done"
                || events.iter().any(|e| e["max_steps_reached"] == true)
                || required
                    .iter()
                    .any(|n| !results.iter().any(|(name, ok)| name == n && *ok))
            {
                failures.push(label);
            }
        }
        assert!(
            failures.is_empty(),
            "casos sem conclusão ou ferramenta esperada: {failures:?}"
        );
    }

    #[test]
    #[ignore = "Requer TENSX_TEST_BUNDLE com tokenizer de um modelo instalado"]
    fn measure_agent_prompt_with_real_tokenizer() {
        let path = std::env::var("TENSX_TEST_BUNDLE").expect("defina TENSX_TEST_BUNDLE");
        let family = std::env::var("TENSX_TEST_FAMILY").unwrap_or_else(|_| "qwen4_moe".into());
        let bundle = tensx_format::TensxBundle::open(path).unwrap();
        let tokenizer =
            tokenizers::Tokenizer::from_bytes(bundle.read_resource("tokenizer.json").unwrap())
                .unwrap();
        let system = build_agent_system_prompt(
            Path::new("/workspace"),
            ApprovalMode::Full,
            true,
            &[],
            false,
            None,
            false,
            "2026-12-19 21:36 UTC",
        );
        let messages = vec![
            json!({"role":"system","content":system}),
            json!({"role":"user","content":"Faça um programa em python para dar um oi"}),
        ];
        let tools = select_agent_tool_schemas(
            builtin_tool_schemas(true),
            vec![],
            "Faça um programa em python para dar um oi",
            &[],
        );
        for level in 0..=3 {
            // Use the full system prompt as an upper bound for the compact version.
            let payload = agent_context_payload(
                &messages,
                &tools,
                &system,
                &system,
                "Faça um programa em python para dar um oi",
                level,
            );
            let chat: Vec<crate::server::ChatMessage> =
                serde_json::from_value(payload["messages"].clone()).unwrap();
            let tools = payload["tools"].as_array().unwrap();
            let (formatted, _) =
                crate::server::format_chat_prompt(&family, &chat, Some(tools), false, false);
            let count = tokenizer.encode(formatted, false).unwrap().len();
            println!("context_level={level} prompt_tokens={count}");
            if level == 3 {
                assert!(count < 2048, "prompt reduzido excedeu o contexto: {count}");
            }
        }
    }

    #[test]
    fn subagent_cannot_bypass_approval() {
        assert!(!subagent_requires_approval(
            ApprovalMode::Ask,
            ToolRisk::ReadOnly,
            "read_file"
        ));
        assert!(subagent_requires_approval(
            ApprovalMode::Ask,
            ToolRisk::WorkspaceWrite,
            "write_file"
        ));
        assert!(!subagent_requires_approval(
            ApprovalMode::Workspace,
            ToolRisk::WorkspaceWrite,
            "write_file"
        ));
        assert!(subagent_requires_approval(
            ApprovalMode::Workspace,
            ToolRisk::ExternalOrDangerous,
            "run_command"
        ));
        assert!(!subagent_requires_approval(
            ApprovalMode::Full,
            ToolRisk::ExternalOrDangerous,
            "run_command"
        ));
    }

    fn temp_mcp_path(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "tensx_agent_runtime_test_{}_{}_{}_{}.json",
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
        assert_eq!(
            fs.args,
            &["-y", "@modelcontextprotocol/server-filesystem", "."]
        );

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

        // Upsert 1 (também valida auto-otimização de env/flags)
        let mut env = BTreeMap::new();
        env.insert("TOKEN".to_string(), "secret".to_string());
        let (list, opts) = upsert_mcp_server_at(
            &path,
            McpServerEntry {
                name: "github".to_string(),
                command: "npx".to_string(),
                args: vec!["@modelcontextprotocol/server-github".to_string()],
                env: env.clone(),
                disabled: false,
            },
        )
        .expect("upsert github");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "github");
        assert_eq!(list[0].env.get("TOKEN").map(String::as_str), Some("secret"));
        assert_eq!(list[0].env.get("NO_COLOR").map(String::as_str), Some("1"));
        assert_eq!(list[0].args.first().map(String::as_str), Some("-y"));
        assert!(!opts.is_empty());
        assert!(!list[0].disabled);

        // Upsert 2 (atualiza existente)
        let (list, _) = upsert_mcp_server_at(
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
        assert!(
            reloaded
                .iter()
                .find(|s| s.name == "github")
                .unwrap()
                .disabled
        );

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
            command: "tensx_nonexistent_mcp_binary_xyz_999".to_string(),
            args: vec![],
            env: BTreeMap::new(),
            disabled: false,
        };
        let res = test_mcp_server(&entry);
        assert_eq!(res.get("ok").and_then(Value::as_bool), Some(false));
        assert_eq!(
            res.get("server").and_then(Value::as_str),
            Some("missing_srv")
        );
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

    #[test]
    fn respects_explicit_no_tools_request() {
        assert!(explicitly_without_tools(
            "Responda em português, sem usar ferramentas."
        ));
        assert!(explicitly_without_tools(
            "Do not use tools for this answer."
        ));
        assert!(!explicitly_without_tools(
            "Crie um programa Python e teste no terminal."
        ));
    }

    #[test]
    fn small_context_keeps_relevant_tools_and_current_turn() {
        let tools = select_agent_tool_schemas(
            builtin_tool_schemas(true),
            vec![],
            "Faça um programa em Python",
            &[],
        );
        let messages = vec![
            json!({"role":"system","content":"BASE\nRegra do projeto"}),
            json!({"role":"user","content":"Pedido antigo"}),
            json!({"role":"assistant","content":"Resposta antiga"}),
            json!({"role":"user","content":"Faça um programa em Python"}),
            json!({"role":"assistant","content":"","tool_calls":[{"id":"1"}]}),
            json!({"role":"tool","tool_call_id":"1","content":"x".repeat(4000)}),
            json!({"role":"assistant","content":"","tool_calls":[{"id":"2"}]}),
            json!({"role":"tool","tool_call_id":"2","content":"y".repeat(4000)}),
        ];
        let payload = agent_context_payload(
            &messages,
            &tools,
            "BASE",
            "CURTO",
            "Faça um programa em Python",
            2,
        );
        let names: Vec<_> = payload["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .collect();
        assert!(names.contains(&"write_file"));
        assert_eq!(names.len(), 4);
        let view = payload["messages"].as_array().unwrap();
        assert!(view[0]["content"]
            .as_str()
            .unwrap()
            .contains("Regra do projeto"));
        assert_eq!(view[1]["role"], "user");
        assert_eq!(view[3]["tool_call_id"], "1");
        assert!(view[3]["content"].as_str().unwrap().contains("truncada"));
        let smallest = agent_context_payload(&messages, &tools, "BASE", "CURTO", "python", 3);
        assert!(smallest["messages"][3]["content"].as_str().unwrap().len() < 250);
        assert!(smallest["messages"][5]["content"].as_str().unwrap().len() > 900);
        assert_eq!(messages[5]["content"].as_str().unwrap().len(), 4000);
    }

    #[test]
    fn compact_context_keeps_explicit_browser_and_mcp_tools() {
        let mut tools = builtin_tool_schemas(true);
        tools.extend(crate::agent_tools::mcp_lazy_tool_schemas());
        let prompt = "Use browser_navigate, browser_read_page, mcp_discover e mcp_call.";
        for level in [1, 2] {
            let payload = agent_context_payload(
                &[json!({"role":"user","content":prompt})],
                &tools,
                "",
                "",
                prompt,
                level,
            );
            let names: Vec<_> = payload["tools"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
                .collect();
            for name in [
                "browser_navigate",
                "browser_read_page",
                "mcp_discover",
                "mcp_call",
            ] {
                assert!(
                    names.contains(&name),
                    "{name} ausente no nível {level}: {names:?}"
                );
            }
        }
        let payload = agent_context_payload(
            &[json!({"role":"user","content":"Use o navegador e os MCPs."})],
            &tools,
            "",
            "",
            "Use o navegador e os MCPs.",
            2,
        );
        let names: Vec<_> = payload["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .collect();
        for name in [
            "browser_navigate",
            "browser_read_page",
            "mcp_discover",
            "mcp_call",
        ] {
            assert!(names.contains(&name), "{name} ausente: {names:?}");
        }
    }

    #[test]
    fn web_fetch_keys_ignore_fragments() {
        assert_eq!(
            web_fetch_key("web_fetch", &json!({"url":"https://example.com/a#b"})),
            web_fetch_key("web_fetch", &json!({"url":"https://example.com/a"}))
        );
        assert!(web_fetch_key("read_file", &json!({"url":"https://example.com"})).is_none());
    }

    #[test]
    fn small_context_preserves_tool_schema_fields() {
        let mut schema = json!({"type":"object","properties":{
            "description":{"type":"string","description":"texto"},
            "mode":{"type":"string","enum":["a","b"]}
        },"required":["description"]});
        strip_schema_descriptions(&mut schema);
        assert_eq!(schema["properties"]["description"]["type"], "string");
        assert!(schema["properties"]["description"]
            .get("description")
            .is_none());
        assert_eq!(schema["properties"]["mode"]["enum"], json!(["a", "b"]));
        assert_eq!(schema["required"], json!(["description"]));
    }

    #[test]
    fn test_compact_and_select_agent_tool_schemas_lazy_mcp_discovery() {
        let builtins = builtin_tool_schemas(true);
        let mcp_tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__filesystem__read_file",
                    "description": "Redundante com read_file nativo",
                    "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__sequential-thinking__sequentialthinking",
                    "description": "Redundante com sequential_thinking nativo em Rust",
                    "parameters": { "type": "object", "properties": {} }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__sequential_thinking__think",
                    "description": "Redundante com sequential_thinking nativo em Rust",
                    "parameters": { "type": "object", "properties": {} }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__context7__query-docs",
                    "description": "Busca documentação técnica atualizada com uma descrição extremamente longa que deve ser truncada para economizar tokens de prefill na GPU local.",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "query": { "type": "string", "description": "Consulta técnica bem detalhada sobre a biblioteca solicitada pelo usuário" }
                        },
                        "required": ["query"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__context7__resolve-library-id",
                    "description": "Resolve ID da biblioteca no Context7",
                    "parameters": { "type": "object", "properties": { "libraryName": { "type": "string" } } }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__context7__extra-tool",
                    "description": "Terceira tool do Context7 para validar teto de 2 tools diretas",
                    "parameters": { "type": "object", "properties": {} }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__github__list_issues",
                    "description": "Lista issues de um repositório GitHub",
                    "parameters": { "type": "object", "properties": { "repo": { "type": "string" } } }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__postgres__query",
                    "description": "Executa consulta SQL no PostgreSQL",
                    "parameters": { "type": "object", "properties": { "sql": { "type": "string" } } }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp__brave-search__brave_web_search",
                    "description": "Pesquisa na web via Brave Search",
                    "parameters": { "type": "object", "properties": { "query": { "type": "string" } } }
                }
            }),
        ];

        // 1. Prompt genérico sem menção a MCP: remove browser_* extras, deduplica filesystem/sequential-thinking,
        // e injeta APENAS `mcp_discover` + `mcp_call` (sem despejar as 6 tools MCP!).
        let local_sel = select_agent_tool_schemas(
            builtins.clone(),
            mcp_tools.clone(),
            "Liste os arquivos da pasta atual",
            &[],
        );
        let local_names: Vec<&str> = local_sel
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert!(local_names.contains(&"list_dir"));
        assert!(local_names.contains(&"sequential_thinking"));
        assert!(local_names.contains(&"browser_navigate"));
        assert!(!local_names.contains(&"browser_click"));
        assert!(!local_names.contains(&"mcp__filesystem__read_file"));
        assert!(!local_names.contains(&"mcp__sequential-thinking__sequentialthinking"));
        assert!(!local_names.contains(&"mcp__sequential_thinking__think"));
        assert!(local_names.contains(&"mcp_discover"));
        assert!(local_names.contains(&"mcp_call"));
        assert!(!local_names.contains(&"mcp__context7__query-docs"));
        assert!(!local_names.contains(&"mcp__github__list_issues"));
        assert!(!local_names.contains(&"mcp__postgres__query"));

        // 2. Prompt mencionando explicitamente "context7" e "docs": injeta `mcp_discover` + `mcp_call` + NO MÁXIMO 2 tools MCP!
        let docs_sel = select_agent_tool_schemas(
            builtins.clone(),
            mcp_tools.clone(),
            "Consulte as docs do tokio usando context7",
            &[],
        );
        let docs_names: Vec<&str> = docs_sel
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert!(docs_names.contains(&"mcp_discover"));
        assert!(docs_names.contains(&"mcp_call"));
        assert!(docs_names.contains(&"mcp__context7__query-docs"));
        let direct_mcp_count = docs_names.iter().filter(|n| n.starts_with("mcp__")).count();
        assert!(
            direct_mcp_count <= 2,
            "deve injetar no máximo 2 tools MCP diretas, obteve {}",
            direct_mcp_count
        );

        let c7 = docs_sel
            .iter()
            .find(|t| t["function"]["name"] == "mcp__context7__query-docs")
            .unwrap();
        assert!(c7["function"]["parameters"].get("$schema").is_none());
        assert_eq!(c7["function"]["parameters"]["additionalProperties"], false);
        assert!(
            c7["function"]["description"]
                .as_str()
                .unwrap()
                .chars()
                .count()
                <= 110
        );

        // 3. Sem MCPs conectados: NÃO injeta `mcp_discover` nem `mcp_call`
        let no_mcp_sel = select_agent_tool_schemas(
            builtins.clone(),
            vec![],
            "Liste os arquivos da pasta atual",
            &[],
        );
        let no_mcp_names: Vec<&str> = no_mcp_sel
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert!(!no_mcp_names.contains(&"mcp_discover"));
        assert!(!no_mcp_names.contains(&"mcp_call"));

        // 4. Prompt web: inclui browser_click e demais ferramentas CDP
        let web_sel = select_agent_tool_schemas(
            builtins,
            mcp_tools,
            "Abra o site https://example.com e clique no link",
            &[],
        );
        let web_names: Vec<&str> = web_sel
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert!(web_names.contains(&"browser_click"));
    }

    #[test]
    fn test_agent_event_serialization_all_new_variants() {
        let ev_steps = AgentEvent::StepsUpdated {
            steps: vec![
                AgentStepItem {
                    title: "Analisar código".to_string(),
                    status: "done".to_string(),
                },
                AgentStepItem {
                    title: "Executar testes".to_string(),
                    status: "in_progress".to_string(),
                },
            ],
        };
        let v_steps = serde_json::to_value(&ev_steps).unwrap();
        assert_eq!(v_steps["type"], "steps_updated");
        assert_eq!(v_steps["steps"][0]["title"], "Analisar código");
        assert_eq!(
            serde_json::from_value::<AgentEvent>(v_steps).unwrap(),
            ev_steps
        );

        let ev_focus = AgentEvent::FocusUpdated {
            focus: "Verificando pipeline de artefatos".to_string(),
        };
        let v_focus = serde_json::to_value(&ev_focus).unwrap();
        assert_eq!(v_focus["type"], "focus_updated");
        assert_eq!(v_focus["focus"], "Verificando pipeline de artefatos");
        assert_eq!(
            serde_json::from_value::<AgentEvent>(v_focus).unwrap(),
            ev_focus
        );

        let ev_q = AgentEvent::QuestionRequired {
            question_id: "q_123".to_string(),
            questions: vec![AgentQuestionItem {
                question: "Qual banco usar?".to_string(),
                options: vec!["SQLite (Recomendado)".to_string(), "PostgreSQL".to_string()],
                is_multi_select: false,
            }],
        };
        let v_q = serde_json::to_value(&ev_q).unwrap();
        assert_eq!(v_q["type"], "question_required");
        assert_eq!(v_q["question_id"], "q_123");
        assert_eq!(v_q["questions"][0]["is_multi_select"], false);
        assert_eq!(serde_json::from_value::<AgentEvent>(v_q).unwrap(), ev_q);

        let ev_art = AgentEvent::ArtifactCreated {
            artifact_id: "plano-v1".to_string(),
            conv_id: "conv_42".to_string(),
            title: "Plano v1".to_string(),
            kind: "plan".to_string(),
            version: 2,
            content: "# Plano\n- Passo 1".to_string(),
            request_feedback: true,
        };
        let v_art = serde_json::to_value(&ev_art).unwrap();
        assert_eq!(v_art["type"], "artifact_created");
        assert_eq!(v_art["version"], 2);
        assert_eq!(v_art["request_feedback"], true);
        assert_eq!(serde_json::from_value::<AgentEvent>(v_art).unwrap(), ev_art);

        let ev_sub = AgentEvent::SubagentEvent {
            subagent_id: "sub_1".to_string(),
            role: "Code Reviewer".to_string(),
            status: "completed".to_string(),
            workspace: "/tmp/wt".to_string(),
            summary: "Tudo limpo.".to_string(),
        };
        let v_sub = serde_json::to_value(&ev_sub).unwrap();
        assert_eq!(v_sub["type"], "subagent_event");
        assert_eq!(v_sub["role"], "Code Reviewer");
        assert_eq!(serde_json::from_value::<AgentEvent>(v_sub).unwrap(), ev_sub);
    }

    #[test]
    fn test_artifacts_save_list_read_diff_and_delete() {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base_dir = std::env::temp_dir().join(format!(
            "tensx_artifacts_test_{}_{}_{}",
            std::process::id(),
            now_ms(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&base_dir);

        // Salva v1
        let d1 = save_artifact_at(
            &base_dir,
            "conv_alpha",
            "Plano de Arquitetura",
            "plan",
            "# Plano\n- Etapa A\n- Etapa B\n",
            None,
        )
        .expect("save v1");
        assert_eq!(d1.version, 1);
        assert_eq!(d1.versions, vec![1]);
        assert_eq!(d1.kind, "plan");

        // Salva v2 sobre o mesmo artifact_id
        let d2 = save_artifact_at(
            &base_dir,
            "conv_alpha",
            "Plano de Arquitetura",
            "plan",
            "# Plano\n- Etapa A\n- Etapa B (revisada)\n- Etapa C\n",
            Some(&d1.artifact_id),
        )
        .expect("save v2");
        assert_eq!(d2.version, 2);
        assert_eq!(d2.versions, vec![1, 2]);
        assert_eq!(d2.artifact_id, d1.artifact_id);

        // Salva em outra conversa para testar listagem global ("*")
        let d_other = save_artifact_at(
            &base_dir,
            "conv_beta",
            "Relatório Final",
            "report",
            "Resumo concluído.",
            None,
        )
        .expect("save other");
        assert_eq!(d_other.version, 1);

        let list_alpha = list_artifacts_at(&base_dir, "conv_alpha");
        assert_eq!(list_alpha.len(), 1);
        assert_eq!(list_alpha[0].version, 2);
        assert_eq!(list_alpha[0].versions, vec![1, 2]);

        let list_all = list_artifacts_at(&base_dir, "*");
        assert_eq!(list_all.len(), 2);

        // Leitura direta
        let read_back = read_artifact_at(&base_dir, "conv_alpha", &d1.artifact_id).expect("read");
        assert_eq!(read_back.version, 2);
        assert_eq!(read_back.versions, vec![1, 2]);
        assert!(read_back.content.contains("Etapa C"));

        // Diff puro em Rust entre v1 e v2
        let diff = diff_artifact_versions_at(&base_dir, "conv_alpha", &d1.artifact_id, 1, 2)
            .expect("diff v1->v2");
        assert!(diff.contains("--- "));
        assert!(diff.contains("+++ "));
        assert!(diff.contains(" # Plano"));
        assert!(diff.contains("-- Etapa B"));
        assert!(diff.contains("+- Etapa B (revisada)"));
        assert!(diff.contains("+- Etapa C"));

        // Remoção limpa também snapshots
        delete_artifact_at(&base_dir, "conv_alpha", &d1.artifact_id).expect("delete");
        assert!(read_artifact_at(&base_dir, "conv_alpha", &d1.artifact_id).is_err());
        assert!(list_artifacts_at(&base_dir, "conv_alpha").is_empty());

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[tokio::test]
    async fn test_answer_question_and_artifact_feedback_channels() {
        let mgr = AgentRunManager::new();
        let state = Arc::new(AgentRunState::new("agent_interactive_1".to_string()));
        let (q_tx, q_rx) = oneshot::channel::<Value>();
        let (f_tx, f_rx) = oneshot::channel::<ArtifactFeedbackResponse>();
        {
            let mut inner = state.inner.lock().unwrap();
            inner.status = "waiting_question".to_string();
            inner.pending_questions.insert("q_42".to_string(), q_tx);
            inner
                .pending_artifact_feedback
                .insert("plan-1".to_string(), f_tx);
        }
        {
            let mut runs = mgr.runs.lock().unwrap();
            runs.insert("agent_interactive_1".to_string(), Arc::clone(&state));
        }

        mgr.answer_question("agent_interactive_1", "q_42", json!({"0": ["SQLite"]}))
            .await
            .expect("answer_question");
        let received_q = q_rx.await.expect("receive answer");
        assert_eq!(received_q, json!({"0": ["SQLite"]}));

        mgr.respond_artifact_feedback(
            "agent_interactive_1",
            "plan-1",
            true,
            Some("Aprovado, pode executar!".to_string()),
        )
        .await
        .expect("respond_artifact_feedback");
        let received_fb = f_rx.await.expect("receive feedback");
        assert!(received_fb.approved);
        assert_eq!(
            received_fb.comment.as_deref(),
            Some("Aprovado, pode executar!")
        );
    }
}

//! Cliente MCP (Model Context Protocol) nativo em Rust usando JSON-RPC 2.0 sobre stdio.
//! Compatível com o formato `mcp.json` (`mcpServers`) usado por Claude Desktop, Cursor e Antigravity.

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const INIT_TIMEOUT: Duration = Duration::from_secs(15);
const CALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Caminho padrão do arquivo de configuração MCP (`~/.config/tensx/mcp.json` no Linux/macOS,
/// `%APPDATA%\tensx\mcp.json` no Windows).
pub fn default_mcp_config_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("tensx").join("mcp.json");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("mcp.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("tensx")
                    .join("mcp.json");
            }
        }
    }
    PathBuf::from("mcp.json")
}

#[derive(Debug, Deserialize)]
struct McpConfigFile {
    #[serde(rename = "mcpServers", default)]
    mcp_servers: BTreeMap<String, McpServerConfig>,
}

#[derive(Debug, Deserialize)]
struct McpServerConfig {
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: HashMap<String, String>,
    #[serde(default)]
    disabled: bool,
}

#[derive(Debug, Clone)]
pub struct McpToolInfo {
    pub qualified_name: String, // "mcp__<server>__<tool>"
    pub server: String,
    pub tool_name: String,
    pub description: String,
    pub input_schema: Value,
}

struct McpServerConn {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    next_id: u64,
}

impl McpServerConn {
    fn spawn(name: &str, cfg: &McpServerConfig) -> Result<Self> {
        let mut cmd = build_command(&cfg.command, &cfg.args);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Falha ao iniciar servidor MCP '{}' (comando: '{}')",
                name, cfg.command
            )
        })?;

        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                bail!("Falha ao capturar stdin do servidor MCP '{}'", name);
            }
        };
        let stdout = match child.stdout.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                bail!("Falha ao capturar stdout do servidor MCP '{}'", name);
            }
        };

        // Thread leitora de stdout para permitir timeouts reais em operações síncronas.
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });

        // Drena stderr para evitar deadlock de buffer de pipe e registrar diagnósticos.
        if let Some(stderr) = child.stderr.take() {
            let server_label = name.to_string();
            std::thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if !line.trim().is_empty() {
                        eprintln!("[tensx-mcp:{}] {}", server_label, line);
                    }
                }
            });
        }

        Ok(Self {
            child,
            stdin,
            rx,
            next_id: 1,
        })
    }

    fn send_json(&mut self, msg: &Value) -> Result<()> {
        let line = serde_json::to_string(msg).context("Falha ao serializar JSON-RPC MCP")?;
        writeln!(self.stdin, "{}", line).context("Falha ao escrever no stdin do servidor MCP")?;
        self.stdin
            .flush()
            .context("Falha ao realizar flush no stdin do servidor MCP")?;
        Ok(())
    }

    fn send_notification(&mut self, method: &str, params: Value) -> Result<()> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.send_json(&msg)
    }

    fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;

        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.send_json(&req)?;

        let deadline = Instant::now() + timeout;
        let id_str = id.to_string();

        loop {
            let now = Instant::now();
            if now >= deadline {
                bail!(
                    "Timeout ({}s) aguardando resposta JSON-RPC para '{}'",
                    timeout.as_secs(),
                    method
                );
            }
            let remaining = deadline.saturating_duration_since(now);
            let line = match self.rx.recv_timeout(remaining) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => {
                    bail!(
                        "Timeout ({}s) aguardando resposta JSON-RPC para '{}'",
                        timeout.as_secs(),
                        method
                    );
                }
                Err(RecvTimeoutError::Disconnected) => {
                    bail!(
                        "Servidor MCP encerrou stdout inesperadamente durante '{}'",
                        method
                    );
                }
            };

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                // Ignora linhas não-JSON de log eventualmente emitidas em stdout.
                continue;
            };

            let Some(msg_id) = msg.get("id") else {
                // Notificação enviada pelo servidor; ignora e continua aguardando.
                continue;
            };

            let matches_id =
                msg_id.as_u64() == Some(id) || msg_id.as_str() == Some(id_str.as_str());
            if !matches_id {
                continue;
            }

            if let Some(err) = msg.get("error") {
                let code = err.get("code").and_then(Value::as_i64).unwrap_or(-1);
                let message = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("erro desconhecido");
                bail!("Erro JSON-RPC MCP ({}) em '{}': {}", code, method, message);
            }

            return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn initialize_and_list_tools(&mut self, server_name: &str) -> Result<Vec<McpToolInfo>> {
        let _init_res = self.request(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "tensx-studio",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
            INIT_TIMEOUT,
        )?;

        self.send_notification("notifications/initialized", json!({}))?;

        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;

        for _page in 0..10 {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("tools/list", params, INIT_TIMEOUT)?;
            if let Some(arr) = res.get("tools").and_then(Value::as_array) {
                for item in arr {
                    let Some(tool_name) = item.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    if tool_name.trim().is_empty() {
                        continue;
                    }
                    let description = item
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let input_schema = item
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));

                    tools.push(McpToolInfo {
                        qualified_name: format!("mcp__{}__{}", server_name, tool_name),
                        server: server_name.to_string(),
                        tool_name: tool_name.to_string(),
                        description,
                        input_schema,
                    });
                }
            }

            let next = res
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            if next.is_none() {
                break;
            }
            cursor = next;
        }

        Ok(tools)
    }

    fn shutdown(mut self) {
        drop(self.stdin);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Registro de servidores MCP ativos e suas ferramentas descobertas.
pub struct McpRegistry {
    servers: BTreeMap<String, McpServerConn>,
    tools: Vec<McpToolInfo>,
    tool_index: HashMap<String, usize>,
    validators: HashMap<usize, jsonschema::Validator>,
}

impl Default for McpRegistry {
    fn default() -> Self {
        Self::empty()
    }
}

impl McpRegistry {
    pub fn empty() -> Self {
        Self {
            servers: BTreeMap::new(),
            tools: Vec::new(),
            tool_index: HashMap::new(),
            validators: HashMap::new(),
        }
    }

    /// Carrega e inicializa os servidores definidos em `mcp.json`.
    /// Falhas individuais de leitura ou inicialização geram aviso em stderr e nunca derrubam o processo.
    pub fn load_from_path(path: &Path) -> Self {
        if !path.exists() {
            return Self::empty();
        }

        let raw = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "[tensx-mcp] Aviso: não foi possível ler {}: {}",
                    path.display(),
                    err
                );
                return Self::empty();
            }
        };

        let cfg_file: McpConfigFile = match serde_json::from_str(&raw) {
            Ok(c) => c,
            Err(err) => {
                eprintln!(
                    "[tensx-mcp] Aviso: JSON inválido em {}: {}",
                    path.display(),
                    err
                );
                return Self::empty();
            }
        };

        let mut registry = Self::empty();

        for (server_name, server_cfg) in &cfg_file.mcp_servers {
            if server_cfg.disabled {
                continue;
            }
            if server_cfg.command.trim().is_empty() {
                eprintln!(
                    "[tensx-mcp] Aviso: servidor '{}' ignorado (campo 'command' vazio).",
                    server_name
                );
                continue;
            }

            let mut conn = match McpServerConn::spawn(server_name, server_cfg) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("[tensx-mcp] Aviso: {}", err);
                    continue;
                }
            };

            match conn.initialize_and_list_tools(server_name) {
                Ok(discovered) => {
                    for tool in discovered {
                        let idx = registry.tools.len();
                        registry.tool_index.insert(tool.qualified_name.clone(), idx);
                        registry.tools.push(tool);
                    }
                    registry.servers.insert(server_name.clone(), conn);
                }
                Err(err) => {
                    eprintln!(
                        "[tensx-mcp] Aviso: falha ao inicializar servidor '{}': {}",
                        server_name, err
                    );
                    conn.shutdown();
                }
            }
        }

        registry
    }

    /// Retorna schemas de todas as ferramentas MCP no formato OpenAI function-calling.
    pub fn tool_schemas(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                let desc = if t.description.trim().is_empty() {
                    format!("[MCP:{}] Ferramenta {}", t.server, t.tool_name)
                } else {
                    format!("[MCP:{}] {}", t.server, t.description)
                };
                json!({
                    "type": "function",
                    "function": {
                        "name": t.qualified_name,
                        "description": desc,
                        "parameters": normalize_input_schema(&t.input_schema),
                    }
                })
            })
            .collect()
    }

    pub fn is_mcp_tool(&self, name: &str) -> bool {
        self.tool_index.contains_key(name)
    }

    /// Executa uma ferramenta MCP pelo nome qualificado (`mcp__<server>__<tool>`).
    pub fn call_tool(&mut self, qualified_name: &str, args: Value) -> Result<String> {
        let &idx = self
            .tool_index
            .get(qualified_name)
            .ok_or_else(|| anyhow!("Ferramenta MCP não encontrada: '{}'", qualified_name))?;

        let arguments = if args.is_null() { json!({}) } else { args };
        if !arguments.is_object() {
            bail!("Argumentos de '{}' devem ser um objeto JSON.", qualified_name);
        }
        if !self.validators.contains_key(&idx) {
            let validator = jsonschema::validator_for(&self.tools[idx].input_schema)
                .map_err(|err| anyhow!("Schema MCP inválido ou com referência externa indisponível para '{}': {}", qualified_name, err))?;
            self.validators.insert(idx, validator);
        }
        let validator = &self.validators[&idx];
        let errors: Vec<String> = validator.iter_errors(&arguments).take(3)
            .map(|err| format!("{}: {}", err.instance_path(), err))
            .collect();
        if !errors.is_empty() {
            bail!("Argumentos inválidos para '{}': {}. Corrija os argumentos antes de tentar novamente.",
                qualified_name, errors.join("; "));
        }

        let server_name = self.tools[idx].server.clone();
        let tool_name = self.tools[idx].tool_name.clone();

        let conn = self.servers.get_mut(&server_name).ok_or_else(|| {
            anyhow!(
                "Servidor MCP '{}' não está ativo para '{}'",
                server_name,
                qualified_name
            )
        })?;

        let result = conn.request(
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": arguments,
            }),
            CALL_TIMEOUT,
        )?;

        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let text = format_tool_result(&result);

        if is_error {
            bail!(
                "Ferramenta MCP '{}' retornou erro: {}",
                qualified_name,
                text
            );
        }

        Ok(text)
    }

    pub fn server_names(&self) -> Vec<String> {
        self.servers.keys().cloned().collect()
    }

    pub fn tools_count(&self) -> usize {
        self.tools.len()
    }

    pub fn shutdown(&mut self) {
        let servers = std::mem::take(&mut self.servers);
        for (_, conn) in servers {
            conn.shutdown();
        }
        self.tools.clear();
        self.tool_index.clear();
    }
}

impl Drop for McpRegistry {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Pool persistente quente de servidores MCP em Rust.
/// Mantém subprocessos stdio conectados entre turnos do Agente (0 ms de startup quando `mcp.json` não mudou)
/// e recarrega automaticamente se a configuração mudar ou for invalidada.
pub struct McpPool {
    registry: McpRegistry,
    config_sig: Option<String>,
    warm_hits: u64,
    reloads: u64,
}

impl Default for McpPool {
    fn default() -> Self {
        Self::new()
    }
}

impl McpPool {
    pub fn new() -> Self {
        Self {
            registry: McpRegistry::empty(),
            config_sig: None,
            warm_hits: 0,
            reloads: 0,
        }
    }

    fn compute_config_sig(path: &Path) -> String {
        match std::fs::read_to_string(path) {
            Ok(raw) => format!("{}:{}", raw.len(), crate::context_cache::hash_text(&raw)),
            Err(_) => "missing".to_string(),
        }
    }

    /// Garante que o pool esteja carregado e alinhado com `path`.
    /// Retorna `(was_warm_hit, &mut McpRegistry)`.
    pub fn ensure_loaded(&mut self, path: &Path) -> (bool, &mut McpRegistry) {
        let sig = Self::compute_config_sig(path);
        if self.config_sig.as_deref() == Some(sig.as_str()) {
            self.warm_hits += 1;
            return (true, &mut self.registry);
        }
        self.registry.shutdown();
        self.registry = McpRegistry::load_from_path(path);
        self.config_sig = Some(sig);
        self.reloads += 1;
        (false, &mut self.registry)
    }

    pub fn registry_mut(&mut self) -> &mut McpRegistry {
        &mut self.registry
    }

    pub fn invalidate(&mut self) {
        self.registry.shutdown();
        self.config_sig = None;
    }

    pub fn shutdown(&mut self) {
        self.invalidate();
    }

    pub fn status_json(&self) -> Value {
        json!({
            "warm": self.config_sig.is_some(),
            "active_servers": self.registry.server_names(),
            "tools_count": self.registry.tools_count(),
            "warm_hits": self.warm_hits,
            "reloads": self.reloads,
        })
    }
}

/// Constrói um `PATH` enriquecido incluindo diretórios comuns de ferramentas de usuário
/// (`~/.nvm/versions/node/*/bin`, `~/.fnm/...`, `~/.volta/bin`, `~/.asdf/shims`,
/// `~/.mise/shims`, `~/.bun/bin`, `~/.cargo/bin`, `~/.local/bin`, `/usr/local/bin`),
/// essencial quando o `tensx serve` roda via `systemd --user` ou atalho desktop sem carregar `~/.bashrc`.
pub fn enriched_path_env() -> String {
    let sep = if cfg!(windows) { ';' } else { ':' };
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();

    let mut push_if_exists = |p: PathBuf| {
        if p.is_dir() && !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };

    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home);
            // NVM: escolhe a versão instalada mais recente em ordem numérica semver
            let nvm_dir = h.join(".nvm").join("versions").join("node");
            if let Ok(entries) = std::fs::read_dir(&nvm_dir) {
                let mut vers: Vec<(Vec<u64>, PathBuf)> = entries
                    .filter_map(|e| e.ok())
                    .filter_map(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        let bin = e.path().join("bin");
                        if !bin.is_dir() {
                            return None;
                        }
                        let nums: Vec<u64> = name
                            .trim_start_matches('v')
                            .split('.')
                            .filter_map(|s| s.parse::<u64>().ok())
                            .collect();
                        Some((nums, bin))
                    })
                    .collect();
                vers.sort_by(|a, b| b.0.cmp(&a.0));
                for (_, bin) in vers {
                    push_if_exists(bin);
                }
            }
            push_if_exists(h.join(".volta").join("bin"));
            push_if_exists(h.join(".fnm").join("current").join("bin"));
            push_if_exists(h.join(".asdf").join("shims"));
            push_if_exists(h.join(".mise").join("shims"));
            push_if_exists(h.join(".bun").join("bin"));
            push_if_exists(h.join(".cargo").join("bin"));
            push_if_exists(h.join(".local").join("bin"));
        }
        push_if_exists(PathBuf::from("/usr/local/bin"));
        push_if_exists(PathBuf::from("/opt/homebrew/bin"));
    }

    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let h = PathBuf::from(profile);
            push_if_exists(h.join(".cargo").join("bin"));
            push_if_exists(h.join(".local").join("bin"));
            push_if_exists(h.join(".volta").join("bin"));
            push_if_exists(h.join(".bun").join("bin"));
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            push_if_exists(PathBuf::from(appdata).join("npm"));
        }
        if let Ok(pf) = std::env::var("ProgramFiles") {
            push_if_exists(PathBuf::from(pf).join("nodejs"));
        }
    }

    dirs.into_iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join(&sep.to_string())
}

/// Resolve um executável (como `node`, `npx`, `uvx`) consultando o `PATH` enriquecido.
pub fn resolve_binary_in_enriched_path(bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.components().count() > 1 {
        return p.is_file().then(|| p.to_path_buf());
    }
    let path_str = enriched_path_env();
    let sep = if cfg!(windows) { ';' } else { ':' };
    for dir in path_str.split(sep) {
        if dir.is_empty() {
            continue;
        }
        let cand = Path::new(dir).join(bin);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        {
            for ext in [".exe", ".cmd", ".bat"] {
                let c2 = Path::new(dir).join(format!("{}{}", bin, ext));
                if c2.is_file() {
                    return Some(c2);
                }
            }
        }
    }
    None
}

fn build_command(command: &str, args: &[String]) -> Command {
    let enriched = enriched_path_env();
    #[cfg(windows)]
    {
        let lower = command.to_ascii_lowercase();
        let needs_cmd = lower == "npx"
            || lower == "npm"
            || lower.ends_with(".cmd")
            || lower.ends_with(".bat");
        if needs_cmd {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(command).args(args).env("PATH", &enriched);
            return c;
        }
    }
    let resolved = resolve_binary_in_enriched_path(command)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| command.to_string());
    let mut c = Command::new(resolved);
    c.args(args).env("PATH", &enriched);
    c
}

fn normalize_input_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut out: Map<String, Value> = map.clone();
            if !out.contains_key("type") {
                out.insert("type".to_string(), Value::String("object".to_string()));
            }
            if out.get("type").and_then(Value::as_str) == Some("object")
                && !out.contains_key("properties")
            {
                out.insert("properties".to_string(), Value::Object(Map::new()));
            }
            Value::Object(out)
        }
        _ => json!({ "type": "object", "properties": {} }),
    }
}

fn format_tool_result(result: &Value) -> String {
    if let Some(items) = result.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for item in items {
            let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "text" => {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        parts.push(text.to_string());
                    }
                }
                "resource" => {
                    if let Some(res) = item.get("resource") {
                        if let Some(text) = res.get("text").and_then(Value::as_str) {
                            parts.push(text.to_string());
                        } else if let Some(uri) = res.get("uri").and_then(Value::as_str) {
                            parts.push(format!("[resource: {}]", uri));
                        } else {
                            parts.push(res.to_string());
                        }
                    }
                }
                "image" => {
                    let mime = item
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("image/png");
                    let b64_len = item
                        .get("data")
                        .and_then(Value::as_str)
                        .map(str::len)
                        .unwrap_or(0);
                    parts.push(format!("[image: {}, {} base64 chars]", mime, b64_len));
                }
                _ => {
                    parts.push(item.to_string());
                }
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    serde_json::to_string_pretty(result).unwrap_or_else(|_| result.to_string())
}

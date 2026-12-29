//! Cliente CLI interativo e single-shot do agente local TensX (estilo Codex/Claude Code),
//! com streaming SSE via `/v1/chat/completions`, tool-calling multi-passo, visão multimodal
//! (screenshots do Chrome via CDP), servidores MCP stdio, aprovações interativas em 3 níveis,
//! auditoria em SQLite e gerador de configuração para IDEs (`tensx ide-config`).

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::agent_tools::{
    builtin_tool_schemas, classify_tool_risk, execute_tool, needs_approval, preview_action,
    ApprovalMode, ToolRisk,
};
use crate::browser_ctrl::BrowserController;
use crate::mcp_client::{default_mcp_config_path, McpRegistry};
use crate::storage::{default_db_path, StudioDb};

const DEFAULT_MODEL_ID: &str = "qwen4-35b-a3b-tensx";
const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:11434";

// Códigos ANSI para saída legível no terminal.
const ANSI_RESET: &str = "\x1b[0m";
const ANSI_BOLD: &str = "\x1b[1m";
const ANSI_DIM: &str = "\x1b[2m";
const ANSI_GRAY: &str = "\x1b[2;90m";
const ANSI_RED: &str = "\x1b[31m";
const ANSI_GREEN: &str = "\x1b[32m";
const ANSI_YELLOW: &str = "\x1b[33m";
const ANSI_CYAN: &str = "\x1b[36m";
const ANSI_BOLD_RED: &str = "\x1b[1;31m";
const ANSI_BOLD_GREEN: &str = "\x1b[1;32m";
const ANSI_BOLD_YELLOW: &str = "\x1b[1;33m";
const ANSI_BOLD_CYAN: &str = "\x1b[1;36m";

/// Opções de execução do agente CLI (`tensx agent`).
#[derive(Debug, Clone)]
pub struct AgentCliOptions {
    pub model: Option<String>,
    pub url: String,
    pub api_key: Option<String>,
    pub approval: ApprovalMode,
    pub cwd: PathBuf,
    pub enable_browser: bool,
    pub mcp_config: Option<PathBuf>,
    pub prompt: Option<String>,
    pub resume: Option<PathBuf>,
    pub max_steps: usize,
    pub require_tool: Option<String>,
    pub tools: Vec<String>,
    pub enable_thinking: bool,
    pub temperature: f32,
    pub max_tokens: usize,
}

impl Default for AgentCliOptions {
    fn default() -> Self {
        Self {
            model: None,
            url: DEFAULT_SERVER_URL.to_string(),
            api_key: None,
            approval: ApprovalMode::Ask,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            enable_browser: false,
            mcp_config: None,
            prompt: None,
            resume: None,
            max_steps: 25,
            require_tool: None,
            tools: Vec::new(),
            enable_thinking: false,
            temperature: 0.2,
            max_tokens: 4096,
        }
    }
}

#[derive(Debug, Clone)]
struct ServerHealth {
    active_model: Option<String>,
    available_models: Vec<String>,
    version: Option<String>,
}

#[derive(Debug, Default, Clone)]
struct ReassembledToolCall {
    id: String,
    call_type: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct StreamedTurn {
    content: String,
    reasoning: String,
    tool_calls: Vec<ReassembledToolCall>,
    length_limited: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApprovalDecision {
    Auto,
    Approved,
    Denied,
    HookBlocked,
}

impl ApprovalDecision {
    fn as_audit_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Approved => "approved",
            Self::Denied => "denied",
            Self::HookBlocked => "hook_blocked",
        }
    }
}

struct AgentSession {
    client: reqwest::Client,
    base_url: String,
    model: String,
    available_models: Vec<String>,
    approval: ApprovalMode,
    cwd: PathBuf,
    enable_browser: bool,
    mcp_path: PathBuf,
    max_steps: usize,
    require_tool: Option<String>,
    tool_filter: HashSet<String>,
    enable_thinking: bool,
    temperature: f32,
    max_tokens: usize,
    session_id: String,
    journal_path: PathBuf,
    session_allow_all: bool,
    allowed_tools: HashSet<String>,
    messages: Vec<Value>,
    browser: BrowserController,
    mcp: McpRegistry,
    db: Option<StudioDb>,
}

/// Executa o agente local TensX em modo single-shot (`opts.prompt = Some(...)`)
/// ou REPL interativo (`opts.prompt = None`).
pub async fn run_agent_cli(opts: AgentCliOptions) -> Result<()> {
    let base_url = normalize_base_url(&opts.url);
    let mut client_builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(600));
    let effective_key = opts
        .api_key
        .as_deref()
        .map(str::to_string)
        .or_else(|| std::env::var("TENSX_API_KEY").ok())
        .or_else(|| std::env::var("OPENAI_API_KEY").ok());
    if let Some(key) = effective_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", key)) {
            headers.insert(reqwest::header::AUTHORIZATION, val);
        }
        client_builder = client_builder.default_headers(headers);
    }
    let client = client_builder
        .build()
        .context("Falha ao inicializar cliente HTTP do agente TensX")?;

    let health = fetch_server_health(&client, &base_url).await?;
    let mut model = resolve_target_model(opts.model.as_deref(), &health);

    let cwd = opts.cwd.canonicalize().unwrap_or_else(|_| opts.cwd.clone());
    let mcp_path = opts.mcp_config.clone().unwrap_or_else(default_mcp_config_path);
    let mcp = McpRegistry::load_from_path(&mcp_path);
    if let Some(required) = opts.require_tool.as_deref() {
        let available = builtin_tool_schemas(opts.enable_browser).into_iter()
            .chain(mcp.tool_schemas())
            .any(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some(required)
            });
        if matches!(
            required,
            "write_file" | "edit_file" | "apply_patch" | "execute_program"
        ) || !available
        {
            bail!("Ferramenta obrigatória inválida: {required}");
        }
    }
    let tool_filter: HashSet<String> = opts.tools.iter().cloned().collect();
    if !tool_filter.is_empty() {
        let available: HashSet<String> = builtin_tool_schemas(opts.enable_browser).into_iter()
            .chain(mcp.tool_schemas())
            .filter_map(|t| t.get("function")?.get("name")?.as_str().map(str::to_owned))
            .collect();
        if let Some(name) = tool_filter.iter().find(|name| !available.contains(*name)) {
            bail!("Ferramenta indisponível: {name}");
        }
        if opts.require_tool.as_ref().is_some_and(|name| !tool_filter.contains(name)) {
            bail!("A ferramenta obrigatória deve constar em --tools");
        }
    }
    let browser = BrowserController::new();
    let db = StudioDb::open(&default_db_path()).ok();

    let session_id = format!("cli_{}_{}", std::process::id(), now_ms());
    let max_steps = opts.max_steps.max(1);
    let max_tokens = opts.max_tokens.max(128);

    let journal_path = opts.resume.clone().unwrap_or_else(|| {
        let db_path = default_db_path();
        db_path
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join("agent-sessions")
            .join(format!("{session_id}.json"))
    });
    let recovered = if opts.resume.is_some() {
        Some(crate::session_journal::load(&journal_path, &cwd)?)
    } else {
        None
    };
    if opts.model.is_none() {
        if let Some(journal) = recovered.as_ref() {
            model = journal.model.clone();
        }
    }
    let mut session = AgentSession {
        client,
        base_url,
        model,
        available_models: health.available_models,
        approval: opts.approval,
        cwd,
        enable_browser: opts.enable_browser,
        mcp_path,
        max_steps,
        require_tool: opts.require_tool,
        tool_filter,
        enable_thinking: opts.enable_thinking,
        temperature: opts.temperature,
        max_tokens,
        session_id,
        journal_path,
        session_allow_all: false,
        allowed_tools: HashSet::new(),
        messages: Vec::new(),
        browser,
        mcp,
        db,
    };

    session.reset_conversation();
    if let Some(journal) = recovered {
        session.messages = journal.messages;
        session.refresh_system_prompt();
    }
    eprintln!("Sessão local: {}", session.journal_path.display());

    let result = match opts.prompt {
        Some(prompt) => {
            let trimmed = prompt.trim();
            if trimmed.is_empty() {
                bail!("O prompt informado está vazio.");
            }
            session.messages.push(json!({
                "role": "user",
                "content": trimmed
            }));
            session.run_agent_turn().await
        }
        None if opts.resume.is_some() => {
            session.messages.push(json!({"role":"user","content":
                "Retome a tarefa anterior. Verifique o estado atual antes de repetir ações com resultado desconhecido."}));
            session.run_agent_turn().await
        }
        None => {
            session.print_banner(health.version.as_deref());
            session.run_repl().await
        }
    };

    session.browser.shutdown();
    session.mcp.shutdown();
    result
}

impl AgentSession {
    fn reset_conversation(&mut self) {
        self.messages.clear();
        self.messages.push(json!({
            "role": "system",
            "content": self.build_system_prompt()
        }));
    }

    fn refresh_system_prompt(&mut self) {
        let sys = self.build_system_prompt();
        if let Some(first) = self.messages.first_mut() {
            if first.get("role").and_then(Value::as_str) == Some("system") {
                first["content"] = Value::String(sys);
                return;
            }
        }
        self.messages.insert(
            0,
            json!({
                "role": "system",
                "content": sys
            }),
        );
    }

    fn build_system_prompt(&self) -> String {
        if !self.tool_filter.is_empty() {
            let mut names: Vec<_> = self.tool_filter.iter().map(String::as_str).collect();
            names.sort_unstable();
            let mut prompt = format!(
                "Você é o agente local do TensX. Workspace: {}. Aprovação: {}.\nFerramentas disponíveis: {}.\nUse as ferramentas solicitadas, verifique o resultado e conclua. Escritas locais são relidas automaticamente. Para operações aritméticas use calculate quando disponível. Responda no idioma do usuário.",
                self.cwd.display(), self.approval, names.join(", ")
            );
            let rules = crate::studio_features::build_system_rules_prompt_for_cwd(&self.cwd.display().to_string());
            if !rules.is_empty() { prompt.push_str("\n\n"); prompt.push_str(&rules); }
            return prompt;
        }
        let os_name = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let mcp_servers = self.mcp.server_names();
        let mcp_tool_count = self.mcp.tool_schemas().len();

        let browser_section = if self.enable_browser {
            "- Navegador visual (Chrome/Chromium via CDP): ATIVADO (`browser_open`, `browser_read_page`, `browser_click`, `browser_type`, `browser_scroll`, `browser_screenshot`, `browser_close`). Use `browser_screenshot` quando precisar inspecionar visualmente páginas web ou interfaces locais."
        } else {
            "- Navegador visual (Chrome/Chromium via CDP): desativado nesta sessão (o usuário pode ativar com `/browser on` ou `--browser`)."
        };

        let mcp_section = if mcp_servers.is_empty() {
            "- Ferramentas MCP externas: nenhum servidor MCP ativo nesta sessão.".to_string()
        } else {
            format!(
                "- Ferramentas MCP externas: {} ferramenta(s) disponível(is) nos servidores [{}].",
                mcp_tool_count,
                mcp_servers.join(", ")
            )
        };

        let mut prompt = format!(
            "Você é o agente de engenharia local do TensX Studio, executando diretamente na máquina do usuário.\n\
             \n\
             Ambiente atual:\n\
             - Diretório do workspace: {cwd}\n\
             - Sistema operacional: {os} ({arch})\n\
             - Modo de aprovação atual: {mode}\n\
             \n\
             Para descobrir comandos e parâmetros do TensX, use `tensx capabilities --json` e `tensx admin describe NOME` pelo shell.\n\
             Ferramentas disponíveis:\n\
             - Sistema de arquivos: `list_dir`, `search_code`, `read_file`, `write_file`, `edit_file`\n\
             - Shell local: `run_command` (executado por padrão na raiz do workspace)\n\
             {browser}\n\
             {mcp}\n\
             \n\
             Diretrizes obrigatórias de trabalho:\n\
             1. Inspecione antes de editar: leia a estrutura e os arquivos relevantes (`list_dir`, `search_code`, `read_file`) antes de propor ou aplicar alterações.\n\
             2. Faça edições cirúrgicas: prefira `edit_file` para mudanças pontuais em arquivos existentes e use `write_file` para novos arquivos ou reescritas completas.\n\
             3. Verifique o resultado: após editar código ou configuração, execute comandos de compilação, testes ou verificação (`run_command`) quando aplicável.\n\
             4. Respeite recusas de aprovação: se o usuário negar uma ação, não insista na mesma chamada; adapte o plano ou pergunte como proceder.\n\
             5. Seja conciso, técnico e objetivo, respondendo no idioma do usuário (português do Brasil por padrão).",
            cwd = self.cwd.display(),
            os = os_name,
            arch = arch,
            mode = self.approval,
            browser = browser_section,
            mcp = mcp_section,
        );
        prompt.push_str("\n\nPara operações aritméticas, use `calculate` para obter e conferir o resultado antes de gravá-lo ou responder. Escritas locais são relidas automaticamente. Após verificar o resultado, conclua sem repetir chamadas desnecessárias.");
        let rules = crate::studio_features::build_system_rules_prompt_for_cwd(&self.cwd.display().to_string());
        if !rules.is_empty() {
            prompt.push_str("\n\n");
            prompt.push_str(&rules);
        }
        prompt
    }

    fn collect_tool_schemas(&self) -> Vec<Value> {
        let mut tools = builtin_tool_schemas(self.enable_browser);
        tools.extend(self.mcp.tool_schemas());
        if !self.tool_filter.is_empty() {
            tools.retain(|t| t.get("function").and_then(|f| f.get("name"))
                .and_then(Value::as_str).is_some_and(|name| self.tool_filter.contains(name)));
        }
        tools
    }

    fn print_banner(&self, server_version: Option<&str>) {
        let mcp_servers = self.mcp.server_names();
        let mcp_tools = self.mcp.tool_schemas().len();
        let ver_tag = server_version
            .map(|v| format!(" (servidor v{})", v))
            .unwrap_or_default();
        let browser_label = if self.enable_browser {
            format!("{}ativado{}", ANSI_GREEN, ANSI_RESET)
        } else {
            format!("{}desativado{}", ANSI_DIM, ANSI_RESET)
        };
        let mcp_label = if mcp_servers.is_empty() {
            format!("{}0 servidores{}", ANSI_DIM, ANSI_RESET)
        } else {
            format!(
                "{}{} servidor(es), {} ferramenta(s){}",
                ANSI_CYAN,
                mcp_servers.len(),
                mcp_tools,
                ANSI_RESET
            )
        };

        println!(
            "\n{bold_cyan}╭──────────────────────────────────────────────────────────────╮{reset}",
            bold_cyan = ANSI_BOLD_CYAN,
            reset = ANSI_RESET
        );
        println!(
            "{bold_cyan}│{reset}  {bold}TensX Agent CLI{reset}{ver}",
            bold_cyan = ANSI_BOLD_CYAN,
            bold = ANSI_BOLD,
            reset = ANSI_RESET,
            ver = ver_tag
        );
        println!(
            "{bold_cyan}╰──────────────────────────────────────────────────────────────╯{reset}",
            bold_cyan = ANSI_BOLD_CYAN,
            reset = ANSI_RESET
        );
        println!("  Modelo     : {}{}{}", ANSI_BOLD, self.model, ANSI_RESET);
        println!("  Servidor   : {}", self.base_url);
        println!("  Aprovação  : {}", format_mode_badge(self.approval));
        println!("  Workspace  : {}", self.cwd.display());
        println!("  Navegador  : {}", browser_label);
        println!("  MCP        : {}", mcp_label);
        println!(
            "  Comandos   : {}Digite /help para ver comandos ou /exit para sair.{}\n",
            ANSI_DIM, ANSI_RESET
        );
    }

    async fn run_repl(&mut self) -> Result<()> {
        let stdin = io::stdin();
        let mut line = String::new();

        loop {
            print!("{}tensx>{} ", ANSI_BOLD_CYAN, ANSI_RESET);
            io::stdout().flush().ok();

            line.clear();
            let read_bytes = stdin
                .read_line(&mut line)
                .context("Falha ao ler entrada do terminal")?;
            if read_bytes == 0 {
                println!("\n{}Sessão encerrada.{}", ANSI_DIM, ANSI_RESET);
                break;
            }

            let input = line.trim();
            if input.is_empty() {
                continue;
            }

            if input.starts_with('/') {
                if self.handle_slash_command(input).await {
                    break;
                }
                continue;
            }

            self.messages.push(json!({
                "role": "user",
                "content": input
            }));

            if let Err(err) = self.run_agent_turn().await {
                eprintln!(
                    "\n{}[erro]{} {:#}\n",
                    ANSI_BOLD_RED, ANSI_RESET, err
                );
            } else {
                println!();
            }
        }

        Ok(())
    }

    /// Processa comandos slash no REPL. Retorna `true` se o usuário pediu para sair.
    async fn handle_slash_command(&mut self, input: &str) -> bool {
        let mut parts = input.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
        let arg = parts.next().map(str::trim).unwrap_or("");

        match cmd.as_str() {
            "/exit" | "/quit" | "/q" => {
                println!("{}Encerrando TensX Agent...{}", ANSI_DIM, ANSI_RESET);
                return true;
            }
            "/help" | "/?" => {
                println!("\n{}Comandos disponíveis:{}", ANSI_BOLD, ANSI_RESET);
                println!("  /compact [foco]            Compacta o histórico da conversa em um resumo estruturado");
                println!("  /status                    Exibe o estado atual da sessão, contexto e estimativa de tokens");
                println!("  /mode ask|workspace|full   Altera a política de aprovação de ferramentas");
                println!("  /browser on|off            Ativa ou desativa ferramentas do navegador Chrome (CDP)");
                println!("  /model <nome>              Troca o modelo ativo para as próximas gerações");
                println!("  /mcp                       Lista servidores MCP carregados, ferramentas e caminho do mcp.json");
                println!("  /ide [alvo]                Exibe snippets de configuração para IDEs (Cline, Continue, Codex, MCP)");
                println!("  /clear                     Limpa o histórico da conversa e aprovações da sessão");
                println!("  /help                      Exibe esta ajuda");
                println!("  /exit, /quit               Encerra o agente\n");
            }
            "/compact" => {
                let focus = if arg.is_empty() { None } else { Some(arg) };
                if let Err(err) = self.compact_conversation(focus).await {
                    eprintln!(
                        "\n{}[erro]{} Falha ao compactar contexto: {:#}\n",
                        ANSI_BOLD_RED, ANSI_RESET, err
                    );
                }
            }
            "/status" => {
                self.print_session_status();
            }
            "/ide" => {
                let target = if arg.is_empty() { "all" } else { arg };
                if let Err(err) = run_ide_config(target, &self.base_url, Some(&self.model), false) {
                    eprintln!(
                        "{}[erro]{} {:#}\n",
                        ANSI_BOLD_RED, ANSI_RESET, err
                    );
                }
            }
            "/clear" => {
                self.session_allow_all = false;
                self.allowed_tools.clear();
                self.reset_conversation();
                println!(
                    "{}Histórico limpo e permissões temporárias redefinidas.{}\n",
                    ANSI_GREEN, ANSI_RESET
                );
            }
            "/mode" => {
                if arg.is_empty() {
                    println!(
                        "Modo atual: {} (opções: ask | workspace | full)\n",
                        format_mode_badge(self.approval)
                    );
                } else {
                    match parse_approval_mode_strict(arg) {
                        Some(new_mode) => {
                            self.approval = new_mode;
                            if new_mode != ApprovalMode::Full {
                                self.session_allow_all = false;
                            }
                            self.refresh_system_prompt();
                            println!(
                                "Modo de aprovação alterado para: {}\n",
                                format_mode_badge(self.approval)
                            );
                        }
                        None => {
                            println!(
                                "{}Modo inválido '{}'. Use: /mode ask | /mode workspace | /mode full{}\n",
                                ANSI_YELLOW, arg, ANSI_RESET
                            );
                        }
                    }
                }
            }
            "/browser" => {
                if arg.is_empty() {
                    let running = if self.browser.is_running() {
                        "em execução"
                    } else {
                        "sob demanda"
                    };
                    println!(
                        "Navegador: {} ({})\n",
                        if self.enable_browser { "on" } else { "off" },
                        running
                    );
                } else {
                    match arg.to_ascii_lowercase().as_str() {
                        "on" | "1" | "true" | "sim" => {
                            self.enable_browser = true;
                            self.refresh_system_prompt();
                            println!(
                                "{}Ferramentas de navegador Chrome (CDP) ativadas.{}\n",
                                ANSI_GREEN, ANSI_RESET
                            );
                        }
                        "off" | "0" | "false" | "nao" | "não" => {
                            self.enable_browser = false;
                            if self.browser.is_running() {
                                self.browser.shutdown();
                            }
                            self.refresh_system_prompt();
                            println!(
                                "{}Ferramentas de navegador desativadas.{}\n",
                                ANSI_YELLOW, ANSI_RESET
                            );
                        }
                        _ => {
                            println!(
                                "{}Uso: /browser on | /browser off{}\n",
                                ANSI_YELLOW, ANSI_RESET
                            );
                        }
                    }
                }
            }
            "/model" => {
                if arg.is_empty() {
                    println!("Modelo atual: {}{}{}", ANSI_BOLD, self.model, ANSI_RESET);
                    if !self.available_models.is_empty() {
                        println!("Disponíveis : {}", self.available_models.join(", "));
                    }
                    println!();
                } else {
                    self.model = arg.to_string();
                    if !self.available_models.is_empty()
                        && !self.available_models.iter().any(|m| m == arg)
                    {
                        println!(
                            "{}Aviso: '{}' não estava na lista inicial de /health ({}), mas será enviado ao servidor.{}",
                            ANSI_YELLOW,
                            arg,
                            self.available_models.join(", "),
                            ANSI_RESET
                        );
                    }
                    println!(
                        "{}Modelo alterado para: {}{}\n",
                        ANSI_GREEN, self.model, ANSI_RESET
                    );
                }
            }
            "/mcp" => {
                self.print_mcp_status();
            }
            _ => {
                println!(
                    "{}Comando desconhecido '{}'. Digite /help para listar os comandos.{}\n",
                    ANSI_YELLOW, cmd, ANSI_RESET
                );
            }
        }

        false
    }

    fn print_mcp_status(&self) {
        let servers = self.mcp.server_names();
        let schemas = self.mcp.tool_schemas();

        println!("\n{}Configuração MCP:{}", ANSI_BOLD, ANSI_RESET);
        println!("  Arquivo : {}", self.mcp_path.display());
        println!(
            "  Status  : {}",
            if self.mcp_path.exists() {
                "arquivo encontrado"
            } else {
                "arquivo ainda não existe"
            }
        );

        if servers.is_empty() {
            println!("  Servidores ativos: nenhum");
            println!(
                "  {}Dica: execute `tensx ide-config mcp` para ver um exemplo de mcp.json.{}\n",
                ANSI_DIM, ANSI_RESET
            );
            return;
        }

        println!("  Servidores ativos ({}): {}", servers.len(), servers.join(", "));
        println!("  Ferramentas descobertas ({}):", schemas.len());
        for schema in &schemas {
            let func = schema.get("function").unwrap_or(schema);
            let name = func.get("name").and_then(Value::as_str).unwrap_or("?");
            let desc = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let short_desc = truncate_single_line(desc, 90);
            if short_desc.is_empty() {
                println!("    - {}{}{}", ANSI_CYAN, name, ANSI_RESET);
            } else {
                println!(
                    "    - {}{}{} — {}{}{}",
                    ANSI_CYAN, name, ANSI_RESET, ANSI_DIM, short_desc, ANSI_RESET
                );
            }
        }
        println!();
    }

    fn print_session_status(&self) {
        let mcp_servers = self.mcp.server_names();
        let mcp_tools = self.mcp.tool_schemas().len();
        let total_messages = self.messages.len();
        let conversation_messages = self
            .messages
            .iter()
            .filter(|m| m.get("role").and_then(Value::as_str) != Some("system"))
            .count();
        let (est_chars, est_tokens) = estimate_context_stats(&self.messages);

        let browser_label = if self.enable_browser {
            let state = if self.browser.is_running() {
                "em execução"
            } else {
                "sob demanda"
            };
            format!("{}ativado{} ({})", ANSI_GREEN, ANSI_RESET, state)
        } else {
            format!("{}desativado{}", ANSI_DIM, ANSI_RESET)
        };

        let mcp_label = if mcp_servers.is_empty() {
            format!("{}0 servidores, 0 ferramentas{}", ANSI_DIM, ANSI_RESET)
        } else {
            format!(
                "{}{} servidor(es) [{}], {} ferramenta(s){}",
                ANSI_CYAN,
                mcp_servers.len(),
                mcp_servers.join(", "),
                mcp_tools,
                ANSI_RESET
            )
        };

        println!("\n{}Status da sessão TensX Agent:{}", ANSI_BOLD_CYAN, ANSI_RESET);
        println!("  Modelo     : {}{}{}", ANSI_BOLD, self.model, ANSI_RESET);
        println!("  Servidor   : {}", self.base_url);
        println!("  Aprovação  : {}", format_mode_badge(self.approval));
        println!("  Workspace  : {}", self.cwd.display());
        println!("  Chrome CDP : {}", browser_label);
        println!("  MCP        : {}", mcp_label);
        println!(
            "  Mensagens  : {} no contexto ({} na conversa)",
            total_messages, conversation_messages
        );
        println!(
            "  Contexto   : ~{} caracteres (~{} tokens estimados)\n",
            est_chars, est_tokens
        );
    }

    async fn compact_conversation(&mut self, focus: Option<&str>) -> Result<()> {
        if self.messages.len() < 3 {
            println!(
                "{}Nada para compactar ainda ({} mensagem(ns) no contexto).{}\n",
                ANSI_DIM,
                self.messages.len(),
                ANSI_RESET
            );
            return Ok(());
        }

        let focus_clean = focus.map(str::trim).filter(|s| !s.is_empty());
        let (chars_before, tokens_before) = estimate_context_stats(&self.messages);

        let (effective_focus, is_auto_focus) = match focus_clean {
            Some(f) => (f.to_string(), false),
            None => (crate::context_cache::infer_auto_compaction_focus(&self.messages), true),
        };

        if is_auto_focus {
            println!(
                "\n{}Compactando contexto (foco automático: {})...{}",
                ANSI_CYAN, effective_focus, ANSI_RESET
            );
        } else {
            println!(
                "\n{}Compactando contexto (foco: {})...{}",
                ANSI_CYAN, effective_focus, ANSI_RESET
            );
        }

        let compact_messages = build_compaction_messages(&self.messages, focus_clean);
        let payload = json!({
            "model": self.model,
            "messages": compact_messages,
            "stream": true,
            "enable_thinking": false,
            "max_tokens": 1024,
            "temperature": 0.1,
        });

        let turn = self.stream_chat_payload(&payload, false, 0).await?;
        let summary = turn.content.trim();
        if summary.is_empty() {
            bail!("O modelo retornou um resumo vazio; histórico original preservado.");
        }

        let system_prompt = self
            .messages
            .first()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
            .cloned()
            .unwrap_or_else(|| {
                json!({
                    "role": "system",
                    "content": self.build_system_prompt()
                })
            });

        let compacted_count =
            compact_conversation_messages(&mut self.messages, system_prompt, summary)
                .ok_or_else(|| anyhow!("Não foi possível compactar o histórico atual."))?;

        let (chars_after, tokens_after) = estimate_context_stats(&self.messages);
        println!(
            "\n{}✓ Contexto compactado:{} {} mensagens -> 1 resumo compacto {}(~{} -> ~{} tokens estimados, {} -> {} chars){}\n",
            ANSI_BOLD_GREEN,
            ANSI_RESET,
            compacted_count,
            ANSI_DIM,
            tokens_before,
            tokens_after,
            chars_before,
            chars_after,
            ANSI_RESET
        );

        Ok(())
    }

    fn save_journal(&self) -> Result<()> {
        crate::session_journal::save(&self.journal_path, &self.cwd, &self.model, &self.messages)
    }

    async fn run_agent_turn(&mut self) -> Result<()> {
        self.save_journal()?;
        let result = self.run_agent_turn_inner().await;
        let cwd = self.cwd.display().to_string();
        let payload = json!({
            "session_id": self.session_id,
            "status": if result.is_ok() { "done" } else { "error" },
            "messages": self.messages.len(),
        }).to_string();
        let _ = tokio::task::spawn_blocking(move || {
            crate::studio_features::run_hooks_for_event("on_stop", "", &cwd, &payload)
        })
        .await;
        self.save_journal()?;
        result
    }

    async fn run_agent_turn_inner(&mut self) -> Result<()> {
        let mut required_tool_used = false;
        let mut evidence = crate::tool_evidence::ToolEvidence::default();
        for step in 1..=self.max_steps {
            let tools = if evidence.is_correcting() { Vec::new() } else { self.collect_tool_schemas() };
            let turn = self.stream_completion(&tools, step).await?;
            if self.enable_thinking && turn.length_limited && turn.content.trim().is_empty()
                && turn.tool_calls.is_empty() && !turn.reasoning.is_empty()
            {
                bail!("O raciocínio atingiu o limite de tokens antes da resposta. Aumente --max-tokens ou use --no-think.");
            }

            let mut assistant_msg = json!({
                "role": "assistant",
                "content": turn.content,
            });
            if !turn.reasoning.is_empty() {
                assistant_msg["reasoning_content"] = Value::String(turn.reasoning.clone());
            }
            if !turn.tool_calls.is_empty() {
                let tcs_json: Vec<Value> = turn
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": if tc.call_type.is_empty() { "function" } else { &tc.call_type },
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                assistant_msg["tool_calls"] = Value::Array(tcs_json);
            }
            self.messages.push(assistant_msg);
            // Registra a intenção antes de executar qualquer ferramenta.
            self.save_journal()?;

            if evidence.is_correcting() && !turn.tool_calls.is_empty() {
                println!("\n{}", evidence.report());
                return Ok(());
            }
            if turn.tool_calls.is_empty() {
                if evidence.contradicts_success(&turn.content) {
                    if step < self.max_steps && evidence.request_correction() {
                        println!("\nConferindo a resposta com os resultados das ferramentas...");
                        self.messages.push(json!({"role":"user","content":evidence.correction_prompt()}));
                        continue;
                    }
                    println!("\n{}", evidence.report());
                }
                return Ok(());
            }

            let mut written_paths = Vec::new();
            for tc in turn.tool_calls {
                if self.require_tool.is_some()
                    && !required_tool_used
                    && matches!(
                        tc.name.as_str(),
                        "write_file" | "edit_file" | "apply_patch" | "execute_program"
                    )
                {
                    self.messages.push(json!({
                        "role": "tool", "tool_call_id": tc.id, "name": tc.name,
                        "content": format!("Execute a ferramenta {} com sucesso antes de gravar.", self.require_tool.as_deref().unwrap_or_default())
                    }));
                    continue;
                }
                let success = self.process_tool_call(&tc);
                self.save_journal()?;
                let output = self
                    .messages
                    .last()
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                evidence.record(&tc.name, success, output);
                if success && self.require_tool.as_deref() == Some(tc.name.as_str()) {
                    required_tool_used = true;
                }
                if success && tc.name == "write_file" {
                    if let Ok(args) = serde_json::from_str::<Value>(&tc.arguments) {
                        if let Some(path) = args.get("path").and_then(Value::as_str) {
                            written_paths.push(path.to_owned());
                        }
                    }
                }
            }
            // Verifica escritas locais pelo mesmo fluxo de hooks, aprovação e auditoria.
            for (index, path) in written_paths.into_iter().enumerate() {
                let args = json!({"path": path});
                if classify_tool_risk("read_file", &args, &self.cwd) != ToolRisk::ReadOnly {
                    continue;
                }
                let call = ReassembledToolCall {
                    id: format!("auto_verify_{step}_{index}"),
                    call_type: "function".into(),
                    name: "read_file".into(),
                    arguments: args.to_string(),
                };
                self.messages.push(json!({
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": call.id, "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments}}]
                }));
                self.process_tool_call(&call);
            }

            if step == self.max_steps {
                println!(
                    "{}[aviso]{} Limite máximo de {} passos de agente atingido neste turno.",
                    ANSI_BOLD_YELLOW, ANSI_RESET, self.max_steps
                );
            }
        }

        bail!("Limite máximo de {} passos atingido antes da conclusão", self.max_steps)
    }

    async fn stream_completion(&self, tools: &[Value], step: usize) -> Result<StreamedTurn> {
        let mut payload = json!({
            "model": self.model,
            "messages": self.messages,
            "stream": true,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
        });
        if !tools.is_empty() {
            payload["tools"] = Value::Array(tools.to_vec());
        }

        self.stream_chat_payload(&payload, self.enable_thinking, step)
            .await
    }

    async fn stream_chat_payload(
        &self,
        payload: &Value,
        show_thinking: bool,
        step: usize,
    ) -> Result<StreamedTurn> {
        let endpoint = format!("{}/v1/chat/completions", self.base_url);

        let resp = self
            .client
            .post(&endpoint)
            .json(payload)
            .send()
            .await
            .with_context(|| {
                format!(
                    "Falha ao conectar em {}. Verifique se `tensx serve` continua em execução.",
                    endpoint
                )
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let detail = extract_error_message(&body).unwrap_or(body);
            bail!("Servidor TensX retornou HTTP {}: {}", status, detail.trim());
        }

        let mut full_content = String::new();
        let mut full_reasoning = String::new();
        let mut tool_calls_map: BTreeMap<usize, ReassembledToolCall> = BTreeMap::new();
        let mut line_buf: Vec<u8> = Vec::new();

        let mut in_reasoning = false;
        let mut printed_any = false;
        let mut last_char_was_nl = true;

        let mut stream = resp.bytes_stream();
        let mut done = false;
        let mut length_limited = false;

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.context("Erro durante leitura do stream SSE")?;
            line_buf.extend_from_slice(&chunk);

            while let Some(nl_pos) = line_buf.iter().position(|&b| b == b'\n') {
                let mut raw_line: Vec<u8> = line_buf.drain(..=nl_pos).collect();
                if raw_line.last() == Some(&b'\n') {
                    raw_line.pop();
                }
                if raw_line.last() == Some(&b'\r') {
                    raw_line.pop();
                }

                let line_str = String::from_utf8_lossy(&raw_line);
                length_limited |= sse_length_limited(&line_str);
                if process_sse_line(
                    &line_str,
                    show_thinking,
                    &mut full_content,
                    &mut full_reasoning,
                    &mut tool_calls_map,
                    &mut in_reasoning,
                    &mut printed_any,
                    &mut last_char_was_nl,
                ) {
                    done = true;
                    break;
                }
            }

            if done {
                break;
            }
        }

        if !done && !line_buf.is_empty() {
            while matches!(line_buf.last(), Some(b'\n' | b'\r')) {
                line_buf.pop();
            }
            let line_str = String::from_utf8_lossy(&line_buf);
            length_limited |= sse_length_limited(&line_str);
            let _ = process_sse_line(
                &line_str,
                show_thinking,
                &mut full_content,
                &mut full_reasoning,
                &mut tool_calls_map,
                &mut in_reasoning,
                &mut printed_any,
                &mut last_char_was_nl,
            );
        }

        if in_reasoning {
            print!("{}", ANSI_RESET);
            io::stdout().flush().ok();
        }
        if printed_any && !last_char_was_nl {
            println!();
        }

        let tool_calls: Vec<ReassembledToolCall> = tool_calls_map
            .into_iter()
            .filter(|(_, tc)| !tc.name.trim().is_empty())
            .map(|(idx, mut tc)| {
                if tc.id.trim().is_empty() {
                    tc.id = format!("call_step{}_{}", step, idx);
                }
                if tc.call_type.trim().is_empty() {
                    tc.call_type = "function".to_string();
                }
                tc
            })
            .collect();

        Ok(StreamedTurn {
            content: full_content,
            reasoning: full_reasoning,
            tool_calls,
            length_limited,
        })
    }

    fn process_tool_call(&mut self, tc: &ReassembledToolCall) -> bool {
        self.process_tool_call_with_deadline(tc, None)
    }

    fn process_tool_call_with_deadline(
        &mut self,
        tc: &ReassembledToolCall,
        deadline: Option<std::time::Instant>,
    ) -> bool {
        if !self.enable_browser && tc.name.starts_with("browser_") {
            let message = "Navegador desativado nesta sessão.";
            self.audit_log(&tc.name, ApprovalDecision::Denied, &tc.arguments, false, message);
            self.messages.push(json!({
                "role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": message
            }));
            return false;
        }
        if !self.tool_filter.is_empty() && !self.tool_filter.contains(&tc.name) {
            self.messages.push(json!({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                "content": "Ferramenta indisponível nesta sessão. Use uma das ferramentas oferecidas."}));
            return false;
        }
        let parsed_args: std::result::Result<Value, serde_json::Error> =
            if tc.arguments.trim().is_empty() {
                Ok(json!({}))
            } else {
                serde_json::from_str(&tc.arguments)
            };

        let args = match parsed_args {
            Ok(v) => v,
            Err(err) => {
                let err_msg = format!(
                    "Erro ao interpretar argumentos JSON da ferramenta '{}': {}. Envie um objeto JSON válido.",
                    tc.name, err
                );
                println!(
                    "{}✗ [{}]{} argumentos JSON inválidos: {}",
                    ANSI_RED, tc.name, ANSI_RESET, err
                );
                self.audit_log(
                    &tc.name,
                    ApprovalDecision::Auto,
                    &tc.arguments,
                    false,
                    &err_msg,
                );
                self.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": err_msg,
                }));
                return false;
            }
        };

        let hook = crate::studio_features::run_hooks_for_event(
            "pre_tool", &tc.name, &self.cwd.display().to_string(), &args.to_string(),
        );
        if hook.blocked {
            let message = format!("Ferramenta '{}' bloqueada por hook pre_tool: {}", tc.name, hook.outputs.join("\n"));
            println!("{}⊘ [{}]{} bloqueada por hook.", ANSI_YELLOW, tc.name, ANSI_RESET);
            self.audit_log(&tc.name, ApprovalDecision::HookBlocked, &tc.arguments, false, &message);
            self.messages.push(json!({
                "role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": message
            }));
            return false;
        }

        let risk = classify_tool_risk(&tc.name, &args, &self.cwd);
        let preview = preview_action(&tc.name, &args, &self.cwd);
        let requires_prompt = needs_approval(
            self.approval,
            risk,
            self.session_allow_all,
            &self.allowed_tools,
            &tc.name,
        );

        let decision = if requires_prompt {
            self.prompt_user_approval(&tc.name, risk, &preview)
        } else {
            ApprovalDecision::Auto
        };

        if decision == ApprovalDecision::Denied {
            let denied_msg = format!(
                "Ação negada pelo usuário para a ferramenta '{}'. Adapte sua estratégia ou pergunte ao usuário antes de tentar outra abordagem.",
                tc.name
            );
            println!(
                "{}⊘ [{}]{} ação negada pelo usuário.",
                ANSI_YELLOW, tc.name, ANSI_RESET
            );
            self.audit_log(&tc.name, decision, &preview, false, &denied_msg);
            self.messages.push(json!({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": denied_msg,
            }));
            return false;
        }

        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            let message = "Tempo do programa excedido. A chamada não foi executada.";
            self.audit_log(&tc.name, ApprovalDecision::Denied, &preview, false, message);
            self.messages
                .push(json!({"role":"tool","tool_call_id":tc.id,"name":tc.name,"content":message}));
            return false;
        }
        let summary_line = truncate_single_line(&preview, 100);
        println!(
            "{}▶ [{}]{} {}{}{}",
            ANSI_CYAN, tc.name, ANSI_RESET, ANSI_DIM, summary_line, ANSI_RESET
        );

        let result = if tc.name == "execute_program" {
            self.execute_program(&args)
        } else {
            execute_tool(&tc.name, &args, &self.cwd, &mut self.browser, &mut self.mcp)
        };

        let post_payload = json!({
            "tool": tc.name, "ok": result.ok,
            "output": result.output.chars().take(4000).collect::<String>(),
        }).to_string();
        let _ = crate::studio_features::run_hooks_for_event(
            "post_tool", &tc.name, &self.cwd.display().to_string(), &post_payload,
        );

        self.audit_log(&tc.name, decision, &preview, result.ok, &result.output);
        print_tool_result_summary(&tc.name, &result);

        let ok = result.ok;
        let tool_text = crate::tool_evidence::tool_result_text(&tc.name, ok, &result.output);
        let content_value = if let Some(b64) = result.image_base64 {
            json!([
                {
                    "type": "text",
                    "text": tool_text
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:image/png;base64,{}", b64)
                    }
                }
            ])
        } else {
            Value::String(tool_text)
        };

        self.messages.push(json!({
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.name,
            "content": content_value,
        }));
        ok
    }

    fn execute_program(&mut self, args: &Value) -> crate::agent_tools::ToolExecResult {
        use crate::agent_tools::ToolExecResult;
        use crate::programmatic_runtime::{self, ProgramEvent};
        let result = |ok, output| ToolExecResult {
            ok,
            output,
            image_base64: None,
            diff_preview: None,
        };
        let Some(code) = args.get("code").and_then(Value::as_str) else {
            return result(false, "Informe code como string.".into());
        };
        let deadline = std::time::Instant::now() + programmatic_runtime::PROGRAM_TIMEOUT;
        let mut events = match programmatic_runtime::start(code.to_owned()) {
            Ok(events) => events,
            Err(err) => return result(false, err.to_string()),
        };
        let schemas = self.collect_tool_schemas();
        loop {
            match events.try_recv() {
                Ok(ProgramEvent::Call(call)) => self.process_program_call(call, &schemas, deadline),
                Ok(ProgramEvent::Batch(calls)) => {
                    self.process_program_batch(calls, &schemas, deadline);
                }
                Ok(ProgramEvent::Finished(Ok(value))) => return result(true, value.to_string()),
                Ok(ProgramEvent::Finished(Err(err))) => return result(false, err.to_string()),
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    std::thread::sleep(std::time::Duration::from_millis(10))
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                    return result(false, "Runtime encerrado.".into())
                }
            }
        }
    }

    fn process_program_batch(
        &mut self,
        calls: Vec<crate::programmatic_runtime::ProgramCall>,
        schemas: &[Value],
        deadline: std::time::Instant,
    ) {
        use crate::programmatic_runtime::batch_eligible;
        let parallel = calls.iter().all(|c| {
            batch_eligible(&c.name)
                && schemas.iter().any(|s| {
                    s.pointer("/function/name").and_then(Value::as_str) == Some(c.name.as_str())
                })
                && classify_tool_risk(&c.name, &c.args, &self.cwd) == ToolRisk::ReadOnly
        });
        if !parallel {
            for call in calls {
                self.process_program_call(call, schemas, deadline);
            }
            return;
        }
        let cwd = self.cwd.clone();
        let results = std::thread::scope(|scope| {
            let workers: Vec<_> = calls
                .into_iter()
                .map(|call| {
                    let cwd = &cwd;
                    scope.spawn(move || {
                        let hook = crate::studio_features::run_hooks_for_event(
                            "pre_tool",
                            &call.name,
                            &cwd.display().to_string(),
                            &call.args.to_string(),
                        );
                        let result = if hook.blocked || std::time::Instant::now() >= deadline {
                            crate::agent_tools::ToolExecResult {
                                ok: false,
                                output: "Ação bloqueada ou tempo excedido.".into(),
                                image_base64: None,
                                diff_preview: None,
                            }
                        } else {
                            let result = crate::agent_tools::execute_builtin_tool_with_context(
                                &call.name,
                                &call.args,
                                cwd,
                                &crate::agent_tools::AgentToolContext::new(),
                            )
                            .unwrap_or_else(|| {
                                crate::agent_tools::ToolExecResult {
                                    ok: false,
                                    output: "Ferramenta desconhecida.".into(),
                                    image_base64: None,
                                    diff_preview: None,
                                }
                            });
                            let _ = crate::studio_features::run_hooks_for_event(
                                "post_tool",
                                &call.name,
                                &cwd.display().to_string(),
                                &json!({"tool":call.name,"ok":result.ok,"output":result.output})
                                    .to_string(),
                            );
                            result
                        };
                        (call, result)
                    })
                })
                .collect();
            workers
                .into_iter()
                .filter_map(|worker| worker.join().ok())
                .collect::<Vec<_>>()
        });
        for (call, result) in results {
            let preview = preview_action(&call.name, &call.args, &self.cwd);
            self.audit_log(
                &call.name,
                ApprovalDecision::Auto,
                &preview,
                result.ok,
                &result.output,
            );
            let _ = call
                .reply
                .send(json!({"ok":result.ok,"output":result.output}));
        }
    }

    fn process_program_call(
        &mut self,
        call: crate::programmatic_runtime::ProgramCall,
        schemas: &[Value],
        deadline: std::time::Instant,
    ) {
        let available = schemas.iter().any(|s| {
            s.pointer("/function/name").and_then(Value::as_str) == Some(call.name.as_str())
        });
        if !available {
            let _ = call
                .reply
                .send(json!({"ok":false,"output":"Ferramenta indisponível."}));
            return;
        }
        let tc = ReassembledToolCall {
            id: "program_child".into(),
            call_type: "function".into(),
            name: call.name,
            arguments: call.args.to_string(),
        };
        let history_len = self.messages.len();
        let ok = self.process_tool_call_with_deadline(&tc, Some(deadline));
        let output = self
            .messages
            .last()
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        self.messages.truncate(history_len);
        let _ = call.reply.send(json!({"ok":ok,"output":output}));
    }

    fn prompt_user_approval(
        &mut self,
        tool_name: &str,
        risk: ToolRisk,
        preview: &str,
    ) -> ApprovalDecision {
        let (border_color, badge) = match risk {
            ToolRisk::ReadOnly => (ANSI_CYAN, format!("{}LEITURA{}", ANSI_BOLD_CYAN, ANSI_RESET)),
            ToolRisk::WorkspaceWrite => (
                ANSI_YELLOW,
                format!("{}ESCRITA NO PROJETO{}", ANSI_BOLD_YELLOW, ANSI_RESET),
            ),
            ToolRisk::ExternalOrDangerous => (
                ANSI_RED,
                format!("{}EXTERNO / ALTO RISCO{}", ANSI_BOLD_RED, ANSI_RESET),
            ),
        };

        println!(
            "\n{c}┌─ Aprovação necessária ───────────────────────────────────────{r}",
            c = border_color,
            r = ANSI_RESET
        );
        println!(
            "{c}│{r} Ferramenta : {b}{tool}{r}",
            c = border_color,
            r = ANSI_RESET,
            b = ANSI_BOLD,
            tool = tool_name
        );
        println!(
            "{c}│{r} Risco      : {badge}",
            c = border_color,
            r = ANSI_RESET,
            badge = badge
        );
        for line in preview.lines() {
            println!("{c}│{r} {line}", c = border_color, r = ANSI_RESET, line = line);
        }
        println!(
            "{c}└──────────────────────────────────────────────────────────────{r}",
            c = border_color,
            r = ANSI_RESET
        );

        print!(
            "[s] Permitir  [t] Permitir sempre esta ferramenta  [a] Permitir tudo na sessão  [n] Negar > "
        );
        io::stdout().flush().ok();

        let mut answer = String::new();
        if io::stdin().read_line(&mut answer).is_err() {
            return ApprovalDecision::Denied;
        }

        match answer.trim().to_ascii_lowercase().as_str() {
            "s" | "y" | "sim" | "yes" => ApprovalDecision::Approved,
            "t" | "tool" => {
                self.allowed_tools.insert(tool_name.to_string());
                println!(
                    "{}Ferramenta '{}' liberada para o restante desta sessão.{}",
                    ANSI_GREEN, tool_name, ANSI_RESET
                );
                ApprovalDecision::Approved
            }
            "a" | "all" | "tudo" => {
                self.session_allow_all = true;
                println!(
                    "{}Todas as ferramentas foram liberadas para esta sessão.{}",
                    ANSI_YELLOW, ANSI_RESET
                );
                ApprovalDecision::Approved
            }
            _ => ApprovalDecision::Denied,
        }
    }

    fn audit_log(
        &self,
        tool_name: &str,
        decision: ApprovalDecision,
        args_preview: &str,
        ok: bool,
        output_preview: &str,
    ) {
        if let Some(ref db) = self.db {
            let _ = db.log_agent_action(
                &self.session_id,
                tool_name,
                &self.approval.to_string(),
                decision.as_audit_str(),
                args_preview,
                ok,
                output_preview,
            );
        }
    }
}

/// Gera e exibe (ou grava, no caso do Continue.dev) instruções e snippets de configuração
/// para integrar o servidor local do TensX em IDEs e clientes MCP.
pub fn run_ide_config(ide: &str, url: &str, model: Option<&str>, write: bool) -> Result<()> {
    let target = ide.trim().to_ascii_lowercase();
    match target.as_str() {
        "all" | "cline" | "roo" | "continue" | "codex" | "antigravity" | "mcp" => {}
        _ => {
            bail!(
                "Alvo IDE desconhecido: '{}'. Valores suportados: all, cline, roo, continue, codex, antigravity, mcp.",
                ide
            );
        }
    }

    let base_url = normalize_base_url(url);
    let model_id = model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_MODEL_ID);
    let openai_base = format!("{}/v1", base_url);

    println!(
        "\n{}TensX — Configuração de IDEs e MCPs{}",
        ANSI_BOLD_CYAN, ANSI_RESET
    );
    println!("  Endpoint OpenAI : {}", openai_base);
    println!("  Modelo padrão   : {}\n", model_id);

    if matches!(target.as_str(), "all" | "cline" | "roo") {
        println!(
            "{}1. VS Code — Cline / Roo Code{}",
            ANSI_BOLD, ANSI_RESET
        );
        println!("   Abra as configurações da extensão (Cline ou Roo Code) e preencha:");
        println!("   - API Provider   : OpenAI Compatible");
        println!("   - Base URL       : {}", openai_base);
        println!("   - API Key        : tensx-local");
        println!("   - Model ID       : {}", model_id);
        println!("   - Context Window : 16384");
        println!("   Dica: mantenha `tensx serve` em execução antes de iniciar tarefas na IDE.\n");
    }

    if matches!(target.as_str(), "all" | "continue") {
        let continue_yaml = build_continue_config_yaml(&openai_base, model_id);
        let continue_path = default_continue_config_path();

        println!("{}2. VS Code — Continue.dev{}", ANSI_BOLD, ANSI_RESET);
        println!("   Arquivo: {}", continue_path.display());
        println!("   Snippet YAML:\n");
        for line in continue_yaml.lines() {
            println!("   {}", line);
        }
        println!();

        if write {
            write_continue_config(&continue_path, &openai_base, model_id, &continue_yaml)?;
        } else {
            println!(
                "   {}Dica: execute com `--write` para gravar/atualizar automaticamente {}.{}\n",
                ANSI_DIM,
                continue_path.display(),
                ANSI_RESET
            );
        }
    }

    if matches!(target.as_str(), "all" | "codex" | "antigravity") {
        println!(
            "{}3. Terminal da IDE (VS Code / Antigravity / estilo Codex){}",
            ANSI_BOLD, ANSI_RESET
        );
        println!("   Execute o agente nativo do TensX diretamente no terminal integrado do projeto:");
        println!(
            "   - Modo equilibrado (auto-aprova leituras/edições no workspace):"
        );
        println!(
            "     tensx agent --approval workspace --url {} --model {}",
            base_url, model_id
        );
        println!(
            "   - Modo autônomo completo com navegador visual (Chrome CDP):"
        );
        println!(
            "     tensx agent --approval full --browser --url {} --model {}",
            base_url, model_id
        );
        println!("   - Variáveis de ambiente para CLIs compatíveis com OpenAI:");
        println!("     OPENAI_BASE_URL={}", openai_base);
        println!("     OPENAI_API_KEY=tensx-local\n");
    }

    if matches!(target.as_str(), "all" | "mcp") {
        let mcp_path = default_mcp_config_path();
        println!("{}4. Servidores MCP (Model Context Protocol){}", ANSI_BOLD, ANSI_RESET);
        println!("   Caminho do arquivo: {}", mcp_path.display());
        println!("   Exemplo de `mcp.json` (compatível com Claude Desktop, Cursor e Antigravity):\n");
        let example = json!({
            "mcpServers": {
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
                },
                "fetch": {
                    "command": "uvx",
                    "args": ["mcp-server-fetch"]
                }
            }
        });
        let pretty = serde_json::to_string_pretty(&example).unwrap_or_default();
        for line in pretty.lines() {
            println!("   {}", line);
        }
        println!();
        println!(
            "   Você também pode adicionar e gerenciar servidores MCP visualmente no TensX Studio ({}/).\n",
            DEFAULT_SERVER_URL
        );
    }

    Ok(())
}

async fn fetch_server_health(client: &reqwest::Client, base_url: &str) -> Result<ServerHealth> {
    let health_url = format!("{}/health", base_url);
    let resp = client.get(&health_url).send().await.map_err(|err| {
        anyhow!(
            "Não foi possível conectar ao servidor TensX em {}.\n\
             Certifique-se de que o servidor está rodando antes de iniciar o agente:\n\
             \n  tensx serve --models-dir <pasta-dos-modelos>\n\
             ou:\n\
             \n  tensx serve <caminho-do-modelo.tensx>\n\
             \nDetalhe da conexão: {}",
            health_url,
            err
        )
    })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!(
            "Servidor TensX respondeu HTTP {} em {}: {}",
            status,
            health_url,
            body.trim()
        );
    }

    let body: Value = resp
        .json()
        .await
        .context("Resposta JSON inválida recebida de GET /health")?;

    let active_model = body
        .get("active_model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let available_models = body
        .get("available_models")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let version = body
        .get("version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    Ok(ServerHealth {
        active_model,
        available_models,
        version,
    })
}

fn resolve_target_model(requested: Option<&str>, health: &ServerHealth) -> String {
    if let Some(m) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return m.to_string();
    }
    if let Some(ref active) = health.active_model {
        return active.clone();
    }
    if health
        .available_models
        .iter()
        .any(|m| m == DEFAULT_MODEL_ID)
    {
        return DEFAULT_MODEL_ID.to_string();
    }
    if let Some(first) = health.available_models.first() {
        return first.clone();
    }
    DEFAULT_MODEL_ID.to_string()
}

fn sse_length_limited(line: &str) -> bool {
    let Some(data) = line.trim().strip_prefix("data:") else { return false; };
    serde_json::from_str::<Value>(data.trim()).ok()
        .and_then(|v| v.pointer("/choices/0/finish_reason").and_then(Value::as_str).map(str::to_owned))
        .as_deref() == Some("length")
}

#[allow(clippy::too_many_arguments)]
fn process_sse_line(
    line: &str,
    enable_thinking: bool,
    full_content: &mut String,
    full_reasoning: &mut String,
    tool_calls_map: &mut BTreeMap<usize, ReassembledToolCall>,
    in_reasoning: &mut bool,
    printed_any: &mut bool,
    last_char_was_nl: &mut bool,
) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return false;
    }

    let Some(data_raw) = trimmed.strip_prefix("data:") else {
        return false;
    };
    let data = data_raw.trim();
    if data.is_empty() {
        return false;
    }
    if data == "[DONE]" {
        return true;
    }

    let Ok(chunk) = serde_json::from_str::<Value>(data) else {
        return false;
    };

    let Some(delta) = chunk
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("delta"))
    else {
        return false;
    };

    if let Some(reason_piece) = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
    {
        if !reason_piece.is_empty() {
            full_reasoning.push_str(reason_piece);
            if enable_thinking {
                if !*in_reasoning {
                    print!("{}[raciocínio] ", ANSI_GRAY);
                    *in_reasoning = true;
                }
                print!("{}", reason_piece);
                io::stdout().flush().ok();
                *printed_any = true;
                *last_char_was_nl = reason_piece.ends_with('\n');
            }
        }
    }

    if let Some(content_piece) = delta.get("content").and_then(Value::as_str) {
        if !content_piece.is_empty() {
            full_content.push_str(content_piece);
            if *in_reasoning {
                print!("{}\n", ANSI_RESET);
                *in_reasoning = false;
            }
            print!("{}", content_piece);
            io::stdout().flush().ok();
            *printed_any = true;
            *last_char_was_nl = content_piece.ends_with('\n');
        }
    }

    if let Some(tc_deltas) = delta.get("tool_calls").and_then(Value::as_array) {
        for (pos, tc_val) in tc_deltas.iter().enumerate() {
            let idx = resolve_tool_call_index(tc_val, pos, tool_calls_map);
            let entry = tool_calls_map.entry(idx).or_default();

            if let Some(id_part) = tc_val.get("id").and_then(Value::as_str) {
                if !id_part.is_empty() && entry.id != id_part {
                    entry.id.push_str(id_part);
                }
            }
            if let Some(kind) = tc_val.get("type").and_then(Value::as_str) {
                if !kind.is_empty() {
                    entry.call_type = kind.to_string();
                }
            }
            if let Some(func) = tc_val.get("function") {
                if let Some(name_part) = func.get("name").and_then(Value::as_str) {
                    entry.name.push_str(name_part);
                }
                if let Some(args_val) = func.get("arguments") {
                    match args_val {
                        Value::String(s) => entry.arguments.push_str(s),
                        Value::Null => {}
                        other => entry.arguments.push_str(&other.to_string()),
                    }
                }
            }
        }
    }

    false
}

fn resolve_tool_call_index(
    tc_val: &Value,
    pos: usize,
    map: &BTreeMap<usize, ReassembledToolCall>,
) -> usize {
    if let Some(explicit) = tc_val.get("index").and_then(Value::as_u64) {
        return explicit as usize;
    }
    if let Some(id) = tc_val
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if let Some((&existing_idx, _)) = map.iter().find(|(_, v)| v.id == id) {
            return existing_idx;
        }
        if map.contains_key(&pos) {
            return map.keys().next_back().map(|k| k + 1).unwrap_or(pos);
        }
    }
    pos
}

fn print_tool_result_summary(tool_name: &str, result: &crate::agent_tools::ToolExecResult) {
    if result.ok {
        print!("  {}✓ [{}]{}", ANSI_BOLD_GREEN, tool_name, ANSI_RESET);
    } else {
        print!("  {}✗ [{}]{}", ANSI_BOLD_RED, tool_name, ANSI_RESET);
    }

    if result.image_base64.is_some() {
        print!(" {}[screenshot PNG anexado à visão]{}", ANSI_CYAN, ANSI_RESET);
    }
    println!();

    if let Some(ref diff) = result.diff_preview {
        for line in diff.lines().take(24) {
            if line.starts_with('+') && !line.starts_with("+++") {
                println!("    {}{}{}", ANSI_GREEN, line, ANSI_RESET);
            } else if line.starts_with('-') && !line.starts_with("---") {
                println!("    {}{}{}", ANSI_RED, line, ANSI_RESET);
            } else {
                println!("    {}{}{}", ANSI_DIM, line, ANSI_RESET);
            }
        }
    }

    let trimmed = result.output.trim();
    if !trimmed.is_empty() {
        let preview = truncate_multiline(trimmed, 6, 480);
        for line in preview.lines() {
            println!("    {}{}{}", ANSI_DIM, line, ANSI_RESET);
        }
    }
}

fn format_mode_badge(mode: ApprovalMode) -> String {
    match mode {
        ApprovalMode::Ask => format!("{}ask{} (aprova escritas, shell, navegador e MCP)", ANSI_CYAN, ANSI_RESET),
        ApprovalMode::Workspace => format!("{}workspace{} (auto-aprova ações seguras no projeto)", ANSI_YELLOW, ANSI_RESET),
        ApprovalMode::Full => format!("{}full{} (autônomo total, com auditoria)", ANSI_RED, ANSI_RESET),
    }
}

fn parse_approval_mode_strict(s: &str) -> Option<ApprovalMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ask" => Some(ApprovalMode::Ask),
        "workspace" => Some(ApprovalMode::Workspace),
        "full" => Some(ApprovalMode::Full),
        _ => None,
    }
}

fn normalize_base_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        DEFAULT_SERVER_URL.to_string()
    } else {
        trimmed.to_string()
    }
}

fn extract_error_message(body: &str) -> Option<String> {
    let val: Value = serde_json::from_str(body).ok()?;
    val.get("error")
        .and_then(|e| e.get("message").or(Some(e)))
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    let mut count = 0usize;
    for ch in flat.chars() {
        if count >= max_chars {
            out.push_str("...");
            return out;
        }
        out.push(ch);
        count += 1;
    }
    out
}

fn truncate_multiline(s: &str, max_lines: usize, max_chars: usize) -> String {
    let mut out = String::new();
    let mut chars_used = 0usize;
    let total_lines = s.lines().count();

    for (idx, line) in s.lines().enumerate() {
        if idx >= max_lines {
            out.push_str(&format!(
                "... (+{} linha(s) omitida(s))",
                total_lines.saturating_sub(max_lines)
            ));
            return out;
        }
        if idx > 0 {
            out.push('\n');
            chars_used += 1;
        }
        for ch in line.chars() {
            if chars_used >= max_chars {
                out.push_str("...");
                return out;
            }
            out.push(ch);
            chars_used += 1;
        }
    }

    out
}

fn estimate_context_stats(messages: &[Value]) -> (usize, usize) {
    let mut total_chars = 0usize;

    for msg in messages {
        if let Some(content) = msg.get("content") {
            match content {
                Value::String(s) => total_chars += s.chars().count(),
                Value::Array(parts) => {
                    for part in parts {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            total_chars += text.chars().count();
                        } else if part.get("type").and_then(Value::as_str) == Some("image_url") {
                            total_chars += 256;
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(reasoning) = msg.get("reasoning_content").and_then(Value::as_str) {
            total_chars += reasoning.chars().count();
        }

        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        total_chars += name.chars().count();
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        total_chars += args.chars().count();
                    }
                }
            }
        }
    }

    let est_tokens = total_chars.div_ceil(4);
    (total_chars, est_tokens)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("... [truncado]");
            return out;
        }
        out.push(ch);
    }
    out
}

fn format_message_content_for_compaction(content: &Value, max_chars: usize) -> String {
    match content {
        Value::String(s) => truncate_chars(s.trim(), max_chars),
        Value::Array(parts) => {
            let mut pieces = Vec::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        pieces.push(trimmed.to_string());
                    }
                } else if part.get("type").and_then(Value::as_str) == Some("image_url") {
                    pieces.push("[screenshot/imagem anexada]".to_string());
                }
            }
            truncate_chars(&pieces.join("\n"), max_chars)
        }
        _ => String::new(),
    }
}

fn build_compaction_messages(messages: &[Value], focus: Option<&str>) -> Vec<Value> {
    let mut sections = Vec::new();

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" {
            continue;
        }

        let content_text = msg
            .get("content")
            .map(|c| format_message_content_for_compaction(c, 2400))
            .unwrap_or_default();

        match role {
            "user" => {
                if !content_text.is_empty() {
                    sections.push(format!("### Usuário\n{}", content_text));
                }
            }
            "assistant" => {
                let mut block = String::from("### Assistente");
                if !content_text.is_empty() {
                    block.push('\n');
                    block.push_str(&content_text);
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(func) = tc.get("function") {
                            let name = func.get("name").and_then(Value::as_str).unwrap_or("?");
                            let args = func.get("arguments").and_then(Value::as_str).unwrap_or("{}");
                            let short_args = truncate_single_line(args, 240);
                            block.push_str(&format!(
                                "\n- Ferramenta chamada: `{}`({})",
                                name, short_args
                            ));
                        }
                    }
                }
                if block != "### Assistente" {
                    sections.push(block);
                }
            }
            "tool" => {
                let tool_name = msg
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("ferramenta");
                if !content_text.is_empty() {
                    sections.push(format!(
                        "### Resultado da ferramenta ({})\n{}",
                        tool_name, content_text
                    ));
                }
            }
            other if !other.is_empty() && !content_text.is_empty() => {
                sections.push(format!("### {}\n{}", other, content_text));
            }
            _ => {}
        }
    }

    let focus_section = match focus.map(str::trim).filter(|s| !s.is_empty()) {
        Some(f) => format!(
            "\nFoco prioritário indicado pelo usuário: {}\nDê atenção especial aos detalhes ligados a esse foco sem omitir o estado essencial da sessão.\n",
            f
        ),
        None => {
            let auto_focus = crate::context_cache::infer_auto_compaction_focus(messages);
            format!(
                "\nFoco detectado automaticamente a partir do contexto: {}\nPriorize esse foco automaticamente e preserve o estado essencial da sessão.\n",
                auto_focus
            )
        }
    };

    let transcript = sections.join("\n\n");
    let user_prompt = format!(
        "Resuma a conversa abaixo em português do Brasil (pt-BR), preservando obrigatoriamente:\n\
         - Objetivo do usuário\n\
         - Decisões tomadas\n\
         - Arquivos criados ou editados\n\
         - Comandos executados e resultados importantes\n\
         - Próximos passos pendentes\n\
         {focus}\
         Seja objetivo, use tópicos claros e responda apenas com o resumo estruturado.\n\
         \n\
         <historico_da_conversa>\n\
         {transcript}\n\
         </historico_da_conversa>",
        focus = focus_section,
        transcript = transcript
    );

    vec![
        json!({
            "role": "system",
            "content": "Você é um assistente técnico especializado em compactar históricos de sessões de engenharia de software em português do Brasil (pt-BR). Produza um resumo fiel, estruturado e conciso para continuação do trabalho, sem inventar fatos."
        }),
        json!({
            "role": "user",
            "content": user_prompt
        }),
    ]
}

fn compact_conversation_messages(
    messages: &mut Vec<Value>,
    system_prompt: Value,
    summary: &str,
) -> Option<usize> {
    if messages.len() < 3 {
        return None;
    }
    let trimmed_summary = summary.trim();
    if trimmed_summary.is_empty() {
        return None;
    }

    let compacted_count = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) != Some("system"))
        .count();

    messages.clear();
    messages.push(system_prompt);
    messages.push(json!({
        "role": "assistant",
        "content": format!("[Contexto compactado]\n\n{}", trimmed_summary),
    }));

    Some(compacted_count)
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn default_continue_config_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return PathBuf::from(profile).join(".continue").join("config.yaml");
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".continue").join("config.yaml");
        }
    }
    PathBuf::from(".continue").join("config.yaml")
}

fn build_continue_model_entry(openai_base: &str, model_id: &str) -> String {
    format!(
        "  - name: TensX ({model})\n\
         \x20   provider: openai\n\
         \x20   apiBase: {base}\n\
         \x20   apiKey: tensx-local\n\
         \x20   model: {model}\n\
         \x20   roles:\n\
         \x20     - chat\n\
         \x20     - edit\n\
         \x20     - apply\n",
        model = model_id,
        base = openai_base
    )
}

fn build_continue_config_yaml(openai_base: &str, model_id: &str) -> String {
    format!(
        "name: TensX Local\n\
         version: 1.0.0\n\
         schema: v1\n\
         models:\n{}",
        build_continue_model_entry(openai_base, model_id)
    )
}

fn write_continue_config(
    path: &Path,
    openai_base: &str,
    model_id: &str,
    full_yaml: &str,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("Falha ao criar diretório {}", parent.display())
            })?;
        }
    }

    if path.exists() {
        let existing = std::fs::read_to_string(path)
            .with_context(|| format!("Falha ao ler {}", path.display()))?;

        if existing.contains(&format!("apiBase: {}", openai_base))
            && existing.contains(&format!("model: {}", model_id))
        {
            println!(
                "   {}Continue.dev já contém uma entrada para '{}' em {} (nenhuma alteração necessária).{}\n",
                ANSI_GREEN,
                model_id,
                path.display(),
                ANSI_RESET
            );
            return Ok(());
        }

        let backup_path = path.with_extension("yaml.bak");
        std::fs::copy(path, &backup_path).with_context(|| {
            format!(
                "Falha ao criar backup de {} em {}",
                path.display(),
                backup_path.display()
            )
        })?;
        println!(
            "   {}Backup criado em: {}{}",
            ANSI_DIM,
            backup_path.display(),
            ANSI_RESET
        );

        let updated = if existing.trim().is_empty() {
            full_yaml.to_string()
        } else {
            let entry = build_continue_model_entry(openai_base, model_id);
            let mut out = String::with_capacity(existing.len() + entry.len() + 32);
            let mut inserted = false;
            for line in existing.lines() {
                out.push_str(line);
                out.push('\n');
                if !inserted && line.trim() == "models:" {
                    out.push_str(&entry);
                    inserted = true;
                }
            }
            if !inserted {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("\nmodels:\n");
                out.push_str(&entry);
            }
            out
        };

        std::fs::write(path, updated)
            .with_context(|| format!("Falha ao atualizar {}", path.display()))?;
        println!(
            "   {}Configuração do Continue.dev atualizada em: {}{}\n",
            ANSI_GREEN,
            path.display(),
            ANSI_RESET
        );
    } else {
        std::fs::write(path, full_yaml)
            .with_context(|| format!("Falha ao gravar {}", path.display()))?;
        println!(
            "   {}Configuração do Continue.dev gravada em: {}{}\n",
            ANSI_GREEN,
            path.display(),
            ANSI_RESET
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_target_model_priority() {
        let health = ServerHealth {
            active_model: Some("modelo-ativo".to_string()),
            available_models: vec!["outro".to_string(), DEFAULT_MODEL_ID.to_string()],
            version: Some("1.4.0".to_string()),
        };
        assert_eq!(resolve_target_model(Some("explicito"), &health), "explicito");
        assert_eq!(resolve_target_model(None, &health), "modelo-ativo");

        let no_active = ServerHealth {
            active_model: None,
            available_models: vec!["outro".to_string(), DEFAULT_MODEL_ID.to_string()],
            version: None,
        };
        assert_eq!(resolve_target_model(None, &no_active), DEFAULT_MODEL_ID);

        let only_other = ServerHealth {
            active_model: None,
            available_models: vec!["custom-qwen".to_string()],
            version: None,
        };
        assert_eq!(resolve_target_model(None, &only_other), "custom-qwen");
    }

    #[test]
    fn test_sse_reassembles_chunked_and_unindexed_tool_calls() {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tc_map = BTreeMap::new();
        let mut in_reasoning = false;
        let mut printed_any = false;
        let mut last_nl = true;

        let lines = [
            r#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"Analisando"}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":"Vou ler o arquivo."}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_","arguments":"{\"path\":"}}]}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"\"Cargo.toml\"}"}}]}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_2","type":"function","function":{"name":"list_dir","arguments":"{\"path\":\".\"}"}}]}}]}"#,
            "data: [DONE]",
        ];

        let mut finished = false;
        for line in lines {
            if process_sse_line(
                line,
                false,
                &mut content,
                &mut reasoning,
                &mut tc_map,
                &mut in_reasoning,
                &mut printed_any,
                &mut last_nl,
            ) {
                finished = true;
                break;
            }
        }

        assert!(finished);
        assert_eq!(reasoning, "Analisando");
        assert_eq!(content, "Vou ler o arquivo.");
        assert_eq!(tc_map.len(), 2);

        let tc0 = tc_map.get(&0).expect("tc0");
        assert_eq!(tc0.id, "call_1");
        assert_eq!(tc0.name, "read_file");
        assert_eq!(tc0.arguments, r#"{"path":"Cargo.toml"}"#);

        let tc1 = tc_map.get(&1).expect("tc1");
        assert_eq!(tc1.id, "call_2");
        assert_eq!(tc1.name, "list_dir");
        assert_eq!(tc1.arguments, r#"{"path":"."}"#);
    }

    #[test]
    fn test_continue_config_write_backup_and_idempotency() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "tensx_ide_cfg_test_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let cfg_path = tmp_dir.join("config.yaml");
        let base = "http://127.0.0.1:11434/v1";
        let model = DEFAULT_MODEL_ID;
        let full_yaml = build_continue_config_yaml(base, model);

        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(&cfg_path, "name: Existing\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: Old\n").unwrap();

        write_continue_config(&cfg_path, base, model, &full_yaml).unwrap();
        let bak_path = cfg_path.with_extension("yaml.bak");
        assert!(bak_path.exists());
        let updated = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(updated.contains("name: Old"));
        assert!(updated.contains(&format!("apiBase: {}", base)));
        assert!(updated.contains(&format!("model: {}", model)));

        // Segunda chamada deve ser idempotente (sem duplicar).
        write_continue_config(&cfg_path, base, model, &full_yaml).unwrap();
        let after_second = std::fs::read_to_string(&cfg_path).unwrap();
        assert_eq!(updated, after_second);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_compaction_message_builder_and_replacement() {
        let system_prompt = json!({
            "role": "system",
            "content": "Prompt de sistema do TensX Agent."
        });

        // Menos de 3 mensagens não deve compactar.
        let mut short_history = vec![
            system_prompt.clone(),
            json!({"role": "user", "content": "Olá"}),
        ];
        assert_eq!(
            compact_conversation_messages(&mut short_history, system_prompt.clone(), "Resumo"),
            None
        );
        assert_eq!(short_history.len(), 2);

        let mut messages = vec![
            system_prompt.clone(),
            json!({"role": "user", "content": "Adicione comandos slash no REPL."}),
            json!({
                "role": "assistant",
                "content": "Vou inspecionar agent_cli.rs.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"agent_cli.rs\"}"
                    }
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": [
                    {"type": "text", "text": "Arquivo lido com sucesso."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAABBBB"}}
                ]
            }),
            json!({"role": "assistant", "content": "Estrutura analisada, pronto para editar."}),
        ];

        let req_msgs = build_compaction_messages(&messages, Some("focar no /compact e /status"));
        assert_eq!(req_msgs.len(), 2);
        assert_eq!(req_msgs[0]["role"], "system");
        assert_eq!(req_msgs[1]["role"], "user");

        let user_prompt = req_msgs[1]["content"].as_str().unwrap();
        assert!(user_prompt.contains("Objetivo do usuário"));
        assert!(user_prompt.contains("Decisões tomadas"));
        assert!(user_prompt.contains("Arquivos criados ou editados"));
        assert!(user_prompt.contains("Comandos executados e resultados importantes"));
        assert!(user_prompt.contains("Próximos passos pendentes"));
        assert!(user_prompt.contains("focar no /compact e /status"));
        assert!(user_prompt.contains("read_file"));
        assert!(user_prompt.contains("[screenshot/imagem anexada]"));
        assert!(!user_prompt.contains("AAAABBBB"));
        assert!(!user_prompt.contains("Prompt de sistema do TensX Agent."));

        let (chars_before, tokens_before) = estimate_context_stats(&messages);
        assert!(chars_before > 0);
        assert_eq!(tokens_before, chars_before.div_ceil(4));

        // Resumo vazio não deve substituir o histórico.
        assert_eq!(
            compact_conversation_messages(&mut messages, system_prompt.clone(), "   "),
            None
        );
        assert_eq!(messages.len(), 5);

        let compacted = compact_conversation_messages(
            &mut messages,
            system_prompt.clone(),
            "  - Objetivo: adicionar /compact, /status e /ide.\n- Próximo passo: rodar cargo test.  ",
        );
        assert_eq!(compacted, Some(4));
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0], system_prompt);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(
            messages[1]["content"],
            "[Contexto compactado]\n\n- Objetivo: adicionar /compact, /status e /ide.\n- Próximo passo: rodar cargo test."
        );
    }
}


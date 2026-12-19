//! CLI and MCP share the server's administrative HTTP handlers.
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use futures_util::{SinkExt, StreamExt};
use reqwest::{Method, Url};
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};

include!("control_operations.rs");

#[derive(Subcommand)]
pub enum AdminCommand {
    /// Lista as operações disponíveis e seus caminhos.
    List,
    /// Exibe a especificação OpenAPI em JSON.
    Openapi,
    /// Descreve os parâmetros de uma operação em JSON.
    Describe { operation: String },
    /// Conecta ao terminal PTY existente. Ctrl+] encerra a conexão.
    Terminal {
        id: String,
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        url: String,
    },
    /// Executa uma operação. A entrada contém path, query e body.
    Call {
        operation: String,
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        url: String,
        /// JSON ou - para ler stdin.
        #[arg(long, default_value = "{}")]
        input: String,
    },
}
#[derive(Subcommand)]
pub enum McpCommand {
    /// Servidor MCP stdio. Por padrão, expõe apenas diagnósticos selecionados.
    Serve {
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        url: String,
        /// Autoriza uma operação adicional. Repita a opção para outras operações.
        #[arg(long = "allow")]
        allow: Vec<String>,
        #[arg(long)]
        no_default_tools: bool,
    },
}

const CORE: &[(&str, &str, &str)] = &[
    ("health", "GET", "/health"),
    ("metrics", "GET", "/metrics"),
    ("ollama_tags", "GET", "/api/tags"),
    ("ollama_ps", "GET", "/api/ps"),
    ("ollama_show", "POST", "/api/show"),
    ("ollama_chat", "POST", "/api/chat"),
    ("ollama_generate", "POST", "/api/generate"),
    ("openai_models", "GET", "/v1/models"),
    ("openai_chat", "POST", "/v1/chat/completions"),
];
const DEFAULT_TOOLS: &[&str] = &[
    "health",
    "metrics",
    "ollama_tags",
    "ollama_ps",
    "openai_models",
    "stats",
    "models_catalog",
    "cache_stats",
    "agent_info",
];
fn operations() -> impl Iterator<Item = &'static (&'static str, &'static str, &'static str)> {
    CORE.iter().chain(OPERATIONS.iter())
}
#[cfg(test)]
pub fn all_operations() -> impl Iterator<Item = &'static (&'static str, &'static str, &'static str)>
{
    operations()
}
fn operation(name: &str) -> Result<(&'static str, &'static str)> {
    operations()
        .find(|(n, _, _)| *n == name)
        .map(|(_, m, p)| (*m, *p))
        .with_context(|| format!("Operação desconhecida: {name}"))
}
fn endpoint(base: &str, template: &str, input: &Value) -> Result<Url> {
    let mut url = Url::parse(base)?;
    let loopback = matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "[::1]" | "::1")
    );
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != "/"
        || !(url.scheme() == "https" || (url.scheme() == "http" && loopback))
    {
        bail!("Use uma URL de origem HTTPS ou HTTP em loopback, sem credenciais ou caminho");
    }
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| anyhow::anyhow!("URL inválida"))?;
        segments.clear();
        for part in template.trim_start_matches('/').split('/') {
            if let Some(key) = part.strip_prefix(':') {
                let value = input["path"]
                    .get(key)
                    .and_then(Value::as_str)
                    .with_context(|| format!("Informe path.{key} como texto"))?;
                if value.is_empty()
                    || value == "."
                    || value == ".."
                    || value.contains(['/', '\\', '\0'])
                {
                    bail!("Segmento inválido em path.{key}");
                }
                segments.push(value);
            } else {
                segments.push(part);
            }
        }
    }
    if let Some(query) = input.get("query") {
        let obj = query.as_object().context("query deve ser um objeto")?;
        let mut pairs = url.query_pairs_mut();
        for (key, val) in obj {
            let value = match val {
                Value::String(s) => s.clone(),
                Value::Number(_) | Value::Bool(_) => val.to_string(),
                _ => bail!("Valores de query devem ser escalares"),
            };
            pairs.append_pair(key, &value);
        }
    }
    Ok(url)
}
async fn request(base: &str, name: &str, input: &Value) -> Result<reqwest::Response> {
    if !input.is_object() {
        bail!("A entrada deve ser um objeto JSON");
    }
    let (method, path) = operation(name)?;
    let url = endpoint(base, path, input)?;
    let key = std::env::var("TENSX_API_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty());
    if url.scheme() == "https"
        && !matches!(
            url.host_str(),
            Some("localhost" | "127.0.0.1" | "[::1]" | "::1")
        )
        && key.is_none()
    {
        bail!("Defina TENSX_API_KEY para administração remota");
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;
    let mut req = client.request(Method::from_bytes(method.as_bytes())?, url);
    if let Some(key) = key {
        req = req.bearer_auth(key);
    }
    if let Some(body) = input.get("body") {
        req = req.json(body);
    } else if matches!(method, "POST" | "PUT" | "PATCH") {
        req = req.json(&json!({}));
    }
    Ok(req.send().await?)
}
pub async fn run_admin(cmd: AdminCommand) -> Result<()> {
    match cmd {
        AdminCommand::List => {
            let items: Vec<_> = operations()
                .map(|(name, method, path)| json!({"name":name,"method":method,"path":path}))
                .collect();
            println!("{}", serde_json::to_string_pretty(&items)?);
        }
        AdminCommand::Openapi => {
            print!("{}", include_str!("../../../../docs/reference/openapi.json"));
        }
        AdminCommand::Describe { operation: name } => {
            operation(&name)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&crate::capabilities::describe(&name)?)?
            );
        }
        AdminCommand::Terminal { id, url } => terminal(&url, &id).await?,
        AdminCommand::Call {
            operation,
            url,
            input,
        } => {
            let input = if input == "-" {
                let mut s = String::new();
                std::io::stdin()
                    .take(16 * 1024 * 1024 + 1)
                    .read_to_string(&mut s)?;
                if s.len() > 16 * 1024 * 1024 {
                    bail!("Entrada muito grande");
                }
                s
            } else {
                input
            };
            let input: Value = serde_json::from_str(&input)?;
            let response = request(&url, &operation, &input).await?;
            let status = response.status();
            let mut stream = response.bytes_stream();
            let mut out = std::io::stdout().lock();
            while let Some(chunk) = stream.next().await {
                out.write_all(&chunk?)?;
                out.flush()?;
            }
            if !status.is_success() {
                bail!("HTTP {status}");
            }
        }
    }
    Ok(())
}
// The terminal transport uses the same PTY endpoint as Studio.
struct TerminalMode(Option<String>);
impl TerminalMode {
    fn enter() -> Self {
        #[cfg(unix)]
        {
            use std::io::IsTerminal;
            if std::io::stdin().is_terminal() {
                let saved = std::process::Command::new("stty")
                    .arg("-g")
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
                if let Some(saved) = saved {
                    if std::process::Command::new("stty")
                        .args(["raw", "-echo"])
                        .status()
                        .is_ok_and(|s| s.success())
                    {
                        return Self(Some(saved));
                    }
                }
            }
        }
        Self(None)
    }
}
impl Drop for TerminalMode {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(saved) = &self.0 {
            let _ = std::process::Command::new("stty").arg(saved).status();
        }
    }
}
async fn terminal(base: &str, id: &str) -> Result<()> {
    use tokio_tungstenite::tungstenite::{client::IntoClientRequest, Message};
    let mut url = endpoint(base, "/api/studio/pty/:id/ws", &json!({"path":{"id":id}}))?;
    let scheme = if url.scheme() == "https" { "wss" } else { "ws" };
    url.set_scheme(scheme)
        .map_err(|_| anyhow::anyhow!("URL inválida"))?;
    let mut req = url.as_str().into_client_request()?;
    let key = std::env::var("TENSX_API_KEY").ok().filter(|s| !s.is_empty());
    if scheme == "wss"
        && !matches!(
            url.host_str(),
            Some("localhost" | "127.0.0.1" | "[::1]" | "::1")
        )
        && key.is_none()
    {
        bail!("Defina TENSX_API_KEY para acesso remoto");
    }
    if let Some(key) = key {
        req.headers_mut()
            .insert("authorization", format!("Bearer {key}").parse()?);
    }
    let (socket, _) = tokio_tungstenite::connect_async(req).await?;
    let (mut tx, mut rx) = socket.split();
    eprintln!("Conectado ao PTY. Ctrl+] encerra a conexão.");
    let _mode = TerminalMode::enter();
    let (input_tx, mut input_rx) = tokio::sync::mpsc::channel::<Vec<u8>>(8);
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0u8; 4096];
        while let Ok(n) = stdin.read(&mut buf) {
            if n == 0 || input_tx.blocking_send(buf[..n].to_vec()).is_err() {
                break;
            }
        }
    });
    let mut out = std::io::stdout();
    loop {
        tokio::select! {
            input = input_rx.recv() => {
                let Some(buf) = input else { let _ = tx.send(Message::Close(None)).await; break; };
                if let Some(pos) = buf.iter().position(|b| *b == 0x1d) {
                    if pos > 0 { tx.send(Message::Binary(buf[..pos].to_vec())).await?; }
                    let _ = tx.send(Message::Close(None)).await; break;
                }
                tx.send(Message::Binary(buf)).await?;
            }
            message = rx.next() => match message {
                Some(Ok(Message::Text(text))) => {
                    if let Ok(v) = serde_json::from_str::<Value>(&text) {
                        if v["type"] == "output" {
                            if let Some(data) = v["data"].as_str() { out.write_all(data.as_bytes())?; out.flush()?; }
                        }
                    }
                }
                Some(Ok(Message::Close(_))) | None => break,
                Some(Err(e)) => return Err(e.into()),
                _ => {}
            }
        }
    }
    Ok(())
}
fn tool_schema(name: &str, method: &str, path: &str) -> Value {
    let schema = crate::capabilities::describe(name)
        .ok()
        .and_then(|v| v.get("inputSchema").cloned())
        .unwrap_or_else(|| json!({"type":"object","additionalProperties":true}));
    json!({"name":name,"description":format!("{method} {path}"),"inputSchema":schema})
}
fn streaming(name: &str) -> bool {
    matches!(name, "sync_events" | "agent_events")
}
fn rpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
async fn handle_rpc(msg: Value, url: &str, allowed: &[String]) -> Option<Value> {
    let id = msg.get("id").cloned();
    if msg.get("jsonrpc") != Some(&json!("2.0")) {
        return Some(rpc_error(
            id.unwrap_or(Value::Null),
            -32600,
            "Invalid Request",
        ));
    }
    let Some(id) = id else {
        return None;
    };
    let method = msg["method"].as_str().unwrap_or("");
    let result = match method {
        "initialize" => {
            let requested = msg["params"]["protocolVersion"].as_str().unwrap_or("");
            let version = if matches!(requested, "2024-11-05" | "2025-03-26" | "2025-06-18") {
                requested
            } else {
                "2025-06-18"
            };
            json!({"protocolVersion":version,"capabilities":{"tools":{}},"serverInfo":{"name":"tensx","version":env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools": allowed.iter().filter_map(|n| {
            operation(n).ok().map(|(m,p)| tool_schema(n,m,p))
        }).collect::<Vec<_>>()}),
        "tools/call" => {
            let Some(name) = msg["params"]["name"].as_str() else {
                return Some(rpc_error(id, -32602, "Missing tool name"));
            };
            if !allowed.iter().any(|n| n == name) {
                return Some(rpc_error(id, -32602, "Tool not authorized"));
            }
            let input = msg["params"]
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let result = async {
                let response = request(url, name, &input).await?;
                let status = response.status();
                let mut stream = response.bytes_stream();
                let mut bytes = Vec::new();
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk?;
                    if bytes.len() + chunk.len() > 8 * 1024 * 1024 {
                        bail!("Resposta excede 8 MiB");
                    }
                    bytes.extend_from_slice(&chunk);
                }
                let text = String::from_utf8_lossy(&bytes).into_owned();
                if !status.is_success() {
                    bail!("HTTP {status}: {text}");
                }
                Ok::<_, anyhow::Error>(text)
            }
            .await;
            match result {
                Ok(text) => json!({"content":[{"type":"text","text":text}]}),
                Err(e) => json!({"isError":true,"content":[{"type":"text","text":e.to_string()}]}),
            }
        }
        _ => return Some(rpc_error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}
pub async fn run_mcp(cmd: McpCommand) -> Result<()> {
    let McpCommand::Serve {
        url,
        allow,
        no_default_tools,
    } = cmd;
    let mut allowed: Vec<String> = if no_default_tools {
        vec![]
    } else {
        DEFAULT_TOOLS.iter().map(|s| s.to_string()).collect()
    };
    for name in allow {
        operation(&name)?;
        if streaming(&name) {
            bail!("Operações de eventos contínuos não são ferramentas MCP");
        }
        if !allowed.contains(&name) {
            allowed.push(name);
        }
    }
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut line = Vec::new();
    let mut out = std::io::stdout();
    loop {
        line.clear();
        let count = (&mut input)
            .take(16 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut line)?;
        if count == 0 {
            break;
        }
        if count > 16 * 1024 * 1024 {
            bail!("Mensagem MCP excede 16 MiB");
        }
        let response = match serde_json::from_slice::<Value>(&line) {
            Ok(msg) => handle_rpc(msg, &url, &allowed).await,
            Err(_) => Some(rpc_error(Value::Null, -32700, "Parse error")),
        };
        if let Some(response) = response {
            serde_json::to_writer(&mut out, &response)?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_paths_and_origins() {
        let input = json!({"path":{"id":"a b"},"query":{"q":"a&b"}});
        let url = endpoint("http://127.0.0.1:11434", "/api/studio/x/:id", &input).unwrap();
        assert!(url.as_str().contains("a%20b?q=a%26b"));
        assert!(endpoint("http://example.com", "/x", &json!({})).is_err());
        assert!(endpoint("http://localhost", "/x/:id", &json!({"path":{"id":".."}})).is_err());
    }
    #[test]
    fn operation_names_unique() {
        let mut names = std::collections::HashSet::new();
        for (name, _, _) in operations() {
            assert!(names.insert(name));
        }
    }
    #[tokio::test]
    async fn mcp_rejects_unapproved_calls() {
        let response = handle_rpc(
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"delete_model"}}),
            "http://localhost",
            &[],
        )
        .await
        .unwrap();
        assert_eq!(response["error"]["code"], -32602);
    }
}

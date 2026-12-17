//! Controlador de navegador visível (Chrome/Chromium/Edge) via Chrome DevTools Protocol (CDP)
//! usando uma ponte Node.js zero-dependências (`cdp_bridge.mjs`) persistente via stdio.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

const CDP_BRIDGE_JS: &str = include_str!("cdp_bridge.mjs");

/// Controlador de uma janela visível de navegador Chrome/Chromium/Edge acoplada ao `cdp_bridge.mjs`.
pub struct BrowserController {
    chrome: Option<Child>,
    bridge: Option<Child>,
    bridge_stdin: Option<ChildStdin>,
    bridge_stdout: Option<BufReader<ChildStdout>>,
    port: Option<u16>,
    bridge_script_path: Option<PathBuf>,
}

impl Default for BrowserController {
    fn default() -> Self {
        Self::new()
    }
}

impl BrowserController {
    pub fn new() -> Self {
        Self {
            chrome: None,
            bridge: None,
            bridge_stdin: None,
            bridge_stdout: None,
            port: None,
            bridge_script_path: None,
        }
    }

    pub fn is_running(&self) -> bool {
        self.chrome.is_some()
            && self.bridge.is_some()
            && self.bridge_stdin.is_some()
            && self.bridge_stdout.is_some()
            && self.port.is_some()
    }

    fn processes_alive(&mut self) -> bool {
        let chrome_alive = match self.chrome.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        };
        let bridge_alive = match self.bridge.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        };
        chrome_alive
            && bridge_alive
            && self.bridge_stdin.is_some()
            && self.bridge_stdout.is_some()
    }

    /// Garante que a janela visível do Chrome/Chromium/Edge e o processo `cdp_bridge.mjs` estejam ativos.
    pub fn ensure_started(&mut self) -> Result<()> {
        if self.processes_alive() {
            return Ok(());
        }
        // Limpa qualquer estado parcial/encerrado antes de iniciar novamente.
        self.shutdown();

        let browser_bin = find_browser_binary().ok_or_else(|| {
            anyhow!(
                "Nenhum navegador compatível com CDP encontrado (Chrome, Chromium ou Edge). \
                 Instale google-chrome, chromium ou msedge, ou defina WMAP_CHROME_BIN."
            )
        })?;

        let node_bin = find_node_binary().ok_or_else(|| {
            anyhow!(
                "Node.js (v22+) não encontrado no PATH. Instale o Node.js ou defina WMAP_NODE_BIN."
            )
        })?;

        let port = pick_free_port()?;
        let user_data_dir = std::env::temp_dir().join("wmap-agent-chrome");
        std::fs::create_dir_all(&user_data_dir).with_context(|| {
            format!(
                "Falha ao criar diretório de perfil do navegador: {}",
                user_data_dir.display()
            )
        })?;

        let mut chrome_cmd = Command::new(&browser_bin);
        chrome_cmd
            .arg(format!("--remote-debugging-port={}", port))
            .arg(format!("--user-data-dir={}", user_data_dir.display()))
            .arg("--window-size=1280,800")
            .arg("--no-first-run")
            .arg("--no-default-browser-check")
            .arg("about:blank")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let mut chrome = chrome_cmd.spawn().with_context(|| {
            format!(
                "Falha ao iniciar navegador '{}'",
                browser_bin.display()
            )
        })?;

        if let Err(err) = wait_for_cdp_ready(port, &mut chrome, Duration::from_secs(8)) {
            let _ = chrome.kill();
            let _ = chrome.wait();
            return Err(err);
        }

        let script_path =
            std::env::temp_dir().join(format!("wmap-cdp-bridge-{}.mjs", std::process::id()));
        if let Err(err) = std::fs::write(&script_path, CDP_BRIDGE_JS).with_context(|| {
            format!(
                "Falha ao gravar script CDP temporário em {}",
                script_path.display()
            )
        }) {
            let _ = chrome.kill();
            let _ = chrome.wait();
            return Err(err);
        }

        let mut bridge = match Command::new(&node_bin)
            .arg(&script_path)
            .arg("--port")
            .arg(port.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "Falha ao iniciar ponte CDP com '{}' {}",
                    node_bin.display(),
                    script_path.display()
                )
            }) {
            Ok(child) => child,
            Err(err) => {
                let _ = chrome.kill();
                let _ = chrome.wait();
                let _ = std::fs::remove_file(&script_path);
                return Err(err);
            }
        };

        let stdin = match bridge.stdin.take() {
            Some(s) => s,
            None => {
                let _ = bridge.kill();
                let _ = bridge.wait();
                let _ = chrome.kill();
                let _ = chrome.wait();
                let _ = std::fs::remove_file(&script_path);
                bail!("Falha ao capturar stdin do cdp_bridge.mjs");
            }
        };
        let stdout = match bridge.stdout.take() {
            Some(s) => BufReader::new(s),
            None => {
                let _ = bridge.kill();
                let _ = bridge.wait();
                let _ = chrome.kill();
                let _ = chrome.wait();
                let _ = std::fs::remove_file(&script_path);
                bail!("Falha ao capturar stdout do cdp_bridge.mjs");
            }
        };
        if let Some(stderr) = bridge.stderr.take() {
            std::thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if !line.trim().is_empty() {
                        eprintln!("[wmap-browser] {}", line);
                    }
                }
            });
        }

        self.chrome = Some(chrome);
        self.bridge = Some(bridge);
        self.bridge_stdin = Some(stdin);
        self.bridge_stdout = Some(stdout);
        self.port = Some(port);
        self.bridge_script_path = Some(script_path);
        Ok(())
    }

    /// Envia uma operação nomeada (`op`) com parâmetros JSON adicionais para o `cdp_bridge.mjs`.
    pub fn execute(&mut self, op: &str, params: Value) -> Result<Value> {
        let mut obj = match params {
            Value::Object(map) => map,
            Value::Null => serde_json::Map::new(),
            other => {
                let mut map = serde_json::Map::new();
                map.insert("value".to_string(), other);
                map
            }
        };
        obj.insert("op".to_string(), Value::String(op.to_string()));
        self.call(Value::Object(obj))
    }

    /// Captura um frame rápido do viewport atual em JPEG (ou PNG) junto com URL, título e dimensões.
    pub fn capture_frame(&mut self, quality: u8) -> Result<Value> {
        self.execute("frame", json!({ "quality": quality }))
    }

    /// Dispara clique real de mouse via CDP nas coordenadas CSS `(x, y)` do viewport.
    pub fn click_xy(&mut self, x: f64, y: f64) -> Result<Value> {
        self.execute(
            "click_xy",
            json!({ "x": x, "y": y, "button": "left", "click_count": 1 }),
        )
    }

    /// Envia texto (`Input.insertText`) e/ou tecla especial (`Input.dispatchKeyEvent`) via CDP.
    pub fn key_press(&mut self, text: Option<&str>, key: Option<&str>) -> Result<Value> {
        let mut payload = serde_json::Map::new();
        if let Some(t) = text {
            if !t.is_empty() {
                payload.insert("text".to_string(), Value::String(t.to_string()));
            }
        }
        if let Some(k) = key {
            if !k.is_empty() {
                payload.insert("key".to_string(), Value::String(k.to_string()));
            }
        }
        self.execute("key_press", Value::Object(payload))
    }

    /// Navega para a entrada anterior do histórico da aba ativa.
    pub fn navigate_back(&mut self) -> Result<Value> {
        self.execute("back", json!({}))
    }

    /// Navega para a próxima entrada do histórico da aba ativa.
    pub fn navigate_forward(&mut self) -> Result<Value> {
        self.execute("forward", json!({}))
    }

    /// Recarrega a aba ativa do navegador.
    pub fn reload(&mut self) -> Result<Value> {
        self.execute("reload", json!({}))
    }

    /// Dispara rolagem de roda do mouse (`mouseWheel`) nas coordenadas `(x, y)` do viewport.
    pub fn scroll_wheel(&mut self, delta_y: f64, x: f64, y: f64) -> Result<Value> {
        self.execute("scroll_xy", json!({ "delta_y": delta_y, "x": x, "y": y }))
    }

    /// Normaliza a URL (prefixando `https://` se não houver esquema suportado) e navega na aba ativa.
    pub fn navigate_url(&mut self, url: &str) -> Result<Value> {
        let trimmed = url.trim();
        if trimmed.is_empty() {
            bail!("URL não pode estar vazia");
        }
        let lower = trimmed.to_ascii_lowercase();
        let normalized = if lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("about:")
            || lower.starts_with("file://")
        {
            trimmed.to_string()
        } else {
            format!("https://{}", trimmed)
        };
        self.execute("navigate", json!({ "url": normalized }))
    }

    /// Envia um comando JSON ao `cdp_bridge.mjs` e retorna a resposta JSON.
    pub fn call(&mut self, req: Value) -> Result<Value> {
        let is_close = req.get("op").and_then(Value::as_str) == Some("close");
        if is_close {
            self.shutdown();
            return Ok(json!({ "ok": true }));
        }

        self.ensure_started()?;

        match self.send_raw(&req) {
            Ok(resp) => Ok(resp),
            Err(first_err) => {
                // Se o navegador ou a ponte fechou inesperadamente, reinicia uma vez e tenta novamente.
                if !self.processes_alive() {
                    self.shutdown();
                    self.ensure_started()?;
                    self.send_raw(&req)
                } else {
                    Err(first_err)
                }
            }
        }
    }

    fn send_raw(&mut self, req: &Value) -> Result<Value> {
        let payload = serde_json::to_string(req).context("Falha ao serializar comando CDP")?;
        let stdin = self
            .bridge_stdin
            .as_mut()
            .ok_or_else(|| anyhow!("Ponte CDP não iniciada (stdin indisponível)"))?;
        writeln!(stdin, "{}", payload).context("Falha ao enviar comando para cdp_bridge.mjs")?;
        stdin
            .flush()
            .context("Falha ao realizar flush no stdin do cdp_bridge.mjs")?;

        let stdout = self
            .bridge_stdout
            .as_mut()
            .ok_or_else(|| anyhow!("Ponte CDP não iniciada (stdout indisponível)"))?;
        let mut line = String::new();
        let n = stdout
            .read_line(&mut line)
            .context("Falha ao ler resposta do cdp_bridge.mjs")?;
        if n == 0 {
            bail!("cdp_bridge.mjs encerrou a conexão inesperadamente (EOF)");
        }
        let resp: Value = serde_json::from_str(line.trim()).with_context(|| {
            format!(
                "Resposta JSON inválida do cdp_bridge.mjs: {}",
                line.trim()
            )
        })?;
        Ok(resp)
    }

    /// Encerra a ponte Node.js e o processo do navegador de forma limpa.
    pub fn shutdown(&mut self) {
        if let Some(mut stdin) = self.bridge_stdin.take() {
            let _ = writeln!(stdin, "{{\"op\":\"close\"}}");
            let _ = stdin.flush();
        }
        self.bridge_stdout = None;

        if let Some(mut bridge) = self.bridge.take() {
            let _ = bridge.kill();
            let _ = bridge.wait();
        }
        if let Some(mut chrome) = self.chrome.take() {
            let _ = chrome.kill();
            let _ = chrome.wait();
        }
        if let Some(path) = self.bridge_script_path.take() {
            let _ = std::fs::remove_file(path);
        }
        self.port = None;
    }
}

impl Drop for BrowserController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// Garante em tempo de compilação que BrowserController pode ser compartilhado via Arc<Mutex<_>>.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<BrowserController>();
};

/// Retorna os schemas de ferramentas no formato OpenAI function-calling para controle do navegador.
pub fn browser_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "browser_navigate",
                "description": "Abre ou navega a aba ativa do navegador visível para uma URL e aguarda o carregamento da página.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "URL de destino (ex.: https://example.com)."
                        }
                    },
                    "required": ["url"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_read_page",
                "description": "Lê título, URL, texto visível e lista numerada de elementos interativos ([0], [1], ...) da página atual.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_chars": {
                            "type": "integer",
                            "description": "Número máximo de caracteres do texto visível a retornar (padrão: 6000)."
                        }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_click",
                "description": "Clica em um elemento da página usando o índice numérico retornado por browser_read_page ou um seletor CSS.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "selector": {
                            "type": "string",
                            "description": "Seletor CSS do elemento a clicar (opcional se index for informado)."
                        },
                        "index": {
                            "type": "integer",
                            "description": "Índice do elemento interativo retornado por browser_read_page (opcional se selector for informado)."
                        }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_type",
                "description": "Foca um campo de entrada (por index ou selector), digita o texto informado e opcionalmente envia com Enter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "selector": {
                            "type": "string",
                            "description": "Seletor CSS do campo de texto (opcional se index for informado)."
                        },
                        "index": {
                            "type": "integer",
                            "description": "Índice do campo retornado por browser_read_page (opcional se selector for informado)."
                        },
                        "text": {
                            "type": "string",
                            "description": "Texto a preencher no campo."
                        },
                        "submit": {
                            "type": "boolean",
                            "description": "Se true, pressiona Enter após digitar para submeter o formulário (padrão: false)."
                        }
                    },
                    "required": ["text"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_scroll",
                "description": "Rola a página atual verticalmente (positivo rola para baixo, negativo rola para cima).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "delta_y": {
                            "type": "integer",
                            "description": "Quantidade de pixels para rolar verticalmente (ex.: 600 para baixo, -600 para cima)."
                        }
                    },
                    "required": ["delta_y"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_screenshot",
                "description": "Captura uma imagem PNG da aba atual do navegador para inspeção visual.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
    ]
}

fn pick_free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .context("Falha ao reservar porta TCP local livre para CDP")?;
    let port = listener
        .local_addr()
        .context("Falha ao consultar porta TCP local")?
        .port();
    drop(listener);
    Ok(port)
}

fn wait_for_cdp_ready(port: u16, chrome: &mut Child, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();

    while Instant::now() < deadline {
        if let Ok(Some(status)) = chrome.try_wait() {
            bail!(
                "O navegador encerrou prematuramente (status: {}) antes de abrir a porta CDP {}",
                status,
                port
            );
        }
        if probe_cdp_version(addr, port) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(150));
    }

    bail!(
        "Timeout ({}s) aguardando endpoint CDP em http://127.0.0.1:{}/json/version",
        timeout.as_secs(),
        port
    );
}

fn probe_cdp_version(addr: SocketAddr, port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(300)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));

    let req = format!(
        "GET /json/version HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 2048];
    let Ok(n) = stream.read(&mut buf) else {
        return false;
    };
    if n == 0 {
        return false;
    }
    let text = String::from_utf8_lossy(&buf[..n]);
    text.starts_with("HTTP/1.1 200") || text.starts_with("HTTP/1.0 200")
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    let direct = Path::new(binary);
    if direct.components().count() > 1 && direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            if !binary.to_ascii_lowercase().ends_with(".exe") {
                let candidate_exe = dir.join(format!("{}.exe", binary));
                if candidate_exe.is_file() {
                    return Some(candidate_exe);
                }
            }
        }
    }
    None
}

fn find_node_binary() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WMAP_NODE_BIN") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            if let Some(p) = find_in_path(trimmed) {
                return Some(p);
            }
        }
    }
    #[cfg(windows)]
    {
        if let Some(p) = find_in_path("node.exe")
            .or_else(|| find_in_path("node"))
            .or_else(|| crate::mcp_client::resolve_binary_in_enriched_path("node"))
        {
            return Some(p);
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(p) = find_in_path("node")
            .or_else(|| crate::mcp_client::resolve_binary_in_enriched_path("node"))
        {
            return Some(p);
        }
    }
    None
}

fn find_browser_binary() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WMAP_CHROME_BIN") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            if let Some(p) = find_in_path(trimmed) {
                return Some(p);
            }
        }
    }

    #[cfg(windows)]
    {
        for name in ["chrome.exe", "msedge.exe", "chromium.exe"] {
            if let Some(p) = find_in_path(name) {
                return Some(p);
            }
        }
        let mut known = Vec::new();
        for env_key in ["PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"] {
            if let Ok(base) = std::env::var(env_key) {
                let b = PathBuf::from(base);
                known.push(b.join("Google").join("Chrome").join("Application").join("chrome.exe"));
                known.push(b.join("Microsoft").join("Edge").join("Application").join("msedge.exe"));
                known.push(b.join("Chromium").join("Application").join("chrome.exe"));
            }
        }
        for p in known {
            if p.is_file() {
                return Some(p);
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        for abs in [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ] {
            let p = PathBuf::from(abs);
            if p.is_file() {
                return Some(p);
            }
        }
        for name in ["google-chrome", "chromium", "msedge"] {
            if let Some(p) = find_in_path(name) {
                return Some(p);
            }
        }
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        for name in [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
            "msedge",
            "brave-browser",
        ] {
            if let Some(p) = find_in_path(name) {
                return Some(p);
            }
        }
        for abs in [
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/snap/bin/chromium",
            "/usr/bin/microsoft-edge",
            "/usr/bin/brave-browser",
        ] {
            let p = PathBuf::from(abs);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    None
}

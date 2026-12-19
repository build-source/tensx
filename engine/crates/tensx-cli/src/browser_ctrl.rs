//! Controlador de navegador visível (Chrome/Chromium/Edge) via Chrome DevTools Protocol (CDP)
//! em Rust puro usando WebSocket (`tungstenite`), sem dependência de Node.js.

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tungstenite::protocol::{Role, WebSocketConfig};
use tungstenite::{Message, WebSocket};

const MAX_WS_MESSAGE_SIZE: usize = 64 * 1024 * 1024;
const MAX_WS_FRAME_SIZE: usize = 32 * 1024 * 1024;
const MAX_BUFFERED_EVENTS: usize = 64;
const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(5);
const READ_POLL_SLICE: Duration = Duration::from_millis(250);

static WS_NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Controlador de uma janela visível de navegador Chrome/Chromium/Edge acoplada via CDP nativo.
pub struct BrowserController {
    chrome: Option<Child>,
    cdp: Option<CdpClient>,
    port: Option<u16>,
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
            cdp: None,
            port: None,
        }
    }

    pub fn is_running(&self) -> bool {
        self.chrome.is_some() && self.port.is_some()
    }

    fn chrome_alive(&mut self) -> bool {
        match self.chrome.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }

    /// Garante que a janela visível do Chrome/Chromium/Edge e a sessão WebSocket CDP estejam ativos.
    pub fn ensure_started(&mut self) -> Result<()> {
        if self.chrome_alive() {
            if self.cdp.is_some() {
                return Ok(());
            }
            if let Some(port) = self.port {
                if let Ok(client) = connect_cdp_on_port(port) {
                    self.cdp = Some(client);
                    return Ok(());
                }
            }
        }

        // Limpa qualquer estado parcial/encerrado antes de iniciar novamente.
        self.shutdown();

        let browser_bin = find_browser_binary().ok_or_else(|| {
            anyhow!(
                "Nenhum navegador compatível com CDP encontrado (Chrome, Chromium ou Edge). \
                 Instale google-chrome, chromium ou msedge, ou defina TENSX_CHROME_BIN."
            )
        })?;

        let port = pick_free_port()?;
        let user_data_dir = std::env::temp_dir().join("tensx-agent-chrome");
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

        let client = match connect_cdp_on_port(port) {
            Ok(c) => c,
            Err(err) => {
                let _ = chrome.kill();
                let _ = chrome.wait();
                return Err(err);
            }
        };

        self.chrome = Some(chrome);
        self.cdp = Some(client);
        self.port = Some(port);
        Ok(())
    }

    /// Tenta reconectar o WebSocket CDP na instância atual do navegador (ex.: se a aba foi fechada).
    fn reconnect_cdp(&mut self) -> Result<()> {
        self.cdp = None;
        if !self.chrome_alive() {
            bail!("Processo do navegador não está ativo");
        }
        let port = self
            .port
            .ok_or_else(|| anyhow!("Porta CDP não configurada"))?;
        let client = connect_cdp_on_port(port)?;
        self.cdp = Some(client);
        Ok(())
    }

    /// Envia uma operação nomeada (`op`) com parâmetros JSON adicionais para o controlador CDP.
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
        let normalized = normalize_url(url)?;
        self.execute("navigate", json!({ "url": normalized }))
    }

    /// Executa um comando JSON de controle do navegador via sessão CDP em Rust puro.
    pub fn call(&mut self, req: Value) -> Result<Value> {
        let is_close = req.get("op").and_then(Value::as_str) == Some("close");
        if is_close {
            self.shutdown();
            return Ok(json!({ "ok": true }));
        }

        self.ensure_started()?;

        match self.dispatch_command(&req) {
            Ok(resp) => Ok(resp),
            Err(CdpError::Command(err)) => Err(err),
            Err(CdpError::Transport(_first_err)) => {
                // Socket caiu ou a aba foi fechada: tenta reconectar na mesma instância ou reiniciar o Chrome.
                if self.reconnect_cdp().is_err() {
                    self.shutdown();
                    self.ensure_started()?;
                }
                self.dispatch_command(&req).map_err(CdpError::into_anyhow)
            }
        }
    }

    fn dispatch_command(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        match op {
            "navigate" => self.handle_navigate(cmd),
            "read_page" => self.handle_read_page(cmd),
            "click" => self.handle_click(cmd),
            "type" => self.handle_type(cmd),
            "scroll" => self.handle_scroll(cmd),
            "eval" => self.handle_eval(cmd),
            "screenshot" => self.handle_screenshot(),
            "frame" => self.handle_frame(cmd),
            "click_xy" => self.handle_click_xy(cmd),
            "key_press" => self.handle_key_press(cmd),
            "back" => self.handle_history_nav("back"),
            "forward" => self.handle_history_nav("forward"),
            "reload" => self.handle_reload(cmd),
            "scroll_xy" => self.handle_scroll_xy(cmd),
            "ping" => {
                let cdp = self.cdp_mut()?;
                // Verifica vivacidade da sessão com um comando leve.
                let _ = cdp.evaluate("1", false, Duration::from_secs(5))?;
                Ok(json!({ "ok": true }))
            }
            other => Ok(json!({ "ok": false, "error": format!("Unknown op: {}", other) })),
        }
    }

    fn cdp_mut(&mut self) -> std::result::Result<&mut CdpClient, CdpError> {
        self.cdp
            .as_mut()
            .ok_or_else(|| CdpError::Transport(anyhow!("Sessão WebSocket CDP não conectada")))
    }

    fn handle_navigate(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let raw_url = cmd.get("url").and_then(Value::as_str).unwrap_or("");
        let url = normalize_url(raw_url).map_err(CdpError::Command)?;

        let cdp = self.cdp_mut()?;
        cdp.clear_buffered_events();

        let nav_res = cdp.send("Page.navigate", json!({ "url": url }), Duration::from_secs(15))?;
        if let Some(err_text) = nav_res.get("errorText").and_then(Value::as_str) {
            if !err_text.is_empty() {
                return Err(CdpError::Command(anyhow!("Navigation failed: {}", err_text)));
            }
        }

        // Aguarda Page.loadEventFired (ou Page.frameStoppedLoading para cache/same-document), máx 12s.
        cdp.wait_for_navigation_load(Duration::from_secs(12))?;

        // Breve acomodação para títulos/redirecionamentos client-side.
        std::thread::sleep(Duration::from_millis(250));
        let meta = cdp.get_page_meta();
        let final_url = if meta.url.is_empty() { url } else { meta.url };
        Ok(json!({
            "ok": true,
            "url": final_url,
            "title": meta.title,
        }))
    }

    fn handle_read_page(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let max_chars = parse_finite_f64(cmd.get("max_chars"))
            .filter(|v| *v > 0.0)
            .map(|v| (v.floor() as usize).min(50_000))
            .unwrap_or(6_000);

        let script = build_read_page_script(max_chars);
        let data = self
            .cdp_mut()?
            .evaluate(&script, false, Duration::from_secs(15))?;

        let url = data
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let title = data
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let text = data
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let elements = data
            .get("elements")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        Ok(json!({
            "ok": true,
            "url": url,
            "title": title,
            "text": text,
            "elements": elements,
        }))
    }

    fn handle_click(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let locator = build_locator_expr(cmd)?.ok_or_else(|| {
            CdpError::Command(anyhow!("click requires either \"selector\" or \"index\""))
        })?;

        let locate_script = format!(
            r#"(() => {{
                const el = {locator};
                if (!el) return {{ found: false }};
                el.scrollIntoView({{ behavior: 'instant', block: 'center', inline: 'center' }});
                const rect = el.getBoundingClientRect();
                const cx = rect.left + rect.width / 2;
                const cy = rect.top + rect.height / 2;
                const inViewport =
                    rect.width > 0 &&
                    rect.height > 0 &&
                    cx >= 0 &&
                    cy >= 0 &&
                    cx <= window.innerWidth &&
                    cy <= window.innerHeight;
                if (!inViewport) {{
                    try {{ el.focus(); }} catch {{}}
                    el.click();
                    return {{ found: true, clickedViaDom: true }};
                }}
                return {{ found: true, clickedViaDom: false, x: cx, y: cy }};
            }})()"#
        );

        let info = self
            .cdp_mut()?
            .evaluate(&locate_script, false, Duration::from_secs(10))?;

        if !info.get("found").and_then(Value::as_bool).unwrap_or(false) {
            let msg = if let Some(idx) = cmd.get("index").filter(|v| !v.is_null()) {
                format!(
                    "Element with index {} not found (call read_page first to refresh indices)",
                    idx
                )
            } else {
                let sel = cmd.get("selector").cloned().unwrap_or(Value::Null);
                format!("Element matching selector {} not found", sel)
            };
            return Err(CdpError::Command(anyhow!(msg)));
        }

        let clicked_via_dom = info
            .get("clickedViaDom")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !clicked_via_dom {
            let x = info.get("x").and_then(Value::as_f64).unwrap_or(0.0);
            let y = info.get("y").and_then(Value::as_f64).unwrap_or(0.0);
            let cdp = self.cdp_mut()?;
            cdp.send(
                "Input.dispatchMouseEvent",
                json!({ "type": "mouseMoved", "x": x, "y": y }),
                Duration::from_secs(10),
            )?;
            cdp.send(
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mousePressed",
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1
                }),
                Duration::from_secs(10),
            )?;
            cdp.send(
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mouseReleased",
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1
                }),
                Duration::from_secs(10),
            )?;
        }

        std::thread::sleep(Duration::from_millis(500));

        // Se o clique fechou a aba atual, tenta reconectar para ler os metadados da aba ativa.
        let meta = match self.cdp_mut().and_then(|cdp| cdp.try_get_page_meta()) {
            Ok(m) => m,
            Err(CdpError::Transport(_)) => {
                if self.reconnect_cdp().is_ok() {
                    self.cdp
                        .as_mut()
                        .map(|c| c.get_page_meta())
                        .unwrap_or_default()
                } else {
                    PageMeta::default()
                }
            }
            Err(CdpError::Command(_)) => PageMeta::default(),
        };
        Ok(json!({
            "ok": true,
            "url": meta.url,
            "title": meta.title,
        }))
    }

    fn handle_type(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let text = cmd
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| CdpError::Command(anyhow!("type requires a string \"text\" field")))?;

        let locator = build_locator_expr(cmd)?;
        let target_expr = locator.as_deref().unwrap_or("document.activeElement");
        let text_json = serde_json::to_string(text)
            .map_err(|e| CdpError::Command(anyhow!("Failed to serialize text: {}", e)))?;

        let type_script = format!(
            r#"(() => {{
                const el = {target_expr};
                if (!el || el === document.body) {{
                    return {{ found: false }};
                }}
                el.scrollIntoView({{ behavior: 'instant', block: 'center', inline: 'center' }});
                el.focus();

                const text = {text_json};
                const tag = el.tagName ? el.tagName.toLowerCase() : '';

                if (tag === 'input' || tag === 'textarea') {{
                    const proto = tag === 'textarea' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
                    if (desc && typeof desc.set === 'function') {{
                        desc.set.call(el, text);
                    }} else {{
                        el.value = text;
                    }}
                    el.dispatchEvent(new Event('input', {{ bubbles: true, cancelable: true }}));
                    el.dispatchEvent(new Event('change', {{ bubbles: true, cancelable: true }}));
                }} else if (tag === 'select') {{
                    el.value = text;
                    el.dispatchEvent(new Event('input', {{ bubbles: true, cancelable: true }}));
                    el.dispatchEvent(new Event('change', {{ bubbles: true, cancelable: true }}));
                }} else if (el.isContentEditable) {{
                    el.textContent = text;
                    el.dispatchEvent(new Event('input', {{ bubbles: true, cancelable: true }}));
                }} else {{
                    return {{ found: true, unsupported: tag }};
                }}
                return {{ found: true }};
            }})()"#
        );

        let res = self
            .cdp_mut()?
            .evaluate(&type_script, false, Duration::from_secs(10))?;

        if !res.get("found").and_then(Value::as_bool).unwrap_or(false) {
            let msg = if let Some(idx) = cmd.get("index").filter(|v| !v.is_null()) {
                format!("Input element with index {} not found", idx)
            } else if let Some(sel) = cmd.get("selector").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                format!("Input element matching selector {:?} not found", sel)
            } else {
                "No focused input element found; provide \"selector\" or \"index\"".to_string()
            };
            return Err(CdpError::Command(anyhow!(msg)));
        }

        if let Some(tag) = res.get("unsupported").and_then(Value::as_str) {
            return Err(CdpError::Command(anyhow!(
                "Element <{}> is not a text input or contenteditable element",
                tag
            )));
        }

        if cmd.get("submit").and_then(Value::as_bool) == Some(true) {
            let cdp = self.cdp_mut()?;
            dispatch_key_events(cdp, "Enter", "Enter", 13, Some("\r"))?;
            std::thread::sleep(Duration::from_millis(400));
        }

        Ok(json!({ "ok": true }))
    }

    fn handle_scroll(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let delta_y = parse_finite_f64(cmd.get("delta_y")).unwrap_or(600.0);
        let delta_x = parse_finite_f64(cmd.get("delta_x")).unwrap_or(0.0);

        let scroll_js = format!(
            "(() => {{ window.scrollBy({{ left: {}, top: {}, behavior: 'smooth' }}); return true; }})()",
            delta_x, delta_y
        );
        self.cdp_mut()?
            .evaluate(&scroll_js, false, Duration::from_secs(5))?;

        std::thread::sleep(Duration::from_millis(300));

        let pos = self.cdp_mut()?.evaluate(
            "(() => ({ scroll_y: Math.round(window.scrollY || 0), scroll_height: Math.round(document.documentElement?.scrollHeight || document.body?.scrollHeight || 0) }))()",
            false,
            Duration::from_secs(5),
        )?;

        let scroll_y = pos.get("scroll_y").and_then(Value::as_i64).unwrap_or(0);
        let scroll_height = pos.get("scroll_height").and_then(Value::as_i64).unwrap_or(0);
        Ok(json!({
            "ok": true,
            "scroll_y": scroll_y,
            "scroll_height": scroll_height,
        }))
    }

    fn handle_eval(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let js = cmd
            .get("js")
            .and_then(Value::as_str)
            .ok_or_else(|| CdpError::Command(anyhow!("eval requires a string \"js\" field")))?;

        let value = self
            .cdp_mut()?
            .evaluate(js, true, Duration::from_secs(15))?;
        Ok(json!({ "ok": true, "result": value }))
    }

    fn handle_screenshot(&mut self) -> std::result::Result<Value, CdpError> {
        let cdp = self.cdp_mut()?;
        let shot = cdp.send(
            "Page.captureScreenshot",
            json!({ "format": "png" }),
            Duration::from_secs(15),
        )?;
        let base64_data = shot
            .get("data")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let meta = cdp.get_page_meta();
        Ok(json!({
            "ok": true,
            "base64": base64_data,
            "url": meta.url,
            "title": meta.title,
        }))
    }

    fn handle_frame(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let format = if cmd.get("format").and_then(Value::as_str) == Some("png") {
            "png"
        } else {
            "jpeg"
        };
        let quality = parse_finite_f64(cmd.get("quality"))
            .filter(|v| *v > 0.0)
            .map(|v| (v.round() as i64).clamp(10, 100) as u8)
            .unwrap_or(72);

        let shot_params = if format == "png" {
            json!({ "format": "png" })
        } else {
            json!({ "format": "jpeg", "quality": quality })
        };

        let cdp = self.cdp_mut()?;
        let shot = cdp.send("Page.captureScreenshot", shot_params, Duration::from_secs(15))?;
        let image_base64 = shot
            .get("data")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let mut url = String::new();
        let mut title = String::new();
        let mut width: i64 = 1280;
        let mut height: i64 = 800;

        if let Ok(eval_meta) = cdp.evaluate(
            r#"(() => ({ url: String(location.href || ""), title: String(document.title || ""), width: Math.round(window.innerWidth || 0), height: Math.round(window.innerHeight || 0) }))()"#,
            false,
            Duration::from_secs(5),
        ) {
            if let Some(u) = eval_meta.get("url").and_then(Value::as_str) {
                url = u.to_string();
            }
            if let Some(t) = eval_meta.get("title").and_then(Value::as_str) {
                title = t.to_string();
            }
            if let Some(w) = parse_finite_f64(eval_meta.get("width")).filter(|v| *v > 0.0) {
                width = w.round() as i64;
            }
            if let Some(h) = parse_finite_f64(eval_meta.get("height")).filter(|v| *v > 0.0) {
                height = h.round() as i64;
            }
        }

        Ok(json!({
            "ok": true,
            "url": url,
            "title": title,
            "width": width,
            "height": height,
            "mime": if format == "png" { "image/png" } else { "image/jpeg" },
            "image_base64": image_base64,
        }))
    }

    fn handle_click_xy(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let x = parse_finite_f64(cmd.get("x")).ok_or_else(|| {
            CdpError::Command(anyhow!("click_xy requires finite numeric \"x\" and \"y\""))
        })?;
        let y = parse_finite_f64(cmd.get("y")).ok_or_else(|| {
            CdpError::Command(anyhow!("click_xy requires finite numeric \"x\" and \"y\""))
        })?;

        let button = match cmd.get("button").and_then(Value::as_str) {
            Some("right") => "right",
            Some("middle") => "middle",
            _ => "left",
        };
        let click_count = cmd
            .get("click_count")
            .or_else(|| cmd.get("clickCount"))
            .and_then(parse_non_negative_u64)
            .filter(|&c| c >= 1)
            .map(|c| c.min(3))
            .unwrap_or(1);

        let cdp = self.cdp_mut()?;
        cdp.send(
            "Input.dispatchMouseEvent",
            json!({ "type": "mouseMoved", "x": x, "y": y }),
            Duration::from_secs(10),
        )?;
        cdp.send(
            "Input.dispatchMouseEvent",
            json!({
                "type": "mousePressed",
                "x": x,
                "y": y,
                "button": button,
                "clickCount": click_count
            }),
            Duration::from_secs(10),
        )?;
        cdp.send(
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseReleased",
                "x": x,
                "y": y,
                "button": button,
                "clickCount": click_count
            }),
            Duration::from_secs(10),
        )?;

        Ok(json!({ "ok": true, "x": x, "y": y }))
    }

    fn handle_key_press(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let text = cmd
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let key = cmd
            .get("key")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());

        if text.is_none() && key.is_none() {
            return Err(CdpError::Command(anyhow!(
                "key_press requires non-empty \"text\" or \"key\""
            )));
        }

        let cdp = self.cdp_mut()?;
        if let Some(t) = text {
            cdp.send("Input.insertText", json!({ "text": t }), Duration::from_secs(10))?;
        }

        if let Some(k) = key {
            if let Some(def) = lookup_key_definition(k) {
                dispatch_key_events(cdp, def.key, def.code, def.vk, def.char_text)?;
            } else {
                let is_single_char = k.chars().count() == 1;
                let vk = if is_single_char {
                    k.to_ascii_uppercase()
                        .chars()
                        .next()
                        .map(|c| c as u32)
                        .unwrap_or(0)
                } else {
                    0
                };
                let char_text = if is_single_char { Some(k) } else { None };
                dispatch_key_events(cdp, k, k, vk, char_text)?;
            }
        }

        Ok(json!({ "ok": true }))
    }

    fn handle_history_nav(&mut self, direction: &str) -> std::result::Result<Value, CdpError> {
        let cdp = self.cdp_mut()?;
        let mut navigated = false;

        match cdp.send("Page.getNavigationHistory", json!({}), Duration::from_secs(5)) {
            Ok(history) => {
                let current_idx = history
                    .get("currentIndex")
                    .and_then(Value::as_i64)
                    .unwrap_or(-1);
                let entries = history
                    .get("entries")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let target_idx = if direction == "back" {
                    current_idx - 1
                } else {
                    current_idx + 1
                };
                if target_idx >= 0 && (target_idx as usize) < entries.len() {
                    if let Some(entry_id) = entries[target_idx as usize].get("id") {
                        if !entry_id.is_null() {
                            cdp.send(
                                "Page.navigateToHistoryEntry",
                                json!({ "entryId": entry_id }),
                                Duration::from_secs(10),
                            )?;
                            navigated = true;
                        }
                    }
                }
            }
            Err(CdpError::Transport(e)) => return Err(CdpError::Transport(e)),
            Err(CdpError::Command(_)) => {
                let js = if direction == "back" {
                    "(() => { history.back(); return true; })()"
                } else {
                    "(() => { history.forward(); return true; })()"
                };
                let _ = cdp.evaluate(js, false, Duration::from_secs(5))?;
                navigated = true;
            }
        }

        if navigated {
            std::thread::sleep(Duration::from_millis(400));
        }
        let meta = cdp.get_page_meta();
        Ok(json!({
            "ok": true,
            "url": meta.url,
            "title": meta.title,
        }))
    }

    fn handle_reload(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let ignore_cache = cmd
            .get("ignore_cache")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let cdp = self.cdp_mut()?;
        cdp.send(
            "Page.reload",
            json!({ "ignoreCache": ignore_cache }),
            Duration::from_secs(15),
        )?;
        std::thread::sleep(Duration::from_millis(500));
        let meta = cdp.get_page_meta();
        Ok(json!({
            "ok": true,
            "url": meta.url,
            "title": meta.title,
        }))
    }

    fn handle_scroll_xy(&mut self, cmd: &Value) -> std::result::Result<Value, CdpError> {
        let delta_y = parse_finite_f64(cmd.get("delta_y")).unwrap_or(0.0);
        let delta_x = parse_finite_f64(cmd.get("delta_x")).unwrap_or(0.0);
        let x = parse_finite_f64(cmd.get("x")).unwrap_or(640.0);
        let y = parse_finite_f64(cmd.get("y")).unwrap_or(400.0);

        let cdp = self.cdp_mut()?;
        let wheel_res = cdp.send(
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseWheel",
                "x": x,
                "y": y,
                "deltaX": delta_x,
                "deltaY": delta_y
            }),
            Duration::from_secs(10),
        );

        match wheel_res {
            Ok(_) => {}
            Err(CdpError::Transport(e)) => return Err(CdpError::Transport(e)),
            Err(CdpError::Command(_)) => {
                let js = format!(
                    "(() => {{ window.scrollBy({{ left: {}, top: {}, behavior: 'auto' }}); return true; }})()",
                    delta_x, delta_y
                );
                let _ = cdp.evaluate(&js, false, Duration::from_secs(5))?;
            }
        }

        Ok(json!({
            "ok": true,
            "x": x,
            "y": y,
            "delta_x": delta_x,
            "delta_y": delta_y,
        }))
    }

    /// Encerra a sessão WebSocket CDP e o processo do navegador de forma limpa.
    pub fn shutdown(&mut self) {
        if let Some(mut cdp) = self.cdp.take() {
            cdp.close();
        }
        if let Some(mut chrome) = self.chrome.take() {
            let _ = chrome.kill();
            let _ = chrome.wait();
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

// ============================================================================
// Cliente CDP em Rust puro (HTTP /json/* + WebSocket RFC 6455 + tungstenite)
// ============================================================================

#[derive(Debug)]
enum CdpError {
    /// Falha de transporte/socket (elegível para reconexão automática).
    Transport(anyhow::Error),
    /// Erro lógico de comando, parâmetro inválido, exceção JS ou timeout.
    Command(anyhow::Error),
}

impl CdpError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            CdpError::Transport(e) | CdpError::Command(e) => e,
        }
    }
}

#[derive(Debug, Default)]
struct PageMeta {
    url: String,
    title: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CdpTarget {
    id: Option<String>,
    url: String,
    ws_url: String,
}

#[derive(Debug, Clone, PartialEq)]
struct CdpEvent {
    method: String,
    params: Value,
}

#[derive(Debug, PartialEq)]
enum CdpIncoming {
    Response {
        id: u64,
        result: std::result::Result<Value, String>,
    },
    Event(CdpEvent),
    Ignored,
}

struct CdpClient {
    ws: WebSocket<TcpStream>,
    next_id: u64,
    #[allow(dead_code)]
    target_id: Option<String>,
    buffered_events: VecDeque<CdpEvent>,
}

impl CdpClient {
    fn connect(ws_url: &str, target_id: Option<String>) -> Result<Self> {
        let ws = connect_websocket_rfc6455(ws_url, Duration::from_secs(8))?;
        let mut client = Self {
            ws,
            next_id: 1,
            target_id,
            buffered_events: VecDeque::new(),
        };

        // Habilita domínios CDP necessários na conexão.
        client
            .send("Page.enable", json!({}), Duration::from_secs(10))
            .map_err(CdpError::into_anyhow)?;
        client
            .send("DOM.enable", json!({}), Duration::from_secs(10))
            .map_err(CdpError::into_anyhow)?;
        client
            .send("Runtime.enable", json!({}), Duration::from_secs(10))
            .map_err(CdpError::into_anyhow)?;
        client
            .send("Network.enable", json!({}), Duration::from_secs(10))
            .map_err(CdpError::into_anyhow)?;
        // Foco da janela é best-effort (não fatal se o window manager rejeitar).
        let _ = client.send("Page.bringToFront", json!({}), Duration::from_secs(5));

        Ok(client)
    }

    fn clear_buffered_events(&mut self) {
        self.buffered_events.clear();
    }

    fn push_event(&mut self, event: CdpEvent) {
        // Armazena apenas eventos Page.* relevantes para sincronização de navegação.
        if !event.method.starts_with("Page.") {
            return;
        }
        if self.buffered_events.len() >= MAX_BUFFERED_EVENTS {
            self.buffered_events.pop_front();
        }
        self.buffered_events.push_back(event);
    }

    fn take_buffered_event(&mut self, method: &str) -> Option<CdpEvent> {
        let pos = self
            .buffered_events
            .iter()
            .position(|ev| ev.method == method)?;
        self.buffered_events.remove(pos)
    }

    fn send(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> std::result::Result<Value, CdpError> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);

        let payload = build_cdp_request(id, method, params);
        let _ = self.ws.get_mut().set_write_timeout(Some(DEFAULT_IO_TIMEOUT));
        self.ws
            .send(Message::Text(payload))
            .map_err(|e| CdpError::Transport(anyhow!("Falha ao enviar comando CDP {}: {}", method, e)))?;

        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(CdpError::Command(anyhow!(
                    "CDP method {} timed out after {}ms",
                    method,
                    timeout.as_millis()
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            let slice = remaining.min(READ_POLL_SLICE).max(Duration::from_millis(10));
            let _ = self.ws.get_mut().set_read_timeout(Some(slice));

            match self.ws.read() {
                Ok(Message::Text(text)) => {
                    if let Ok(parsed) = parse_cdp_message(&text) {
                        match parsed {
                            CdpIncoming::Response { id: resp_id, result } if resp_id == id => {
                                return result.map_err(|msg| CdpError::Command(anyhow!(msg)));
                            }
                            CdpIncoming::Event(ev) => self.push_event(ev),
                            CdpIncoming::Response { .. } | CdpIncoming::Ignored => {}
                        }
                    }
                }
                Ok(Message::Binary(bytes)) => {
                    let text = String::from_utf8_lossy(&bytes);
                    if let Ok(parsed) = parse_cdp_message(&text) {
                        match parsed {
                            CdpIncoming::Response { id: resp_id, result } if resp_id == id => {
                                return result.map_err(|msg| CdpError::Command(anyhow!(msg)));
                            }
                            CdpIncoming::Event(ev) => self.push_event(ev),
                            CdpIncoming::Response { .. } | CdpIncoming::Ignored => {}
                        }
                    }
                }
                Ok(Message::Ping(_)) | Ok(Message::Pong(_)) | Ok(Message::Frame(_)) => {}
                Ok(Message::Close(_)) => {
                    return Err(CdpError::Transport(anyhow!(
                        "CDP WebSocket fechado durante {}",
                        method
                    )));
                }
                Err(tungstenite::Error::Io(ref io_err))
                    if matches!(
                        io_err.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(tungstenite::Error::Capacity(cap_err)) => {
                    return Err(CdpError::Command(anyhow!(
                        "Resposta CDP {} excedeu limite de mensagem: {}",
                        method,
                        cap_err
                    )));
                }
                Err(err) => {
                    return Err(CdpError::Transport(anyhow!(
                        "Erro de leitura WebSocket CDP em {}: {}",
                        method,
                        err
                    )));
                }
            }
        }
    }

    fn wait_for_navigation_load(&mut self, timeout: Duration) -> std::result::Result<(), CdpError> {
        if self.take_buffered_event("Page.loadEventFired").is_some() {
            return Ok(());
        }

        let mut deadline = Instant::now() + timeout;
        let mut frame_stopped = self.take_buffered_event("Page.frameStoppedLoading").is_some();
        if frame_stopped {
            let short_deadline = Instant::now() + Duration::from_millis(300);
            if short_deadline < deadline {
                deadline = short_deadline;
            }
        }

        loop {
            let now = Instant::now();
            if now >= deadline {
                return Ok(());
            }
            let remaining = deadline.saturating_duration_since(now);
            let slice = remaining.min(READ_POLL_SLICE).max(Duration::from_millis(10));
            let _ = self.ws.get_mut().set_read_timeout(Some(slice));

            match self.ws.read() {
                Ok(Message::Text(text)) => {
                    if let Ok(CdpIncoming::Event(ev)) = parse_cdp_message(&text) {
                        if ev.method == "Page.loadEventFired" {
                            return Ok(());
                        }
                        if ev.method == "Page.frameStoppedLoading" && !frame_stopped {
                            frame_stopped = true;
                            let short_deadline = Instant::now() + Duration::from_millis(300);
                            if short_deadline < deadline {
                                deadline = short_deadline;
                            }
                        }
                    }
                }
                Ok(Message::Binary(bytes)) => {
                    let text = String::from_utf8_lossy(&bytes);
                    if let Ok(CdpIncoming::Event(ev)) = parse_cdp_message(&text) {
                        if ev.method == "Page.loadEventFired" {
                            return Ok(());
                        }
                        if ev.method == "Page.frameStoppedLoading" && !frame_stopped {
                            frame_stopped = true;
                            let short_deadline = Instant::now() + Duration::from_millis(300);
                            if short_deadline < deadline {
                                deadline = short_deadline;
                            }
                        }
                    }
                }
                Ok(Message::Ping(_)) | Ok(Message::Pong(_)) | Ok(Message::Frame(_)) => {}
                Ok(Message::Close(_)) => {
                    return Err(CdpError::Transport(anyhow!(
                        "CDP WebSocket fechado aguardando carregamento da página"
                    )));
                }
                Err(tungstenite::Error::Io(ref io_err))
                    if matches!(
                        io_err.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(err) => {
                    return Err(CdpError::Transport(anyhow!(
                        "Erro WebSocket aguardando carregamento da página: {}",
                        err
                    )));
                }
            }
        }
    }

    fn evaluate(
        &mut self,
        expression: &str,
        await_promise: bool,
        timeout: Duration,
    ) -> std::result::Result<Value, CdpError> {
        let res = self.send(
            "Runtime.evaluate",
            json!({
                "expression": expression,
                "returnByValue": true,
                "awaitPromise": await_promise,
            }),
            timeout,
        )?;

        if let Some(exc) = res.get("exceptionDetails").filter(|v| !v.is_null()) {
            let desc = exc
                .get("exception")
                .and_then(|e| e.get("description"))
                .and_then(Value::as_str)
                .or_else(|| exc.get("text").and_then(Value::as_str))
                .unwrap_or("JavaScript evaluation exception");
            return Err(CdpError::Command(anyhow!("{}", desc)));
        }

        let value = res
            .get("result")
            .and_then(|r| r.get("value"))
            .cloned()
            .unwrap_or(Value::Null);
        Ok(value)
    }

    fn try_get_page_meta(&mut self) -> std::result::Result<PageMeta, CdpError> {
        let val = self.evaluate(
            r#"(() => ({ url: String(location.href || ""), title: String(document.title || "") }))()"#,
            false,
            Duration::from_secs(5),
        )?;
        Ok(PageMeta {
            url: val
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            title: val
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        })
    }

    fn get_page_meta(&mut self) -> PageMeta {
        self.try_get_page_meta().unwrap_or_default()
    }

    fn close(&mut self) {
        let _ = self
            .ws
            .get_mut()
            .set_write_timeout(Some(Duration::from_millis(250)));
        let _ = self.ws.close(None);
        let _ = self.ws.flush();
    }
}

fn connect_cdp_on_port(port: u16) -> Result<CdpClient> {
    let target = pick_or_create_page_target(port)?;
    CdpClient::connect(&target.ws_url, target.id)
}

fn pick_or_create_page_target(port: u16) -> Result<CdpTarget> {
    // Tenta listar abas existentes; logo após o boot do Chrome, pode levar alguns ms para a aba inicial aparecer.
    for attempt in 0..3 {
        if let Ok(targets_json) = fetch_cdp_json(port, "GET", "/json/list", Duration::from_secs(5)) {
            if let Some(target) = select_page_target(&targets_json) {
                return Ok(target);
            }
        }
        if attempt < 2 {
            std::thread::sleep(Duration::from_millis(120));
        }
    }

    create_page_target(port)
}

fn create_page_target(port: u16) -> Result<CdpTarget> {
    let path = "/json/new?about:blank";
    let resp = http_local_request(port, "PUT", path, Duration::from_secs(5))?;
    let resp = if resp.status_code == 405 {
        http_local_request(port, "GET", path, Duration::from_secs(5))?
    } else {
        resp
    };
    if !(200..300).contains(&resp.status_code) {
        bail!("CDP /json/new failed with HTTP {}", resp.status_code);
    }
    let val: Value = serde_json::from_slice(&resp.body)
        .context("Resposta JSON inválida em CDP /json/new")?;
    let ws_url = val
        .get("webSocketDebuggerUrl")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("CDP /json/new did not return a webSocketDebuggerUrl"))?
        .to_string();
    Ok(CdpTarget {
        id: val.get("id").and_then(Value::as_str).map(String::from),
        url: val
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        ws_url,
    })
}

fn fetch_cdp_json(port: u16, method: &str, path: &str, timeout: Duration) -> Result<Value> {
    let resp = http_local_request(port, method, path, timeout)?;
    if !(200..300).contains(&resp.status_code) {
        bail!("CDP {} failed with HTTP {}", path, resp.status_code);
    }
    serde_json::from_slice(&resp.body)
        .with_context(|| format!("Resposta JSON inválida em CDP {}", path))
}

fn select_page_target(targets_json: &Value) -> Option<CdpTarget> {
    let arr = targets_json.as_array()?;
    let pages: Vec<CdpTarget> = arr
        .iter()
        .filter_map(|item| {
            let t = item.get("type").and_then(Value::as_str)?;
            if t != "page" {
                return None;
            }
            let ws_url = item
                .get("webSocketDebuggerUrl")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())?
                .to_string();
            let id = item.get("id").and_then(Value::as_str).map(String::from);
            let url = item
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            Some(CdpTarget { id, url, ws_url })
        })
        .collect();

    if pages.is_empty() {
        return None;
    }

    // Prefere uma aba visível que não seja DevTools nem extensão do Chrome.
    if let Some(normal) = pages
        .iter()
        .find(|p| !p.url.starts_with("devtools://") && !p.url.starts_with("chrome-extension://"))
    {
        return Some(normal.clone());
    }

    pages.into_iter().next()
}

fn build_cdp_request(id: u64, method: &str, params: Value) -> String {
    json!({
        "id": id,
        "method": method,
        "params": params,
    })
    .to_string()
}

fn parse_cdp_message(raw: &str) -> Result<CdpIncoming> {
    let msg: Value = serde_json::from_str(raw).context("JSON CDP inválido")?;
    if let Some(id) = msg.get("id").and_then(Value::as_u64) {
        if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
            let code = err
                .get("code")
                .map(|c| c.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            let detail = err
                .get("message")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| err.to_string());
            return Ok(CdpIncoming::Response {
                id,
                result: Err(format!("CDP error ({}): {}", code, detail)),
            });
        }
        let result = msg.get("result").cloned().unwrap_or_else(|| json!({}));
        return Ok(CdpIncoming::Response {
            id,
            result: Ok(result),
        });
    }

    if let Some(method) = msg.get("method").and_then(Value::as_str) {
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
        return Ok(CdpIncoming::Event(CdpEvent {
            method: method.to_string(),
            params,
        }));
    }

    Ok(CdpIncoming::Ignored)
}

// ============================================================================
// Handshake WebSocket RFC 6455 sobre TcpStream + HTTP/1.1 local para /json/*
// ============================================================================

fn parse_ws_url(ws_url: &str) -> Result<(String, u16, String)> {
    let rest = ws_url
        .strip_prefix("ws://")
        .ok_or_else(|| anyhow!("URL WebSocket CDP suportada apenas com esquema ws:// ({})", ws_url))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        bail!("Host vazio na URL WebSocket: {}", ws_url);
    }

    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed
            .find(']')
            .ok_or_else(|| anyhow!("Endereço IPv6 inválido na URL WebSocket: {}", ws_url))?;
        let host = bracketed[..end].to_string();
        let after = &bracketed[end + 1..];
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .with_context(|| format!("Porta inválida na URL WebSocket: {}", ws_url))?
        } else {
            80
        };
        (host, port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .with_context(|| format!("Porta inválida na URL WebSocket: {}", ws_url))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), 80)
    };

    Ok((host, port, path.to_string()))
}

fn generate_websocket_key() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = WS_NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();

    let mut hasher = Sha256::new();
    hasher.update(nanos.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    let digest = hasher.finalize();
    base64::engine::general_purpose::STANDARD.encode(&digest[..16])
}

fn connect_websocket_rfc6455(ws_url: &str, timeout: Duration) -> Result<WebSocket<TcpStream>> {
    let (host, port, path) = parse_ws_url(ws_url)?;
    let addr = resolve_socket_addr(&host, port)?;

    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("Falha ao conectar TCP ao CDP WebSocket {}", ws_url))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let ws_key = generate_websocket_key();
    let host_header = if host.contains(':') {
        format!("[{}]:{}", host, port)
    } else {
        format!("{}:{}", host, port)
    };
    let req = format!(
        "GET {} HTTP/1.1\r\n\
         Host: {}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {}\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n",
        path, host_header, ws_key
    );
    stream
        .write_all(req.as_bytes())
        .with_context(|| format!("Falha ao enviar handshake WebSocket para {}", ws_url))?;
    stream
        .flush()
        .with_context(|| format!("Falha ao fazer flush no handshake WebSocket para {}", ws_url))?;

    let mut header_buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 1024];
    let header_end = loop {
        if let Some(pos) = find_header_end(&header_buf) {
            break pos;
        }
        if header_buf.len() > 16 * 1024 {
            bail!("Cabeçalho HTTP de handshake WebSocket excedeu 16 KiB");
        }
        let n = stream
            .read(&mut chunk)
            .with_context(|| format!("Falha ao ler resposta de handshake WebSocket de {}", ws_url))?;
        if n == 0 {
            bail!("Conexão encerrada durante handshake WebSocket em {}", ws_url);
        }
        header_buf.extend_from_slice(&chunk[..n]);
    };

    let header_text = String::from_utf8_lossy(&header_buf[..header_end]);
    let status_line = header_text.lines().next().unwrap_or("");
    let status_code = parse_http_status_code(status_line).unwrap_or(0);
    if status_code != 101 {
        bail!(
            "Handshake WebSocket CDP rejeitado em {} (status: '{}')",
            ws_url,
            status_line.trim()
        );
    }

    let trailing = header_buf[header_end + 4..].to_vec();
    let mut ws_config = WebSocketConfig::default();
    ws_config.max_message_size = Some(MAX_WS_MESSAGE_SIZE);
    ws_config.max_frame_size = Some(MAX_WS_FRAME_SIZE);

    let _ = stream.set_read_timeout(Some(DEFAULT_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(DEFAULT_IO_TIMEOUT));

    Ok(WebSocket::from_partially_read(
        stream,
        trailing,
        Role::Client,
        Some(ws_config),
    ))
}

fn resolve_socket_addr(host: &str, port: u16) -> Result<SocketAddr> {
    if host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") {
        return Ok(SocketAddr::from(([127, 0, 0, 1], port)));
    }
    if host == "::1" {
        return Ok(SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], port)));
    }
    (host, port)
        .to_socket_addrs()
        .with_context(|| format!("Falha ao resolver endereço {}:{}", host, port))?
        .next()
        .ok_or_else(|| anyhow!("Nenhum endereço resolvido para {}:{}", host, port))
}

#[derive(Debug)]
struct HttpResponse {
    status_code: u16,
    body: Vec<u8>,
}

fn http_local_request(
    port: u16,
    method: &str,
    path: &str,
    timeout: Duration,
) -> Result<HttpResponse> {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("Falha ao conectar em http://127.0.0.1:{}{}", port, path))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        method, path, port
    );
    stream
        .write_all(req.as_bytes())
        .with_context(|| format!("Falha ao enviar {} {}", method, path))?;
    stream.flush()?;

    read_http_response(&mut stream)
}

fn read_http_response<R: Read>(reader: &mut R) -> Result<HttpResponse> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            bail!("Cabeçalho HTTP CDP excedeu limite de 64 KiB");
        }
        let n = reader.read(&mut chunk).context("Falha ao ler resposta HTTP CDP")?;
        if n == 0 {
            bail!("Conexão fechada antes do fim dos cabeçalhos HTTP CDP");
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status_code = parse_http_status_code(status_line)
        .ok_or_else(|| anyhow!("Linha de status HTTP inválida: '{}'", status_line.trim()))?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if key == "content-length" {
                content_length = val.parse::<usize>().ok();
            } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    let mut body_raw = buf[header_end + 4..].to_vec();
    if let Some(expected_len) = content_length {
        while body_raw.len() < expected_len {
            let n = reader
                .read(&mut chunk)
                .context("Falha ao ler corpo HTTP CDP (Content-Length)")?;
            if n == 0 {
                break;
            }
            body_raw.extend_from_slice(&chunk[..n]);
        }
        body_raw.truncate(expected_len);
        return Ok(HttpResponse {
            status_code,
            body: body_raw,
        });
    }

    // Sem Content-Length: lê até EOF e decodifica chunked se aplicável.
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body_raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("Falha ao ler corpo HTTP CDP"),
        }
    }

    let body = if is_chunked {
        decode_chunked_body(&body_raw)?
    } else {
        body_raw
    };

    Ok(HttpResponse { status_code, body })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_http_status_code(status_line: &str) -> Option<u16> {
    let mut parts = status_line.split_whitespace();
    let proto = parts.next()?;
    if !proto.starts_with("HTTP/") {
        return None;
    }
    parts.next()?.parse::<u16>().ok()
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let line_end = raw[i..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| anyhow!("Corpo HTTP chunked malformado (sem CRLF)"))?;
        let size_str = std::str::from_utf8(&raw[i..i + line_end])
            .context("Tamanho de chunk HTTP inválido")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .with_context(|| format!("Tamanho de chunk hexadecimal inválido: '{}'", size_str))?;
        i += line_end + 2;
        if size == 0 {
            break;
        }
        if i + size > raw.len() {
            bail!("Corpo HTTP chunked truncado");
        }
        out.extend_from_slice(&raw[i..i + size]);
        i += size;
        if i + 2 <= raw.len() && &raw[i..i + 2] == b"\r\n" {
            i += 2;
        }
    }
    Ok(out)
}

// ============================================================================
// Auxiliares de ações CDP (URL, teclado, seletores e script read_page)
// ============================================================================

struct KeyDef {
    key: &'static str,
    code: &'static str,
    vk: u32,
    char_text: Option<&'static str>,
}

fn lookup_key_definition(name: &str) -> Option<KeyDef> {
    Some(match name {
        "Enter" => KeyDef { key: "Enter", code: "Enter", vk: 13, char_text: Some("\r") },
        "Backspace" => KeyDef { key: "Backspace", code: "Backspace", vk: 8, char_text: None },
        "Tab" => KeyDef { key: "Tab", code: "Tab", vk: 9, char_text: None },
        "Escape" => KeyDef { key: "Escape", code: "Escape", vk: 27, char_text: None },
        "ArrowUp" => KeyDef { key: "ArrowUp", code: "ArrowUp", vk: 38, char_text: None },
        "ArrowDown" => KeyDef { key: "ArrowDown", code: "ArrowDown", vk: 40, char_text: None },
        "ArrowLeft" => KeyDef { key: "ArrowLeft", code: "ArrowLeft", vk: 37, char_text: None },
        "ArrowRight" => KeyDef { key: "ArrowRight", code: "ArrowRight", vk: 39, char_text: None },
        "Delete" => KeyDef { key: "Delete", code: "Delete", vk: 46, char_text: None },
        "Home" => KeyDef { key: "Home", code: "Home", vk: 36, char_text: None },
        "End" => KeyDef { key: "End", code: "End", vk: 35, char_text: None },
        "PageUp" => KeyDef { key: "PageUp", code: "PageUp", vk: 33, char_text: None },
        "PageDown" => KeyDef { key: "PageDown", code: "PageDown", vk: 34, char_text: None },
        "Space" | " " => KeyDef { key: " ", code: "Space", vk: 32, char_text: Some(" ") },
        _ => return None,
    })
}

fn dispatch_key_events(
    cdp: &mut CdpClient,
    key: &str,
    code: &str,
    vk: u32,
    char_text: Option<&str>,
) -> std::result::Result<(), CdpError> {
    cdp.send(
        "Input.dispatchKeyEvent",
        json!({
            "type": "rawKeyDown",
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }),
        Duration::from_secs(10),
    )?;
    if let Some(text) = char_text {
        cdp.send(
            "Input.dispatchKeyEvent",
            json!({
                "type": "char",
                "text": text,
                "unmodifiedText": text,
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
            }),
            Duration::from_secs(10),
        )?;
    }
    cdp.send(
        "Input.dispatchKeyEvent",
        json!({
            "type": "keyUp",
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }),
        Duration::from_secs(10),
    )?;
    Ok(())
}

fn normalize_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("URL não pode estar vazia");
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("about:")
        || lower.starts_with("file://")
        || lower.starts_with("data:")
        || lower.starts_with("chrome://")
        || lower.starts_with("blob:")
    {
        Ok(trimmed.to_string())
    } else {
        Ok(format!("https://{}", trimmed))
    }
}

fn parse_finite_f64(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    if let Some(n) = v.as_f64() {
        return n.is_finite().then_some(n);
    }
    if let Some(s) = v.as_str() {
        if let Ok(n) = s.trim().parse::<f64>() {
            return n.is_finite().then_some(n);
        }
    }
    None
}

fn parse_non_negative_u64(v: &Value) -> Option<u64> {
    if let Some(u) = v.as_u64() {
        return Some(u);
    }
    if let Some(i) = v.as_i64() {
        return u64::try_from(i).ok();
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 0.0 && f.fract() == 0.0 {
            return Some(f as u64);
        }
    }
    if let Some(s) = v.as_str() {
        return s.trim().parse::<u64>().ok();
    }
    None
}

fn build_locator_expr(cmd: &Value) -> std::result::Result<Option<String>, CdpError> {
    if let Some(idx_val) = cmd.get("index").filter(|v| !v.is_null()) {
        let idx = parse_non_negative_u64(idx_val)
            .ok_or_else(|| CdpError::Command(anyhow!("Invalid element index: {}", idx_val)))?;
        let attr_sel = format!("[data-tensx-idx=\"{}\"]", idx);
        let quoted = serde_json::to_string(&attr_sel)
            .map_err(|e| CdpError::Command(anyhow!("Failed to encode selector: {}", e)))?;
        return Ok(Some(format!("document.querySelector({})", quoted)));
    }
    if let Some(sel) = cmd
        .get("selector")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let quoted = serde_json::to_string(sel)
            .map_err(|e| CdpError::Command(anyhow!("Failed to encode selector: {}", e)))?;
        return Ok(Some(format!("document.querySelector({})", quoted)));
    }
    Ok(None)
}

fn build_read_page_script(max_chars: usize) -> String {
    format!(
        r#"(() => {{
    const maxChars = {max_chars};
    const isVisible = (el) => {{
      if (!el || el.nodeType !== 1) return false;
      const style = window.getComputedStyle(el);
      if (!style) return false;
      if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {{
        return false;
      }}
      const rects = el.getClientRects();
      if (!rects || rects.length === 0) return false;
      const rect = el.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0;
    }};

    const clean = (s, limit = 120) => {{
      const t = String(s || '').replace(/\s+/g, ' ').trim();
      return t.length > limit ? t.slice(0, limit - 1) + '…' : t;
    }};

    document.querySelectorAll('[data-tensx-idx]').forEach((el) => {{
      el.removeAttribute('data-tensx-idx');
    }});

    const selector = [
      'a[href]',
      'button',
      'input:not([type="hidden"])',
      'textarea',
      'select',
      'summary',
      '[role="button"]',
      '[role="link"]',
      '[role="tab"]',
      '[role="menuitem"]',
      '[role="checkbox"]',
      '[role="radio"]',
      '[contenteditable="true"]'
    ].join(',');

    const candidates = Array.from(document.querySelectorAll(selector));
    const elements = [];
    const maxElements = 120;

    for (const el of candidates) {{
      if (elements.length >= maxElements) break;
      if (!isVisible(el)) continue;

      const idx = elements.length;
      el.setAttribute('data-tensx-idx', String(idx));

      const tag = el.tagName.toLowerCase();
      const attrs = [];
      if (tag === 'a') {{
        const href = el.getAttribute('href');
        if (href) attrs.push('href=' + JSON.stringify(clean(href, 100)));
      }} else if (tag === 'input') {{
        const type = el.getAttribute('type') || 'text';
        attrs.push('type=' + JSON.stringify(type));
        const placeholder = el.getAttribute('placeholder');
        if (placeholder) attrs.push('placeholder=' + JSON.stringify(clean(placeholder, 80)));
        const name = el.getAttribute('name');
        if (name) attrs.push('name=' + JSON.stringify(clean(name, 40)));
        if (type === 'checkbox' || type === 'radio') {{
          attrs.push('checked=' + String(Boolean(el.checked)));
        }} else if (el.value && type !== 'password') {{
          attrs.push('value=' + JSON.stringify(clean(el.value, 60)));
        }}
      }} else if (tag === 'textarea') {{
        const placeholder = el.getAttribute('placeholder');
        if (placeholder) attrs.push('placeholder=' + JSON.stringify(clean(placeholder, 80)));
        if (el.value) attrs.push('value=' + JSON.stringify(clean(el.value, 60)));
      }} else if (tag === 'select') {{
        const name = el.getAttribute('name');
        if (name) attrs.push('name=' + JSON.stringify(clean(name, 40)));
        if (el.value) attrs.push('value=' + JSON.stringify(clean(el.value, 60)));
      }} else {{
        const role = el.getAttribute('role');
        if (role) attrs.push('role=' + JSON.stringify(role));
      }}

      const label = clean(
        el.innerText ||
          el.textContent ||
          el.getAttribute('aria-label') ||
          el.getAttribute('title') ||
          el.getAttribute('alt') ||
          '',
        100
      );

      const openTag = attrs.length > 0 ? '<' + tag + ' ' + attrs.join(' ') + '>' : '<' + tag + '>';
      elements.push(label ? '[' + idx + '] ' + openTag + ' ' + label : '[' + idx + '] ' + openTag);
    }}

    let rawText = document.body ? (document.body.innerText || '') : '';
    rawText = rawText.replace(/\r\n/g, '\n').replace(/\n{{3,}}/g, '\n\n').trim();
    const truncated = rawText.length > maxChars;
    const text = truncated ? rawText.slice(0, maxChars) + '\n...[truncated]' : rawText;

    return {{
      url: String(location.href || ''),
      title: String(document.title || ''),
      text,
      elements,
    }};
  }})()"#
    )
}

// ============================================================================
// Descoberta de binário do navegador e prontidão da porta CDP
// ============================================================================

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

fn find_browser_binary() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("TENSX_CHROME_BIN") {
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
                known.push(
                    b.join("Google")
                        .join("Chrome")
                        .join("Application")
                        .join("chrome.exe"),
                );
                known.push(
                    b.join("Microsoft")
                        .join("Edge")
                        .join("Application")
                        .join("msedge.exe"),
                );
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

// ============================================================================
// Testes unitários
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_select_page_target_prefers_normal_page() {
        let targets = json!([
            {
                "id": "sw-1",
                "type": "service_worker",
                "url": "https://example.com/sw.js",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/sw-1"
            },
            {
                "id": "ext-1",
                "type": "page",
                "url": "chrome-extension://abc/popup.html",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/ext-1"
            },
            {
                "id": "dt-1",
                "type": "page",
                "url": "devtools://devtools/bundled/inspector.html",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/dt-1"
            },
            {
                "id": "tab-1",
                "type": "page",
                "url": "https://example.com/",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/tab-1"
            }
        ]);

        let selected = select_page_target(&targets).expect("deve selecionar aba normal");
        assert_eq!(selected.id.as_deref(), Some("tab-1"));
        assert_eq!(selected.url, "https://example.com/");
        assert_eq!(selected.ws_url, "ws://127.0.0.1:9222/devtools/page/tab-1");
    }

    #[test]
    fn test_select_page_target_fallback_and_empty() {
        let only_devtools = json!([
            {
                "id": "dt-1",
                "type": "page",
                "url": "devtools://devtools/bundled/inspector.html",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/dt-1"
            }
        ]);
        let selected = select_page_target(&only_devtools).expect("deve fazer fallback");
        assert_eq!(selected.id.as_deref(), Some("dt-1"));

        let missing_ws = json!([
            { "id": "tab-1", "type": "page", "url": "about:blank" }
        ]);
        assert!(select_page_target(&missing_ws).is_none());
        assert!(select_page_target(&json!([])).is_none());
    }

    #[test]
    fn test_build_and_parse_cdp_json_rpc_messages() {
        let req_str = build_cdp_request(42, "Page.navigate", json!({ "url": "https://tensx.dev" }));
        let req_val: Value = serde_json::from_str(&req_str).expect("JSON válido");
        assert_eq!(req_val["id"], 42);
        assert_eq!(req_val["method"], "Page.navigate");
        assert_eq!(req_val["params"]["url"], "https://tensx.dev");

        let ok_msg = r#"{"id":42,"result":{"frameId":"F1"}}"#;
        match parse_cdp_message(ok_msg).expect("parse ok") {
            CdpIncoming::Response { id, result } => {
                assert_eq!(id, 42);
                let val = result.expect("sem erro");
                assert_eq!(val["frameId"], "F1");
            }
            other => panic!("esperado Response, obtido {:?}", other),
        }

        let err_msg = r#"{"id":43,"error":{"code":-32601,"message":"Method not found"}}"#;
        match parse_cdp_message(err_msg).expect("parse err") {
            CdpIncoming::Response { id, result } => {
                assert_eq!(id, 43);
                let err_str = result.expect_err("esperado erro CDP");
                assert!(err_str.contains("-32601"));
                assert!(err_str.contains("Method not found"));
            }
            other => panic!("esperado Response com erro, obtido {:?}", other),
        }

        let ev_msg = r#"{"method":"Page.loadEventFired","params":{"timestamp":123.45}}"#;
        match parse_cdp_message(ev_msg).expect("parse event") {
            CdpIncoming::Event(ev) => {
                assert_eq!(ev.method, "Page.loadEventFired");
                assert_eq!(ev.params["timestamp"], 123.45);
            }
            other => panic!("esperado Event, obtido {:?}", other),
        }
    }

    #[test]
    fn test_parse_ws_url() {
        let (host, port, path) =
            parse_ws_url("ws://127.0.0.1:9222/devtools/page/ABC123").expect("ws válido");
        assert_eq!(host, "127.0.0.1");
        assert_eq!(port, 9222);
        assert_eq!(path, "/devtools/page/ABC123");

        let (v6_host, v6_port, v6_path) =
            parse_ws_url("ws://[::1]:9333/devtools/browser/1").expect("ipv6 ws válido");
        assert_eq!(v6_host, "::1");
        assert_eq!(v6_port, 9333);
        assert_eq!(v6_path, "/devtools/browser/1");

        assert!(parse_ws_url("http://127.0.0.1:9222/json/list").is_err());
    }

    #[test]
    fn test_read_http_response_content_length_and_chunked() {
        let raw_cl = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 13\r\n\r\n{\"ok\":true}!!";
        let resp = read_http_response(&mut Cursor::new(&raw_cl[..])).expect("CL válido");
        assert_eq!(resp.status_code, 200);
        assert_eq!(resp.body, b"{\"ok\":true}!!");

        let raw_chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n{\"ok\":\r\n5\r\ntrue}\r\n0\r\n\r\n";
        let resp_c = read_http_response(&mut Cursor::new(&raw_chunked[..])).expect("chunked válido");
        assert_eq!(resp_c.status_code, 200);
        assert_eq!(resp_c.body, b"{\"ok\":true}");
    }

    #[test]
    fn test_normalize_url_and_locator_expr() {
        assert_eq!(normalize_url("example.com").unwrap(), "https://example.com");
        assert_eq!(
            normalize_url("http://127.0.0.1:8080/test").unwrap(),
            "http://127.0.0.1:8080/test"
        );
        assert_eq!(normalize_url("about:blank").unwrap(), "about:blank");
        assert!(normalize_url("   ").is_err());

        let by_idx = build_locator_expr(&json!({ "index": 7 }))
            .unwrap()
            .unwrap();
        assert_eq!(by_idx, r#"document.querySelector("[data-tensx-idx=\"7\"]")"#);

        let by_sel = build_locator_expr(&json!({ "selector": "button.submit" }))
            .unwrap()
            .unwrap();
        assert_eq!(by_sel, r#"document.querySelector("button.submit")"#);
    }

    #[test]
    fn test_mock_cdp_websocket_roundtrip_and_large_payload() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock ws");
        let port = listener.local_addr().unwrap().port();

        let server_handle = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept");
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 1024];
            loop {
                let n = sock.read(&mut tmp).expect("read handshake");
                assert!(n > 0);
                req_buf.extend_from_slice(&tmp[..n]);
                if find_header_end(&req_buf).is_some() {
                    break;
                }
            }
            let upgrade_resp =
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: dummy\r\n\r\n";
            sock.write_all(upgrade_resp.as_bytes()).expect("write 101");
            sock.flush().expect("flush 101");

            let mut ws_cfg = WebSocketConfig::default();
            ws_cfg.max_message_size = Some(MAX_WS_MESSAGE_SIZE);
            ws_cfg.max_frame_size = Some(MAX_WS_FRAME_SIZE);
            let mut ws = WebSocket::from_raw_socket(sock, Role::Server, Some(ws_cfg));

            // Responde aos 5 comandos de inicialização + 1 comando de screenshot grande (~3 MB).
            for _ in 0..6 {
                let msg = match ws.read() {
                    Ok(Message::Text(t)) => t,
                    other => panic!("mensagem inesperada no servidor mock: {:?}", other),
                };
                let v: Value = serde_json::from_str(&msg).expect("req json");
                let id = v["id"].as_u64().unwrap();
                let method = v["method"].as_str().unwrap();

                if method == "Page.captureScreenshot" {
                    // Emite um evento intercalado antes da resposta para validar buffer de eventos.
                    ws.send(Message::Text(
                        json!({ "method": "Page.loadEventFired", "params": { "timestamp": 1.0 } })
                            .to_string(),
                    ))
                    .expect("send event");
                    let big_b64 = "A".repeat(3 * 1024 * 1024);
                    ws.send(Message::Text(
                        json!({ "id": id, "result": { "data": big_b64 } }).to_string(),
                    ))
                    .expect("send screenshot");
                } else {
                    ws.send(Message::Text(
                        json!({ "id": id, "result": {} }).to_string(),
                    ))
                    .expect("send ok");
                }
            }
        });

        let ws_url = format!("ws://127.0.0.1:{}/devtools/page/mock-1", port);
        let mut client = CdpClient::connect(&ws_url, Some("mock-1".to_string()))
            .expect("CdpClient::connect deve completar handshake e habilitar domínios");

        let shot = client
            .send(
                "Page.captureScreenshot",
                json!({ "format": "png" }),
                Duration::from_secs(5),
            )
            .expect("screenshot grande deve ser recebido sem estourar buffer");
        assert_eq!(shot["data"].as_str().unwrap().len(), 3 * 1024 * 1024);
        assert!(
            client.take_buffered_event("Page.loadEventFired").is_some(),
            "evento intercalado Page.loadEventFired deve permanecer em buffer"
        );

        client.close();
        server_handle.join().expect("mock server thread");
    }

    #[test]
    fn test_dispatch_frame_screenshot_and_input_on_mock_cdp() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock ws");
        let port = listener.local_addr().unwrap().port();

        let server_handle = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept");
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 1024];
            loop {
                let n = sock.read(&mut tmp).expect("read handshake");
                assert!(n > 0);
                req_buf.extend_from_slice(&tmp[..n]);
                if find_header_end(&req_buf).is_some() {
                    break;
                }
            }
            let upgrade_resp =
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: dummy\r\n\r\n";
            sock.write_all(upgrade_resp.as_bytes()).expect("write 101");
            sock.flush().expect("flush 101");

            let mut ws = WebSocket::from_raw_socket(sock, Role::Server, None);
            loop {
                let msg = match ws.read() {
                    Ok(Message::Text(t)) => t,
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => continue,
                };
                let v: Value = serde_json::from_str(&msg).expect("req json");
                let id = v["id"].as_u64().unwrap();
                let method = v["method"].as_str().unwrap();

                let result = match method {
                    "Page.captureScreenshot" => json!({ "data": "iVBORw0KGgo=" }),
                    "Runtime.evaluate" => json!({
                        "result": {
                            "type": "object",
                            "value": {
                                "url": "https://example.org",
                                "title": "Example",
                                "width": 1280,
                                "height": 800
                            }
                        }
                    }),
                    "Page.getNavigationHistory" => json!({
                        "currentIndex": 1,
                        "entries": [
                            { "id": 10, "url": "https://prev.example" },
                            { "id": 11, "url": "https://example.org" }
                        ]
                    }),
                    _ => json!({}),
                };
                ws.send(Message::Text(json!({ "id": id, "result": result }).to_string()))
                    .expect("send reply");
            }
        });

        let ws_url = format!("ws://127.0.0.1:{}/devtools/page/mock-2", port);
        let client = CdpClient::connect(&ws_url, Some("mock-2".to_string())).expect("connect");

        let mut ctrl = BrowserController::new();
        ctrl.cdp = Some(client);

        let frame = ctrl.dispatch_command(&json!({ "op": "frame", "quality": 80 })).unwrap();
        assert_eq!(frame["ok"], true);
        assert_eq!(frame["mime"], "image/jpeg");
        assert_eq!(frame["image_base64"], "iVBORw0KGgo=");
        assert_eq!(frame["width"], 1280);
        assert_eq!(frame["height"], 800);
        assert_eq!(frame["url"], "https://example.org");

        let shot = ctrl.dispatch_command(&json!({ "op": "screenshot" })).unwrap();
        assert_eq!(shot["ok"], true);
        assert_eq!(shot["base64"], "iVBORw0KGgo=");
        assert_eq!(shot["title"], "Example");

        let click = ctrl
            .dispatch_command(&json!({ "op": "click_xy", "x": 100.5, "y": 200.25 }))
            .unwrap();
        assert_eq!(click["ok"], true);
        assert_eq!(click["x"], 100.5);

        let key = ctrl
            .dispatch_command(&json!({ "op": "key_press", "text": "ola", "key": "Enter" }))
            .unwrap();
        assert_eq!(key["ok"], true);

        let wheel = ctrl
            .dispatch_command(&json!({ "op": "scroll_xy", "delta_y": 300.0, "x": 640.0, "y": 400.0 }))
            .unwrap();
        assert_eq!(wheel["ok"], true);
        assert_eq!(wheel["delta_y"], 300.0);

        let unknown = ctrl.dispatch_command(&json!({ "op": "nao_existe" })).unwrap();
        assert_eq!(unknown["ok"], false);

        ctrl.shutdown();
        server_handle.join().expect("mock server thread");
    }

    #[test]
    fn test_browser_tool_schemas_complete() {
        let schemas = browser_tool_schemas();
        assert_eq!(schemas.len(), 6);
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|s| s["function"]["name"].as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "browser_navigate",
                "browser_read_page",
                "browser_click",
                "browser_type",
                "browser_scroll",
                "browser_screenshot",
            ]
        );
    }
}

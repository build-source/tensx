//! Controle Remoto Seguro para WMap Studio (acesso via celular na rede Wi-Fi/LAN,
//! Tailscale ou túnel HTTPS `cloudflared`), com geração nativa de QR Code em SVG
//! sem dependências externas e autenticação por token/cookie `HttpOnly`.

use anyhow::{anyhow, bail, Context, Result};
use axum::body::Body;
use axum::http::{header, Method, Request, Response, StatusCode};
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use axum::Router;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;

const DEFAULT_REMOTE_PORT: u16 = 11435;
const COOKIE_NAME: &str = "wmap_remote_auth";

pub fn default_remote_config_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("wmap").join("remote.json");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("wmap").join("remote.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".config").join("wmap").join("remote.json");
            }
        }
    }
    PathBuf::from("remote.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RemoteConfigFile {
    token: String,
    #[serde(default = "default_remote_port")]
    port: u16,
    #[serde(default)]
    auto_enable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    public_url: Option<String>,
}

fn default_remote_port() -> u16 {
    DEFAULT_REMOTE_PORT
}

#[derive(Debug, Clone, Serialize)]
pub struct RemoteStatus {
    pub enabled: bool,
    pub port: u16,
    pub lan_ip: Option<String>,
    pub tailscale_ip: Option<String>,
    pub lan_url: Option<String>,
    pub tailscale_url: Option<String>,
    pub tunnel_running: bool,
    pub tunnel_url: Option<String>,
    pub public_url: Option<String>,
    pub cloudflared_available: bool,
    pub token: String,
    pub qr_svg: Option<String>,
    pub active_pair_url: Option<String>,
    pub last_error: Option<String>,
}

struct RemoteStateInner {
    cfg_path: PathBuf,
    cfg: RemoteConfigFile,
    enabled: bool,
    shutdown_tx: Option<oneshot::Sender<()>>,
    tunnel_child: Option<Child>,
    tunnel_url: Option<String>,
    last_error: Option<String>,
}

pub struct RemoteAccessManager {
    inner: Arc<Mutex<RemoteStateInner>>,
}

impl Default for RemoteAccessManager {
    fn default() -> Self {
        Self::new()
    }
}

impl RemoteAccessManager {
    pub fn new() -> Self {
        let cfg_path = default_remote_config_path();
        let cfg = load_or_init_config(&cfg_path);
        Self {
            inner: Arc::new(Mutex::new(RemoteStateInner {
                cfg_path,
                cfg,
                enabled: false,
                shutdown_tx: None,
                tunnel_child: None,
                tunnel_url: None,
                last_error: None,
            })),
        }
    }

    pub fn should_auto_enable(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.cfg.auto_enable
    }

    pub fn status(&self) -> RemoteStatus {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        build_status(&inner)
    }

    /// Ativa o listener secundário em `0.0.0.0:<port>` com middleware de pareamento obrigatório
    /// sem reiniciar o servidor principal nem recarregar modelos na GPU.
    pub async fn enable(&self, port_opt: Option<u16>, inner_app: Router) -> Result<RemoteStatus> {
        let port = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let target_port = port_opt.unwrap_or(inner.cfg.port).max(1024);
            if inner.enabled && inner.cfg.port == target_port {
                return Ok(build_status(&inner));
            }
            if let Some(tx) = inner.shutdown_tx.take() {
                let _ = tx.send(());
            }
            inner.enabled = false;
            inner.cfg.port = target_port;
            inner.last_error = None;
            let _ = save_config(&inner.cfg_path, &inner.cfg);
            target_port
        };

        let bind_addr = format!("0.0.0.0:{}", port);
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .with_context(|| format!("Não foi possível abrir porta remota {}", bind_addr))?;

        let shared_inner = Arc::clone(&self.inner);
        let protected_app = inner_app.layer(middleware::from_fn_with_state(
            Arc::clone(&shared_inner),
            remote_auth_middleware,
        ));

        let (tx, rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let serve_res = axum::serve(listener, protected_app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
            if let Err(e) = serve_res {
                eprintln!("[wmap-remote] Erro no listener remoto: {}", e);
                let mut g = shared_inner.lock().unwrap_or_else(|e| e.into_inner());
                g.enabled = false;
                g.last_error = Some(e.to_string());
            }
        });

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.enabled = true;
        inner.cfg.auto_enable = true;
        let _ = save_config(&inner.cfg_path, &inner.cfg);
        inner.shutdown_tx = Some(tx);
        inner.last_error = None;
        eprintln!("[wmap-remote] Acesso remoto ativo em http://0.0.0.0:{}", port);
        Ok(build_status(&inner))
    }

    pub fn disable(&self) -> RemoteStatus {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = inner.shutdown_tx.take() {
            let _ = tx.send(());
        }
        stop_tunnel_locked(&mut inner);
        inner.enabled = false;
        inner.cfg.auto_enable = false;
        let _ = save_config(&inner.cfg_path, &inner.cfg);
        inner.last_error = None;
        build_status(&inner)
    }

    pub fn regenerate_token(&self) -> Result<RemoteStatus> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.cfg.token = generate_secure_token();
        save_config(&inner.cfg_path, &inner.cfg)?;
        Ok(build_status(&inner))
    }

    pub fn start_tunnel(&self) -> Result<RemoteStatus> {
        let (port, cf_bin) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !inner.enabled {
                bail!("Ative o Acesso Remoto primeiro antes de iniciar o túnel HTTPS.");
            }
            if inner
                .cfg
                .public_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_some()
            {
                // Domínio fixo permanente (Named Tunnel) já está configurado;
                // nunca sobrescrever com Quick Tunnel aleatório *.trycloudflare.com.
                stop_tunnel_locked(&mut inner);
                inner.last_error = None;
                return Ok(build_status(&inner));
            }
            if inner.tunnel_child.is_some() {
                return Ok(build_status(&inner));
            }
            let Some(bin) = crate::mcp_client::resolve_binary_in_enriched_path("cloudflared") else {
                let msg = "Binário `cloudflared` não encontrado no sistema. Use o Wi-Fi local (LAN), Tailscale ou instale o `cloudflared` para túnel público HTTPS.";
                inner.last_error = Some(msg.to_string());
                bail!("{}", msg);
            };
            (inner.cfg.port, bin)
        };

        let mut cmd = Command::new(&cf_bin);
        cmd.args([
            "tunnel",
            "--url",
            &format!("http://127.0.0.1:{}", port),
            "--no-autoupdate",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Falha ao iniciar cloudflared em {}", cf_bin.display()))?;

        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| anyhow!("Falha ao capturar saída do cloudflared"))?;

        let shared = Arc::clone(&self.inner);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(url) = extract_trycloudflare_url(&line) {
                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.tunnel_url = Some(url);
                    g.last_error = None;
                }
            }
        });

        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.tunnel_child = Some(child);
            inner.tunnel_url = None;
            inner.last_error = None;
        }

        // Aguarda brevemente (até 6s) pela URL pública gerada pelo cloudflared
        for _ in 0..30 {
            std::thread::sleep(Duration::from_millis(200));
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.tunnel_url.is_some() {
                return Ok(build_status(&inner));
            }
        }
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Ok(build_status(&inner))
    }

    pub fn stop_tunnel(&self) -> RemoteStatus {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        stop_tunnel_locked(&mut inner);
        build_status(&inner)
    }

    pub fn shutdown(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = inner.shutdown_tx.take() {
            let _ = tx.send(());
        }
        stop_tunnel_locked(&mut inner);
        inner.enabled = false;
    }
}

impl Drop for RemoteAccessManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn stop_tunnel_locked(inner: &mut RemoteStateInner) {
    if let Some(mut child) = inner.tunnel_child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    inner.tunnel_url = None;
}

fn extract_trycloudflare_url(line: &str) -> Option<String> {
    let idx = line.find("https://")?;
    let rest = &line[idx..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '"' || c == '\'' || c == '|' || c == ')')
        .unwrap_or(rest.len());
    let cand = &rest[..end];
    if cand.contains(".trycloudflare.com") {
        Some(cand.trim_end_matches('/').to_string())
    } else {
        None
    }
}

fn build_status(inner: &RemoteStateInner) -> RemoteStatus {
    let lan_ip = detect_lan_ipv4();
    let tailscale_ip = detect_tailscale_ipv4();
    let port = inner.cfg.port;
    let tok = inner.cfg.token.clone();
    let lan_url = lan_ip
        .as_ref()
        .map(|ip| format!("http://{}:{}/pair?token={}", ip, port, tok));
    let tailscale_url = tailscale_ip
        .as_ref()
        .map(|ip| format!("http://{}:{}/pair?token={}", ip, port, tok));
    let public_url = inner
        .cfg
        .public_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|base| base.trim_end_matches('/').to_string());
    let fixed_public_url = public_url
        .as_deref()
        .map(|base| format!("{}/pair?token={}", base, tok));
    let tunnel_url = inner
        .tunnel_url
        .as_ref()
        .map(|base| format!("{}/pair?token={}", base.trim_end_matches('/'), tok))
        .or(fixed_public_url);
    let active_pair_url = tunnel_url
        .clone()
        .or_else(|| lan_url.clone())
        .or_else(|| tailscale_url.clone());
    let qr_svg = if inner.enabled {
        active_pair_url.as_deref().map(generate_qr_svg)
    } else {
        None
    };
    let cf_avail = crate::mcp_client::resolve_binary_in_enriched_path("cloudflared").is_some();
    RemoteStatus {
        enabled: inner.enabled,
        port,
        lan_ip,
        tailscale_ip,
        lan_url,
        tailscale_url,
        tunnel_running: inner.tunnel_child.is_some(),
        tunnel_url,
        public_url,
        cloudflared_available: cf_avail,
        token: tok,
        qr_svg,
        active_pair_url,
        last_error: inner.last_error.clone(),
    }
}

fn load_or_init_config(path: &Path) -> RemoteConfigFile {
    if let Ok(raw) = std::fs::read_to_string(path) {
        if let Ok(cfg) = serde_json::from_str::<RemoteConfigFile>(&raw) {
            if cfg.token.len() >= 16 {
                return cfg;
            }
        }
    }
    let cfg = RemoteConfigFile {
        token: generate_secure_token(),
        port: DEFAULT_REMOTE_PORT,
        auto_enable: false,
        public_url: None,
    };
    let _ = save_config(path, &cfg);
    cfg
}

fn save_config(path: &Path, cfg: &RemoteConfigFile) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_string_pretty(cfg)?;
    std::fs::write(&tmp, format!("{}\n", data))?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn generate_secure_token() -> String {
    let mut hasher = Sha256::new();
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 32];
            if f.read_exact(&mut buf).is_ok() {
                hasher.update(buf);
            }
        }
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.update(now.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    let stack_addr = &now as *const u128 as usize;
    hasher.update(stack_addr.to_le_bytes());
    let digest = hasher.finalize();
    hex::encode(&digest[..16])
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_cookie<'a>(cookie_header: &'a str, name: &str) -> Option<&'a str> {
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim() == name {
                return Some(v.trim());
            }
        }
    }
    None
}

fn extract_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

async fn remote_auth_middleware(
    axum::extract::State(shared): axum::extract::State<Arc<Mutex<RemoteStateInner>>>,
    req: Request<Body>,
    next: Next,
) -> Response<Body> {
    let expected = {
        let g = shared.lock().unwrap_or_else(|e| e.into_inner());
        g.cfg.token.clone()
    };

    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();

    if req.method() == Method::OPTIONS
        || path == "/icon.svg"
        || path == "/icon-192.png"
        || path == "/icon-512.png"
        || path == "/apple-touch-icon.png"
        || path == "/manifest.json"
        || path == "/sw.js"
    {
        return next.run(req).await;
    }

    // Rota de pareamento via QR Code: GET /pair?token=<SECRET>
    if path == "/pair" {
        let supplied = extract_query_param(&query, "token").unwrap_or("");
        if constant_time_eq(supplied, &expected) {
            let cookie = format!(
                "{}={}; HttpOnly; Path=/; SameSite=Lax; Max-Age=2592000",
                COOKIE_NAME, expected
            );
            return Response::builder()
                .status(StatusCode::FOUND)
                .header(header::SET_COOKIE, cookie)
                .header(header::LOCATION, "/")
                .body(Body::empty())
                .unwrap_or_else(|_| StatusCode::FOUND.into_response());
        }
        return pair_login_page(Some("Token inválido. Escaneie o QR Code novamente ou digite o código correto."));
    }

    // Verifica Cookie HttpOnly, Bearer ou X-WMap-Remote-Token
    let cookie_ok = req
        .headers()
        .get(header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .and_then(|h| extract_cookie(h, COOKIE_NAME))
        .is_some_and(|v| constant_time_eq(v, &expected));

    let bearer_ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer "))
        .is_some_and(|v| constant_time_eq(v.trim(), &expected));

    let xtok_ok = req
        .headers()
        .get("x-wmap-remote-token")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| constant_time_eq(v.trim(), &expected));

    if cookie_ok || bearer_ok || xtok_ok {
        return next.run(req).await;
    }

    // Navegador pedindo HTML -> tela de pareamento mobile amigável
    let accepts_html = req
        .headers()
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("text/html"));

    if req.method() == Method::GET && (path == "/" || accepts_html) {
        return pair_login_page(None);
    }

    (
        StatusCode::UNAUTHORIZED,
        axum::Json(json!({
            "error": {
                "message": "Sessão remota não pareada. Escaneie o QR Code do WMap Studio.",
                "type": "remote_auth_required"
            }
        })),
    )
        .into_response()
}

fn pair_login_page(error_msg: Option<&str>) -> Response<Body> {
    let err_html = error_msg
        .map(|m| {
            format!(
                r#"<div style="margin-bottom:14px;padding:10px 12px;border-radius:10px;background:rgba(248,113,113,0.14);border:1px solid rgba(248,113,113,0.4);color:#fca5a5;font-size:13px;">{}</div>"#,
                m
            )
        })
        .unwrap_or_default();

    let html = format!(
        r##"<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<link rel="manifest" href="/manifest.json"><link rel="apple-touch-icon" href="/apple-touch-icon.png"><meta name="theme-color" content="#070709">
<title>WMap Studio · Pareamento Remoto</title></head>
<body style="margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#070709;color:#F5F5F7;font-family:Inter,system-ui,-apple-system,sans-serif;padding:20px;">
<form method="GET" action="/pair" style="width:100%;max-width:380px;background:#0F1014;border:1px solid #272A34;border-radius:18px;padding:26px;box-shadow:0 20px 50px rgba(0,0,0,0.65);">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">
    <img src="/icon-192.png?v=2.1.7" alt="WMap Studio" style="width:42px;height:42px;border-radius:10px;border:1px solid rgba(254,200,3,0.28);background:#000;display:block;" />
    <div><div style="font-weight:700;font-size:16px;color:#FFFFFF;">WMap Studio Remoto</div><div style="font-size:12px;color:#A1A6B3;">Acesso protegido por pareamento</div></div>
  </div>
  {}
  <label style="display:block;font-size:12px;color:#A1A6B3;margin-bottom:6px;">Token de Pareamento</label>
  <input name="token" type="password" required autocomplete="off" placeholder="Cole o token ou escaneie o QR Code" style="width:100%;box-sizing:border-box;padding:12px;border-radius:10px;background:#070709;border:1px solid #272A34;color:#F5F5F7;font-family:monospace;font-size:14px;margin-bottom:14px;">
  <button type="submit" style="width:100%;padding:12px;border-radius:10px;border:0;background:#FEC803;color:#070709;font-weight:700;font-size:14px;cursor:pointer;">Conectar ao WMap Studio</button>
</form></body></html>"##,
        err_html
    );

    Response::builder()
        .status(StatusCode::UNAUTHORIZED)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .body(Body::from(html))
        .unwrap_or_else(|_| StatusCode::UNAUTHORIZED.into_response())
}

fn detect_lan_ipv4() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if ip.is_ipv4() && !ip.is_loopback() {
        Some(ip.to_string())
    } else {
        None
    }
}

fn detect_tailscale_ipv4() -> Option<String> {
    let bin = crate::mcp_client::resolve_binary_in_enriched_path("tailscale")?;
    let out = Command::new(bin)
        .args(["ip", "-4"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && l.contains('.'))
        .map(str::to_string)
}

// ============================================================================
// Gerador QR Code ISO/IEC 18004 puro em Rust (Byte-Mode, ECC-L, Versões 1..10)
// Zero crates externas — renderiza SVG nítido pronto para câmera de celular!
// ============================================================================

struct QrVerSpec {
    ver: usize,
    total_cw: usize,
    ec_cw: usize,
    blocks: usize,
    align: &'static [usize],
}

// Versões 1..10 ECC-L (capacidade em bytes: 17, 32, 53, 78, 106, 134, 154, 192, 230, 271)
const QR_SPECS_L: &[QrVerSpec] = &[
    QrVerSpec { ver: 1, total_cw: 26, ec_cw: 7, blocks: 1, align: &[] },
    QrVerSpec { ver: 2, total_cw: 44, ec_cw: 10, blocks: 1, align: &[6, 18] },
    QrVerSpec { ver: 3, total_cw: 70, ec_cw: 15, blocks: 1, align: &[6, 22] },
    QrVerSpec { ver: 4, total_cw: 100, ec_cw: 20, blocks: 1, align: &[6, 26] },
    QrVerSpec { ver: 5, total_cw: 134, ec_cw: 26, blocks: 1, align: &[6, 30] },
    QrVerSpec { ver: 6, total_cw: 172, ec_cw: 18, blocks: 2, align: &[6, 34] },
    QrVerSpec { ver: 7, total_cw: 196, ec_cw: 20, blocks: 2, align: &[6, 22, 38] },
    QrVerSpec { ver: 8, total_cw: 242, ec_cw: 24, blocks: 2, align: &[6, 24, 42] },
    QrVerSpec { ver: 9, total_cw: 292, ec_cw: 30, blocks: 2, align: &[6, 26, 46] },
    QrVerSpec { ver: 10, total_cw: 346, ec_cw: 18, blocks: 4, align: &[6, 28, 50] },
];

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut res = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            res ^= a;
        }
        let hi = (a & 0x80) != 0;
        a <<= 1;
        if hi {
            a ^= 0x1d;
        }
        b >>= 1;
    }
    res
}

fn rs_generator_poly(deg: usize) -> Vec<u8> {
    let mut poly = vec![1u8];
    let mut root = 1u8;
    for _ in 0..deg {
        let mut next = vec![0u8; poly.len() + 1];
        for i in 0..poly.len() {
            next[i] ^= poly[i];
            next[i + 1] ^= gf_mul(poly[i], root);
        }
        poly = next;
        root = gf_mul(root, 2);
    }
    poly
}

fn rs_remainder(data: &[u8], ec_len: usize) -> Vec<u8> {
    let gen = rs_generator_poly(ec_len);
    let mut rem = vec![0u8; ec_len];
    for &b in data {
        let factor = b ^ rem[0];
        rem.remove(0);
        rem.push(0);
        for i in 0..ec_len {
            rem[i] ^= gf_mul(gen[i + 1], factor);
        }
    }
    rem
}

pub fn generate_qr_svg(text: &str) -> String {
    let bytes = text.as_bytes();
    let spec = QR_SPECS_L
        .iter()
        .find(|s| {
            let data_cw = s.total_cw - s.ec_cw * s.blocks;
            let overhead_bytes = if s.ver <= 9 { 2 } else { 3 };
            bytes.len() + overhead_bytes <= data_cw
        })
        .unwrap_or_else(|| QR_SPECS_L.last().unwrap());

    let data_cw = spec.total_cw - spec.ec_cw * spec.blocks;
    let payload = if bytes.len() > data_cw.saturating_sub(3) {
        &bytes[..data_cw.saturating_sub(3)]
    } else {
        bytes
    };

    // Codifica bits: modo Byte (0100), contagem (8 ou 16 bits), dados, terminador, pad bytes
    let mut bits: Vec<bool> = Vec::with_capacity(data_cw * 8);
    let push_bits = |v: &mut Vec<bool>, val: u32, n: usize| {
        for i in (0..n).rev() {
            v.push(((val >> i) & 1) != 0);
        }
    };
    push_bits(&mut bits, 0b0100, 4);
    let cc_bits = if spec.ver <= 9 { 8 } else { 16 };
    push_bits(&mut bits, payload.len() as u32, cc_bits);
    for &b in payload {
        push_bits(&mut bits, b as u32, 8);
    }
    let cap_bits = data_cw * 8;
    let term = (cap_bits.saturating_sub(bits.len())).min(4);
    push_bits(&mut bits, 0, term);
    while bits.len() % 8 != 0 {
        bits.push(false);
    }
    let mut codewords: Vec<u8> = bits
        .chunks(8)
        .map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | u8::from(b)))
        .collect();
    let pads = [0xec_u8, 0x11_u8];
    let mut pi = 0usize;
    while codewords.len() < data_cw {
        codewords.push(pads[pi % 2]);
        pi += 1;
    }

    // Divide em blocos RS (tratando blocos curtos/longos conforme ISO 18004)
    let short_blocks = spec.blocks - (spec.total_cw % spec.blocks);
    let short_data_len = data_cw / spec.blocks;
    let mut data_blocks: Vec<Vec<u8>> = Vec::with_capacity(spec.blocks);
    let mut ec_blocks: Vec<Vec<u8>> = Vec::with_capacity(spec.blocks);
    let mut offset = 0usize;
    for b in 0..spec.blocks {
        let len = short_data_len + usize::from(b >= short_blocks);
        let blk = codewords[offset..offset + len].to_vec();
        offset += len;
        ec_blocks.push(rs_remainder(&blk, spec.ec_cw));
        data_blocks.push(blk);
    }

    // Intercala codewords de dados e de correção de erro
    let mut final_cw: Vec<u8> = Vec::with_capacity(spec.total_cw);
    let max_dlen = data_blocks.iter().map(|b| b.len()).max().unwrap_or(0);
    for i in 0..max_dlen {
        for blk in &data_blocks {
            if i < blk.len() {
                final_cw.push(blk[i]);
            }
        }
    }
    for i in 0..spec.ec_cw {
        for blk in &ec_blocks {
            final_cw.push(blk[i]);
        }
    }

    let size = spec.ver * 4 + 17;
    let mut modules = vec![vec![false; size]; size];
    let mut is_fn = vec![vec![false; size]; size];

    let set_fn = |m: &mut Vec<Vec<bool>>, f: &mut Vec<Vec<bool>>, r: usize, c: usize, dark: bool| {
        if r < m.len() && c < m.len() {
            m[r][c] = dark;
            f[r][c] = true;
        }
    };

    // 1. Finder patterns + separadores
    for &(fr, fc) in &[(0usize, 0usize), (0, size - 7), (size - 7, 0)] {
        for dr in -1isize..=7 {
            for dc in -1isize..=7 {
                let r = fr as isize + dr;
                let c = fc as isize + dc;
                if r >= 0 && c >= 0 && (r as usize) < size && (c as usize) < size {
                    let in_box = (0..=6).contains(&dr) && (0..=6).contains(&dc);
                    let dark = in_box
                        && (dr == 0
                            || dr == 6
                            || dc == 0
                            || dc == 6
                            || ((2..=4).contains(&dr) && (2..=4).contains(&dc)));
                    set_fn(&mut modules, &mut is_fn, r as usize, c as usize, dark);
                }
            }
        }
    }

    // 2. Timing patterns
    for i in 8..(size - 8) {
        let dark = i % 2 == 0;
        if !is_fn[6][i] {
            set_fn(&mut modules, &mut is_fn, 6, i, dark);
        }
        if !is_fn[i][6] {
            set_fn(&mut modules, &mut is_fn, i, 6, dark);
        }
    }

    // 3. Alignment patterns
    for &ar in spec.align {
        for &ac in spec.align {
            if is_fn[ar][ac] {
                continue;
            }
            for dr in -2isize..=2 {
                for dc in -2isize..=2 {
                    let dark = dr.abs() == 2 || dc.abs() == 2 || (dr == 0 && dc == 0);
                    set_fn(
                        &mut modules,
                        &mut is_fn,
                        (ar as isize + dr) as usize,
                        (ac as isize + dc) as usize,
                        dark,
                    );
                }
            }
        }
    }

    // 4. Reserva áreas de format info + dark module
    for i in 0..9 {
        if i != 6 {
            set_fn(&mut modules, &mut is_fn, 8, i, false);
            set_fn(&mut modules, &mut is_fn, i, 8, false);
        }
    }
    for i in (size - 8)..size {
        set_fn(&mut modules, &mut is_fn, 8, i, false);
        set_fn(&mut modules, &mut is_fn, i, 8, false);
    }
    set_fn(&mut modules, &mut is_fn, size - 8, 8, true);

    // 5. Version info (obrigatório para ver >= 7)
    if spec.ver >= 7 {
        let mut rem = (spec.ver as u32) << 12;
        for i in (12..18).rev() {
            if (rem >> i) & 1 != 0 {
                rem ^= 0x1f25 << (i - 12);
            }
        }
        let vbits = ((spec.ver as u32) << 12) | rem;
        for i in 0..18 {
            let dark = ((vbits >> i) & 1) != 0;
            let a = size - 11 + (i % 3);
            let b = i / 3;
            set_fn(&mut modules, &mut is_fn, a, b, dark);
            set_fn(&mut modules, &mut is_fn, b, a, dark);
        }
    }

    // 6. Posiciona bits em zig-zag aplicando máscara 0: (r + c) % 2 == 0
    let mut bit_idx = 0usize;
    let total_bits = final_cw.len() * 8;
    let mut col = size as isize - 1;
    let mut upward = true;
    while col > 0 {
        if col == 6 {
            col -= 1;
        }
        for step in 0..size {
            let r = if upward { size - 1 - step } else { step };
            for dx in 0..2 {
                let c = (col - dx) as usize;
                if is_fn[r][c] {
                    continue;
                }
                let bit = if bit_idx < total_bits {
                    ((final_cw[bit_idx / 8] >> (7 - (bit_idx % 8))) & 1) != 0
                } else {
                    false
                };
                bit_idx += 1;
                let mask = (r + c) % 2 == 0;
                modules[r][c] = bit ^ mask;
            }
        }
        upward = !upward;
        col -= 2;
    }

    // 7. Grava format bits para ECC-L (01) + Mask 0 (000) -> 5 bits = 0b01000
    // BCH(15,5) ^ 0x5412 => 0x77c4 (111011111000100)
    const FMT_L_MASK0: u32 = 0x77c4;
    for i in 0..=5 {
        modules[8][i] = ((FMT_L_MASK0 >> (14 - i)) & 1) != 0;
    }
    modules[8][7] = ((FMT_L_MASK0 >> 8) & 1) != 0;
    modules[8][8] = ((FMT_L_MASK0 >> 7) & 1) != 0;
    modules[7][8] = ((FMT_L_MASK0 >> 6) & 1) != 0;
    for i in 0..6 {
        modules[5 - i][8] = ((FMT_L_MASK0 >> (5 - i)) & 1) != 0;
    }
    for i in 0..8 {
        modules[8][size - 1 - i] = ((FMT_L_MASK0 >> i) & 1) != 0;
    }
    for i in 0..7 {
        modules[size - 7 + i][8] = ((FMT_L_MASK0 >> (14 - i)) & 1) != 0;
    }

    // 8. Serializa SVG compacto com quiet zone de 4 módulos
    let quiet = 4usize;
    let vb = size + quiet * 2;
    let mut path = String::with_capacity(size * size * 6);
    for r in 0..size {
        for c in 0..size {
            if modules[r][c] {
                path.push_str(&format!("M{},{}h1v1h-1z", c + quiet, r + quiet));
            }
        }
    }
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb} {vb}" shape-rendering="crispEdges"><rect width="{vb}" height="{vb}" fill="#ffffff"/><path d="{path}" fill="#0b0e14"/></svg>"##,
        vb = vb,
        path = path
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qr_svg_generation_valid_structure() {
        let svg = generate_qr_svg("http://192.168.1.50:11435/pair?token=0123456789abcdef0123456789abcdef");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("viewBox=\"0 0 "));
        assert!(svg.contains("<path d=\"M"));
        assert!(svg.ends_with("</svg>"));
    }

    #[test]
    fn test_token_and_cookie_helpers() {
        let t1 = generate_secure_token();
        let t2 = generate_secure_token();
        assert_eq!(t1.len(), 32);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(constant_time_eq(&t1, &t1));
        assert!(!constant_time_eq(&t1, "00000000000000000000000000000000"));
        let _ = t2;
        let hdr = format!("foo=bar; {}={}; baz=1", COOKIE_NAME, t1);
        assert_eq!(extract_cookie(&hdr, COOKIE_NAME), Some(t1.as_str()));
    }
}

//! Controle Remoto Seguro para TensX Studio (acesso via celular na rede Wi-Fi/LAN,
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
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;

const DEFAULT_REMOTE_PORT: u16 = 11435;
const COOKIE_NAME: &str = "tensx_remote_auth";
const PAIR_TTL: u64 = 600;
// Cookies have a browser-imposed lifetime limit. Non-expiring sessions renew it
// while the device remains active, and can always be revoked on the computer.
const RENEWABLE_COOKIE_TTL: u64 = 365 * 24 * 60 * 60;
const MAX_SESSION_HOURS: u32 = 365 * 24;
fn default_session_hours() -> u32 { 24 }
fn session_alive(expires_at: u64, now: u64) -> bool { expires_at == 0 || expires_at > now }

pub fn default_remote_config_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("tensx").join("remote.json");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("remote.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("tensx")
                    .join("remote.json");
            }
        }
    }
    PathBuf::from("remote.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RemoteConfigFile {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    token: String, // Legacy token, discarded on load.
    #[serde(default)]
    sessions: Vec<DeviceSession>,
    #[serde(default = "default_remote_port")]
    port: u16,
    #[serde(default)]
    auto_enable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    public_url: Option<String>,
    #[serde(default = "default_session_hours")]
    session_duration_hours: u32, // 0 means no server-side expiration.
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DeviceSession {
    id: String,
    token_hash: String,
    label: String,
    created_at: u64,
    expires_at: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    id: String,
    label: String,
    created_at: u64,
    expires_at: u64,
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
    pub sessions: Vec<DeviceInfo>,
    pub pairing_expires_at: Option<u64>,
    pub session_duration_hours: u32,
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
    pairing: Option<(String, u64)>,
    pair_attempts: VecDeque<Instant>,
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
                pairing: None,
                pair_attempts: VecDeque::new(),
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
                eprintln!("[tensx-remote] Erro no listener remoto: {}", e);
                let mut g = shared_inner.lock().unwrap_or_else(|e| e.into_inner());
                g.enabled = false;
                g.last_error = Some(e.to_string());
            }
        });

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.enabled = true;
        inner.cfg.auto_enable = true;
        inner.pairing = Some((generate_secure_token(), now_seconds() + PAIR_TTL));
        let _ = save_config(&inner.cfg_path, &inner.cfg);
        inner.shutdown_tx = Some(tx);
        inner.last_error = None;
        eprintln!(
            "[tensx-remote] Acesso remoto ativo em http://0.0.0.0:{}",
            port
        );
        Ok(build_status(&inner))
    }

    pub fn disable(&self) -> Result<RemoteStatus> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = inner.shutdown_tx.take() {
            let _ = tx.send(());
        }
        stop_tunnel_locked(&mut inner);
        inner.enabled = false;
        inner.pairing = None;
        inner.cfg.sessions.clear();
        inner.cfg.auto_enable = false;
        save_config(&inner.cfg_path, &inner.cfg)
            .context("Acesso remoto encerrado, mas não foi possível salvar a revogação")?;
        inner.last_error = None;
        Ok(build_status(&inner))
    }

    pub fn regenerate_token(&self, session_hours: Option<u32>) -> Result<RemoteStatus> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.enabled {
            bail!("Ative o acesso remoto antes de gerar um QR Code.");
        }
        if let Some(hours) = session_hours {
            if hours > MAX_SESSION_HOURS { bail!("A duração deve ser de 1 a 8760 horas, ou 0 para nunca expirar."); }
            let previous = inner.cfg.session_duration_hours;
            inner.cfg.session_duration_hours = hours;
            if let Err(error) = save_config(&inner.cfg_path, &inner.cfg) {
                inner.cfg.session_duration_hours = previous;
                return Err(error);
            }
        }
        inner.pairing = Some((generate_secure_token(), now_seconds() + PAIR_TTL));
        Ok(build_status(&inner))
    }

    pub fn revoke_session(&self, id: &str) -> Result<RemoteStatus> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        revoke_session_locked(&mut inner, id)?;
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
            let Some(bin) = crate::mcp_client::resolve_binary_in_enriched_path("cloudflared")
            else {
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
    let pairing = inner
        .pairing
        .as_ref()
        .filter(|(_, expires)| *expires > now_seconds());
    let suffix = pairing.map(|(token, _)| format!("/pair#token={token}"));
    let lan_url = lan_ip
        .as_ref()
        .zip(suffix.as_ref())
        .map(|(ip, suffix)| format!("http://{ip}:{port}{suffix}"));
    let tailscale_url = tailscale_ip
        .as_ref()
        .zip(suffix.as_ref())
        .map(|(ip, suffix)| format!("http://{ip}:{port}{suffix}"));
    let public_url = inner
        .cfg
        .public_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string());
    let fixed_url = public_url
        .as_ref()
        .zip(suffix.as_ref())
        .map(|(base, suffix)| format!("{base}{suffix}"));
    let tunnel_url = inner.tunnel_url.clone();
    let tunnel_pair_url = tunnel_url
        .as_ref()
        .zip(suffix.as_ref())
        .map(|(base, suffix)| format!("{}{suffix}", base.trim_end_matches('/')))
        .or(fixed_url);
    let active_pair_url = tunnel_pair_url
        .or_else(|| lan_url.clone())
        .or_else(|| tailscale_url.clone());
    let qr_svg = if inner.enabled {
        active_pair_url.as_deref().map(generate_qr_svg)
    } else {
        None
    };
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
        cloudflared_available: crate::mcp_client::resolve_binary_in_enriched_path("cloudflared")
            .is_some(),
        sessions: inner
            .cfg
            .sessions
            .iter()
            .filter(|s| session_alive(s.expires_at, now_seconds()))
            .map(|s| DeviceInfo {
                id: s.id.clone(),
                label: s.label.clone(),
                created_at: s.created_at,
                expires_at: s.expires_at,
            })
            .collect(),
        pairing_expires_at: pairing.map(|(_, expires)| *expires),
        session_duration_hours: inner.cfg.session_duration_hours,
        qr_svg,
        active_pair_url,
        last_error: inner.last_error.clone(),
    }
}

fn load_or_init_config(path: &Path) -> RemoteConfigFile {
    if let Ok(raw) = std::fs::read_to_string(path) {
        if let Ok(mut cfg) = serde_json::from_str::<RemoteConfigFile>(&raw) {
            if cfg.port >= 1024 {
                cfg.token.clear();
                if cfg.session_duration_hours > MAX_SESSION_HOURS { cfg.session_duration_hours = default_session_hours(); }
                cfg.sessions.retain(|s| session_alive(s.expires_at, now_seconds()));
                let _ = save_config(path, &cfg);
                return cfg;
            }
        }
    }
    let cfg = RemoteConfigFile {
        token: String::new(),
        sessions: Vec::new(),
        port: DEFAULT_REMOTE_PORT,
        auto_enable: false,
        public_url: None,
        session_duration_hours: default_session_hours(),
    };
    let _ = save_config(path, &cfg);
    cfg
}

fn save_config(path: &Path, cfg: &RemoteConfigFile) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("{}.tmp", generate_secure_token()));
    let data = serde_json::to_vec_pretty(cfg)?;
    {
        use std::io::Write;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(&data)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn generate_secure_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).expect("OS random source unavailable");
    hex::encode(bytes)
}

fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn token_hash(token: &str) -> String {
    hex::encode(Sha256::digest(token.as_bytes()))
}

fn revoke_session_locked(inner: &mut RemoteStateInner, id: &str) -> Result<()> {
    let old = inner.cfg.sessions.clone();
    inner
        .cfg
        .sessions
        .retain(|s| s.id != id && session_alive(s.expires_at, now_seconds()));
    if let Err(error) = save_config(&inner.cfg_path, &inner.cfg) {
        inner.cfg.sessions = old;
        return Err(error);
    }
    Ok(())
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

#[derive(Clone)]
pub(crate) struct RemoteSessionGuard {
    shared: Arc<Mutex<RemoteStateInner>>,
    hash: String,
}

impl RemoteSessionGuard {
    pub(crate) fn valid(&self) -> bool {
        let g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        g.enabled
            && g.cfg.sessions.iter().any(|s| {
                session_alive(s.expires_at, now_seconds()) && constant_time_eq(&s.token_hash, &self.hash)
            })
    }
}

fn authority_url(host: &str, scheme: &str) -> Option<reqwest::Url> {
    if host.is_empty() || host.contains(['/', '\\', '@', '?', '#', ' ', '\t']) {
        return None;
    }
    reqwest::Url::parse(&format!("{scheme}://{host}")).ok()
}

fn same_authority(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.host_str() == b.host_str() && a.port_or_known_default() == b.port_or_known_default()
}

pub(crate) fn browser_origin_allowed(
    headers: &axum::http::HeaderMap,
    allowed_host: impl Fn(&str) -> bool,
) -> bool {
    let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(target) = authority_url(host, "http") else {
        return false;
    };
    if !target.host_str().is_some_and(allowed_host) {
        return false;
    }
    if headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "cross-site" || v == "same-site")
    {
        return false;
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let Some(origin) = origin
            .to_str()
            .ok()
            .and_then(|v| reqwest::Url::parse(v).ok())
        else {
            return false;
        };
        if !matches!(origin.scheme(), "http" | "https")
            || !origin.username().is_empty()
            || origin.password().is_some()
            || origin.path() != "/"
            || origin.query().is_some()
            || origin.fragment().is_some()
        {
            return false;
        }
        let Some(target) = authority_url(host, origin.scheme()) else {
            return false;
        };
        if !same_authority(&origin, &target) {
            return false;
        }
    }
    true
}

// Opening a pairing link from a chat is a cross-site top-level navigation.
// Only the public, read-only pairing page may be opened this way. The host and
// any Origin header remain subject to the normal checks.
fn pairing_navigation_allowed(
    headers: &axum::http::HeaderMap,
    allowed_host: impl Fn(&str) -> bool,
) -> bool {
    let is_document = headers
        .get("sec-fetch-mode")
        .and_then(|v| v.to_str().ok()) == Some("navigate")
        && headers
            .get("sec-fetch-dest")
            .and_then(|v| v.to_str().ok()) == Some("document");
    if !is_document {
        return false;
    }
    let mut navigation_headers = headers.clone();
    navigation_headers.remove("sec-fetch-site");
    browser_origin_allowed(&navigation_headers, allowed_host)
}

fn remote_host_allowed(host: &str, inner: &RemoteStateInner) -> bool {
    let host = host.trim_matches(['[', ']']);
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(ip) => {
                ip.is_private()
                    || ip.is_loopback()
                    || ip.is_link_local()
                    || (ip.octets()[0] == 100 && (64..=127).contains(&ip.octets()[1]))
            }
            std::net::IpAddr::V6(ip) => {
                ip.is_loopback() || ip.is_unique_local() || ip.is_unicast_link_local()
            }
        };
    }
    [inner.cfg.public_url.as_deref(), inner.tunnel_url.as_deref()]
        .into_iter()
        .flatten()
        .filter_map(|url| reqwest::Url::parse(url).ok())
        .any(|url| url.host_str().is_some_and(|h| h.eq_ignore_ascii_case(host)))
}

fn remote_error(status: StatusCode, message: &str) -> Response<Body> {
    (status, axum::Json(json!({"error": message}))).into_response()
}

fn session_cookie(headers: &axum::http::HeaderMap) -> Option<String> {
    headers
        .get(header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .and_then(|h| extract_cookie(h, COOKIE_NAME))
        .map(str::to_owned)
}

fn cookie_value(token: &str, secure: bool, max_age: u64) -> String {
    format!(
        "{COOKIE_NAME}={token}; HttpOnly; Path=/; SameSite=Strict; Max-Age={max_age}{}",
        if secure { "; Secure" } else { "" }
    )
}

fn remote_response_headers(mut response: Response<Body>) -> Response<Body> {
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    headers.insert("referrer-policy", "no-referrer".parse().unwrap());
    headers.insert("x-content-type-options", "nosniff".parse().unwrap());
    headers.insert(
        "permissions-policy",
        "microphone=(self), geolocation=(self)".parse().unwrap(),
    );
    response
}

async fn remote_auth_middleware(
    axum::extract::State(shared): axum::extract::State<Arc<Mutex<RemoteStateInner>>>,
    mut req: Request<Body>,
    next: Next,
) -> Response<Body> {
    let host_ok = {
        let g = shared.lock().unwrap_or_else(|e| e.into_inner());
        g.enabled
            && (browser_origin_allowed(req.headers(), |host| remote_host_allowed(host, &g))
                || (req.method() == Method::GET
                    && req.uri().path() == "/pair"
                    && pairing_navigation_allowed(req.headers(), |host| remote_host_allowed(host, &g))))
    };
    if !host_ok {
        return remote_error(StatusCode::FORBIDDEN, "Origem não autorizada.");
    }
    let path = req.uri().path().to_owned();
    if path == "/pair" {
        if req.method() == Method::GET {
            return remote_response_headers(pair_login_page(None));
        }
        if req.method() != Method::POST {
            return remote_error(StatusCode::METHOD_NOT_ALLOWED, "Método inválido.");
        }
        let secure = req
            .headers()
            .get(header::ORIGIN)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("https://"));
        let needs_tls = req
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .and_then(|h| authority_url(h, "http"))
            .and_then(|u| u.host_str().map(str::to_owned))
            .is_some_and(|h| {
                !h.eq_ignore_ascii_case("localhost")
                    && h.trim_matches(['[', ']'])
                        .parse::<std::net::IpAddr>()
                        .is_err()
            });
        if needs_tls && !secure {
            return remote_error(
                StatusCode::FORBIDDEN,
                "Use HTTPS para parear pela internet.",
            );
        }
        let body = match axum::body::to_bytes(req.into_body(), 1024).await {
            Ok(body) => body,
            Err(_) => return remote_error(StatusCode::BAD_REQUEST, "Pedido inválido."),
        };
        #[derive(Deserialize)]
        struct PairRequest {
            token: String,
        }
        let supplied = serde_json::from_slice::<PairRequest>(&body)
            .ok()
            .map(|p| p.token)
            .unwrap_or_default();
        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
        while g
            .pair_attempts
            .front()
            .is_some_and(|t| t.elapsed() >= Duration::from_secs(60))
        {
            g.pair_attempts.pop_front();
        }
        if g.pair_attempts.len() >= 10 {
            return remote_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Muitas tentativas. Tente novamente em um minuto.",
            );
        }
        let valid = g.pairing.as_ref().is_some_and(|(token, expiry)| {
            *expiry > now_seconds() && constant_time_eq(token, &supplied)
        });
        if !valid {
            g.pair_attempts.push_back(Instant::now());
            return remote_error(
                StatusCode::UNAUTHORIZED,
                "QR Code inválido ou expirado. Gere outro no computador.",
            );
        }
        let token = generate_secure_token();
        let hash = token_hash(&token);
        let created_at = now_seconds();
        let id = hash[..16].to_owned();
        let old = g.cfg.sessions.clone();
        g.cfg.sessions.retain(|s| session_alive(s.expires_at, created_at));
        if g.cfg.sessions.len() >= 64 {
            g.cfg.sessions = old;
            return remote_error(StatusCode::CONFLICT, "Limite de dispositivos atingido.");
        }
        let label = format!("Dispositivo {}", &id[..6]);
        let hours = g.cfg.session_duration_hours;
        let lifetime = u64::from(hours) * 3600;
        g.cfg.sessions.push(DeviceSession {
            id,
            token_hash: hash,
            label,
            created_at,
            expires_at: if hours == 0 { 0 } else { created_at + lifetime },
        });
        if save_config(&g.cfg_path, &g.cfg).is_err() {
            g.cfg.sessions = old;
            return remote_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Não foi possível salvar a sessão.",
            );
        }
        g.pairing = None;
        g.pair_attempts.clear();
        let mut response = axum::Json(json!({"ok": true})).into_response();
        response.headers_mut().insert(
            header::SET_COOKIE,
            cookie_value(&token, secure, if hours == 0 { RENEWABLE_COOKIE_TTL } else { lifetime }).parse().unwrap(),
        );
        return remote_response_headers(response);
    }
    if matches!(
        path.as_str(),
        "/icon.svg"
            | "/icon-192.png"
            | "/icon-512.png"
            | "/apple-touch-icon.png"
            | "/manifest.json"
            | "/sw.js"
    ) {
        return next.run(req).await;
    }
    let hash = session_cookie(req.headers()).map(|token| token_hash(&token));
    let Some(hash) = hash else {
        return if req.method() == Method::GET && path == "/" {
            remote_response_headers(pair_login_page(None))
        } else {
            remote_error(StatusCode::UNAUTHORIZED, "Pareamento necessário.")
        };
    };
    let guard = RemoteSessionGuard {
        shared: Arc::clone(&shared),
        hash,
    };
    if !guard.valid() {
        return if req.method() == Method::GET && path == "/" {
            remote_response_headers(pair_login_page(None))
        } else {
            remote_error(StatusCode::UNAUTHORIZED, "Sessão revogada ou expirada.")
        };
    }
    if path == "/api/studio/remote/status" && req.method() == Method::GET {
        let mut response = axum::Json(json!({"remote_client": true})).into_response();
        let non_expiring = {
            let g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.cfg.sessions.iter().any(|s| s.expires_at == 0 && constant_time_eq(&s.token_hash, &guard.hash))
        };
        if non_expiring {
            // Public hostnames require HTTPS for pairing. Renew the browser cookie
            // without extending any finite server-side session.
            let secure = req.headers().get(header::HOST).and_then(|v| v.to_str().ok())
                .and_then(|h| authority_url(h, "http")).and_then(|u| u.host_str().map(str::to_owned))
                .is_some_and(|h| !h.eq_ignore_ascii_case("localhost") && h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_err());
            if let Some(token) = session_cookie(req.headers()) {
                response.headers_mut().insert(header::SET_COOKIE, cookie_value(&token, secure, RENEWABLE_COOKIE_TTL).parse().unwrap());
            }
        }
        return remote_response_headers(response);
    }
    if path == "/api/studio/remote/session/logout" && req.method() == Method::POST {
        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
        let id = g
            .cfg
            .sessions
            .iter()
            .find(|s| constant_time_eq(&s.token_hash, &guard.hash))
            .map(|s| s.id.clone());
        if let Some(id) = id {
            if revoke_session_locked(&mut g, &id).is_err() {
                return remote_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Falha ao revogar sessão.",
                );
            }
        }
        let mut response = axum::Json(json!({"ok": true})).into_response();
        response.headers_mut().insert(
            header::SET_COOKIE,
            cookie_value("", false, 0).parse().unwrap(),
        );
        return remote_response_headers(response);
    }
    if path == "/api/studio/location/system" {
        return remote_error(StatusCode::FORBIDDEN, "Localização do computador disponível apenas localmente.");
    }
    if path == "/api/studio/remote" || path.starts_with("/api/studio/remote/") {
        return remote_error(
            StatusCode::FORBIDDEN,
            "Gerencie dispositivos no computador.",
        );
    }
    req.extensions_mut().insert(guard.clone());
    let response = next.run(req).await;
    // Stop long-lived event streams when the device is revoked.
    if response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.starts_with("text/event-stream") || v.starts_with("application/x-ndjson")
        })
    {
        use futures_util::StreamExt;
        let (parts, body) = response.into_parts();
        let stream = futures_util::stream::unfold(
            (body.into_data_stream(), guard),
            |(mut body, guard)| async move {
                loop {
                    if !guard.valid() {
                        return None;
                    }
                    tokio::select! {
                        item = body.next() => return item.map(|item| (item, (body, guard))),
                        _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                    }
                }
            },
        );
        return remote_response_headers(Response::from_parts(parts, Body::from_stream(stream)));
    }
    remote_response_headers(response)
}

fn pair_login_page(_: Option<&str>) -> Response<Body> {
    let html = r##"<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer"><title>TensX Studio · Pareamento</title>
<style>body{background:#101114;color:#f5f5f7;font:16px system-ui;display:grid;place-items:center;min-height:95vh;margin:0}form{width:min(85vw,380px);background:#191b20;padding:24px;border-radius:16px}input,button{box-sizing:border-box;width:100%;padding:12px;margin-top:10px;border-radius:8px}button{background:#fecd20;border:0;font-weight:700;cursor:pointer}#error{color:#ff9999}</style>
</head><body><form id="pair"><h2>TensX Studio</h2><p>Use o código temporário exibido no computador.</p>
<label for="token">Código de pareamento</label><input id="token" type="password" autocomplete="off" required>
<button id="submit" type="submit">Conectar</button><p id="error" role="alert"></p></form>
<script>
const form = document.getElementById('pair'), input = document.getElementById('token');
async function connect() {
  const button = document.getElementById('submit'), error = document.getElementById('error');
  button.disabled = true; error.textContent = '';
  try {
    const res = await fetch('/pair', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({token:input.value.trim()})});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Falha no pareamento.');
    location.replace('/');
  } catch (e) { error.textContent = e.message; button.disabled = false; }
}
form.addEventListener('submit', e => { e.preventDefault(); connect(); });
const token = new URLSearchParams(location.hash.slice(1)).get('token');
if (location.hash) history.replaceState(null, '', location.pathname);
async function resumeOrPair() {
  try {
    const existing = await fetch('/api/studio/remote/status', {cache:'no-store', credentials:'same-origin'});
    if (existing.ok) { location.replace('/'); return; }
  } catch {}
  if (token) { input.value = token; connect(); }
}
resumeOrPair();
</script></body></html>"##;
    Response::builder().status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-store")
        .header("referrer-policy", "no-referrer")
        .header("content-security-policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
        .body(Body::from(html)).unwrap()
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
    QrVerSpec {
        ver: 1,
        total_cw: 26,
        ec_cw: 7,
        blocks: 1,
        align: &[],
    },
    QrVerSpec {
        ver: 2,
        total_cw: 44,
        ec_cw: 10,
        blocks: 1,
        align: &[6, 18],
    },
    QrVerSpec {
        ver: 3,
        total_cw: 70,
        ec_cw: 15,
        blocks: 1,
        align: &[6, 22],
    },
    QrVerSpec {
        ver: 4,
        total_cw: 100,
        ec_cw: 20,
        blocks: 1,
        align: &[6, 26],
    },
    QrVerSpec {
        ver: 5,
        total_cw: 134,
        ec_cw: 26,
        blocks: 1,
        align: &[6, 30],
    },
    QrVerSpec {
        ver: 6,
        total_cw: 172,
        ec_cw: 18,
        blocks: 2,
        align: &[6, 34],
    },
    QrVerSpec {
        ver: 7,
        total_cw: 196,
        ec_cw: 20,
        blocks: 2,
        align: &[6, 22, 38],
    },
    QrVerSpec {
        ver: 8,
        total_cw: 242,
        ec_cw: 24,
        blocks: 2,
        align: &[6, 24, 42],
    },
    QrVerSpec {
        ver: 9,
        total_cw: 292,
        ec_cw: 30,
        blocks: 2,
        align: &[6, 26, 46],
    },
    QrVerSpec {
        ver: 10,
        total_cw: 346,
        ec_cw: 18,
        blocks: 4,
        align: &[6, 28, 50],
    },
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

    let set_fn =
        |m: &mut Vec<Vec<bool>>, f: &mut Vec<Vec<bool>>, r: usize, c: usize, dark: bool| {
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

    #[tokio::test]
    async fn configured_session_lifetimes_persist_and_can_be_revoked() {
        let path = std::env::temp_dir()
            .join(format!("tensx-remote-test-{}.json", generate_secure_token()));
        let cfg = load_or_init_config(&path);
        assert_eq!(cfg.session_duration_hours, 24);
        let shared = Arc::new(Mutex::new(RemoteStateInner {
            cfg_path: path.clone(),
            cfg,
            enabled: true,
            shutdown_tx: None,
            tunnel_child: None,
            tunnel_url: None,
            last_error: None,
            pairing: None,
            pair_attempts: VecDeque::new(),
        }));
        let manager = RemoteAccessManager { inner: Arc::clone(&shared) };
        let app = Router::new().layer(middleware::from_fn_with_state(
            Arc::clone(&shared), remote_auth_middleware,
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();

        assert!(manager.regenerate_token(Some(MAX_SESSION_HOURS + 1)).is_err());
        assert_eq!(manager.status().session_duration_hours, 24);
        for hours in [24, 0] {
            let status = manager.regenerate_token(Some(hours)).unwrap();
            assert_eq!(status.session_duration_hours, hours);
            assert_eq!(load_or_init_config(&path).session_duration_hours, hours);
            let token = shared.lock().unwrap().pairing.as_ref().unwrap().0.clone();
            let response = client.post(format!("{base}/pair"))
                .header("Origin", &base).json(&json!({"token":token})).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let cookie = response.headers().get(header::SET_COOKIE).unwrap()
                .to_str().unwrap().to_owned();
            assert!(cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict"));
            let cookie = cookie.split(';').next().unwrap().to_owned();
            let device = shared.lock().unwrap().cfg.sessions.last().unwrap().clone();
            if hours == 0 {
                assert_eq!(device.expires_at, 0);
            } else {
                assert_eq!(device.expires_at - device.created_at, u64::from(hours) * 3600);
            }
            assert!(load_or_init_config(&path).sessions.iter().any(|s| s.id == device.id));
            let response = client.get(format!("{base}/api/studio/remote/status"))
                .header("Cookie", &cookie).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers().contains_key(header::SET_COOKIE), hours == 0);
            // A pairing token cannot create another session.
            assert_eq!(client.post(format!("{base}/pair")).header("Origin", &base)
                .json(&json!({"token":token})).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
            manager.revoke_session(&device.id).unwrap();
            assert_eq!(client.get(format!("{base}/api/studio/remote/status"))
                .header("Cookie", &cookie).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
        }
        assert!(!session_alive(10, 10));
        assert!(session_alive(0, u64::MAX));
        task.abort();
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn sensor_permissions_policy_is_same_origin_only() {
        let response = remote_response_headers(Response::new(Body::empty()));
        assert_eq!(
            response.headers().get("permissions-policy").unwrap(),
            "microphone=(self), geolocation=(self)"
        );
    }

    #[test]
    fn test_qr_svg_generation_valid_structure() {
        let svg = generate_qr_svg(
            "http://192.168.1.50:11435/pair?token=0123456789abcdef0123456789abcdef",
        );
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("viewBox=\"0 0 "));
        assert!(svg.contains("<path d=\"M"));
        assert!(svg.ends_with("</svg>"));
    }

    #[test]
    fn test_token_and_cookie_helpers() {
        let t1 = generate_secure_token();
        let t2 = generate_secure_token();
        assert_eq!(t1.len(), 64);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(constant_time_eq(&t1, &t1));
        assert!(!constant_time_eq(&t1, "00000000000000000000000000000000"));
        let _ = t2;
        let hdr = format!("foo=bar; {}={}; baz=1", COOKIE_NAME, t1);
        assert_eq!(extract_cookie(&hdr, COOKIE_NAME), Some(t1.as_str()));
    }
    #[test]
    fn browser_origins_and_hosts_are_restricted() {
        let allowed = |host: &str| host == "localhost";
        let mut h = axum::http::HeaderMap::new();
        h.insert(header::HOST, "localhost:11434".parse().unwrap());
        assert!(browser_origin_allowed(&h, allowed));
        h.insert(header::ORIGIN, "http://localhost:11434".parse().unwrap());
        assert!(browser_origin_allowed(&h, allowed));
        h.insert(header::ORIGIN, "http://localhost:9999".parse().unwrap());
        assert!(!browser_origin_allowed(&h, allowed));
        h.insert(header::ORIGIN, "null".parse().unwrap());
        assert!(!browser_origin_allowed(&h, allowed));
        h.remove(header::ORIGIN);
        h.insert("sec-fetch-site", "cross-site".parse().unwrap());
        assert!(!browser_origin_allowed(&h, allowed));
        h.remove("sec-fetch-site");
        h.insert(header::HOST, "attacker.example:11434".parse().unwrap());
        assert!(!browser_origin_allowed(&h, allowed));
    }

    #[test]
    fn pairing_allows_only_trusted_host_document_navigation() {
        let allowed = |host: &str| host == "tensx.example";
        let mut h = axum::http::HeaderMap::new();
        h.insert(header::HOST, "tensx.example".parse().unwrap());
        h.insert("sec-fetch-site", "cross-site".parse().unwrap());
        h.insert("sec-fetch-mode", "navigate".parse().unwrap());
        h.insert("sec-fetch-dest", "document".parse().unwrap());
        assert!(!browser_origin_allowed(&h, allowed));
        assert!(pairing_navigation_allowed(&h, allowed));
        h.insert("sec-fetch-dest", "iframe".parse().unwrap());
        assert!(!pairing_navigation_allowed(&h, allowed));
        h.insert("sec-fetch-dest", "document".parse().unwrap());
        h.insert(header::ORIGIN, "https://evil.example".parse().unwrap());
        assert!(!pairing_navigation_allowed(&h, allowed));
        h.remove(header::ORIGIN);
        h.insert(header::HOST, "evil.example".parse().unwrap());
        assert!(!pairing_navigation_allowed(&h, allowed));
    }

    #[tokio::test]
    async fn pairing_is_single_use_and_devices_can_be_revoked() {
        use axum::routing::get;
        let path =
            std::env::temp_dir().join(format!("tensx-remote-test-{}.json", generate_secure_token()));
        let cfg = load_or_init_config(&path);
        let pair = generate_secure_token();
        let shared = Arc::new(Mutex::new(RemoteStateInner {
            cfg_path: path.clone(),
            cfg,
            enabled: true,
            shutdown_tx: None,
            tunnel_child: None,
            tunnel_url: None,
            last_error: None,
            pairing: Some((pair.clone(), now_seconds() + PAIR_TTL)),
            pair_attempts: VecDeque::new(),
        }));
        let app = Router::new()
            .route("/", get(|| async { "studio" }))
            .route("/pair", get(|| async { "pair" }))
            .route("/private", get(|| async { "private" }))
            .layer(middleware::from_fn_with_state(
                Arc::clone(&shared),
                remote_auth_middleware,
            ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let base = format!("http://{addr}");
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        assert_eq!(
            client.get(format!("{base}/pair"))
                .header("Sec-Fetch-Site", "cross-site")
                .header("Sec-Fetch-Mode", "navigate")
                .header("Sec-Fetch-Dest", "document")
                .send().await.unwrap().status(),
            200
        );
        assert_eq!(
            client.get(format!("{base}/private"))
                .header("Sec-Fetch-Site", "cross-site")
                .header("Sec-Fetch-Mode", "navigate")
                .header("Sec-Fetch-Dest", "document")
                .send().await.unwrap().status(),
            403
        );
        assert_eq!(
            client
                .get(format!("{base}/private"))
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
        assert_eq!(
            client
                .post(format!("{base}/pair"))
                .header("Origin", "https://evil.example")
                .json(&json!({"token": pair}))
                .send()
                .await
                .unwrap()
                .status(),
            403
        );
        let response = client
            .post(format!("{base}/pair"))
            .header("Origin", &base)
            .json(&json!({"token": pair}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let cookie = response
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert!(cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict"));
        let cookie = cookie.split(';').next().unwrap().to_owned();
        assert_eq!(
            client
                .get(format!("{base}/private"))
                .header("Cookie", &cookie)
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
        assert_eq!(
            client
                .post(format!("{base}/pair"))
                .json(&json!({"token": pair}))
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
        assert_eq!(
            client
                .get(format!("{base}/api/studio/remote/status"))
                .header("Cookie", &cookie)
                .send()
                .await
                .unwrap()
                .json::<serde_json::Value>()
                .await
                .unwrap(),
            json!({"remote_client": true})
        );
        assert_eq!(
            client
                .post(format!("{base}/api/studio/remote/regenerate"))
                .header("Cookie", &cookie)
                .send()
                .await
                .unwrap()
                .status(),
            403
        );
        let id = shared.lock().unwrap().cfg.sessions[0].id.clone();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains(cookie.split_once('=').unwrap().1));
        revoke_session_locked(&mut shared.lock().unwrap(), &id).unwrap();
        assert_eq!(
            client
                .get(format!("{base}/private"))
                .header("Cookie", &cookie)
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
        let pair2 = generate_secure_token();
        {
            let mut g = shared.lock().unwrap();
            g.cfg.public_url = Some("https://studio.example".into());
            g.pairing = Some((pair2.clone(), now_seconds() + PAIR_TTL));
        }
        let response = client
            .post(format!("{base}/pair"))
            .header("Host", "studio.example")
            .header("Origin", "https://studio.example")
            .json(&json!({"token": pair2}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let secure_cookie = response
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert!(secure_cookie.contains("; Secure"));
        let secure_cookie = secure_cookie.split(';').next().unwrap();
        assert_eq!(
            client
                .post(format!("{base}/api/studio/remote/session/logout"))
                .header("Cookie", secure_cookie)
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
        assert_eq!(
            client
                .get(format!("{base}/private"))
                .header("Cookie", secure_cookie)
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
        task.abort();
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn expired_pairing_and_attempt_limit() {
        let path =
            std::env::temp_dir().join(format!("tensx-remote-test-{}.json", generate_secure_token()));
        let shared = Arc::new(Mutex::new(RemoteStateInner {
            cfg_path: path.clone(),
            cfg: load_or_init_config(&path),
            enabled: true,
            shutdown_tx: None,
            tunnel_child: None,
            tunnel_url: None,
            last_error: None,
            pairing: Some(("expired".into(), now_seconds().saturating_sub(1))),
            pair_attempts: VecDeque::new(),
        }));
        let app = Router::new().layer(middleware::from_fn_with_state(
            shared,
            remote_auth_middleware,
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::new();
        for _ in 0..10 {
            assert_eq!(
                client
                    .post(format!("http://{addr}/pair"))
                    .json(&json!({"token": "expired"}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                401
            );
        }
        assert_eq!(
            client
                .post(format!("http://{addr}/pair"))
                .json(&json!({"token": "expired"}))
                .send()
                .await
                .unwrap()
                .status(),
            429
        );
        task.abort();
        let _ = std::fs::remove_file(path);
    }
}

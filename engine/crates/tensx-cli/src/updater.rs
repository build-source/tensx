//! Verificador de atualizações via GitHub Releases e auto-updater seguro com validação SHA-256.
//! Funciona nativamente em Linux (`.tar.gz` + restart systemd/re-exec) e Windows (`.zip` + swap `.exe`).

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const GITHUB_REPO: &str = "build-source/tensx";
const CACHE_TTL_SECS: u64 = 300;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateCheckInfo {
    pub current_version: String,
    pub latest_version: String,
    pub latest_tag: String,
    pub update_available: bool,
    pub release_url: String,
    pub release_notes: String,
    pub published_at: String,
    pub platform: String,
    pub asset_name: String,
    pub asset_url: Option<String>,
    pub sha256_url: Option<String>,
    pub deb_url: Option<String>,
    pub win_setup_url: Option<String>,
    pub can_self_update: bool,
    pub install_kind: String, // "user-binary" | "system-deb"
    pub exe_path: String,
    pub check_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateJobStatus {
    pub state: String, // "idle" | "downloading" | "verifying" | "installing" | "restarting" | "done" | "error"
    pub target_version: String,
    pub bytes_downloaded: u64,
    pub bytes_total: u64,
    pub message: String,
    pub error: Option<String>,
}

impl Default for UpdateJobStatus {
    fn default() -> Self {
        Self {
            state: "idle".to_string(),
            target_version: String::new(),
            bytes_downloaded: 0,
            bytes_total: 0,
            message: String::new(),
            error: None,
        }
    }
}

#[derive(Default)]
pub struct UpdateManager {
    cache: Mutex<Option<(Instant, UpdateCheckInfo)>>,
    pub job: Mutex<UpdateJobStatus>,
}

impl UpdateManager {
    pub fn job_status(&self) -> UpdateJobStatus {
        self.job.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn set_job<F: FnOnce(&mut UpdateJobStatus)>(&self, f: F) {
        let mut st = self.job.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut st);
    }

    pub fn is_busy(&self) -> bool {
        let st = self.job.lock().unwrap_or_else(|e| e.into_inner());
        matches!(
            st.state.as_str(),
            "downloading" | "verifying" | "installing" | "restarting"
        )
    }

    pub async fn check(&self, force: bool) -> UpdateCheckInfo {
        if !force {
            let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((at, info)) = guard.as_ref() {
                if at.elapsed() < Duration::from_secs(CACHE_TTL_SECS) && info.check_error.is_none() {
                    return info.clone();
                }
            }
        }
        let info = fetch_latest_release().await;
        if info.check_error.is_none() {
            let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some((Instant::now(), info.clone()));
        }
        info
    }
}

pub fn parse_semver(raw: &str) -> (u64, u64, u64) {
    let clean = raw.trim().trim_start_matches('v').split(['-', '+']).next().unwrap_or("");
    let mut parts = clean.split('.');
    let major = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let minor = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let patch = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    (major, minor, patch)
}

pub fn is_newer_version(current: &str, latest: &str) -> bool {
    use std::cmp::Ordering;
    let base = parse_semver(latest).cmp(&parse_semver(current));
    if base != Ordering::Equal { return base == Ordering::Greater; }
    let pre = |s: &str| s.trim().trim_start_matches('v').split('+').next().unwrap_or("")
        .split_once('-').map(|(_, p)| p.to_owned());
    match (pre(latest), pre(current)) {
        (None, Some(_)) => true,
        (Some(_), None) | (None, None) => false,
        (Some(a), Some(b)) => {
            let mut a = a.split('.');
            let mut b = b.split('.');
            loop {
                let order = match (a.next(), b.next()) {
                    (None, None) => return false,
                    (Some(_), None) => return true,
                    (None, Some(_)) => return false,
                    (Some(x), Some(y)) => match (x.parse::<u64>(), y.parse::<u64>()) {
                        (Ok(x), Ok(y)) => x.cmp(&y),
                        (Ok(_), Err(_)) => Ordering::Less,
                        (Err(_), Ok(_)) => Ordering::Greater,
                        (Err(_), Err(_)) => x.cmp(y),
                    },
                };
                if order != Ordering::Equal { return order == Ordering::Greater; }
            }
        }
    }
}

fn detect_install_writability() -> (PathBuf, bool, String) {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("tensx"));
    let parent = exe.parent().unwrap_or_else(|| Path::new("."));
    if parent.join(".managed").is_file() || parent.parent().is_some_and(|p| p.join(".tensx-managed").is_file()) {
        return (exe, false, "profile-installer".to_string());
    }
    let probe = parent.join(format!(".tensx-write-probe-{}", std::process::id()));
    let writable = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    };

    #[cfg(not(windows))]
    let kind = if !writable && exe.starts_with("/usr/") {
        "system-deb".to_string()
    } else {
        "user-binary".to_string()
    };
    #[cfg(windows)]
    let kind = "user-binary".to_string();

    (exe, writable, kind)
}

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    html_url: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    published_at: String,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
}

async fn fetch_latest_release() -> UpdateCheckInfo {
    let (exe_path, can_self_update, install_kind) = detect_install_writability();
    #[cfg(windows)]
    let (platform, want_asset, want_sha) = (
        "windows-x86_64",
        "tensx-windows-x86_64.zip",
        "tensx-windows-x86_64.sha256",
    );
    #[cfg(not(windows))]
    let (platform, want_asset, want_sha) = (
        "linux-x86_64",
        "tensx-linux-x86_64.tar.gz",
        "tensx-linux-x86_64.sha256",
    );

    let fallback = |err: String| UpdateCheckInfo {
        current_version: CURRENT_VERSION.to_string(),
        latest_version: CURRENT_VERSION.to_string(),
        latest_tag: format!("v{}", CURRENT_VERSION),
        update_available: false,
        release_url: format!("https://github.com/{}/releases", GITHUB_REPO),
        release_notes: String::new(),
        published_at: String::new(),
        platform: platform.to_string(),
        asset_name: want_asset.to_string(),
        asset_url: None,
        sha256_url: None,
        deb_url: None,
        win_setup_url: None,
        can_self_update,
        install_kind: install_kind.clone(),
        exe_path: exe_path.display().to_string(),
        check_error: Some(err),
    };

    let client = match reqwest::Client::builder()
        .user_agent(format!("tensx-studio/{}", CURRENT_VERSION))
        .timeout(Duration::from_secs(6))
        .build()
    {
        Ok(c) => c,
        Err(e) => return fallback(e.to_string()),
    };

    let url = format!("https://api.github.com/repos/{}/releases/latest", GITHUB_REPO);
    let resp = match client.get(&url).send().await {
        Ok(r) => r,
        Err(e) => return fallback(format!("Falha ao consultar GitHub: {}", e)),
    };
    if !resp.status().is_success() {
        return fallback(format!("GitHub retornou HTTP {}", resp.status()));
    }
    let rel: GhRelease = match resp.json().await {
        Ok(r) => r,
        Err(e) => return fallback(format!("Resposta inválida do GitHub: {}", e)),
    };

    let latest_ver = rel.tag_name.trim_start_matches('v').to_string();
    let asset_url = rel
        .assets
        .iter()
        .find(|a| a.name == want_asset)
        .map(|a| a.browser_download_url.clone());
    let sha256_url = rel
        .assets
        .iter()
        .find(|a| a.name == want_sha)
        .map(|a| a.browser_download_url.clone());
    let deb_url = rel
        .assets
        .iter()
        .find(|a| a.name.ends_with("_amd64.deb"))
        .map(|a| a.browser_download_url.clone());
    let win_setup_url = rel
        .assets
        .iter()
        .find(|a| a.name.starts_with("tensx-setup-") && a.name.ends_with(".exe"))
        .map(|a| a.browser_download_url.clone());

    let update_available = is_newer_version(CURRENT_VERSION, &latest_ver);

    UpdateCheckInfo {
        current_version: CURRENT_VERSION.to_string(),
        latest_version: latest_ver,
        latest_tag: rel.tag_name,
        update_available,
        release_url: rel.html_url,
        release_notes: rel.body,
        published_at: rel.published_at,
        platform: platform.to_string(),
        asset_name: want_asset.to_string(),
        asset_url,
        sha256_url,
        deb_url,
        win_setup_url,
        can_self_update,
        install_kind,
        exe_path: exe_path.display().to_string(),
        check_error: None,
    }
}

/// Baixa, verifica SHA-256, substitui o binário `tensx` atomicamente e agenda o reinício gracioso.
pub async fn perform_self_update(mgr: Arc<UpdateManager>, info: UpdateCheckInfo) -> Result<()> {
    if !info.can_self_update {
        bail!("Atualize a instalação gerenciada pelo instalador correspondente: {}", info.exe_path);
    }
    let asset_url = info
        .asset_url
        .clone()
        .ok_or_else(|| anyhow!("Asset {} não encontrado na Release {}", info.asset_name, info.latest_tag))?;

    mgr.set_job(|st| {
        st.state = "downloading".to_string();
        st.target_version = info.latest_version.clone();
        st.bytes_downloaded = 0;
        st.bytes_total = 0;
        st.message = format!("Baixando {} (v{})...", info.asset_name, info.latest_version);
        st.error = None;
    });

    let client = reqwest::Client::builder()
        .user_agent(format!("tensx-studio/{}", CURRENT_VERSION))
        .build()?;

    let tmp_dir = std::env::temp_dir().join(format!("tensx-self-update-{}", std::process::id()));
    let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
    tokio::fs::create_dir_all(&tmp_dir).await?;

    let archive_path = tmp_dir.join(&info.asset_name);

    // 1. Download em streaming com progresso e hash SHA-256 simultâneo
    let resp = client
        .get(&asset_url)
        .send()
        .await
        .context("Falha ao baixar release do GitHub")?;
    if !resp.status().is_success() {
        bail!("GitHub retornou HTTP {} ao baixar {}", resp.status(), info.asset_name);
    }
    let total = resp.content_length().unwrap_or(0);
    mgr.set_job(|st| st.bytes_total = total);

    let mut file = tokio::fs::File::create(&archive_path).await?;
    let mut hasher = Sha256::new();
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.context("Erro de rede durante download da atualização")?;
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        mgr.set_job(|st| st.bytes_downloaded = downloaded);
    }
    file.flush().await?;
    drop(file);

    let actual_sha = hex::encode(hasher.finalize());

    // 2. Validação SHA-256 obrigatória quando disponível na Release
    if let Some(sha_url) = &info.sha256_url {
        mgr.set_job(|st| {
            st.state = "verifying".to_string();
            st.message = "Verificando integridade SHA-256...".to_string();
        });
        let sha_resp = client.get(sha_url).send().await?;
        if sha_resp.status().is_success() {
            let txt = sha_resp.text().await?;
            let expected = txt
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim()
                .to_lowercase();
            if !expected.is_empty() && expected != actual_sha {
                let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
                bail!(
                    "Falha de verificação SHA-256! Esperado {}, obtido {}",
                    expected,
                    actual_sha
                );
            }
        }
    }

    // 3. Extração e substituição atômica do executável
    mgr.set_job(|st| {
        st.state = "installing".to_string();
        st.message = format!("Instalando TensX v{}...", info.latest_version);
    });

    let current_exe = std::env::current_exe()?;
    let parent_dir = current_exe
        .parent()
        .ok_or_else(|| anyhow!("Diretório do executável inválido"))?;

    #[cfg(not(windows))]
    {
        let status = std::process::Command::new("tar")
            .args([
                "-xzf",
                &archive_path.display().to_string(),
                "-C",
                &tmp_dir.display().to_string(),
            ])
            .status()
            .context("Falha ao executar `tar` para extrair atualização")?;
        if !status.success() {
            bail!("`tar` falhou ao extrair {}", info.asset_name);
        }
        let extracted = tmp_dir.join("tensx-linux-x86_64").join("tensx");
        if !extracted.is_file() {
            bail!("Binário `tensx` não encontrado dentro do pacote baixado");
        }
        let staged = parent_dir.join(format!(".tensx-update-new-{}", std::process::id()));
        std::fs::copy(&extracted, &staged)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o755));
        }
        std::fs::rename(&staged, &current_exe).with_context(|| {
            format!(
                "Falha ao substituir executável em {}",
                current_exe.display()
            )
        })?;
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;

        mgr.set_job(|st| {
            st.state = "restarting".to_string();
            st.message = format!("Reiniciando TensX para v{}...", info.latest_version);
        });

        // Agenda reinício gracioso após 600ms para o navegador receber a resposta de status
        let exe_clone = current_exe.clone();
        let args_clone: Vec<String> = std::env::args().skip(1).collect();
        let restart_mgr = Arc::clone(&mgr);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(600)).await;
            let running_under_systemd = std::env::var_os("INVOCATION_ID").is_some();
            if running_under_systemd {
                let unit = std::env::var("TENSX_SYSTEMD_UNIT").unwrap_or_else(|_| "tensx.service".into());
                let result = tokio::task::spawn_blocking(move || {
                    std::process::Command::new("systemctl")
                        .args(["--user", "restart", &unit])
                        .output()
                }).await;
                let error = match result {
                    Ok(Ok(output)) if output.status.success() => return,
                    Ok(Ok(output)) => String::from_utf8_lossy(&output.stderr).trim().to_string(),
                    Ok(Err(error)) => error.to_string(),
                    Err(error) => error.to_string(),
                };
                restart_mgr.set_job(|st| {
                    st.state = "error".into();
                    st.error = Some(format!("Não foi possível reiniciar o serviço: {error}"));
                    st.message = "Falha ao reiniciar o serviço".into();
                });
            } else {
                match std::process::Command::new(&exe_clone).args(&args_clone).spawn() {
                    Ok(_) => {
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        std::process::exit(0);
                    }
                    Err(error) => restart_mgr.set_job(|st| {
                        st.state = "error".into();
                        st.error = Some(format!("Não foi possível reiniciar o TensX: {error}"));
                        st.message = "Falha ao reiniciar o servidor".into();
                    }),
                }
            }
        });
    }

    #[cfg(windows)]
    {
        let status = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &format!(
                    "Expand-Archive -Path '{}' -DestinationPath '{}' -Force",
                    archive_path.display(),
                    tmp_dir.display()
                ),
            ])
            .status()
            .context("Falha ao extrair .zip no Windows")?;
        if !status.success() {
            bail!("Expand-Archive falhou ao extrair {}", info.asset_name);
        }
        let extracted = tmp_dir.join("tensx-windows-x86_64").join("tensx.exe");
        if !extracted.is_file() {
            bail!("tensx.exe não encontrado dentro do pacote baixado");
        }
        let backup = parent_dir.join("tensx.exe.old");
        let _ = std::fs::remove_file(&backup);
        std::fs::rename(&current_exe, &backup)
            .context("Falha ao mover tensx.exe em execução para backup")?;
        if let Err(e) = std::fs::copy(&extracted, &current_exe) {
            let _ = std::fs::rename(&backup, &current_exe);
            return Err(e.into());
        }
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;

        mgr.set_job(|st| {
            st.state = "restarting".to_string();
            st.message = format!("Reiniciando TensX para v{}...", info.latest_version);
        });

        let exe_str = current_exe.display().to_string();
        let args_joined = std::env::args()
            .skip(1)
            .map(|a| format!("\"{}\"", a.replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(" ");
        tokio::spawn(async move {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            tokio::time::sleep(Duration::from_millis(600)).await;
            let script = format!(
                "timeout /T 1 /NOBREAK >NUL & start \"\" \"{}\" {}",
                exe_str, args_joined
            );
            let _ = std::process::Command::new("cmd")
                .args(["/C", &script])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn();
            std::process::exit(0);
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_comparison() {
        assert!(is_newer_version("1.3.2", "1.4.0"));
        assert!(is_newer_version("1.3.2", "v1.3.3"));
        assert!(is_newer_version("1.3.2", "2.0.0"));
        assert!(!is_newer_version("1.4.0", "1.4.0"));
        assert!(!is_newer_version("1.4.0", "v1.3.2"));
        assert!(is_newer_version("2.6.0-rc.1", "2.6.0"));
        assert!(is_newer_version("2.6.0-rc.2", "2.6.0-rc.10"));
        assert!(!is_newer_version("2.6.0", "2.6.0-rc.1"));
    }
}

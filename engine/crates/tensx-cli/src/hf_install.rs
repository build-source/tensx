//! Instalação guiada de checkpoints públicos do Hugging Face, sem executar código remoto.
use crate::{hub::sanitize_model_name, hub_discovery, server::AppState};
use anyhow::{bail, Context, Result};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};
use tokio::io::AsyncWriteExt;

#[derive(Deserialize)]
pub struct SearchQuery {
    pub q: String,
}
#[derive(Deserialize)]
pub struct InspectQuery {
    pub repo_id: String,
}
#[derive(Deserialize)]
pub struct InstallRequest {
    pub repo_id: String,
    pub revision: String,
}

fn failure(status: StatusCode, err: impl std::fmt::Display) -> Response {
    (status, Json(json!({"error": err.to_string()}))).into_response()
}

pub async fn search(Query(q): Query<SearchQuery>) -> Response {
    match hub_discovery::search_models(&q.q).await {
        Ok(items) => Json(json!({"models": items})).into_response(),
        Err(e) => failure(StatusCode::BAD_GATEWAY, e),
    }
}

pub async fn inspect(Query(q): Query<InspectQuery>) -> Response {
    if let Err(e) = hub_discovery::validate_repo_id(&q.repo_id) {
        return failure(StatusCode::BAD_REQUEST, e);
    }
    match hub_discovery::inspect_model(&q.repo_id).await {
        Ok(info) => Json(info).into_response(),
        Err(e) => failure(StatusCode::BAD_GATEWAY, e),
    }
}

fn valid_revision(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit())
}

// Só recursos consumidos pelo compilador e pesos safetensors. Nunca baixar scripts.
fn safe_asset(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 256
        || name.split('/').any(|p| {
            p.is_empty()
                || p == "."
                || p == ".."
                || !p
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        })
    {
        return false;
    }
    matches!(
        name,
        "config.json"
            | "params.json"
            | "generation_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "merges.txt"
            | "vocab.json"
            | "chat_template.jinja"
            | "tiktoken.model"
            | "tekken.json"
            | "LICENSE"
            | "LICENSE.md"
            | "model.safetensors.index.json"
            | "consolidated.safetensors.index.json"
            | "tokenizer-compat/tokenizer.json"
    ) || (!name.contains('/') && name.ends_with(".safetensors"))
}

fn job_name(repo: &str) -> Result<String> {
    let digest = hex::encode(Sha256::digest(repo.as_bytes()));
    let base = repo
        .rsplit('/')
        .next()
        .unwrap_or("model")
        .to_ascii_lowercase();
    let base: String = base.chars().take(65).collect();
    sanitize_model_name(&format!("{}-{}", base, &digest[..8]))
}

pub async fn install(
    State(state): State<Arc<AppState>>,
    Json(req): Json<InstallRequest>,
) -> Response {
    if let Err(e) = hub_discovery::validate_repo_id(&req.repo_id) {
        return failure(StatusCode::BAD_REQUEST, e);
    }
    if !valid_revision(&req.revision) {
        return failure(
            StatusCode::BAD_REQUEST,
            "A revisão deve ser um SHA de commit completo.",
        );
    }
    let id = match job_name(&req.repo_id) {
        Ok(id) => id,
        Err(e) => return failure(StatusCode::BAD_REQUEST, e),
    };
    // Inspeciona a revisão exata que será baixada, sem confiar no resultado enviado pelo cliente.
    let info = match hub_discovery::inspect_revision(&req.repo_id, &req.revision).await {
        Ok(info) => info,
        Err(e) => return failure(StatusCode::BAD_GATEWAY, e),
    };
    if !info.supported || !info.has_tokenizer {
        return failure(
            StatusCode::UNPROCESSABLE_ENTITY,
            info.reason
                .as_deref()
                .unwrap_or("Checkpoint incompatível, quantizado ou sem tokenizer."),
        );
    }
    if info.revision != req.revision {
        return failure(
            StatusCode::CONFLICT,
            "A revisão retornada não corresponde à solicitada.",
        );
    }
    let models_dir = state.cfg.models_dir.clone();
    if models_dir.join(format!("{id}.tensx")).exists() {
        return failure(StatusCode::CONFLICT, "Este modelo já está instalado.");
    }
    let cancel = match state.downloads.start_job(&id, &req.repo_id) {
        Ok(c) => c,
        Err(e) => return failure(StatusCode::CONFLICT, e),
    };
    let repo_id = req.repo_id;
    let repo = repo_id.clone();
    let rev = req.revision;
    let job_id = id.clone();
    tokio::spawn(async move {
        let mgr = Arc::clone(&state.downloads);
        let result = run_install(
            &models_dir,
            &job_id,
            &repo,
            &rev,
            info,
            &mgr,
            &cancel,
            "https://huggingface.co",
        )
        .await;
        match result {
            Ok(()) => {
                mgr.update(&job_id, |s| {
                    s.status = "done".into();
                    s.current_file = "Instalado".into();
                    s.speed_bps = 0.0;
                    s.error = None;
                });
                state.rescan_catalog();
            }
            Err(e) => {
                let cancelled = cancel.load(Ordering::Relaxed);
                mgr.update(&job_id, |s| {
                    s.status = if cancelled { "cancelled" } else { "error" }.into();
                    s.speed_bps = 0.0;
                    s.error = Some(if cancelled {
                        "Instalação cancelada".into()
                    } else {
                        e.to_string()
                    });
                });
            }
        }
    });
    Json(json!({"started": true, "id": id, "repo_id": repo_id})).into_response()
}

/// Espaço livre no volume que receberá o staging e o pacote final.
#[cfg(unix)]
fn available_bytes(path: &Path) -> Result<u64> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let p = CString::new(path.as_os_str().as_bytes())?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // statvfs inicializa stat somente em caso de sucesso.
    if unsafe { libc::statvfs(p.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let stat = unsafe { stat.assume_init() };
    Ok((stat.f_bavail as u128 * stat.f_frsize as u128).min(u64::MAX as u128) as u64)
}

#[cfg(windows)]
fn available_bytes(path: &Path) -> Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available = 0u64;
    if unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(available)
}

#[cfg(not(any(unix, windows)))]
fn available_bytes(_path: &Path) -> Result<u64> {
    bail!("Verificação de espaço indisponível neste sistema.")
}

// Reserva estimada para checkpoint, pacote compilado e arquivos temporários.
fn required_bytes(files: &[hub_discovery::HubFile]) -> Result<u64> {
    let total = files.iter().try_fold(0u64, |sum, f| {
        sum.checked_add(
            f.size
                .context("Tamanho de arquivo desconhecido; preflight indisponível.")?,
        )
        .context("Tamanho do checkpoint excede o limite.")
    })?;
    total
        .checked_mul(3)
        .and_then(|n| n.checked_add(1024 * 1024 * 1024))
        .context("Estimativa de espaço excede o limite.")
}

async fn run_install(
    models_dir: &Path,
    id: &str,
    repo: &str,
    rev: &str,
    info: hub_discovery::HubInspection,
    mgr: &crate::hub::DownloadManager,
    cancel: &AtomicBool,
    hub_base: &str,
) -> Result<()> {
    tokio::fs::create_dir_all(models_dir).await?;
    let required = required_bytes(&info.files)?;
    let available = available_bytes(models_dir).context("Falha ao consultar espaço em disco")?;
    if available < required {
        bail!(
            "Espaço insuficiente: estimados {} bytes necessários, {} disponíveis.",
            required,
            available
        );
    }
    let mut random = [0u8; 16];
    getrandom::getrandom(&mut random)
        .map_err(|e| anyhow::anyhow!("Falha ao gerar diretório temporário: {e}"))?;
    let stage = models_dir.join(format!(".tensx-hf-{}", hex::encode(random)));
    tokio::fs::create_dir(&stage).await?;
    let result = install_into(
        &stage, models_dir, id, repo, rev, info, mgr, cancel, hub_base,
    )
    .await;
    let _ = tokio::fs::remove_dir_all(&stage).await;
    result
}

async fn install_into(
    stage: &Path,
    models_dir: &Path,
    id: &str,
    repo: &str,
    rev: &str,
    info: hub_discovery::HubInspection,
    mgr: &crate::hub::DownloadManager,
    cancel: &AtomicBool,
    hub_base: &str,
) -> Result<()> {
    let files: Vec<_> = info.files.iter().filter(|f| safe_asset(&f.name)).collect();
    if files.len() > 4096
        || !files.iter().any(|f| f.name == "config.json" || f.name == "params.json")
        || !files.iter().any(|f| f.name.ends_with(".safetensors"))
    {
        bail!("Arquivos necessários ausentes ou quantidade excessiva.");
    }
    let source = stage.join("source");
    tokio::fs::create_dir(&source).await?;
    let client = reqwest::Client::builder()
        .user_agent("tensx-studio/1.1")
        .connect_timeout(std::time::Duration::from_secs(20))
        .read_timeout(std::time::Duration::from_secs(60))
        .build()?;
    let total = files.iter().try_fold(0u64, |sum, f| {
        sum.checked_add(f.size.context("Tamanho de arquivo desconhecido.")?)
            .context("Tamanho excessivo.")
    })?;
    mgr.update(id, |s| {
        s.status = "downloading".into();
        s.files_total = files.len();
        s.bytes_total = total;
    });
    let start = Instant::now();
    let mut downloaded = 0u64;
    for (i, f) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("Instalação cancelada");
        }
        mgr.update(id, |s| {
            s.current_file = f.name.clone();
            s.files_done = i;
        });
        let url = format!("{hub_base}/{repo}/resolve/{rev}/{}", f.name);
        let response = client
            .get(url)
            .send()
            .await
            .context("Falha ao baixar checkpoint")?
            .error_for_status()
            .context("Hugging Face recusou o download")?;
        // O compilador usa model.safetensors para checkpoints de arquivo único.
        let local_name = if f.name.ends_with(".safetensors")
            && !files
                .iter()
                .any(|entry| entry.name == "model.safetensors.index.json")
        {
            "model.safetensors"
        } else {
            &f.name
        };
        let path = source.join(local_name);
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mut output = tokio::fs::File::create(path).await?;
        let mut stream = response.bytes_stream();
        let mut file_bytes = 0u64;
        let mut digest = Sha256::new();
        let mut tick = Instant::now();
        while let Some(chunk) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                bail!("Instalação cancelada");
            }
            let chunk = chunk.context("Download interrompido")?;
            file_bytes += chunk.len() as u64;
            if f.size.is_some_and(|n| file_bytes > n) {
                bail!("Arquivo maior que o tamanho informado.");
            }
            if f.sha256.is_some() {
                digest.update(&chunk);
            }
            output.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;
            if tick.elapsed().as_millis() >= 200 {
                mgr.update(id, |s| {
                    s.bytes_downloaded = downloaded;
                    s.speed_bps = downloaded as f64 / start.elapsed().as_secs_f64().max(0.01);
                });
                tick = Instant::now();
            }
        }
        output.flush().await?;
        if f.size.is_some_and(|n| file_bytes != n) {
            bail!("Download incompleto: {}", f.name);
        }
        if let Some(expected) = &f.sha256 {
            if !hex::encode(digest.finalize()).eq_ignore_ascii_case(expected) {
                bail!("SHA-256 divergente no download de {}.", f.name);
            }
        }
        mgr.update(id, |s| {
            s.bytes_downloaded = downloaded;
            s.files_done = i + 1;
        });
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("Instalação cancelada");
    }
    mgr.update(id, |s| {
        s.current_file = "Compilando e verificando TensX...".into();
        s.speed_bps = 0.0;
    });
    let src = source.clone();
    let output = stage.join("output.tensx");
    let out = output.clone();
    let repo = repo.to_owned();
    let rev = rev.to_owned();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let cfg_path = {
            let p = src.join("config.json");
            if p.is_file() { p } else { src.join("params.json") }
        };
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path)?)?;
        tensx_model::validation::validate_config(&config)?;
        tensx_format::compiler::compile_model(&src, &out, Some(&repo), Some(&rev), None)?;
        tensx_format::compiler::verify_or_restore(&out, None)?;
        let bundle = tensx_format::TensxBundle::open(&out)?;
        bundle.read_config_resource()?;
        tensx_model::validation::validate_package(&bundle)?;
        tensx_model::validation::validate_tokenizer(&bundle)?;
        Ok(())
    })
    .await
    .context("Falha na tarefa de compilação")??;
    if cancel.load(Ordering::Relaxed) {
        bail!("Instalação cancelada");
    }
    let dest: PathBuf = models_dir.join(format!("{id}.tensx"));
    if dest.exists() {
        bail!("Destino já existe; instalação preservada.");
    }
    // Publicação de arquivo sem substituir um destino criado simultaneamente.
    if output.is_file() {
        tokio::fs::hard_link(&output, &dest)
            .await
            .context("Falha ao publicar pacote TensX sem sobrescrever")?;
    } else {
        tokio::fs::rename(output, dest)
            .await
            .context("Falha ao publicar pacote TensX")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[tokio::test]
    async fn installs_and_validates_checkpoint_from_local_hub() -> Result<()> {
        let mut random = [0u8; 16];
        getrandom::getrandom(&mut random).map_err(|e| anyhow::anyhow!("{e}"))?;
        let root = std::env::temp_dir().join(format!("tensx-hub-test-{}", hex::encode(random)));
        let source = root.join("fixture");
        let models = root.join("models");
        std::fs::create_dir_all(&source)?;
        std::fs::create_dir(&models)?;
        crate::hf_test_fixture::tests::write_dense_checkpoint(&source)?;
        let mut assets = BTreeMap::new();
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            assets.insert(name.to_string(), std::fs::read(source.join(name))?);
        }
        let files: Vec<_> = assets
            .iter()
            .map(|(name, bytes)| hub_discovery::HubFile {
                name: name.clone(),
                size: Some(bytes.len() as u64),
                sha256: Some(hex::encode(Sha256::digest(bytes))),
            })
            .collect();
        let assets = Arc::new(assets);
        let router = axum::Router::new().fallback(move |uri: axum::http::Uri| {
            let assets = Arc::clone(&assets);
            async move {
                let name = uri.path().rsplit('/').next().unwrap_or_default();
                match assets.get(name) {
                    Some(bytes) => (StatusCode::OK, bytes.clone()),
                    None => (StatusCode::NOT_FOUND, Vec::new()),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let base = format!("http://{}", listener.local_addr()?);
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let result = async {
            let make_info = |files| hub_discovery::HubInspection {
                repo_id: "test/model".into(),
                revision: "a".repeat(40),
                model_type: Some("qwen3".into()),
                supported: true,
                reason: None,
                files,
                size_bytes: None,
                estimated_disk_bytes: None,
                estimated_weight_bytes: None,
                dtypes: vec!["BF16".into()],
                quantized: false,
                has_tokenizer: true,
            };
            let mgr = crate::hub::DownloadManager::default();
            let cancel = mgr.start_job("test", "test/model")?;
            run_install(
                &models,
                "test",
                "test/model",
                &"a".repeat(40),
                make_info(files.clone()),
                &mgr,
                &cancel,
                &base,
            )
            .await?;
            assert!(models.join("test.tensx").is_file());
            let bundle = tensx_format::TensxBundle::open(models.join("test.tensx"))?;
            tensx_model::validation::validate_package(&bundle)?;
            tensx_model::validation::validate_tokenizer(&bundle)?;

            let mut invalid = files;
            invalid[0].sha256 = Some("0".repeat(64));
            let cancel = mgr.start_job("invalid", "test/model")?;
            assert!(run_install(
                &models,
                "invalid",
                "test/model",
                &"a".repeat(40),
                make_info(invalid),
                &mgr,
                &cancel,
                &base
            )
            .await
            .is_err());
            assert!(!models.join("invalid.tensx").exists());
            assert_eq!(std::fs::read_dir(&models)?.count(), 1);
            Ok::<_, anyhow::Error>(())
        }
        .await;
        server.abort();
        let _ = std::fs::remove_dir_all(root);
        result
    }
    #[test]
    fn assets_reject_traversal_and_code() {
        for s in [
            "../model.safetensors",
            "/model.safetensors",
            "foo\\bar.safetensors",
            "model.py",
            "a/../config.json",
            "file.bin",
        ] {
            assert!(!safe_asset(s), "{s}");
        }
        for s in [
            "model-00001-of-00002.safetensors",
            "config.json",
            "tokenizer-compat/tokenizer.json",
        ] {
            assert!(safe_asset(s), "{s}");
        }
    }
    #[test]
    fn disk_estimate_rejects_unknown_and_overflow() {
        let f = |size| hub_discovery::HubFile {
            name: "model.safetensors".into(),
            size,
            sha256: None,
        };
        assert!(required_bytes(&[f(None)]).is_err());
        assert!(required_bytes(&[f(Some(u64::MAX))]).is_err());
        assert_eq!(
            required_bytes(&[f(Some(100))]).unwrap(),
            300 + 1024 * 1024 * 1024
        );
    }
    #[test]
    fn disk_space_is_reported() {
        assert!(available_bytes(Path::new(".")).unwrap() > 0);
    }
    #[test]
    fn revision_must_be_immutable() {
        assert!(valid_revision(&"a".repeat(40)));
        assert!(!valid_revision("main"));
        assert!(!valid_revision(&"g".repeat(40)));
    }
}

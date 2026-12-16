//! Catálogo dinâmico, download em streaming do Hugging Face e exclusão segura de modelos `.wmap`.
//! 100% nativo em Rust (`reqwest` + `rustls`), sem depender de Python ou CLI externa no Linux ou Windows.

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::io::AsyncWriteExt;

const HF_AUTHOR: &str = "buildsource";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub id: String,
    pub repo_id: Option<String>,
    pub display_name: String,
    pub params: String,
    pub family: String,
    pub vision: bool,
    pub approx_size_bytes: u64,
    pub description: String,
    pub hf_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadStatus {
    pub id: String,
    pub repo_id: String,
    pub status: String, // "starting" | "downloading" | "done" | "cancelled" | "error"
    pub current_file: String,
    pub files_done: usize,
    pub files_total: usize,
    pub bytes_downloaded: u64,
    pub bytes_total: u64,
    pub speed_bps: f64,
    pub error: Option<String>,
}

#[derive(Default)]
pub struct DownloadManager {
    pub jobs: Mutex<HashMap<String, DownloadStatus>>,
    pub cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl DownloadManager {
    pub fn snapshot(&self) -> HashMap<String, DownloadStatus> {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn is_active(&self, id: &str) -> bool {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        matches!(
            jobs.get(id).map(|j| j.status.as_str()),
            Some("starting" | "downloading")
        )
    }

    pub fn start_job(&self, id: &str, repo_id: &str) -> Result<Arc<AtomicBool>> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(
            jobs.get(id).map(|j| j.status.as_str()),
            Some("starting" | "downloading")
        ) {
            bail!("Download já está em andamento para '{}'", id);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        jobs.insert(
            id.to_string(),
            DownloadStatus {
                id: id.to_string(),
                repo_id: repo_id.to_string(),
                status: "starting".to_string(),
                current_file: "Consultando Hugging Face...".to_string(),
                files_done: 0,
                files_total: 0,
                bytes_downloaded: 0,
                bytes_total: 0,
                speed_bps: 0.0,
                error: None,
            },
        );
        self.cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.to_string(), Arc::clone(&cancel));
        Ok(cancel)
    }

    pub fn update<F: FnOnce(&mut DownloadStatus)>(&self, id: &str, f: F) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = jobs.get_mut(id) {
            f(st);
        }
    }

    pub fn cancel(&self, id: &str) -> bool {
        let cancels = self.cancels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(flag) = cancels.get(id) {
            flag.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }
}

/// Catálogo oficial embutido (garante funcionamento mesmo sem acesso temporário à API de busca).
pub fn builtin_catalog() -> Vec<CatalogEntry> {
    vec![
        CatalogEntry {
            id: "qwen3-0.6b-wmap".to_string(),
            repo_id: Some("buildsource/Qwen3-0.6B-WMAP".to_string()),
            display_name: "Qwen3-0.6B WMap".to_string(),
            params: "0.6B".to_string(),
            family: "qwen3".to_string(),
            vision: false,
            approx_size_bytes: 854_797_594,
            description: "Ultra-rápido (~296 tok/s) em arquivo único .wmap, ideal para testes rápidos e GPUs de 4+ GiB.".to_string(),
            hf_url: Some("https://huggingface.co/buildsource/Qwen3-0.6B-WMAP".to_string()),
        },
        CatalogEntry {
            id: "qwen3-4b-wmap".to_string(),
            repo_id: Some("buildsource/Qwen3-4B-WMAP".to_string()),
            display_name: "Qwen3-4B WMap".to_string(),
            params: "4B Dense".to_string(),
            family: "qwen3".to_string(),
            vision: false,
            approx_size_bytes: 5_680_123_451,
            description: "Modelo denso 4B 100% BF16 sem perdas (~63–97 tok/s na RTX 4070), excelente para código e raciocínio rápido.".to_string(),
            hf_url: Some("https://huggingface.co/buildsource/Qwen3-4B-WMAP".to_string()),
        },
        CatalogEntry {
            id: "qwen3-8b-wmap".to_string(),
            repo_id: Some("buildsource/Qwen3-8B-WMAP".to_string()),
            display_name: "Qwen3-8B WMap".to_string(),
            params: "8B Dense".to_string(),
            family: "qwen3".to_string(),
            vision: false,
            approx_size_bytes: 11_550_000_000,
            description: "Modelo denso 8B 100% BF16 sem perdas (~15,26 GiB → ~10,8 GiB) rodando 100% residente em 12 GiB VRAM com embed_tokens em RAM.".to_string(),
            hf_url: Some("https://huggingface.co/buildsource/Qwen3-8B-WMAP".to_string()),
        },
        CatalogEntry {
            id: "qwen4-35b-a3b-wmap".to_string(),
            repo_id: Some("buildsource/Qwen4-35B-A3B-WMAP".to_string()),
            display_name: "Qwen4-35B-A3B WMap (Visão + MoE)".to_string(),
            params: "35B MoE".to_string(),
            family: "qwen4_moe".to_string(),
            vision: true,
            approx_size_bytes: 79_778_564_958,
            description: "Modelo principal MoE + Visão/OCR nativa + MTP 100% BF16 sem perdas (~26 tok/s em 12 GiB VRAM).".to_string(),
            hf_url: Some("https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP".to_string()),
        },
    ]
}

#[derive(Debug, Deserialize)]
struct HfAuthorModel {
    id: String,
    #[serde(default)]
    tags: Vec<String>,
}

/// Busca novos modelos `-WMAP` publicados sob `buildsource` no Hugging Face (merge com o catálogo embutido).
pub async fn fetch_remote_catalog() -> Vec<CatalogEntry> {
    let mut by_id: BTreeMap<String, CatalogEntry> = BTreeMap::new();
    for entry in builtin_catalog() {
        by_id.insert(entry.id.clone(), entry);
    }

    let client = match reqwest::Client::builder()
        .user_agent("wmap-studio/1.1")
        .timeout(std::time::Duration::from_secs(6))
        .build()
    {
        Ok(c) => c,
        Err(_) => return by_id.into_values().collect(),
    };

    let url = format!("https://huggingface.co/api/models?author={}&limit=50", HF_AUTHOR);
    let Ok(resp) = client.get(&url).send().await else {
        return by_id.into_values().collect();
    };
    if !resp.status().is_success() {
        return by_id.into_values().collect();
    }
    let Ok(items) = resp.json::<Vec<HfAuthorModel>>().await else {
        return by_id.into_values().collect();
    };

    for item in items {
        let lower_id = item.id.to_lowercase();
        let is_wmap = lower_id.contains("wmap") || item.tags.iter().any(|t| t.eq_ignore_ascii_case("wmap"));
        if !is_wmap {
            continue;
        }
        let short = item
            .id
            .split('/')
            .last()
            .unwrap_or(&item.id)
            .to_lowercase();
        if by_id.contains_key(&short) {
            continue;
        }
        let vision = lower_id.contains("qwen4")
            || lower_id.contains("vl")
            || item.tags.iter().any(|t| t.contains("vision") || t.contains("image-text"));
        by_id.insert(
            short.clone(),
            CatalogEntry {
                id: short.clone(),
                repo_id: Some(item.id.clone()),
                display_name: item.id.split('/').last().unwrap_or(&item.id).to_string(),
                params: if vision { "Multimodal" } else { "BF16 WMap" }.to_string(),
                family: if vision { "qwen4_moe" } else { "qwen3" }.to_string(),
                vision,
                approx_size_bytes: 0,
                description: format!("Modelo WMap BF16 sem perdas disponível em {}.", item.id),
                hf_url: Some(format!("https://huggingface.co/{}", item.id)),
            },
        );
    }

    // Mantém ordem amigável: 0.6B -> 4B -> 35B -> demais alfabeticamente
    let mut out: Vec<CatalogEntry> = by_id.into_values().collect();
    out.sort_by_key(|e| match e.id.as_str() {
        "qwen3-0.6b-wmap" => (0, e.id.clone()),
        "qwen3-4b-wmap" => (1, e.id.clone()),
        "qwen3-8b-wmap" => (2, e.id.clone()),
        "qwen4-35b-a3b-wmap" => (3, e.id.clone()),
        _ => (4, e.id.clone()),
    });
    out
}

pub fn sanitize_model_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 96 {
        bail!("Nome de modelo inválido");
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
        bail!("Nome de modelo contém caracteres proibidos");
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        bail!("Nome de modelo deve conter apenas letras, números, '-', '_' ou '.'");
    }
    Ok(trimmed.to_string())
}

#[derive(Debug, Deserialize)]
struct HfRepoInfo {
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    #[serde(default)]
    size: Option<u64>,
}

fn should_download_file(name: &str) -> bool {
    if name.starts_with('.') || name.contains("..") {
        return false;
    }
    let lower = name.to_lowercase();
    // Pula vídeos de demo e arquivos pesados de mídia que não fazem parte dos pesos
    if lower.ends_with(".mp4") || lower.ends_with(".webm") || lower.ends_with(".mov") || lower.ends_with(".gif") {
        return false;
    }
    lower.ends_with(".wmap")
        || lower.ends_with(".json")
        || lower == "readme.md"
        || lower == "license"
}

/// Baixa um repositório `.wmap` do Hugging Face diretamente para `models_dir` com progresso em tempo real e cancelamento.
pub async fn download_hf_model(
    models_dir: PathBuf,
    local_name: String,
    repo_id: String,
    mgr: Arc<DownloadManager>,
    cancel: Arc<AtomicBool>,
) -> Result<PathBuf> {
    let local_name = sanitize_model_name(&local_name)?;
    if !repo_id.contains('/') || repo_id.contains("..") {
        bail!("repo_id do Hugging Face inválido: {}", repo_id);
    }
    tokio::fs::create_dir_all(&models_dir)
        .await
        .with_context(|| format!("Falha ao criar pasta de modelos: {}", models_dir.display()))?;

    let client = reqwest::Client::builder()
        .user_agent("wmap-studio/1.1")
        .build()?;

    let info_url = format!("https://huggingface.co/api/models/{}?blobs=true", repo_id);
    let resp = client
        .get(&info_url)
        .send()
        .await
        .context("Falha ao conectar na API do Hugging Face")?;
    if !resp.status().is_success() {
        bail!("Hugging Face retornou HTTP {} para {}", resp.status(), repo_id);
    }
    let repo: HfRepoInfo = resp
        .json()
        .await
        .context("Resposta inválida da API do Hugging Face")?;

    let files: Vec<(String, u64)> = repo
        .siblings
        .into_iter()
        .filter(|s| should_download_file(&s.rfilename))
        .map(|s| {
            let sz = s
                .size
                .or_else(|| s.lfs.as_ref().and_then(|l| l.size))
                .unwrap_or(0);
            (s.rfilename, sz)
        })
        .collect();

    if files.is_empty() {
        bail!("Nenhum arquivo .wmap encontrado no repositório {}", repo_id);
    }

    // Detecta se é pacote de arquivo único (*.wmap sem model.wmap.json) ou pasta sharded (com model.wmap.json)
    let has_manifest = files.iter().any(|(f, _)| f == "model.wmap.json");
    let single_wmap = if !has_manifest {
        files.iter().find(|(f, _)| f.ends_with(".wmap") && !f.contains('/')).cloned()
    } else {
        None
    };

    let target_files: Vec<(String, u64)> = if let Some(sf) = single_wmap.clone() {
        vec![sf]
    } else {
        files
    };

    let total_bytes: u64 = target_files.iter().map(|(_, s)| *s).sum();
    let total_files = target_files.len();
    mgr.update(&local_name, |st| {
        st.status = "downloading".to_string();
        st.files_total = total_files;
        st.bytes_total = total_bytes;
    });

    let stage_path = if single_wmap.is_some() {
        models_dir.join(format!(".wmap-dl-{}.part", local_name))
    } else {
        models_dir.join(format!(".wmap-dl-{}", local_name))
    };
    let final_path = if single_wmap.is_some() {
        models_dir.join(format!("{}.wmap", local_name))
    } else {
        models_dir.join(&local_name)
    };

    // Limpa staging antigo se houver
    let _ = tokio::fs::remove_file(&stage_path).await;
    let _ = tokio::fs::remove_dir_all(&stage_path).await;
    if single_wmap.is_none() {
        tokio::fs::create_dir_all(&stage_path).await?;
    }

    let started = Instant::now();
    let mut downloaded_total: u64 = 0;

    let dl_result: Result<()> = async {
        for (idx, (rfilename, expected_sz)) in target_files.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                bail!("__CANCELLED__");
            }
            mgr.update(&local_name, |st| {
                st.current_file = rfilename.clone();
                st.files_done = idx;
            });

            let dest_file = if single_wmap.is_some() {
                stage_path.clone()
            } else {
                let p = stage_path.join(rfilename);
                if let Some(parent) = p.parent() {
                    tokio::fs::create_dir_all(parent).await?;
                }
                p
            };

            let dl_url = format!(
                "https://huggingface.co/{}/resolve/main/{}",
                repo_id, rfilename
            );
            let resp = client
                .get(&dl_url)
                .send()
                .await
                .with_context(|| format!("Falha ao baixar {}", rfilename))?;
            if !resp.status().is_success() {
                bail!("HTTP {} ao baixar {}", resp.status(), rfilename);
            }
            // Se a API não informou o tamanho de algum arquivo, usa Content-Length
            if *expected_sz == 0 {
                if let Some(cl) = resp.content_length() {
                    mgr.update(&local_name, |st| {
                        st.bytes_total = st.bytes_total.saturating_add(cl);
                    });
                }
            }

            let mut f = tokio::fs::File::create(&dest_file)
                .await
                .with_context(|| format!("Falha ao criar {}", dest_file.display()))?;
            let mut stream = resp.bytes_stream();
            let mut last_tick = Instant::now();

            while let Some(chunk_res) = stream.next().await {
                if cancel.load(Ordering::Relaxed) {
                    drop(f);
                    bail!("__CANCELLED__");
                }
                let chunk = chunk_res.with_context(|| format!("Erro na rede durante {}", rfilename))?;
                f.write_all(&chunk).await?;
                downloaded_total = downloaded_total.saturating_add(chunk.len() as u64);

                if last_tick.elapsed().as_millis() >= 200 {
                    let elapsed = started.elapsed().as_secs_f64().max(0.05);
                    let speed = downloaded_total as f64 / elapsed;
                    mgr.update(&local_name, |st| {
                        st.bytes_downloaded = downloaded_total;
                        st.speed_bps = speed;
                    });
                    last_tick = Instant::now();
                }
            }
            f.flush().await?;
            mgr.update(&local_name, |st| {
                st.bytes_downloaded = downloaded_total;
                st.files_done = idx + 1;
                let elapsed = started.elapsed().as_secs_f64().max(0.05);
                st.speed_bps = downloaded_total as f64 / elapsed;
            });
        }
        Ok(())
    }
    .await;

    if let Err(err) = dl_result {
        let _ = tokio::fs::remove_file(&stage_path).await;
        let _ = tokio::fs::remove_dir_all(&stage_path).await;
        if err.to_string().contains("__CANCELLED__") {
            mgr.update(&local_name, |st| {
                st.status = "cancelled".to_string();
                st.speed_bps = 0.0;
                st.error = Some("Download cancelado pelo usuário".to_string());
            });
            return Err(anyhow!("Download cancelado"));
        }
        mgr.update(&local_name, |st| {
            st.status = "error".to_string();
            st.speed_bps = 0.0;
            st.error = Some(err.to_string());
        });
        return Err(err);
    }

    // Substitui destino final atomicamente
    if final_path.is_file() {
        let _ = tokio::fs::remove_file(&final_path).await;
    } else if final_path.is_dir() {
        let _ = tokio::fs::remove_dir_all(&final_path).await;
    }
    tokio::fs::rename(&stage_path, &final_path)
        .await
        .with_context(|| {
            format!(
                "Falha ao mover modelo baixado de {} para {}",
                stage_path.display(),
                final_path.display()
            )
        })?;

    mgr.update(&local_name, |st| {
        st.status = "done".to_string();
        st.files_done = total_files;
        st.bytes_downloaded = downloaded_total;
        st.bytes_total = st.bytes_total.max(downloaded_total);
        st.speed_bps = 0.0;
        st.current_file = "Concluído".to_string();
        st.error = None;
    });

    Ok(final_path)
}

/// Remove com segurança um pacote `.wmap` (arquivo ou diretório com `model.wmap.json`) estritamente dentro de `models_dir`.
pub fn safe_delete_model_path(models_dir: &Path, target: &Path) -> Result<()> {
    let canon_dir = std::fs::canonicalize(models_dir)
        .with_context(|| format!("Diretório de modelos inválido: {}", models_dir.display()))?;
    let canon_target = std::fs::canonicalize(target)
        .with_context(|| format!("Modelo não encontrado no disco: {}", target.display()))?;

    if !canon_target.starts_with(&canon_dir) || canon_target == canon_dir {
        bail!("Operação bloqueada: caminho fora do diretório de modelos");
    }

    let is_wmap_file =
        canon_target.is_file() && canon_target.extension().and_then(|e| e.to_str()) == Some("wmap");
    let is_wmap_dir = canon_target.is_dir() && canon_target.join("model.wmap.json").is_file();
    if !is_wmap_file && !is_wmap_dir {
        bail!("Operação bloqueada: alvo não é um pacote .wmap válido");
    }

    if is_wmap_file {
        std::fs::remove_file(&canon_target)?;
    } else {
        std::fs::remove_dir_all(&canon_target)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_model_name_blocks_traversal() {
        assert!(sanitize_model_name("qwen3-0.6b-wmap").is_ok());
        assert!(sanitize_model_name("../etc/passwd").is_err());
        assert!(sanitize_model_name("foo/bar").is_err());
        assert!(sanitize_model_name("").is_err());
    }

    #[test]
    fn test_safe_delete_only_allows_wmap_inside_models_dir() {
        let base = std::env::temp_dir().join(format!("wmap_hub_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let good_file = base.join("demo.wmap");
        std::fs::write(&good_file, b"WMAP").unwrap();
        assert!(safe_delete_model_path(&base, &good_file).is_ok());
        assert!(!good_file.exists());

        let non_wmap = base.join("important.txt");
        std::fs::write(&non_wmap, b"keep").unwrap();
        assert!(safe_delete_model_path(&base, &non_wmap).is_err());
        assert!(non_wmap.exists());

        let good_dir = base.join("sharded-wmap");
        std::fs::create_dir_all(&good_dir).unwrap();
        std::fs::write(good_dir.join("model.wmap.json"), b"{}").unwrap();
        assert!(safe_delete_model_path(&base, &good_dir).is_ok());
        assert!(!good_dir.exists());

        let _ = std::fs::remove_dir_all(&base);
    }
}

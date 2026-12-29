//! Catálogo dinâmico, download em streaming do Hugging Face e exclusão segura de modelos `.tensx`.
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

/// Informações editoriais do catálogo, independentes do estado de instalação.
pub struct ModelProfile {
    pub description: &'static str,
    pub use_cases: &'static [&'static str],
}

pub fn model_profile(id: &str, family: &str) -> Option<ModelProfile> {
    let (description, use_cases): (&str, &[&str]) = match id {
        "qwen3-0.6b-tensx" => (
            "Modelo compacto para respostas rápidas e tarefas simples de linguagem, com baixo consumo de memória.",
            &["Classificação", "Resumos curtos", "Testes locais"],
        ),
        "qwen3-4b-tensx" => (
            "Modelo denso de porte intermediário para conversas, código e raciocínio em tarefas do dia a dia.",
            &["Programação", "Conversas", "Raciocínio"],
        ),
        "qwen3-8b-tensx" => (
            "Modelo denso com maior capacidade para análise de texto, programação e instruções detalhadas.",
            &["Programação", "Análise de texto", "Assistência técnica"],
        ),
        "qwen4-35b-a3b-tensx" => (
            "Modelo MoE para conversas, programação e análise de imagens e documentos com visão e OCR nativos.",
            &["Programação", "Visão e OCR", "Análise complexa"],
        ),
        "ministral-3-3b-instruct-bf16-tensx" => (
            "Modelo compacto de 3B ajustado para instruções, com respostas rápidas e suporte a português e outros idiomas. O executor TensX atual oferece texto.",
            &["Tradução", "Resumos", "Extração de dados", "Classificação"],
        ),
        "ministral-3-3b-reasoning-bf16-tensx" => (
            "Ministral 3 de 3B ajustado para raciocínio em etapas, com foco em matemática e código. Requer compilação e validação local.",
            &["Matemática", "Código", "Raciocínio"],
        ),
        "ministral-3-8b-instruct-bf16-tensx" => (
            "Ministral 3 de 8B para conversas e instruções mais detalhadas, com maior capacidade que o 3B. Requer compilação e validação local.",
            &["Conversas", "Análise de texto", "Programação", "Tradução"],
        ),
        "ministral-3-8b-reasoning-bf16-tensx" => (
            "Ministral 3 de 8B ajustado para resolver problemas em múltiplas etapas. Requer compilação e validação local.",
            &["Matemática", "Programação", "Raciocínio"],
        ),
        "ministral-3-14b-instruct-bf16-tensx" => (
            "Ministral 3 de 14B para instruções e análise de texto, a maior variante Instruct da família. Requer compilação e validação local.",
            &["Conversas", "Análise de texto", "Programação"],
        ),
        "ministral-3-14b-reasoning-bf16-tensx" => (
            "Ministral 3 de 14B especializado em raciocínio, matemática e código. Exige mais memória e requer compilação e validação local.",
            &["Matemática", "Programação", "Raciocínio avançado"],
        ),
        "mistral-5-nano-tensx" => (
            "Mistral 5 Nano (NemoChonk 95B-A7B): modelo multimodal MoE híbrido (GDP + Sparse MQA/DSA + Wide Residual) com leitura nativa de MXFP4, visão Pixtral, raciocínio [THINK] e ferramentas v15.",
            &["Programação", "Raciocínio", "Agentes", "Visão"],
        ),
        "kimi-k2.6-tensx" => (
            "Modelo MoE de grande porte voltado a programação, raciocínio e tarefas com múltiplas etapas. Executor nativo com leitura direta de INT4, MLA e visão MoonVision3d.",
            &["Programação", "Raciocínio", "Agentes", "Visão"],
        ),
        "deepseek-v4.1-flash-1214-tensx" => (
            "Modelo MoE voltado a raciocínio, programação e análise multimodal. Executor nativo com leitura direta de FP8/FP4 UE8M0, Hyper-Connections, Engram e visão.",
            &["Programação", "Raciocínio", "Análise de imagens"],
        ),
        _ => match family {
            "mistral3" => (
                "Modelo da família Mistral 3 BF16 com suporte a texto, ferramentas nativas, raciocínio (variantes Reasoning) e visão Pixtral em streaming.",
                &["Conversas", "Resumos", "Tradução", "Visão"],
            ),
            "qwen3" => (
                "Modelo da família Qwen3 para conversas, programação e raciocínio.",
                &["Conversas", "Programação", "Raciocínio"],
            ),
            "qwen4_moe" => (
                "Modelo MoE da família Qwen4 para linguagem e tarefas de análise. A visão depende dos pesos disponíveis.",
                &["Conversas", "Programação", "Análise"],
            ),
            "mistral_large5" => (
                "Modelo da família Mistral 5 (NemoChonk) com arquitetura híbrida GDP + Sparse MQA, MoE MXFP4 nativo, visão Pixtral, raciocínio [THINK] e ferramentas v15.",
                &["Programação", "Raciocínio", "Agentes", "Visão"],
            ),
            "kimi_k25" | "kimi_k2" => (
                "Modelo da família Kimi para raciocínio, programação e visão. Executor nativo com suporte a INT4 e MLA.",
                &["Programação", "Raciocínio", "Visão"],
            ),
            "deepseek_v41" | "deepseek_v41_text" => (
                "Modelo da família DeepSeek V4.1 para raciocínio, programação e visão. Executor nativo com suporte a FP8/FP4 UE8M0 e Engram.",
                &["Programação", "Raciocínio", "Visão"],
            ),
            _ => return None,
        },
    };
    Some(ModelProfile {
        description,
        use_cases,
    })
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
    let mut entries = vec![
        CatalogEntry {
            id: "qwen3-0.6b-tensx".to_string(),
            repo_id: None,
            display_name: "Qwen3-0.6B TensX".to_string(),
            params: "0.6B".to_string(),
            family: "qwen3".to_string(),
            vision: false,
            approx_size_bytes: 854_797_594,
            description: "Ultra-rápido (~296 tok/s) em arquivo único .tensx, ideal para testes rápidos e GPUs de 4+ GiB.".to_string(),
            hf_url: Some("https://huggingface.co/Qwen/Qwen3-0.6B".to_string()),
        },
        CatalogEntry {
            id: "qwen3-4b-tensx".to_string(),
            repo_id: None,
            display_name: "Qwen3-4B TensX".to_string(),
            params: "4B Dense".to_string(),
            family: "qwen3".to_string(),
            vision: false,
            approx_size_bytes: 5_680_123_451,
            description: "Modelo denso 4B 100% BF16 sem perdas (~63–97 tok/s na RTX 4070), excelente para código e raciocínio rápido.".to_string(),
            hf_url: Some("https://huggingface.co/Qwen/Qwen3-4B".to_string()),
        },
        CatalogEntry {
            id: "qwen3-8b-tensx".to_string(),
            repo_id: None,
            display_name: "Qwen3-8B TensX".to_string(),
            params: "8B Dense".to_string(),
            family: "qwen3".to_string(),
            vision: false,
            approx_size_bytes: 11_550_000_000,
            description: "Modelo denso 8B 100% BF16 sem perdas (~15,26 GiB → ~10,8 GiB) rodando 100% residente em 12 GiB VRAM com embed_tokens em RAM.".to_string(),
            hf_url: Some("https://huggingface.co/Qwen/Qwen3-8B".to_string()),
        },
        CatalogEntry {
            id: "qwen4-35b-a3b-tensx".to_string(),
            repo_id: None,
            display_name: "Qwen4-35B-A3B TensX (Visão + MoE)".to_string(),
            params: "35B MoE".to_string(),
            family: "qwen4_moe".to_string(),
            vision: true,
            approx_size_bytes: 79_778_564_958,
            description: "Modelo principal MoE + Visão/OCR nativa + MTP 100% BF16 sem perdas (~26 tok/s em 12 GiB VRAM).".to_string(),
            hf_url: Some("https://huggingface.co/Qwen/Qwen4-35B-A3B".to_string()),
        },
        CatalogEntry {
            id: "ministral-3-3b-instruct-bf16-tensx".to_string(),
            repo_id: None,
            display_name: "Ministral 3 3B Instruct".to_string(),
            params: "3B · Instruct · BF16 · visão".to_string(),
            family: "mistral3".to_string(),
            vision: true,
            approx_size_bytes: 0,
            description: "Checkpoint original oficial. Compile localmente para usar o executor nativo BF16 com visão Pixtral e ferramentas.".to_string(),
            hf_url: Some("https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16".to_string()),
        },
        CatalogEntry {
            id: "mistral-5-nano-tensx".to_string(),
            repo_id: None,
            display_name: "Mistral 5 Nano (NemoChonk 95B-A7B)".to_string(),
            params: "95B MoE (7B ativos) · MXFP4 nativo · visão · 1M ctx".to_string(),
            family: "mistral_large5".to_string(),
            vision: true,
            approx_size_bytes: 63_283_851_710,
            description: "Origem oficial. Compile localmente para usar o executor nativo (GDP + Sparse MQA/DSA + Wide Residual + MXFP4 + visão Pixtral).".to_string(),
            hf_url: Some("https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview".to_string()),
        },
        CatalogEntry {
            id: "kimi-k2.6-tensx".to_string(),
            repo_id: None,
            display_name: "Kimi K2.6".to_string(),
            params: "MoE · INT4 nativo · visão".to_string(),
            family: "kimi_k25".to_string(),
            vision: true,
            approx_size_bytes: 0,
            description: "Origem oficial. Compile localmente para usar o executor nativo (MLA + INT4 + visão).".to_string(),
            hf_url: Some("https://huggingface.co/moonshotai/Kimi-K2.6".to_string()),
        },
        CatalogEntry {
            id: "deepseek-v4.1-flash-1214-tensx".to_string(),
            repo_id: None,
            display_name: "DeepSeek V4.1 Flash 1214".to_string(),
            params: "MoE · FP8/FP4 nativo · visão".to_string(),
            family: "deepseek_v41".to_string(),
            vision: true,
            approx_size_bytes: 0,
            description: "Origem oficial. Compile localmente para usar o executor nativo (FP8/FP4 UE8M0 + Engram + visão).".to_string(),
            hf_url: Some("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string()),
        },
    ];
    // As origens são checkpoints BF16 oficiais. Os pacotes TensX ainda precisam ser compilados.
    for (id, repo, name, params, bytes) in [
        (
            "ministral-3-3b-reasoning-bf16-tensx",
            "Ministral-3-3B-Reasoning-2512",
            "Ministral 3 3B Reasoning",
            "3B · Reasoning · BF16",
            7_698_180_096u64,
        ),
        (
            "ministral-3-8b-instruct-bf16-tensx",
            "Ministral-3-8B-Instruct-2512-BF16",
            "Ministral 3 8B Instruct",
            "8B · Instruct · BF16",
            17_836_052_480,
        ),
        (
            "ministral-3-8b-reasoning-bf16-tensx",
            "Ministral-3-8B-Reasoning-2512",
            "Ministral 3 8B Reasoning",
            "8B · Reasoning · BF16",
            17_836_052_480,
        ),
        (
            "ministral-3-14b-instruct-bf16-tensx",
            "Ministral-3-14B-Instruct-2512-BF16",
            "Ministral 3 14B Instruct",
            "14B · Instruct · BF16",
            27_890_063_360,
        ),
        (
            "ministral-3-14b-reasoning-bf16-tensx",
            "Ministral-3-14B-Reasoning-2512",
            "Ministral 3 14B Reasoning",
            "14B · Reasoning · BF16",
            27_890_063_360,
        ),
    ] {
        entries.push(CatalogEntry {
            id: id.to_string(),
            repo_id: None,
            display_name: name.to_string(),
            params: params.to_string(),
            family: "mistral3".to_string(),
            vision: true,
            approx_size_bytes: bytes,
            description: model_profile(id, "mistral3")
                .unwrap()
                .description
                .to_string(),
            hf_url: Some(format!("https://huggingface.co/mistralai/{repo}")),
        });
    }
    entries
}

#[derive(Debug, Deserialize)]
struct HfAuthorModel {
    id: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    config: Option<HfModelConfig>,
}

#[derive(Debug, Deserialize)]
struct HfModelConfig {
    model_type: Option<String>,
}

/// Busca novos modelos `-TensX` publicados sob `buildsource` no Hugging Face (merge com o catálogo embutido).
pub async fn fetch_remote_catalog() -> Vec<CatalogEntry> {
    let mut by_id: BTreeMap<String, CatalogEntry> = BTreeMap::new();
    for entry in builtin_catalog() {
        by_id.insert(entry.id.clone(), entry);
    }

    let client = match reqwest::Client::builder()
        .user_agent("tensx-studio/1.1")
        .timeout(std::time::Duration::from_secs(6))
        .build()
    {
        Ok(c) => c,
        Err(_) => return by_id.into_values().collect(),
    };

    let url = format!(
        "https://huggingface.co/api/models?author={}&limit=50&expand[]=config&expand[]=tags",
        HF_AUTHOR
    );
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
        let is_tensx = lower_id.contains("tensx") || item.tags.iter().any(|t| t.eq_ignore_ascii_case("tensx"));
        if !is_tensx {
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
        let family = item
            .config
            .and_then(|c| c.model_type)
            .unwrap_or_else(|| "unknown".to_string());
        let vision = tensx_architectures::find(&family).is_some_and(|a| a.capabilities.vision);
        by_id.insert(
            short.clone(),
            CatalogEntry {
                id: short.clone(),
                repo_id: Some(item.id.clone()),
                display_name: item.id.split('/').last().unwrap_or(&item.id).to_string(),
                params: if vision { "Multimodal" } else { "TensX" }.to_string(),
                family,
                vision,
                approx_size_bytes: 0,
                description: format!("Modelo TensX disponível em {}.", item.id),
                hf_url: Some(format!("https://huggingface.co/{}", item.id)),
            },
        );
    }

    // Mantém ordem amigável: 0.6B -> 4B -> 35B -> demais alfabeticamente
    let mut out: Vec<CatalogEntry> = by_id.into_values().collect();
    out.sort_by_key(|e| match e.id.as_str() {
        "qwen3-0.6b-tensx" => (0, e.id.clone()),
        "qwen3-4b-tensx" => (1, e.id.clone()),
        "qwen3-8b-tensx" => (2, e.id.clone()),
        "qwen4-35b-a3b-tensx" => (3, e.id.clone()),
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
    lower.ends_with(".tensx")
        || lower.ends_with(".json")
        || lower == "readme.md"
        || lower == "license"
}

/// Baixa um repositório `.tensx` do Hugging Face diretamente para `models_dir` com progresso em tempo real e cancelamento.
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
        .user_agent("tensx-studio/1.1")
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
        bail!("Nenhum arquivo .tensx encontrado no repositório {}", repo_id);
    }

    // Detecta se é pacote de arquivo único (*.tensx sem model.tensx.json) ou pasta sharded (com model.tensx.json)
    let has_manifest = files.iter().any(|(f, _)| f == "model.tensx.json");
    let single_tensx = if !has_manifest {
        files.iter().find(|(f, _)| f.ends_with(".tensx") && !f.contains('/')).cloned()
    } else {
        None
    };

    let target_files: Vec<(String, u64)> = if let Some(sf) = single_tensx.clone() {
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

    let stage_path = if single_tensx.is_some() {
        models_dir.join(format!(".tensx-dl-{}.part", local_name))
    } else {
        models_dir.join(format!(".tensx-dl-{}", local_name))
    };
    let final_path = if single_tensx.is_some() {
        models_dir.join(format!("{}.tensx", local_name))
    } else {
        models_dir.join(&local_name)
    };

    // Limpa staging antigo se houver
    let _ = tokio::fs::remove_file(&stage_path).await;
    let _ = tokio::fs::remove_dir_all(&stage_path).await;
    if single_tensx.is_none() {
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

            let dest_file = if single_tensx.is_some() {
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

fn remove_symlink_entry(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(_) => std::fs::remove_dir(path),
        #[cfg(not(windows))]
        Err(err) => Err(err),
    }
}

/// Remove com segurança um pacote `.tensx` (arquivo ou diretório com `model.tensx.json`)
/// cuja entrada esteja estritamente dentro de `models_dir`.
/// Para symlinks dentro de `models_dir` que apontem para um pacote `.tensx` válido,
/// remove tanto o pacote de destino quanto o symlink.
pub fn safe_delete_model_path(models_dir: &Path, target: &Path) -> Result<()> {
    let canon_dir = std::fs::canonicalize(models_dir)
        .with_context(|| format!("Diretório de modelos inválido: {}", models_dir.display()))?;

    let (Some(parent), Some(file_name)) = (target.parent(), target.file_name()) else {
        bail!("Operação bloqueada: caminho fora do diretório de modelos");
    };
    let Ok(canon_parent) = std::fs::canonicalize(parent) else {
        bail!("Operação bloqueada: caminho fora do diretório de modelos");
    };
    if !canon_parent.starts_with(&canon_dir) {
        bail!("Operação bloqueada: caminho fora do diretório de modelos");
    }

    let entry_path = canon_parent.join(file_name);
    let entry_meta = std::fs::symlink_metadata(&entry_path)
        .with_context(|| format!("Modelo não encontrado no disco: {}", target.display()))?;
    let is_symlink = entry_meta.file_type().is_symlink();

    let canon_target = std::fs::canonicalize(&entry_path)
        .with_context(|| format!("Modelo não encontrado no disco: {}", target.display()))?;

    if !is_symlink {
        if !canon_target.starts_with(&canon_dir) || canon_target == canon_dir {
            bail!("Operação bloqueada: caminho fora do diretório de modelos");
        }
    } else if canon_dir.starts_with(&canon_target) {
        bail!("Operação bloqueada: caminho fora do diretório de modelos");
    }

    let is_tensx_file =
        canon_target.is_file() && canon_target.extension().and_then(|e| e.to_str()) == Some("tensx");
    let is_tensx_dir = canon_target.is_dir() && canon_target.join("model.tensx.json").is_file();
    if !is_tensx_file && !is_tensx_dir {
        bail!("Operação bloqueada: alvo não é um pacote .tensx válido");
    }

    if is_tensx_file {
        std::fs::remove_file(&canon_target)?;
    } else {
        std::fs::remove_dir_all(&canon_target)?;
    }
    if is_symlink {
        remove_symlink_entry(&entry_path)?;
    }
    Ok(())
}

// O compilador mantém o checkpoint em hf-sources/<nome do pacote> em algumas
// instalações. Só consideramos essa convenção quando os recursos do pacote
// confirmam a identidade do checkpoint.
fn source_fingerprints(package: &Path) -> Result<BTreeMap<String, String>> {
    let mut hashes = BTreeMap::new();
    if package.is_dir() {
        let index = package.join("model.tensx.json");
        if std::fs::metadata(&index)?.len() > 64 * 1024 * 1024 {
            bail!("Índice TensX muito grande");
        }
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(index)?)?;
        if let Some(resources) = value["resources"].as_object() {
            for key in ["config.json", "params.json"] {
                if let Some(hash) = resources.get(key).and_then(|v| v.as_str()) {
                    hashes.insert(key.to_string(), hash.to_string());
                }
            }
        }
    } else {
        let bundle = tensx_format::TensxBundle::open(package)?;
        if let Some(shard) = bundle.shards.first() {
            for resource in &shard.manifest.resources {
                if ["config.json", "params.json"].contains(&resource.name.as_str()) {
                    hashes.insert(resource.name.clone(), resource.sha256.clone());
                }
            }
        }
    }
    Ok(hashes)
}

/// Exclui o pacote e, quando identificável e sem outro consumidor instalado,
/// o checkpoint original dedicado. Nunca percorre o cache compartilhado do HF.
pub fn delete_model_with_source(
    models_dir: &Path,
    target: &Path,
    other_models: &[PathBuf],
) -> Result<(bool, Option<String>)> {
    use sha2::{Digest, Sha256};

    let package = std::fs::canonicalize(target)?;
    let candidate = package.parent().and_then(|parent| {
        let stem = package.file_stem()?.to_str()?;
        Some((parent.join("hf-sources"), stem.to_string()))
    });
    let mut source = None;
    let mut warning = None;
    if let Some((root, stem)) = candidate {
        let dir = root.join(&stem);
        if std::fs::symlink_metadata(&dir).is_ok() {
            let verified = (|| -> Result<bool> {
                if std::fs::canonicalize(&root)? != root
                    || std::fs::canonicalize(&dir)? != dir
                    || !std::fs::symlink_metadata(&dir)?.is_dir()
                {
                    return Ok(false);
                }
                let has_weights = std::fs::read_dir(&dir)?.filter_map(|e| e.ok()).any(|e| {
                    e.path().extension().and_then(|x| x.to_str()) == Some("safetensors")
                        && e.file_type().map(|t| t.is_file()).unwrap_or(false)
                });
                if !has_weights {
                    return Ok(false);
                }
                let hashes = source_fingerprints(&package)?;
                if hashes.is_empty() {
                    return Ok(false);
                }
                for (name, expected) in &hashes {
                    let file = dir.join(name);
                    if !std::fs::symlink_metadata(&file)?.is_file()
                        || std::fs::metadata(&file)?.len() > 64 * 1024 * 1024
                        || hex::encode(Sha256::digest(std::fs::read(file)?)) != *expected
                    {
                        return Ok(false);
                    }
                }
                for other in other_models {
                    let other = std::fs::canonicalize(other)?;
                    if other == package {
                        return Ok(false);
                    }
                    let other_hashes = source_fingerprints(&other)?;
                    if hashes
                        .iter()
                        .any(|(key, hash)| other_hashes.get(key) == Some(hash))
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            })()
            .unwrap_or(false);
            if verified {
                source = Some(dir);
            } else {
                warning = Some(
                    "Original preservado porque não foi possível confirmar uso exclusivo.".into(),
                );
            }
        }
    }
    safe_delete_model_path(models_dir, target)?;
    if let Some(dir) = source {
        // Revalida o diretório antes de removê-lo.
        if std::fs::canonicalize(&dir).ok().as_ref() != Some(&dir) {
            return Ok((
                false,
                Some("O caminho do original mudou; ele foi preservado.".into()),
            ));
        }
        return match std::fs::remove_dir_all(&dir) {
            Ok(()) => Ok((true, None)),
            Err(e) => Ok((false, Some(format!("Falha ao remover o original: {e}")))),
        };
    }
    Ok((false, warning))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deletion_removes_only_verified_exclusive_source() {
        use sha2::{Digest, Sha256};
        let root =
            std::env::temp_dir().join(format!("tensx_source_delete_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let package = root.join("demo.tensx");
        let other = root.join("other.tensx");
        let source = root.join("hf-sources/demo");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&source).unwrap();
        let config = b"{\"model_type\":\"demo\"}";
        let hash = hex::encode(Sha256::digest(config));
        let index = serde_json::json!({"resources": {"config.json": hash}}).to_string();
        for dir in [&package, &other] {
            std::fs::write(dir.join("model.tensx.json"), &index).unwrap();
        }
        std::fs::write(source.join("config.json"), config).unwrap();
        std::fs::write(source.join("model.safetensors"), b"weights").unwrap();
        let (deleted, warning) =
            delete_model_with_source(&root, &package, &[other.clone()]).unwrap();
        assert!(!deleted && warning.is_some() && source.exists() && other.exists());
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join("model.tensx.json"), &index).unwrap();
        std::fs::write(source.join("config.json"), b"different").unwrap();
        let (deleted, warning) = delete_model_with_source(&root, &package, &[]).unwrap();
        assert!(!deleted && warning.is_some() && source.exists());
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join("model.tensx.json"), &index).unwrap();
        std::fs::write(source.join("config.json"), config).unwrap();
        let (deleted, warning) = delete_model_with_source(&root, &package, &[]).unwrap();
        assert!(deleted && warning.is_none() && !source.exists() && !package.exists());
        let _ = std::fs::remove_dir_all(&root);
    }


    #[test]
    fn ministral_catalog_links_to_bf16_sources() {
        let entries = builtin_catalog();
        let mut ids = std::collections::HashSet::new();
        assert!(entries.iter().all(|entry| ids.insert(&entry.id)));
        for id in [
            "ministral-3-3b-instruct-bf16-tensx",
            "ministral-3-3b-reasoning-bf16-tensx",
            "ministral-3-8b-instruct-bf16-tensx",
            "ministral-3-8b-reasoning-bf16-tensx",
            "ministral-3-14b-instruct-bf16-tensx",
            "ministral-3-14b-reasoning-bf16-tensx",
        ] {
            let entry = entries.iter().find(|entry| entry.id == id).unwrap();
            assert!(entry.repo_id.is_none());
            assert!(entry.hf_url.as_deref().unwrap().starts_with("https://huggingface.co/mistralai/Ministral-3-"));
            assert!(entry.hf_url.as_deref().unwrap().ends_with("-BF16")
                || entry.hf_url.as_deref().unwrap().ends_with("-Reasoning-2512"));
            assert!(!model_profile(id, &entry.family).unwrap().use_cases.is_empty());
        }
    }

    #[test]
    fn test_sanitize_model_name_blocks_traversal() {
        assert!(sanitize_model_name("qwen3-0.6b-tensx").is_ok());
        assert!(sanitize_model_name("../etc/passwd").is_err());
        assert!(sanitize_model_name("foo/bar").is_err());
        assert!(sanitize_model_name("").is_err());
    }

    #[test]
    fn test_safe_delete_only_allows_tensx_inside_models_dir() {
        let base = std::env::temp_dir().join(format!("tensx_hub_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let good_file = base.join("demo.tensx");
        std::fs::write(&good_file, b"TensX").unwrap();
        assert!(safe_delete_model_path(&base, &good_file).is_ok());
        assert!(!good_file.exists());

        let non_tensx = base.join("important.txt");
        std::fs::write(&non_tensx, b"keep").unwrap();
        assert!(safe_delete_model_path(&base, &non_tensx).is_err());
        assert!(non_tensx.exists());

        let good_dir = base.join("sharded-tensx");
        std::fs::create_dir_all(&good_dir).unwrap();
        std::fs::write(good_dir.join("model.tensx.json"), b"{}").unwrap();
        assert!(safe_delete_model_path(&base, &good_dir).is_ok());
        assert!(!good_dir.exists());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_safe_delete_blocks_path_traversal() {
        let root = std::env::temp_dir().join(format!(
            "tensx_hub_traversal_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let models_dir = root.join("models");
        let outside_dir = root.join("outside");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let outside_file = outside_dir.join("outside.tensx");
        std::fs::write(&outside_file, b"TensX").unwrap();

        assert!(safe_delete_model_path(&models_dir, &outside_file).is_err());
        assert!(outside_file.exists());

        let traversal_path = models_dir.join("../outside/outside.tensx");
        assert!(safe_delete_model_path(&models_dir, &traversal_path).is_err());
        assert!(outside_file.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn test_safe_delete_symlink_removes_target_and_link() {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!(
            "tensx_hub_symlink_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let models_dir = root.join("models");
        let external_dir = root.join("external");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();

        // 1. Symlink para arquivo .tensx externo
        let ext_file = external_dir.join("model.tensx");
        std::fs::write(&ext_file, b"TensX").unwrap();
        let link_file = models_dir.join("model.tensx");
        symlink(&ext_file, &link_file).unwrap();
        assert!(safe_delete_model_path(&models_dir, &link_file).is_ok());
        assert!(!ext_file.exists());
        assert!(std::fs::symlink_metadata(&link_file).is_err());

        // 2. Symlink para diretório .tensx sharded externo
        let ext_pkg = external_dir.join("sharded.tensx");
        std::fs::create_dir_all(&ext_pkg).unwrap();
        std::fs::write(ext_pkg.join("model.tensx.json"), b"{}").unwrap();
        std::fs::write(ext_pkg.join("shard-00001.tensx"), b"data").unwrap();
        let link_pkg = models_dir.join("sharded.tensx");
        symlink(&ext_pkg, &link_pkg).unwrap();
        assert!(safe_delete_model_path(&models_dir, &link_pkg).is_ok());
        assert!(!ext_pkg.exists());
        assert!(std::fs::symlink_metadata(&link_pkg).is_err());

        // 3. Symlinks para arquivo/diretório não-.tensx externos devem ser bloqueados
        let ext_txt = external_dir.join("secret.txt");
        std::fs::write(&ext_txt, b"keep").unwrap();
        let link_txt = models_dir.join("secret.tensx");
        symlink(&ext_txt, &link_txt).unwrap();
        assert!(safe_delete_model_path(&models_dir, &link_txt).is_err());
        assert!(ext_txt.exists());
        assert!(std::fs::symlink_metadata(&link_txt).is_ok());

        let ext_plain_dir = external_dir.join("plain_dir");
        std::fs::create_dir_all(&ext_plain_dir).unwrap();
        std::fs::write(ext_plain_dir.join("keep.txt"), b"keep").unwrap();
        let link_plain_dir = models_dir.join("plain.tensx");
        symlink(&ext_plain_dir, &link_plain_dir).unwrap();
        assert!(safe_delete_model_path(&models_dir, &link_plain_dir).is_err());
        assert!(ext_plain_dir.exists());
        assert!(std::fs::symlink_metadata(&link_plain_dir).is_ok());

        // 4. Symlink para diretório ancestral de models_dir (mesmo com model.tensx.json) deve ser bloqueado
        std::fs::write(root.join("model.tensx.json"), b"{}").unwrap();
        let link_ancestor = models_dir.join("ancestor.tensx");
        symlink(&root, &link_ancestor).unwrap();
        assert!(safe_delete_model_path(&models_dir, &link_ancestor).is_err());
        assert!(root.exists());
        assert!(models_dir.exists());
        assert!(std::fs::symlink_metadata(&link_ancestor).is_ok());

        let _ = std::fs::remove_dir_all(&root);
    }
}

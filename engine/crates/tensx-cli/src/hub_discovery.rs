//! Descoberta de checkpoints no Hugging Face. Apenas metadados são lidos aqui.
//! A compatibilidade definitiva depende da validação dos tensores após o download.
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Duration;

const HF: &str = "https://huggingface.co";
const MAX_CONFIG_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Serialize)]
pub struct HubSearchResult {
    pub repo_id: String,
    pub model_type: Option<String>,
    /// Indica somente que a arquitetura está registrada.
    pub supported: bool,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HubFile {
    pub name: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct HubInspection {
    pub repo_id: String,
    pub revision: String,
    pub model_type: Option<String>,
    /// Candidato à compilação. Os tensores ainda precisam ser validados.
    pub supported: bool,
    pub reason: Option<String>,
    pub files: Vec<HubFile>,
    pub size_bytes: Option<u64>,
    pub estimated_disk_bytes: Option<u64>,
    pub estimated_weight_bytes: Option<u64>,
    pub dtypes: Vec<String>,
    pub quantized: bool,
    pub has_tokenizer: bool,
}

#[derive(Debug, Deserialize)]
struct SearchItem {
    id: String,
    #[serde(default)]
    config: Option<Value>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
}

#[derive(Debug, Deserialize)]
struct ModelInfo {
    sha: String,
    #[serde(default)]
    siblings: Vec<Sibling>,
    #[serde(default)]
    safetensors: Option<SafeMetadata>,
}

#[derive(Debug, Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<Lfs>,
}

#[derive(Debug, Deserialize)]
struct Lfs {
    size: Option<u64>,
    sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SafeMetadata {
    #[serde(default)]
    parameters: BTreeMap<String, u64>,
}

pub fn validate_repo_id(repo_id: &str) -> Result<()> {
    let mut parts = repo_id.split('/');
    let owner = parts.next().unwrap_or_default();
    let name = parts.next().unwrap_or_default();
    let valid_part = |s: &str| {
        !s.is_empty()
            && s.len() <= 96
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
            && !s.starts_with('.')
            && !s.ends_with('.')
            && !s.contains("..")
            && !s.contains("--")
    };
    if parts.next().is_some() || !valid_part(owner) || !valid_part(name) {
        bail!("Identificador Hugging Face inválido; use autor/modelo");
    }
    Ok(())
}

fn validate_revision(revision: &str) -> Result<()> {
    if revision.len() != 40 || !revision.bytes().all(|c| c.is_ascii_hexdigit()) {
        bail!("Revisão Hugging Face inválida");
    }
    Ok(())
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent("tensx-studio/1.1")
        .timeout(Duration::from_secs(30))
        .build()?)
}

async fn bounded_json<T: serde::de::DeserializeOwned>(
    response: reqwest::Response,
    limit: usize,
) -> Result<T> {
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if bytes.len().saturating_add(chunk.len()) > limit {
            bail!("Resposta do Hugging Face excede o limite de tamanho");
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).context("Resposta JSON do Hugging Face inválida")
}

fn model_type(config: Option<&Value>) -> Option<String> {
    config
        .and_then(|v| tensx_architectures::model_type(v).ok())
        .map(str::to_owned)
}

pub async fn search_models(query: &str) -> Result<Vec<HubSearchResult>> {
    let query = query.trim();
    if query.is_empty() || query.len() > 128 {
        bail!("Informe uma busca de até 128 caracteres");
    }
    let response = client()?
        .get(format!("{HF}/api/models"))
        .query(&[
            ("search", query),
            ("limit", "20"),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("expand[]", "config"),
            ("expand[]", "downloads"),
            ("expand[]", "likes"),
        ])
        .send()
        .await
        .context("Falha ao buscar no Hugging Face")?
        .error_for_status()
        .context("Hugging Face recusou a busca")?;
    let items: Vec<SearchItem> = bounded_json(response, 16 * 1024 * 1024).await?;
    Ok(items
        .into_iter()
        .filter(|item| validate_repo_id(&item.id).is_ok())
        .map(|item| {
            let model_type = model_type(item.config.as_ref());
            let arch = model_type
                .as_deref()
                .and_then(tensx_architectures::find);
            let quantized = item
                .config
                .as_ref()
                .and_then(|v| v.get("quantization_config"))
                .is_some_and(|v| !v.is_null());
            let supported = arch.is_some_and(|a| !quantized || a.accepts_native_quantization());
            HubSearchResult {
                repo_id: item.id,
                model_type,
                supported,
                downloads: item.downloads,
                likes: item.likes,
            }
        })
        .collect())
}

pub async fn inspect_model(repo_id: &str) -> Result<HubInspection> {
    inspect(repo_id, None).await
}

pub async fn inspect_revision(repo_id: &str, revision: &str) -> Result<HubInspection> {
    validate_revision(revision)?;
    inspect(repo_id, Some(revision)).await
}

async fn inspect(repo_id: &str, revision: Option<&str>) -> Result<HubInspection> {
    validate_repo_id(repo_id)?;
    let client = client()?;
    let path = match revision {
        Some(rev) => format!("{HF}/api/models/{repo_id}/revision/{rev}"),
        None => format!("{HF}/api/models/{repo_id}"),
    };
    let response = client
        .get(path)
        .query(&[("blobs", "true")])
        .send()
        .await
        .context("Falha ao consultar modelo")?
        .error_for_status()
        .context("Hugging Face recusou a consulta")?;
    let info: ModelInfo = bounded_json(response, 32 * 1024 * 1024).await?;
    validate_revision(&info.sha)?;
    if revision.is_some_and(|r| !r.eq_ignore_ascii_case(&info.sha)) {
        bail!("A revisão retornada difere da solicitada");
    }
    let config_file = if info.siblings.iter().any(|f| f.rfilename == "config.json") {
        Some("config.json")
    } else if info.siblings.iter().any(|f| f.rfilename == "params.json") {
        Some("params.json")
    } else {
        None
    };
    let config = if let Some(cfg_name) = config_file {
        let resp = client
            .get(format!("{HF}/{repo_id}/resolve/{}/{cfg_name}", info.sha))
            .send()
            .await
            .context("Falha ao obter configuração do modelo")?
            .error_for_status()?;
        let mut stream = resp.bytes_stream();
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if bytes.len().saturating_add(chunk.len()) > MAX_CONFIG_BYTES {
                bail!("{cfg_name} excede o limite de tamanho");
            }
            bytes.extend_from_slice(&chunk);
        }
        serde_json::from_slice::<Value>(&bytes).with_context(|| format!("{cfg_name} inválido"))?
    } else {
        Value::Null
    };
    let index_file = if info
        .siblings
        .iter()
        .any(|f| f.rfilename == "model.safetensors.index.json")
    {
        Some("model.safetensors.index.json")
    } else if info
        .siblings
        .iter()
        .any(|f| f.rfilename == "consolidated.safetensors.index.json")
    {
        Some("consolidated.safetensors.index.json")
    } else {
        None
    };
    let shards = if let Some(idx_name) = index_file {
        let resp = client
            .get(format!("{HF}/{repo_id}/resolve/{}/{idx_name}", info.sha))
            .send()
            .await
            .context("Falha ao obter índice safetensors")?
            .error_for_status()?;
        let mut stream = resp.bytes_stream();
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if bytes.len().saturating_add(chunk.len()) > 16 * 1024 * 1024 {
                bail!("Índice safetensors excede o limite de tamanho");
            }
            bytes.extend_from_slice(&chunk);
        }
        let index: Value = serde_json::from_slice(&bytes).context("Índice safetensors inválido")?;
        Some(index_shards(&index)?)
    } else {
        None
    };
    let mut inspection = build_inspection(repo_id, info, &config, shards.as_deref());
    if inspection.supported {
        if let Err(error) = tensx_model::validation::validate_config(&config) {
            inspection.supported = false;
            inspection.reason = Some(format!("Configuração incompatível com o executor: {error}"));
        }
    }
    Ok(inspection)
}

fn index_shards(index: &Value) -> Result<Vec<String>> {
    let map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .context("Índice safetensors sem weight_map")?;
    if map.is_empty() {
        bail!("Índice safetensors vazio");
    }
    let mut shards = std::collections::BTreeSet::new();
    for value in map.values() {
        let name = value.as_str().context("Nome de shard inválido")?;
        if !is_checkpoint_file(name) || !name.ends_with(".safetensors") {
            bail!("Caminho de shard inválido");
        }
        shards.insert(name.to_string());
    }
    Ok(shards.into_iter().collect())
}

fn is_checkpoint_file(name: &str) -> bool {
    if name == "tokenizer-compat/tokenizer.json" {
        return true;
    }
    // Apenas arquivos na raiz, sem caminhos executáveis ou travessia de diretórios.
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.starts_with('.')
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
    {
        return false;
    }
    name.ends_with(".safetensors")
        || matches!(
            name,
            "config.json"
                | "params.json"
                | "model.safetensors.index.json"
                | "consolidated.safetensors.index.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "tiktoken.model"
                | "tekken.json"
                | "special_tokens_map.json"
                | "generation_config.json"
                | "added_tokens.json"
                | "vocab.json"
                | "merges.txt"
                | "tokenizer.model"
                | "chat_template.jinja"
                | "LICENSE"
                | "LICENSE.md"
                | "README.md"
        )
}

fn build_inspection(
    repo_id: &str,
    info: ModelInfo,
    config: &Value,
    shards: Option<&[String]>,
) -> HubInspection {
    let model_type = model_type(Some(config));
    let quantized = config
        .get("quantization_config")
        .is_some_and(|v| !v.is_null())
        || config.get("quantization").is_some_and(|v| !v.is_null())
        || info.safetensors.as_ref().is_some_and(|s| {
            s.parameters.keys().any(|d| {
                let dtype = d.to_ascii_uppercase();
                dtype.starts_with("F8")
                    || dtype.starts_with("F4")
                    || dtype.starts_with("F6")
                    || matches!(dtype.as_str(), "U8" | "I8" | "I4" | "U4")
            })
        });
    let dtypes: Vec<String> = info
        .safetensors
        .as_ref()
        .map(|s| s.parameters.keys().cloned().collect())
        .unwrap_or_default();
    let has_tokenizer = info.siblings.iter().any(|f| {
        matches!(
            f.rfilename.as_str(),
            "tokenizer.json" | "tokenizer-compat/tokenizer.json" | "tiktoken.model" | "tekken.json"
        )
    });
    // O índice escolhe os shards. Alguns repositórios incluem uma cópia consolidada.
    let weights: std::collections::BTreeSet<String> = match shards {
        Some(names) => names.iter().cloned().collect(),
        None => {
            let candidates: Vec<_> = info
                .siblings
                .iter()
                .map(|f| f.rfilename.clone())
                .filter(|name| name.ends_with(".safetensors") && is_checkpoint_file(name))
                .collect();
            if candidates.len() == 1 {
                candidates.into_iter().collect()
            } else {
                std::collections::BTreeSet::new()
            }
        }
    };
    let has_weights = !weights.is_empty()
        && weights
            .iter()
            .all(|name| info.siblings.iter().any(|f| f.rfilename == *name));
    let files: Vec<_> = info
        .siblings
        .into_iter()
        .filter(|f| {
            is_checkpoint_file(&f.rfilename)
                && (!f.rfilename.ends_with(".safetensors")
                    || weights.contains(f.rfilename.as_str()))
        })
        .map(|f| HubFile {
            name: f.rfilename,
            size: f.size.or_else(|| f.lfs.as_ref().and_then(|v| v.size)),
            sha256: f.lfs.and_then(|v| v.sha256),
        })
        .collect();
    let size_bytes = files
        .iter()
        .try_fold(0u64, |sum, f| sum.checked_add(f.size?));
    let estimated_weight_bytes = if has_weights {
        files
            .iter()
            .filter(|f| f.name.ends_with(".safetensors"))
            .try_fold(0u64, |sum, f| sum.checked_add(f.size?))
    } else {
        None
    };
    // Reserva estimada para origem, pacote TensX e temporários.
    let estimated_disk_bytes = size_bytes
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_add(1024 * 1024 * 1024));
    let arch = model_type
        .as_deref()
        .and_then(tensx_architectures::find);
    let allows_native_quant = arch.is_some_and(|a| a.accepts_native_quantization());
    let reason = if model_type.is_none() {
        Some("config.json sem model_type reconhecível.".to_string())
    } else if arch.is_none() {
        Some("Arquitetura sem executor TensX registrado.".to_string())
    } else if quantized && !allows_native_quant {
        Some(
            "Checkpoint com quantização detectada. O fluxo BF16 não aceita esta variante."
                .to_string(),
        )
    } else if !has_weights {
        Some("Nenhum checkpoint safetensors encontrado.".to_string())
    } else if !has_tokenizer {
        Some("tokenizer.json, tiktoken.model ou tekken.json não encontrado.".to_string())
    } else if !allows_native_quant && !dtypes.iter().any(|d| d.eq_ignore_ascii_case("BF16")) {
        Some("Não foi possível confirmar pesos BF16 nos metadados do checkpoint.".to_string())
    } else {
        None
    };
    HubInspection {
        repo_id: repo_id.to_string(),
        revision: info.sha,
        model_type,
        supported: reason.is_none(),
        reason,
        files,
        size_bytes,
        estimated_disk_bytes,
        estimated_weight_bytes,
        dtypes,
        quantized,
        has_tokenizer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_ids_and_revisions() {
        assert!(validate_repo_id("openai/gpt-oss-20b").is_ok());
        for id in [
            "../x",
            "foo/../bar",
            "foo/bar?x",
            "foo/bar%2f",
            "foo",
            "/bar",
            "foo\\bar",
        ] {
            assert!(validate_repo_id(id).is_err(), "{id}");
        }
        assert!(validate_revision(&"a".repeat(40)).is_ok());
        assert!(validate_revision("main").is_err());
    }

    #[test]
    fn inspection_requires_supported_architecture_and_nonquantized_weights() {
        let make_info = || ModelInfo {
            sha: "a".repeat(40),
            siblings: [
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "../evil.safetensors",
            ]
            .iter()
            .map(|s| Sibling {
                rfilename: s.to_string(),
                size: Some(10),
                lfs: None,
            })
            .collect(),
            safetensors: Some(SafeMetadata {
                parameters: BTreeMap::from([("BF16".to_string(), 10)]),
            }),
        };
        let result = build_inspection(
            "test/model",
            make_info(),
            &serde_json::json!({"model_type":"mistral3"}),
            None,
        );
        assert!(result.supported);
        assert_eq!(result.size_bytes, Some(30));
        let result = build_inspection(
            "test/model",
            make_info(),
            &serde_json::json!({"model_type":"mistral3","quantization_config":{"method":"mxfp4"}}),
            None,
        );
        assert!(!result.supported && result.quantized);
        let result = build_inspection(
            "test/model",
            make_info(),
            &serde_json::json!({"model_type":"gpt_oss"}),
            None,
        );
        assert!(!result.supported);
    }

    #[test]
    fn index_rejects_unsafe_paths_and_selects_only_referenced_shards() {
        assert!(
            index_shards(&serde_json::json!({"weight_map":{"x":"../escape.safetensors"}})).is_err()
        );
        assert!(
            index_shards(&serde_json::json!({"weight_map":{"x":"C:evil.safetensors"}})).is_err()
        );
        let names = index_shards(&serde_json::json!({"weight_map":{"x":"model-1.safetensors","y":"model-1.safetensors"}})).unwrap();
        assert_eq!(names, ["model-1.safetensors"]);
        let info = ModelInfo {
            sha: "a".repeat(40),
            siblings: [
                "model-1.safetensors",
                "consolidated.safetensors",
                "tokenizer-compat/tokenizer.json",
            ]
            .iter()
            .map(|s| Sibling {
                rfilename: s.to_string(),
                size: Some(10),
                lfs: None,
            })
            .collect(),
            safetensors: Some(SafeMetadata {
                parameters: BTreeMap::from([("BF16".to_string(), 10)]),
            }),
        };
        let result = build_inspection(
            "test/model",
            info,
            &serde_json::json!({"model_type":"qwen4_moe"}),
            Some(&names),
        );
        assert!(result.supported);
        assert_eq!(result.files.len(), 2);
        assert_eq!(result.estimated_weight_bytes, Some(10));
        assert_eq!(result.estimated_disk_bytes, Some(60 + 1024 * 1024 * 1024));
    }

    #[test]
    fn inspection_accepts_mistral5_native_params_tekken_and_mxfp4() {
        let info = ModelInfo {
            sha: "b".repeat(40),
            siblings: [
                "params.json",
                "tekken.json",
                "consolidated.safetensors.index.json",
                "consolidated-00001-of-00001.safetensors",
            ]
            .iter()
            .map(|s| Sibling {
                rfilename: s.to_string(),
                size: Some(100),
                lfs: None,
            })
            .collect(),
            safetensors: Some(SafeMetadata {
                parameters: BTreeMap::from([("BF16".to_string(), 100), ("U8".to_string(), 1000)]),
            }),
        };
        let params = serde_json::json!({
            "hybrid_layer_pattern": "M-M*",
            "gdp": {"n_qk_heads": 24},
            "residual": {"wide_residual": {"num_residuals": 3}},
            "moe": {"num_experts": 512},
            "quantization": {"qformat_weight": "fp8_e4m3"}
        });
        let result = build_inspection(
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            info,
            &params,
            Some(&["consolidated-00001-of-00001.safetensors".to_string()]),
        );
        assert!(result.supported, "reason={:?}", result.reason);
        assert_eq!(result.model_type.as_deref(), Some("mistral_large5"));
        assert!(result.has_tokenizer);
        assert!(result.quantized);
    }
}

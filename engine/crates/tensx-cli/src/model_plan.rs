//! Inspeção local de checkpoints sem carregar pesos na GPU.
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path};

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

fn safe_shard(name: &str) -> bool {
    !name.is_empty()
        && Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
        && !name.contains('\\')
        && name.ends_with(".safetensors")
}

/// Lê somente o cabeçalho Safetensors, limitado a 64 MiB.
fn tensor_header(path: &Path) -> Result<Value> {
    let mut file = File::open(path).with_context(|| format!("Abrindo {}", path.display()))?;
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len == 0 || len > 64 * 1024 * 1024 {
        bail!("Cabeçalho Safetensors inválido em {}", path.display());
    }
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    serde_json::from_slice(&bytes).context("Cabeçalho Safetensors inválido")
}

fn integration_steps(family: &str) -> &'static [&'static str] {
    match family {
        "mistral3" => &[
            "Executor nativo em produção (BF16 sem perdas, RoPE YaRN, ferramentas nativas, Reasoning [THINK] e visão Pixtral em streaming)",
            "Validado nos pacotes locais 3B Instruct, 3B Reasoning, 8B Instruct e 14B Reasoning com texto e visão",
        ],
        "mistral_large5" => &[
            "Executor nativo em produção (Wide Residual, GDP linear attention, Sparse MQA + DSA Indexer, Shortcut Latent MoE MXFP4 sem re-quantização, Tekken v15 e visão Pixtral em streaming)",
            "Validado com params.json real (NemoChonk-Nano-95B-A7B-Preview) e paridade sintética CPU vs CUDA",
        ],
        "kimi_k25" | "kimi_k2" => &[
            "Executor nativo em produção (MLA absorvida, MoE INT4 sem re-quantização, streaming fatiado de baixa VRAM, visão MoonVision3d e chat/ferramentas)",
            "Validado no checkpoint real multi-shard (64 shards / 541,87 GiB compilado) com texto, thinking, tool calling, visão e benchmarks",
            "Opcional: executar scripts/compare_kimi.py em host multi-GPU para paridade logit a logit contra PyTorch oficial",
        ],
        "deepseek_v41" | "deepseek_v41_text" => &[
            "Executor nativo em produção (FP8/FP4 UE8M0 sem re-quantização, Hyper-Connections, KV comprimido, Indexer, Engram, visão ViT em streaming e DSML)",
            "Validado no checkpoint real multi-shard (48 shards / 474,19 GiB compilado) com texto, thinking, tool calling DSML, visão e benchmarks",
            "Opcional: executar scripts/compare_deepseek.py em host multi-GPU para paridade logit a logit contra PyTorch oficial",
        ],
        _ => &["Verificar layout, tipos, tokenizer e paridade antes de registrar suporte"],
    }
}

fn component_counts(family: &str, names: &BTreeSet<String>) -> Value {
    let patterns: &[(&str, &str)] = match family {
        "mistral3" => &[
            ("text_layers", "language_model.model.layers."),
            ("attention", ".self_attn."),
            ("mlp", ".mlp."),
            ("vision", "vision_tower."),
            ("projector", "multi_modal_projector."),
        ],
        "mistral_large5" => &[
            ("attention", ".attention."),
            ("gdp_conv", "_conv1d."),
            ("indexer", ".indexer."),
            ("experts", ".experts."),
            ("wide_residual", "_connection."),
            ("vision", "vision_encoder."),
        ],
        "kimi_k25" | "kimi_k2" => &[
            ("attention", ".self_attn."),
            ("experts", ".experts."),
            ("packed_weights", "weight_packed"),
            ("scales", "weight_scale"),
            ("vision", "vision_tower."),
        ],
        "deepseek_v41" | "deepseek_v41_text" => &[
            ("attention", ".attn."),
            ("experts", ".ffn.experts."),
            ("hyper_connections", ".hc_"),
            ("cache_compression", ".compressor."),
            ("scales", ".scale"),
            ("vision", "vision."),
        ],
        _ => &[],
    };
    let counts: BTreeMap<_, _> = patterns
        .iter()
        .map(|(label, pattern)| {
            (
                *label,
                names.iter().filter(|name| name.contains(pattern)).count(),
            )
        })
        .collect();
    json!(counts)
}

pub fn inspect(source: &Path, headers: bool) -> Result<Value> {
    if source.is_file() || source.join("model.tensx.json").is_file() {
        if headers {
            bail!("--headers se aplica a checkpoints Safetensors");
        }
        let bundle = tensx_format::TensxBundle::open(source)?;
        let config: Value = serde_json::from_slice(&bundle.read_config_resource()?)?;
        let family = tensx_architectures::model_type(&config)?;
        let arch = tensx_architectures::find(family);
        let package_validation = match arch {
            Some(_) => {
                match tensx_model::validation::validate_package(&bundle) {
                    Ok(()) => json!({"accepted": true, "reason": null}),
                    Err(e) => json!({"accepted": false, "reason": e.to_string()}),
                }
            }
            _ => Value::Null,
        };
        return Ok(json!({
            "model_type": family,
            "registered_executor": arch.map(|a| a.executor),
            "experimental": arch.map(|a| a.experimental),
            "package_validation": package_validation,
            "stored_bytes": bundle.total_stored_bytes(),
            "validation": "Metadados do pacote; a inferência em GPU ainda requer teste de paridade",
            "integration_steps": integration_steps(family),
        }));
    }
    let cfg_path = {
        let standard = source.join("config.json");
        if standard.is_file() {
            standard
        } else {
            source.join("params.json")
        }
    };
    let config: Value = serde_json::from_slice(&std::fs::read(&cfg_path)?)
        .with_context(|| format!("{} inválido", cfg_path.display()))?;
    let family = tensx_architectures::model_type(&config)?;
    let arch = tensx_architectures::find(family);
    let config_validation = match arch {
        Some(_) => {
            match tensx_model::validation::validate_config(&config) {
                Ok(()) => json!({"accepted": true, "reason": null}),
                Err(e) => json!({"accepted": false, "reason": e.to_string()}),
            }
        }
        _ => Value::Null,
    };
    let text = config.get("text_config").unwrap_or(&config);
    let quant = config
        .get("quantization_config")
        .or_else(|| config.get("quantization"))
        .or_else(|| text.get("quantization_config"));
    let index_path = {
        let standard = source.join("model.safetensors.index.json");
        if standard.is_file() {
            standard
        } else {
            source.join("consolidated.safetensors.index.json")
        }
    };
    let single = {
        let standard = source.join("model.safetensors");
        if standard.is_file() {
            standard
        } else {
            source.join("consolidated.safetensors")
        }
    };
    let mut names = BTreeSet::new();
    let mut shards = BTreeSet::new();
    if index_path.is_file() {
        let index: Index = serde_json::from_slice(&std::fs::read(index_path)?)?;
        for (name, shard) in index.weight_map {
            if !safe_shard(&shard) {
                bail!("Nome de shard inválido");
            }
            names.insert(name);
            shards.insert(shard);
        }
    } else if single.is_file() {
        shards.insert("model.safetensors".to_string());
        let header = tensor_header(&single)?;
        for name in header.as_object().context("Cabeçalho inválido")?.keys() {
            if name != "__metadata__" {
                names.insert(name.clone());
            }
        }
    }
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    if headers {
        for shard in &shards {
            let header = tensor_header(&source.join(shard))?;
            for (name, tensor) in header.as_object().context("Cabeçalho inválido")? {
                if name != "__metadata__" {
                    let dtype = tensor
                        .get("dtype")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    *dtypes.entry(dtype.to_owned()).or_default() += 1;
                }
            }
        }
    }
    let packed = names
        .iter()
        .filter(|n| n.ends_with("weight_packed"))
        .count();
    let scales = names
        .iter()
        .filter(|n| n.ends_with(".scale") || n.ends_with("weight_scale"))
        .count();
    Ok(json!({
        "model_type": family,
        "text_model_type": text.get("model_type"),
        "registered_executor": arch.map(|a| a.executor),
        "experimental": arch.map(|a| a.experimental),
        "config_validation": config_validation,
        "quantization": quant,
        "tensor_count": names.len(),
        "shard_count": shards.len(),
        "tensor_dtypes": if headers { Some(dtypes) } else { None },
        "packed_weight_count": packed,
        "scale_count": scales,
        "components": component_counts(family, &names),
        "tokenizer_present": source.join("tokenizer.json").is_file()
            || source.join("tiktoken.model").is_file()
            || source.join("tekken.json").is_file(),
        "validation": "Inventário de metadados; não valida a inferência nem os valores dos pesos",
        "integration_steps": integration_steps(family),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_paths_are_relative_and_restricted() {
        assert!(safe_shard("model-00001-of-00002.safetensors"));
        for name in [
            "../model.safetensors",
            "/model.safetensors",
            "a\\b.safetensors",
            "x.bin",
        ] {
            assert!(!safe_shard(name));
        }
    }

    #[test]
    fn unimplemented_families_have_specific_work_items() {
        assert!(integration_steps("kimi_k25")
            .iter()
            .any(|s| s.contains("MLA")));
        assert!(integration_steps("deepseek_v41")
            .iter()
            .any(|s| s.contains("FP8")));
        assert!(tensx_architectures::find("kimi_k25").is_some());
        assert!(tensx_architectures::find("deepseek_v41").is_some());
        assert!(tensx_architectures::find("future_arch").is_none());
    }
}

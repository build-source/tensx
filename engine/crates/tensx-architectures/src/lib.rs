//! Registro compartilhado de arquiteturas com executor nativo disponível.
//! A identidade vem do config.json. Nomes de repositórios não definem a arquitetura.
use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::Value;

/// Chaves internas dos executores. Adicionar uma variante exige tratar o despacho no motor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Executor {
    Qwen3,
    Qwen4Moe,
    Mistral3Text,
    Mistral5,
    KimiK25,
    DeepseekV41,
}

/// Protocolo de mensagens e ferramentas usado pelo servidor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatFormat {
    Qwen3,
    Qwen4,
    Mistral3,
    Mistral5,
    KimiK25,
    DeepseekV41,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Capabilities {
    pub text: bool,
    /// A família oferece visão. O pacote precisa conter os pesos visuais.
    pub vision: bool,
    pub tools: bool,
    pub thinking: bool,
    pub moe: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Architecture {
    /// Valor exato de `model_type` no config.json.
    pub model_type: &'static str,
    pub name: &'static str,
    pub executor: Executor,
    pub chat_format: ChatFormat,
    /// Tensor que confirma a presença do codificador visual no pacote.
    pub vision_tensor: Option<&'static str>,
    /// Exige validação adicional antes de uso em produção.
    pub experimental: bool,
    pub capabilities: Capabilities,
}

impl Architecture {
    /// Indica se o executor lê formatos nativos de baixa precisão (INT4/FP4/FP8)
    /// diretamente do checkpoint oficial, sem converter nem reaplicar quantização.
    pub fn accepts_native_quantization(&self) -> bool {
        matches!(
            self.executor,
            Executor::Mistral5 | Executor::KimiK25 | Executor::DeepseekV41
        )
    }
}

const REGISTRY: &[Architecture] = &[
    Architecture {
        model_type: "qwen3",
        name: "Qwen3",
        executor: Executor::Qwen3,
        chat_format: ChatFormat::Qwen3,
        vision_tensor: None,
        experimental: false,
        capabilities: Capabilities {
            text: true,
            vision: false,
            tools: true,
            thinking: true,
            moe: false,
        },
    },
    Architecture {
        model_type: "qwen4_moe",
        name: "Qwen4 MoE",
        executor: Executor::Qwen4Moe,
        chat_format: ChatFormat::Qwen4,
        vision_tensor: Some("model.visual.patch_embed.proj.weight"),
        experimental: false,
        capabilities: Capabilities {
            text: true,
            vision: true,
            tools: true,
            thinking: true,
            moe: true,
        },
    },
    Architecture {
        model_type: "mistral3",
        name: "Ministral 3 BF16",
        executor: Executor::Mistral3Text,
        chat_format: ChatFormat::Mistral3,
        vision_tensor: Some("vision_tower.patch_conv.weight"),
        experimental: false,
        capabilities: Capabilities {
            text: true,
            vision: true,
            tools: true,
            thinking: false,
            moe: false,
        },
    },
    Architecture {
        model_type: "mistral_large5",
        name: "Mistral 5 MoE (NemoChonk)",
        executor: Executor::Mistral5,
        chat_format: ChatFormat::Mistral5,
        vision_tensor: Some("vision_encoder.patch_conv.weight"),
        experimental: false,
        capabilities: Capabilities {
            text: true,
            vision: true,
            tools: true,
            thinking: true,
            moe: true,
        },
    },
    Architecture {
        model_type: "kimi_k25",
        name: "Kimi K2.5/K2.6 MoE",
        executor: Executor::KimiK25,
        chat_format: ChatFormat::KimiK25,
        vision_tensor: Some("vision_tower.patch_embed.proj.weight"),
        experimental: false,
        capabilities: Capabilities {
            text: true,
            vision: true,
            tools: true,
            thinking: true,
            moe: true,
        },
    },
    Architecture {
        model_type: "deepseek_v41",
        name: "DeepSeek V4.1 MoE",
        executor: Executor::DeepseekV41,
        chat_format: ChatFormat::DeepseekV41,
        vision_tensor: Some("vision.patch_embed.proj.weight"),
        experimental: false,
        capabilities: Capabilities {
            text: true,
            vision: true,
            tools: true,
            thinking: true,
            moe: true,
        },
    },
];

pub fn all() -> &'static [Architecture] {
    REGISTRY
}

pub fn find(model_type: &str) -> Option<&'static Architecture> {
    REGISTRY.iter().find(|a| a.model_type == model_type)
}

/// Visão só é anunciada quando a família e o pacote fornecem o codificador.
pub fn has_vision(model_type: &str, has_tensor: impl FnOnce(&str) -> bool) -> bool {
    find(model_type)
        .is_some_and(|arch| arch.capabilities.vision && arch.vision_tensor.is_some_and(has_tensor))
}

/// Ausência ou tipo inválido é um erro de configuração. Um tipo desconhecido permanece identificável.
pub fn model_type(config: &Value) -> Result<&str> {
    if let Some(value) = config.get("model_type") {
        if !value.is_null() {
            let value = value
                .as_str()
                .context("config.json sem model_type válido")?;
            if value.is_empty() || value.trim() != value || value.len() > 128 {
                bail!("model_type inválido no config.json");
            }
            return Ok(value);
        }
    }
    // Detecção nativa do params.json do Mistral 5 (NemoChonk), que não inclui `model_type`.
    let has_hybrid_pattern = config
        .get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    let has_gdp = config.get("gdp").is_some_and(Value::is_object);
    let has_wide_residual = config
        .get("residual")
        .and_then(|r| r.get("wide_residual"))
        .is_some_and(Value::is_object);
    let has_moe = config.get("moe").is_some_and(Value::is_object);
    if has_hybrid_pattern && has_gdp && has_wide_residual && has_moe {
        return Ok("mistral_large5");
    }
    bail!("config.json sem model_type válido")
}

#[derive(Debug, Serialize)]
pub struct Compatibility<'a> {
    pub model_type: &'a str,
    pub supported: bool,
    pub architecture: Option<&'static Architecture>,
    pub reason: Option<&'static str>,
}

pub fn inspect_config(config: &Value) -> Result<Compatibility<'_>> {
    let model_type = model_type(config)?;
    let architecture = find(model_type);
    Ok(Compatibility {
        model_type,
        supported: architecture.is_some(),
        architecture,
        reason: if architecture.is_none() {
            Some("Arquitetura sem executor nativo registrado")
        } else {
            None
        },
    })
}

pub fn require(model_type: &str) -> Result<&'static Architecture> {
    find(model_type).with_context(|| format!(
        "Arquitetura '{model_type}' sem executor nativo registrado. O pacote pode ser inspecionado e verificado."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashSet;

    #[test]
    fn registry_has_unique_ids() {
        let mut ids = HashSet::new();
        for arch in all() {
            assert!(ids.insert(arch.model_type));
            assert!(arch.capabilities.text);
            assert_eq!(arch.capabilities.vision, arch.vision_tensor.is_some());
        }
        assert_eq!(all().len(), 6);
        assert!(!find("qwen3").unwrap().accepts_native_quantization());
        assert!(!find("qwen4_moe").unwrap().accepts_native_quantization());
        assert!(!find("mistral3").unwrap().accepts_native_quantization());
        assert!(find("mistral_large5").unwrap().accepts_native_quantization());
        assert!(find("kimi_k25").unwrap().accepts_native_quantization());
        assert!(find("deepseek_v41").unwrap().accepts_native_quantization());
    }

    #[test]
    fn detects_supported_unknown_and_invalid_configs() {
        let supported_config = json!({"model_type":"qwen4_moe"});
        let supported = inspect_config(&supported_config).unwrap();
        assert!(supported.supported);
        assert!(supported.architecture.unwrap().capabilities.vision);
        let unknown_config = json!({"model_type":"future_model"});
        let unknown = inspect_config(&unknown_config).unwrap();
        assert!(!unknown.supported);
        assert!(unknown.reason.is_some());
        assert!(require("future_model").is_err());
        for invalid in [
            json!({}),
            json!({"model_type":null}),
            json!({"model_type":" "}),
        ] {
            assert!(inspect_config(&invalid).is_err());
        }
    }

    #[test]
    fn vision_requires_a_registered_family_and_its_tensor() {
        assert!(has_vision("qwen4_moe", |name| name
            == "model.visual.patch_embed.proj.weight"));
        assert!(!has_vision("qwen4_moe", |_| false));
        assert!(!has_vision("qwen3", |_| true));
        assert!(!has_vision("unknown", |_| true));
        assert!(has_vision("kimi_k25", |name| name
            == "vision_tower.patch_embed.proj.weight"));
        assert!(!has_vision("kimi_k25", |_| false));
        assert!(has_vision("deepseek_v41", |name| name
            == "vision.patch_embed.proj.weight"));
        assert!(!has_vision("deepseek_v41", |_| false));
        assert!(has_vision("mistral3", |name| name
            == "vision_tower.patch_conv.weight"));
        assert!(!has_vision("mistral3", |_| false));
        assert!(has_vision("mistral_large5", |name| name
            == "vision_encoder.patch_conv.weight"));
        assert!(!has_vision("mistral_large5", |_| false));
    }

    #[test]
    fn detects_mistral5_native_params_json() {
        let params = json!({
            "hybrid_layer_pattern": "M-M*",
            "gdp": {"n_qk_heads": 24},
            "residual": {"wide_residual": {"num_residuals": 3}},
            "moe": {"num_experts": 512}
        });
        assert_eq!(model_type(&params).unwrap(), "mistral_large5");
        let compat = inspect_config(&params).unwrap();
        assert!(compat.supported);
        assert_eq!(compat.architecture.unwrap().executor, Executor::Mistral5);
        assert!(compat.architecture.unwrap().capabilities.vision);
        assert!(compat.architecture.unwrap().capabilities.thinking);
        assert!(compat.architecture.unwrap().capabilities.moe);
        assert!(compat.architecture.unwrap().accepts_native_quantization());
        // Missing one required field should fail
        let incomplete = json!({
            "hybrid_layer_pattern": "M-M*",
            "gdp": {"n_qk_heads": 24}
        });
        assert!(model_type(&incomplete).is_err());
    }
}

//! Validação de metadados dos pacotes exigidos pelos executores nativos.
use crate::{qwen4::Qwen4RootConfig, Qwen3Config};
use anyhow::{ensure, Context, Result};
use tensx_architectures::Executor;
use tensx_format::TensxBundle;

fn tensor(bundle: &TensxBundle, name: &str, shape: &[usize], wxe: bool) -> Result<()> {
    let seg = bundle
        .segment(name)
        .with_context(|| format!("Tensor ausente: {name}"))?;
    ensure!(seg.dtype.as_deref() == Some("BF16"), "{name} exige BF16");
    ensure!(
        seg.shape.as_deref() == Some(shape),
        "Dimensões incompatíveis em {name}"
    );
    if wxe {
        let words = shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .context("Dimensões excedem o limite")?;
        ensure!(
            seg.codec == "exponent3" && words % 256 == 0,
            "{name} exige codec WXE1 alinhado"
        );
    }
    Ok(())
}

fn validate_dense_config(cfg: &Qwen3Config) -> Result<()> {
    ensure!(
        cfg.hidden_size > 0
            && cfg.intermediate_size > 0
            && cfg.vocab_size > 0
            && cfg.num_hidden_layers > 0
            && cfg.num_hidden_layers <= 512
            && cfg.num_attention_heads > 0
            && cfg.num_key_value_heads > 0
            && cfg.num_attention_heads % cfg.num_key_value_heads == 0
            && cfg.head_dim % 2 == 0
            && cfg.head_dim > 0,
        "Configuração Qwen3 inválida"
    );
    ensure!(
        cfg.rms_norm_eps.is_finite()
            && cfg.rms_norm_eps > 0.0
            && cfg.rope_theta.is_finite()
            && cfg.rope_theta > 0.0,
        "Parâmetros Qwen3 inválidos"
    );
    cfg.num_attention_heads
        .checked_mul(cfg.head_dim)
        .context("Dimensão Q inválida")?;
    cfg.num_key_value_heads
        .checked_mul(cfg.head_dim)
        .context("Dimensão KV inválida")?;
    Ok(())
}

fn dense(bundle: &TensxBundle, cfg: Qwen3Config) -> Result<()> {
    let h = cfg.hidden_size;
    let m = cfg.intermediate_size;
    validate_dense_config(&cfg)?;
    let q = cfg
        .num_attention_heads
        .checked_mul(cfg.head_dim)
        .context("Dimensão Q inválida")?;
    let kv = cfg
        .num_key_value_heads
        .checked_mul(cfg.head_dim)
        .context("Dimensão KV inválida")?;
    tensor(
        bundle,
        "model.embed_tokens.weight",
        &[cfg.vocab_size, h],
        true,
    )?;
    if !cfg.tie_word_embeddings {
        tensor(bundle, "lm_head.weight", &[cfg.vocab_size, h], true)?;
    }
    tensor(bundle, "model.norm.weight", &[h], false)?;
    for layer in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        for (suffix, shape, wxe) in [
            ("input_layernorm.weight", vec![h], false),
            ("post_attention_layernorm.weight", vec![h], false),
            ("self_attn.q_norm.weight", vec![cfg.head_dim], false),
            ("self_attn.k_norm.weight", vec![cfg.head_dim], false),
            ("self_attn.q_proj.weight", vec![q, h], true),
            ("self_attn.k_proj.weight", vec![kv, h], true),
            ("self_attn.v_proj.weight", vec![kv, h], true),
            ("self_attn.o_proj.weight", vec![h, q], true),
            ("mlp.gate_proj.weight", vec![m, h], true),
            ("mlp.up_proj.weight", vec![m, h], true),
            ("mlp.down_proj.weight", vec![h, m], true),
        ] {
            tensor(bundle, &format!("{p}.{suffix}"), &shape, wxe)?;
        }
    }
    Ok(())
}

fn validate_qwen4_config(cfg: &Qwen4RootConfig) -> Result<()> {
    let c = &cfg.text_config;
    ensure!(
        c.num_hidden_layers > 0
            && c.num_hidden_layers <= 512
            && c.layer_types.len() == c.num_hidden_layers
            && c.hidden_size > 0
            && c.vocab_size > 0
            && c.num_experts > 0
            && c.num_experts_per_tok > 0
            && c.num_experts_per_tok <= c.num_experts
            && c.num_attention_heads > 0
            && c.num_key_value_heads > 0
            && c.num_attention_heads % c.num_key_value_heads == 0
            && c.head_dim > 0
            && c.linear_key_head_dim > 0
            && c.linear_num_key_heads > 0
            && c.linear_num_value_heads > 0
            && c.linear_value_head_dim > 0
            && c.moe_intermediate_size > 0
            && c.linear_conv_kernel_dim > 0
            && c.ple_conv_kernel_size > 0
            && c.ngram_size > 1
            && c.heads_per_ngram > 0
            && c.split_ngram_parts > 0
            && c.split_ngram_parts <= 4096
            && c.ple_layer_ids
                .iter()
                .all(|id| *id > 0 && *id <= c.num_hidden_layers)
            && c.layer_types
                .iter()
                .all(|t| matches!(t.as_str(), "linear_attention" | "full_attention")),
        "Configuração Qwen4 inválida"
    );
    let ngram_heads = (c.ngram_size - 1)
        .checked_mul(c.heads_per_ngram)
        .context("Dimensões PLE excedem o limite")?;
    ensure!(
        c.ple_embed_dim > 0 && c.ple_embed_dim % ngram_heads == 0,
        "Dimensões PLE incompatíveis"
    );
    Ok(())
}

fn qwen4(bundle: &TensxBundle, cfg: Qwen4RootConfig) -> Result<()> {
    validate_qwen4_config(&cfg)?;
    let c = cfg.text_config;
    let present = |name: &str| -> Result<()> {
        bundle
            .segment(name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        Ok(())
    };
    let linear = |name: &str| -> Result<()> {
        let seg = bundle
            .segment(name)
            .with_context(|| format!("Tensor ausente: {name}"))?;
        ensure!(
            seg.dtype.as_deref() == Some("BF16")
                && seg.shape.as_ref().is_some_and(|s| s.len() == 2),
            "Matriz Qwen4 inválida: {name}"
        );
        Ok(())
    };
    let hyper = |prefix: &str, inject: bool| -> Result<()> {
        present(&format!("{prefix}.hc_norm.weight"))?;
        linear(&format!("{prefix}.input_mix_weight_down.weight"))?;
        linear(&format!("{prefix}.input_mix_weight_up.weight"))?;
        if inject {
            linear(&format!("{prefix}.block_inject_weight.weight"))?;
        }
        Ok(())
    };
    tensor(
        bundle,
        "model.language_model.embed_tokens.weight",
        &[c.vocab_size, c.hidden_size],
        true,
    )?;
    tensor(
        bundle,
        "lm_head.weight",
        &[c.vocab_size, c.hidden_size],
        false,
    )?;
    hyper("model.language_model.hyper_connection_mixer", false)?;
    for layer in 0..c.num_hidden_layers {
        let layer_prefix = format!("model.language_model.layers.{layer}");
        hyper(&format!("{layer_prefix}.attn_hyper_connection"), true)?;
        hyper(&format!("{layer_prefix}.mlp_hyper_connection"), true)?;
        for suffix in [
            "mlp.gate.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert_gate.weight",
        ] {
            linear(&format!("{layer_prefix}.{suffix}"))?;
        }
        let attention = match c.layer_types[layer].as_str() {
            "linear_attention" => &[
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
                "linear_attn.out_proj.weight",
            ][..],
            _ => &[
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ][..],
        };
        for suffix in attention {
            present(&format!("{layer_prefix}.{suffix}"))?;
        }
        if c.ple_layer_ids.contains(&(layer + 1)) {
            for suffix in [
                "key_proj.weight",
                "value_proj.weight",
                "norm_key.weight",
                "norm_query.weight",
                "norm_conv.weight",
                "conv1d.weight",
                "ple_embedding.layer_multipliers",
                "ple_embedding.ngram_heads_vocab_sizes",
                "ple_embedding.ngram_heads_offsets",
            ] {
                present(&format!("{layer_prefix}.ple.{suffix}"))?;
            }
            for shard in 0..c.split_ngram_parts {
                present(&format!(
                    "{layer_prefix}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
                ))?;
            }
        }
        let p = format!("{layer_prefix}.mlp.experts");
        let twice = c
            .moe_intermediate_size
            .checked_mul(2)
            .context("Dimensão MoE inválida")?;
        tensor(
            bundle,
            &format!("{p}.gate_up_proj"),
            &[c.num_experts, twice, c.hidden_size],
            true,
        )?;
        tensor(
            bundle,
            &format!("{p}.down_proj"),
            &[c.num_experts, c.hidden_size, c.moe_intermediate_size],
            true,
        )?;
    }
    // O carregador também valida os detalhes dos módulos opcionais, como MTP e visão.
    Ok(())
}

/// Valida os parâmetros da arquitetura antes de baixar ou compilar os pesos.
pub fn validate_config(config: &serde_json::Value) -> Result<()> {
    let arch = tensx_architectures::require(tensx_architectures::model_type(config)?)?;
    match arch.executor {
        Executor::Mistral3Text => crate::ministral::validate_config(&serde_json::to_vec(config)?),
        Executor::Mistral5 => crate::mistral5::validate_config(&serde_json::to_vec(config)?),
        Executor::Qwen3 => validate_dense_config(
            &serde_json::from_value(config.clone()).context("Configuração Qwen3 inválida")?,
        ),
        Executor::Qwen4Moe => validate_qwen4_config(
            &serde_json::from_value(config.clone()).context("Configuração Qwen4 inválida")?,
        ),
        Executor::KimiK25 => crate::kimi::validate_config(&serde_json::to_vec(config)?),
        Executor::DeepseekV41 => crate::deepseek::validate_config(&serde_json::to_vec(config)?),
    }
}

/// Valida o layout do pacote sem inicializar CUDA ou carregar os pesos na GPU.
/// O executor é determinado pelo config.json do próprio pacote.
pub fn validate_package(bundle: &TensxBundle) -> Result<()> {
    let bytes = bundle.read_config_resource()?;
    let config: serde_json::Value =
        serde_json::from_slice(&bytes).context("config.json/params.json inválido")?;
    let architecture = tensx_architectures::require(tensx_architectures::model_type(&config)?)?;
    match architecture.executor {
        Executor::Mistral3Text => crate::ministral::validate_package(bundle),
        Executor::Mistral5 => crate::mistral5::validate_package(bundle),
        Executor::Qwen3 => dense(
            bundle,
            serde_json::from_slice(&bytes).context("Configuração Qwen3 inválida")?,
        ),
        Executor::Qwen4Moe => qwen4(
            bundle,
            serde_json::from_slice(&bytes).context("Configuração Qwen4 inválida")?,
        ),
        Executor::KimiK25 => crate::kimi::validate_package(bundle),
        Executor::DeepseekV41 => crate::deepseek::validate_package(bundle),
    }
}

/// Verifica o formato do tokenizer sem inicializar o executor.
pub fn validate_tokenizer(bundle: &TensxBundle) -> Result<()> {
    crate::bundle_tokenizer::load_bundle_tokenizer(bundle)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_config_without_a_device() {
        let mut config = json!({
            "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 256,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 256, "rms_norm_eps": 0.000001, "rope_theta": 10000
        });
        assert!(validate_config(&config).is_ok());
        config["num_hidden_layers"] = json!(0);
        assert!(validate_config(&config).is_err());
        config["num_hidden_layers"] = json!(1);
        config["num_attention_heads"] = json!(u64::MAX);
        assert!(validate_config(&config).is_err());
        config["model_type"] = json!("unregistered_model");
        assert!(validate_config(&config).is_err());
        assert!(validate_config(&json!({})).is_err());
    }
}

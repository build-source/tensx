//! Configuração do texto Ministral 3 e frequências YaRN.
use crate::Qwen3Config;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use tensx_format::{Segment, TensxBundle};

#[derive(Deserialize)]
struct Root {
    model_type: String,
    dtype: String,
    quantization_config: Option<serde_json::Value>,
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    sliding_window: Option<usize>,
    rope_parameters: Yarn,
}

#[derive(Deserialize)]
struct Yarn {
    rope_type: String,
    rope_theta: f64,
    factor: f64,
    original_max_position_embeddings: usize,
    #[serde(default = "default_fast")]
    beta_fast: f64,
    #[serde(default = "default_slow")]
    beta_slow: f64,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
    attention_factor: Option<f64>,
    llama_4_scaling_beta: Option<f32>,
    #[serde(default = "default_true")]
    truncate: bool,
    #[serde(default = "default_rotary_factor")]
    partial_rotary_factor: f64,
}

fn default_fast() -> f64 {
    32.0
}
fn default_slow() -> f64 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_rotary_factor() -> f64 {
    1.0
}

/// Reconhece a instrução padrão do template oficial Ministral Reasoning.
pub fn reasoning_system_prompt(template: &[u8]) -> Option<&str> {
    let template = std::str::from_utf8(template).ok()?;
    let (_, rest) = template.split_once("{%- set default_system_message = '")?;
    let (prompt, _) = rest.split_once("' %}")?;
    (prompt.starts_with("# HOW YOU SHOULD THINK AND ANSWER")
        && prompt.contains("[THINK]")
        && prompt.contains("[/THINK]"))
        .then_some(prompt)
}

/// Expressão literal usada pelos templates oficiais para a mensagem padrão.
#[derive(Debug, Clone)]
pub struct DefaultSystemTemplate(Vec<SystemPart>);

#[derive(Debug, Clone)]
enum SystemPart {
    Text(String),
    Today,
    Yesterday,
}

impl DefaultSystemTemplate {
    pub fn parse(template: &[u8]) -> Option<Self> {
        let template = std::str::from_utf8(template).ok()?;
        let (_, rest) = template.split_once("{%- set default_system_message = ")?;
        let expression = rest.split_once(" %}")?.0;
        let mut chars = expression.chars().peekable();
        let mut parts = Vec::new();
        loop {
            while chars.peek().is_some_and(|c| c.is_whitespace()) { chars.next(); }
            match chars.next()? {
                '\'' => {
                    let mut text = String::new();
                    loop {
                        match chars.next()? {
                            '\'' => break,
                            '\\' => match chars.next()? {
                                '\'' => text.push('\''),
                                '\\' => text.push('\\'),
                                'n' => text.push('\n'),
                                't' => text.push('\t'),
                                _ => return None,
                            },
                            c => text.push(c),
                        }
                    }
                    parts.push(SystemPart::Text(text));
                }
                c if c.is_ascii_alphabetic() => {
                    let mut name = String::from(c);
                    while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                        name.push(chars.next()?);
                    }
                    parts.push(match name.as_str() {
                        "today" => SystemPart::Today,
                        "yesterday" => SystemPart::Yesterday,
                        _ => return None,
                    });
                }
                _ => return None,
            }
            while chars.peek().is_some_and(|c| c.is_whitespace()) { chars.next(); }
            if chars.peek().is_none() { break; }
            if chars.next()? != '~' { return None; }
        }
        (!parts.is_empty()).then_some(Self(parts))
    }

    pub fn render(&self, today: &str, yesterday: &str) -> String {
        self.0.iter().map(|part| match part {
            SystemPart::Text(text) => text.as_str(),
            SystemPart::Today => today,
            SystemPart::Yesterday => yesterday,
        }).collect()
    }
}

#[cfg(test)]
mod default_system_tests {
    use super::DefaultSystemTemplate;

    #[test]
    fn renders_only_supported_literal_expressions() {
        let template = br#"{%- set default_system_message = 'Today: ' ~ today ~ '. Yesterday: ' ~ yesterday ~ '. It\'s fine.' %}"#;
        let parsed = DefaultSystemTemplate::parse(template).unwrap();
        assert_eq!(parsed.render("2026-01-01", "2025-12-31"),
            "Today: 2026-01-01. Yesterday: 2025-12-31. It's fine.");
        assert!(DefaultSystemTemplate::parse(b"{%- set default_system_message = 'x' ~ dangerous() %}").is_none());
    }
}

pub(crate) struct Rope {
    pub frequencies: Vec<f32>,
    pub scale: f32,
    pub query_scale_beta: f32,
    pub original_positions: i32,
}

fn yarn_frequencies(r: &Yarn, dim: usize) -> Result<Rope> {
    ensure!(
        r.rope_type == "yarn" && r.partial_rotary_factor == 1.0 && dim > 0 && dim % 2 == 0,
        "RoPE Ministral não suportado"
    );
    ensure!(
        r.rope_theta.is_finite()
            && r.rope_theta > 1.0
            && r.factor.is_finite()
            && r.factor >= 1.0
            && r.original_max_position_embeddings > 0
            && r.beta_fast.is_finite()
            && r.beta_fast > 0.0
            && r.beta_slow.is_finite()
            && r.beta_slow > 0.0,
        "Parâmetros YaRN inválidos"
    );
    let correction = |rotations: f64| {
        dim as f64
            * (r.original_max_position_embeddings as f64 / (rotations * 2.0 * std::f64::consts::PI))
                .ln()
            / (2.0 * r.rope_theta.ln())
    };
    let (mut low, mut high) = (correction(r.beta_fast), correction(r.beta_slow));
    if r.truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min((dim - 1) as f64);
    if high == low {
        high += 0.001;
    }
    let frequencies = (0..dim / 2)
        .map(|i| {
            let extrapolation = 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let inv = r.rope_theta.powf(-((2 * i) as f64) / dim as f64);
            (inv / r.factor * (1.0 - extrapolation) + inv * extrapolation) as f32
        })
        .collect();
    let mscale = |m: f64| {
        if r.factor <= 1.0 {
            1.0
        } else {
            1.0 + 0.1 * m * r.factor.ln()
        }
    };
    let scale = r
        .attention_factor
        .unwrap_or_else(|| match (r.mscale, r.mscale_all_dim) {
            (Some(a), Some(b)) if a != 0.0 && b != 0.0 => mscale(a) / mscale(b),
            _ => mscale(1.0),
        });
    ensure!(scale.is_finite() && scale > 0.0, "Escala YaRN inválida");
    let query_scale_beta = r.llama_4_scaling_beta.unwrap_or(0.1);
    ensure!(
        query_scale_beta.is_finite()
            && query_scale_beta >= 0.0
            && r.original_max_position_embeddings <= i32::MAX as usize,
        "Escala de atenção inválida"
    );
    Ok(Rope {
        frequencies,
        scale: scale as f32,
        query_scale_beta,
        original_positions: r.original_max_position_embeddings as i32,
    })
}

pub(crate) fn parse_config(bytes: &[u8]) -> Result<(Qwen3Config, Rope)> {
    let root: Root = serde_json::from_slice(bytes).context("Configuração Ministral 3 inválida")?;
    let t = root.text_config;
    ensure!(
        root.model_type == "mistral3" && t.model_type == "ministral3",
        "Família Ministral 3 inválida"
    );
    ensure!(
        root.dtype == "bfloat16" && root.quantization_config.is_none(),
        "Executor textual aceita somente checkpoint BF16 sem quantização"
    );
    ensure!(
        t.hidden_act == "silu" && t.sliding_window.is_none() && !t.attention_bias && !t.mlp_bias,
        "Executor textual exige SiLU, atenção global e projeções sem bias"
    );
    ensure!(
        t.head_dim == 128
            && t.num_key_value_heads > 0
            && t.num_attention_heads % t.num_key_value_heads == 0
            && (1..=4).contains(&(t.num_attention_heads / t.num_key_value_heads)),
        "Dimensões de atenção fora do suporte CUDA atual"
    );
    ensure!(
        (1..=32768).contains(&t.hidden_size)
            && (1..=262144).contains(&t.intermediate_size)
            && (1..=256).contains(&t.num_hidden_layers)
            && (1..=2_000_000).contains(&t.vocab_size)
            && t.num_attention_heads <= 256
            && t.rms_norm_eps.is_finite()
            && t.rms_norm_eps > 0.0,
        "Dimensões Ministral inválidas"
    );
    let rope = yarn_frequencies(&t.rope_parameters, t.head_dim)?;
    let cfg = Qwen3Config {
        hidden_size: t.hidden_size,
        intermediate_size: t.intermediate_size,
        num_hidden_layers: t.num_hidden_layers,
        num_attention_heads: t.num_attention_heads,
        num_key_value_heads: t.num_key_value_heads,
        head_dim: t.head_dim,
        vocab_size: t.vocab_size,
        rms_norm_eps: t.rms_norm_eps,
        rope_theta: t.rope_parameters.rope_theta as f32,
        tie_word_embeddings: t.tie_word_embeddings,
        eos_token_id: Some(serde_json::json!(2)),
        bos_token_id: Some(1),
        max_position_embeddings: None,
        is_mistral: true,
    };
    if !cfg.rope_theta.is_finite() {
        bail!("rope_theta fora do intervalo f32");
    }
    Ok((cfg, rope))
}

/// Valida as restrições do executor textual sem inicializar CUDA.
pub fn validate_config(bytes: &[u8]) -> Result<()> {
    parse_config(bytes).map(|_| ())
}

/// Valida configuração e metadados dos tensores sem carregar a GPU.
pub fn validate_package(bundle: &TensxBundle) -> Result<()> {
    let config_bytes = bundle.read_resource("config.json")?;
    let (cfg, _) = parse_config(&config_bytes)?;
    bundle
        .read_resource("tokenizer.json")
        .context("tokenizer.json ausente ou inválido no pacote")?;
    validate_bundle(bundle, &cfg)?;
    if bundle.segment("vision_tower.patch_conv.weight").is_some() {
        if let Some(vis_cfg) = crate::ministral_vision::MinistralVisionConfig::from_config_bytes(&config_bytes)? {
            vis_cfg.validate_bundle(bundle)?;
        }
    }
    Ok(())
}

fn check_tensor(
    segment: Option<&Segment>,
    name: &str,
    shape: &[usize],
    matrix: bool,
) -> Result<()> {
    let segment = segment.with_context(|| format!("Tensor ausente: {name}"))?;
    ensure!(
        segment.dtype.as_deref() == Some("BF16"),
        "{name} exige BF16"
    );
    ensure!(
        segment.shape.as_deref() == Some(shape),
        "Dimensões incompatíveis em {name}"
    );
    if matrix {
        ensure!(
            segment.codec == "exponent3",
            "{name} exige codec WXE1 para execução"
        );
    }
    Ok(())
}

/// Confere o layout necessário ao executor antes de reservar memória CUDA.
pub(crate) fn validate_bundle(bundle: &TensxBundle, cfg: &Qwen3Config) -> Result<()> {
    let check = |name: &str, shape: &[usize], matrix: bool| {
        check_tensor(bundle.segment(name), name, shape, matrix)
    };
    let h = cfg.hidden_size;
    let q = cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let m = cfg.intermediate_size;
    check(
        "language_model.model.embed_tokens.weight",
        &[cfg.vocab_size, h],
        true,
    )?;
    if !cfg.tie_word_embeddings {
        check("language_model.lm_head.weight", &[cfg.vocab_size, h], true)?;
    }
    check("language_model.model.norm.weight", &[h], false)?;
    for layer in 0..cfg.num_hidden_layers {
        let prefix = format!("language_model.model.layers.{layer}");
        for (suffix, shape, matrix) in [
            ("input_layernorm.weight", vec![h], false),
            ("post_attention_layernorm.weight", vec![h], false),
            ("self_attn.q_proj.weight", vec![q, h], true),
            ("self_attn.k_proj.weight", vec![kv, h], true),
            ("self_attn.v_proj.weight", vec![kv, h], true),
            ("self_attn.o_proj.weight", vec![h, q], true),
            ("mlp.gate_proj.weight", vec![m, h], true),
            ("mlp.up_proj.weight", vec![m, h], true),
            ("mlp.down_proj.weight", vec![h, m], true),
        ] {
            check(&format!("{prefix}.{suffix}"), &shape, matrix)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_only_reasoning_templates() {
        let reasoning = b"{%- set default_system_message = '# HOW YOU SHOULD THINK AND ANSWER\n[THINK]draft[/THINK]answer' %}";
        assert!(reasoning_system_prompt(reasoning).is_some());
        assert!(reasoning_system_prompt(b"{%- set default_system_message = 'You are an assistant.' %}").is_none());
        assert!(reasoning_system_prompt(b"invalid").is_none());
    }

    #[test]
    fn yarn_matches_expected_endpoints() {
        let r: Yarn = serde_json::from_value(serde_json::json!({
            "rope_type":"yarn", "rope_theta":1000000.0, "factor":16.0,
            "original_max_position_embeddings":16384, "mscale":1.0, "mscale_all_dim":1.0
        }))
        .unwrap();
        let rope = yarn_frequencies(&r, 128).unwrap();
        assert_eq!(rope.frequencies.len(), 64);
        assert!((rope.frequencies[0] - 1.0).abs() < 1e-6);
        assert!((rope.frequencies[63] - 1_000_000f32.powf(-126.0 / 128.0) / 16.0).abs() < 1e-8);
        assert_eq!(rope.scale, 1.0);
        assert!(rope.frequencies.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn accepts_bf16_and_rejects_quantized_or_sliding_variants() {
        let mut config = serde_json::json!({
            "model_type":"mistral3", "dtype":"bfloat16",
            "text_config": {
                "model_type":"ministral3", "hidden_size":3072, "intermediate_size":9216,
                "num_hidden_layers":26, "num_attention_heads":32, "num_key_value_heads":8,
                "head_dim":128, "vocab_size":131072, "rms_norm_eps":0.00001,
                "tie_word_embeddings":true, "hidden_act":"silu", "sliding_window":null,
                "rope_parameters":{"rope_type":"yarn", "rope_theta":1000000,
                    "factor":16, "original_max_position_embeddings":16384}
            }
        });
        assert!(validate_config(&serde_json::to_vec(&config).unwrap()).is_ok());
        config["text_config"].as_object_mut().unwrap().remove("tie_word_embeddings");
        let (untied, _) = parse_config(&serde_json::to_vec(&config).unwrap()).unwrap();
        assert!(!untied.tie_word_embeddings);
        config["text_config"]["tie_word_embeddings"] = serde_json::json!(false);
        assert!(validate_config(&serde_json::to_vec(&config).unwrap()).is_ok());
        config["quantization_config"] = serde_json::json!({"quant_method":"fp8"});
        assert!(validate_config(&serde_json::to_vec(&config).unwrap()).is_err());
        config
            .as_object_mut()
            .unwrap()
            .remove("quantization_config");
        config["text_config"]["sliding_window"] = serde_json::json!(4096);
        assert!(validate_config(&serde_json::to_vec(&config).unwrap()).is_err());
    }
}

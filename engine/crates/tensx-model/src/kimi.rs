//! Executor nativo Rust + CUDA para Kimi K2.6 (`kimi_k25` / MLA absorvido + MoE INT4).

use crate::bundle_tokenizer::load_bundle_tokenizer;
use crate::kimi_reference::{self, Yarn};
use crate::kimi_vision::KimiVisionEncoder;
use crate::moe_reference::kimi_route;
use crate::sampling::{sample_from_bf16_logits, SamplingParams, SplitMix64};
use crate::{strip_terminal_eos, GenerationResult, PrefillProgress};
use anyhow::{anyhow, bail, ensure, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tensx_cuda::kimi::KimiCudaKernels;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf, PinnedBuf};
use tensx_format::{TensxBundle, Wxe1FrameIndex};
use tokenizers::Tokenizer;

const PREFILL_CHUNK: usize = 256;
const VRAM_HEADROOM_BYTES: usize = 896 * 1024 * 1024;
const MAX_STAGE_SLAB_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_MEDIA_PLACEHOLDER_TOKEN_ID: u32 = 163605;

fn default_true() -> bool {
    true
}
fn default_one() -> usize {
    1
}
fn default_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f64 {
    50000.0
}
fn default_f64_one() -> f64 {
    1.0
}
fn default_f32_one() -> f32 {
    1.0
}
fn default_beta_fast() -> f64 {
    32.0
}
fn default_beta_slow() -> f64 {
    1.0
}
fn default_orig_pos() -> usize {
    4096
}
fn default_media_placeholder() -> u32 {
    DEFAULT_MEDIA_PLACEHOLDER_TOKEN_ID
}
fn default_eos() -> u32 {
    163586
}
fn default_merge_kernel() -> [usize; 2] {
    [2, 2]
}
fn default_pos_emb_hw() -> usize {
    64
}
fn default_pos_emb_t() -> usize {
    4
}
fn default_patch_size() -> usize {
    14
}
fn default_vt_hidden() -> usize {
    1152
}
fn default_vt_inter() -> usize {
    4304
}
fn default_vt_heads() -> usize {
    16
}
fn default_vt_layers() -> usize {
    27
}
fn default_text_hidden() -> usize {
    7168
}
fn default_scoring_func() -> String {
    "sigmoid".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct KimiRopeScaling {
    #[serde(rename = "type", alias = "rope_type", default)]
    pub rope_type: String,
    #[serde(default = "default_f64_one")]
    pub factor: f64,
    #[serde(default = "default_orig_pos")]
    pub original_max_position_embeddings: usize,
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f64,
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f64,
    #[serde(default = "default_f64_one")]
    pub mscale: f64,
    #[serde(default = "default_f64_one")]
    pub mscale_all_dim: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KimiTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<KimiRopeScaling>,
    #[serde(default = "default_orig_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub n_routed_experts: usize,
    #[serde(default = "default_one")]
    pub n_shared_experts: usize,
    #[serde(default = "default_one")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_f32_one")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
}

impl KimiTextConfig {
    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.n_routed_experts > 0
            && self.moe_layer_freq > 0
            && layer >= self.first_k_dense_replace
            && layer % self.moe_layer_freq == 0
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn attention_scale(&self) -> f32 {
        let mut scale = (self.q_head_dim() as f64).sqrt().recip();
        if let Some(rs) = &self.rope_scaling {
            if rs.rope_type == "yarn" && rs.mscale_all_dim != 0.0 && rs.factor > 1.0 {
                let m = 1.0 + 0.1 * rs.mscale_all_dim * rs.factor.ln();
                scale *= m * m;
            }
        }
        scale as f32
    }

    pub fn yarn_params(&self) -> Yarn {
        if let Some(rs) = &self.rope_scaling {
            if rs.rope_type == "yarn" {
                return Yarn {
                    theta: self.rope_theta,
                    factor: rs.factor,
                    original_positions: rs.original_max_position_embeddings,
                    beta_fast: rs.beta_fast,
                    beta_slow: rs.beta_slow,
                    mscale: rs.mscale,
                    mscale_all_dim: rs.mscale_all_dim,
                };
            }
        }
        Yarn {
            theta: self.rope_theta,
            factor: 1.0,
            original_positions: self.max_position_embeddings.max(1),
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        }
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.eos_token_id];
        for id in [163585u32, 163586u32] {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct KimiVisionConfig {
    #[serde(default = "default_pos_emb_hw")]
    pub init_pos_emb_height: usize,
    #[serde(default = "default_pos_emb_hw")]
    pub init_pos_emb_width: usize,
    #[serde(default = "default_pos_emb_t")]
    pub init_pos_emb_time: usize,
    #[serde(default = "default_merge_kernel")]
    pub merge_kernel_size: [usize; 2],
    #[serde(default = "default_vt_hidden")]
    pub mm_hidden_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_eps")]
    pub projector_ln_eps: f32,
    #[serde(default = "default_text_hidden")]
    pub text_hidden_size: usize,
    #[serde(default = "default_vt_hidden")]
    pub vt_hidden_size: usize,
    #[serde(default = "default_vt_inter")]
    pub vt_intermediate_size: usize,
    #[serde(default = "default_vt_heads")]
    pub vt_num_attention_heads: usize,
    #[serde(default = "default_vt_layers")]
    pub vt_num_hidden_layers: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KimiRootConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub text_config: KimiTextConfig,
    #[serde(default)]
    pub vision_config: Option<KimiVisionConfig>,
    #[serde(default = "default_media_placeholder")]
    pub media_placeholder_token_id: u32,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
}

impl KimiRootConfig {
    pub fn effective_tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings
            .unwrap_or(self.text_config.tie_word_embeddings)
    }

    pub fn effective_eos_token_id(&self) -> u32 {
        self.eos_token_id.unwrap_or(self.text_config.eos_token_id)
    }
}

fn validate_text_config(c: &KimiTextConfig) -> Result<()> {
    ensure!(
        c.hidden_size > 0
            && c.intermediate_size > 0
            && c.vocab_size > 0
            && c.num_hidden_layers > 0
            && c.num_hidden_layers <= 512
            && c.num_attention_heads > 0
            && c.q_lora_rank > 0
            && c.kv_lora_rank > 0
            && c.kv_lora_rank <= 2048
            && c.qk_nope_head_dim > 0
            && c.qk_rope_head_dim > 0
            && c.qk_rope_head_dim % 2 == 0
            && c.qk_rope_head_dim <= 2048
            && c.v_head_dim > 0,
        "Dimensões inválidas em text_config de Kimi K2.6"
    );
    ensure!(
        c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && c.rope_theta.is_finite()
            && c.rope_theta > 1.0,
        "Hiperparâmetros RMSNorm/RoPE inválidos em Kimi K2.6"
    );
    let has_moe = (0..c.num_hidden_layers).any(|l| c.is_moe_layer(l));
    if has_moe {
        ensure!(
            c.moe_intermediate_size > 0
                && c.n_routed_experts > 0
                && c.num_experts_per_tok > 0
                && c.num_experts_per_tok <= c.n_routed_experts
                && c.n_group > 0
                && c.n_routed_experts % c.n_group == 0
                && c.topk_group > 0
                && c.topk_group <= c.n_group
                && c.routed_scaling_factor.is_finite()
                && c.routed_scaling_factor >= 0.0,
            "Configuração MoE inválida em Kimi K2.6"
        );
        let group_width = c.n_routed_experts / c.n_group;
        ensure!(
            c.num_experts_per_tok <= group_width * c.topk_group
                && (c.n_group == 1 || group_width >= 2),
            "Grupos MoE incompatíveis com num_experts_per_tok em Kimi K2.6"
        );
        ensure!(
            c.hidden_size % 32 == 0 && c.moe_intermediate_size % 32 == 0,
            "Dimensões MoE INT4 de Kimi K2.6 exigem múltiplos de 32"
        );
    }
    if let Some(ref kv_h) = c.num_key_value_heads {
        ensure!(*kv_h > 0, "num_key_value_heads inválido em Kimi K2.6");
    }
    // Valida parâmetros YaRN
    let _ = kimi_reference::yarn_frequencies(c.yarn_params(), c.qk_rope_head_dim)?;
    Ok(())
}

/// Valida o `config.json` de um pacote `kimi_k25` sem inicializar CUDA.
pub fn validate_config(config_bytes: &[u8]) -> Result<()> {
    let root: KimiRootConfig =
        serde_json::from_slice(config_bytes).context("config.json de Kimi K2.6 inválido")?;
    validate_text_config(&root.text_config)
}

fn check_bf16_or_f32_tensor(
    bundle: &TensxBundle,
    name: &str,
    shape: &[usize],
    allow_f32: bool,
) -> Result<()> {
    let seg = bundle
        .segment(name)
        .with_context(|| format!("Tensor ausente: {name}"))?;
    let dtype_ok = match seg.dtype.as_deref() {
        Some("BF16") => true,
        Some("F32") => allow_f32,
        _ => false,
    };
    ensure!(
        dtype_ok,
        "Dtype inválido em {name}: {:?} (esperado BF16{})",
        seg.dtype,
        if allow_f32 { " ou F32" } else { "" }
    );
    ensure!(
        seg.shape.as_deref() == Some(shape),
        "Shape incompatível em {name}: esperado {shape:?}, obtido {:?}",
        seg.shape
    );
    ensure!(
        matches!(seg.codec.as_str(), "raw" | "exponent3"),
        "Codec não suportado em {name}: {}",
        seg.codec
    );
    Ok(())
}

fn check_int4_tensor(bundle: &TensxBundle, prefix: &str, rows: usize, cols: usize) -> Result<()> {
    ensure!(rows > 0 && cols > 0 && cols % 32 == 0, "Shape INT4 inválido em {prefix}");
    let packed_name = format!("{prefix}.weight_packed");
    let scale_name = format!("{prefix}.weight_scale");

    let pseg = bundle
        .segment(&packed_name)
        .with_context(|| format!("Tensor ausente: {packed_name}"))?;
    ensure!(
        pseg.dtype.as_deref() == Some("I32"),
        "{packed_name} exige dtype I32"
    );
    ensure!(
        pseg.shape.as_deref() == Some(&[rows, cols / 8]),
        "Shape incompatível em {packed_name}: esperado [{rows}, {}], obtido {:?}",
        cols / 8,
        pseg.shape
    );
    ensure!(
        pseg.codec == "raw",
        "{packed_name} exige codec raw (obtido {})",
        pseg.codec
    );

    let sseg = bundle
        .segment(&scale_name)
        .with_context(|| format!("Tensor ausente: {scale_name}"))?;
    ensure!(
        matches!(sseg.dtype.as_deref(), Some("BF16" | "F32")),
        "{scale_name} exige BF16 ou F32"
    );
    ensure!(
        sseg.shape.as_deref() == Some(&[rows, cols / 32]),
        "Shape incompatível em {scale_name}: esperado [{rows}, {}], obtido {:?}",
        cols / 32,
        sseg.shape
    );
    ensure!(
        matches!(sseg.codec.as_str(), "raw" | "exponent3"),
        "Codec não suportado em {scale_name}: {}",
        sseg.codec
    );
    Ok(())
}

/// Valida o layout de tensores de um pacote `.tensx` Kimi K2.6 sem alocar VRAM.
pub fn validate_package(bundle: &TensxBundle) -> Result<()> {
    let cfg_bytes = bundle.read_resource("config.json")?;
    let root: KimiRootConfig =
        serde_json::from_slice(&cfg_bytes).context("config.json de Kimi K2.6 inválido")?;
    let c = &root.text_config;
    validate_text_config(c)?;

    let h = c.hidden_size;
    let m = c.intermediate_size;
    let heads = c.num_attention_heads;
    let q_rank = c.q_lora_rank;
    let kv_rank = c.kv_lora_rank;
    let nope = c.qk_nope_head_dim;
    let rope = c.qk_rope_head_dim;
    let v_dim = c.v_head_dim;
    let tie = root.effective_tie_word_embeddings();

    check_bf16_or_f32_tensor(
        bundle,
        "language_model.model.embed_tokens.weight",
        &[c.vocab_size, h],
        true,
    )?;
    if !tie {
        check_bf16_or_f32_tensor(
            bundle,
            "language_model.lm_head.weight",
            &[c.vocab_size, h],
            true,
        )?;
    }
    check_bf16_or_f32_tensor(bundle, "language_model.model.norm.weight", &[h], true)?;

    for l in 0..c.num_hidden_layers {
        let p = format!("language_model.model.layers.{l}");
        check_bf16_or_f32_tensor(bundle, &format!("{p}.input_layernorm.weight"), &[h], true)?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.post_attention_layernorm.weight"),
            &[h],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.q_a_proj.weight"),
            &[q_rank, h],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.q_a_layernorm.weight"),
            &[q_rank],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.q_b_proj.weight"),
            &[heads * (nope + rope), q_rank],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            &[kv_rank + rope, h],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.kv_a_layernorm.weight"),
            &[kv_rank],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.kv_b_proj.weight"),
            &[heads * (nope + v_dim), kv_rank],
            true,
        )?;
        check_bf16_or_f32_tensor(
            bundle,
            &format!("{p}.self_attn.o_proj.weight"),
            &[h, heads * v_dim],
            true,
        )?;

        if c.is_moe_layer(l) {
            let n_exp = c.n_routed_experts;
            let mi = c.moe_intermediate_size;
            check_bf16_or_f32_tensor(
                bundle,
                &format!("{p}.mlp.gate.weight"),
                &[n_exp, h],
                true,
            )?;
            check_bf16_or_f32_tensor(
                bundle,
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                &[n_exp],
                true,
            )?;
            if c.n_shared_experts > 0 {
                let si = mi * c.n_shared_experts;
                check_bf16_or_f32_tensor(
                    bundle,
                    &format!("{p}.mlp.shared_experts.gate_proj.weight"),
                    &[si, h],
                    true,
                )?;
                check_bf16_or_f32_tensor(
                    bundle,
                    &format!("{p}.mlp.shared_experts.up_proj.weight"),
                    &[si, h],
                    true,
                )?;
                check_bf16_or_f32_tensor(
                    bundle,
                    &format!("{p}.mlp.shared_experts.down_proj.weight"),
                    &[h, si],
                    true,
                )?;
            }
            for e in 0..n_exp {
                let ep = format!("{p}.mlp.experts.{e}");
                check_int4_tensor(bundle, &format!("{ep}.gate_proj"), mi, h)?;
                check_int4_tensor(bundle, &format!("{ep}.up_proj"), mi, h)?;
                check_int4_tensor(bundle, &format!("{ep}.down_proj"), h, mi)?;
            }
        } else {
            check_bf16_or_f32_tensor(
                bundle,
                &format!("{p}.mlp.gate_proj.weight"),
                &[m, h],
                true,
            )?;
            check_bf16_or_f32_tensor(
                bundle,
                &format!("{p}.mlp.up_proj.weight"),
                &[m, h],
                true,
            )?;
            check_bf16_or_f32_tensor(
                bundle,
                &format!("{p}.mlp.down_proj.weight"),
                &[h, m],
                true,
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// Estruturas internas de pesos e cache híbrido (VRAM + Pinned RAM + LRU INT4)
// ============================================================================

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

fn read_bf16_bytes(bundle: &TensxBundle, name: &str, verify_sha256: bool) -> Result<Vec<u8>> {
    let raw = bundle.read_raw_bytes(name, verify_sha256)?;
    match raw.dtype.as_str() {
        "BF16" => Ok(raw.bytes),
        "F32" => {
            ensure!(raw.bytes.len() % 4 == 0, "Tensor F32 truncado em {name}");
            let mut out = Vec::with_capacity(raw.bytes.len() / 2);
            for ch in raw.bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("Dtype não suportado em {name}: {other}"),
    }
}

fn read_f32_vec(bundle: &TensxBundle, name: &str, verify_sha256: bool) -> Result<Vec<f32>> {
    let raw = bundle.read_raw_bytes(name, verify_sha256)?;
    match raw.dtype.as_str() {
        "F32" => {
            ensure!(raw.bytes.len() % 4 == 0, "Tensor F32 truncado em {name}");
            Ok(raw
                .bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        }
        "BF16" => {
            ensure!(raw.bytes.len() % 2 == 0, "Tensor BF16 truncado em {name}");
            Ok(raw
                .bytes
                .chunks_exact(2)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect())
        }
        other => bail!("Dtype não suportado em {name}: {other}"),
    }
}

fn upload_norm(
    bundle: &TensxBundle,
    eng: &CudaEngine,
    name: &str,
    verify_sha256: bool,
) -> Result<(DeviceBuf, bool)> {
    let raw = bundle.read_raw_bytes(name, verify_sha256)?;
    let is_f32 = match raw.dtype.as_str() {
        "BF16" => false,
        "F32" => true,
        other => bail!("Dtype de norma inválido em {name}: {other}"),
    };
    let buf = eng.upload_bytes(&raw.bytes)?;
    Ok((buf, is_f32))
}

enum DenseStorage {
    Gpu(DeviceBuf),
    Pinned { pinned: PinnedBuf, bytes: usize },
}

fn plan_expert_cache_slots(
    requested_slots: usize,
    total_experts: usize,
    slot_bytes: usize,
    free_after_bytes: usize,
    headroom_bytes: usize,
) -> usize {
    if total_experts == 0 || slot_bytes == 0 {
        return 0;
    }
    let cap = if requested_slots > 0 {
        requested_slots.min(total_experts)
    } else {
        256usize.min(total_experts)
    };
    let avail = free_after_bytes.saturating_sub(headroom_bytes);
    (avail / slot_bytes).min(cap).max(1)
}

struct KimiDenseWeight {
    storage: DenseStorage,
    rows: usize,
    cols: usize,
}

impl KimiDenseWeight {
    fn from_bf16_bytes(
        eng: &CudaEngine,
        bytes: &[u8],
        rows: usize,
        cols: usize,
        vram_budget: &mut usize,
        max_stage_bytes: &mut usize,
    ) -> Result<Self> {
        ensure!(
            bytes.len() == rows * cols * 2,
            "Tamanho BF16 divergente para [{rows}, {cols}]: {} bytes",
            bytes.len()
        );
        let storage = if bytes.len() <= *vram_budget {
            match eng.upload_bytes(bytes) {
                Ok(buf) => {
                    *vram_budget = vram_budget.saturating_sub(buf.bytes);
                    DenseStorage::Gpu(buf)
                }
                Err(_) => {
                    *vram_budget = 0;
                    let mut pinned = eng.alloc_pinned(bytes.len())?;
                    pinned.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
                    *max_stage_bytes = (*max_stage_bytes).max(bytes.len());
                    DenseStorage::Pinned {
                        pinned,
                        bytes: bytes.len(),
                    }
                }
            }
        } else {
            let mut pinned = eng.alloc_pinned(bytes.len())?;
            pinned.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
            *max_stage_bytes = (*max_stage_bytes).max(bytes.len());
            DenseStorage::Pinned {
                pinned,
                bytes: bytes.len(),
            }
        };
        Ok(Self {
            storage,
            rows,
            cols,
        })
    }

    fn resolve_ptr(&self, eng: &CudaEngine, stage_slab: Option<&DeviceBuf>) -> Result<CuDevicePtr> {
        match &self.storage {
            DenseStorage::Gpu(buf) => Ok(buf.ptr),
            DenseStorage::Pinned { pinned, bytes } => {
                let slab = stage_slab
                    .ok_or_else(|| anyhow!("Staging slab ausente para peso denso em Pinned RAM"))?;
                ensure!(
                    *bytes <= slab.bytes,
                    "Peso denso ({}B) excede staging slab ({}B)",
                    *bytes,
                    slab.bytes
                );
                eng.copy_htod_async(slab.ptr, pinned.ptr, *bytes)?;
                Ok(slab.ptr)
            }
        }
    }

    fn gemm(
        &self,
        eng: &CudaEngine,
        stage_slab: Option<&DeviceBuf>,
        x_ptr: CuDevicePtr,
        y_ptr: CuDevicePtr,
        t: usize,
    ) -> Result<()> {
        match &self.storage {
            DenseStorage::Gpu(buf) => {
                eng.bf16_gemm_nt(x_ptr, buf.ptr, y_ptr, t as i32, self.rows as i32, self.cols as i32)
            }
            DenseStorage::Pinned { pinned, bytes } => {
                let slab = stage_slab
                    .ok_or_else(|| anyhow!("Staging slab ausente para peso denso em Pinned RAM"))?;
                if *bytes <= slab.bytes {
                    eng.copy_htod_async(slab.ptr, pinned.ptr, *bytes)?;
                    eng.bf16_gemm_nt(
                        x_ptr,
                        slab.ptr,
                        y_ptr,
                        t as i32,
                        self.rows as i32,
                        self.cols as i32,
                    )
                } else {
                    let row_bytes = self.cols.max(1) * 2;
                    let chunk_rows = (slab.bytes / row_bytes).max(1);
                    let mut row0 = 0usize;
                    while row0 < self.rows {
                        let cr = (self.rows - row0).min(chunk_rows);
                        let byte_off = row0 * row_bytes;
                        let byte_len = cr * row_bytes;
                        ensure!(
                            byte_len <= slab.bytes,
                            "Linha BF16 ({byte_len}B) excede staging slab ({}B)",
                            slab.bytes
                        );
                        eng.copy_htod_async(slab.ptr, unsafe { pinned.ptr.add(byte_off) }, byte_len)?;
                        if t == 1 {
                            eng.bf16_gemm_nt(
                                x_ptr,
                                slab.ptr,
                                y_ptr + (row0 * 2) as u64,
                                1,
                                cr as i32,
                                self.cols as i32,
                            )?;
                        } else {
                            for ti in 0..t {
                                eng.bf16_gemm_nt(
                                    x_ptr + (ti * self.cols * 2) as u64,
                                    slab.ptr,
                                    y_ptr + (ti * self.rows + row0) as u64 * 2,
                                    1,
                                    cr as i32,
                                    self.cols as i32,
                                )?;
                            }
                        }
                        row0 += cr;
                    }
                    Ok(())
                }
            }
        }
    }

    fn gpu_bytes(&self) -> usize {
        match &self.storage {
            DenseStorage::Gpu(buf) => buf.bytes,
            DenseStorage::Pinned { .. } => 0,
        }
    }
}

enum EmbedSource {
    RawBf16(String),
    RawF32(String),
    Wxe1(Wxe1FrameIndex),
}

impl EmbedSource {
    fn open(bundle: &TensxBundle, name: &str) -> Result<Self> {
        let seg = bundle
            .segment(name)
            .with_context(|| format!("Embedding ausente: {name}"))?;
        match seg.codec.as_str() {
            "raw" => match seg.dtype.as_deref() {
                Some("BF16") => Ok(Self::RawBf16(name.to_string())),
                Some("F32") => Ok(Self::RawF32(name.to_string())),
                other => bail!("Dtype de embedding não suportado: {other:?}"),
            },
            "exponent3" => Ok(Self::Wxe1(bundle.index_wxe1_frames(name)?)),
            other => bail!("Codec de embedding não suportado: {other}"),
        }
    }

    fn read_row_bf16(&self, bundle: &TensxBundle, token: usize, hidden: usize) -> Result<Vec<u16>> {
        match self {
            Self::RawBf16(name) => {
                let view = bundle.raw_tensor_view(name)?;
                let start = token
                    .checked_mul(hidden)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| anyhow!("Overflow ao indexar embedding"))?;
                let end = start + hidden * 2;
                let slice = view
                    .get(start..end)
                    .ok_or_else(|| anyhow!("Token {token} fora da tabela de embeddings"))?;
                Ok(slice
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect())
            }
            Self::RawF32(name) => {
                let view = bundle.raw_tensor_view(name)?;
                let start = token
                    .checked_mul(hidden)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| anyhow!("Overflow ao indexar embedding"))?;
                let end = start + hidden * 4;
                let slice = view
                    .get(start..end)
                    .ok_or_else(|| anyhow!("Token {token} fora da tabela de embeddings"))?;
                Ok(slice
                    .chunks_exact(4)
                    .map(|b| f32_to_bf16(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                    .collect())
            }
            Self::Wxe1(idx) => bundle.decode_wxe1_slice_bf16(idx, token * hidden, hidden),
        }
    }
}

struct ExpertDesc {
    gate_packed: String,
    gate_scale: String,
    gate_scale_f32: bool,
    up_packed: String,
    up_scale: String,
    up_scale_f32: bool,
    down_packed: String,
    down_scale: String,
    down_scale_f32: bool,
}

#[derive(Clone, Copy)]
struct ExpertSlotView {
    gate_p: CuDevicePtr,
    gate_s: CuDevicePtr,
    gate_f32: bool,
    up_p: CuDevicePtr,
    up_s: CuDevicePtr,
    up_f32: bool,
    down_p: CuDevicePtr,
    down_s: CuDevicePtr,
    down_f32: bool,
}

struct ExpertCacheState {
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    last_used: Vec<u64>,
    scale_flags: Vec<(bool, bool, bool)>,
    staging: Vec<PinnedBuf>,
    staging_inflight: Vec<Option<usize>>,
    dma_ev_cursor: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

struct KimiExpertCache {
    arena: DeviceBuf,
    slot_bytes: usize,
    off_gate_p: usize,
    off_gate_s: usize,
    off_up_p: usize,
    off_up_s: usize,
    off_down_p: usize,
    off_down_s: usize,
    slots: usize,
    state: Mutex<ExpertCacheState>,
}

impl KimiExpertCache {
    fn new(
        eng: &CudaEngine,
        hidden: usize,
        moe_inter: usize,
        max_scale_bytes: usize,
        slots: usize,
    ) -> Result<Self> {
        let slots = slots.max(1);
        let gp_bytes = moe_inter * (hidden / 2);
        let gs_bytes = moe_inter * (hidden / 32) * max_scale_bytes;
        let up_bytes = moe_inter * (hidden / 2);
        let us_bytes = moe_inter * (hidden / 32) * max_scale_bytes;
        let dp_bytes = hidden * (moe_inter / 2);
        let ds_bytes = hidden * (moe_inter / 32) * max_scale_bytes;

        let mut cursor = 0usize;
        let off_gate_p = cursor;
        cursor += align256(gp_bytes);
        let off_gate_s = cursor;
        cursor += align256(gs_bytes);
        let off_up_p = cursor;
        cursor += align256(up_bytes);
        let off_up_s = cursor;
        cursor += align256(us_bytes);
        let off_down_p = cursor;
        cursor += align256(dp_bytes);
        let off_down_s = cursor;
        cursor += align256(ds_bytes);

        let slot_bytes = cursor;
        let total = slot_bytes
            .checked_mul(slots)
            .ok_or_else(|| anyhow!("Overflow no tamanho do cache LRU de especialistas"))?;
        let arena = eng.alloc(total)?;
        let n_stage = 16usize.min(slots).max(1);
        let mut staging = Vec::with_capacity(n_stage);
        for i in 0..n_stage {
            match eng.alloc_pinned(slot_bytes) {
                Ok(buf) => staging.push(buf),
                Err(err) if i > 0 => {
                    eprintln!("[tensx-kimi] Aviso ao alocar staging pinned #{i}: {err}; usando {i} slots");
                    break;
                }
                Err(err) => return Err(err),
            }
        }
        let n_stage_actual = staging.len();

        Ok(Self {
            arena,
            slot_bytes,
            off_gate_p,
            off_gate_s,
            off_up_p,
            off_up_s,
            off_down_p,
            off_down_s,
            slots,
            state: Mutex::new(ExpertCacheState {
                map: HashMap::with_capacity(slots),
                owner: vec![None; slots],
                last_used: vec![0; slots],
                scale_flags: vec![(false, false, false); slots],
                staging,
                staging_inflight: vec![None; n_stage_actual],
                dma_ev_cursor: 0,
                clock: 0,
                hits: 0,
                misses: 0,
            }),
        })
    }

    fn staging_slots(&self) -> usize {
        self.state.lock().unwrap().staging.len()
    }

    fn slot_view(&self, slot: usize, flags: (bool, bool, bool)) -> ExpertSlotView {
        let base = self.arena.ptr + (slot * self.slot_bytes) as u64;
        ExpertSlotView {
            gate_p: base + self.off_gate_p as u64,
            gate_s: base + self.off_gate_s as u64,
            gate_f32: flags.0,
            up_p: base + self.off_up_p as u64,
            up_s: base + self.off_up_s as u64,
            up_f32: flags.1,
            down_p: base + self.off_down_p as u64,
            down_s: base + self.off_down_s as u64,
            down_f32: flags.2,
        }
    }

    /// Executa especialistas agrupados por `expert_id`:
    /// Fase 1 roda imediatamente todos os hits da VRAM.
    /// Fase 2 processa misses em ondas com `pread` paralelo direto para `PinnedBuf` staging
    /// + `dma_stream` dedicado (zero alocação de heap extra, zero `eng.sync()` por especialista).
    fn execute_grouped_moe<F>(
        &self,
        eng: &CudaEngine,
        bundle: &TensxBundle,
        layer: usize,
        expert_groups: &[(usize, Vec<(usize, f32)>)],
        descs: &[ExpertDesc],
        mut run_expert: F,
    ) -> Result<()>
    where
        F: FnMut(ExpertSlotView, &[(usize, f32)]) -> Result<()>,
    {
        if expert_groups.is_empty() {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();

        // Fase 1: hits na VRAM
        let mut misses: Vec<(usize, &[(usize, f32)])> = Vec::new();
        for (eid, tokens) in expert_groups {
            if let Some(&slot) = st.map.get(&(layer, *eid)) {
                st.clock = st.clock.wrapping_add(1);
                st.last_used[slot] = st.clock;
                st.hits += 1;
                let flags = st.scale_flags[slot];
                run_expert(self.slot_view(slot, flags), tokens)?;
            } else {
                misses.push((*eid, tokens.as_slice()));
            }
        }
        if misses.is_empty() {
            return Ok(());
        }

        // Fase 2: misses em ondas via pread paralelo direto para staging pinned + dma_stream
        let wave_cap = st.staging.len().min(self.slots).max(1);
        for wave in misses.chunks(wave_cap) {
            let w = wave.len();
            // Garante que os buffers de staging desta onda já terminaram o DMA anterior
            for k in 0..w {
                if let Some(ev) = st.staging_inflight[k].take() {
                    eng.wait_dma_event_host(ev)?;
                }
            }

            // Divide cada staging buffer em 6 fatias disjuntas e faz pread/decode em paralelo (QD=16+)
            let mut tasks: Vec<(&str, &mut [u8])> = Vec::with_capacity(w * 6);
            let off_gs = self.off_gate_s;
            let off_up = self.off_up_p;
            let off_us = self.off_up_s;
            let off_dp = self.off_down_p;
            let off_ds = self.off_down_s;
            let slot_bytes = self.slot_bytes;
            for (k, pb) in st.staging[..w].iter_mut().enumerate() {
                let desc = &descs[wave[k].0];
                let full = &mut pb.as_mut_slice()[..slot_bytes];
                let (s_gp, rest) = full.split_at_mut(off_gs);
                let (s_gs, rest) = rest.split_at_mut(off_up - off_gs);
                let (s_up, rest) = rest.split_at_mut(off_us - off_up);
                let (s_us, rest) = rest.split_at_mut(off_dp - off_us);
                let (s_dp, s_ds) = rest.split_at_mut(off_ds - off_dp);
                tasks.push((&desc.gate_packed, s_gp));
                tasks.push((&desc.gate_scale, s_gs));
                tasks.push((&desc.up_packed, s_up));
                tasks.push((&desc.up_scale, s_us));
                tasks.push((&desc.down_packed, s_dp));
                tasks.push((&desc.down_scale, s_ds));
            }
            tasks
                .into_par_iter()
                .try_for_each(|(name, dst)| -> Result<()> {
                    bundle.read_tensor_into(name, dst)?;
                    Ok(())
                })?;

            // Um único wait para que o dma_stream espere kernels anteriores usando slots vítimas
            eng.dma_wait_compute()?;

            let mut used_in_wave = vec![false; self.slots];
            let mut scheduled: Vec<(ExpertSlotView, &[(usize, f32)], usize)> = Vec::with_capacity(w);
            for (k, &(eid, tokens)) in wave.iter().enumerate() {
                st.misses += 1;
                let victim = st
                    .owner
                    .iter()
                    .enumerate()
                    .position(|(i, o)| o.is_none() && !used_in_wave[i])
                    .or_else(|| {
                        st.last_used
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !used_in_wave[*i])
                            .min_by_key(|(_, &ts)| ts)
                            .map(|(i, _)| i)
                    })
                    .unwrap_or(0);
                used_in_wave[victim] = true;
                if let Some(old_key) = st.owner[victim].take() {
                    st.map.remove(&old_key);
                }

                let desc = &descs[eid];
                let flags = (desc.gate_scale_f32, desc.up_scale_f32, desc.down_scale_f32);
                let dst_ptr = self.arena.ptr + (victim * slot_bytes) as u64;
                let ev_idx = st.dma_ev_cursor % 256;
                st.dma_ev_cursor = st.dma_ev_cursor.wrapping_add(1);
                eng.copy_htod_on_dma(dst_ptr, st.staging[k].ptr, slot_bytes, ev_idx)?;
                st.staging_inflight[k] = Some(ev_idx);

                st.clock = st.clock.wrapping_add(1);
                st.owner[victim] = Some((layer, eid));
                st.last_used[victim] = st.clock;
                st.scale_flags[victim] = flags;
                st.map.insert((layer, eid), victim);
                scheduled.push((self.slot_view(victim, flags), tokens, ev_idx));
            }

            for (view, tokens, ev_idx) in scheduled {
                eng.compute_wait_dma(ev_idx)?;
                run_expert(view, tokens)?;
            }
        }
        Ok(())
    }

    fn stats(&self) -> (u64, u64) {
        let st = self.state.lock().unwrap();
        (st.hits, st.misses)
    }
}

struct DenseMlp {
    gate: KimiDenseWeight,
    up: KimiDenseWeight,
    down: KimiDenseWeight,
}

struct MoeMlp {
    gate: KimiDenseWeight,
    bias: Vec<f32>,
    shared: Option<DenseMlp>,
    experts: Vec<ExpertDesc>,
}

enum KimiFfn {
    Dense(DenseMlp),
    Moe(MoeMlp),
}

struct KimiLayer {
    input_norm: (DeviceBuf, bool),
    post_attn_norm: (DeviceBuf, bool),
    q_a_proj: KimiDenseWeight,
    q_a_norm: (DeviceBuf, bool),
    q_b_proj: KimiDenseWeight,
    kv_a_proj: KimiDenseWeight,
    kv_a_norm: (DeviceBuf, bool),
    w_uk: KimiDenseWeight,
    w_uv: KimiDenseWeight,
    o_proj: KimiDenseWeight,
    ffn: KimiFfn,
}

struct KimiKvCache {
    max_seq: usize,
    kv_latent: Vec<DeviceBuf>, // [max_seq, kv_lora_rank] BF16
    k_pe: Vec<DeviceBuf>,      // [max_seq, rope_dim] BF16
    position: usize,
}

impl KimiKvCache {
    fn new(eng: &CudaEngine, cfg: &KimiTextConfig, max_seq: usize) -> Result<Self> {
        let latent_bytes = max_seq * cfg.kv_lora_rank * 2;
        let rope_bytes = max_seq * cfg.qk_rope_head_dim * 2;
        let mut kv_latent = Vec::with_capacity(cfg.num_hidden_layers);
        let mut k_pe = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            kv_latent.push(eng.alloc_zeroed(latent_bytes)?);
            k_pe.push(eng.alloc_zeroed(rope_bytes)?);
        }
        Ok(Self {
            max_seq,
            kv_latent,
            k_pe,
            position: 0,
        })
    }
}

struct KimiScratch {
    hidden: DeviceBuf,
    normed: DeviceBuf,
    q_a_out: DeviceBuf,
    q_a_normed: DeviceBuf,
    q: DeviceBuf,
    kv_a_out: DeviceBuf,
    q_nope_tmp: DeviceBuf,
    q_pe_tmp: DeviceBuf,
    q_nope_abs: DeviceBuf,
    ctx_tmp: DeviceBuf,
    v_out: DeviceBuf,
    attn_out: DeviceBuf,
    mlp_mid: DeviceBuf,
    mlp_gate: DeviceBuf,
    mlp_up: DeviceBuf,
    mlp_out: DeviceBuf,
    moe_gate: DeviceBuf,
    moe_up: DeviceBuf,
    moe_mid: DeviceBuf,
    moe_out: DeviceBuf,
    router_logits: DeviceBuf,
    logits: DeviceBuf,
}

impl KimiScratch {
    fn new(eng: &CudaEngine, cfg: &KimiTextConfig) -> Result<Self> {
        let c = PREFILL_CHUNK;
        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let q_dim = heads * cfg.q_head_dim();
        let kv_a_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let v_total = heads * cfg.v_head_dim;
        let shared_inter = cfg.moe_intermediate_size * cfg.n_shared_experts;
        let max_inter = cfg.intermediate_size.max(shared_inter).max(1);
        let moe_inter = cfg.moe_intermediate_size.max(1);
        let n_exp = cfg.n_routed_experts.max(1);

        Ok(Self {
            hidden: eng.alloc(c * h * 2)?,
            normed: eng.alloc(c * h * 2)?,
            q_a_out: eng.alloc(c * cfg.q_lora_rank * 2)?,
            q_a_normed: eng.alloc(c * cfg.q_lora_rank * 2)?,
            q: eng.alloc(c * q_dim * 2)?,
            kv_a_out: eng.alloc(c * kv_a_dim * 2)?,
            q_nope_tmp: eng.alloc(heads * cfg.qk_nope_head_dim * 2)?,
            q_pe_tmp: eng.alloc(heads * cfg.qk_rope_head_dim * 2)?,
            q_nope_abs: eng.alloc(heads * cfg.kv_lora_rank * 2)?,
            ctx_tmp: eng.alloc(heads * cfg.kv_lora_rank * 2)?,
            v_out: eng.alloc(c * v_total * 2)?,
            attn_out: eng.alloc(c * h * 2)?,
            mlp_mid: eng.alloc(c * max_inter * 2)?,
            mlp_gate: eng.alloc(c * max_inter * 2)?,
            mlp_up: eng.alloc(c * max_inter * 2)?,
            mlp_out: eng.alloc(c * h * 2)?,
            moe_gate: eng.alloc(moe_inter * 2)?,
            moe_up: eng.alloc(moe_inter * 2)?,
            moe_mid: eng.alloc(moe_inter * 2)?,
            moe_out: eng.alloc(h * 2)?,
            router_logits: eng.alloc(c * n_exp * 2)?,
            logits: eng.alloc(cfg.vocab_size * 2)?,
        })
    }
}

pub struct KimiTensxModel {
    pub cfg: KimiTextConfig,
    pub tokenizer: Tokenizer,
    pub load_seconds: f64,
    pub weight_vram_bytes: usize,
    media_placeholder_token_id: u32,
    eos_ids: Vec<u32>,
    kernels: KimiCudaKernels,
    rope_freqs: DeviceBuf,
    rope_scale: f32,
    embed: EmbedSource,
    final_norm: (DeviceBuf, bool),
    lm_head: KimiDenseWeight,
    layers: Vec<KimiLayer>,
    stage_slab: Option<DeviceBuf>,
    vision: Option<KimiVisionEncoder>,
    expert_cache: Option<KimiExpertCache>,
    kv: Mutex<KimiKvCache>,
    scratch: KimiScratch,
    bundle: TensxBundle,
    /// Mantido por último para destruir o contexto CUDA somente após liberar buffers.
    pub eng: Arc<CudaEngine>,
}

impl KimiTensxModel {
    pub fn load<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        expert_cache_slots: usize,
        verify_sha256: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let bundle = TensxBundle::open(bundle_path)?;
        validate_package(&bundle)?;

        let cfg_bytes = bundle.read_resource("config.json")?;
        let root: KimiRootConfig = serde_json::from_slice(&cfg_bytes)?;
        let mut cfg = root.text_config.clone();
        cfg.tie_word_embeddings = root.effective_tie_word_embeddings();
        cfg.eos_token_id = root.effective_eos_token_id();
        let eos_ids = cfg.eos_ids();
        let media_placeholder_token_id = root.media_placeholder_token_id;

        ensure!(max_seq > 0, "max_seq deve ser >= 1");
        let tokenizer = load_bundle_tokenizer(&bundle)?;
        let eng = CudaEngine::new(0)?;
        eng.bind_current_thread()?;
        let kernels = KimiCudaKernels::load(&eng)?;

        let (freqs, rope_scale) =
            kimi_reference::yarn_frequencies(cfg.yarn_params(), cfg.qk_rope_head_dim)?;
        let freq_bytes: Vec<u8> = freqs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rope_freqs = eng.upload_bytes(&freq_bytes)?;

        // Aloca KV cache latente e scratch buffers antes de medir VRAM livre para pesos.
        let kv = KimiKvCache::new(&eng, &cfg, max_seq)?;
        let scratch = KimiScratch::new(&eng, &cfg)?;
        let final_norm = upload_norm(&bundle, &eng, "language_model.model.norm.weight", verify_sha256)?;
        eng.sync()?;

        let (free_vram, _total_vram) = eng.mem_info()?;
        let has_any_moe =
            cfg.n_routed_experts > 0 && (0..cfg.num_hidden_layers).any(|l| cfg.is_moe_layer(l));
        let max_experts = cfg.num_hidden_layers.saturating_mul(cfg.n_routed_experts);
        let mi_est = cfg.moe_intermediate_size;
        let h_est = cfg.hidden_size;
        let slot_est = align256(mi_est * (h_est / 2))
            + align256(mi_est * (h_est / 32) * 2)
            + align256(mi_est * (h_est / 2))
            + align256(mi_est * (h_est / 32) * 2)
            + align256(h_est * (mi_est / 2))
            + align256(h_est * (mi_est / 32) * 2);
        let requested_slots = if has_any_moe {
            if expert_cache_slots > 0 {
                expert_cache_slots.min(max_experts)
            } else {
                256usize.min(max_experts)
            }
        } else {
            0
        };
        let avail_pool =
            free_vram.saturating_sub(VRAM_HEADROOM_BYTES.saturating_add(MAX_STAGE_SLAB_BYTES));
        let min_slots = if requested_slots == 0 {
            0
        } else {
            (cfg.num_experts_per_tok * 4)
                .max(16)
                .min(requested_slots)
        };
        let min_expert_reserve = min_slots.saturating_mul(slot_est).min(avail_pool / 3);
        let mut vram_budget = avail_pool.saturating_sub(min_expert_reserve);
        let mut max_stage_bytes = 0usize;
        let mut weight_vram_bytes = rope_freqs.bytes + final_norm.0.bytes;

        let embed_name = "language_model.model.embed_tokens.weight";
        let embed = EmbedSource::open(&bundle, embed_name)?;
        let head_name = if cfg.tie_word_embeddings {
            embed_name
        } else {
            "language_model.lm_head.weight"
        };

        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let q_rank = cfg.q_lora_rank;
        let kv_rank = cfg.kv_lora_rank;
        let nope = cfg.qk_nope_head_dim;
        let rope = cfg.qk_rope_head_dim;
        let v_dim = cfg.v_head_dim;
        let mut has_moe = false;
        let mut total_experts = 0usize;
        let mut max_scale_elem_bytes = 2usize;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("language_model.model.layers.{l}");
            let input_norm = upload_norm(&bundle, &eng, &format!("{p}.input_layernorm.weight"), verify_sha256)?;
            let post_attn_norm = upload_norm(
                &bundle,
                &eng,
                &format!("{p}.post_attention_layernorm.weight"),
                verify_sha256,
            )?;
            let q_a_norm = upload_norm(
                &bundle,
                &eng,
                &format!("{p}.self_attn.q_a_layernorm.weight"),
                verify_sha256,
            )?;
            let kv_a_norm = upload_norm(
                &bundle,
                &eng,
                &format!("{p}.self_attn.kv_a_layernorm.weight"),
                verify_sha256,
            )?;
            let norm_bytes =
                input_norm.0.bytes + post_attn_norm.0.bytes + q_a_norm.0.bytes + kv_a_norm.0.bytes;
            weight_vram_bytes += norm_bytes;
            vram_budget = vram_budget.saturating_sub(norm_bytes);

            let qa_b = read_bf16_bytes(&bundle, &format!("{p}.self_attn.q_a_proj.weight"), verify_sha256)?;
            let q_a_proj = KimiDenseWeight::from_bf16_bytes(
                &eng,
                &qa_b,
                q_rank,
                h,
                &mut vram_budget,
                &mut max_stage_bytes,
            )?;
            let qb_b = read_bf16_bytes(&bundle, &format!("{p}.self_attn.q_b_proj.weight"), verify_sha256)?;
            let q_b_proj = KimiDenseWeight::from_bf16_bytes(
                &eng,
                &qb_b,
                heads * (nope + rope),
                q_rank,
                &mut vram_budget,
                &mut max_stage_bytes,
            )?;
            let kva_b = read_bf16_bytes(
                &bundle,
                &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                verify_sha256,
            )?;
            let kv_a_proj = KimiDenseWeight::from_bf16_bytes(
                &eng,
                &kva_b,
                kv_rank + rope,
                h,
                &mut vram_budget,
                &mut max_stage_bytes,
            )?;

            // Divide kv_b_proj [heads * (nope + v_dim), kv_rank] em w_uk e w_uv por cabeça.
            let kvb_b = read_bf16_bytes(&bundle, &format!("{p}.self_attn.kv_b_proj.weight"), verify_sha256)?;
            let mut w_uk_bytes = Vec::with_capacity(heads * nope * kv_rank * 2);
            let mut w_uv_bytes = Vec::with_capacity(heads * v_dim * kv_rank * 2);
            let head_stride_bytes = (nope + v_dim) * kv_rank * 2;
            let nope_bytes = nope * kv_rank * 2;
            for hd in 0..heads {
                let base = hd * head_stride_bytes;
                w_uk_bytes.extend_from_slice(&kvb_b[base..base + nope_bytes]);
                w_uv_bytes.extend_from_slice(&kvb_b[base + nope_bytes..base + head_stride_bytes]);
            }
            let w_uk = KimiDenseWeight::from_bf16_bytes(
                &eng,
                &w_uk_bytes,
                heads * nope,
                kv_rank,
                &mut vram_budget,
                &mut max_stage_bytes,
            )?;
            let w_uv = KimiDenseWeight::from_bf16_bytes(
                &eng,
                &w_uv_bytes,
                heads * v_dim,
                kv_rank,
                &mut vram_budget,
                &mut max_stage_bytes,
            )?;

            let o_b = read_bf16_bytes(&bundle, &format!("{p}.self_attn.o_proj.weight"), verify_sha256)?;
            let o_proj = KimiDenseWeight::from_bf16_bytes(
                &eng,
                &o_b,
                h,
                heads * v_dim,
                &mut vram_budget,
                &mut max_stage_bytes,
            )?;

            weight_vram_bytes += q_a_proj.gpu_bytes()
                + q_b_proj.gpu_bytes()
                + kv_a_proj.gpu_bytes()
                + w_uk.gpu_bytes()
                + w_uv.gpu_bytes()
                + o_proj.gpu_bytes();

            let ffn = if cfg.is_moe_layer(l) {
                has_moe = true;
                let gate_b = read_bf16_bytes(&bundle, &format!("{p}.mlp.gate.weight"), verify_sha256)?;
                let gate = KimiDenseWeight::from_bf16_bytes(
                    &eng,
                    &gate_b,
                    cfg.n_routed_experts,
                    h,
                    &mut vram_budget,
                    &mut max_stage_bytes,
                )?;
                weight_vram_bytes += gate.gpu_bytes();

                let bias = read_f32_vec(
                    &bundle,
                    &format!("{p}.mlp.gate.e_score_correction_bias"),
                    verify_sha256,
                )?;

                let shared = if cfg.n_shared_experts > 0 {
                    let si = cfg.moe_intermediate_size * cfg.n_shared_experts;
                    let sg_b = read_bf16_bytes(
                        &bundle,
                        &format!("{p}.mlp.shared_experts.gate_proj.weight"),
                        verify_sha256,
                    )?;
                    let su_b = read_bf16_bytes(
                        &bundle,
                        &format!("{p}.mlp.shared_experts.up_proj.weight"),
                        verify_sha256,
                    )?;
                    let sd_b = read_bf16_bytes(
                        &bundle,
                        &format!("{p}.mlp.shared_experts.down_proj.weight"),
                        verify_sha256,
                    )?;
                    let sg = KimiDenseWeight::from_bf16_bytes(
                        &eng,
                        &sg_b,
                        si,
                        h,
                        &mut vram_budget,
                        &mut max_stage_bytes,
                    )?;
                    let su = KimiDenseWeight::from_bf16_bytes(
                        &eng,
                        &su_b,
                        si,
                        h,
                        &mut vram_budget,
                        &mut max_stage_bytes,
                    )?;
                    let sd = KimiDenseWeight::from_bf16_bytes(
                        &eng,
                        &sd_b,
                        h,
                        si,
                        &mut vram_budget,
                        &mut max_stage_bytes,
                    )?;
                    weight_vram_bytes += sg.gpu_bytes() + su.gpu_bytes() + sd.gpu_bytes();
                    Some(DenseMlp {
                        gate: sg,
                        up: su,
                        down: sd,
                    })
                } else {
                    None
                };

                let mut experts = Vec::with_capacity(cfg.n_routed_experts);
                for e in 0..cfg.n_routed_experts {
                    let ep = format!("{p}.mlp.experts.{e}");
                    let gate_scale = format!("{ep}.gate_proj.weight_scale");
                    let up_scale = format!("{ep}.up_proj.weight_scale");
                    let down_scale = format!("{ep}.down_proj.weight_scale");
                    let gate_scale_f32 = bundle
                        .segment(&gate_scale)
                        .and_then(|s| s.dtype.as_deref())
                        == Some("F32");
                    let up_scale_f32 = bundle
                        .segment(&up_scale)
                        .and_then(|s| s.dtype.as_deref())
                        == Some("F32");
                    let down_scale_f32 = bundle
                        .segment(&down_scale)
                        .and_then(|s| s.dtype.as_deref())
                        == Some("F32");
                    if gate_scale_f32 || up_scale_f32 || down_scale_f32 {
                        max_scale_elem_bytes = 4;
                    }
                    experts.push(ExpertDesc {
                        gate_packed: format!("{ep}.gate_proj.weight_packed"),
                        gate_scale,
                        gate_scale_f32,
                        up_packed: format!("{ep}.up_proj.weight_packed"),
                        up_scale,
                        up_scale_f32,
                        down_packed: format!("{ep}.down_proj.weight_packed"),
                        down_scale,
                        down_scale_f32,
                    });
                }
                total_experts += experts.len();
                KimiFfn::Moe(MoeMlp {
                    gate,
                    bias,
                    shared,
                    experts,
                })
            } else {
                let g_b = read_bf16_bytes(&bundle, &format!("{p}.mlp.gate_proj.weight"), verify_sha256)?;
                let u_b = read_bf16_bytes(&bundle, &format!("{p}.mlp.up_proj.weight"), verify_sha256)?;
                let d_b = read_bf16_bytes(&bundle, &format!("{p}.mlp.down_proj.weight"), verify_sha256)?;
                let gate = KimiDenseWeight::from_bf16_bytes(
                    &eng,
                    &g_b,
                    cfg.intermediate_size,
                    h,
                    &mut vram_budget,
                    &mut max_stage_bytes,
                )?;
                let up = KimiDenseWeight::from_bf16_bytes(
                    &eng,
                    &u_b,
                    cfg.intermediate_size,
                    h,
                    &mut vram_budget,
                    &mut max_stage_bytes,
                )?;
                let down = KimiDenseWeight::from_bf16_bytes(
                    &eng,
                    &d_b,
                    h,
                    cfg.intermediate_size,
                    &mut vram_budget,
                    &mut max_stage_bytes,
                )?;
                weight_vram_bytes += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
                KimiFfn::Dense(DenseMlp { gate, up, down })
            };

            layers.push(KimiLayer {
                input_norm,
                post_attn_norm,
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                w_uk,
                w_uv,
                o_proj,
                ffn,
            });
        }

        // lm_head fica por último para priorizar as camadas centrais na GPU.
        eng.sync()?;
        let (free_before_head, _) = eng.mem_info()?;
        let live_head_budget = free_before_head.saturating_sub(
            VRAM_HEADROOM_BYTES
                .saturating_add(MAX_STAGE_SLAB_BYTES)
                .saturating_add(min_expert_reserve),
        );
        vram_budget = vram_budget.min(live_head_budget);
        let head_bytes = read_bf16_bytes(&bundle, head_name, verify_sha256)?;
        let lm_head = KimiDenseWeight::from_bf16_bytes(
            &eng,
            &head_bytes,
            cfg.vocab_size,
            cfg.hidden_size,
            &mut vram_budget,
            &mut max_stage_bytes,
        )?;
        weight_vram_bytes += lm_head.gpu_bytes();

        let min_stage = (h.max(q_rank).max(kv_rank).max(heads * (nope + rope)) * 2).max(16);
        let stage_bytes = max_stage_bytes.min(MAX_STAGE_SLAB_BYTES).max(if max_stage_bytes > 0 { min_stage } else { 0 });
        let stage_slab = if stage_bytes > 0 {
            Some(
                eng.alloc(stage_bytes)
                    .with_context(|| format!("Falha ao alocar stage_slab ({stage_bytes}B)"))?,
            )
        } else {
            None
        };

        eng.sync()?;
        let (free_now, _) = eng.mem_info()?;
        let mut actual_slots = 0usize;
        let expert_cache = if has_moe && total_experts > 0 {
            let mi = cfg.moe_intermediate_size;
            let slot_est_actual = align256(mi * (h / 2))
                + align256(mi * (h / 32) * max_scale_elem_bytes)
                + align256(mi * (h / 2))
                + align256(mi * (h / 32) * max_scale_elem_bytes)
                + align256(h * (mi / 2))
                + align256(h * (mi / 32) * max_scale_elem_bytes);
            actual_slots = plan_expert_cache_slots(
                expert_cache_slots,
                total_experts,
                slot_est_actual,
                free_now,
                VRAM_HEADROOM_BYTES,
            );
            let cache = loop {
                match KimiExpertCache::new(
                    &eng,
                    h,
                    cfg.moe_intermediate_size,
                    max_scale_elem_bytes,
                    actual_slots,
                ) {
                    Ok(cache) => break cache,
                    Err(err) if actual_slots > 1 => {
                        let next = (actual_slots / 2).max(1);
                        eprintln!(
                            "[tensx-kimi] Aviso ao alocar expert_cache ({actual_slots} slots): {err}; reduzindo para {next}"
                        );
                        actual_slots = next;
                    }
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!("Falha ao alocar KimiExpertCache ({actual_slots} slots)")
                        });
                    }
                }
            };
            weight_vram_bytes += cache.arena.bytes;
            Some(cache)
        } else {
            None
        };

        eng.sync()?;
        let (free_final, _) = eng.mem_info()?;
        let stage_slots = expert_cache.as_ref().map_or(0, KimiExpertCache::staging_slots);
        eprintln!(
            "[tensx-kimi] Carregado: vram={:.1} MiB, stage_slab={:.1} MiB, expert_cache={}/{} slots, staging={}, vram_livre={:.1} MiB",
            weight_vram_bytes as f64 / (1024.0 * 1024.0),
            stage_bytes as f64 / (1024.0 * 1024.0),
            actual_slots,
            requested_slots,
            stage_slots,
            free_final as f64 / (1024.0 * 1024.0),
        );

        let vision = if let Some(ref vc) = root.vision_config {
            KimiVisionEncoder::try_load(&bundle, &eng, vc, h)?
        } else {
            None
        };

        eng.sync()?;
        Ok(Self {
            cfg,
            tokenizer,
            load_seconds: t0.elapsed().as_secs_f64(),
            weight_vram_bytes,
            media_placeholder_token_id,
            eos_ids,
            kernels,
            rope_freqs,
            rope_scale,
            embed,
            final_norm,
            lm_head,
            layers,
            stage_slab,
            vision,
            expert_cache,
            kv: Mutex::new(kv),
            scratch,
            bundle,
            eng,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.kv.lock().unwrap().max_seq
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn media_placeholder_token_id(&self) -> u32 {
        self.media_placeholder_token_id
    }

    pub fn expert_cache_stats(&self) -> (u64, u64) {
        self.expert_cache
            .as_ref()
            .map_or((0, 0), KimiExpertCache::stats)
    }

    pub fn encode_image_bytes_with_grid(
        &self,
        img_bytes: &[u8],
    ) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let vision = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow!("Este pacote Kimi K2.6 não inclui codificador visual"))?;
        vision.encode_image_bytes_with_grid(img_bytes)
    }

    pub fn encode_image_bytes(&self, img_bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
        let (rows, _, _) = self.encode_image_bytes_with_grid(img_bytes)?;
        Ok(rows)
    }

    fn upload_embeddings_chunk(
        &self,
        tokens: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        vis_cursor: &mut usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let mut flat = vec![0u8; tokens.len() * h * 2];
        for (i, &tok) in tokens.iter().enumerate() {
            let row = if tok == self.media_placeholder_token_id {
                if let Some(vis) = visual_embeds {
                    if *vis_cursor < vis.len() {
                        let r = &vis[*vis_cursor];
                        *vis_cursor += 1;
                        ensure!(r.len() == h, "Dimensão de embedding visual incompatível");
                        r.to_vec()
                    } else {
                        self.embed.read_row_bf16(&self.bundle, tok as usize, h)?
                    }
                } else {
                    self.embed.read_row_bf16(&self.bundle, tok as usize, h)?
                }
            } else {
                self.embed.read_row_bf16(&self.bundle, tok as usize, h)?
            };
            let dst = &mut flat[i * h * 2..(i + 1) * h * 2];
            for (dst_b, &w) in dst.chunks_exact_mut(2).zip(&row) {
                dst_b.copy_from_slice(&w.to_le_bytes());
            }
        }
        self.eng.upload_bytes_range(self.scratch.hidden.ptr, &flat)?;
        // Garante término da cópia antes de liberar `flat`.
        self.eng.sync()
    }

    /// Executa um chunk de `t` (`1 <= t <= PREFILL_CHUNK`) tokens a partir de `start_pos`
    /// e preenche `self.scratch.logits` com os logits do último token do chunk.
    fn forward_chunk(
        &self,
        kv: &mut KimiKvCache,
        t: usize,
        start_pos: usize,
        compute_logits: bool,
    ) -> Result<()> {
        ensure!(t >= 1 && t <= PREFILL_CHUNK, "Chunk inválido: {t}");
        ensure!(start_pos + t <= kv.max_seq, "Sequência excede max_seq ({})", kv.max_seq);

        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_attention_heads;
        let nope = self.cfg.qk_nope_head_dim;
        let rope = self.cfg.qk_rope_head_dim;
        let q_head_dim = nope + rope;
        let q_total = heads * q_head_dim;
        let kv_rank = self.cfg.kv_lora_rank;
        let kv_a_dim = kv_rank + rope;
        let v_dim = self.cfg.v_head_dim;
        let v_total = heads * v_dim;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = self.cfg.attention_scale();
        let stage = self.stage_slab.as_ref();

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Input RMSNorm
            self.kernels.rmsnorm_bf16(
                &self.eng,
                self.scratch.hidden.ptr,
                layer.input_norm.0.ptr,
                self.scratch.normed.ptr,
                t,
                h,
                eps,
                layer.input_norm.1,
            )?;

            // 2. Q_a -> Q_a_norm -> Q_b
            layer
                .q_a_proj
                .gemm(&self.eng, stage, self.scratch.normed.ptr, self.scratch.q_a_out.ptr, t)?;
            self.kernels.rmsnorm_bf16(
                &self.eng,
                self.scratch.q_a_out.ptr,
                layer.q_a_norm.0.ptr,
                self.scratch.q_a_normed.ptr,
                t,
                self.cfg.q_lora_rank,
                eps,
                layer.q_a_norm.1,
            )?;
            layer
                .q_b_proj
                .gemm(&self.eng, stage, self.scratch.q_a_normed.ptr, self.scratch.q.ptr, t)?;

            // 3. KV_a -> c_kv (normed) + k_pe (RoPE) em cache comprimido
            layer
                .kv_a_proj
                .gemm(&self.eng, stage, self.scratch.normed.ptr, self.scratch.kv_a_out.ptr, t)?;

            for ti in 0..t {
                let pos = start_pos + ti;
                let q_row = self.scratch.q.ptr + (ti * q_total * 2) as u64;
                self.kernels.rope_pair_bf16(
                    &self.eng,
                    q_row,
                    self.rope_freqs.ptr,
                    heads,
                    q_head_dim,
                    nope,
                    rope,
                    pos,
                    self.rope_scale,
                )?;

                let kv_a_row = self.scratch.kv_a_out.ptr + (ti * kv_a_dim * 2) as u64;
                let c_kv_dst = kv.kv_latent[l].ptr + (pos * kv_rank * 2) as u64;
                self.kernels.rmsnorm_bf16(
                    &self.eng,
                    kv_a_row,
                    layer.kv_a_norm.0.ptr,
                    c_kv_dst,
                    1,
                    kv_rank,
                    eps,
                    layer.kv_a_norm.1,
                )?;

                let k_pe_dst = kv.k_pe[l].ptr + (pos * rope * 2) as u64;
                self.eng
                    .copy_dtod_async(k_pe_dst, kv_a_row + (kv_rank * 2) as u64, rope * 2)?;
                self.kernels.rope_pair_bf16(
                    &self.eng,
                    k_pe_dst,
                    self.rope_freqs.ptr,
                    1,
                    rope,
                    0,
                    rope,
                    pos,
                    self.rope_scale,
                )?;

                // Separa q_nope [heads, nope] e q_pe [heads, rope]
                for hd in 0..heads {
                    let src_h = q_row + (hd * q_head_dim * 2) as u64;
                    self.eng.copy_dtod_async(
                        self.scratch.q_nope_tmp.ptr + (hd * nope * 2) as u64,
                        src_h,
                        nope * 2,
                    )?;
                    self.eng.copy_dtod_async(
                        self.scratch.q_pe_tmp.ptr + (hd * rope * 2) as u64,
                        src_h + (nope * 2) as u64,
                        rope * 2,
                    )?;
                }

                // 4. MLA absorvido: q_nope @ W_UK -> atenção latente -> ctx @ W_UV^T
                let w_uk_ptr = layer.w_uk.resolve_ptr(&self.eng, stage)?;
                self.kernels.mla_absorb_q_bf16(
                    &self.eng,
                    self.scratch.q_nope_tmp.ptr,
                    w_uk_ptr,
                    self.scratch.q_nope_abs.ptr,
                    heads,
                    nope,
                    kv_rank,
                )?;
                self.kernels.mla_attn_bf16(
                    &self.eng,
                    self.scratch.q_nope_abs.ptr,
                    self.scratch.q_pe_tmp.ptr,
                    kv.kv_latent[l].ptr,
                    kv.k_pe[l].ptr,
                    self.scratch.ctx_tmp.ptr,
                    heads,
                    kv_rank,
                    rope,
                    pos + 1,
                    attn_scale,
                )?;
                let w_uv_ptr = layer.w_uv.resolve_ptr(&self.eng, stage)?;
                self.kernels.mla_project_v_bf16(
                    &self.eng,
                    self.scratch.ctx_tmp.ptr,
                    w_uv_ptr,
                    self.scratch.v_out.ptr + (ti * v_total * 2) as u64,
                    heads,
                    v_dim,
                    kv_rank,
                )?;
            }

            // 5. O_proj + residual
            layer
                .o_proj
                .gemm(&self.eng, stage, self.scratch.v_out.ptr, self.scratch.attn_out.ptr, t)?;
            self.kernels.residual_add_bf16(
                &self.eng,
                self.scratch.hidden.ptr,
                self.scratch.attn_out.ptr,
                t * h,
            )?;

            // 6. Post-attention RMSNorm
            self.kernels.rmsnorm_bf16(
                &self.eng,
                self.scratch.hidden.ptr,
                layer.post_attn_norm.0.ptr,
                self.scratch.normed.ptr,
                t,
                h,
                eps,
                layer.post_attn_norm.1,
            )?;

            // 7. FFN (densa ou MoE)
            match &layer.ffn {
                KimiFfn::Dense(mlp) => {
                    let inter = self.cfg.intermediate_size;
                    mlp.gate.gemm(
                        &self.eng,
                        stage,
                        self.scratch.normed.ptr,
                        self.scratch.mlp_gate.ptr,
                        t,
                    )?;
                    mlp.up.gemm(
                        &self.eng,
                        stage,
                        self.scratch.normed.ptr,
                        self.scratch.mlp_up.ptr,
                        t,
                    )?;
                    self.kernels.swiglu_bf16(
                        &self.eng,
                        self.scratch.mlp_gate.ptr,
                        self.scratch.mlp_up.ptr,
                        self.scratch.mlp_mid.ptr,
                        t * inter,
                    )?;
                    mlp.down.gemm(
                        &self.eng,
                        stage,
                        self.scratch.mlp_mid.ptr,
                        self.scratch.mlp_out.ptr,
                        t,
                    )?;
                }
                KimiFfn::Moe(moe) => {
                    if let Some(ref shared) = moe.shared {
                        let si = self.cfg.moe_intermediate_size * self.cfg.n_shared_experts;
                        shared.gate.gemm(
                            &self.eng,
                            stage,
                            self.scratch.normed.ptr,
                            self.scratch.mlp_gate.ptr,
                            t,
                        )?;
                        shared.up.gemm(
                            &self.eng,
                            stage,
                            self.scratch.normed.ptr,
                            self.scratch.mlp_up.ptr,
                            t,
                        )?;
                        self.kernels.swiglu_bf16(
                            &self.eng,
                            self.scratch.mlp_gate.ptr,
                            self.scratch.mlp_up.ptr,
                            self.scratch.mlp_mid.ptr,
                            t * si,
                        )?;
                        shared.down.gemm(
                            &self.eng,
                            stage,
                            self.scratch.mlp_mid.ptr,
                            self.scratch.mlp_out.ptr,
                            t,
                        )?;
                    } else {
                        self.eng.zero_buf(&self.scratch.mlp_out)?;
                    }

                    let n_exp = self.cfg.n_routed_experts;
                    moe.gate.gemm(
                        &self.eng,
                        stage,
                        self.scratch.normed.ptr,
                        self.scratch.router_logits.ptr,
                        t,
                    )?;
                    let r_u16 = self.eng.download_u16(&self.scratch.router_logits, t * n_exp)?;
                    let cache = self
                        .expert_cache
                        .as_ref()
                        .ok_or_else(|| anyhow!("Cache LRU de especialistas ausente"))?;
                    let mi = self.cfg.moe_intermediate_size;

                    // Agrupa tokens por especialista para eliminar despejos repetidos no prefill
                    let mut grouped: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                    for ti in 0..t {
                        let logits_f32: Vec<f32> = r_u16[ti * n_exp..(ti + 1) * n_exp]
                            .iter()
                            .map(|&w| bf16_to_f32(w))
                            .collect();
                        let routing = kimi_route(
                            &logits_f32,
                            &moe.bias,
                            self.cfg.num_experts_per_tok,
                            self.cfg.n_group,
                            self.cfg.topk_group,
                            self.cfg.norm_topk_prob,
                            self.cfg.routed_scaling_factor,
                        )?;
                        for ew in routing {
                            grouped.entry(ew.index).or_default().push((ti, ew.weight));
                        }
                    }
                    let expert_groups: Vec<(usize, Vec<(usize, f32)>)> =
                        grouped.into_iter().collect();
                    let normed_base = self.scratch.normed.ptr;
                    let mlp_out_base = self.scratch.mlp_out.ptr;
                    let moe_gate_ptr = self.scratch.moe_gate.ptr;
                    let moe_up_ptr = self.scratch.moe_up.ptr;
                    let moe_mid_ptr = self.scratch.moe_mid.ptr;
                    let moe_out_ptr = self.scratch.moe_out.ptr;

                    cache.execute_grouped_moe(
                        &self.eng,
                        &self.bundle,
                        l,
                        &expert_groups,
                        &moe.experts,
                        |slot, tokens| {
                            for &(ti, weight) in tokens {
                                let x_tok = normed_base + (ti * h * 2) as u64;
                                let out_tok = mlp_out_base + (ti * h * 2) as u64;
                                self.kernels.int4_matvec_bf16(
                                    &self.eng,
                                    slot.gate_p,
                                    slot.gate_s,
                                    x_tok,
                                    moe_gate_ptr,
                                    mi,
                                    h,
                                    slot.gate_f32,
                                )?;
                                self.kernels.int4_matvec_bf16(
                                    &self.eng,
                                    slot.up_p,
                                    slot.up_s,
                                    x_tok,
                                    moe_up_ptr,
                                    mi,
                                    h,
                                    slot.up_f32,
                                )?;
                                self.kernels.swiglu_bf16(
                                    &self.eng,
                                    moe_gate_ptr,
                                    moe_up_ptr,
                                    moe_mid_ptr,
                                    mi,
                                )?;
                                self.kernels.int4_matvec_bf16(
                                    &self.eng,
                                    slot.down_p,
                                    slot.down_s,
                                    moe_mid_ptr,
                                    moe_out_ptr,
                                    h,
                                    mi,
                                    slot.down_f32,
                                )?;
                                self.kernels.weighted_add_bf16(
                                    &self.eng,
                                    out_tok,
                                    moe_out_ptr,
                                    weight,
                                    h,
                                )?;
                            }
                            Ok(())
                        },
                    )?;
                }
            }

            self.kernels.residual_add_bf16(
                &self.eng,
                self.scratch.hidden.ptr,
                self.scratch.mlp_out.ptr,
                t * h,
            )?;
        }

        if compute_logits {
            // Norm final + lm_head apenas para o último token do prompt/decode.
            let last_hidden = self.scratch.hidden.ptr + ((t - 1) * h * 2) as u64;
            self.kernels.rmsnorm_bf16(
                &self.eng,
                last_hidden,
                self.final_norm.0.ptr,
                self.scratch.normed.ptr,
                1,
                h,
                eps,
                self.final_norm.1,
            )?;
            self.lm_head
                .gemm(&self.eng, stage, self.scratch.normed.ptr, self.scratch.logits.ptr, 1)?;
        }
        kv.position = start_pos + t;
        Ok(())
    }

    fn prefill_internal(
        &self,
        kv: &mut KimiKvCache,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
    ) -> Result<()> {
        ensure!(!prompt_ids.is_empty(), "Prompt vazio");
        ensure!(
            prompt_ids.len() <= kv.max_seq,
            "Prompt ({}) excede max_seq ({})",
            prompt_ids.len(),
            kv.max_seq
        );
        kv.position = 0;
        if let Some(p) = prefill_progress {
            p.total.store(prompt_ids.len(), Ordering::Relaxed);
            p.done.store(0, Ordering::Relaxed);
            p.cached.store(0, Ordering::Relaxed);
        }

        let mut vis_cursor = 0usize;
        let mut offset = 0usize;
        while offset < prompt_ids.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("Geração cancelada durante prefill");
            }
            let end = (offset + PREFILL_CHUNK).min(prompt_ids.len());
            self.upload_embeddings_chunk(&prompt_ids[offset..end], visual_embeds, &mut vis_cursor)?;
            self.forward_chunk(kv, end - offset, offset, end == prompt_ids.len())?;
            offset = end;
            if let Some(p) = prefill_progress {
                p.done.store(offset, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    pub fn generate_controlled_with_progress<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        _image_grids: &[(usize, usize)],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        self.eng.bind_current_thread()?;
        let mut kv = self.kv.lock().unwrap();
        let t_prefill = Instant::now();
        self.prefill_internal(&mut kv, prompt_ids, visual_embeds, cancel, prefill_progress)?;
        self.eng.sync()?;
        let prefill_seconds = t_prefill.elapsed().as_secs_f64();

        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut token_latencies_ms = Vec::with_capacity(max_new_tokens);
        let mut history = prompt_ids.to_vec();
        let mut rng = SplitMix64::new(sampling.seed);

        let t_decode = Instant::now();
        let mut vis_cursor = 0usize;
        for step in 0..max_new_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            if step > 0 {
                let last_tok = *generated_ids.last().unwrap();
                if kv.position >= kv.max_seq {
                    break;
                }
                let t_tok = Instant::now();
                let pos = kv.position;
                self.upload_embeddings_chunk(&[last_tok], None, &mut vis_cursor)?;
                self.forward_chunk(&mut kv, 1, pos, true)?;
                self.eng.sync()?;
                token_latencies_ms.push(t_tok.elapsed().as_secs_f64() * 1000.0);
            }

            let logits_bf16 = self
                .eng
                .download_u16(&self.scratch.logits, self.cfg.vocab_size)?;
            let next_tok = sample_from_bf16_logits(&logits_bf16, &history, sampling, &mut rng);
            generated_ids.push(next_tok);
            history.push(next_tok);

            let is_eos = stop_on_eos && self.eos_ids.contains(&next_tok);
            if is_eos {
                break;
            }
            if !on_token(next_tok) {
                break;
            }
        }
        let decode_seconds = t_decode.elapsed().as_secs_f64();
        strip_terminal_eos(&mut generated_ids, stop_on_eos, &self.eos_ids);

        Ok(GenerationResult {
            generated_ids,
            prefill_seconds,
            decode_seconds,
            token_latencies_ms,
            spec_proposed: 0,
            spec_accepted: 0,
        })
    }

    pub fn generate_with_sampling<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        self.generate_controlled_with_progress(
            prompt_ids,
            visual_embeds,
            &[],
            max_new_tokens,
            stop_on_eos,
            sampling,
            None,
            None,
            |tid| {
                on_token(tid);
                true
            },
        )
    }

    #[cfg(test)]
    fn test_logits_after_prefill(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.eng.bind_current_thread()?;
        let mut kv = self.kv.lock().unwrap();
        self.prefill_internal(&mut kv, tokens, None, None, None)?;
        self.eng.sync()?;
        let u = self
            .eng
            .download_u16(&self.scratch.logits, self.cfg.vocab_size)?;
        Ok(u.into_iter().map(bf16_to_f32).collect())
    }

    #[cfg(test)]
    fn test_logits_after_decode(&self, token: u32) -> Result<Vec<f32>> {
        self.eng.bind_current_thread()?;
        let mut kv = self.kv.lock().unwrap();
        let mut vc = 0usize;
        self.upload_embeddings_chunk(&[token], None, &mut vc)?;
        let pos = kv.position;
        self.forward_chunk(&mut kv, 1, pos, true)?;
        self.eng.sync()?;
        let u = self
            .eng
            .download_u16(&self.scratch.logits, self.cfg.vocab_size)?;
        Ok(u.into_iter().map(bf16_to_f32).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_reference::Expert;
    use crate::kimi_reference::{DecoderCache, DecoderLayer, FeedForward, Mla, TextDecoder};
    use crate::native_weights::{Bf16Matrix, KimiInt4};
    use base64::Engine as _;
    use serde_json::json;
    use std::fs;
    use tensx_format::compiler::compile_model;

    fn valid_config_json() -> serde_json::Value {
        json!({
            "model_type": "kimi_k25",
            "tie_word_embeddings": false,
            "eos_token_id": 127,
            "media_placeholder_token_id": 126,
            "text_config": {
                "hidden_size": 64,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "q_lora_rank": 32,
                "kv_lora_rank": 32,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 16,
                "vocab_size": 128,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "max_position_embeddings": 64,
                "first_k_dense_replace": 1,
                "moe_layer_freq": 1,
                "moe_intermediate_size": 32,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "scoring_func": "sigmoid",
                "tie_word_embeddings": false,
                "eos_token_id": 127,
                "rope_scaling": {
                    "type": "yarn",
                    "factor": 2.0,
                    "original_max_position_embeddings": 32,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0
                }
            }
        })
    }

    #[test]
    fn validates_kimi_config_variants() {
        let ok = serde_json::to_vec(&valid_config_json()).unwrap();
        assert!(validate_config(&ok).is_ok());

        let mut bad_rope = valid_config_json();
        bad_rope["text_config"]["qk_rope_head_dim"] = json!(15);
        assert!(validate_config(&serde_json::to_vec(&bad_rope).unwrap()).is_err());

        let mut bad_moe = valid_config_json();
        bad_moe["text_config"]["num_experts_per_tok"] = json!(8);
        assert!(validate_config(&serde_json::to_vec(&bad_moe).unwrap()).is_err());

        let mut bad_align = valid_config_json();
        bad_align["text_config"]["moe_intermediate_size"] = json!(24);
        assert!(validate_config(&serde_json::to_vec(&bad_align).unwrap()).is_err());

        assert!(validate_config(br#"{"model_type":"kimi_k25"}"#).is_err());
    }

    #[test]
    fn attention_scale_applies_yarn_mscale_all_dim_squared() {
        let mut real_cfg_val = valid_config_json();
        real_cfg_val["text_config"]["qk_nope_head_dim"] = json!(128);
        real_cfg_val["text_config"]["qk_rope_head_dim"] = json!(64);
        real_cfg_val["text_config"]["rope_scaling"] = json!({
            "type": "yarn",
            "factor": 64.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        });
        let root: KimiRootConfig = serde_json::from_value(real_cfg_val).unwrap();
        let expected = ((192.0f64).sqrt().recip() * (1.0 + 0.1 * 64.0f64.ln()).powi(2)) as f32;
        let actual = root.text_config.attention_scale();
        assert!(
            (actual - expected).abs() < 1e-7,
            "attention_scale mismatch: actual={actual}, expected={expected}"
        );
        // Must be ~2.00474x the unscaled 1/sqrt(192)
        let base = (192.0f32).sqrt().recip();
        let ratio = actual / base;
        assert!(
            (ratio - 2.0047397).abs() < 1e-4,
            "unexpected YaRN attention scale factor: {ratio}"
        );

        // mscale_all_dim = 0.0 -> no scaling
        let mut zero_m = root.text_config.clone();
        zero_m.rope_scaling.as_mut().unwrap().mscale_all_dim = 0.0;
        assert!((zero_m.attention_scale() - base).abs() < 1e-7);

        // factor <= 1.0 -> no scaling
        let mut factor_one = root.text_config.clone();
        factor_one.rope_scaling.as_mut().unwrap().factor = 1.0;
        assert!((factor_one.attention_scale() - base).abs() < 1e-7);

        // No rope_scaling -> no scaling
        let mut no_rs = root.text_config;
        no_rs.rope_scaling = None;
        assert!((no_rs.attention_scale() - base).abs() < 1e-7);
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((self.0 >> 33) as f32) / (u32::MAX as f32 / 2.0);
            (u - 1.0) * scale
        }
        fn next_u8(&mut self) -> u8 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 56) as u8
        }
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blob = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = offset;
            let end = offset + bytes.len();
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            blob.extend_from_slice(bytes);
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + blob.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&blob);
        fs::write(path, out).unwrap();
    }

    fn make_bf16_matrix(rng: &mut Lcg, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            out.extend_from_slice(&f32_to_bf16(rng.next_f32(scale)).to_le_bytes());
        }
        out
    }

    fn make_norm_f32(rng: &mut Lcg, dim: usize) -> (Vec<f32>, Vec<u8>) {
        let mut vals = Vec::with_capacity(dim);
        let mut bytes = Vec::with_capacity(dim * 4);
        for _ in 0..dim {
            let v = 0.8 + rng.next_f32(0.2);
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    }

    fn make_int4(rng: &mut Lcg, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
        let packed_len = rows * (cols / 2);
        let mut packed = Vec::with_capacity(packed_len);
        for _ in 0..packed_len {
            packed.push(rng.next_u8());
        }
        let n_scales = rows * (cols / 32);
        let mut scales = Vec::with_capacity(n_scales);
        let mut s_bytes = Vec::with_capacity(n_scales * 4);
        for _ in 0..n_scales {
            let s = 0.02 + (rng.next_u8() as f32 / 255.0) * 0.03;
            scales.push(s);
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        (packed, scales, s_bytes)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    }

    #[test]
    fn synthetic_kimi_cuda_matches_cpu_reference() {
        if CudaEngine::new(0).is_err() {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        }
        let pid = std::process::id();
        let root_dir = std::env::temp_dir().join(format!("tensx_kimi_parity_{pid}"));
        let src_dir = root_dir.join("src");
        let bundle_path = root_dir.join("model.tensx");
        let _ = fs::remove_dir_all(&root_dir);
        fs::create_dir_all(&src_dir).unwrap();

        let cfg_val = valid_config_json();
        fs::write(src_dir.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();

        // Tokenizer tiktoken sintético mínimo (256 bytes)
        let b64 = base64::engine::general_purpose::STANDARD;
        let tiktoken: String = (0u8..=255)
            .map(|b| format!("{} {b}\n", b64.encode([b])))
            .collect();
        fs::write(src_dir.join("tiktoken.model"), tiktoken).unwrap();
        fs::write(
            src_dir.join("tokenizer_config.json"),
            serde_json::to_vec(&json!({"added_tokens_decoder": {}})).unwrap(),
        )
        .unwrap();

        let h = 64usize;
        let inter = 64usize;
        let mi = 32usize;
        let heads = 2usize;
        let q_rank = 32usize;
        let kv_rank = 32usize;
        let nope = 16usize;
        let rope = 16usize;
        let v_dim = 16usize;
        let vocab = 128usize;
        let n_exp = 4usize;

        let mut rng = Lcg(0x1234_5678_9ABC_DEF0);
        let embed_b = make_bf16_matrix(&mut rng, vocab, h, 0.2);
        let lm_head_b = make_bf16_matrix(&mut rng, vocab, h, 0.2);
        let (final_norm_v, final_norm_b) = make_norm_f32(&mut rng, h);

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            ("language_model.model.embed_tokens.weight".into(), "BF16", vec![vocab, h], embed_b.clone()),
            ("language_model.lm_head.weight".into(), "BF16", vec![vocab, h], lm_head_b.clone()),
            ("language_model.model.norm.weight".into(), "F32", vec![h], final_norm_b),
        ];

        // Guarda dados para construir TextDecoder CPU de referência.
        let mut l_in_norm = Vec::new();
        let mut l_post_norm = Vec::new();
        let mut l_qa_b = Vec::new();
        let mut l_qa_norm = Vec::new();
        let mut l_qb_b = Vec::new();
        let mut l_kva_b = Vec::new();
        let mut l_kva_norm = Vec::new();
        let mut l_kvb_b = Vec::new();
        let mut l_o_b = Vec::new();
        let mut d_gate = Vec::new();
        let mut d_up = Vec::new();
        let mut d_down = Vec::new();
        let mut m_gate = Vec::new();
        let mut m_bias = Vec::new();
        let mut s_gate = Vec::new();
        let mut s_up = Vec::new();
        let mut s_down = Vec::new();
        let mut exp_data: Vec<((Vec<u8>, Vec<f32>), (Vec<u8>, Vec<f32>), (Vec<u8>, Vec<f32>))> = Vec::new();

        for l in 0..2usize {
            let p = format!("language_model.model.layers.{l}");
            let (in_nv, in_nb) = make_norm_f32(&mut rng, h);
            let (pn_nv, pn_nb) = make_norm_f32(&mut rng, h);
            let qa = make_bf16_matrix(&mut rng, q_rank, h, 0.15);
            let (qan_v, qan_b) = make_norm_f32(&mut rng, q_rank);
            let qb = make_bf16_matrix(&mut rng, heads * (nope + rope), q_rank, 0.15);
            let kva = make_bf16_matrix(&mut rng, kv_rank + rope, h, 0.15);
            let (kvan_v, kvan_b) = make_norm_f32(&mut rng, kv_rank);
            let kvb = make_bf16_matrix(&mut rng, heads * (nope + v_dim), kv_rank, 0.15);
            let o = make_bf16_matrix(&mut rng, h, heads * v_dim, 0.15);

            tensors.push((format!("{p}.input_layernorm.weight"), "F32", vec![h], in_nb));
            tensors.push((format!("{p}.post_attention_layernorm.weight"), "F32", vec![h], pn_nb));
            tensors.push((format!("{p}.self_attn.q_a_proj.weight"), "BF16", vec![q_rank, h], qa.clone()));
            tensors.push((format!("{p}.self_attn.q_a_layernorm.weight"), "F32", vec![q_rank], qan_b));
            tensors.push((format!("{p}.self_attn.q_b_proj.weight"), "BF16", vec![heads * (nope + rope), q_rank], qb.clone()));
            tensors.push((format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16", vec![kv_rank + rope, h], kva.clone()));
            tensors.push((format!("{p}.self_attn.kv_a_layernorm.weight"), "F32", vec![kv_rank], kvan_b));
            tensors.push((format!("{p}.self_attn.kv_b_proj.weight"), "BF16", vec![heads * (nope + v_dim), kv_rank], kvb.clone()));
            tensors.push((format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, heads * v_dim], o.clone()));

            l_in_norm.push(in_nv);
            l_post_norm.push(pn_nv);
            l_qa_b.push(qa);
            l_qa_norm.push(qan_v);
            l_qb_b.push(qb);
            l_kva_b.push(kva);
            l_kva_norm.push(kvan_v);
            l_kvb_b.push(kvb);
            l_o_b.push(o);

            if l == 0 {
                let g = make_bf16_matrix(&mut rng, inter, h, 0.12);
                let u = make_bf16_matrix(&mut rng, inter, h, 0.12);
                let d = make_bf16_matrix(&mut rng, h, inter, 0.12);
                tensors.push((format!("{p}.mlp.gate_proj.weight"), "BF16", vec![inter, h], g.clone()));
                tensors.push((format!("{p}.mlp.up_proj.weight"), "BF16", vec![inter, h], u.clone()));
                tensors.push((format!("{p}.mlp.down_proj.weight"), "BF16", vec![h, inter], d.clone()));
                d_gate = g;
                d_up = u;
                d_down = d;
            } else {
                let mg = make_bf16_matrix(&mut rng, n_exp, h, 0.25);
                let mut bias_v = Vec::with_capacity(n_exp);
                let mut bias_b = Vec::with_capacity(n_exp * 4);
                for _ in 0..n_exp {
                    let bv = rng.next_f32(0.05);
                    bias_v.push(bv);
                    bias_b.extend_from_slice(&bv.to_le_bytes());
                }
                let sg = make_bf16_matrix(&mut rng, mi, h, 0.12);
                let su = make_bf16_matrix(&mut rng, mi, h, 0.12);
                let sd = make_bf16_matrix(&mut rng, h, mi, 0.12);
                tensors.push((format!("{p}.mlp.gate.weight"), "BF16", vec![n_exp, h], mg.clone()));
                tensors.push((format!("{p}.mlp.gate.e_score_correction_bias"), "F32", vec![n_exp], bias_b));
                tensors.push((format!("{p}.mlp.shared_experts.gate_proj.weight"), "BF16", vec![mi, h], sg.clone()));
                tensors.push((format!("{p}.mlp.shared_experts.up_proj.weight"), "BF16", vec![mi, h], su.clone()));
                tensors.push((format!("{p}.mlp.shared_experts.down_proj.weight"), "BF16", vec![h, mi], sd.clone()));
                m_gate = mg;
                m_bias = bias_v;
                s_gate = sg;
                s_up = su;
                s_down = sd;

                for e in 0..n_exp {
                    let ep = format!("{p}.mlp.experts.{e}");
                    let (gp, gs, gsb) = make_int4(&mut rng, mi, h);
                    let (up, us, usb) = make_int4(&mut rng, mi, h);
                    let (dp, ds, dsb) = make_int4(&mut rng, h, mi);
                    tensors.push((format!("{ep}.gate_proj.weight_packed"), "I32", vec![mi, h / 8], gp.clone()));
                    tensors.push((format!("{ep}.gate_proj.weight_scale"), "F32", vec![mi, h / 32], gsb));
                    tensors.push((format!("{ep}.up_proj.weight_packed"), "I32", vec![mi, h / 8], up.clone()));
                    tensors.push((format!("{ep}.up_proj.weight_scale"), "F32", vec![mi, h / 32], usb));
                    tensors.push((format!("{ep}.down_proj.weight_packed"), "I32", vec![h, mi / 8], dp.clone()));
                    tensors.push((format!("{ep}.down_proj.weight_scale"), "F32", vec![h, mi / 32], dsb));
                    exp_data.push(((gp, gs), (up, us), (dp, ds)));
                }
            }
        }

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src_dir.join("model.safetensors"), &refs);

        compile_model(&src_dir, &bundle_path, Some("synthetic-kimi"), None, None).unwrap();
        let bundle = TensxBundle::open(&bundle_path).unwrap();
        validate_package(&bundle).unwrap();

        let gpu_model = KimiTensxModel::load(&bundle_path, 32, 8, false).unwrap();

        // Constrói TextDecoder CPU de referência com os mesmos pesos exatos.
        let (freqs, rope_scale) = kimi_reference::yarn_frequencies(gpu_model.cfg.yarn_params(), rope).unwrap();
        let emb_m = Bf16Matrix::new(&embed_b, vocab, h).unwrap();
        let head_m = Bf16Matrix::new(&lm_head_b, vocab, h).unwrap();

        let qa0 = Bf16Matrix::new(&l_qa_b[0], q_rank, h).unwrap();
        let qb0 = Bf16Matrix::new(&l_qb_b[0], heads * (nope + rope), q_rank).unwrap();
        let kva0 = Bf16Matrix::new(&l_kva_b[0], kv_rank + rope, h).unwrap();
        let kvb0 = Bf16Matrix::new(&l_kvb_b[0], heads * (nope + v_dim), kv_rank).unwrap();
        let o0 = Bf16Matrix::new(&l_o_b[0], h, heads * v_dim).unwrap();
        let dg0 = Bf16Matrix::new(&d_gate, inter, h).unwrap();
        let du0 = Bf16Matrix::new(&d_up, inter, h).unwrap();
        let dd0 = Bf16Matrix::new(&d_down, h, inter).unwrap();

        let qa1 = Bf16Matrix::new(&l_qa_b[1], q_rank, h).unwrap();
        let qb1 = Bf16Matrix::new(&l_qb_b[1], heads * (nope + rope), q_rank).unwrap();
        let kva1 = Bf16Matrix::new(&l_kva_b[1], kv_rank + rope, h).unwrap();
        let kvb1 = Bf16Matrix::new(&l_kvb_b[1], heads * (nope + v_dim), kv_rank).unwrap();
        let o1 = Bf16Matrix::new(&l_o_b[1], h, heads * v_dim).unwrap();
        let mg1 = Bf16Matrix::new(&m_gate, n_exp, h).unwrap();
        let sg1 = Bf16Matrix::new(&s_gate, mi, h).unwrap();
        let su1 = Bf16Matrix::new(&s_up, mi, h).unwrap();
        let sd1 = Bf16Matrix::new(&s_down, h, mi).unwrap();

        let exp_mats: Vec<(KimiInt4<'_>, KimiInt4<'_>, KimiInt4<'_>)> = exp_data
            .iter()
            .map(|((gp, gs), (up, us), (dp, ds))| {
                (
                    KimiInt4::new(gp, gs, mi, h).unwrap(),
                    KimiInt4::new(up, us, mi, h).unwrap(),
                    KimiInt4::new(dp, ds, h, mi).unwrap(),
                )
            })
            .collect();
        let ref_experts: Vec<Expert<'_>> = exp_mats
            .iter()
            .map(|(g, u, d)| Expert {
                gate: g,
                up: u,
                down: d,
                swiglu_limit: None,
            })
            .collect();

        let cpu_decoder = TextDecoder {
            embeddings: &emb_m,
            layers: vec![
                DecoderLayer {
                    attention: Mla {
                        q_a: &qa0,
                        q_norm: &l_qa_norm[0],
                        q_b: &qb0,
                        kv_a: &kva0,
                        kv_norm: &l_kva_norm[0],
                        kv_b: &kvb0,
                        out: &o0,
                        heads,
                        nope_dim: nope,
                        rope_dim: rope,
                        value_dim: v_dim,
                        eps: 1e-5,
                        frequencies: freqs.clone(),
                        rope_scale,
                        attention_scale: gpu_model.cfg.attention_scale(),
                        max_seq: 32,
                    },
                    attention_norm: &l_in_norm[0],
                    ffn_norm: &l_post_norm[0],
                    ffn: FeedForward::Dense(Expert {
                        gate: &dg0,
                        up: &du0,
                        down: &dd0,
                        swiglu_limit: None,
                    }),
                    eps: 1e-5,
                },
                DecoderLayer {
                    attention: Mla {
                        q_a: &qa1,
                        q_norm: &l_qa_norm[1],
                        q_b: &qb1,
                        kv_a: &kva1,
                        kv_norm: &l_kva_norm[1],
                        kv_b: &kvb1,
                        out: &o1,
                        heads,
                        nope_dim: nope,
                        rope_dim: rope,
                        value_dim: v_dim,
                        eps: 1e-5,
                        frequencies: freqs,
                        rope_scale,
                        attention_scale: gpu_model.cfg.attention_scale(),
                        max_seq: 32,
                    },
                    attention_norm: &l_in_norm[1],
                    ffn_norm: &l_post_norm[1],
                    ffn: FeedForward::Moe {
                        gate: &mg1,
                        bias: &m_bias,
                        experts: ref_experts,
                        shared: Some(Expert {
                            gate: &sg1,
                            up: &su1,
                            down: &sd1,
                            swiglu_limit: None,
                        }),
                        top_k: 2,
                        groups: 1,
                        selected_groups: 1,
                        normalize: true,
                        scale: 1.5,
                    },
                    eps: 1e-5,
                },
            ],
            final_norm: &final_norm_v,
            lm_head: &head_m,
            eps: 1e-5,
        };

        let mut cpu_cache = DecoderCache::default();
        let prefill_tokens = [3u32, 17, 42];
        let mut cpu_logits = Vec::new();
        for &tok in &prefill_tokens {
            cpu_logits = cpu_decoder.step(tok as usize, &mut cpu_cache).unwrap();
        }
        let gpu_logits = gpu_model.test_logits_after_prefill(&prefill_tokens).unwrap();
        let max_diff = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "Divergência prefill CPU vs GPU: max_diff={max_diff}"
        );
        assert_eq!(argmax(&cpu_logits), argmax(&gpu_logits), "argmax prefill divergiu");

        for next_tok in [5u32, 11u32] {
            let c_logits = cpu_decoder.step(next_tok as usize, &mut cpu_cache).unwrap();
            let g_logits = gpu_model.test_logits_after_decode(next_tok).unwrap();
            let diff = c_logits
                .iter()
                .zip(&g_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 5e-2,
                "Divergência decode token {next_tok}: max_diff={diff}"
            );
            assert_eq!(
                argmax(&c_logits),
                argmax(&g_logits),
                "argmax decode token {next_tok} divergiu"
            );
        }

        let _ = fs::remove_dir_all(&root_dir);
    }

    fn fill_fast_bf16(len_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
        // Generate a small deterministic tile of BF16 values and repeat it for speed in debug builds.
        let tile_elems = 4096usize.min(len_elems);
        let mut rng = Lcg(seed);
        let mut tile = Vec::with_capacity(tile_elems * 2);
        for _ in 0..tile_elems {
            tile.extend_from_slice(&f32_to_bf16(rng.next_f32(scale)).to_le_bytes());
        }
        let total_bytes = len_elems * 2;
        let mut out = Vec::with_capacity(total_bytes);
        while out.len() + tile.len() <= total_bytes {
            out.extend_from_slice(&tile);
        }
        if out.len() < total_bytes {
            out.extend_from_slice(&tile[..total_bytes - out.len()]);
        }
        out
    }

    fn fill_fast_int4(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let packed_bytes = rows * (cols / 2);
        let scale_elems = rows * (cols / 32);
        let mut rng = Lcg(seed);

        let p_tile_len = 4096usize.min(packed_bytes);
        let p_tile: Vec<u8> = (0..p_tile_len).map(|_| rng.next_u8()).collect();
        let mut packed = Vec::with_capacity(packed_bytes);
        while packed.len() + p_tile.len() <= packed_bytes {
            packed.extend_from_slice(&p_tile);
        }
        if packed.len() < packed_bytes {
            packed.extend_from_slice(&p_tile[..packed_bytes - packed.len()]);
        }

        let s_tile_elems = 2048usize.min(scale_elems);
        let mut s_tile = Vec::with_capacity(s_tile_elems * 2);
        for _ in 0..s_tile_elems {
            let s = 0.01 + (rng.next_u8() as f32 / 255.0) * 0.02;
            s_tile.extend_from_slice(&f32_to_bf16(s).to_le_bytes());
        }
        let scale_bytes = scale_elems * 2;
        let mut scales = Vec::with_capacity(scale_bytes);
        while scales.len() + s_tile.len() <= scale_bytes {
            scales.extend_from_slice(&s_tile);
        }
        if scales.len() < scale_bytes {
            scales.extend_from_slice(&s_tile[..scale_bytes - scales.len()]);
        }

        (packed, scales)
    }

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    #[ignore]
    fn benchmark_real_dimensions_single_layer() {
        let pid = std::process::id();
        let root_dir = std::env::temp_dir().join(format!("tensx_kimi_real_bench_{pid}"));
        let _guard = TempDirGuard(root_dir.clone());
        let src_dir = root_dir.join("src");
        let bundle_path = root_dir.join("model.tensx");
        let _ = fs::remove_dir_all(&root_dir);
        fs::create_dir_all(&src_dir).unwrap();

        let h = 7168usize;
        let mi = 2048usize;
        let heads = 64usize;
        let q_rank = 1536usize;
        let kv_rank = 512usize;
        let nope = 128usize;
        let rope = 64usize;
        let v_dim = 128usize;
        let vocab = 256usize;
        let n_exp = 16usize;
        let topk = 8usize;
        let prefill_n = 32usize;
        let decode_n = 16usize;

        let cfg_val = json!({
            "model_type": "kimi_k25",
            "tie_word_embeddings": true,
            "eos_token_id": 255,
            "media_placeholder_token_id": 254,
            "text_config": {
                "hidden_size": h,
                "intermediate_size": 18432,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "num_key_value_heads": heads,
                "q_lora_rank": q_rank,
                "kv_lora_rank": kv_rank,
                "qk_nope_head_dim": nope,
                "qk_rope_head_dim": rope,
                "v_head_dim": v_dim,
                "vocab_size": vocab,
                "rms_norm_eps": 1e-5,
                "rope_theta": 50000.0,
                "max_position_embeddings": 262144,
                "first_k_dense_replace": 0,
                "moe_layer_freq": 1,
                "moe_intermediate_size": mi,
                "n_routed_experts": n_exp,
                "n_shared_experts": 1,
                "num_experts_per_tok": topk,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.827,
                "scoring_func": "sigmoid",
                "tie_word_embeddings": true,
                "eos_token_id": 255,
                "rope_scaling": {
                    "type": "yarn",
                    "factor": 64.0,
                    "original_max_position_embeddings": 4096,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0
                }
            }
        });
        fs::write(src_dir.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();

        let b64 = base64::engine::general_purpose::STANDARD;
        let tiktoken: String = (0u8..=255)
            .map(|b| format!("{} {b}\n", b64.encode([b])))
            .collect();
        fs::write(src_dir.join("tiktoken.model"), tiktoken).unwrap();
        fs::write(
            src_dir.join("tokenizer_config.json"),
            serde_json::to_vec(&json!({"added_tokens_decoder": {}})).unwrap(),
        )
        .unwrap();

        let mut rng = Lcg(0xCAFE_BABE_1234_5678);
        let (_, final_norm_b) = make_norm_f32(&mut rng, h);
        let (in_norm_b, q_a_norm_b, kv_a_norm_b, post_norm_b) = (
            make_norm_f32(&mut rng, h).1,
            make_norm_f32(&mut rng, q_rank).1,
            make_norm_f32(&mut rng, kv_rank).1,
            make_norm_f32(&mut rng, h).1,
        );
        let mut gate_bias = Vec::with_capacity(n_exp * 4);
        for i in 0..n_exp {
            gate_bias.extend_from_slice(&((i as f32) * 0.001).to_le_bytes());
        }

        let p = "language_model.model.layers.0";
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            (
                "language_model.model.embed_tokens.weight".into(),
                "BF16",
                vec![vocab, h],
                fill_fast_bf16(vocab * h, 1, 0.05),
            ),
            (
                "language_model.model.norm.weight".into(),
                "F32",
                vec![h],
                final_norm_b,
            ),
            (
                format!("{p}.input_layernorm.weight"),
                "F32",
                vec![h],
                in_norm_b,
            ),
            (
                format!("{p}.post_attention_layernorm.weight"),
                "F32",
                vec![h],
                post_norm_b,
            ),
            (
                format!("{p}.self_attn.q_a_proj.weight"),
                "BF16",
                vec![q_rank, h],
                fill_fast_bf16(q_rank * h, 2, 0.02),
            ),
            (
                format!("{p}.self_attn.q_a_layernorm.weight"),
                "F32",
                vec![q_rank],
                q_a_norm_b,
            ),
            (
                format!("{p}.self_attn.q_b_proj.weight"),
                "BF16",
                vec![heads * (nope + rope), q_rank],
                fill_fast_bf16(heads * (nope + rope) * q_rank, 3, 0.02),
            ),
            (
                format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                "BF16",
                vec![kv_rank + rope, h],
                fill_fast_bf16((kv_rank + rope) * h, 4, 0.02),
            ),
            (
                format!("{p}.self_attn.kv_a_layernorm.weight"),
                "F32",
                vec![kv_rank],
                kv_a_norm_b,
            ),
            (
                format!("{p}.self_attn.kv_b_proj.weight"),
                "BF16",
                vec![heads * (nope + v_dim), kv_rank],
                fill_fast_bf16(heads * (nope + v_dim) * kv_rank, 5, 0.02),
            ),
            (
                format!("{p}.self_attn.o_proj.weight"),
                "BF16",
                vec![h, heads * v_dim],
                fill_fast_bf16(h * heads * v_dim, 6, 0.02),
            ),
            (
                format!("{p}.mlp.gate.weight"),
                "BF16",
                vec![n_exp, h],
                fill_fast_bf16(n_exp * h, 7, 0.05),
            ),
            (
                format!("{p}.mlp.gate.e_score_correction_bias"),
                "F32",
                vec![n_exp],
                gate_bias,
            ),
            (
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                "BF16",
                vec![mi, h],
                fill_fast_bf16(mi * h, 8, 0.02),
            ),
            (
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                "BF16",
                vec![mi, h],
                fill_fast_bf16(mi * h, 9, 0.02),
            ),
            (
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                "BF16",
                vec![h, mi],
                fill_fast_bf16(h * mi, 10, 0.02),
            ),
        ];

        for e in 0..n_exp {
            let ep = format!("{p}.mlp.experts.{e}");
            let (gp, gs) = fill_fast_int4(mi, h, 100 + e as u64 * 3);
            let (up, us) = fill_fast_int4(mi, h, 101 + e as u64 * 3);
            let (dp, ds) = fill_fast_int4(h, mi, 102 + e as u64 * 3);
            tensors.push((format!("{ep}.gate_proj.weight_packed"), "I32", vec![mi, h / 8], gp));
            tensors.push((format!("{ep}.gate_proj.weight_scale"), "BF16", vec![mi, h / 32], gs));
            tensors.push((format!("{ep}.up_proj.weight_packed"), "I32", vec![mi, h / 8], up));
            tensors.push((format!("{ep}.up_proj.weight_scale"), "BF16", vec![mi, h / 32], us));
            tensors.push((format!("{ep}.down_proj.weight_packed"), "I32", vec![h, mi / 8], dp));
            tensors.push((format!("{ep}.down_proj.weight_scale"), "BF16", vec![h, mi / 32], ds));
        }

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src_dir.join("model.safetensors"), &refs);
        drop(refs);
        drop(tensors);

        compile_model(&src_dir, &bundle_path, Some("kimi-real-dim-bench"), None, None).unwrap();
        let model = KimiTensxModel::load(&bundle_path, 128, 12, false).unwrap();

        let prefill_tokens: Vec<u32> = (0..prefill_n).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let t_prefill = Instant::now();
        let prefill_logits = model.test_logits_after_prefill(&prefill_tokens).unwrap();
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        assert!(prefill_logits.iter().all(|v| v.is_finite()));

        let mut next_tok = argmax(&prefill_logits) as u32;
        let t_decode = Instant::now();
        for _ in 0..decode_n {
            let logits = model.test_logits_after_decode(next_tok).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            next_tok = argmax(&logits) as u32;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let single_layer_decode_ms = decode_ms / decode_n as f64;
        let extrapolated_61_layer_decode_tok_s = 1000.0 / (single_layer_decode_ms * 61.0);
        let (hits, misses) = model.expert_cache_stats();

        let bench_json = json!({
            "model": "kimi_k25",
            "hidden_size": h,
            "n_heads": heads,
            "moe_intermediate_size": mi,
            "prefill_tokens": prefill_n,
            "prefill_ms": prefill_ms,
            "decode_tokens": decode_n,
            "decode_ms": decode_ms,
            "single_layer_decode_ms": single_layer_decode_ms,
            "extrapolated_61_layer_decode_tok_s": extrapolated_61_layer_decode_tok_s,
            "expert_cache_hits": hits,
            "expert_cache_misses": misses,
        });
        println!("BENCH_JSON:{bench_json}");
    }

    #[test]
    fn chunked_pinned_gemm_matches_unchunked() {
        let Ok(eng) = CudaEngine::new(0) else {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        };
        eng.bind_current_thread().unwrap();

        let rows = 96usize;
        let cols = 64usize;
        let mut seed = 123456789u64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.25
        };

        let w_bytes: Vec<u8> = (0..rows * cols)
            .flat_map(|_| f32_to_bf16(next_f()).to_le_bytes())
            .collect();
        let mut gpu_budget = w_bytes.len() * 2;
        let mut pinned_budget = 0usize;
        let mut max_stage = 0usize;
        let w_gpu =
            KimiDenseWeight::from_bf16_bytes(&eng, &w_bytes, rows, cols, &mut gpu_budget, &mut max_stage)
                .unwrap();
        let w_pin = KimiDenseWeight::from_bf16_bytes(
            &eng,
            &w_bytes,
            rows,
            cols,
            &mut pinned_budget,
            &mut max_stage,
        )
        .unwrap();
        let small_slab = eng.alloc(17 * cols * 2).unwrap(); // forces non-even chunking across 96 rows

        for t in [1usize, 3usize] {
            let x_u16: Vec<u16> = (0..t * cols).map(|_| f32_to_bf16(next_f())).collect();
            let x_bytes: Vec<u8> = x_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_dev = eng.upload_bytes(&x_bytes).unwrap();
            let y_gpu = eng.alloc(t * rows * 2).unwrap();
            let y_pin = eng.alloc(t * rows * 2).unwrap();

            w_gpu.gemm(&eng, None, x_dev.ptr, y_gpu.ptr, t).unwrap();
            w_pin
                .gemm(&eng, Some(&small_slab), x_dev.ptr, y_pin.ptr, t)
                .unwrap();
            eng.sync().unwrap();

            let a = eng.download_u16(&y_gpu, t * rows).unwrap();
            let b = eng.download_u16(&y_pin, t * rows).unwrap();
            assert_eq!(a, b, "chunked Pinned gemm (t={t}) must match Gpu gemm exactly");
        }
    }

    #[test]
    fn plan_expert_cache_slots_caps_to_free_vram() {
        // Kimi K2.6 INT4 expert: mi=2048, h=7168 -> ~23.62 MiB
        let slot_bytes = align256(2048 * 3584)
            + align256(2048 * 224 * 2)
            + align256(2048 * 3584)
            + align256(2048 * 224 * 2)
            + align256(7168 * 1024)
            + align256(7168 * 64 * 2);
        let total_experts = 60 * 384;
        let free_after = 3000 * 1024 * 1024;
        let slots = plan_expert_cache_slots(
            1050,
            total_experts,
            slot_bytes,
            free_after,
            VRAM_HEADROOM_BYTES,
        );
        assert_eq!(slots, (free_after - VRAM_HEADROOM_BYTES) / slot_bytes);
        assert!(slots < 1050);
        assert!(slots * slot_bytes <= free_after - VRAM_HEADROOM_BYTES);

        assert_eq!(
            plan_expert_cache_slots(1050, total_experts, slot_bytes, 500 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            1
        );
        assert_eq!(
            plan_expert_cache_slots(1050, 0, slot_bytes, 8 * 1024 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            0
        );
        assert_eq!(
            plan_expert_cache_slots(0, total_experts, slot_bytes, 8 * 1024 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            256
        );
    }
}

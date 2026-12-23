//! Executor nativo Rust + CUDA para **DeepSeek V4.1 Flash (`deepseek_v41`)**.
//! Suporta:
//! - Hyper-Connections (HC) com Sinkhorn (`hc_mult`, `hc_sinkhorn_iters`, `hc_eps`)
//! - Engram N-gram hash lookup **zero-VRAM direto no `mmap`**
//! - Atenção híbrida: Sliding Window + Compressor + Indexer + Candidate Blocks em dois níveis
//! - Roteador MoE `sqrtsoftplus` com viés textual e visual (`bias_vl`)
//! - Cache LRU de especialistas FP4 E2M1x2 + UE8M0 na VRAM, lendo do `mmap` sob demanda
//! - Encoder visual opcional (`DeepseekVisionEncoder`)

use crate::bundle_tokenizer::load_bundle_tokenizer;
use crate::deepseek_engram::{EngramLayout, NgramHashState};
use crate::deepseek_reference::{candidate_blocks, index_topk, precompute_rope_angles};
pub use crate::deepseek_vision::DeepseekVisionConfig;
use crate::deepseek_vision::DeepseekVisionEncoder;
use crate::moe_reference::deepseek_route;
use crate::sampling::{sample_from_bf16_logits, SplitMix64};
use crate::{strip_terminal_eos, GenerationResult, PrefillProgress, SamplingParams};
use anyhow::{anyhow, bail, ensure, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tensx_cuda::deepseek::DeepseekCudaKernels;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf, PinnedBuf};
use tensx_format::TensxBundle;
use tokenizers::Tokenizer;

// ============================================================================
// 1. Config structs & validation
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct DeepseekRootConfig {
    pub model_type: String,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default)]
    pub quantization_config: Option<DeepseekQuantConfig>,
    pub text_config: DeepseekTextConfig,
    #[serde(default)]
    pub vision_config: Option<DeepseekVisionConfig>,
}

fn default_eos_token_id() -> u32 {
    1
}
fn default_image_token_id() -> u32 {
    129_264
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeepseekQuantConfig {
    #[serde(default)]
    pub quant_method: String,
    #[serde(default)]
    pub activation_scheme: Option<String>,
    #[serde(default = "default_block_size")]
    pub weight_block_size: [usize; 2],
    #[serde(default)]
    pub scale_fmt: Option<String>,
    #[serde(default)]
    pub expert_dtype: Option<String>,
}

fn default_block_size() -> [usize; 2] {
    [32, 32]
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeepseekRopeScaling {
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default = "default_one_f32")]
    pub factor: f32,
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f32,
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f32,
    #[serde(default)]
    pub original_max_position_embeddings: usize,
}

fn default_one_f32() -> f32 {
    1.0
}
fn default_beta_fast() -> f32 {
    32.0
}
fn default_beta_slow() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_rms_eps() -> f32 {
    1e-20
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_compress_rope_theta() -> f32 {
    160_000.0
}
fn default_hc_eps() -> f32 {
    1e-6
}
fn default_hc_sinkhorn() -> usize {
    20
}
fn default_candidate_source() -> i64 {
    -1
}
fn default_engram_pad() -> usize {
    2
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeepseekTextConfig {
    #[serde(default)]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_one_usize")]
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    #[serde(default)]
    pub swiglu_limit: f32,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<DeepseekRopeScaling>,
    pub n_routed_experts: usize,
    #[serde(default = "default_one_usize")]
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_one_f32")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_one_f32")]
    pub gate_temp: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    #[serde(default = "default_compress_rope_theta")]
    pub compress_rope_theta: f32,
    #[serde(default)]
    pub kv_source_layer_ids: Vec<usize>,
    #[serde(default)]
    pub index_source_layer_ids: Vec<usize>,
    #[serde(default)]
    pub index_n_heads: usize,
    #[serde(default)]
    pub index_head_dim: usize,
    #[serde(default)]
    pub index_topk: usize,
    #[serde(default = "default_candidate_source")]
    pub candidate_source_layer_id: i64,
    #[serde(default)]
    pub candidate_topk_blocks: usize,
    #[serde(default)]
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    #[serde(default = "default_hc_sinkhorn")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,
    #[serde(default)]
    pub engram_layer_ids: Vec<usize>,
    #[serde(default)]
    pub engram_num_embeddings: Vec<usize>,
    #[serde(default = "default_one_usize")]
    pub engram_max_ngram_size: usize,
    #[serde(default)]
    pub engram_vocab_size: usize,
    #[serde(default)]
    pub engram_n_heads: usize,
    #[serde(default)]
    pub engram_head_dim: usize,
    #[serde(default = "default_engram_pad")]
    pub engram_pad_token_id: usize,
    #[serde(default)]
    pub engram_compressed_vocab_size: usize,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
}

fn default_one_usize() -> usize {
    1
}

pub fn validate_config(config_bytes: &[u8]) -> Result<()> {
    let root: DeepseekRootConfig =
        serde_json::from_slice(config_bytes).context("config.json DeepSeek V4.1 inválido")?;
    ensure!(
        root.model_type == "deepseek_v41",
        "model_type inválido para DeepSeek V4.1: {}",
        root.model_type
    );
    let c = &root.text_config;
    ensure!(
        c.vocab_size > 0
            && c.hidden_size > 0
            && c.moe_intermediate_size > 0
            && c.num_hidden_layers > 0
            && c.num_hidden_layers <= 512
            && c.num_attention_heads > 0
            && c.head_dim > 0
            && c.qk_rope_head_dim > 0
            && c.qk_rope_head_dim <= c.head_dim
            && c.qk_rope_head_dim % 2 == 0
            && c.q_lora_rank > 0
            && c.o_lora_rank > 0
            && c.o_groups > 0
            && c.num_attention_heads % c.o_groups == 0
            && c.n_routed_experts > 0
            && c.num_experts_per_tok > 0
            && c.num_experts_per_tok <= c.n_routed_experts
            && c.n_shared_experts == 1
            && c.sliding_window > 0
            && c.hc_mult > 0
            && c.hc_sinkhorn_iters > 0
            && c.hc_eps.is_finite()
            && c.hc_eps > 0.0
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && c.rope_theta.is_finite()
            && c.rope_theta > 0.0
            && c.routed_scaling_factor.is_finite()
            && c.routed_scaling_factor >= 0.0
            && c.gate_temp.is_finite()
            && c.gate_temp > 0.0,
        "Parâmetros text_config DeepSeek V4.1 inválidos"
    );
    // O config oficial tem 43 entradas para 40 camadas backbone + 3 MTP.
    ensure!(
        c.compress_ratios.len() >= c.num_hidden_layers,
        "compress_ratios curto demais: {} < {}",
        c.compress_ratios.len(),
        c.num_hidden_layers
    );
    for &lid in &c.kv_source_layer_ids {
        ensure!(
            lid < c.num_hidden_layers && c.compress_ratios[lid] > 0,
            "kv_source_layer_id inválido: {lid}"
        );
    }
    for &lid in &c.index_source_layer_ids {
        ensure!(
            lid < c.num_hidden_layers && c.compress_ratios[lid] > 0,
            "index_source_layer_id inválido: {lid}"
        );
    }
    if !c.index_source_layer_ids.is_empty() {
        ensure!(
            c.index_n_heads > 0 && c.index_head_dim > 0 && c.index_topk > 0,
            "Configuração do indexador inválida"
        );
    }
    if c.candidate_source_layer_id >= 0 {
        let cs = c.candidate_source_layer_id as usize;
        ensure!(
            cs < c.num_hidden_layers
                && c.candidate_block_size > 0
                && c.candidate_topk_blocks > 0,
            "Configuração de candidate blocks inválida"
        );
    }
    ensure!(
        c.engram_layer_ids.len() == c.engram_num_embeddings.len(),
        "engram_layer_ids e engram_num_embeddings têm tamanhos diferentes"
    );
    for &lid in &c.engram_layer_ids {
        ensure!(lid < c.num_hidden_layers, "engram_layer_id inválido: {lid}");
    }
    if !c.engram_layer_ids.is_empty() {
        ensure!(
            c.engram_max_ngram_size >= 2
                && c.engram_n_heads > 0
                && c.engram_head_dim > 0
                && c.engram_head_dim % 32 == 0,
            "Configuração Engram inválida"
        );
    }
    Ok(())
}

// ============================================================================
// 2. Tensor name resolution (canonical + HF alias fallback) & package check
// ============================================================================

fn find_tensor_name(bundle: &TensxBundle, canonical: &str) -> Option<String> {
    if bundle.segment(canonical).is_some() {
        return Some(canonical.to_string());
    }
    let hf_prefixed = format!("model.{canonical}");
    if bundle.segment(&hf_prefixed).is_some() {
        return Some(hf_prefixed);
    }
    let hf_alt = canonical
        .replace(".attn.", ".self_attn.")
        .replace(".ffn.", ".mlp.")
        .replace(".bias", ".e_score_correction_bias");
    if bundle.segment(&hf_alt).is_some() {
        return Some(hf_alt);
    }
    let hf_alt2 = format!("model.{hf_alt}");
    if bundle.segment(&hf_alt2).is_some() {
        return Some(hf_alt2);
    }
    None
}

fn find_scale_name(bundle: &TensxBundle, weight_name: &str) -> Option<String> {
    let base = weight_name.strip_suffix(".weight")?;
    let s1 = format!("{base}.scale");
    if bundle.segment(&s1).is_some() {
        return Some(s1);
    }
    let s2 = format!("{base}.weight_scale_inv");
    if bundle.segment(&s2).is_some() {
        return Some(s2);
    }
    None
}

fn is_fp8_dtype(dt: Option<&str>) -> bool {
    matches!(dt, Some("F8_E4M3") | Some("FP8_E4M3FN") | Some("FP8") | Some("U8"))
}

fn is_fp4_dtype(dt: Option<&str>) -> bool {
    matches!(
        dt,
        Some("F4_E2M1") | Some("FP4_E2M1") | Some("I8") | Some("U8")
    )
}

fn check_linear_present(bundle: &TensxBundle, canonical: &str) -> Result<()> {
    let wname = find_tensor_name(bundle, canonical)
        .with_context(|| format!("Tensor linear ausente: {canonical}"))?;
    let seg = bundle.segment(&wname).unwrap();
    let dt = seg.dtype.as_deref();
    if dt == Some("BF16") || dt == Some("F32") || dt == Some("F16") {
        return Ok(());
    }
    if is_fp8_dtype(dt) || is_fp4_dtype(dt) {
        ensure!(
            find_scale_name(bundle, &wname).is_some(),
            "Escala ausente para tensor quantizado {wname}"
        );
        return Ok(());
    }
    bail!("Dtype não suportado em {wname}: {:?}", dt)
}

fn check_any_present(bundle: &TensxBundle, canonical: &str) -> Result<()> {
    find_tensor_name(bundle, canonical)
        .with_context(|| format!("Tensor ausente: {canonical}"))?;
    Ok(())
}

pub fn validate_package(bundle: &TensxBundle) -> Result<()> {
    let cfg_bytes = bundle.read_resource("config.json")?;
    validate_config(&cfg_bytes)?;
    let root: DeepseekRootConfig = serde_json::from_slice(&cfg_bytes)?;
    let c = &root.text_config;
    let has_vision = root
        .vision_config
        .as_ref()
        .is_some_and(|v| v.num_hidden_layers > 0);
    let kv_sources: HashSet<usize> = c.kv_source_layer_ids.iter().copied().collect();
    let idx_sources: HashSet<usize> = c.index_source_layer_ids.iter().copied().collect();
    let eng_layers: HashSet<usize> = c.engram_layer_ids.iter().copied().collect();

    check_any_present(bundle, "embed.weight")?;
    check_linear_present(bundle, "head.weight")?;
    check_any_present(bundle, "norm.weight")?;

    for l in 0..c.num_hidden_layers {
        let p = format!("layers.{l}");
        for s in [
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_attn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.attn_sink",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
            "ffn.gate.bias",
        ] {
            check_any_present(bundle, &format!("{p}.{s}"))?;
        }
        if has_vision {
            check_any_present(bundle, &format!("{p}.ffn.gate.bias_vl"))?;
        }
        for s in [
            "attn.wq_a.weight",
            "attn.wq_b.weight",
            "attn.wkv.weight",
            "attn.wo_a.weight",
            "attn.wo_b.weight",
            "ffn.gate.weight",
            "ffn.shared_experts.w1.weight",
            "ffn.shared_experts.w2.weight",
            "ffn.shared_experts.w3.weight",
        ] {
            check_linear_present(bundle, &format!("{p}.{s}"))?;
        }

        if kv_sources.contains(&l) {
            check_any_present(bundle, &format!("{p}.attn.compressor.norm.weight"))?;
            check_linear_present(bundle, &format!("{p}.attn.compressor.wkv.weight"))?;
            if c.compress_ratios[l] > 1 {
                check_linear_present(bundle, &format!("{p}.attn.compressor.wgate.weight"))?;
            }
        }
        if idx_sources.contains(&l) {
            check_linear_present(bundle, &format!("{p}.attn.indexer.wq_b.weight"))?;
            check_linear_present(bundle, &format!("{p}.attn.indexer.weights_proj.weight"))?;
            if kv_sources.contains(&l) {
                check_linear_present(bundle, &format!("{p}.attn.indexer.wk.weight"))?;
                check_any_present(bundle, &format!("{p}.attn.indexer.k_norm.weight"))?;
            }
        }
        if eng_layers.contains(&l) {
            check_linear_present(bundle, &format!("{p}.engram.embed.weight"))?;
            check_linear_present(bundle, &format!("{p}.engram.wkv.weight"))?;
            check_any_present(bundle, &format!("{p}.engram.q_weight"))?;
            check_any_present(bundle, &format!("{p}.engram.k_weight"))?;
        }
        for e in 0..c.n_routed_experts {
            for w in ["w1", "w2", "w3"] {
                check_linear_present(bundle, &format!("{p}.ffn.experts.{e}.{w}.weight"))?;
            }
        }
    }
    Ok(())
}

// ============================================================================
// 3. Conversion helpers & hybrid GPU/Pinned linear weights
// ============================================================================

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

#[inline]
fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        return f32::NAN;
    }
    2.0_f32.powi(b as i32 - 127)
}

#[inline]
fn e4m3fn_to_f32(b: u8) -> f32 {
    let exp = (b >> 3) & 15;
    let mant = b & 7;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * 2.0_f32.powi(-9)
    } else {
        (1.0 + mant as f32 / 8.0) * 2.0_f32.powi(exp as i32 - 7)
    };
    if b & 128 != 0 { -mag } else { mag }
}

fn read_f32_vec(bundle: &TensxBundle, canonical: &str, verify: bool) -> Result<Vec<f32>> {
    let name = find_tensor_name(bundle, canonical)
        .with_context(|| format!("Tensor ausente: {canonical}"))?;
    let raw = bundle.read_raw_bytes(&name, verify)?;
    match raw.dtype.as_str() {
        "F32" => Ok(raw
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => bail!("Dtype inesperado em {name}: {other}"),
    }
}

fn read_norm_buf(
    bundle: &TensxBundle,
    eng: &CudaEngine,
    canonical: &str,
    verify: bool,
) -> Result<(DeviceBuf, bool)> {
    let name = find_tensor_name(bundle, canonical)
        .with_context(|| format!("Norm ausente: {canonical}"))?;
    let raw = bundle.read_raw_bytes(&name, verify)?;
    match raw.dtype.as_str() {
        "F32" => Ok((eng.upload_bytes(&raw.bytes)?, true)),
        "BF16" => Ok((eng.upload_bytes(&raw.bytes)?, false)),
        other => bail!("Dtype inválido em norm {name}: {other}"),
    }
}

enum LinearWeight {
    GpuFp8 {
        w: DeviceBuf,
        s: DeviceBuf,
        rows: usize,
        cols: usize,
        block_r: usize,
        block_c: usize,
    },
    GpuFp4 {
        packed: DeviceBuf,
        s: DeviceBuf,
        rows: usize,
        cols: usize,
    },
    GpuBf16 {
        w: DeviceBuf,
        rows: usize,
        cols: usize,
    },
    PinnedFp8 {
        w: PinnedBuf,
        s: PinnedBuf,
        rows: usize,
        cols: usize,
        block_r: usize,
        block_c: usize,
    },
    PinnedBf16 {
        w: PinnedBuf,
        rows: usize,
        cols: usize,
    },
}

impl LinearWeight {
    fn load(
        bundle: &TensxBundle,
        eng: &CudaEngine,
        canonical: &str,
        block_size: [usize; 2],
        vram_budget: &mut usize,
        verify: bool,
    ) -> Result<Self> {
        let wname = find_tensor_name(bundle, canonical)
            .with_context(|| format!("Peso linear ausente: {canonical}"))?;
        let seg = bundle.segment(&wname).unwrap();
        let shape = seg
            .shape
            .clone()
            .with_context(|| format!("Shape ausente em {wname}"))?;
        ensure!(shape.len() == 2, "Shape 2D esperado em {wname}: {:?}", shape);
        let rows = shape[0];
        let cols_stored = shape[1];
        let dt = seg.dtype.as_deref().unwrap_or("BF16");

        if let Some(sname) = find_scale_name(bundle, &wname) {
            let sseg = bundle.segment(&sname).unwrap();
            let s_shape = sseg
                .shape
                .clone()
                .with_context(|| format!("Shape ausente em {sname}"))?;
            let w_raw = bundle.read_raw_bytes(&wname, verify)?;
            let s_raw = bundle.read_raw_bytes(&sname, verify)?;

            if is_fp4_dtype(Some(dt)) && s_raw.bytes.len() == rows * (cols_stored * 2 / 32) {
                let cols = cols_stored * 2;
                let packed = eng.upload_bytes(&w_raw.bytes)?;
                let s = eng.upload_bytes(&s_raw.bytes)?;
                *vram_budget = vram_budget.saturating_sub(packed.bytes + s.bytes);
                return Ok(Self::GpuFp4 {
                    packed,
                    s,
                    rows,
                    cols,
                });
            }

            let br = block_size[0].max(1);
            let bc = block_size[1].max(1);
            let (block_r, block_c) = if s_raw.bytes.len() == rows.div_ceil(br) * cols_stored.div_ceil(bc) {
                (br, bc)
            } else {
                (
                    (rows / s_shape[0].max(1)).max(br.min(rows).max(1)),
                    (cols_stored / s_shape[1].max(1)).max(bc.min(cols_stored).max(1)),
                )
            };
            let need = w_raw.bytes.len() + s_raw.bytes.len();
            if *vram_budget >= need {
                let uploaded = eng
                    .upload_bytes(&w_raw.bytes)
                    .and_then(|w| eng.upload_bytes(&s_raw.bytes).map(|s| (w, s)));
                match uploaded {
                    Ok((w, s)) => {
                        *vram_budget = vram_budget.saturating_sub(w.bytes + s.bytes);
                        return Ok(Self::GpuFp8 {
                            w,
                            s,
                            rows,
                            cols: cols_stored,
                            block_r,
                            block_c,
                        });
                    }
                    Err(_) => {
                        *vram_budget = 0;
                    }
                }
            }
            let mut pw = eng.alloc_pinned(w_raw.bytes.len())?;
            pw.as_mut_slice()[..w_raw.bytes.len()].copy_from_slice(&w_raw.bytes);
            let mut ps = eng.alloc_pinned(s_raw.bytes.len())?;
            ps.as_mut_slice()[..s_raw.bytes.len()].copy_from_slice(&s_raw.bytes);
            return Ok(Self::PinnedFp8 {
                w: pw,
                s: ps,
                rows,
                cols: cols_stored,
                block_r,
                block_c,
            });
        }

        // Dense BF16 / F32 / WXE1
        let raw = bundle.read_raw_bytes(&wname, verify)?;
        let bf16_bytes: Vec<u8> = match raw.dtype.as_str() {
            "BF16" => raw.bytes,
            "F32" => raw
                .bytes
                .chunks_exact(4)
                .flat_map(|c| {
                    f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes()
                })
                .collect(),
            other => bail!("Dtype não suportado em {wname}: {other}"),
        };
        if *vram_budget >= bf16_bytes.len() {
            match eng.upload_bytes(&bf16_bytes) {
                Ok(w) => {
                    *vram_budget = vram_budget.saturating_sub(w.bytes);
                    return Ok(Self::GpuBf16 {
                        w,
                        rows,
                        cols: cols_stored,
                    });
                }
                Err(_) => {
                    *vram_budget = 0;
                }
            }
        }
        let mut pw = eng.alloc_pinned(bf16_bytes.len())?;
        pw.as_mut_slice()[..bf16_bytes.len()].copy_from_slice(&bf16_bytes);
        Ok(Self::PinnedBf16 {
            w: pw,
            rows,
            cols: cols_stored,
        })
    }

    fn from_bf16_u16(
        eng: &CudaEngine,
        data: &[u16],
        rows: usize,
        cols: usize,
        vram_budget: &mut usize,
    ) -> Result<Self> {
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        if *vram_budget >= bytes.len() {
            match eng.upload_bytes(bytes) {
                Ok(w) => {
                    *vram_budget = vram_budget.saturating_sub(w.bytes);
                    return Ok(Self::GpuBf16 { w, rows, cols });
                }
                Err(_) => {
                    *vram_budget = 0;
                }
            }
        }
        let mut pw = eng.alloc_pinned(bytes.len())?;
        pw.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        Ok(Self::PinnedBf16 { w: pw, rows, cols })
    }

    #[allow(dead_code)]
    fn vram_bytes(&self) -> usize {
        match self {
            Self::GpuFp8 { w, s, .. } => w.bytes + s.bytes,
            Self::GpuFp4 { packed, s, .. } => packed.bytes + s.bytes,
            Self::GpuBf16 { w, .. } => w.bytes,
            Self::PinnedFp8 { .. } | Self::PinnedBf16 { .. } => 0,
        }
    }

    #[allow(dead_code)]
    fn rows(&self) -> usize {
        match self {
            Self::GpuFp8 { rows, .. }
            | Self::GpuFp4 { rows, .. }
            | Self::GpuBf16 { rows, .. }
            | Self::PinnedFp8 { rows, .. }
            | Self::PinnedBf16 { rows, .. } => *rows,
        }
    }

    fn matvec(
        &self,
        eng: &CudaEngine,
        k: &DeepseekCudaKernels,
        x_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        stream_w: &DeviceBuf,
        stream_s: &DeviceBuf,
    ) -> Result<()> {
        match self {
            Self::GpuFp8 {
                w,
                s,
                rows,
                cols,
                block_r,
                block_c,
            } => k.fp8_matvec(
                eng,
                w.ptr,
                s.ptr,
                x_ptr,
                out_ptr,
                *rows as i32,
                *cols as i32,
                *block_r as i32,
                *block_c as i32,
            ),
            Self::GpuFp4 {
                packed,
                s,
                rows,
                cols,
            } => k.fp4_matvec(eng, packed.ptr, s.ptr, x_ptr, out_ptr, *rows as i32, *cols as i32),
            Self::GpuBf16 { w, rows, cols } => {
                eng.bf16_gemm_nt(x_ptr, w.ptr, out_ptr, 1, *rows as i32, *cols as i32)
            }
            Self::PinnedFp8 {
                w,
                s,
                rows,
                cols,
                block_r,
                block_c,
            } => {
                if w.bytes <= stream_w.bytes && s.bytes <= stream_s.bytes {
                    eng.copy_htod_async(stream_w.ptr, w.ptr, w.bytes)?;
                    eng.copy_htod_async(stream_s.ptr, s.ptr, s.bytes)?;
                    k.fp8_matvec(
                        eng,
                        stream_w.ptr,
                        stream_s.ptr,
                        x_ptr,
                        out_ptr,
                        *rows as i32,
                        *cols as i32,
                        *block_r as i32,
                        *block_c as i32,
                    )
                } else {
                    let br = (*block_r).max(1);
                    let bc = (*block_c).max(1);
                    let scale_cols = cols.div_ceil(bc);
                    let max_rows_by_w = (stream_w.bytes / (*cols).max(1)).max(br);
                    let max_s_rows_by_s = (stream_s.bytes / scale_cols.max(1)).max(1);
                    let max_rows_by_s = max_s_rows_by_s * br;
                    let chunk_rows = ((max_rows_by_w.min(max_rows_by_s) / br).max(1)) * br;
                    let mut row0 = 0usize;
                    while row0 < *rows {
                        let cr = (*rows - row0).min(chunk_rows);
                        let w_off = row0 * (*cols);
                        let w_len = cr * (*cols);
                        let s_row0 = row0 / br;
                        let s_rows = cr.div_ceil(br);
                        let s_off = s_row0 * scale_cols;
                        let s_len = s_rows * scale_cols;
                        ensure!(
                            w_len <= stream_w.bytes && s_len <= stream_s.bytes,
                            "Chunk FP8 ({w_len}B/{s_len}B) excede slab ({}B/{}B)",
                            stream_w.bytes,
                            stream_s.bytes
                        );
                        eng.copy_htod_async(stream_w.ptr, unsafe { w.ptr.add(w_off) }, w_len)?;
                        eng.copy_htod_async(stream_s.ptr, unsafe { s.ptr.add(s_off) }, s_len)?;
                        k.fp8_matvec(
                            eng,
                            stream_w.ptr,
                            stream_s.ptr,
                            x_ptr,
                            out_ptr + (row0 * 2) as u64,
                            cr as i32,
                            *cols as i32,
                            br as i32,
                            bc as i32,
                        )?;
                        row0 += cr;
                    }
                    Ok(())
                }
            }
            Self::PinnedBf16 { w, rows, cols } => {
                if w.bytes <= stream_w.bytes {
                    eng.copy_htod_async(stream_w.ptr, w.ptr, w.bytes)?;
                    eng.bf16_gemm_nt(x_ptr, stream_w.ptr, out_ptr, 1, *rows as i32, *cols as i32)
                } else {
                    let row_bytes = (*cols).max(1) * 2;
                    let chunk_rows = (stream_w.bytes / row_bytes).max(1);
                    let mut row0 = 0usize;
                    while row0 < *rows {
                        let cr = (*rows - row0).min(chunk_rows);
                        let byte_off = row0 * row_bytes;
                        let byte_len = cr * row_bytes;
                        ensure!(
                            byte_len <= stream_w.bytes,
                            "Linha BF16 ({byte_len}B) excede slab ({}B)",
                            stream_w.bytes
                        );
                        eng.copy_htod_async(stream_w.ptr, unsafe { w.ptr.add(byte_off) }, byte_len)?;
                        eng.bf16_gemm_nt(
                            x_ptr,
                            stream_w.ptr,
                            out_ptr + (row0 * 2) as u64,
                            1,
                            cr as i32,
                            *cols as i32,
                        )?;
                        row0 += cr;
                    }
                    Ok(())
                }
            }
        }
    }
}

struct HostF32Linear {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl HostF32Linear {
    fn load(bundle: &TensxBundle, canonical: &str, verify: bool) -> Result<Self> {
        let name = find_tensor_name(bundle, canonical)
            .with_context(|| format!("Tensor F32 ausente: {canonical}"))?;
        let seg = bundle.segment(&name).unwrap();
        let shape = seg
            .shape
            .clone()
            .with_context(|| format!("Shape ausente em {name}"))?;
        ensure!(shape.len() == 2, "Shape 2D esperado em {name}");
        let rows = shape[0];
        let cols = shape[1];
        let data = if let Some(sname) = find_scale_name(bundle, &name) {
            let sseg = bundle.segment(&sname).unwrap();
            let ss = sseg.shape.as_deref().unwrap_or(&[1, 1]);
            let br = (rows / ss[0].max(1)).max(1);
            let bc = (cols / ss[1].max(1)).max(1);
            let w_raw = bundle.read_raw_bytes(&name, verify)?;
            let s_raw = bundle.read_raw_bytes(&sname, verify)?;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let sc = ue8m0_to_f32(s_raw.bytes[(r / br) * ss[1] + c / bc]);
                    out[r * cols + c] = e4m3fn_to_f32(w_raw.bytes[r * cols + c]) * sc;
                }
            }
            out
        } else {
            read_f32_vec(bundle, canonical, verify)?
        };
        Ok(Self { data, rows, cols })
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            out[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
        }
    }
}

// ============================================================================
// 4. Pre-allocated LRU Expert Cache (FP4 E2M1x2 + UE8M0, or BF16/FP8 fallback)
// ============================================================================

#[derive(Copy, Clone)]
enum ExpertMatrixKind {
    Fp4 {
        rows: usize,
        cols: usize,
    },
    Fp8 {
        rows: usize,
        cols: usize,
        block_r: usize,
        block_c: usize,
    },
    Bf16 {
        rows: usize,
        cols: usize,
    },
}

#[derive(Copy, Clone)]
struct ExpertMatrixLayout {
    kind: ExpertMatrixKind,
    off_w: usize,
    w_bytes: usize,
    off_s: usize,
    s_bytes: usize,
}

#[derive(Copy, Clone)]
struct ExpertSlotLayout {
    w1: ExpertMatrixLayout,
    w2: ExpertMatrixLayout,
    w3: ExpertMatrixLayout,
    slot_bytes: usize,
}

#[derive(Copy, Clone)]
struct ExpertMatrixView {
    kind: ExpertMatrixKind,
    w_ptr: CuDevicePtr,
    s_ptr: CuDevicePtr,
}

impl ExpertMatrixView {
    fn matvec(
        &self,
        eng: &CudaEngine,
        k: &DeepseekCudaKernels,
        x_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
    ) -> Result<()> {
        match self.kind {
            ExpertMatrixKind::Fp4 { rows, cols } => {
                k.fp4_matvec(eng, self.w_ptr, self.s_ptr, x_ptr, out_ptr, rows as i32, cols as i32)
            }
            ExpertMatrixKind::Fp8 {
                rows,
                cols,
                block_r,
                block_c,
            } => k.fp8_matvec(
                eng,
                self.w_ptr,
                self.s_ptr,
                x_ptr,
                out_ptr,
                rows as i32,
                cols as i32,
                block_r as i32,
                block_c as i32,
            ),
            ExpertMatrixKind::Bf16 { rows, cols } => {
                eng.bf16_gemm_nt(x_ptr, self.w_ptr, out_ptr, 1, rows as i32, cols as i32)
            }
        }
    }
}

#[derive(Copy, Clone)]
struct ExpertSlotView {
    w1: ExpertMatrixView,
    w2: ExpertMatrixView,
    w3: ExpertMatrixView,
}

struct DeepseekExpertCache {
    arena: DeviceBuf,
    layout: ExpertSlotLayout,
    slots: usize,
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    last_used: Vec<u64>,
    staging: Vec<PinnedBuf>,
    staging_inflight: Vec<Option<usize>>,
    dma_ev_cursor: usize,
    clock: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
}

impl DeepseekExpertCache {
    fn probe_matrix(
        bundle: &TensxBundle,
        canonical: &str,
        block_size: [usize; 2],
        cursor: &mut usize,
    ) -> Result<ExpertMatrixLayout> {
        let wname = find_tensor_name(bundle, canonical)
            .with_context(|| format!("Peso expert ausente: {canonical}"))?;
        let seg = bundle.segment(&wname).unwrap();
        let shape = seg.shape.clone().context("Shape ausente em expert")?;
        ensure!(shape.len() == 2, "Shape 2D esperado em expert {wname}: {:?}", shape);
        let rows = shape[0];
        let cols_stored = shape[1];
        let dt = seg.dtype.as_deref().unwrap_or("BF16");

        let (kind, w_bytes, s_bytes) = if let Some(sname) = find_scale_name(bundle, &wname) {
            let sseg = bundle.segment(&sname).unwrap();
            let fallback_shape = [rows, 1];
            let s_shape = sseg.shape.as_deref().unwrap_or(&fallback_shape);
            let s_bytes: usize = s_shape.iter().product();
            let w_bytes = rows * cols_stored;
            if is_fp4_dtype(Some(dt)) && s_bytes == rows * ((cols_stored * 2) / 32) {
                (
                    ExpertMatrixKind::Fp4 {
                        rows,
                        cols: cols_stored * 2,
                    },
                    w_bytes,
                    s_bytes,
                )
            } else {
                let br = block_size[0].max(1);
                let bc = block_size[1].max(1);
                let (block_r, block_c) =
                    if s_bytes == rows.div_ceil(br) * cols_stored.div_ceil(bc) {
                        (br, bc)
                    } else {
                        (
                            (rows / s_shape[0].max(1)).max(1),
                            (cols_stored / s_shape[1].max(1)).max(1),
                        )
                    };
                (
                    ExpertMatrixKind::Fp8 {
                        rows,
                        cols: cols_stored,
                        block_r,
                        block_c,
                    },
                    w_bytes,
                    s_bytes,
                )
            }
        } else {
            (
                ExpertMatrixKind::Bf16 {
                    rows,
                    cols: cols_stored,
                },
                rows * cols_stored * 2,
                0,
            )
        };

        let off_w = *cursor;
        *cursor += align256(w_bytes);
        let off_s = *cursor;
        if s_bytes > 0 {
            *cursor += align256(s_bytes);
        }
        Ok(ExpertMatrixLayout {
            kind,
            off_w,
            w_bytes,
            off_s,
            s_bytes,
        })
    }

    fn probe_slot_layout(bundle: &TensxBundle, block_size: [usize; 2]) -> Result<ExpertSlotLayout> {
        let mut cursor = 0usize;
        let base = "layers.0.ffn.experts.0";
        let w1 = Self::probe_matrix(bundle, &format!("{base}.w1.weight"), block_size, &mut cursor)?;
        let w2 = Self::probe_matrix(bundle, &format!("{base}.w2.weight"), block_size, &mut cursor)?;
        let w3 = Self::probe_matrix(bundle, &format!("{base}.w3.weight"), block_size, &mut cursor)?;
        Ok(ExpertSlotLayout {
            w1,
            w2,
            w3,
            slot_bytes: cursor,
        })
    }

    fn new(eng: &CudaEngine, layout: ExpertSlotLayout, slots: usize) -> Result<Self> {
        let slots = slots.max(1);
        let total = layout
            .slot_bytes
            .checked_mul(slots)
            .ok_or_else(|| anyhow!("Overflow no tamanho do cache LRU de especialistas DeepSeek"))?;
        let arena = eng.alloc(total)?;
        let n_stage = 12usize.min(slots).max(1);
        let mut staging = Vec::with_capacity(n_stage);
        for i in 0..n_stage {
            match eng.alloc_pinned(layout.slot_bytes) {
                Ok(buf) => staging.push(buf),
                Err(err) if i > 0 => {
                    eprintln!("[tensx-deepseek] Aviso ao alocar staging pinned #{i}: {err}; usando {i} slots");
                    break;
                }
                Err(err) => return Err(err),
            }
        }
        let n_stage_actual = staging.len();
        Ok(Self {
            arena,
            layout,
            slots,
            map: HashMap::with_capacity(slots),
            owner: vec![None; slots],
            last_used: vec![0; slots],
            staging,
            staging_inflight: vec![None; n_stage_actual],
            dma_ev_cursor: 0,
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }

    fn staging_slots(&self) -> usize {
        self.staging.len()
    }

    fn slot_view(&self, slot: usize) -> ExpertSlotView {
        let base = self.arena.ptr + (slot * self.layout.slot_bytes) as u64;
        let mk = |ml: ExpertMatrixLayout| ExpertMatrixView {
            kind: ml.kind,
            w_ptr: base + ml.off_w as u64,
            s_ptr: if ml.s_bytes > 0 {
                base + ml.off_s as u64
            } else {
                0
            },
        };
        ExpertSlotView {
            w1: mk(self.layout.w1),
            w2: mk(self.layout.w2),
            w3: mk(self.layout.w3),
        }
    }

    /// Executa especialistas agrupados por `expert_id`:
    /// Fase 1 roda imediatamente todos os hits da VRAM.
    /// Fase 2 processa misses em ondas com `pread` paralelo direto para `PinnedBuf` staging
    /// + `dma_stream` dedicado (zero alocação de heap extra, zero `eng.sync()` por especialista).
    fn execute_grouped_moe<F>(
        &mut self,
        bundle: &TensxBundle,
        eng: &CudaEngine,
        layer: usize,
        expert_groups: &[(usize, Vec<(usize, f32)>)],
        mut run_expert: F,
    ) -> Result<()>
    where
        F: FnMut(ExpertSlotView, &[(usize, f32)]) -> Result<()>,
    {
        if expert_groups.is_empty() {
            return Ok(());
        }
        // Fase 1: hits na VRAM
        let mut misses: Vec<(usize, &[(usize, f32)])> = Vec::new();
        for (eid, tokens) in expert_groups {
            if let Some(&slot) = self.map.get(&(layer, *eid)) {
                self.clock = self.clock.wrapping_add(1);
                self.last_used[slot] = self.clock;
                self.hits += 1;
                run_expert(self.slot_view(slot), tokens)?;
            } else {
                misses.push((*eid, tokens.as_slice()));
            }
        }
        if misses.is_empty() {
            return Ok(());
        }

        // Fase 2: misses em ondas via pread paralelo direto para staging pinned + dma_stream
        let wave_cap = self.staging.len().min(self.slots).max(1);
        let slot_bytes = self.layout.slot_bytes;
        let layout = self.layout;
        for wave in misses.chunks(wave_cap) {
            let w = wave.len();
            for k in 0..w {
                if let Some(ev) = self.staging_inflight[k].take() {
                    eng.wait_dma_event_host(ev)?;
                }
            }

            // Divide cada staging buffer em fatias disjuntas para w1/w2/w3 (+ scales quando houver)
            enum LoadTask<'a> {
                Direct { name: String, dst: &'a mut [u8], expected: usize },
                Bf16Weight { name: String, dst: &'a mut [u8], expected: usize },
            }
            let mut tasks: Vec<LoadTask<'_>> = Vec::with_capacity(w * 6);
            for (k, pb) in self.staging[..w].iter_mut().enumerate() {
                let eid = wave[k].0;
                let base = format!("layers.{layer}.ffn.experts.{eid}");
                let full = &mut pb.as_mut_slice()[..slot_bytes];

                // w1
                let (w1_w_area, rest) = full.split_at_mut(align256(layout.w1.w_bytes));
                let rest = if layout.w1.s_bytes > 0 {
                    let (w1_s_area, r) = rest.split_at_mut(align256(layout.w1.s_bytes));
                    let wname = find_tensor_name(bundle, &format!("{base}.w1.weight"))
                        .with_context(|| format!("Peso expert ausente: {base}.w1.weight"))?;
                    let sname = find_scale_name(bundle, &wname)
                        .with_context(|| format!("Scale expert ausente para {wname}"))?;
                    tasks.push(LoadTask::Direct { name: wname, dst: &mut w1_w_area[..layout.w1.w_bytes], expected: layout.w1.w_bytes });
                    tasks.push(LoadTask::Direct { name: sname, dst: &mut w1_s_area[..layout.w1.s_bytes], expected: layout.w1.s_bytes });
                    r
                } else {
                    let wname = find_tensor_name(bundle, &format!("{base}.w1.weight"))
                        .with_context(|| format!("Peso expert ausente: {base}.w1.weight"))?;
                    tasks.push(LoadTask::Bf16Weight { name: wname, dst: &mut w1_w_area[..layout.w1.w_bytes], expected: layout.w1.w_bytes });
                    rest
                };

                // w2
                let (w2_w_area, rest) = rest.split_at_mut(align256(layout.w2.w_bytes));
                let rest = if layout.w2.s_bytes > 0 {
                    let (w2_s_area, r) = rest.split_at_mut(align256(layout.w2.s_bytes));
                    let wname = find_tensor_name(bundle, &format!("{base}.w2.weight"))
                        .with_context(|| format!("Peso expert ausente: {base}.w2.weight"))?;
                    let sname = find_scale_name(bundle, &wname)
                        .with_context(|| format!("Scale expert ausente para {wname}"))?;
                    tasks.push(LoadTask::Direct { name: wname, dst: &mut w2_w_area[..layout.w2.w_bytes], expected: layout.w2.w_bytes });
                    tasks.push(LoadTask::Direct { name: sname, dst: &mut w2_s_area[..layout.w2.s_bytes], expected: layout.w2.s_bytes });
                    r
                } else {
                    let wname = find_tensor_name(bundle, &format!("{base}.w2.weight"))
                        .with_context(|| format!("Peso expert ausente: {base}.w2.weight"))?;
                    tasks.push(LoadTask::Bf16Weight { name: wname, dst: &mut w2_w_area[..layout.w2.w_bytes], expected: layout.w2.w_bytes });
                    rest
                };

                // w3
                let (w3_w_area, w3_s_area) = rest.split_at_mut(align256(layout.w3.w_bytes));
                if layout.w3.s_bytes > 0 {
                    let wname = find_tensor_name(bundle, &format!("{base}.w3.weight"))
                        .with_context(|| format!("Peso expert ausente: {base}.w3.weight"))?;
                    let sname = find_scale_name(bundle, &wname)
                        .with_context(|| format!("Scale expert ausente para {wname}"))?;
                    tasks.push(LoadTask::Direct { name: wname, dst: &mut w3_w_area[..layout.w3.w_bytes], expected: layout.w3.w_bytes });
                    tasks.push(LoadTask::Direct { name: sname, dst: &mut w3_s_area[..layout.w3.s_bytes], expected: layout.w3.s_bytes });
                } else {
                    let wname = find_tensor_name(bundle, &format!("{base}.w3.weight"))
                        .with_context(|| format!("Peso expert ausente: {base}.w3.weight"))?;
                    tasks.push(LoadTask::Bf16Weight { name: wname, dst: &mut w3_w_area[..layout.w3.w_bytes], expected: layout.w3.w_bytes });
                }
            }

            tasks.into_par_iter().try_for_each(|task| -> Result<()> {
                match task {
                    LoadTask::Direct { name, dst, expected } => {
                        let n = bundle.read_tensor_into(&name, dst)?;
                        ensure!(n == expected, "Tamanho inesperado em {name}: {n} != {expected}");
                    }
                    LoadTask::Bf16Weight { name, dst, expected } => {
                        let seg = bundle.segment(&name).unwrap();
                        if seg.codec == "raw" && seg.dtype.as_deref() == Some("BF16") {
                            let n = bundle.read_raw_into(&name, dst)?;
                            ensure!(n == expected, "Tamanho inesperado em {name}: {n} != {expected}");
                        } else {
                            let raw = bundle.read_raw_bytes(&name, false)?;
                            let bytes = match raw.dtype.as_str() {
                                "BF16" => raw.bytes,
                                "F32" => raw
                                    .bytes
                                    .chunks_exact(4)
                                    .flat_map(|c| {
                                        f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes()
                                    })
                                    .collect(),
                                other => bail!("Dtype não suportado em expert {name}: {other}"),
                            };
                            ensure!(bytes.len() == expected, "Tamanho inesperado em {name}: {} != {expected}", bytes.len());
                            dst.copy_from_slice(&bytes);
                        }
                    }
                }
                Ok(())
            })?;

            eng.dma_wait_compute()?;

            let mut used_in_wave = vec![false; self.slots];
            let mut scheduled: Vec<(ExpertSlotView, &[(usize, f32)], usize)> = Vec::with_capacity(w);
            for (k, &(eid, tokens)) in wave.iter().enumerate() {
                self.misses += 1;
                let victim = self
                    .owner
                    .iter()
                    .enumerate()
                    .position(|(i, o)| o.is_none() && !used_in_wave[i])
                    .or_else(|| {
                        self.last_used
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !used_in_wave[*i])
                            .min_by_key(|(_, &ts)| ts)
                            .map(|(i, _)| i)
                    })
                    .unwrap_or(0);
                used_in_wave[victim] = true;
                if let Some(old_key) = self.owner[victim].take() {
                    self.map.remove(&old_key);
                }

                let dst_ptr = self.arena.ptr + (victim * slot_bytes) as u64;
                let ev_idx = self.dma_ev_cursor % 256;
                self.dma_ev_cursor = self.dma_ev_cursor.wrapping_add(1);
                eng.copy_htod_on_dma(dst_ptr, self.staging[k].ptr, slot_bytes, ev_idx)?;
                self.staging_inflight[k] = Some(ev_idx);

                self.clock = self.clock.wrapping_add(1);
                self.owner[victim] = Some((layer, eid));
                self.last_used[victim] = self.clock;
                self.map.insert((layer, eid), victim);
                scheduled.push((self.slot_view(victim), tokens, ev_idx));
            }

            for (view, tokens, ev_idx) in scheduled {
                eng.compute_wait_dma(ev_idx)?;
                run_expert(view, tokens)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 5. Layer structures & runtime state
// ============================================================================

struct EngramLayer {
    layer_hash_index: usize,
    embed_w_name: String,
    embed_s_name: String,
    wkv: LinearWeight,
    q_weight: DeviceBuf,
    k_weight: DeviceBuf,
    w_is_bf16: bool,
}

struct CompressorLayer {
    #[allow(dead_code)]
    ratio: usize,
    norm: DeviceBuf,
    norm_is_f32: bool,
    wkv: HostF32Linear,
    wgate: Option<HostF32Linear>,
}

struct IndexerLayer {
    owns_k: bool,
    is_candidate_source: bool,
    uses_candidates: bool,
    wq_b: LinearWeight,
    weights_proj: LinearWeight,
    wk: Option<LinearWeight>,
    k_norm: Option<(DeviceBuf, bool)>,
}

struct DeepseekLayer {
    engram: Option<EngramLayer>,
    hc_attn_fn: HostF32Linear,
    hc_attn_scale: DeviceBuf,
    hc_attn_base: DeviceBuf,
    attn_norm: DeviceBuf,
    attn_norm_is_f32: bool,
    attn_sink: DeviceBuf,
    wq_a: LinearWeight,
    q_norm: DeviceBuf,
    q_norm_is_f32: bool,
    wq_b: LinearWeight,
    wkv: LinearWeight,
    kv_norm: DeviceBuf,
    kv_norm_is_f32: bool,
    wo_a_groups: Vec<LinearWeight>,
    wo_b: LinearWeight,
    compress_ratio: usize,
    is_kv_source: bool,
    is_index_source: bool,
    compressor: Option<CompressorLayer>,
    indexer: Option<IndexerLayer>,
    hc_ffn_fn: HostF32Linear,
    hc_ffn_scale: DeviceBuf,
    hc_ffn_base: DeviceBuf,
    ffn_norm: DeviceBuf,
    ffn_norm_is_f32: bool,
    gate_w: LinearWeight,
    gate_bias: Vec<f32>,
    gate_bias_vl: Option<Vec<f32>>,
    shared_w1: LinearWeight,
    shared_w2: LinearWeight,
    shared_w3: LinearWeight,
}

struct DeepseekRuntime {
    engram_hash: Option<NgramHashState>,
    expert_cache: DeepseekExpertCache,
    window_kv_cache: Vec<DeviceBuf>,
    compress_kv_cache: Vec<Option<DeviceBuf>>,
    index_k_cache: Vec<Option<DeviceBuf>>,
    comp_kv_state: Vec<Option<Vec<Vec<f32>>>>,
    comp_score_state: Vec<Option<Vec<Vec<f32>>>>,
    shared_compress_layer: Option<usize>,
    shared_index_layer: Option<usize>,
    shared_topk_idxs: Vec<i32>,
    shared_candidates: Option<Vec<bool>>,
    // Scratch buffers
    h_a: DeviceBuf,
    h_b: DeviceBuf,
    chunk_normed: DeviceBuf,
    chunk_moe_acc: DeviceBuf,
    chunk_hc_post: DeviceBuf,
    chunk_hc_comb: DeviceBuf,
    sub_in: DeviceBuf,
    normed: DeviceBuf,
    qr: DeviceBuf,
    q: DeviceBuf,
    kv_tok: DeviceBuf,
    kv_combined: DeviceBuf,
    attn_o: DeviceBuf,
    o_grouped: DeviceBuf,
    proj_out: DeviceBuf,
    gate_logits: DeviceBuf,
    e_gate: DeviceBuf,
    e_up: DeviceBuf,
    e_mid: DeviceBuf,
    e_out: DeviceBuf,
    eng_in: DeviceBuf,
    eng_kv: DeviceBuf,
    comp_latent: DeviceBuf,
    idx_q: DeviceBuf,
    idx_w: DeviceBuf,
    idx_k_tmp: DeviceBuf,
    idx_scores: DeviceBuf,
    hc_mixes_dev: DeviceBuf,
    hc_pre_dev: DeviceBuf,
    hc_post_dev: DeviceBuf,
    hc_comb_dev: DeviceBuf,
    topk_idxs_dev: DeviceBuf,
    logits_dev: DeviceBuf,
    stream_w: DeviceBuf,
    stream_s: DeviceBuf,
}

impl DeepseekRuntime {
    fn reset_kv(&mut self) {
        for c in &mut self.comp_kv_state {
            if let Some(v) = c {
                v.clear();
            }
        }
        for c in &mut self.comp_score_state {
            if let Some(v) = c {
                v.clear();
            }
        }
        if let Some(eh) = &mut self.engram_hash {
            eh.reset();
        }
        self.shared_compress_layer = None;
        self.shared_index_layer = None;
        self.shared_topk_idxs.clear();
        self.shared_candidates = None;
    }
}

// ============================================================================
// 6. DeepseekTensxModel
// ============================================================================

const PREFILL_CHUNK: usize = 256;
const VRAM_HEADROOM_BYTES: usize = 896 * 1024 * 1024;
const MAX_STREAM_SLAB_BYTES: usize = 64 * 1024 * 1024;
const MAX_SCALE_SLAB_BYTES: usize = 8 * 1024 * 1024;

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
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

pub struct DeepseekTensxModel {
    pub eng: Arc<CudaEngine>,
    pub cfg: DeepseekTextConfig,
    pub tokenizer: Tokenizer,
    pub load_seconds: f64,
    pub weight_vram_bytes: usize,
    kernels: DeepseekCudaKernels,
    bundle: TensxBundle,
    max_seq: usize,
    image_token_id: u32,
    eos_token_id: u32,
    embed_name: String,
    embed_dtype: String,
    embed_wxe1: Option<tensx_format::Wxe1FrameIndex>,
    layers: Vec<DeepseekLayer>,
    final_norm: DeviceBuf,
    final_norm_is_f32: bool,
    head: LinearWeight,
    window_freqs_dev: DeviceBuf,
    compress_freqs_dev: DeviceBuf,
    vision_cfg: Option<DeepseekVisionConfig>,
    has_vision: bool,
    vision: Mutex<Option<DeepseekVisionEncoder>>,
    runtime: Mutex<DeepseekRuntime>,
}

impl DeepseekTensxModel {
    pub fn load<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        expert_cache_slots: usize,
        verify_sha256: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let bundle = TensxBundle::open(bundle_path.as_ref())?;
        validate_package(&bundle)?;
        let cfg_bytes = bundle.read_resource("config.json")?;
        let root: DeepseekRootConfig = serde_json::from_slice(&cfg_bytes)?;
        let cfg = root.text_config.clone();
        let tokenizer = load_bundle_tokenizer(&bundle)?;
        let block_size = root
            .quantization_config
            .as_ref()
            .map(|q| q.weight_block_size)
            .unwrap_or([32, 32]);

        let eng = CudaEngine::new(0)?;
        eng.bind_current_thread()?;
        let kernels = DeepseekCudaKernels::load(&eng)?;

        let (free_initial, _total_vram) = eng.mem_info()?;

        let embed_name = find_tensor_name(&bundle, "embed.weight")
            .ok_or_else(|| anyhow!("embed.weight ausente"))?;
        let embed_dtype = bundle
            .segment(&embed_name)
            .and_then(|s| s.dtype.clone())
            .unwrap_or_else(|| "BF16".to_string());
        let embed_wxe1 = if bundle
            .segment(&embed_name)
            .is_some_and(|s| s.codec == "exponent3")
        {
            Some(bundle.index_wxe1_frames(&embed_name)?)
        } else {
            None
        };

        let engram_layout = EngramLayout::from_config(
            &cfg.engram_layer_ids,
            &cfg.engram_num_embeddings,
            cfg.engram_max_ngram_size,
            cfg.engram_vocab_size,
            cfg.engram_n_heads,
            cfg.engram_head_dim,
        );
        let engram_hash = match engram_layout.as_ref() {
            Some(layout) => Some(NgramHashState::new(
                layout.clone(),
                &tokenizer,
                cfg.engram_pad_token_id,
                cfg.engram_compressed_vocab_size,
                max_seq,
            )?),
            None => None,
        };

        let kv_sources: HashSet<usize> = cfg.kv_source_layer_ids.iter().copied().collect();
        let idx_sources: HashSet<usize> = cfg.index_source_layer_ids.iter().copied().collect();
        let has_vision_cfg = root
            .vision_config
            .as_ref()
            .is_some_and(|v| v.num_hidden_layers > 0);

        // Aloca TODOS os buffers fixos (norma final, RoPE, KV caches e scratch buffers)
        // antes de medir VRAM livre para pesos densos e cache LRU de especialistas.
        let (final_norm, final_norm_is_f32) =
            read_norm_buf(&bundle, &eng, "norm.weight", verify_sha256)?;

        let win_angles: Vec<f32> = precompute_rope_angles(
            cfg.qk_rope_head_dim,
            max_seq,
            0,
            cfg.rope_theta,
            1.0,
            32.0,
            1.0,
        )
        .into_iter()
        .flatten()
        .collect();
        let (orig_seq, factor, bf, bs) = match &cfg.rope_scaling {
            Some(rs) => (
                rs.original_max_position_embeddings,
                rs.factor,
                rs.beta_fast,
                rs.beta_slow,
            ),
            None => (0, 1.0, 32.0, 1.0),
        };
        let comp_angles: Vec<f32> = precompute_rope_angles(
            cfg.qk_rope_head_dim,
            max_seq,
            orig_seq,
            cfg.compress_rope_theta,
            factor,
            bf,
            bs,
        )
        .into_iter()
        .flatten()
        .collect();
        let window_freqs_dev = eng.upload_f32(&win_angles)?;
        let compress_freqs_dev = eng.upload_f32(&comp_angles)?;

        let mut window_kv_cache = Vec::with_capacity(cfg.num_hidden_layers);
        let mut compress_kv_cache = Vec::with_capacity(cfg.num_hidden_layers);
        let mut index_k_cache = Vec::with_capacity(cfg.num_hidden_layers);
        let mut comp_kv_state = Vec::with_capacity(cfg.num_hidden_layers);
        let mut comp_score_state = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let ratio = cfg.compress_ratios[l];
            let is_kv_source = kv_sources.contains(&l);
            window_kv_cache.push(eng.alloc_zeroed(cfg.sliding_window * cfg.head_dim * 2)?);
            if is_kv_source {
                let comp_cap = (max_seq / ratio).max(1);
                compress_kv_cache.push(Some(eng.alloc_zeroed(comp_cap * cfg.head_dim * 2)?));
                index_k_cache.push(Some(eng.alloc_zeroed(comp_cap * cfg.index_head_dim.max(1) * 2)?));
                comp_kv_state.push(Some(Vec::new()));
                comp_score_state.push(Some(Vec::new()));
            } else {
                compress_kv_cache.push(None);
                index_k_cache.push(None);
                comp_kv_state.push(None);
                comp_score_state.push(None);
            }
        }

        let max_comp_cap = max_seq.max(1);
        let max_eng_cols = engram_layout
            .as_ref()
            .map(|l| l.n_hash_cols() * l.head_dim)
            .unwrap_or(1)
            .max(1);
        let mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult;
        let idx_q_dim = (cfg.index_n_heads * cfg.index_head_dim).max(1);
        let idx_h = cfg.index_n_heads.max(1);
        let idx_d = cfg.index_head_dim.max(1);

        let c = PREFILL_CHUNK;
        let h_a = eng.alloc(c * cfg.hc_mult * cfg.hidden_size * 2)?;
        let h_b = eng.alloc(c * cfg.hc_mult * cfg.hidden_size * 2)?;
        let chunk_normed = eng.alloc(c * cfg.hidden_size * 2)?;
        let chunk_moe_acc = eng.alloc(c * cfg.hidden_size * 2)?;
        let chunk_hc_post = eng.alloc(c * cfg.hc_mult * 4)?;
        let chunk_hc_comb = eng.alloc(c * cfg.hc_mult * cfg.hc_mult * 4)?;
        let sub_in = eng.alloc(cfg.hidden_size * 2)?;
        let normed = eng.alloc(cfg.hidden_size * 2)?;
        let qr = eng.alloc(cfg.q_lora_rank * 2)?;
        let q = eng.alloc(cfg.num_attention_heads * cfg.head_dim * 2)?;
        let kv_tok = eng.alloc(cfg.head_dim * 2)?;
        let kv_combined = eng.alloc((cfg.sliding_window + max_comp_cap) * cfg.head_dim * 2)?;
        let attn_o = eng.alloc(cfg.num_attention_heads * cfg.head_dim * 2)?;
        let o_grouped = eng.alloc(cfg.o_groups * cfg.o_lora_rank * 2)?;
        let proj_out = eng.alloc(cfg.hidden_size * 2)?;
        let gate_logits = eng.alloc(cfg.n_routed_experts * 2)?;
        let e_gate = eng.alloc(cfg.moe_intermediate_size * 2)?;
        let e_up = eng.alloc(cfg.moe_intermediate_size * 2)?;
        let e_mid = eng.alloc(cfg.moe_intermediate_size * 2)?;
        let e_out = eng.alloc(cfg.hidden_size * 2)?;
        let eng_in = eng.alloc(max_eng_cols * 2)?;
        let eng_kv = eng.alloc((cfg.hc_mult + 1) * cfg.hidden_size * 2)?;
        let comp_latent = eng.alloc(cfg.head_dim * 2)?;
        let idx_q = eng.alloc(idx_q_dim * 2)?;
        let idx_w = eng.alloc(idx_h * 2)?;
        let idx_k_tmp = eng.alloc(idx_d * 2)?;
        let idx_scores = eng.alloc(max_comp_cap * 4)?;
        let hc_mixes_dev = eng.alloc(mix_hc * 4)?;
        let hc_pre_dev = eng.alloc(cfg.hc_mult * 4)?;
        let hc_post_dev = eng.alloc(cfg.hc_mult * 4)?;
        let hc_comb_dev = eng.alloc(cfg.hc_mult * cfg.hc_mult * 4)?;
        let topk_idxs_dev = eng.alloc((cfg.sliding_window + cfg.index_topk.max(1)) * 4)?;
        let logits_dev = eng.alloc(cfg.vocab_size * 2)?;

        eng.sync()?;
        let (free_after_fixed, _) = eng.mem_info()?;
        let slot_layout = DeepseekExpertCache::probe_slot_layout(&bundle, block_size)?;
        let total_experts = cfg.num_hidden_layers.saturating_mul(cfg.n_routed_experts.max(1));
        let requested_slots = if expert_cache_slots > 0 {
            expert_cache_slots.min(total_experts)
        } else {
            256usize.min(total_experts)
        };
        let avail_pool = free_after_fixed.saturating_sub(
            VRAM_HEADROOM_BYTES
                .saturating_add(MAX_STREAM_SLAB_BYTES)
                .saturating_add(MAX_SCALE_SLAB_BYTES),
        );
        let min_slots = (cfg.num_experts_per_tok * 4).max(16).min(requested_slots);
        let min_expert_reserve = min_slots
            .saturating_mul(slot_layout.slot_bytes)
            .min(avail_pool / 3);
        let mut vram_budget = avail_pool.saturating_sub(min_expert_reserve);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut max_stream_w = 16usize;
        let mut max_stream_s = 16usize;
        let mut min_stream_w = 16usize;
        let mut min_stream_s = 16usize;
        let mut track_pinned = |lw: &LinearWeight| {
            if let LinearWeight::PinnedFp8 {
                w,
                s,
                cols,
                block_r,
                block_c,
                ..
            } = lw
            {
                max_stream_w = max_stream_w.max(w.bytes);
                max_stream_s = max_stream_s.max(s.bytes);
                min_stream_w = min_stream_w.max((*block_r).max(1) * (*cols).max(1));
                min_stream_s = min_stream_s.max(cols.div_ceil((*block_c).max(1)));
            } else if let LinearWeight::PinnedBf16 { w, cols, .. } = lw {
                max_stream_w = max_stream_w.max(w.bytes);
                min_stream_w = min_stream_w.max((*cols).max(1) * 2);
            }
        };

        let group_in = (cfg.num_attention_heads * cfg.head_dim) / cfg.o_groups;

        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let engram = if let Some(layout) = engram_layout.as_ref() {
                if let Some(hi) = layout.layer_hash_index(l) {
                    let ew_name = find_tensor_name(&bundle, &format!("{p}.engram.embed.weight"))
                        .ok_or_else(|| anyhow!("engram.embed.weight ausente na camada {l}"))?;
                    let es_name = find_scale_name(&bundle, &ew_name)
                        .ok_or_else(|| anyhow!("engram.embed.scale ausente na camada {l}"))?;
                    let wkv = LinearWeight::load(
                        &bundle,
                        &eng,
                        &format!("{p}.engram.wkv.weight"),
                        block_size,
                        &mut vram_budget,
                        verify_sha256,
                    )?;
                    track_pinned(&wkv);
                    let (q_weight, q_is_f32) =
                        read_norm_buf(&bundle, &eng, &format!("{p}.engram.q_weight"), verify_sha256)?;
                    let (k_weight, _) =
                        read_norm_buf(&bundle, &eng, &format!("{p}.engram.k_weight"), verify_sha256)?;
                    vram_budget = vram_budget.saturating_sub(q_weight.bytes + k_weight.bytes);
                    Some(EngramLayer {
                        layer_hash_index: hi,
                        embed_w_name: ew_name,
                        embed_s_name: es_name,
                        wkv,
                        q_weight,
                        k_weight,
                        w_is_bf16: !q_is_f32,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            let hc_attn_fn = HostF32Linear::load(&bundle, &format!("{p}.hc_attn_fn"), verify_sha256)?;
            let hc_attn_scale = eng.upload_f32(&read_f32_vec(&bundle, &format!("{p}.hc_attn_scale"), verify_sha256)?)?;
            let hc_attn_base = eng.upload_f32(&read_f32_vec(&bundle, &format!("{p}.hc_attn_base"), verify_sha256)?)?;
            let (attn_norm, attn_norm_is_f32) =
                read_norm_buf(&bundle, &eng, &format!("{p}.attn_norm.weight"), verify_sha256)?;
            let attn_sink = eng.upload_f32(&read_f32_vec(&bundle, &format!("{p}.attn.attn_sink"), verify_sha256)?)?;
            let (q_norm, q_norm_is_f32) =
                read_norm_buf(&bundle, &eng, &format!("{p}.attn.q_norm.weight"), verify_sha256)?;
            let (kv_norm, kv_norm_is_f32) =
                read_norm_buf(&bundle, &eng, &format!("{p}.attn.kv_norm.weight"), verify_sha256)?;
            vram_budget = vram_budget.saturating_sub(
                hc_attn_scale.bytes
                    + hc_attn_base.bytes
                    + attn_norm.bytes
                    + attn_sink.bytes
                    + q_norm.bytes
                    + kv_norm.bytes,
            );
            let wq_a = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.wq_a.weight"), block_size, &mut vram_budget, verify_sha256)?;
            let wq_b = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.wq_b.weight"), block_size, &mut vram_budget, verify_sha256)?;
            let wkv = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.wkv.weight"), block_size, &mut vram_budget, verify_sha256)?;

            // Load wo_a [o_groups * o_lora_rank, group_in] and dequantize to BF16 per group.
            let wo_a_name = find_tensor_name(&bundle, &format!("{p}.attn.wo_a.weight"))
                .ok_or_else(|| anyhow!("wo_a ausente na camada {l}"))?;
            let wo_a_bf16: Vec<u16> = if let Some(sname) = find_scale_name(&bundle, &wo_a_name) {
                let seg = bundle.segment(&wo_a_name).unwrap();
                let sh = seg.shape.as_deref().unwrap();
                let sseg = bundle.segment(&sname).unwrap();
                let ss = sseg.shape.as_deref().unwrap();
                let w_raw = bundle.read_raw_bytes(&wo_a_name, verify_sha256)?;
                let s_raw = bundle.read_raw_bytes(&sname, verify_sha256)?;
                let cfg_br = block_size[0].max(1);
                let cfg_bc = block_size[1].max(1);
                let (br, bc, scale_cols) =
                    if s_raw.bytes.len() == sh[0].div_ceil(cfg_br) * sh[1].div_ceil(cfg_bc) {
                        (cfg_br, cfg_bc, sh[1].div_ceil(cfg_bc))
                    } else {
                        let sc_cols = ss[1].max(1);
                        (
                            (sh[0] / ss[0].max(1)).max(1),
                            (sh[1] / sc_cols).max(1),
                            sc_cols,
                        )
                    };
                let mut out = vec![0u16; sh[0] * sh[1]];
                for r in 0..sh[0] {
                    for c in 0..sh[1] {
                        let sc = ue8m0_to_f32(s_raw.bytes[(r / br) * scale_cols + c / bc]);
                        out[r * sh[1] + c] =
                            f32_to_bf16(e4m3fn_to_f32(w_raw.bytes[r * sh[1] + c]) * sc);
                    }
                }
                out
            } else {
                let raw = bundle.read_raw_bytes(&wo_a_name, verify_sha256)?;
                match raw.dtype.as_str() {
                    "BF16" => raw
                        .bytes
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                    "F32" => raw
                        .bytes
                        .chunks_exact(4)
                        .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                        .collect(),
                    other => bail!("Dtype não suportado em {wo_a_name}: {other}"),
                }
            };
            let mut wo_a_groups = Vec::with_capacity(cfg.o_groups);
            let group_elems = cfg.o_lora_rank * group_in;
            for g in 0..cfg.o_groups {
                let lw = LinearWeight::from_bf16_u16(
                    &eng,
                    &wo_a_bf16[g * group_elems..(g + 1) * group_elems],
                    cfg.o_lora_rank,
                    group_in,
                    &mut vram_budget,
                )?;
                track_pinned(&lw);
                wo_a_groups.push(lw);
            }
            let wo_b = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.wo_b.weight"), block_size, &mut vram_budget, verify_sha256)?;

            let ratio = cfg.compress_ratios[l];
            let is_kv_source = kv_sources.contains(&l);
            let is_index_source = idx_sources.contains(&l);

            let compressor = if is_kv_source {
                let (cnorm, cnorm_f32) =
                    read_norm_buf(&bundle, &eng, &format!("{p}.attn.compressor.norm.weight"), verify_sha256)?;
                vram_budget = vram_budget.saturating_sub(cnorm.bytes);
                let cwkv = HostF32Linear::load(&bundle, &format!("{p}.attn.compressor.wkv.weight"), verify_sha256)?;
                let cwgate = if ratio > 1 {
                    Some(HostF32Linear::load(&bundle, &format!("{p}.attn.compressor.wgate.weight"), verify_sha256)?)
                } else {
                    None
                };
                Some(CompressorLayer {
                    ratio,
                    norm: cnorm,
                    norm_is_f32: cnorm_f32,
                    wkv: cwkv,
                    wgate: cwgate,
                })
            } else {
                None
            };

            let indexer = if is_index_source {
                let iwq_b = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.indexer.wq_b.weight"), block_size, &mut vram_budget, verify_sha256)?;
                let iw_proj = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.indexer.weights_proj.weight"), block_size, &mut vram_budget, verify_sha256)?;
                track_pinned(&iwq_b);
                track_pinned(&iw_proj);
                let (iwk, ikn) = if is_kv_source {
                    let wk = LinearWeight::load(&bundle, &eng, &format!("{p}.attn.indexer.wk.weight"), block_size, &mut vram_budget, verify_sha256)?;
                    let kn = read_norm_buf(&bundle, &eng, &format!("{p}.attn.indexer.k_norm.weight"), verify_sha256)?;
                    vram_budget = vram_budget.saturating_sub(kn.0.bytes);
                    track_pinned(&wk);
                    (Some(wk), Some(kn))
                } else {
                    (None, None)
                };
                Some(IndexerLayer {
                    owns_k: is_kv_source,
                    is_candidate_source: cfg.candidate_source_layer_id >= 0
                        && l == cfg.candidate_source_layer_id as usize,
                    uses_candidates: cfg.candidate_source_layer_id >= 0
                        && l > cfg.candidate_source_layer_id as usize,
                    wq_b: iwq_b,
                    weights_proj: iw_proj,
                    wk: iwk,
                    k_norm: ikn,
                })
            } else {
                None
            };

            let hc_ffn_fn = HostF32Linear::load(&bundle, &format!("{p}.hc_ffn_fn"), verify_sha256)?;
            let hc_ffn_scale = eng.upload_f32(&read_f32_vec(&bundle, &format!("{p}.hc_ffn_scale"), verify_sha256)?)?;
            let hc_ffn_base = eng.upload_f32(&read_f32_vec(&bundle, &format!("{p}.hc_ffn_base"), verify_sha256)?)?;
            let (ffn_norm, ffn_norm_is_f32) =
                read_norm_buf(&bundle, &eng, &format!("{p}.ffn_norm.weight"), verify_sha256)?;
            vram_budget = vram_budget.saturating_sub(
                hc_ffn_scale.bytes + hc_ffn_base.bytes + ffn_norm.bytes,
            );

            let gate_w = LinearWeight::load(&bundle, &eng, &format!("{p}.ffn.gate.weight"), block_size, &mut vram_budget, verify_sha256)?;
            let gate_bias = read_f32_vec(&bundle, &format!("{p}.ffn.gate.bias"), verify_sha256)?;
            let gate_bias_vl = if has_vision_cfg && find_tensor_name(&bundle, &format!("{p}.ffn.gate.bias_vl")).is_some() {
                Some(read_f32_vec(&bundle, &format!("{p}.ffn.gate.bias_vl"), verify_sha256)?)
            } else {
                None
            };
            let shared_w1 = LinearWeight::load(&bundle, &eng, &format!("{p}.ffn.shared_experts.w1.weight"), block_size, &mut vram_budget, verify_sha256)?;
            let shared_w2 = LinearWeight::load(&bundle, &eng, &format!("{p}.ffn.shared_experts.w2.weight"), block_size, &mut vram_budget, verify_sha256)?;
            let shared_w3 = LinearWeight::load(&bundle, &eng, &format!("{p}.ffn.shared_experts.w3.weight"), block_size, &mut vram_budget, verify_sha256)?;

            for lw in [
                &wq_a, &wq_b, &wkv, &wo_b, &gate_w, &shared_w1, &shared_w2, &shared_w3,
            ] {
                track_pinned(lw);
            }

            layers.push(DeepseekLayer {
                engram,
                hc_attn_fn,
                hc_attn_scale,
                hc_attn_base,
                attn_norm,
                attn_norm_is_f32,
                attn_sink,
                wq_a,
                q_norm,
                q_norm_is_f32,
                wq_b,
                wkv,
                kv_norm,
                kv_norm_is_f32,
                wo_a_groups,
                wo_b,
                compress_ratio: ratio,
                is_kv_source,
                is_index_source,
                compressor,
                indexer,
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                ffn_norm,
                ffn_norm_is_f32,
                gate_w,
                gate_bias,
                gate_bias_vl,
                shared_w1,
                shared_w2,
                shared_w3,
            });
        }

        // head.weight fica por último para priorizar as 40 camadas na GPU.
        eng.sync()?;
        let (free_before_head, _) = eng.mem_info()?;
        let live_head_budget = free_before_head.saturating_sub(
            VRAM_HEADROOM_BYTES
                .saturating_add(MAX_STREAM_SLAB_BYTES)
                .saturating_add(MAX_SCALE_SLAB_BYTES)
                .saturating_add(min_expert_reserve),
        );
        vram_budget = vram_budget.min(live_head_budget);
        let head = LinearWeight::load(&bundle, &eng, "head.weight", block_size, &mut vram_budget, verify_sha256)?;
        track_pinned(&head);

        let vision_cfg = root.vision_config.clone();
        let has_vision = vision_cfg.as_ref().is_some_and(|v| v.num_hidden_layers > 0)
            && (bundle.segment("vision.patch_embed.proj.weight").is_some()
                || bundle.segment("model.vision.patch_embed.proj.weight").is_some());
        let stream_w_bytes = max_stream_w.min(MAX_STREAM_SLAB_BYTES).max(min_stream_w);
        let stream_s_bytes = max_stream_s.min(MAX_SCALE_SLAB_BYTES).max(min_stream_s);
        let stream_w = eng.alloc(stream_w_bytes)?;
        let stream_s = eng.alloc(stream_s_bytes)?;

        eng.sync()?;
        let (free_before_experts, _) = eng.mem_info()?;
        let mut actual_slots = plan_expert_cache_slots(
            expert_cache_slots,
            total_experts,
            slot_layout.slot_bytes,
            free_before_experts,
            VRAM_HEADROOM_BYTES,
        );
        let expert_cache = loop {
            match DeepseekExpertCache::new(&eng, slot_layout, actual_slots) {
                Ok(cache) => break cache,
                Err(err) if actual_slots > 1 => {
                    let next = (actual_slots / 2).max(1);
                    eprintln!(
                        "[tensx-deepseek] Aviso ao alocar expert_cache ({actual_slots} slots): {err}; reduzindo para {next}"
                    );
                    actual_slots = next;
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Falha ao alocar DeepseekExpertCache ({actual_slots} slots)")
                    });
                }
            }
        };

        eng.sync()?;
        let (free_final, _) = eng.mem_info()?;
        let weight_vram_bytes = free_initial.saturating_sub(free_final);
        eprintln!(
            "[tensx-deepseek] Carregado: vram={:.1} MiB, stream_slab={:.1} MiB, expert_cache={}/{} slots, staging={}, vram_livre={:.1} MiB",
            weight_vram_bytes as f64 / (1024.0 * 1024.0),
            (stream_w_bytes + stream_s_bytes) as f64 / (1024.0 * 1024.0),
            actual_slots,
            requested_slots,
            expert_cache.staging_slots(),
            free_final as f64 / (1024.0 * 1024.0),
        );

        let runtime = DeepseekRuntime {
            engram_hash,
            expert_cache,
            window_kv_cache,
            compress_kv_cache,
            index_k_cache,
            comp_kv_state,
            comp_score_state,
            shared_compress_layer: None,
            shared_index_layer: None,
            shared_topk_idxs: Vec::new(),
            shared_candidates: None,
            h_a,
            h_b,
            chunk_normed,
            chunk_moe_acc,
            chunk_hc_post,
            chunk_hc_comb,
            sub_in,
            normed,
            qr,
            q,
            kv_tok,
            kv_combined,
            attn_o,
            o_grouped,
            proj_out,
            gate_logits,
            e_gate,
            e_up,
            e_mid,
            e_out,
            eng_in,
            eng_kv,
            comp_latent,
            idx_q,
            idx_w,
            idx_k_tmp,
            idx_scores,
            hc_mixes_dev,
            hc_pre_dev,
            hc_post_dev,
            hc_comb_dev,
            topk_idxs_dev,
            logits_dev,
            stream_w,
            stream_s,
        };

        Ok(Self {
            eng,
            cfg,
            tokenizer,
            load_seconds: t0.elapsed().as_secs_f64(),
            weight_vram_bytes,
            kernels,
            bundle,
            max_seq,
            image_token_id: root.image_token_id,
            eos_token_id: root.eos_token_id,
            embed_name,
            embed_dtype,
            embed_wxe1,
            layers,
            final_norm,
            final_norm_is_f32,
            head,
            window_freqs_dev,
            compress_freqs_dev,
            vision_cfg,
            has_vision,
            vision: Mutex::new(None),
            runtime: Mutex::new(runtime),
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn has_vision(&self) -> bool {
        self.has_vision
    }

    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    pub fn expert_cache_stats(&self) -> (u64, u64) {
        let rt = self.runtime.lock().unwrap();
        (rt.expert_cache.hits, rt.expert_cache.misses)
    }

    pub fn encode_image_bytes_with_grid(
        &self,
        img_bytes: &[u8],
    ) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        if !self.has_vision {
            bail!("Este modelo DeepSeek não possui encoder visual");
        }
        let mut slot = self.vision.lock().unwrap();
        if slot.is_none() {
            let vc = self
                .vision_cfg
                .as_ref()
                .ok_or_else(|| anyhow!("Configuração visual ausente"))?;
            *slot = DeepseekVisionEncoder::try_load(&self.bundle, &self.eng, vc, self.cfg.hidden_size)?;
        }
        let vis = slot
            .as_ref()
            .ok_or_else(|| anyhow!("Este modelo DeepSeek não possui encoder visual"))?;
        vis.encode_image_bytes_with_grid(img_bytes)
    }

    pub fn encode_image_bytes(&self, img_bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
        Ok(self.encode_image_bytes_with_grid(img_bytes)?.0)
    }

    fn read_embed_row_bf16(&self, token_id: u32) -> Result<Vec<u16>> {
        let h = self.cfg.hidden_size;
        let row = token_id as usize;
        ensure!(row < self.cfg.vocab_size, "token_id {row} >= vocab_size");
        if let Some(ref idx) = self.embed_wxe1 {
            return self.bundle.decode_wxe1_slice_bf16(idx, row * h, h);
        }
        let view = self.bundle.raw_tensor_view(&self.embed_name)?;
        match self.embed_dtype.as_str() {
            "BF16" => {
                let start = row * h * 2;
                let slice = &view[start..start + h * 2];
                Ok(slice
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect())
            }
            "F32" => {
                let start = row * h * 4;
                let slice = &view[start..start + h * 4];
                Ok(slice
                    .chunks_exact(4)
                    .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                    .collect())
            }
            other => bail!("embed dtype não suportado: {other}"),
        }
    }

    fn upload_bytes_sync(&self, dst_ptr: CuDevicePtr, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.eng.sync()?;
        unsafe {
            let res = (self.eng.api.cu_memcpy_htod)(
                dst_ptr,
                data.as_ptr() as *const std::ffi::c_void,
                data.len(),
            );
            if res != 0 {
                bail!("cuMemcpyHtoD falhou com código {res}");
            }
        }
        Ok(())
    }

    fn compute_hc_mixes_gpu(
        &self,
        rt: &mut DeepseekRuntime,
        h_ptr: CuDevicePtr,
        hc_fn: &HostF32Linear,
        hc_scale: CuDevicePtr,
        hc_base: CuDevicePtr,
    ) -> Result<Vec<f32>> {
        let hc_dim = self.cfg.hc_mult * self.cfg.hidden_size;
        self.eng.sync()?;
        let h_bytes = self.eng.download_bytes_range(h_ptr, hc_dim * 2)?;
        let h_f32: Vec<f32> = h_bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let mean_sq = h_f32.iter().map(|v| v * v).sum::<f32>() / hc_dim as f32;
        let inv = (mean_sq + self.cfg.rms_norm_eps).sqrt().recip();
        let mix_hc = (2 + self.cfg.hc_mult) * self.cfg.hc_mult;
        let mut mixes = vec![0.0f32; mix_hc];
        hc_fn.matvec(&h_f32, &mut mixes);
        for v in &mut mixes {
            *v *= inv;
        }
        let mix_bytes: Vec<u8> = mixes.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_bytes_sync(rt.hc_mixes_dev.ptr, &mix_bytes)?;
        self.kernels.hc_split_sinkhorn(
            &self.eng,
            rt.hc_mixes_dev.ptr,
            hc_scale,
            hc_base,
            rt.hc_pre_dev.ptr,
            rt.hc_post_dev.ptr,
            rt.hc_comb_dev.ptr,
            1,
            self.cfg.hc_mult as i32,
            self.cfg.hc_sinkhorn_iters as i32,
            self.cfg.hc_eps,
        )?;
        self.eng.sync()?;
        let pre = self.eng.download_f32(&rt.hc_pre_dev, self.cfg.hc_mult)?;
        Ok(pre)
    }

    fn forward_token(
        &self,
        rt: &mut DeepseekRuntime,
        token_id: u32,
        pos: usize,
        embed_override: Option<&[u16]>,
        is_vision: bool,
    ) -> Result<Vec<u16>> {
        self.forward_chunk_inner(
            rt,
            &[token_id],
            pos,
            &[embed_override],
            &[is_vision],
            true,
        )
    }

    fn forward_chunk_inner(
        &self,
        rt: &mut DeepseekRuntime,
        token_ids: &[u32],
        start_pos: usize,
        embed_overrides: &[Option<&[u16]>],
        is_visions: &[bool],
        compute_logits: bool,
    ) -> Result<Vec<u16>> {
        let cfg = &self.cfg;
        let dim = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let rd = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let t = token_ids.len();
        ensure!(
            t >= 1 && t <= PREFILL_CHUNK && embed_overrides.len() == t && is_visions.len() == t,
            "Chunk DeepSeek inválido: t={t}"
        );

        let mut engram_hashes_per_tok: Vec<Option<Vec<i64>>> = Vec::with_capacity(t);
        let mut h_init = Vec::with_capacity(t * hc * dim);
        for ti in 0..t {
            let tid = token_ids[ti];
            let pos = start_pos + ti;
            let is_vis = is_visions[ti];
            let hashes = match rt.engram_hash.as_mut() {
                Some(eh) => Some(eh.step(&[tid], pos, Some(&[!is_vis]))?),
                None => None,
            };
            engram_hashes_per_tok.push(hashes);

            let emb_row = match embed_overrides[ti] {
                Some(v) => v.to_vec(),
                None => self.read_embed_row_bf16(tid)?,
            };
            for _ in 0..hc {
                h_init.extend_from_slice(&emb_row);
            }
        }
        self.eng.upload_u16_async(&rt.h_a, &h_init)?;

        let mut pre_mixes: Vec<Vec<f32>> = (0..t)
            .map(|_| {
                let mut m = vec![0.0f32; hc];
                m[0] = 1.0;
                m
            })
            .collect();
        let mut shared_topk_per_tok: Vec<Vec<i32>> = (0..t)
            .map(|_| rt.shared_topk_idxs.clone())
            .collect();
        let mut shared_cand_per_tok: Vec<Option<Vec<bool>>> = (0..t)
            .map(|_| rt.shared_candidates.clone())
            .collect();
        let mut use_a = true;
        let hc_stride_bytes = (hc * dim * 2) as u64;

        for (li, layer) in self.layers.iter().enumerate() {
            // Sub-fase A: Atenção + Engram + Attn HC (estritamente causal por token)
            let (h_cur_base, h_nxt_base) = if use_a {
                (rt.h_a.ptr, rt.h_b.ptr)
            } else {
                (rt.h_b.ptr, rt.h_a.ptr)
            };

            let freqs_ptr = if layer.compress_ratio > 0 {
                self.compress_freqs_dev.ptr
            } else {
                self.window_freqs_dev.ptr
            };

            for ti in 0..t {
                let pos = start_pos + ti;
                let is_vision = is_visions[ti];
                let h_cur_ptr = h_cur_base + (ti as u64) * hc_stride_bytes;
                let h_nxt_ptr = h_nxt_base + (ti as u64) * hc_stride_bytes;

                // 1. Engram injection
                if let (Some(eng_l), Some(eh), Some(hashes)) = (
                    layer.engram.as_ref(),
                    rt.engram_hash.as_ref(),
                    engram_hashes_per_tok[ti].as_deref(),
                ) {
                    let n_cols = eh.layout.n_hash_cols();
                    let start = eng_l.layer_hash_index * n_cols;
                    let h_slice = &hashes[start..start + n_cols];
                    let looked_up = eh.lookup_bf16(
                        &self.bundle,
                        &eng_l.embed_w_name,
                        &eng_l.embed_s_name,
                        h_slice,
                        eh.layout.head_dim,
                    )?;
                    self.eng.upload_u16_async(&rt.eng_in, &looked_up)?;
                    eng_l.wkv.matvec(
                        &self.eng,
                        &self.kernels,
                        rt.eng_in.ptr,
                        rt.eng_kv.ptr,
                        &rt.stream_w,
                        &rt.stream_s,
                    )?;
                    let val_ptr = rt.eng_kv.ptr + (hc * dim * 2) as u64;
                    self.kernels.engram_inject(
                        &self.eng,
                        h_cur_ptr,
                        rt.eng_kv.ptr,
                        val_ptr,
                        eng_l.q_weight.ptr,
                        eng_l.k_weight.ptr,
                        1,
                        hc as i32,
                        dim as i32,
                        cfg.rms_norm_eps,
                        !is_vision,
                        eng_l.w_is_bf16,
                    )?;
                }

                // 2. Attention Hyper-Connections
                let attn_pre = self.compute_hc_mixes_gpu(
                    rt,
                    h_cur_ptr,
                    &layer.hc_attn_fn,
                    layer.hc_attn_scale.ptr,
                    layer.hc_attn_base.ptr,
                )?;
                let pre_bytes: Vec<u8> = pre_mixes[ti].iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_bytes_sync(rt.hc_pre_dev.ptr, &pre_bytes)?;
                self.kernels.hc_pre(
                    &self.eng,
                    h_cur_ptr,
                    rt.hc_pre_dev.ptr,
                    rt.sub_in.ptr,
                    1,
                    hc as i32,
                    dim as i32,
                )?;
                self.kernels.rmsnorm(
                    &self.eng,
                    rt.sub_in.ptr,
                    layer.attn_norm.ptr,
                    rt.normed.ptr,
                    1,
                    dim as i32,
                    cfg.rms_norm_eps,
                    layer.attn_norm_is_f32,
                )?;

                // 3. Attention projections
                layer.wq_a.matvec(&self.eng, &self.kernels, rt.normed.ptr, rt.qr.ptr, &rt.stream_w, &rt.stream_s)?;
                self.kernels.rmsnorm(
                    &self.eng,
                    rt.qr.ptr,
                    layer.q_norm.ptr,
                    rt.qr.ptr,
                    1,
                    cfg.q_lora_rank as i32,
                    cfg.rms_norm_eps,
                    layer.q_norm_is_f32,
                )?;
                layer.wq_b.matvec(&self.eng, &self.kernels, rt.qr.ptr, rt.q.ptr, &rt.stream_w, &rt.stream_s)?;
                self.kernels.rope_adjacent(
                    &self.eng,
                    rt.q.ptr,
                    freqs_ptr,
                    1,
                    cfg.num_attention_heads as i32,
                    hd as i32,
                    rd as i32,
                    pos as i32,
                    false,
                )?;

                // Window KV
                layer.wkv.matvec(&self.eng, &self.kernels, rt.normed.ptr, rt.kv_tok.ptr, &rt.stream_w, &rt.stream_s)?;
                self.kernels.rmsnorm(
                    &self.eng,
                    rt.kv_tok.ptr,
                    layer.kv_norm.ptr,
                    rt.kv_tok.ptr,
                    1,
                    hd as i32,
                    cfg.rms_norm_eps,
                    layer.kv_norm_is_f32,
                )?;
                self.kernels.rope_adjacent(
                    &self.eng,
                    rt.kv_tok.ptr,
                    freqs_ptr,
                    1,
                    1,
                    hd as i32,
                    rd as i32,
                    pos as i32,
                    false,
                )?;
                self.kernels
                    .act_quant_fp8_inplace(&self.eng, rt.kv_tok.ptr, 1, hd as i32, 32)?;
                let slot_off = (pos % win) * hd * 2;
                self.eng
                    .copy_dtod_async(rt.window_kv_cache[li].ptr + slot_off as u64, rt.kv_tok.ptr, hd * 2)?;

                let win_count = (pos + 1).min(win);
                let mut topk_idxs: Vec<i32> = if pos + 1 <= win {
                    (0..win_count as i32).collect()
                } else {
                    let oldest = (pos % win + 1) % win;
                    (0..win).map(|i| ((oldest + i) % win) as i32).collect()
                };
                self.eng.copy_dtod_async(
                    rt.kv_combined.ptr,
                    rt.window_kv_cache[li].ptr,
                    win * hd * 2,
                )?;
                let mut total_kv_len = win;

                // Optional compressed KV + Indexer
                if layer.compress_ratio > 0 {
                    let ratio = layer.compress_ratio;
                    let mut latent_emitted = false;
                    if layer.is_kv_source {
                        let comp = layer.compressor.as_ref().unwrap();
                        self.eng.sync()?;
                        let normed_bytes = self.eng.download_bytes_range(rt.normed.ptr, dim * 2)?;
                        let x_f32: Vec<f32> = normed_bytes
                            .chunks_exact(2)
                            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                            .collect();
                        let mut kv_c = vec![0.0f32; hd];
                        comp.wkv.matvec(&x_f32, &mut kv_c);
                        if ratio == 1 {
                            let kv_bf16: Vec<u16> = kv_c.iter().map(|&v| f32_to_bf16(v)).collect();
                            self.eng.upload_u16_async(&rt.comp_latent, &kv_bf16)?;
                            self.kernels.rmsnorm(
                                &self.eng,
                                rt.comp_latent.ptr,
                                comp.norm.ptr,
                                rt.comp_latent.ptr,
                                1,
                                hd as i32,
                                cfg.rms_norm_eps,
                                comp.norm_is_f32,
                            )?;
                            latent_emitted = true;
                        } else {
                            let mut score_c = vec![0.0f32; hd];
                            comp.wgate.as_ref().unwrap().matvec(&x_f32, &mut score_c);
                            let ks = rt.comp_kv_state[li].as_mut().unwrap();
                            let ss = rt.comp_score_state[li].as_mut().unwrap();
                            ks.push(kv_c);
                            ss.push(score_c);
                            if (pos + 1) % ratio == 0 {
                                let mut pooled = vec![0.0f32; hd];
                                for d in 0..hd {
                                    let max_s = ss.iter().map(|r| r[d]).fold(f32::NEG_INFINITY, f32::max);
                                    let mut denom = 0.0f32;
                                    let mut acc = 0.0f32;
                                    for (kr, sr) in ks.iter().zip(ss.iter()) {
                                        let w = (sr[d] - max_s).exp();
                                        denom += w;
                                        acc += w * kr[d];
                                    }
                                    pooled[d] = acc / denom;
                                }
                                ks.clear();
                                ss.clear();
                                let p_bf16: Vec<u16> = pooled.iter().map(|&v| f32_to_bf16(v)).collect();
                                self.eng.upload_u16_async(&rt.comp_latent, &p_bf16)?;
                                self.kernels.rmsnorm(
                                    &self.eng,
                                    rt.comp_latent.ptr,
                                    comp.norm.ptr,
                                    rt.comp_latent.ptr,
                                    1,
                                    hd as i32,
                                    cfg.rms_norm_eps,
                                    comp.norm_is_f32,
                                )?;
                                latent_emitted = true;
                            }
                        }
                        rt.shared_compress_layer = Some(li);
                    }

                    let compress_len = (pos + 1) / ratio;
                    if layer.is_index_source {
                        let idxr = layer.indexer.as_ref().unwrap();
                        if idxr.owns_k && latent_emitted {
                            let wk = idxr.wk.as_ref().unwrap();
                            let (kn, kn_f32) = idxr.k_norm.as_ref().unwrap();
                            wk.matvec(&self.eng, &self.kernels, rt.comp_latent.ptr, rt.idx_k_tmp.ptr, &rt.stream_w, &rt.stream_s)?;
                            self.kernels.rmsnorm(
                                &self.eng,
                                rt.idx_k_tmp.ptr,
                                kn.ptr,
                                rt.idx_k_tmp.ptr,
                                1,
                                cfg.index_head_dim as i32,
                                cfg.rms_norm_eps,
                                *kn_f32,
                            )?;
                            let k_pos = pos + 1 - ratio;
                            self.kernels.rope_adjacent(
                                &self.eng,
                                rt.idx_k_tmp.ptr,
                                freqs_ptr,
                                1,
                                1,
                                cfg.index_head_dim as i32,
                                rd as i32,
                                k_pos as i32,
                                false,
                            )?;
                            self.kernels.fp4_act_quant_inplace(
                                &self.eng,
                                rt.idx_k_tmp.ptr,
                                1,
                                cfg.index_head_dim as i32,
                                32,
                                false,
                            )?;
                            let ik_off = (pos / ratio) * cfg.index_head_dim * 2;
                            self.eng.copy_dtod_async(
                                rt.index_k_cache[li].as_ref().unwrap().ptr + ik_off as u64,
                                rt.idx_k_tmp.ptr,
                                cfg.index_head_dim * 2,
                            )?;
                        }
                        if idxr.owns_k {
                            rt.shared_index_layer = Some(li);
                        }
                        if compress_len == 0 {
                            shared_topk_per_tok[ti].clear();
                        } else {
                            let idx_h = cfg.index_n_heads;
                            let idx_d = cfg.index_head_dim;
                            idxr.wq_b.matvec(&self.eng, &self.kernels, rt.qr.ptr, rt.idx_q.ptr, &rt.stream_w, &rt.stream_s)?;
                            self.kernels.rope_adjacent(
                                &self.eng,
                                rt.idx_q.ptr,
                                freqs_ptr,
                                1,
                                idx_h as i32,
                                idx_d as i32,
                                rd as i32,
                                pos as i32,
                                false,
                            )?;
                            self.kernels.fp4_act_quant_inplace(
                                &self.eng,
                                rt.idx_q.ptr,
                                1,
                                (idx_h * idx_d) as i32,
                                32,
                                false,
                            )?;
                            idxr.weights_proj.matvec(&self.eng, &self.kernels, rt.normed.ptr, rt.idx_w.ptr, &rt.stream_w, &rt.stream_s)?;
                            let src_il = rt.shared_index_layer.unwrap();
                            let ik_ptr = rt.index_k_cache[src_il].as_ref().unwrap().ptr;
                            let sc = ((idx_d * idx_h) as f32).sqrt().recip();
                            self.kernels.indexer_score(
                                &self.eng,
                                rt.idx_q.ptr,
                                ik_ptr,
                                rt.idx_w.ptr,
                                rt.idx_scores.ptr,
                                idx_h as i32,
                                idx_d as i32,
                                compress_len as i32,
                                sc,
                            )?;
                            self.eng.sync()?;
                            let scores = self.eng.download_f32(&rt.idx_scores, compress_len)?;
                            let cand_opt = if idxr.is_candidate_source {
                                let mask = candidate_blocks(
                                    &scores,
                                    compress_len,
                                    cfg.candidate_block_size,
                                    cfg.candidate_topk_blocks,
                                )?;
                                shared_cand_per_tok[ti] = Some(mask.clone());
                                Some(mask)
                            } else if idxr.uses_candidates {
                                shared_cand_per_tok[ti].clone()
                            } else {
                                None
                            };
                            let topk = cfg.index_topk.min(compress_len);
                            let idxs = index_topk(&scores, compress_len, topk, cand_opt.as_deref())?;
                            shared_topk_per_tok[ti] = idxs.into_iter().map(|i| i as i32).collect();
                        }
                    }

                    if latent_emitted {
                        let l_pos = pos + 1 - ratio;
                        self.kernels.rope_adjacent(
                            &self.eng,
                            rt.comp_latent.ptr,
                            freqs_ptr,
                            1,
                            1,
                            hd as i32,
                            rd as i32,
                            l_pos as i32,
                            false,
                        )?;
                        self.kernels.fp4_act_quant_inplace(
                            &self.eng,
                            rt.comp_latent.ptr,
                            1,
                            hd as i32,
                            16,
                            true,
                        )?;
                        let c_off = (pos / ratio) * hd * 2;
                        self.eng.copy_dtod_async(
                            rt.compress_kv_cache[li].as_ref().unwrap().ptr + c_off as u64,
                            rt.comp_latent.ptr,
                            hd * 2,
                        )?;
                    }

                    if compress_len > 0 {
                        let src_cl = rt.shared_compress_layer.unwrap();
                        let ck_ptr = rt.compress_kv_cache[src_cl].as_ref().unwrap().ptr;
                        self.eng.copy_dtod_async(
                            rt.kv_combined.ptr + (win * hd * 2) as u64,
                            ck_ptr,
                            compress_len * hd * 2,
                        )?;
                        total_kv_len += compress_len;
                        for &ci in &shared_topk_per_tok[ti] {
                            topk_idxs.push(win as i32 + ci);
                        }
                    }
                }

                // Sparse attention + inverse RoPE + act_quant + grouped wo_a + wo_b
                self.eng.upload_i32_async(&rt.topk_idxs_dev, &topk_idxs)?;
                let attn_scale = (hd as f32).sqrt().recip();
                self.kernels.sparse_attn(
                    &self.eng,
                    rt.q.ptr,
                    rt.kv_combined.ptr,
                    layer.attn_sink.ptr,
                    rt.topk_idxs_dev.ptr,
                    rt.attn_o.ptr,
                    1,
                    cfg.num_attention_heads as i32,
                    hd as i32,
                    topk_idxs.len() as i32,
                    total_kv_len as i32,
                    attn_scale,
                )?;
                self.kernels.rope_adjacent(
                    &self.eng,
                    rt.attn_o.ptr,
                    freqs_ptr,
                    1,
                    cfg.num_attention_heads as i32,
                    hd as i32,
                    rd as i32,
                    pos as i32,
                    true,
                )?;
                self.kernels.act_quant_fp8_inplace(
                    &self.eng,
                    rt.attn_o.ptr,
                    1,
                    (cfg.num_attention_heads * hd) as i32,
                    32,
                )?;
                let group_in = (cfg.num_attention_heads * hd) / cfg.o_groups;
                for g in 0..cfg.o_groups {
                    layer.wo_a_groups[g].matvec(
                        &self.eng,
                        &self.kernels,
                        rt.attn_o.ptr + (g * group_in * 2) as u64,
                        rt.o_grouped.ptr + (g * cfg.o_lora_rank * 2) as u64,
                        &rt.stream_w,
                        &rt.stream_s,
                    )?;
                }
                layer.wo_b.matvec(&self.eng, &self.kernels, rt.o_grouped.ptr, rt.proj_out.ptr, &rt.stream_w, &rt.stream_s)?;

                // HC post for attention
                self.kernels.hc_post(
                    &self.eng,
                    rt.proj_out.ptr,
                    h_cur_ptr,
                    rt.hc_post_dev.ptr,
                    rt.hc_comb_dev.ptr,
                    h_nxt_ptr,
                    1,
                    hc as i32,
                    dim as i32,
                )?;
                pre_mixes[ti] = attn_pre;
            }
            use_a = !use_a;

            // Sub-fase B: FFN Hyper-Connections + Roteamento para todos os t tokens
            let (h_cur_base, h_nxt_base) = if use_a {
                (rt.h_a.ptr, rt.h_b.ptr)
            } else {
                (rt.h_b.ptr, rt.h_a.ptr)
            };
            let mut grouped: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
            for ti in 0..t {
                let is_vision = is_visions[ti];
                let h_cur_ptr = h_cur_base + (ti as u64) * hc_stride_bytes;
                let ffn_pre = self.compute_hc_mixes_gpu(
                    rt,
                    h_cur_ptr,
                    &layer.hc_ffn_fn,
                    layer.hc_ffn_scale.ptr,
                    layer.hc_ffn_base.ptr,
                )?;
                // Guarda hc_post e hc_comb por token para a Sub-fase D
                self.eng.copy_dtod_async(
                    rt.chunk_hc_post.ptr + (ti * hc * 4) as u64,
                    rt.hc_post_dev.ptr,
                    hc * 4,
                )?;
                self.eng.copy_dtod_async(
                    rt.chunk_hc_comb.ptr + (ti * hc * hc * 4) as u64,
                    rt.hc_comb_dev.ptr,
                    hc * hc * 4,
                )?;
                let ap_bytes: Vec<u8> = pre_mixes[ti].iter().flat_map(|v| v.to_le_bytes()).collect();
                self.upload_bytes_sync(rt.hc_pre_dev.ptr, &ap_bytes)?;
                self.kernels.hc_pre(
                    &self.eng,
                    h_cur_ptr,
                    rt.hc_pre_dev.ptr,
                    rt.sub_in.ptr,
                    1,
                    hc as i32,
                    dim as i32,
                )?;
                let normed_tok = rt.chunk_normed.ptr + (ti * dim * 2) as u64;
                self.kernels.rmsnorm(
                    &self.eng,
                    rt.sub_in.ptr,
                    layer.ffn_norm.ptr,
                    normed_tok,
                    1,
                    dim as i32,
                    cfg.rms_norm_eps,
                    layer.ffn_norm_is_f32,
                )?;
                layer.gate_w.matvec(
                    &self.eng,
                    &self.kernels,
                    normed_tok,
                    rt.gate_logits.ptr,
                    &rt.stream_w,
                    &rt.stream_s,
                )?;
                self.eng.sync()?;
                let logits_f32: Vec<f32> = self
                    .eng
                    .download_u16(&rt.gate_logits, cfg.n_routed_experts)?
                    .into_iter()
                    .map(bf16_to_f32)
                    .collect();
                let chosen = deepseek_route(
                    &logits_f32,
                    &layer.gate_bias,
                    layer.gate_bias_vl.as_deref(),
                    is_vision && layer.gate_bias_vl.is_some(),
                    cfg.num_experts_per_tok,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.gate_temp,
                )?;
                for ew in chosen {
                    grouped.entry(ew.index).or_default().push((ti, ew.weight));
                }
                pre_mixes[ti] = ffn_pre;
            }

            // Sub-fase C: MoE AGRUPADO por especialista entre todos os t tokens do chunk
            self.eng.zero_buf(&rt.chunk_moe_acc)?;
            let expert_groups: Vec<(usize, Vec<(usize, f32)>)> = grouped.into_iter().collect();
            let normed_base = rt.chunk_normed.ptr;
            let moe_acc_base = rt.chunk_moe_acc.ptr;
            let e_gate_ptr = rt.e_gate.ptr;
            let e_up_ptr = rt.e_up.ptr;
            let e_mid_ptr = rt.e_mid.ptr;
            let e_out_ptr = rt.e_out.ptr;
            rt.expert_cache.execute_grouped_moe(
                &self.bundle,
                &self.eng,
                li,
                &expert_groups,
                |expert, tokens| {
                    for &(ti, weight) in tokens {
                        let x_tok = normed_base + (ti * dim * 2) as u64;
                        let acc_tok = moe_acc_base + (ti * dim * 2) as u64;
                        expert.w1.matvec(&self.eng, &self.kernels, x_tok, e_gate_ptr)?;
                        expert.w3.matvec(&self.eng, &self.kernels, x_tok, e_up_ptr)?;
                        self.kernels.swiglu_clamped(
                            &self.eng,
                            e_gate_ptr,
                            e_up_ptr,
                            e_mid_ptr,
                            cfg.moe_intermediate_size as i32,
                            cfg.swiglu_limit,
                        )?;
                        expert.w2.matvec(&self.eng, &self.kernels, e_mid_ptr, e_out_ptr)?;
                        self.kernels.weighted_add(
                            &self.eng,
                            acc_tok,
                            e_out_ptr,
                            weight,
                            dim as i32,
                        )?;
                    }
                    Ok(())
                },
            )?;

            // Sub-fase D: especialista compartilhado + HC post para FFN
            for ti in 0..t {
                let normed_tok = rt.chunk_normed.ptr + (ti * dim * 2) as u64;
                let moe_acc_tok = rt.chunk_moe_acc.ptr + (ti * dim * 2) as u64;
                let h_cur_ptr = h_cur_base + (ti as u64) * hc_stride_bytes;
                let h_nxt_ptr = h_nxt_base + (ti as u64) * hc_stride_bytes;
                layer.shared_w1.matvec(&self.eng, &self.kernels, normed_tok, rt.e_gate.ptr, &rt.stream_w, &rt.stream_s)?;
                layer.shared_w3.matvec(&self.eng, &self.kernels, normed_tok, rt.e_up.ptr, &rt.stream_w, &rt.stream_s)?;
                self.kernels.swiglu_clamped(
                    &self.eng,
                    rt.e_gate.ptr,
                    rt.e_up.ptr,
                    rt.e_mid.ptr,
                    cfg.moe_intermediate_size as i32,
                    cfg.swiglu_limit,
                )?;
                layer.shared_w2.matvec(&self.eng, &self.kernels, rt.e_mid.ptr, rt.e_out.ptr, &rt.stream_w, &rt.stream_s)?;
                self.kernels
                    .residual_add(&self.eng, moe_acc_tok, rt.e_out.ptr, dim as i32)?;
                self.kernels.hc_post(
                    &self.eng,
                    moe_acc_tok,
                    h_cur_ptr,
                    rt.chunk_hc_post.ptr + (ti * hc * 4) as u64,
                    rt.chunk_hc_comb.ptr + (ti * hc * hc * 4) as u64,
                    h_nxt_ptr,
                    1,
                    hc as i32,
                    dim as i32,
                )?;
            }
            use_a = !use_a;
        }

        // Persiste estado de indexer/candidatos do último token do chunk
        rt.shared_topk_idxs = shared_topk_per_tok.pop().unwrap_or_default();
        rt.shared_candidates = shared_cand_per_tok.pop().unwrap_or(None);

        if !compute_logits {
            return Ok(Vec::new());
        }

        let last_ti = t - 1;
        let h_final_ptr = (if use_a { rt.h_a.ptr } else { rt.h_b.ptr }) + (last_ti as u64) * hc_stride_bytes;
        let fp_bytes: Vec<u8> = pre_mixes[last_ti].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_bytes_sync(rt.hc_pre_dev.ptr, &fp_bytes)?;
        self.kernels.hc_pre(
            &self.eng,
            h_final_ptr,
            rt.hc_pre_dev.ptr,
            rt.sub_in.ptr,
            1,
            hc as i32,
            dim as i32,
        )?;
        self.kernels.rmsnorm(
            &self.eng,
            rt.sub_in.ptr,
            self.final_norm.ptr,
            rt.normed.ptr,
            1,
            dim as i32,
            cfg.rms_norm_eps,
            self.final_norm_is_f32,
        )?;
        self.head.matvec(
            &self.eng,
            &self.kernels,
            rt.normed.ptr,
            rt.logits_dev.ptr,
            &rt.stream_w,
            &rt.stream_s,
        )?;
        self.eng.sync()?;
        self.eng.download_u16(&rt.logits_dev, cfg.vocab_size)
    }

    #[allow(clippy::too_many_arguments)]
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
        ensure!(!prompt_ids.is_empty(), "prompt_ids vazio");
        ensure!(
            prompt_ids.len() + max_new_tokens <= self.max_seq,
            "Sequência excede max_seq ({})",
            self.max_seq
        );
        self.eng.bind_current_thread()?;
        let mut rt = self.runtime.lock().unwrap();
        rt.reset_kv();

        if let Some(pp) = prefill_progress {
            pp.total.store(prompt_ids.len(), Ordering::Relaxed);
            pp.done.store(0, Ordering::Relaxed);
            pp.cached.store(0, Ordering::Relaxed);
        }

        let t_prefill = Instant::now();
        let mut vis_cursor = 0usize;
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < prompt_ids.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok(GenerationResult {
                    generated_ids: Vec::new(),
                    prefill_seconds: t_prefill.elapsed().as_secs_f64(),
                    decode_seconds: 0.0,
                    token_latencies_ms: Vec::new(),
                    spec_proposed: 0,
                    spec_accepted: 0,
                });
            }
            let end = (offset + PREFILL_CHUNK).min(prompt_ids.len());
            let chunk_ids = &prompt_ids[offset..end];
            let mut ovs: Vec<Option<&[u16]>> = Vec::with_capacity(chunk_ids.len());
            let mut is_viss: Vec<bool> = Vec::with_capacity(chunk_ids.len());
            for &tid in chunk_ids {
                let (ov, is_vis) = if tid == self.image_token_id {
                    if let Some(ve) = visual_embeds {
                        if vis_cursor < ve.len() {
                            let slice = ve[vis_cursor].as_slice();
                            vis_cursor += 1;
                            (Some(slice), true)
                        } else {
                            (None, true)
                        }
                    } else {
                        (None, true)
                    }
                } else {
                    (None, false)
                };
                ovs.push(ov);
                is_viss.push(is_vis);
            }
            let compute_logits = end == prompt_ids.len();
            last_logits = self.forward_chunk_inner(
                &mut rt,
                chunk_ids,
                offset,
                &ovs,
                &is_viss,
                compute_logits,
            )?;
            offset = end;
            if let Some(pp) = prefill_progress {
                pp.done.store(offset, Ordering::Relaxed);
            }
        }
        let prefill_seconds = t_prefill.elapsed().as_secs_f64();

        let t_decode = Instant::now();
        let mut rng = SplitMix64::new(sampling.seed);
        let mut history = prompt_ids.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut token_latencies_ms = Vec::with_capacity(max_new_tokens);
        let eos_ids = [self.eos_token_id];

        for step in 0..max_new_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let next_id = sample_from_bf16_logits(&last_logits, &history, sampling, &mut rng);
            generated.push(next_id);
            history.push(next_id);
            let cont = on_token(next_id);
            if !cont || (stop_on_eos && eos_ids.contains(&next_id)) || step + 1 == max_new_tokens {
                break;
            }
            let ts = Instant::now();
            last_logits = self.forward_token(&mut rt, next_id, prompt_ids.len() + step, None, false)?;
            token_latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
        }

        let decode_seconds = t_decode.elapsed().as_secs_f64();
        strip_terminal_eos(&mut generated, stop_on_eos, &eos_ids);
        Ok(GenerationResult {
            generated_ids: generated,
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
            |tok| {
                on_token(tok);
                true
            },
        )
    }
}

// ============================================================================
// 7. Tests: Config Validation + End-to-End Synthetic CUDA-vs-CPU Parity
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek_reference::{
        ref_f32_to_e2m1, ref_f32_to_e4m3fn, CompressorRef, DecoderAttention, DecoderCache,
        DecoderExpertRef, DecoderLayer, DecoderMoeRef, EngramLayerRef, IndexerRef, RefMatrix,
        TextDecoder,
    };

    fn real_shaped_config_json() -> serde_json::Value {
        let mut compress_ratios = vec![0usize; 43];
        for r in &mut compress_ratios[2..20] {
            *r = 2;
        }
        for r in &mut compress_ratios[20..40] {
            *r = 1;
        }
        let mut text = serde_json::Map::new();
        for (k, v) in [
            ("vocab_size", serde_json::json!(129280)),
            ("hidden_size", serde_json::json!(5120)),
            ("moe_intermediate_size", serde_json::json!(2304)),
            ("num_hidden_layers", serde_json::json!(40)),
            ("num_attention_heads", serde_json::json!(64)),
            ("head_dim", serde_json::json!(512)),
            ("qk_rope_head_dim", serde_json::json!(64)),
            ("q_lora_rank", serde_json::json!(1280)),
            ("o_lora_rank", serde_json::json!(1024)),
            ("o_groups", serde_json::json!(8)),
            ("swiglu_limit", serde_json::json!(10.0)),
            ("rms_norm_eps", serde_json::json!(1e-20)),
            ("rope_theta", serde_json::json!(10000.0)),
            ("n_routed_experts", serde_json::json!(384)),
            ("n_shared_experts", serde_json::json!(1)),
            ("num_experts_per_tok", serde_json::json!(6)),
            ("norm_topk_prob", serde_json::json!(true)),
            ("routed_scaling_factor", serde_json::json!(1.5)),
            ("sliding_window", serde_json::json!(128)),
            ("compress_ratios", serde_json::json!(compress_ratios)),
            ("compress_rope_theta", serde_json::json!(160000.0)),
            ("kv_source_layer_ids", serde_json::json!([2, 8, 14, 20])),
            (
                "index_source_layer_ids",
                serde_json::json!([2, 8, 14, 20, 24, 28, 32, 36]),
            ),
            ("index_n_heads", serde_json::json!(32)),
            ("index_head_dim", serde_json::json!(128)),
            ("index_topk", serde_json::json!(512)),
            ("candidate_source_layer_id", serde_json::json!(20)),
            ("candidate_topk_blocks", serde_json::json!(2048)),
            ("candidate_block_size", serde_json::json!(8)),
            ("hc_mult", serde_json::json!(4)),
            ("hc_sinkhorn_iters", serde_json::json!(20)),
            ("hc_eps", serde_json::json!(1e-6)),
            ("engram_layer_ids", serde_json::json!([1, 14])),
            (
                "engram_num_embeddings",
                serde_json::json!([384006168, 384016682]),
            ),
            ("engram_max_ngram_size", serde_json::json!(4)),
            ("engram_vocab_size", serde_json::json!(16000000)),
            ("engram_n_heads", serde_json::json!(8)),
            ("engram_head_dim", serde_json::json!(256)),
            ("engram_pad_token_id", serde_json::json!(2)),
            ("engram_compressed_vocab_size", serde_json::json!(99092)),
        ] {
            text.insert(k.to_string(), v);
        }
        serde_json::json!({
            "model_type": "deepseek_v41",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 129264,
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": serde_json::Value::Object(text)
        })
    }

    #[test]
    fn validates_real_shaped_config_and_rejects_invalid() {
        let cfg = real_shaped_config_json();
        validate_config(&serde_json::to_vec(&cfg).unwrap()).unwrap();

        let mut bad = cfg.clone();
        bad["text_config"]["rms_norm_eps"] = serde_json::json!(0.0);
        assert!(validate_config(&serde_json::to_vec(&bad).unwrap()).is_err());

        let mut bad2 = cfg.clone();
        bad2["text_config"]["compress_ratios"] = serde_json::json!([0, 0]);
        assert!(validate_config(&serde_json::to_vec(&bad2).unwrap()).is_err());

        let mut bad3 = cfg;
        bad3["text_config"]["o_groups"] = serde_json::json!(3);
        assert!(validate_config(&serde_json::to_vec(&bad3).unwrap()).is_err());
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        while hbytes.len() % 8 != 0 {
            hbytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hbytes.len() + data.len());
        file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hbytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn synthetic_deepseek_cuda_matches_cpu_reference() {
        if CudaEngine::new(0).is_err() {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        }
        let hidden = 64usize;
        let head_dim = 32usize;
        let rope_dim = 16usize;
        let q_lora = 32usize;
        let o_lora = 32usize;
        let o_groups = 2usize;
        let n_heads = 2usize;
        let moe_inter = 32usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 128usize;
        let win = 4usize;
        let hc_mult = 2usize;
        let mix_hc = (2 + hc_mult) * hc_mult;
        let idx_h = 2usize;
        let idx_d = 32usize;
        let idx_topk = 2usize;
        let cand_bs = 2usize;
        let cand_topk = 1usize;
        let eng_n_heads = 2usize;
        let eng_max_ng = 2usize;
        let eng_hd = 32usize;

        // Build tiny synthetic WordLevel tokenizer with 128 tokens.
        let mut tok_vocab = serde_json::Map::new();
        for i in 0..vocab {
            tok_vocab.insert(format!("t{i}"), serde_json::json!(i));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": tok_vocab, "unk_token": "t2" },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        let tok = Tokenizer::from_bytes(&serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let (_tmap, csize) = crate::deepseek_engram::build_compressed_token_map(&tok).unwrap();
        let eng_layout = EngramLayout::from_config(&[1], &[200], eng_max_ng, 16, eng_n_heads, eng_hd).unwrap();
        let eng_rows: usize = eng_layout.offsets[0]
            .last()
            .copied()
            .unwrap() as usize
            + eng_layout.primes[0][0][eng_n_heads - 1] as usize
            + 8;

        let mut seed = 123456789u64;
        fn next_f(seed: &mut u64, scale: f32) -> f32 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }

        let make_fp8 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<u8>, RefMatrix) {
            let mut d = Vec::with_capacity(rows * cols);
            let s = vec![127u8; rows.div_ceil(32) * cols.div_ceil(32)];
            for _ in 0..rows * cols {
                d.push(ref_f32_to_e4m3fn(next_f(seed, scale)));
            }
            let rm = RefMatrix::Fp8 {
                data: d.clone(),
                scale: s.clone(),
                rows,
                cols,
                block_r: 32,
                block_c: 32,
            };
            (d, s, rm)
        };
        let make_fp4 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<u8>, RefMatrix) {
            let mut packed = vec![0u8; rows * (cols / 2)];
            let s = vec![127u8; rows * (cols / 32)];
            for r in 0..rows {
                for c in 0..cols {
                    let nib = ref_f32_to_e2m1(next_f(seed, scale));
                    packed[r * (cols / 2) + c / 2] |= nib << (4 * (c % 2));
                }
            }
            let rm = RefMatrix::Fp4 {
                packed: packed.clone(),
                scale: s.clone(),
                rows,
                cols,
            };
            (packed, s, rm)
        };
        let make_bf16 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, RefMatrix) {
            let mut u = Vec::with_capacity(rows * cols);
            let mut b = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                let w = f32_to_bf16(next_f(seed, scale));
                u.push(w);
                b.extend_from_slice(&w.to_le_bytes());
            }
            (b, RefMatrix::Bf16 { data: u, rows, cols })
        };
        let make_f32 = |seed: &mut u64, len: usize, scale: f32| -> (Vec<u8>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| next_f(seed, scale)).collect();
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            (b, v)
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let (emb_b, emb_ref) = make_bf16(&mut seed, vocab, hidden, 0.25);
        tensors.push(("embed.weight".into(), "BF16", vec![vocab, hidden], emb_b));
        let (head_b, head_ref) = make_bf16(&mut seed, vocab, hidden, 0.25);
        tensors.push(("head.weight".into(), "BF16", vec![vocab, hidden], head_b));
        let norm_v = vec![1.0f32; hidden];
        tensors.push(("norm.weight".into(), "F32", vec![hidden], f32_bytes(&norm_v)));

        let mut ref_layers = Vec::new();
        let win_angles = precompute_rope_angles(rope_dim, 32, 0, 10000.0, 1.0, 32.0, 1.0);
        let comp_angles = precompute_rope_angles(rope_dim, 32, 0, 160000.0, 1.0, 32.0, 1.0);

        let eng_w_len = eng_rows * eng_hd;
        let eng_s_len = eng_rows * (eng_hd / 32);
        let eng_embed_w: Vec<u8> = (0..eng_w_len)
            .map(|_| ref_f32_to_e4m3fn(next_f(&mut seed, 0.3)))
            .collect();
        let eng_embed_s = vec![127u8; eng_s_len];
        let mut eng_hash_state = NgramHashState::new(eng_layout.clone(), &tok, 2, csize, 32).unwrap();

        for l in 0..4usize {
            let p = format!("layers.{l}");
            let engram_ref = if l == 1 {
                tensors.push((format!("{p}.engram.embed.weight"), "F8_E4M3", vec![eng_rows, eng_hd], eng_embed_w.clone()));
                tensors.push((format!("{p}.engram.embed.scale"), "U8", vec![eng_rows, eng_hd / 32], eng_embed_s.clone()));
                let (ew, es, erm) = make_fp8(&mut seed, hidden * (hc_mult + 1), eng_n_heads * (eng_max_ng - 1) * eng_hd, 0.2);
                tensors.push((format!("{p}.engram.wkv.weight"), "F8_E4M3", vec![hidden * (hc_mult + 1), eng_n_heads * (eng_max_ng - 1) * eng_hd], ew));
                tensors.push((format!("{p}.engram.wkv.scale"), "U8", vec![(hidden * (hc_mult + 1)) / 32, (eng_n_heads * (eng_max_ng - 1) * eng_hd) / 32], es));
                let qw = vec![1.0f32; hc_mult * hidden];
                let kw = vec![1.0f32; hc_mult * hidden];
                tensors.push((format!("{p}.engram.q_weight"), "F32", vec![hc_mult, hidden], f32_bytes(&qw)));
                tensors.push((format!("{p}.engram.k_weight"), "F32", vec![hc_mult, hidden], f32_bytes(&kw)));
                Some(EngramLayerRef {
                    layer_hash_index: 0,
                    wkv: erm,
                    q_weight: qw,
                    k_weight: kw,
                    hc_mult,
                    dim: hidden,
                    eps: 1e-20,
                })
            } else {
                None
            };

            let (haf_b, haf_v) = make_f32(&mut seed, mix_hc * hc_mult * hidden, 0.1);
            let has = [0.2f32, 0.2, 0.2];
            let (hab_b, hab_v) = make_f32(&mut seed, mix_hc, 0.1);
            let (hff_b, hff_v) = make_f32(&mut seed, mix_hc * hc_mult * hidden, 0.1);
            let hfs = [0.2f32, 0.2, 0.2];
            let (hfb_b, hfb_v) = make_f32(&mut seed, mix_hc, 0.1);
            tensors.push((format!("{p}.hc_attn_fn"), "F32", vec![mix_hc, hc_mult * hidden], haf_b));
            tensors.push((format!("{p}.hc_attn_scale"), "F32", vec![3], f32_bytes(&has)));
            tensors.push((format!("{p}.hc_attn_base"), "F32", vec![mix_hc], hab_b));
            tensors.push((format!("{p}.hc_ffn_fn"), "F32", vec![mix_hc, hc_mult * hidden], hff_b));
            tensors.push((format!("{p}.hc_ffn_scale"), "F32", vec![3], f32_bytes(&hfs)));
            tensors.push((format!("{p}.hc_ffn_base"), "F32", vec![mix_hc], hfb_b));

            let an = vec![1.0f32; hidden];
            let fn_w = vec![1.0f32; hidden];
            let qn = vec![1.0f32; q_lora];
            let kvn = vec![1.0f32; head_dim];
            let sink = vec![0.0f32; n_heads];
            tensors.push((format!("{p}.attn_norm.weight"), "F32", vec![hidden], f32_bytes(&an)));
            tensors.push((format!("{p}.ffn_norm.weight"), "F32", vec![hidden], f32_bytes(&fn_w)));
            tensors.push((format!("{p}.attn.q_norm.weight"), "F32", vec![q_lora], f32_bytes(&qn)));
            tensors.push((format!("{p}.attn.kv_norm.weight"), "F32", vec![head_dim], f32_bytes(&kvn)));
            tensors.push((format!("{p}.attn.attn_sink"), "F32", vec![n_heads], f32_bytes(&sink)));

            let (wqa_w, wqa_s, wqa_ref) = make_fp8(&mut seed, q_lora, hidden, 0.25);
            tensors.push((format!("{p}.attn.wq_a.weight"), "F8_E4M3", vec![q_lora, hidden], wqa_w));
            tensors.push((format!("{p}.attn.wq_a.scale"), "U8", vec![q_lora / 32, hidden / 32], wqa_s));
            let (wqb_w, wqb_s, wqb_ref) = make_fp8(&mut seed, n_heads * head_dim, q_lora, 0.25);
            tensors.push((format!("{p}.attn.wq_b.weight"), "F8_E4M3", vec![n_heads * head_dim, q_lora], wqb_w));
            tensors.push((format!("{p}.attn.wq_b.scale"), "U8", vec![(n_heads * head_dim) / 32, q_lora / 32], wqb_s));
            let (wkv_w, wkv_s, wkv_ref) = make_fp8(&mut seed, head_dim, hidden, 0.25);
            tensors.push((format!("{p}.attn.wkv.weight"), "F8_E4M3", vec![head_dim, hidden], wkv_w));
            tensors.push((format!("{p}.attn.wkv.scale"), "U8", vec![head_dim / 32, hidden / 32], wkv_s));
            // Exercise FP8 wo_a with explicit 32x32 scale on layer 3 to verify dedup-safe loading.
            let woa_ref = if l == 3 {
                let (woa_w, woa_s, woa_rm) =
                    make_fp8(&mut seed, o_groups * o_lora, (n_heads * head_dim) / o_groups, 0.25);
                tensors.push((
                    format!("{p}.attn.wo_a.weight"),
                    "F8_E4M3",
                    vec![o_groups * o_lora, (n_heads * head_dim) / o_groups],
                    woa_w,
                ));
                tensors.push((
                    format!("{p}.attn.wo_a.scale"),
                    "U8",
                    vec![(o_groups * o_lora) / 32, ((n_heads * head_dim) / o_groups) / 32],
                    woa_s,
                ));
                woa_rm
            } else {
                let (woa_b, woa_rm) =
                    make_bf16(&mut seed, o_groups * o_lora, (n_heads * head_dim) / o_groups, 0.25);
                tensors.push((
                    format!("{p}.attn.wo_a.weight"),
                    "BF16",
                    vec![o_groups * o_lora, (n_heads * head_dim) / o_groups],
                    woa_b,
                ));
                woa_rm
            };
            let (wob_w, wob_s, wob_ref) = make_fp8(&mut seed, hidden, o_groups * o_lora, 0.25);
            tensors.push((format!("{p}.attn.wo_b.weight"), "F8_E4M3", vec![hidden, o_groups * o_lora], wob_w));
            tensors.push((format!("{p}.attn.wo_b.scale"), "U8", vec![hidden / 32, (o_groups * o_lora) / 32], wob_s));

            let (comp_ref, idx_ref, ratio) = if l == 2 {
                let cn = vec![1.0f32; head_dim];
                let (cwkv_b, cwkv_v) = make_f32(&mut seed, head_dim * hidden, 0.2);
                let (cwgate_b, cwgate_v) = make_f32(&mut seed, head_dim * hidden, 0.2);
                tensors.push((format!("{p}.attn.compressor.norm.weight"), "F32", vec![head_dim], f32_bytes(&cn)));
                tensors.push((format!("{p}.attn.compressor.wkv.weight"), "F32", vec![head_dim, hidden], cwkv_b));
                tensors.push((format!("{p}.attn.compressor.wgate.weight"), "F32", vec![head_dim, hidden], cwgate_b));

                let (iwqb_b, iwqb_ref) = make_bf16(&mut seed, idx_h * idx_d, q_lora, 0.2);
                let (iwp_b, iwp_ref) = make_bf16(&mut seed, idx_h, hidden, 0.2);
                let (iwk_b, iwk_ref) = make_bf16(&mut seed, idx_d, head_dim, 0.2);
                let ikn = vec![1.0f32; idx_d];
                tensors.push((format!("{p}.attn.indexer.wq_b.weight"), "BF16", vec![idx_h * idx_d, q_lora], iwqb_b));
                tensors.push((format!("{p}.attn.indexer.weights_proj.weight"), "BF16", vec![idx_h, hidden], iwp_b));
                tensors.push((format!("{p}.attn.indexer.wk.weight"), "BF16", vec![idx_d, head_dim], iwk_b));
                tensors.push((format!("{p}.attn.indexer.k_norm.weight"), "F32", vec![idx_d], f32_bytes(&ikn)));

                (
                    Some(CompressorRef {
                        ratio: 2,
                        head_dim,
                        norm: cn,
                        wkv: RefMatrix::F32 { data: cwkv_v, rows: head_dim, cols: hidden },
                        wgate: Some(RefMatrix::F32 { data: cwgate_v, rows: head_dim, cols: hidden }),
                    }),
                    Some(IndexerRef {
                        owns_k: true,
                        compress_ratio: 2,
                        is_candidate_source: true,
                        uses_candidates: false,
                        candidate_topk_blocks: cand_topk,
                        candidate_block_size: cand_bs,
                        n_heads: idx_h,
                        head_dim: idx_d,
                        rope_dim,
                        topk: idx_topk,
                        wq_b: iwqb_ref,
                        weights_proj: iwp_ref,
                        wk: Some(iwk_ref),
                        k_norm: Some(ikn),
                        eps: 1e-20,
                    }),
                    2usize,
                )
            } else if l == 3 {
                // Non-kv_source index source reusing shared compressed KV and candidate blocks (like layers 24/28/32/36).
                let (iwqb_b, iwqb_ref) = make_bf16(&mut seed, idx_h * idx_d, q_lora, 0.2);
                let (iwp_b, iwp_ref) = make_bf16(&mut seed, idx_h, hidden, 0.2);
                tensors.push((format!("{p}.attn.indexer.wq_b.weight"), "BF16", vec![idx_h * idx_d, q_lora], iwqb_b));
                tensors.push((format!("{p}.attn.indexer.weights_proj.weight"), "BF16", vec![idx_h, hidden], iwp_b));

                (
                    None,
                    Some(IndexerRef {
                        owns_k: false,
                        compress_ratio: 2,
                        is_candidate_source: false,
                        uses_candidates: true,
                        candidate_topk_blocks: cand_topk,
                        candidate_block_size: cand_bs,
                        n_heads: idx_h,
                        head_dim: idx_d,
                        rope_dim,
                        topk: idx_topk,
                        wq_b: iwqb_ref,
                        weights_proj: iwp_ref,
                        wk: None,
                        k_norm: None,
                        eps: 1e-20,
                    }),
                    2usize,
                )
            } else {
                (None, None, 0usize)
            };

            let (gw_b, gw_ref) = make_bf16(&mut seed, n_experts, hidden, 0.2);
            let (gb_b, gb_v) = make_f32(&mut seed, n_experts, 0.05);
            tensors.push((format!("{p}.ffn.gate.weight"), "BF16", vec![n_experts, hidden], gw_b));
            tensors.push((format!("{p}.ffn.gate.bias"), "F32", vec![n_experts], gb_b));
            let (sw1_w, sw1_s, sw1_ref) = make_fp8(&mut seed, moe_inter, hidden, 0.2);
            let (sw2_w, sw2_s, sw2_ref) = make_fp8(&mut seed, hidden, moe_inter, 0.2);
            let (sw3_w, sw3_s, sw3_ref) = make_fp8(&mut seed, moe_inter, hidden, 0.2);
            tensors.push((format!("{p}.ffn.shared_experts.w1.weight"), "F8_E4M3", vec![moe_inter, hidden], sw1_w));
            tensors.push((format!("{p}.ffn.shared_experts.w1.scale"), "U8", vec![moe_inter / 32, hidden / 32], sw1_s));
            tensors.push((format!("{p}.ffn.shared_experts.w2.weight"), "F8_E4M3", vec![hidden, moe_inter], sw2_w));
            tensors.push((format!("{p}.ffn.shared_experts.w2.scale"), "U8", vec![hidden / 32, moe_inter / 32], sw2_s));
            tensors.push((format!("{p}.ffn.shared_experts.w3.weight"), "F8_E4M3", vec![moe_inter, hidden], sw3_w));
            tensors.push((format!("{p}.ffn.shared_experts.w3.scale"), "U8", vec![moe_inter / 32, hidden / 32], sw3_s));

            let mut ref_experts = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                let (e1_p, e1_s, e1_ref) = make_fp4(&mut seed, moe_inter, hidden, 0.5);
                let (e2_p, e2_s, e2_ref) = make_fp4(&mut seed, hidden, moe_inter, 0.5);
                let (e3_p, e3_s, e3_ref) = make_fp4(&mut seed, moe_inter, hidden, 0.5);
                tensors.push((format!("{p}.ffn.experts.{e}.w1.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], e1_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w1.scale"), "U8", vec![moe_inter, hidden / 32], e1_s));
                tensors.push((format!("{p}.ffn.experts.{e}.w2.weight"), "F4_E2M1", vec![hidden, moe_inter / 2], e2_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w2.scale"), "U8", vec![hidden, moe_inter / 32], e2_s));
                tensors.push((format!("{p}.ffn.experts.{e}.w3.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], e3_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w3.scale"), "U8", vec![moe_inter, hidden / 32], e3_s));
                ref_experts.push(DecoderExpertRef {
                    w1: e1_ref,
                    w2: e2_ref,
                    w3: e3_ref,
                    swiglu_limit: Some(10.0),
                });
            }

            ref_layers.push(DecoderLayer {
                engram: engram_ref,
                hc_attn_fn: RefMatrix::F32 { data: haf_v, rows: mix_hc, cols: hc_mult * hidden },
                hc_attn_scale: has,
                hc_attn_base: hab_v,
                attn_norm: an,
                attn: DecoderAttention {
                    wq_a: wqa_ref,
                    q_norm: qn,
                    wq_b: wqb_ref,
                    wkv: wkv_ref,
                    kv_norm: kvn,
                    wo_a: woa_ref,
                    wo_b: wob_ref,
                    attn_sink: sink,
                    n_heads,
                    head_dim,
                    rope_dim,
                    o_groups,
                    o_lora_rank: o_lora,
                    window: win,
                    compress_ratio: ratio,
                    is_kv_source: l == 2,
                    is_index_source: l == 2 || l == 3,
                    compressor: comp_ref,
                    indexer: idx_ref,
                    eps: 1e-20,
                    rope_angles: if ratio > 0 { comp_angles.clone() } else { win_angles.clone() },
                    act_quant: true,
                },
                hc_ffn_fn: RefMatrix::F32 { data: hff_v, rows: mix_hc, cols: hc_mult * hidden },
                hc_ffn_scale: hfs,
                hc_ffn_base: hfb_v,
                ffn_norm: fn_w,
                ffn: DecoderMoeRef {
                    gate_weight: gw_ref,
                    gate_bias: gb_v,
                    gate_bias_vl: None,
                    experts: ref_experts,
                    shared_expert: DecoderExpertRef {
                        w1: sw1_ref,
                        w2: sw2_ref,
                        w3: sw3_ref,
                        swiglu_limit: Some(10.0),
                    },
                    top_k,
                    norm_topk_prob: true,
                    route_scale: 1.5,
                    gate_temp: 1.0,
                },
                hc_mult,
                hc_sinkhorn_iters: 20,
                hc_eps: 1e-6,
                norm_eps: 1e-20,
            });
        }

        let tmp = std::env::temp_dir().join(format!("tensx_ds_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let src = tmp.join("hf");
        let dst = tmp.join("bundle.tensx");
        std::fs::create_dir_all(&src).unwrap();

        let mut tc = serde_json::Map::new();
        for (k, v) in [
            ("vocab_size", serde_json::json!(vocab)),
            ("hidden_size", serde_json::json!(hidden)),
            ("moe_intermediate_size", serde_json::json!(moe_inter)),
            ("num_hidden_layers", serde_json::json!(4)),
            ("num_attention_heads", serde_json::json!(n_heads)),
            ("head_dim", serde_json::json!(head_dim)),
            ("qk_rope_head_dim", serde_json::json!(rope_dim)),
            ("q_lora_rank", serde_json::json!(q_lora)),
            ("o_lora_rank", serde_json::json!(o_lora)),
            ("o_groups", serde_json::json!(o_groups)),
            ("swiglu_limit", serde_json::json!(10.0)),
            ("rms_norm_eps", serde_json::json!(1e-20)),
            ("rope_theta", serde_json::json!(10000.0)),
            ("n_routed_experts", serde_json::json!(n_experts)),
            ("n_shared_experts", serde_json::json!(1)),
            ("num_experts_per_tok", serde_json::json!(top_k)),
            ("norm_topk_prob", serde_json::json!(true)),
            ("routed_scaling_factor", serde_json::json!(1.5)),
            ("sliding_window", serde_json::json!(win)),
            ("compress_ratios", serde_json::json!([0, 0, 2, 2])),
            ("compress_rope_theta", serde_json::json!(160000.0)),
            ("kv_source_layer_ids", serde_json::json!([2])),
            ("index_source_layer_ids", serde_json::json!([2, 3])),
            ("index_n_heads", serde_json::json!(idx_h)),
            ("index_head_dim", serde_json::json!(idx_d)),
            ("index_topk", serde_json::json!(idx_topk)),
            ("candidate_source_layer_id", serde_json::json!(2)),
            ("candidate_topk_blocks", serde_json::json!(cand_topk)),
            ("candidate_block_size", serde_json::json!(cand_bs)),
            ("hc_mult", serde_json::json!(hc_mult)),
            ("hc_sinkhorn_iters", serde_json::json!(20)),
            ("hc_eps", serde_json::json!(1e-6)),
            ("engram_layer_ids", serde_json::json!([1])),
            ("engram_num_embeddings", serde_json::json!([eng_rows])),
            ("engram_max_ngram_size", serde_json::json!(eng_max_ng)),
            ("engram_vocab_size", serde_json::json!(16)),
            ("engram_n_heads", serde_json::json!(eng_n_heads)),
            ("engram_head_dim", serde_json::json!(eng_hd)),
            ("engram_pad_token_id", serde_json::json!(2)),
            ("engram_compressed_vocab_size", serde_json::json!(csize)),
        ] {
            tc.insert(k.to_string(), v);
        }
        let cfg_val = serde_json::json!({
            "model_type": "deepseek_v41",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 127,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": serde_json::Value::Object(tc)
        });
        std::fs::write(src.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        std::fs::write(src.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let ref_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src.join("model.safetensors"), &ref_tensors).unwrap();
        tensx_format::compiler::compile_model(&src, &dst, Some("synthetic-ds"), None, None).unwrap();

        let bundle = TensxBundle::open(&dst).unwrap();
        validate_package(&bundle).unwrap();
        drop(bundle);

        let model = DeepseekTensxModel::load(&dst, 32, 8, false).unwrap();
        let cpu_dec = TextDecoder {
            embed: emb_ref,
            layers: ref_layers,
            norm: norm_v,
            head: head_ref,
            hc_mult,
            dim: hidden,
            norm_eps: 1e-20,
        };
        let mut cpu_cache = DecoderCache::new(&cpu_dec.layers).unwrap();

        let prompt = [0u32, 5, 7, 9, 11]; // 5 tokens triggers compress_ratio=2 twice!
        let mut rt = model.runtime.lock().unwrap();
        rt.reset_kv();

        let lookup_eng_f32 = |hashes: &[i64]| -> Vec<f32> {
            let mut out = vec![0.0f32; hashes.len() * eng_hd];
            for (i, &hid) in hashes.iter().enumerate() {
                let row = hid as usize;
                for c in 0..eng_hd {
                    let sc = ue8m0_to_f32(eng_embed_s[row * (eng_hd / 32) + c / 32]);
                    out[i * eng_hd + c] = e4m3fn_to_f32(eng_embed_w[row * eng_hd + c]) * sc;
                }
            }
            out
        };

        let mut last_gpu = Vec::new();
        let mut last_cpu = Vec::new();
        for (pos, &tid) in prompt.iter().enumerate() {
            let h = eng_hash_state.step(&[tid], pos, Some(&[true])).unwrap();
            let eng_f = lookup_eng_f32(&h);
            last_cpu = cpu_dec.step_token(tid, &[eng_f], false, &mut cpu_cache).unwrap();
            last_gpu = model.forward_token(&mut rt, tid, pos, None, false).unwrap();
        }
        // Check prefill parity + 2 decode steps
        for step in 0..3usize {
            let gpu_f32: Vec<f32> = last_gpu.iter().copied().map(bf16_to_f32).collect();
            let max_diff = gpu_f32
                .iter()
                .zip(&last_cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let argmax_gpu = gpu_f32
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let argmax_cpu = last_cpu
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let max_abs_val = last_cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let mean_diff = gpu_f32
                .iter()
                .zip(&last_cpu)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / last_cpu.len() as f32;
            assert!(
                max_diff < 0.25,
                "step {step} max_diff={max_diff} mean_diff={mean_diff} max_val={max_abs_val} (gpu[{argmax_gpu}]={} vs cpu[{argmax_cpu}]={})",
                gpu_f32[argmax_gpu],
                last_cpu[argmax_cpu]
            );
            assert_eq!(argmax_gpu, argmax_cpu, "step {step} argmax mismatch");
            if step < 2 {
                let next_tid = argmax_cpu as u32;
                let pos = prompt.len() + step;
                let h = eng_hash_state.step(&[next_tid], pos, Some(&[true])).unwrap();
                let eng_f = lookup_eng_f32(&h);
                last_cpu = cpu_dec.step_token(next_tid, &[eng_f], false, &mut cpu_cache).unwrap();
                last_gpu = model.forward_token(&mut rt, next_tid, pos, None, false).unwrap();
            }
        }
        drop(rt);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn synthetic_deepseek_compress_ratio_1_and_candidate_consumer_parity() {
        if CudaEngine::new(0).is_err() {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        }
        let hidden = 64usize;
        let head_dim = 32usize;
        let rope_dim = 16usize;
        let q_lora = 32usize;
        let o_lora = 32usize;
        let o_groups = 2usize;
        let n_heads = 2usize;
        let moe_inter = 32usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 64usize;
        let win = 4usize;
        let hc_mult = 2usize;
        let mix_hc = (2 + hc_mult) * hc_mult;
        let idx_h = 2usize;
        let idx_d = 32usize;
        let idx_topk = 2usize;
        let cand_bs = 2usize;
        let cand_topk = 1usize;

        let mut tok_vocab = serde_json::Map::new();
        for i in 0..vocab {
            tok_vocab.insert(format!("t{i}"), serde_json::json!(i));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": tok_vocab, "unk_token": "t2" },
            "pre_tokenizer": { "type": "Whitespace" }
        });

        let mut seed = 135792468u64;
        fn next_f(seed: &mut u64, scale: f32) -> f32 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        let make_fp8 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<u8>, RefMatrix) {
            let mut d = Vec::with_capacity(rows * cols);
            let s = vec![127u8; rows.div_ceil(32) * cols.div_ceil(32)];
            for _ in 0..rows * cols {
                d.push(ref_f32_to_e4m3fn(next_f(seed, scale)));
            }
            let rm = RefMatrix::Fp8 {
                data: d.clone(),
                scale: s.clone(),
                rows,
                cols,
                block_r: 32,
                block_c: 32,
            };
            (d, s, rm)
        };
        let make_fp4 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<u8>, RefMatrix) {
            let mut packed = vec![0u8; rows * (cols / 2)];
            let s = vec![127u8; rows * (cols / 32)];
            for r in 0..rows {
                for c in 0..cols {
                    let nib = ref_f32_to_e2m1(next_f(seed, scale));
                    packed[r * (cols / 2) + c / 2] |= nib << (4 * (c % 2));
                }
            }
            let rm = RefMatrix::Fp4 {
                packed: packed.clone(),
                scale: s.clone(),
                rows,
                cols,
            };
            (packed, s, rm)
        };
        let make_bf16 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, RefMatrix) {
            let mut u = Vec::with_capacity(rows * cols);
            let mut b = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                let w = f32_to_bf16(next_f(seed, scale));
                u.push(w);
                b.extend_from_slice(&w.to_le_bytes());
            }
            (b, RefMatrix::Bf16 { data: u, rows, cols })
        };
        let make_f32 = |seed: &mut u64, len: usize, scale: f32| -> (Vec<u8>, Vec<f32>) {
            let v: Vec<f32> = (0..len).map(|_| next_f(seed, scale)).collect();
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            (b, v)
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let (emb_b, emb_ref) = make_bf16(&mut seed, vocab, hidden, 0.25);
        tensors.push(("embed.weight".into(), "BF16", vec![vocab, hidden], emb_b));
        let (head_b, head_ref) = make_bf16(&mut seed, vocab, hidden, 0.25);
        tensors.push(("head.weight".into(), "BF16", vec![vocab, hidden], head_b));
        let norm_v = vec![1.0f32; hidden];
        tensors.push(("norm.weight".into(), "F32", vec![hidden], f32_bytes(&norm_v)));

        let comp_angles = precompute_rope_angles(rope_dim, 32, 0, 160000.0, 1.0, 32.0, 1.0);
        let mut ref_layers = Vec::new();

        // Layer 0: compress_ratio=1, kv_source, idx_source, candidate_source (like real layer 20).
        // Layer 1: compress_ratio=1, !kv_source, idx_source, uses_candidates (like real layers 24/28/32/36).
        for l in 0..2usize {
            let p = format!("layers.{l}");
            let (haf_b, haf_v) = make_f32(&mut seed, mix_hc * hc_mult * hidden, 0.1);
            let has = [0.2f32, 0.2, 0.2];
            let (hab_b, hab_v) = make_f32(&mut seed, mix_hc, 0.1);
            let (hff_b, hff_v) = make_f32(&mut seed, mix_hc * hc_mult * hidden, 0.1);
            let hfs = [0.2f32, 0.2, 0.2];
            let (hfb_b, hfb_v) = make_f32(&mut seed, mix_hc, 0.1);
            tensors.push((format!("{p}.hc_attn_fn"), "F32", vec![mix_hc, hc_mult * hidden], haf_b));
            tensors.push((format!("{p}.hc_attn_scale"), "F32", vec![3], f32_bytes(&has)));
            tensors.push((format!("{p}.hc_attn_base"), "F32", vec![mix_hc], hab_b));
            tensors.push((format!("{p}.hc_ffn_fn"), "F32", vec![mix_hc, hc_mult * hidden], hff_b));
            tensors.push((format!("{p}.hc_ffn_scale"), "F32", vec![3], f32_bytes(&hfs)));
            tensors.push((format!("{p}.hc_ffn_base"), "F32", vec![mix_hc], hfb_b));

            let an = vec![1.0f32; hidden];
            let fn_w = vec![1.0f32; hidden];
            let qn = vec![1.0f32; q_lora];
            let kvn = vec![1.0f32; head_dim];
            let sink = vec![0.0f32; n_heads];
            tensors.push((format!("{p}.attn_norm.weight"), "F32", vec![hidden], f32_bytes(&an)));
            tensors.push((format!("{p}.ffn_norm.weight"), "F32", vec![hidden], f32_bytes(&fn_w)));
            tensors.push((format!("{p}.attn.q_norm.weight"), "F32", vec![q_lora], f32_bytes(&qn)));
            tensors.push((format!("{p}.attn.kv_norm.weight"), "F32", vec![head_dim], f32_bytes(&kvn)));
            tensors.push((format!("{p}.attn.attn_sink"), "F32", vec![n_heads], f32_bytes(&sink)));

            let (wqa_w, wqa_s, wqa_ref) = make_fp8(&mut seed, q_lora, hidden, 0.25);
            tensors.push((format!("{p}.attn.wq_a.weight"), "F8_E4M3", vec![q_lora, hidden], wqa_w));
            tensors.push((format!("{p}.attn.wq_a.scale"), "U8", vec![q_lora / 32, hidden / 32], wqa_s));
            let (wqb_w, wqb_s, wqb_ref) = make_fp8(&mut seed, n_heads * head_dim, q_lora, 0.25);
            tensors.push((format!("{p}.attn.wq_b.weight"), "F8_E4M3", vec![n_heads * head_dim, q_lora], wqb_w));
            tensors.push((format!("{p}.attn.wq_b.scale"), "U8", vec![(n_heads * head_dim) / 32, q_lora / 32], wqb_s));
            let (wkv_w, wkv_s, wkv_ref) = make_fp8(&mut seed, head_dim, hidden, 0.25);
            tensors.push((format!("{p}.attn.wkv.weight"), "F8_E4M3", vec![head_dim, hidden], wkv_w));
            tensors.push((format!("{p}.attn.wkv.scale"), "U8", vec![head_dim / 32, hidden / 32], wkv_s));
            let (woa_b, woa_ref) = make_bf16(&mut seed, o_groups * o_lora, (n_heads * head_dim) / o_groups, 0.25);
            tensors.push((format!("{p}.attn.wo_a.weight"), "BF16", vec![o_groups * o_lora, (n_heads * head_dim) / o_groups], woa_b));
            let (wob_w, wob_s, wob_ref) = make_fp8(&mut seed, hidden, o_groups * o_lora, 0.25);
            tensors.push((format!("{p}.attn.wo_b.weight"), "F8_E4M3", vec![hidden, o_groups * o_lora], wob_w));
            tensors.push((format!("{p}.attn.wo_b.scale"), "U8", vec![hidden / 32, (o_groups * o_lora) / 32], wob_s));

            let (iwqb_b, iwqb_ref) = make_bf16(&mut seed, idx_h * idx_d, q_lora, 0.2);
            let (iwp_b, iwp_ref) = make_bf16(&mut seed, idx_h, hidden, 0.2);
            tensors.push((format!("{p}.attn.indexer.wq_b.weight"), "BF16", vec![idx_h * idx_d, q_lora], iwqb_b));
            tensors.push((format!("{p}.attn.indexer.weights_proj.weight"), "BF16", vec![idx_h, hidden], iwp_b));

            let (comp_ref, idx_ref) = if l == 0 {
                // ratio == 1 has NO compressor.wgate.weight and uses BF16 wkv in official model.py.
                let cn = vec![1.0f32; head_dim];
                let (cwkv_b, cwkv_ref) = make_bf16(&mut seed, head_dim, hidden, 0.2);
                tensors.push((format!("{p}.attn.compressor.norm.weight"), "F32", vec![head_dim], f32_bytes(&cn)));
                tensors.push((format!("{p}.attn.compressor.wkv.weight"), "BF16", vec![head_dim, hidden], cwkv_b));
                let (iwk_b, iwk_ref) = make_bf16(&mut seed, idx_d, head_dim, 0.2);
                let ikn = vec![1.0f32; idx_d];
                tensors.push((format!("{p}.attn.indexer.wk.weight"), "BF16", vec![idx_d, head_dim], iwk_b));
                tensors.push((format!("{p}.attn.indexer.k_norm.weight"), "F32", vec![idx_d], f32_bytes(&ikn)));
                (
                    Some(CompressorRef {
                        ratio: 1,
                        head_dim,
                        norm: cn,
                        wkv: cwkv_ref,
                        wgate: None,
                    }),
                    Some(IndexerRef {
                        owns_k: true,
                        compress_ratio: 1,
                        is_candidate_source: true,
                        uses_candidates: false,
                        candidate_topk_blocks: cand_topk,
                        candidate_block_size: cand_bs,
                        n_heads: idx_h,
                        head_dim: idx_d,
                        rope_dim,
                        topk: idx_topk,
                        wq_b: iwqb_ref,
                        weights_proj: iwp_ref,
                        wk: Some(iwk_ref),
                        k_norm: Some(ikn),
                        eps: 1e-20,
                    }),
                )
            } else {
                (
                    None,
                    Some(IndexerRef {
                        owns_k: false,
                        compress_ratio: 1,
                        is_candidate_source: false,
                        uses_candidates: true,
                        candidate_topk_blocks: cand_topk,
                        candidate_block_size: cand_bs,
                        n_heads: idx_h,
                        head_dim: idx_d,
                        rope_dim,
                        topk: idx_topk,
                        wq_b: iwqb_ref,
                        weights_proj: iwp_ref,
                        wk: None,
                        k_norm: None,
                        eps: 1e-20,
                    }),
                )
            };

            let (gw_b, gw_ref) = make_bf16(&mut seed, n_experts, hidden, 0.2);
            let (gb_b, gb_v) = make_f32(&mut seed, n_experts, 0.05);
            tensors.push((format!("{p}.ffn.gate.weight"), "BF16", vec![n_experts, hidden], gw_b));
            tensors.push((format!("{p}.ffn.gate.bias"), "F32", vec![n_experts], gb_b));
            let (sw1_w, sw1_s, sw1_ref) = make_fp8(&mut seed, moe_inter, hidden, 0.2);
            let (sw2_w, sw2_s, sw2_ref) = make_fp8(&mut seed, hidden, moe_inter, 0.2);
            let (sw3_w, sw3_s, sw3_ref) = make_fp8(&mut seed, moe_inter, hidden, 0.2);
            tensors.push((format!("{p}.ffn.shared_experts.w1.weight"), "F8_E4M3", vec![moe_inter, hidden], sw1_w));
            tensors.push((format!("{p}.ffn.shared_experts.w1.scale"), "U8", vec![moe_inter / 32, hidden / 32], sw1_s));
            tensors.push((format!("{p}.ffn.shared_experts.w2.weight"), "F8_E4M3", vec![hidden, moe_inter], sw2_w));
            tensors.push((format!("{p}.ffn.shared_experts.w2.scale"), "U8", vec![hidden / 32, moe_inter / 32], sw2_s));
            tensors.push((format!("{p}.ffn.shared_experts.w3.weight"), "F8_E4M3", vec![moe_inter, hidden], sw3_w));
            tensors.push((format!("{p}.ffn.shared_experts.w3.scale"), "U8", vec![moe_inter / 32, hidden / 32], sw3_s));

            let mut ref_experts = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                let (e1_p, e1_s, e1_ref) = make_fp4(&mut seed, moe_inter, hidden, 0.5);
                let (e2_p, e2_s, e2_ref) = make_fp4(&mut seed, hidden, moe_inter, 0.5);
                let (e3_p, e3_s, e3_ref) = make_fp4(&mut seed, moe_inter, hidden, 0.5);
                tensors.push((format!("{p}.ffn.experts.{e}.w1.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], e1_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w1.scale"), "U8", vec![moe_inter, hidden / 32], e1_s));
                tensors.push((format!("{p}.ffn.experts.{e}.w2.weight"), "F4_E2M1", vec![hidden, moe_inter / 2], e2_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w2.scale"), "U8", vec![hidden, moe_inter / 32], e2_s));
                tensors.push((format!("{p}.ffn.experts.{e}.w3.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], e3_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w3.scale"), "U8", vec![moe_inter, hidden / 32], e3_s));
                ref_experts.push(DecoderExpertRef {
                    w1: e1_ref,
                    w2: e2_ref,
                    w3: e3_ref,
                    swiglu_limit: Some(10.0),
                });
            }

            ref_layers.push(DecoderLayer {
                engram: None,
                hc_attn_fn: RefMatrix::F32 { data: haf_v, rows: mix_hc, cols: hc_mult * hidden },
                hc_attn_scale: has,
                hc_attn_base: hab_v,
                attn_norm: an,
                attn: DecoderAttention {
                    wq_a: wqa_ref,
                    q_norm: qn,
                    wq_b: wqb_ref,
                    wkv: wkv_ref,
                    kv_norm: kvn,
                    wo_a: woa_ref,
                    wo_b: wob_ref,
                    attn_sink: sink,
                    n_heads,
                    head_dim,
                    rope_dim,
                    o_groups,
                    o_lora_rank: o_lora,
                    window: win,
                    compress_ratio: 1,
                    is_kv_source: l == 0,
                    is_index_source: true,
                    compressor: comp_ref,
                    indexer: idx_ref,
                    eps: 1e-20,
                    rope_angles: comp_angles.clone(),
                    act_quant: true,
                },
                hc_ffn_fn: RefMatrix::F32 { data: hff_v, rows: mix_hc, cols: hc_mult * hidden },
                hc_ffn_scale: hfs,
                hc_ffn_base: hfb_v,
                ffn_norm: fn_w,
                ffn: DecoderMoeRef {
                    gate_weight: gw_ref,
                    gate_bias: gb_v,
                    gate_bias_vl: None,
                    experts: ref_experts,
                    shared_expert: DecoderExpertRef {
                        w1: sw1_ref,
                        w2: sw2_ref,
                        w3: sw3_ref,
                        swiglu_limit: Some(10.0),
                    },
                    top_k,
                    norm_topk_prob: true,
                    route_scale: 1.5,
                    gate_temp: 1.0,
                },
                hc_mult,
                hc_sinkhorn_iters: 20,
                hc_eps: 1e-6,
                norm_eps: 1e-20,
            });
        }

        let tmp = std::env::temp_dir().join(format!("tensx_ds_cr1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let src = tmp.join("hf");
        let dst = tmp.join("bundle.tensx");
        std::fs::create_dir_all(&src).unwrap();

        let cfg_val = serde_json::json!({
            "model_type": "deepseek_v41",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 63,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "head_dim": head_dim,
                "qk_rope_head_dim": rope_dim,
                "q_lora_rank": q_lora,
                "o_lora_rank": o_lora,
                "o_groups": o_groups,
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000.0,
                "n_routed_experts": n_experts,
                "n_shared_experts": 1,
                "num_experts_per_tok": top_k,
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": win,
                "compress_ratios": [1, 1],
                "compress_rope_theta": 160000.0,
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [0, 1],
                "index_n_heads": idx_h,
                "index_head_dim": idx_d,
                "index_topk": idx_topk,
                "candidate_source_layer_id": 0,
                "candidate_topk_blocks": cand_topk,
                "candidate_block_size": cand_bs,
                "hc_mult": hc_mult,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6
            }
        });
        std::fs::write(src.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        std::fs::write(src.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let ref_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src.join("model.safetensors"), &ref_tensors).unwrap();
        tensx_format::compiler::compile_model(&src, &dst, Some("synthetic-ds-cr1"), None, None).unwrap();

        let bundle = TensxBundle::open(&dst).unwrap();
        validate_package(&bundle).unwrap();
        drop(bundle);

        let model = DeepseekTensxModel::load(&dst, 32, 8, false).unwrap();
        let cpu_dec = TextDecoder {
            embed: emb_ref,
            layers: ref_layers,
            norm: norm_v,
            head: head_ref,
            hc_mult,
            dim: hidden,
            norm_eps: 1e-20,
        };
        let mut cpu_cache = DecoderCache::new(&cpu_dec.layers).unwrap();
        let mut rt = model.runtime.lock().unwrap();
        rt.reset_kv();

        let prompt = [0u32, 3, 6, 9, 12, 15];
        for (pos, &tid) in prompt.iter().enumerate() {
            let cpu_logits = cpu_dec.step_token(tid, &[], false, &mut cpu_cache).unwrap();
            let gpu_logits = model.forward_token(&mut rt, tid, pos, None, false).unwrap();
            let gpu_f32: Vec<f32> = gpu_logits.iter().copied().map(bf16_to_f32).collect();
            let max_diff = gpu_f32
                .iter()
                .zip(&cpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ag_gpu = gpu_f32
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let ag_cpu = cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let mean_diff = gpu_f32
                .iter()
                .zip(&cpu_logits)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / cpu_logits.len() as f32;
            let mut sorted_cpu = cpu_logits.clone();
            sorted_cpu.sort_by(|a, b| b.total_cmp(a));
            let top1_margin = sorted_cpu[0] - sorted_cpu[1];
            let gpu_topk_usize: Vec<usize> =
                rt.shared_topk_idxs.iter().map(|&i| i as usize).collect();
            assert_eq!(gpu_topk_usize, cpu_cache.shared_topk_idxs, "pos {pos} topk mismatch");
            assert_eq!(rt.shared_candidates, cpu_cache.shared_candidates, "pos {pos} candidates mismatch");
            assert!(
                max_diff < 0.25 && mean_diff < 0.05,
                "pos {pos} max_diff={max_diff} mean_diff={mean_diff}"
            );
            if top1_margin > 0.05 {
                assert_eq!(
                    ag_gpu, ag_cpu,
                    "pos {pos} argmax mismatch (margin={top1_margin}): gpu[{ag_gpu}]={} cpu[{ag_gpu}]={} vs gpu[{ag_cpu}]={} cpu[{ag_cpu}]={} max_diff={max_diff}",
                    gpu_f32[ag_gpu], cpu_logits[ag_gpu], gpu_f32[ag_cpu], cpu_logits[ag_cpu]
                );
            }
        }
        drop(rt);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn synthetic_deepseek_chunked_prefill_matches_single_token() {
        if CudaEngine::new(0).is_err() {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        }
        let hidden = 64usize;
        let head_dim = 32usize;
        let rope_dim = 16usize;
        let q_lora = 32usize;
        let o_lora = 32usize;
        let o_groups = 2usize;
        let n_heads = 2usize;
        let moe_inter = 32usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 64usize;
        let win = 4usize;
        let hc_mult = 2usize;
        let mix_hc = (2 + hc_mult) * hc_mult;
        let idx_h = 2usize;
        let idx_d = 32usize;
        let idx_topk = 2usize;
        let cand_bs = 2usize;
        let cand_topk = 1usize;

        let mut tok_vocab = serde_json::Map::new();
        for i in 0..vocab {
            tok_vocab.insert(format!("t{i}"), serde_json::json!(i));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": tok_vocab, "unk_token": "t2" },
            "pre_tokenizer": { "type": "Whitespace" }
        });

        let mut seed = 246813579u64;
        fn next_f(seed: &mut u64, scale: f32) -> f32 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        let make_fp8 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<u8>) {
            let mut d = Vec::with_capacity(rows * cols);
            let s = vec![127u8; rows.div_ceil(32) * cols.div_ceil(32)];
            for _ in 0..rows * cols {
                d.push(ref_f32_to_e4m3fn(next_f(seed, scale)));
            }
            (d, s)
        };
        let make_fp4 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<u8>) {
            let mut packed = vec![0u8; rows * (cols / 2)];
            let s = vec![127u8; rows * (cols / 32)];
            for r in 0..rows {
                for c in 0..cols {
                    let nib = ref_f32_to_e2m1(next_f(seed, scale));
                    packed[r * (cols / 2) + c / 2] |= nib << (4 * (c % 2));
                }
            }
            (packed, s)
        };
        let make_bf16 = |seed: &mut u64, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                let w = f32_to_bf16(next_f(seed, scale));
                b.extend_from_slice(&w.to_le_bytes());
            }
            b
        };
        let make_f32 = |seed: &mut u64, len: usize, scale: f32| -> Vec<u8> {
            (0..len).flat_map(|_| next_f(seed, scale).to_le_bytes()).collect()
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push(("embed.weight".into(), "BF16", vec![vocab, hidden], make_bf16(&mut seed, vocab, hidden, 0.25)));
        tensors.push(("head.weight".into(), "BF16", vec![vocab, hidden], make_bf16(&mut seed, vocab, hidden, 0.25)));
        tensors.push(("norm.weight".into(), "F32", vec![hidden], f32_bytes(&vec![1.0f32; hidden])));

        for l in 0..2usize {
            let p = format!("layers.{l}");
            tensors.push((format!("{p}.hc_attn_fn"), "F32", vec![mix_hc, hc_mult * hidden], make_f32(&mut seed, mix_hc * hc_mult * hidden, 0.1)));
            tensors.push((format!("{p}.hc_attn_scale"), "F32", vec![3], f32_bytes(&[0.2f32, 0.2, 0.2])));
            tensors.push((format!("{p}.hc_attn_base"), "F32", vec![mix_hc], make_f32(&mut seed, mix_hc, 0.1)));
            tensors.push((format!("{p}.hc_ffn_fn"), "F32", vec![mix_hc, hc_mult * hidden], make_f32(&mut seed, mix_hc * hc_mult * hidden, 0.1)));
            tensors.push((format!("{p}.hc_ffn_scale"), "F32", vec![3], f32_bytes(&[0.2f32, 0.2, 0.2])));
            tensors.push((format!("{p}.hc_ffn_base"), "F32", vec![mix_hc], make_f32(&mut seed, mix_hc, 0.1)));

            tensors.push((format!("{p}.attn_norm.weight"), "F32", vec![hidden], f32_bytes(&vec![1.0f32; hidden])));
            tensors.push((format!("{p}.ffn_norm.weight"), "F32", vec![hidden], f32_bytes(&vec![1.0f32; hidden])));
            tensors.push((format!("{p}.attn.q_norm.weight"), "F32", vec![q_lora], f32_bytes(&vec![1.0f32; q_lora])));
            tensors.push((format!("{p}.attn.kv_norm.weight"), "F32", vec![head_dim], f32_bytes(&vec![1.0f32; head_dim])));
            tensors.push((format!("{p}.attn.attn_sink"), "F32", vec![n_heads], f32_bytes(&vec![0.0f32; n_heads])));

            let (wqa_w, wqa_s) = make_fp8(&mut seed, q_lora, hidden, 0.25);
            tensors.push((format!("{p}.attn.wq_a.weight"), "F8_E4M3", vec![q_lora, hidden], wqa_w));
            tensors.push((format!("{p}.attn.wq_a.scale"), "U8", vec![q_lora / 32, hidden / 32], wqa_s));
            let (wqb_w, wqb_s) = make_fp8(&mut seed, n_heads * head_dim, q_lora, 0.25);
            tensors.push((format!("{p}.attn.wq_b.weight"), "F8_E4M3", vec![n_heads * head_dim, q_lora], wqb_w));
            tensors.push((format!("{p}.attn.wq_b.scale"), "U8", vec![(n_heads * head_dim) / 32, q_lora / 32], wqb_s));
            let (wkv_w, wkv_s) = make_fp8(&mut seed, head_dim, hidden, 0.25);
            tensors.push((format!("{p}.attn.wkv.weight"), "F8_E4M3", vec![head_dim, hidden], wkv_w));
            tensors.push((format!("{p}.attn.wkv.scale"), "U8", vec![head_dim / 32, hidden / 32], wkv_s));
            tensors.push((format!("{p}.attn.wo_a.weight"), "BF16", vec![o_groups * o_lora, (n_heads * head_dim) / o_groups], make_bf16(&mut seed, o_groups * o_lora, (n_heads * head_dim) / o_groups, 0.25)));
            let (wob_w, wob_s) = make_fp8(&mut seed, hidden, o_groups * o_lora, 0.25);
            tensors.push((format!("{p}.attn.wo_b.weight"), "F8_E4M3", vec![hidden, o_groups * o_lora], wob_w));
            tensors.push((format!("{p}.attn.wo_b.scale"), "U8", vec![hidden / 32, (o_groups * o_lora) / 32], wob_s));

            tensors.push((format!("{p}.attn.indexer.wq_b.weight"), "BF16", vec![idx_h * idx_d, q_lora], make_bf16(&mut seed, idx_h * idx_d, q_lora, 0.2)));
            tensors.push((format!("{p}.attn.indexer.weights_proj.weight"), "BF16", vec![idx_h, hidden], make_bf16(&mut seed, idx_h, hidden, 0.2)));
            if l == 0 {
                tensors.push((format!("{p}.attn.compressor.norm.weight"), "F32", vec![head_dim], f32_bytes(&vec![1.0f32; head_dim])));
                tensors.push((format!("{p}.attn.compressor.wkv.weight"), "BF16", vec![head_dim, hidden], make_bf16(&mut seed, head_dim, hidden, 0.2)));
                tensors.push((format!("{p}.attn.compressor.wgate.weight"), "BF16", vec![head_dim, hidden], make_bf16(&mut seed, head_dim, hidden, 0.2)));
                tensors.push((format!("{p}.attn.indexer.wk.weight"), "BF16", vec![idx_d, head_dim], make_bf16(&mut seed, idx_d, head_dim, 0.2)));
                tensors.push((format!("{p}.attn.indexer.k_norm.weight"), "F32", vec![idx_d], f32_bytes(&vec![1.0f32; idx_d])));
            }

            tensors.push((format!("{p}.ffn.gate.weight"), "BF16", vec![n_experts, hidden], make_bf16(&mut seed, n_experts, hidden, 0.2)));
            tensors.push((format!("{p}.ffn.gate.bias"), "F32", vec![n_experts], make_f32(&mut seed, n_experts, 0.05)));
            let (sw1_w, sw1_s) = make_fp8(&mut seed, moe_inter, hidden, 0.2);
            let (sw2_w, sw2_s) = make_fp8(&mut seed, hidden, moe_inter, 0.2);
            let (sw3_w, sw3_s) = make_fp8(&mut seed, moe_inter, hidden, 0.2);
            tensors.push((format!("{p}.ffn.shared_experts.w1.weight"), "F8_E4M3", vec![moe_inter, hidden], sw1_w));
            tensors.push((format!("{p}.ffn.shared_experts.w1.scale"), "U8", vec![moe_inter / 32, hidden / 32], sw1_s));
            tensors.push((format!("{p}.ffn.shared_experts.w2.weight"), "F8_E4M3", vec![hidden, moe_inter], sw2_w));
            tensors.push((format!("{p}.ffn.shared_experts.w2.scale"), "U8", vec![hidden / 32, moe_inter / 32], sw2_s));
            tensors.push((format!("{p}.ffn.shared_experts.w3.weight"), "F8_E4M3", vec![moe_inter, hidden], sw3_w));
            tensors.push((format!("{p}.ffn.shared_experts.w3.scale"), "U8", vec![moe_inter / 32, hidden / 32], sw3_s));

            for e in 0..n_experts {
                let (e1_p, e1_s) = make_fp4(&mut seed, moe_inter, hidden, 0.5);
                let (e2_p, e2_s) = make_fp4(&mut seed, hidden, moe_inter, 0.5);
                let (e3_p, e3_s) = make_fp4(&mut seed, moe_inter, hidden, 0.5);
                tensors.push((format!("{p}.ffn.experts.{e}.w1.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], e1_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w1.scale"), "U8", vec![moe_inter, hidden / 32], e1_s));
                tensors.push((format!("{p}.ffn.experts.{e}.w2.weight"), "F4_E2M1", vec![hidden, moe_inter / 2], e2_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w2.scale"), "U8", vec![hidden, moe_inter / 32], e2_s));
                tensors.push((format!("{p}.ffn.experts.{e}.w3.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], e3_p));
                tensors.push((format!("{p}.ffn.experts.{e}.w3.scale"), "U8", vec![moe_inter, hidden / 32], e3_s));
            }
        }

        let tmp = std::env::temp_dir().join(format!("tensx_ds_chunk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let src = tmp.join("hf");
        let dst = tmp.join("bundle.tensx");
        std::fs::create_dir_all(&src).unwrap();

        let cfg_val = serde_json::json!({
            "model_type": "deepseek_v41",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 63,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "head_dim": head_dim,
                "qk_rope_head_dim": rope_dim,
                "q_lora_rank": q_lora,
                "o_lora_rank": o_lora,
                "o_groups": o_groups,
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000.0,
                "n_routed_experts": n_experts,
                "n_shared_experts": 1,
                "num_experts_per_tok": top_k,
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": win,
                "compress_ratios": [2, 2],
                "compress_rope_theta": 160000.0,
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [0, 1],
                "index_n_heads": idx_h,
                "index_head_dim": idx_d,
                "index_topk": idx_topk,
                "candidate_source_layer_id": 0,
                "candidate_topk_blocks": cand_topk,
                "candidate_block_size": cand_bs,
                "hc_mult": hc_mult,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6
            }
        });
        std::fs::write(src.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        std::fs::write(src.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let ref_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src.join("model.safetensors"), &ref_tensors).unwrap();
        tensx_format::compiler::compile_model(&src, &dst, Some("synthetic-ds-chunk"), None, None).unwrap();

        let model = DeepseekTensxModel::load(&dst, 32, 4, false).unwrap();
        let prompt = [0u32, 3, 6, 9];
        let mut rt = model.runtime.lock().unwrap();

        // 1. Sequencial (1 token por vez)
        rt.reset_kv();
        let mut seq_logits = Vec::new();
        for (pos, &tid) in prompt.iter().enumerate() {
            seq_logits = model.forward_token(&mut rt, tid, pos, None, false).unwrap();
        }
        let seq_topk = rt.shared_topk_idxs.clone();
        let seq_cand = rt.shared_candidates.clone();
        let seq_next = model.forward_token(&mut rt, 12, prompt.len(), None, false).unwrap();

        // 2. Chunked (t = 4)
        rt.reset_kv();
        let overrides = vec![None; prompt.len()];
        let is_vis = vec![false; prompt.len()];
        let chunk_logits = model
            .forward_chunk_inner(&mut rt, &prompt, 0, &overrides, &is_vis, true)
            .unwrap();
        let chunk_topk = rt.shared_topk_idxs.clone();
        let chunk_cand = rt.shared_candidates.clone();
        let chunk_next = model.forward_token(&mut rt, 12, prompt.len(), None, false).unwrap();

        assert_eq!(chunk_topk, seq_topk, "shared_topk_idxs mismatch after chunked prefill");
        assert_eq!(chunk_cand, seq_cand, "shared_candidates mismatch after chunked prefill");

        for (label, a, b) in [
            ("chunk_last", &chunk_logits, &seq_logits),
            ("next_after_chunk", &chunk_next, &seq_next),
        ] {
            let af: Vec<f32> = a.iter().copied().map(bf16_to_f32).collect();
            let bf: Vec<f32> = b.iter().copied().map(bf16_to_f32).collect();
            let max_diff = af.iter().zip(&bf).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let ag_a = af.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            let ag_b = bf.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            assert!(max_diff <= 0.05, "{label}: max_diff={max_diff}");
            assert_eq!(ag_a, ag_b, "{label}: argmax mismatch ({ag_a} vs {ag_b})");
        }
        drop(rt);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn benchmark_real_dimensions_single_layer() {
        let hidden = 5120usize;
        let q_lora = 1280usize;
        let o_lora = 1024usize;
        let o_groups = 8usize;
        let n_heads = 64usize;
        let head_dim = 512usize;
        let rope_dim = 64usize;
        let moe_inter = 2304usize;
        let n_experts = 16usize;
        let top_k = 6usize;
        let vocab = 256usize;
        let win = 128usize;
        let hc_mult = 4usize;
        let mix_hc = (2 + hc_mult) * hc_mult;
        let group_in = (n_heads * head_dim) / o_groups; // 4096

        let mut tok_vocab = serde_json::Map::new();
        for i in 0..vocab {
            tok_vocab.insert(format!("t{i}"), serde_json::json!(i));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": tok_vocab, "unk_token": "t2" },
            "pre_tokenizer": { "type": "Whitespace" }
        });

        // Fast finite byte patterns (avoid E4M3FN NaN 0x7f/0xff and huge magnitudes).
        let fill_fp8 = |len: usize| -> Vec<u8> {
            const PAT: [u8; 8] = [0x20, 0xa0, 0x24, 0xa4, 0x28, 0xa8, 0x1c, 0x9c];
            (0..len).map(|i| PAT[i & 7]).collect()
        };
        let fill_fp4_packed = |len: usize| -> Vec<u8> {
            const PAT: [u8; 4] = [0x12, 0x9a, 0x21, 0xa9];
            (0..len).map(|i| PAT[i & 3]).collect()
        };
        let fill_bf16 = |len: usize, val: f32| -> Vec<u8> {
            let b = f32_to_bf16(val).to_le_bytes();
            let mut out = Vec::with_capacity(len * 2);
            for _ in 0..len {
                out.extend_from_slice(&b);
            }
            out
        };
        let fill_f32 = |len: usize, val: f32| -> Vec<u8> {
            let b = val.to_le_bytes();
            let mut out = Vec::with_capacity(len * 4);
            for _ in 0..len {
                out.extend_from_slice(&b);
            }
            out
        };

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push(("embed.weight".into(), "BF16", vec![vocab, hidden], fill_bf16(vocab * hidden, 0.01)));
        tensors.push(("head.weight".into(), "BF16", vec![vocab, hidden], fill_bf16(vocab * hidden, 0.01)));
        tensors.push(("norm.weight".into(), "F32", vec![hidden], fill_f32(hidden, 1.0)));

        let p = "layers.0";
        tensors.push((format!("{p}.hc_attn_fn"), "F32", vec![mix_hc, hc_mult * hidden], fill_f32(mix_hc * hc_mult * hidden, 0.001)));
        tensors.push((format!("{p}.hc_attn_scale"), "F32", vec![3], fill_f32(3, 0.1)));
        tensors.push((format!("{p}.hc_attn_base"), "F32", vec![mix_hc], fill_f32(mix_hc, 0.0)));
        tensors.push((format!("{p}.hc_ffn_fn"), "F32", vec![mix_hc, hc_mult * hidden], fill_f32(mix_hc * hc_mult * hidden, 0.001)));
        tensors.push((format!("{p}.hc_ffn_scale"), "F32", vec![3], fill_f32(3, 0.1)));
        tensors.push((format!("{p}.hc_ffn_base"), "F32", vec![mix_hc], fill_f32(mix_hc, 0.0)));

        tensors.push((format!("{p}.attn_norm.weight"), "F32", vec![hidden], fill_f32(hidden, 1.0)));
        tensors.push((format!("{p}.ffn_norm.weight"), "F32", vec![hidden], fill_f32(hidden, 1.0)));
        tensors.push((format!("{p}.attn.q_norm.weight"), "F32", vec![q_lora], fill_f32(q_lora, 1.0)));
        tensors.push((format!("{p}.attn.kv_norm.weight"), "F32", vec![head_dim], fill_f32(head_dim, 1.0)));
        tensors.push((format!("{p}.attn.attn_sink"), "F32", vec![n_heads], fill_f32(n_heads, 0.0)));

        let push_fp8 = |ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, name: &str, rows: usize, cols: usize| {
            ts.push((format!("{name}.weight"), "F8_E4M3", vec![rows, cols], fill_fp8(rows * cols)));
            ts.push((
                format!("{name}.scale"),
                "U8",
                vec![rows.div_ceil(32), cols.div_ceil(32)],
                vec![123u8; rows.div_ceil(32) * cols.div_ceil(32)],
            ));
        };
        push_fp8(&mut tensors, &format!("{p}.attn.wq_a"), q_lora, hidden);
        push_fp8(&mut tensors, &format!("{p}.attn.wq_b"), n_heads * head_dim, q_lora);
        push_fp8(&mut tensors, &format!("{p}.attn.wkv"), head_dim, hidden);
        push_fp8(&mut tensors, &format!("{p}.attn.wo_a"), o_groups * o_lora, group_in);
        push_fp8(&mut tensors, &format!("{p}.attn.wo_b"), hidden, o_groups * o_lora);

        tensors.push((format!("{p}.ffn.gate.weight"), "BF16", vec![n_experts, hidden], fill_bf16(n_experts * hidden, 0.01)));
        tensors.push((format!("{p}.ffn.gate.bias"), "F32", vec![n_experts], fill_f32(n_experts, 0.0)));
        push_fp8(&mut tensors, &format!("{p}.ffn.shared_experts.w1"), moe_inter, hidden);
        push_fp8(&mut tensors, &format!("{p}.ffn.shared_experts.w2"), hidden, moe_inter);
        push_fp8(&mut tensors, &format!("{p}.ffn.shared_experts.w3"), moe_inter, hidden);

        for e in 0..n_experts {
            tensors.push((format!("{p}.ffn.experts.{e}.w1.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], fill_fp4_packed(moe_inter * (hidden / 2))));
            tensors.push((format!("{p}.ffn.experts.{e}.w1.scale"), "U8", vec![moe_inter, hidden / 32], vec![123u8; moe_inter * (hidden / 32)]));
            tensors.push((format!("{p}.ffn.experts.{e}.w2.weight"), "F4_E2M1", vec![hidden, moe_inter / 2], fill_fp4_packed(hidden * (moe_inter / 2))));
            tensors.push((format!("{p}.ffn.experts.{e}.w2.scale"), "U8", vec![hidden, moe_inter / 32], vec![123u8; hidden * (moe_inter / 32)]));
            tensors.push((format!("{p}.ffn.experts.{e}.w3.weight"), "F4_E2M1", vec![moe_inter, hidden / 2], fill_fp4_packed(moe_inter * (hidden / 2))));
            tensors.push((format!("{p}.ffn.experts.{e}.w3.scale"), "U8", vec![moe_inter, hidden / 32], vec![123u8; moe_inter * (hidden / 32)]));
        }

        let tmp = std::env::temp_dir().join(format!("tensx_ds_bench_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let src = tmp.join("hf");
        let dst = tmp.join("bundle.tensx");
        std::fs::create_dir_all(&src).unwrap();

        let cfg_val = serde_json::json!({
            "model_type": "deepseek_v41",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 255,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 1,
                "num_attention_heads": n_heads,
                "head_dim": head_dim,
                "qk_rope_head_dim": rope_dim,
                "q_lora_rank": q_lora,
                "o_lora_rank": o_lora,
                "o_groups": o_groups,
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000.0,
                "n_routed_experts": n_experts,
                "n_shared_experts": 1,
                "num_experts_per_tok": top_k,
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": win,
                "compress_ratios": [0],
                "compress_rope_theta": 160000.0,
                "kv_source_layer_ids": [],
                "index_source_layer_ids": [],
                "hc_mult": hc_mult,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6
            }
        });
        std::fs::write(src.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        std::fs::write(src.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let ref_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src.join("model.safetensors"), &ref_tensors).unwrap();
        drop(tensors);
        tensx_format::compiler::compile_model(&src, &dst, Some("bench-ds-v41"), None, None).unwrap();

        // Keep expert cache compact for GPUs with ~1.6 GiB free VRAM.
        let model = DeepseekTensxModel::load(&dst, 128, 12, false).unwrap();
        let prefill_tokens = 32usize;
        let decode_tokens = 16usize;

        let mut rt = model.runtime.lock().unwrap();
        rt.reset_kv();
        // Warmup 1 token to prime CUDA kernels.
        let _ = model.forward_token(&mut rt, 0, 0, None, false).unwrap();
        rt.reset_kv();
        rt.expert_cache.hits = 0;
        rt.expert_cache.misses = 0;

        let t_pre = Instant::now();
        let mut last_logits = Vec::new();
        for pos in 0..prefill_tokens {
            let tid = (pos % (vocab - 1)) as u32;
            last_logits = model.forward_token(&mut rt, tid, pos, None, false).unwrap();
        }
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        for step in 0..decode_tokens {
            let next_tid = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| bf16_to_f32(*a.1).total_cmp(&bf16_to_f32(*b.1)))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            last_logits = model
                .forward_token(&mut rt, next_tid, prefill_tokens + step, None, false)
                .unwrap();
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let single_layer_decode_ms = decode_ms / decode_tokens as f64;
        let extrapolated_40_layer_decode_tok_s = 1000.0 / (single_layer_decode_ms * 40.0);
        let (hits, misses) = (rt.expert_cache.hits, rt.expert_cache.misses);
        drop(rt);
        let _ = std::fs::remove_dir_all(&tmp);

        let bench = serde_json::json!({
            "model": "deepseek_v41_real_dim_1layer",
            "hidden_size": hidden,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "moe_intermediate_size": moe_inter,
            "hc_mult": hc_mult,
            "prefill_tokens": prefill_tokens,
            "prefill_ms": prefill_ms,
            "decode_tokens": decode_tokens,
            "decode_ms": decode_ms,
            "single_layer_decode_ms": single_layer_decode_ms,
            "extrapolated_40_layer_decode_tok_s": extrapolated_40_layer_decode_tok_s,
            "expert_cache_hits": hits,
            "expert_cache_misses": misses,
        });
        println!("BENCH_JSON:{bench}");
    }

    #[test]
    fn plan_expert_cache_slots_caps_to_free_vram() {
        // DeepSeek V4.1 Flash FP4 expert: mi=2304, h=5120 -> 17.93 MiB (~18_800_640 B aligned)
        let slot_bytes = align256(2304 * 2560)
            + align256(2304 * 160)
            + align256(5120 * 1152)
            + align256(5120 * 72)
            + align256(2304 * 2560)
            + align256(2304 * 160);
        let total_experts = 40 * 384;
        // 3000 MiB free - 896 MiB headroom = 2104 MiB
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

    #[test]
    fn chunked_pinned_matvec_matches_unchunked() {
        let Ok(eng) = CudaEngine::new(0) else {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        };
        eng.bind_current_thread().unwrap();
        let kernels = DeepseekCudaKernels::load(&eng).unwrap();
        let rows = 96usize;
        let cols = 64usize;
        let mut seed = 987654321u64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.25
        };

        let x_bf16: Vec<u16> = (0..cols).map(|_| f32_to_bf16(next_f())).collect();
        let x_dev = eng.upload_u16(&x_bf16).unwrap();

        // 1. PinnedBf16: full slab vs 16-row slab
        let w_u16: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f())).collect();
        let mut zero_budget = 0usize;
        let lw_bf16 = LinearWeight::from_bf16_u16(&eng, &w_u16, rows, cols, &mut zero_budget).unwrap();
        let out_full = eng.alloc(rows * 2).unwrap();
        let out_chunk = eng.alloc(rows * 2).unwrap();
        let full_w = eng.alloc(rows * cols * 2).unwrap();
        let full_s = eng.alloc(16).unwrap();
        let small_w = eng.alloc(16 * cols * 2).unwrap();
        let small_s = eng.alloc(16).unwrap();
        lw_bf16.matvec(&eng, &kernels, x_dev.ptr, out_full.ptr, &full_w, &full_s).unwrap();
        lw_bf16.matvec(&eng, &kernels, x_dev.ptr, out_chunk.ptr, &small_w, &small_s).unwrap();
        eng.sync().unwrap();
        let a = eng.download_u16(&out_full, rows).unwrap();
        let b = eng.download_u16(&out_chunk, rows).unwrap();
        assert_eq!(a, b, "chunked PinnedBf16 must match unchunked exactly");

        // 2. PinnedFp8: full slab vs 32-row slab with distinct scales per block row
        let w_fp8: Vec<u8> = (0..rows * cols)
            .map(|i| {
                let sign = if i % 3 == 0 { 0x80 } else { 0 };
                let exp = 5 + ((i * 7) % 3) as u8;
                let mant = (i * 5 % 7) as u8;
                sign | (exp << 3) | mant
            })
            .collect();
        let s_fp8: Vec<u8> = (0..3 * 2).map(|i| 125u8 + (i as u8 % 5)).collect();
        let mut pw = eng.alloc_pinned(w_fp8.len()).unwrap();
        pw.as_mut_slice()[..w_fp8.len()].copy_from_slice(&w_fp8);
        let mut ps = eng.alloc_pinned(s_fp8.len()).unwrap();
        ps.as_mut_slice()[..s_fp8.len()].copy_from_slice(&s_fp8);
        let lw_fp8 = LinearWeight::PinnedFp8 {
            w: pw,
            s: ps,
            rows,
            cols,
            block_r: 32,
            block_c: 32,
        };
        let chunk_fp8_w = eng.alloc(32 * cols).unwrap();
        let chunk_fp8_s = eng.alloc(2).unwrap();
        lw_fp8.matvec(&eng, &kernels, x_dev.ptr, out_full.ptr, &full_w, &full_s).unwrap();
        lw_fp8.matvec(&eng, &kernels, x_dev.ptr, out_chunk.ptr, &chunk_fp8_w, &chunk_fp8_s).unwrap();
        eng.sync().unwrap();
        let a8 = eng.download_u16(&out_full, rows).unwrap();
        let b8 = eng.download_u16(&out_chunk, rows).unwrap();
        assert_eq!(a8, b8, "chunked PinnedFp8 must match unchunked exactly");
    }
}

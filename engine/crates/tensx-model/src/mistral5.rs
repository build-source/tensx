//! Executor nativo Rust + CUDA para **Mistral 5 (`mistral_large5` / NemoChonk)**.
//! Suporta:
//! - Wide Residual streams (FP32, `num_residuals = 3`, `write`/`retention`/`read` logits)
//! - Atenção híbrida:
//!   - Gated DeltaProduct (GDP) linear attention com `causal_conv1d` e `num_householder = 3`
//!   - Sparse MQA (NoPE) + DSA Indexer (LayerNorm + ReLU dot-product)
//! - FFN densa Clamped-ReLU2 (`relu(bf16(scale * tanh(x / scale)))^2`)
//! - Shortcut Latent MoE (roteamento `NORMALIZED_SIGMOID` + `router_biases`, especialistas MXFP4
//!   empacotados em `U8` E2M1x2 + escalas UE8M0 bloco-32 lidos nativamente sem re-quantização)
//! - Cache LRU de especialistas MXFP4 na VRAM
//! - Tokenizer Tekken v15 (`tekken.json`) e configuração nativa `params.json`
//! - Encoder visual Pixtral em streaming (`Mistral5VisionEncoder`, 0 VRAM ociosa)

use crate::bundle_tokenizer::load_bundle_tokenizer;
pub use crate::mistral5_reference::{
    parse_hybrid_layer_pattern, FfnKind, Mistral5LayerSpec, MixerKind,
};
pub use crate::mistral5_vision::Mistral5VisionConfig;
use crate::mistral5_vision::Mistral5VisionEncoder;
use crate::sampling::{sample_from_bf16_logits, SplitMix64};
use crate::{strip_terminal_eos, GenerationResult, PrefillProgress, SamplingParams};
use anyhow::{anyhow, bail, ensure, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tensx_cuda::mistral5::Mistral5CudaKernels;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf, PinnedBuf};
use tensx_format::TensxBundle;
use tokenizers::Tokenizer;

// ============================================================================
// 1. Config structs & validation
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5Params {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub nope: Option<String>,
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub layer_naming_convention: Option<String>,
    #[serde(default)]
    pub ffn_type: Option<String>,
    #[serde(default = "default_clamp_scale")]
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default = "default_true")]
    pub unemb_logits_in_fp32: bool,
    pub gdp: Mistral5GdpConfig,
    pub residual: Mistral5ResidualConfig,
    pub moe: Mistral5MoeConfig,
    #[serde(default)]
    pub dsa: Option<Mistral5DsaConfig>,
    #[serde(default)]
    pub vision_encoder: Option<serde_json::Value>,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    #[serde(default = "default_output_gate")]
    pub output_gate: String,
    #[serde(default)]
    pub decay: Option<Mistral5GdpDecay>,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5GdpDecay {
    #[serde(default = "default_softplus")]
    pub activation: String,
    #[serde(default)]
    pub lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5ResidualConfig {
    pub wide_residual: Mistral5WideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5WideResidualConfig {
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
    pub retention: Mistral5RetentionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5RetentionConfig {
    pub max_forget: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_routed_scale")]
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    #[serde(default = "default_one")]
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default = "default_true")]
    pub expert_latent_rms_norm: bool,
    #[serde(default = "default_true")]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    #[serde(default = "default_renorm")]
    pub renorm_strategy: String,
    #[serde(default = "default_true")]
    pub use_load_balancing_bias: bool,
    #[serde(default = "default_bias_space")]
    pub router_bias_space: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mistral5DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_idx_eps")]
    pub norm_eps: f32,
    #[serde(default)]
    pub sharing: Option<String>,
}

fn default_norm_eps() -> f32 {
    1e-5
}
fn default_idx_eps() -> f32 {
    1e-6
}
fn default_clamp_scale() -> f32 {
    16.0
}
fn default_routed_scale() -> f32 {
    1.0
}
fn default_one() -> usize {
    1
}
fn default_true() -> bool {
    true
}
fn default_bos() -> u32 {
    1
}
fn default_eos() -> u32 {
    2
}
fn default_output_gate() -> String {
    "mamba2".to_string()
}
fn default_softplus() -> String {
    "softplus".to_string()
}
fn default_renorm() -> String {
    "NORMALIZED_SIGMOID".to_string()
}
fn default_bias_space() -> String {
    "score".to_string()
}

impl Mistral5Params {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let cfg: Self =
            serde_json::from_slice(bytes).context("params.json de Mistral 5 inválido")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn max_context(&self) -> usize {
        self.max_position_embeddings
            .or(self.max_seq_len)
            .unwrap_or(1_048_576)
    }

    pub fn validate(&self) -> Result<Vec<Mistral5LayerSpec>> {
        ensure!(
            self.dim > 0
                && self.n_layers > 0
                && self.n_layers <= 512
                && self.head_dim > 0
                && self.head_dim <= 256
                && self.hidden_dim > 0
                && self.n_heads > 0
                && self.n_kv_heads > 0
                && self.n_heads % self.n_kv_heads == 0
                && self.vocab_size > 0
                && self.norm_eps.is_finite()
                && self.norm_eps > 0.0
                && self.squared_relu_tanh_clamp_scale.is_finite()
                && self.squared_relu_tanh_clamp_scale > 0.0,
            "Dimensões principais Mistral 5 inválidas"
        );
        ensure!(
            self.hybrid_layer_pattern.len() == self.n_layers,
            "hybrid_layer_pattern tem {} chars, mas n_layers = {}",
            self.hybrid_layer_pattern.len(),
            self.n_layers
        );
        if let Some(ref conv) = self.layer_naming_convention {
            ensure!(conv == "megatron", "layer_naming_convention não suportada: {conv}");
        }
        if let Some(ref ffn) = self.ffn_type {
            ensure!(ffn == "squared_relu", "ffn_type não suportado: {ffn}");
        }
        if let Some(ref nope) = self.nope {
            ensure!(nope == "nope", "Modo nope não suportado: {nope}");
        }

        // GDP checks
        let g = &self.gdp;
        ensure!(
            g.n_qk_heads > 0
                && g.n_qk_heads == g.n_v_heads
                && g.qk_head_dim > 0
                && g.qk_head_dim <= 128
                && g.v_head_dim > 0
                && g.v_head_dim <= 128
                && g.conv_kernel_size >= 2
                && g.conv_kernel_size <= 16
                && g.num_householder >= 1
                && g.num_householder <= 8
                && g.output_gate == "mamba2",
            "Configuração GDP do Mistral 5 inválida"
        );
        if let Some(ref d) = g.decay {
            ensure!(d.activation == "softplus", "GDP decay activation não suportada: {}", d.activation);
        }

        // Wide residual checks
        let wr = &self.residual.wide_residual;
        ensure!(
            wr.num_residuals >= 1 && wr.num_residuals <= 16,
            "num_residuals inválido: {}",
            wr.num_residuals
        );
        ensure!(!wr.wide_embedding, "wide_embedding=true ainda não suportado");
        ensure!(
            wr.retention.max_forget.is_finite() && wr.retention.max_forget >= 0.0,
            "max_forget inválido"
        );

        // MoE checks
        let m = &self.moe;
        ensure!(
            m.num_experts > 0
                && m.num_experts_per_tok > 0
                && m.num_experts_per_tok <= m.num_experts
                && m.expert_hidden_dim > 0
                && m.expert_latent_dim > 0
                && m.expert_hidden_dim % 32 == 0
                && m.expert_latent_dim % 32 == 0
                && m.num_shared_experts > 0
                && m.shortcut_moe_pos1
                && m.expert_latent_rms_norm
                && m.renorm_strategy == "NORMALIZED_SIGMOID"
                && m.router_bias_space == "score",
            "Configuração MoE do Mistral 5 inválida"
        );
        if let Some(ref fq) = m.experts_fake_quant {
            ensure!(fq == "mxfp4", "experts_fake_quant não suportado: {fq}");
        }

        // DSA checks
        let (use_dsa, sharing) = if let Some(ref dsa) = self.dsa {
            ensure!(
                dsa.topk > 0 && dsa.n_heads > 0 && dsa.head_dim > 0 && dsa.norm_eps > 0.0,
                "Configuração DSA do Mistral 5 inválida"
            );
            (true, dsa.sharing.as_deref())
        } else {
            (false, None)
        };

        parse_hybrid_layer_pattern(&self.hybrid_layer_pattern, sharing, use_dsa)
    }
}

pub fn validate_config(bytes: &[u8]) -> Result<()> {
    let cfg = Mistral5Params::from_bytes(bytes)?;
    let _ = cfg.validate()?;
    if let Some(vcfg) = Mistral5VisionConfig::from_config_bytes(bytes)? {
        vcfg.validate()?;
    }
    Ok(())
}

fn check_tensor(bundle: &TensxBundle, name: &str, dtype: &str, shape: &[usize]) -> Result<()> {
    let seg = bundle
        .segment(name)
        .with_context(|| format!("Tensor Mistral 5 ausente: {name}"))?;
    ensure!(
        seg.dtype.as_deref() == Some(dtype),
        "Dtype inválido em {name}: esperado {dtype}, obtido {:?}",
        seg.dtype
    );
    ensure!(
        seg.shape.as_deref() == Some(shape),
        "Dimensões incompatíveis em {name}: esperado {shape:?}, obtido {:?}",
        seg.shape
    );
    Ok(())
}

pub fn validate_package(bundle: &TensxBundle) -> Result<()> {
    let cfg_bytes = bundle.read_config_resource()?;
    let cfg = Mistral5Params::from_bytes(&cfg_bytes)?;
    let specs = cfg.validate()?;

    let d = cfg.dim;
    let ns = cfg.residual.wide_residual.num_residuals;
    check_tensor(bundle, "tok_embeddings.weight", "BF16", &[cfg.vocab_size, d])?;
    check_tensor(bundle, "norm.weight", "BF16", &[d])?;
    check_tensor(bundle, "output.weight", "BF16", &[cfg.vocab_size, d])?;
    check_tensor(bundle, "wide_residual_readout.read_logit", "BF16", &[ns])?;

    for spec in &specs {
        let ap = format!("layers.{}", spec.attn_sublayer_idx);
        check_tensor(bundle, &format!("{ap}.attention_norm.weight"), "BF16", &[d])?;
        check_tensor(bundle, &format!("{ap}.attention_connection.reader.read_logit"), "BF16", &[ns])?;
        check_tensor(bundle, &format!("{ap}.attention_connection.writer.write_logit"), "BF16", &[ns])?;
        check_tensor(bundle, &format!("{ap}.attention_connection.writer.discount.retention_logit"), "BF16", &[ns])?;

        match spec.mixer_kind {
            MixerKind::LinearGdp => {
                let g = &cfg.gdp;
                let qd = g.n_qk_heads * g.qk_head_dim;
                let kd = g.n_qk_heads * g.num_householder * g.qk_head_dim;
                let vd = g.n_v_heads * g.num_householder * g.v_head_dim;
                let od = g.n_v_heads * g.v_head_dim;
                check_tensor(bundle, &format!("{ap}.attention.wq.weight"), "BF16", &[qd, d])?;
                check_tensor(bundle, &format!("{ap}.attention.wk.weight"), "BF16", &[kd, d])?;
                check_tensor(bundle, &format!("{ap}.attention.wv.weight"), "BF16", &[vd, d])?;
                check_tensor(bundle, &format!("{ap}.attention.wo.weight"), "BF16", &[d, od])?;
                check_tensor(bundle, &format!("{ap}.attention.wo_gate.weight"), "BF16", &[od, d])?;
                check_tensor(bundle, &format!("{ap}.attention.w_decay.weight"), "BF16", &[g.n_v_heads, d])?;
                check_tensor(bundle, &format!("{ap}.attention.w_beta.weight"), "BF16", &[g.n_v_heads * g.num_householder, d])?;
                check_tensor(bundle, &format!("{ap}.attention.q_conv1d.weight"), "BF16", &[qd, g.conv_kernel_size])?;
                check_tensor(bundle, &format!("{ap}.attention.k_conv1d.weight"), "BF16", &[kd, g.conv_kernel_size])?;
                check_tensor(bundle, &format!("{ap}.attention.v_conv1d.weight"), "BF16", &[vd, g.conv_kernel_size])?;
                check_tensor(bundle, &format!("{ap}.attention.decay.A_log"), "BF16", &[g.n_v_heads])?;
                check_tensor(bundle, &format!("{ap}.attention.decay.dt_bias"), "BF16", &[g.n_v_heads])?;
                check_tensor(bundle, &format!("{ap}.attention.o_norm.weight"), "BF16", &[od])?;
            }
            MixerKind::SparseMqa => {
                let qd = cfg.n_heads * cfg.head_dim;
                let kvd = cfg.n_kv_heads * cfg.head_dim;
                check_tensor(bundle, &format!("{ap}.attention.wq.weight"), "BF16", &[qd, d])?;
                check_tensor(bundle, &format!("{ap}.attention.wk.weight"), "BF16", &[kvd, d])?;
                check_tensor(bundle, &format!("{ap}.attention.wv.weight"), "BF16", &[kvd, d])?;
                check_tensor(bundle, &format!("{ap}.attention.wo.weight"), "BF16", &[d, qd])?;
                if spec.has_indexer {
                    let dsa = cfg.dsa.as_ref().unwrap();
                    let ih = dsa.n_heads;
                    let id = dsa.head_dim;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.q_input_norm.weight"), "BF16", &[d])?;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.q_input_norm.bias"), "BF16", &[d])?;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.k_norm.weight"), "BF16", &[id])?;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.k_norm.bias"), "BF16", &[id])?;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.wq_b.weight"), "BF16", &[ih * id, d])?;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.wk.weight"), "BF16", &[id, d])?;
                    check_tensor(bundle, &format!("{ap}.attention.indexer.weights_proj.weight"), "BF16", &[ih, d])?;
                }
            }
        }

        match spec.ffn_kind {
            FfnKind::None => {}
            FfnKind::Dense => {
                let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                check_tensor(bundle, &format!("{fp}.ffn_norm.weight"), "BF16", &[d])?;
                check_tensor(bundle, &format!("{fp}.ffn_connection.reader.read_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.ffn_connection.writer.write_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.ffn.ffn.w1.weight"), "BF16", &[cfg.hidden_dim, d])?;
                check_tensor(bundle, &format!("{fp}.ffn.ffn.w2.weight"), "BF16", &[d, cfg.hidden_dim])?;
            }
            FfnKind::Moe => {
                let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                let m = &cfg.moe;
                let ld = m.expert_latent_dim;
                let eh = m.expert_hidden_dim;
                let sh = eh * m.num_shared_experts;
                check_tensor(bundle, &format!("{fp}.ffn_norm.weight"), "BF16", &[d])?;
                check_tensor(bundle, &format!("{fp}.ffn_connection.reader.read_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.ffn_connection.writer.write_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.shortcut_moe_pre_norm.weight"), "BF16", &[d])?;
                check_tensor(bundle, &format!("{fp}.shortcut_moe_reader.read_logit"), "BF16", &[ns])?;
                check_tensor(bundle, &format!("{fp}.gate.weight"), "BF16", &[m.num_experts, d])?;
                check_tensor(bundle, &format!("{fp}.router_biases"), "F32", &[m.num_experts])?;
                check_tensor(bundle, &format!("{fp}.routed_expert_down_proj.weight"), "BF16", &[ld, d])?;
                check_tensor(bundle, &format!("{fp}.routed_expert_norm.weight"), "BF16", &[ld])?;
                check_tensor(bundle, &format!("{fp}.routed_expert_up_proj.weight"), "BF16", &[d, ld])?;
                check_tensor(bundle, &format!("{fp}.shared_experts.w1.weight"), "BF16", &[sh, d])?;
                check_tensor(bundle, &format!("{fp}.shared_experts.w2.weight"), "BF16", &[d, sh])?;
                // Validate first and last routed expert shapes & MXFP4 U8 layout
                for e in [0, m.num_experts - 1] {
                    check_tensor(bundle, &format!("{fp}.experts.{e}.w1.weight"), "U8", &[eh, ld / 2])?;
                    check_tensor(bundle, &format!("{fp}.experts.{e}.w1.weight_scale"), "U8", &[eh, ld / 32])?;
                    check_tensor(bundle, &format!("{fp}.experts.{e}.w2.weight"), "U8", &[ld, eh / 2])?;
                    check_tensor(bundle, &format!("{fp}.experts.{e}.w2.weight_scale"), "U8", &[ld, eh / 32])?;
                }
            }
        }
    }

    if let Some(vcfg) = Mistral5VisionConfig::from_config_bytes(&cfg_bytes)? {
        if bundle.segment("vision_encoder.patch_conv.weight").is_some() {
            vcfg.validate_bundle(bundle)?;
        }
    }
    Ok(())
}

// ============================================================================
// 2. Weight storage helpers (GPU-resident or RAM-streamed for low VRAM)
// ============================================================================

#[cfg(test)]
#[inline]
fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

const PREFILL_CHUNK: usize = 128;
const VRAM_HEADROOM_BYTES: usize = 896 * 1024 * 1024;
const MAX_STAGE_SLAB_BYTES: usize = 64 * 1024 * 1024;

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

enum Bf16Weight {
    Gpu {
        buf: DeviceBuf,
        rows: usize,
        cols: usize,
    },
    HostPinned {
        pinned: PinnedBuf,
        rows: usize,
        cols: usize,
    },
    HostVec {
        bytes: Vec<u8>,
        rows: usize,
        cols: usize,
    },
}

impl Bf16Weight {
    fn from_bytes(
        eng: &CudaEngine,
        bf16_bytes: Vec<u8>,
        rows: usize,
        cols: usize,
        vram_budget: &mut usize,
        max_stage_bytes: &mut usize,
    ) -> Result<Self> {
        ensure!(
            bf16_bytes.len() == rows * cols * 2,
            "Tamanho inválido para [{rows}, {cols}]: {} != {}",
            bf16_bytes.len(),
            rows * cols * 2
        );
        if *vram_budget >= bf16_bytes.len() {
            match eng.upload_bytes(&bf16_bytes) {
                Ok(buf) => {
                    *vram_budget = vram_budget.saturating_sub(buf.bytes);
                    return Ok(Self::Gpu { buf, rows, cols });
                }
                Err(_) => {
                    // Pressão transitória de VRAM: para de colocar novos pesos densos na GPU.
                    *vram_budget = 0;
                }
            }
        }
        *max_stage_bytes = (*max_stage_bytes).max(bf16_bytes.len());
        match eng.alloc_pinned(bf16_bytes.len()) {
            Ok(mut pinned) => {
                pinned.as_mut_slice()[..bf16_bytes.len()].copy_from_slice(&bf16_bytes);
                Ok(Self::HostPinned {
                    pinned,
                    rows,
                    cols,
                })
            }
            Err(_) => Ok(Self::HostVec {
                bytes: bf16_bytes,
                rows,
                cols,
            }),
        }
    }

    fn load(
        eng: &CudaEngine,
        bundle: &TensxBundle,
        name: &str,
        rows: usize,
        cols: usize,
        verify: bool,
        vram_budget: &mut usize,
        max_stage_bytes: &mut usize,
    ) -> Result<Self> {
        let raw = bundle
            .read_raw_bytes(name, verify)
            .with_context(|| format!("Lendo {name}"))?;
        let bf16_bytes = match raw.dtype.as_str() {
            "BF16" => raw.bytes,
            "F32" => raw
                .bytes
                .chunks_exact(4)
                .flat_map(|c| {
                    f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes()
                })
                .collect(),
            other => bail!("Dtype não suportado em {name}: {other}"),
        };
        Self::from_bytes(eng, bf16_bytes, rows, cols, vram_budget, max_stage_bytes)
            .with_context(|| format!("Carregando {name}"))
    }

    fn matmul_bf16(
        &self,
        eng: &CudaEngine,
        stage_slab: Option<&DeviceBuf>,
        x: CuDevicePtr,
        out: CuDevicePtr,
        t: usize,
    ) -> Result<()> {
        ensure!(t >= 1, "t deve ser >= 1");
        match self {
            Self::Gpu { buf, rows, cols } => {
                eng.bf16_gemm_nt(x, buf.ptr, out, t as i32, *rows as i32, *cols as i32)
            }
            Self::HostPinned {
                pinned,
                rows,
                cols,
            } => {
                let slab = stage_slab
                    .ok_or_else(|| anyhow!("Staging slab ausente para peso BF16 em Pinned RAM"))?;
                let row_bytes = (*cols).max(1) * 2;
                let total_bytes = rows * row_bytes;
                if total_bytes <= slab.bytes {
                    eng.copy_htod_async(slab.ptr, pinned.ptr, total_bytes)?;
                    return eng.bf16_gemm_nt(x, slab.ptr, out, t as i32, *rows as i32, *cols as i32);
                }
                let chunk_rows = (slab.bytes / row_bytes).max(1).min(*rows);
                let mut r0 = 0usize;
                while r0 < *rows {
                    let nr = (r0 + chunk_rows).min(*rows) - r0;
                    let off_b = r0 * row_bytes;
                    let len_b = nr * row_bytes;
                    ensure!(
                        len_b <= slab.bytes,
                        "Bloco BF16 ({len_b}B) excede staging slab ({}B)",
                        slab.bytes
                    );
                    eng.copy_htod_async(slab.ptr, unsafe { pinned.ptr.add(off_b) }, len_b)?;
                    if t == 1 {
                        eng.bf16_gemm_nt(
                            x,
                            slab.ptr,
                            out + (r0 * 2) as u64,
                            1,
                            nr as i32,
                            *cols as i32,
                        )?;
                    } else {
                        for ti in 0..t {
                            eng.bf16_gemm_nt(
                                x + (ti * cols * 2) as u64,
                                slab.ptr,
                                out + ((ti * rows + r0) * 2) as u64,
                                1,
                                nr as i32,
                                *cols as i32,
                            )?;
                        }
                    }
                    r0 += nr;
                }
                Ok(())
            }
            Self::HostVec { bytes, rows, cols } => {
                let slab = stage_slab
                    .ok_or_else(|| anyhow!("Staging slab ausente para peso BF16 em RAM"))?;
                let row_bytes = (*cols).max(1) * 2;
                let total_bytes = rows * row_bytes;
                if total_bytes <= slab.bytes {
                    eng.upload_bytes_range(slab.ptr, bytes)?;
                    eng.bf16_gemm_nt(x, slab.ptr, out, t as i32, *rows as i32, *cols as i32)?;
                    eng.sync()?;
                    return Ok(());
                }
                let chunk_rows = (slab.bytes / row_bytes).max(1).min(*rows);
                let mut r0 = 0usize;
                while r0 < *rows {
                    let nr = (r0 + chunk_rows).min(*rows) - r0;
                    let off_b = r0 * row_bytes;
                    let len_b = nr * row_bytes;
                    ensure!(
                        len_b <= slab.bytes,
                        "Bloco BF16 ({len_b}B) excede staging slab ({}B)",
                        slab.bytes
                    );
                    eng.upload_bytes_range(slab.ptr, &bytes[off_b..off_b + len_b])?;
                    if t == 1 {
                        eng.bf16_gemm_nt(
                            x,
                            slab.ptr,
                            out + (r0 * 2) as u64,
                            1,
                            nr as i32,
                            *cols as i32,
                        )?;
                    } else {
                        for ti in 0..t {
                            eng.bf16_gemm_nt(
                                x + (ti * cols * 2) as u64,
                                slab.ptr,
                                out + ((ti * rows + r0) * 2) as u64,
                                1,
                                nr as i32,
                                *cols as i32,
                            )?;
                        }
                    }
                    eng.sync()?;
                    r0 += nr;
                }
                Ok(())
            }
        }
    }

    #[cfg(test)]
    fn matvec_bf16(
        &self,
        eng: &CudaEngine,
        _k: &Mistral5CudaKernels,
        stage_slab: Option<&DeviceBuf>,
        x: CuDevicePtr,
        out: CuDevicePtr,
    ) -> Result<()> {
        self.matmul_bf16(eng, stage_slab, x, out, 1)
    }

    fn matvec_f32(
        &self,
        eng: &CudaEngine,
        k: &Mistral5CudaKernels,
        stage_slab: Option<&DeviceBuf>,
        x: CuDevicePtr,
        out: CuDevicePtr,
    ) -> Result<()> {
        match self {
            Self::Gpu { buf, rows, cols } => {
                k.bf16_matvec_f32(eng, buf.ptr, x, out, *rows as i32, *cols as i32)
            }
            Self::HostPinned {
                pinned,
                rows,
                cols,
            } => {
                let slab = stage_slab
                    .ok_or_else(|| anyhow!("Staging slab ausente para peso BF16 em Pinned RAM"))?;
                let row_bytes = (*cols).max(1) * 2;
                let total_bytes = rows * row_bytes;
                if total_bytes <= slab.bytes {
                    eng.copy_htod_async(slab.ptr, pinned.ptr, total_bytes)?;
                    return k.bf16_matvec_f32(eng, slab.ptr, x, out, *rows as i32, *cols as i32);
                }
                let half_bytes = (slab.bytes / 2) & !255;
                if half_bytes >= row_bytes {
                    // Ping-pong double-buffering sobre as duas metades disjuntas de stage_slab com dma_stream
                    let chunk_rows = (half_bytes / row_bytes).max(1).min(*rows);
                    let half_ptrs = [slab.ptr, slab.ptr + half_bytes as u64];
                    let num_chunks = (*rows + chunk_rows - 1) / chunk_rows;
                    let chunk_info = |ci: usize| {
                        let r0 = ci * chunk_rows;
                        let nr = (r0 + chunk_rows).min(*rows) - r0;
                        (r0, nr, r0 * row_bytes, nr * row_bytes)
                    };
                    eng.dma_wait_compute()?;
                    let (_, _, off0, len0) = chunk_info(0);
                    eng.copy_htod_on_dma(half_ptrs[0], unsafe { pinned.ptr.add(off0) }, len0, 250)?;
                    for ci in 0..num_chunks {
                        let (r0, nr, _, _) = chunk_info(ci);
                        let cur_half = ci & 1;
                        eng.compute_wait_dma(250 + cur_half)?;
                        if ci >= 1 {
                            eng.dma_wait_compute()?;
                        }
                        if ci + 1 < num_chunks {
                            let next_half = (ci + 1) & 1;
                            let (_, _, noff, nlen) = chunk_info(ci + 1);
                            eng.copy_htod_on_dma(
                                half_ptrs[next_half],
                                unsafe { pinned.ptr.add(noff) },
                                nlen,
                                250 + next_half,
                            )?;
                        }
                        k.bf16_matvec_f32(
                            eng,
                            half_ptrs[cur_half],
                            x,
                            out + (r0 * 4) as u64,
                            nr as i32,
                            *cols as i32,
                        )?;
                    }
                    return Ok(());
                }
                let chunk_rows = (slab.bytes / row_bytes).max(1).min(*rows);
                let mut r0 = 0usize;
                while r0 < *rows {
                    let nr = (r0 + chunk_rows).min(*rows) - r0;
                    let off_b = r0 * row_bytes;
                    let len_b = nr * row_bytes;
                    ensure!(
                        len_b <= slab.bytes,
                        "Bloco BF16 ({len_b}B) excede staging slab ({}B)",
                        slab.bytes
                    );
                    eng.copy_htod_async(slab.ptr, unsafe { pinned.ptr.add(off_b) }, len_b)?;
                    k.bf16_matvec_f32(
                        eng,
                        slab.ptr,
                        x,
                        out + (r0 * 4) as u64,
                        nr as i32,
                        *cols as i32,
                    )?;
                    r0 += nr;
                }
                Ok(())
            }
            Self::HostVec { bytes, rows, cols } => {
                let slab = stage_slab
                    .ok_or_else(|| anyhow!("Staging slab ausente para peso BF16 em RAM"))?;
                let row_bytes = (*cols).max(1) * 2;
                let chunk_rows = (slab.bytes / row_bytes).max(1).min(*rows);
                let mut r0 = 0usize;
                while r0 < *rows {
                    let nr = (r0 + chunk_rows).min(*rows) - r0;
                    let off_b = r0 * row_bytes;
                    let len_b = nr * row_bytes;
                    ensure!(
                        len_b <= slab.bytes,
                        "Bloco BF16 ({len_b}B) excede staging slab ({}B)",
                        slab.bytes
                    );
                    eng.upload_bytes_range(slab.ptr, &bytes[off_b..off_b + len_b])?;
                    k.bf16_matvec_f32(
                        eng,
                        slab.ptr,
                        x,
                        out + (r0 * 4) as u64,
                        nr as i32,
                        *cols as i32,
                    )?;
                    eng.sync()?;
                    r0 += nr;
                }
                Ok(())
            }
        }
    }
}

#[derive(Copy, Clone)]
struct ExpertSlotPtrs {
    w1_w: CuDevicePtr,
    w1_s: CuDevicePtr,
    w2_w: CuDevicePtr,
    w2_s: CuDevicePtr,
}

struct Mistral5ExpertCache {
    arena: DeviceBuf,
    off_w1_w: usize,
    off_w1_s: usize,
    off_w2_w: usize,
    off_w2_s: usize,
    w1_w_bytes: usize,
    w1_s_bytes: usize,
    w2_w_bytes: usize,
    w2_s_bytes: usize,
    slot_bytes: usize,
    slots: usize,
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    last_used: Vec<u64>,
    staging: Vec<PinnedBuf>,
    staging_inflight: Vec<Option<usize>>,
    dma_ev_cursor: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl Mistral5ExpertCache {
    fn layout(eh: usize, ld: usize) -> (usize, usize, usize, usize, usize, usize, usize, usize, usize) {
        let w1_w_bytes = eh * (ld / 2);
        let w1_s_bytes = eh * (ld / 32);
        let w2_w_bytes = ld * (eh / 2);
        let w2_s_bytes = ld * (eh / 32);
        let mut cursor = 0usize;
        let off_w1_w = cursor;
        cursor += align256(w1_w_bytes);
        let off_w1_s = cursor;
        cursor += align256(w1_s_bytes);
        let off_w2_w = cursor;
        cursor += align256(w2_w_bytes);
        let off_w2_s = cursor;
        cursor += align256(w2_s_bytes);
        (
            off_w1_w, off_w1_s, off_w2_w, off_w2_s,
            w1_w_bytes, w1_s_bytes, w2_w_bytes, w2_s_bytes,
            cursor,
        )
    }

    fn slot_bytes_for(eh: usize, ld: usize) -> usize {
        Self::layout(eh, ld).8
    }

    fn new(eng: &CudaEngine, eh: usize, ld: usize, slots: usize) -> Result<Self> {
        let slots = slots.max(1);
        let (
            off_w1_w,
            off_w1_s,
            off_w2_w,
            off_w2_s,
            w1_w_bytes,
            w1_s_bytes,
            w2_w_bytes,
            w2_s_bytes,
            slot_bytes,
        ) = Self::layout(eh, ld);
        let total = slot_bytes
            .checked_mul(slots)
            .ok_or_else(|| anyhow!("Overflow no tamanho do cache LRU de especialistas Mistral 5"))?;
        let arena = eng.alloc(total)?;
        let n_stage = 16usize.min(slots).max(1);
        let mut staging = Vec::with_capacity(n_stage);
        for i in 0..n_stage {
            match eng.alloc_pinned(slot_bytes) {
                Ok(buf) => staging.push(buf),
                Err(err) if i > 0 => {
                    eprintln!("[tensx-mistral5] Aviso ao alocar staging pinned #{i}: {err}; usando {i} slots");
                    break;
                }
                Err(err) => return Err(err),
            }
        }
        let n_stage_actual = staging.len();
        Ok(Self {
            arena,
            off_w1_w,
            off_w1_s,
            off_w2_w,
            off_w2_s,
            w1_w_bytes,
            w1_s_bytes,
            w2_w_bytes,
            w2_s_bytes,
            slot_bytes,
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

    fn slot_ptrs(&self, slot: usize) -> ExpertSlotPtrs {
        let base = self.arena.ptr + (slot * self.slot_bytes) as u64;
        ExpertSlotPtrs {
            w1_w: base + self.off_w1_w as u64,
            w1_s: base + self.off_w1_s as u64,
            w2_w: base + self.off_w2_w as u64,
            w2_s: base + self.off_w2_s as u64,
        }
    }

    /// Executa especialistas agrupados por `expert_id`:
    /// Fase 1 roda imediatamente todos os hits da VRAM.
    /// Fase 2 processa misses em ondas com `pread` paralelo direto para `PinnedBuf` staging
    /// + `dma_stream` dedicado (zero alocação de heap extra, zero `eng.sync()` por especialista).
    fn execute_grouped_moe<F>(
        &mut self,
        eng: &CudaEngine,
        bundle: &TensxBundle,
        sublayer_idx: usize,
        expert_groups: &[(usize, Vec<(usize, f32)>)],
        mut run_expert: F,
    ) -> Result<()>
    where
        F: FnMut(ExpertSlotPtrs, &[(usize, f32)]) -> Result<()>,
    {
        if expert_groups.is_empty() {
            return Ok(());
        }
        // Fase 1: hits na VRAM
        let mut misses: Vec<(usize, &[(usize, f32)])> = Vec::new();
        for (eid, tokens) in expert_groups {
            if let Some(&slot) = self.map.get(&(sublayer_idx, *eid)) {
                self.clock = self.clock.wrapping_add(1);
                self.last_used[slot] = self.clock;
                self.hits += 1;
                run_expert(self.slot_ptrs(slot), tokens)?;
            } else {
                misses.push((*eid, tokens.as_slice()));
            }
        }
        if misses.is_empty() {
            return Ok(());
        }

        // Fase 2: misses em ondas via pread paralelo direto para staging pinned + dma_stream
        let wave_cap = self.staging.len().min(self.slots).max(1);
        for wave in misses.chunks(wave_cap) {
            let w = wave.len();
            for k in 0..w {
                if let Some(ev) = self.staging_inflight[k].take() {
                    eng.wait_dma_event_host(ev)?;
                }
            }

            let slot_bytes = self.slot_bytes;
            let off_w1_s = self.off_w1_s;
            let off_w2_w = self.off_w2_w;
            let off_w2_s = self.off_w2_s;
            let w1_w_bytes = self.w1_w_bytes;
            let w1_s_bytes = self.w1_s_bytes;
            let w2_w_bytes = self.w2_w_bytes;
            let w2_s_bytes = self.w2_s_bytes;
            let mut tasks: Vec<(String, &mut [u8], usize)> = Vec::with_capacity(w * 4);
            for (k, pb) in self.staging[..w].iter_mut().enumerate() {
                let eid = wave[k].0;
                let fp = format!("layers.{sublayer_idx}.experts.{eid}");
                let full = &mut pb.as_mut_slice()[..slot_bytes];
                let (s_w1w, rest) = full.split_at_mut(off_w1_s);
                let (s_w1s, rest) = rest.split_at_mut(off_w2_w - off_w1_s);
                let (s_w2w, s_w2s) = rest.split_at_mut(off_w2_s - off_w2_w);
                tasks.push((format!("{fp}.w1.weight"), &mut s_w1w[..w1_w_bytes], w1_w_bytes));
                tasks.push((format!("{fp}.w1.weight_scale"), &mut s_w1s[..w1_s_bytes], w1_s_bytes));
                tasks.push((format!("{fp}.w2.weight"), &mut s_w2w[..w2_w_bytes], w2_w_bytes));
                tasks.push((format!("{fp}.w2.weight_scale"), &mut s_w2s[..w2_s_bytes], w2_s_bytes));
            }
            tasks
                .into_par_iter()
                .try_for_each(|(name, dst, expected)| -> Result<()> {
                    let n = bundle.read_tensor_into(&name, dst)?;
                    ensure!(
                        n == expected,
                        "Tamanho inesperado em {name}: {n} != {expected}"
                    );
                    Ok(())
                })?;

            eng.dma_wait_compute()?;

            let mut used_in_wave = vec![false; self.slots];
            let mut scheduled: Vec<(ExpertSlotPtrs, &[(usize, f32)], usize)> = Vec::with_capacity(w);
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
                self.owner[victim] = Some((sublayer_idx, eid));
                self.last_used[victim] = self.clock;
                self.map.insert((sublayer_idx, eid), victim);
                scheduled.push((self.slot_ptrs(victim), tokens, ev_idx));
            }

            for (ptrs, tokens, ev_idx) in scheduled {
                eng.compute_wait_dma(ev_idx)?;
                run_expert(ptrs, tokens)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 3. Layer structs
// ============================================================================

struct WideConnGpu {
    read_logit: DeviceBuf,
    write_logit: DeviceBuf,
    retention_logit: DeviceBuf,
}

enum MixerWeights {
    Gdp {
        wq: Bf16Weight,
        wk: Bf16Weight,
        wv: Bf16Weight,
        wo: Bf16Weight,
        wo_gate: Bf16Weight,
        w_decay: Bf16Weight,
        w_beta: Bf16Weight,
        q_conv: DeviceBuf,
        k_conv: DeviceBuf,
        v_conv: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        o_norm: DeviceBuf,
    },
    SparseMqa {
        wq: Bf16Weight,
        wk: Bf16Weight,
        wv: Bf16Weight,
        wo: Bf16Weight,
        indexer: Option<IndexerWeights>,
    },
}

struct IndexerWeights {
    q_input_norm_w: DeviceBuf,
    q_input_norm_b: DeviceBuf,
    k_norm_w: DeviceBuf,
    k_norm_b: DeviceBuf,
    wq_b: Bf16Weight,
    wk: Bf16Weight,
    weights_proj: Bf16Weight,
}

enum FfnWeights {
    None,
    Dense {
        ffn_norm: DeviceBuf,
        conn: WideConnGpu,
        w1: Bf16Weight,
        w2: Bf16Weight,
    },
    Moe {
        ffn_norm: DeviceBuf,
        conn: WideConnGpu,
        shortcut_norm: DeviceBuf,
        shortcut_read_logit: DeviceBuf,
        gate: Bf16Weight,
        router_biases: Vec<f32>,
        down_proj: Bf16Weight,
        latent_norm: DeviceBuf,
        up_proj: Bf16Weight,
        shared_w1: Bf16Weight,
        shared_w2: Bf16Weight,
    },
}

struct Mistral5Block {
    spec: Mistral5LayerSpec,
    attn_norm: DeviceBuf,
    attn_conn: WideConnGpu,
    mixer: MixerWeights,
    ffn: FfnWeights,
}

enum MixerState {
    Gdp {
        conv_q: DeviceBuf,
        conv_k: DeviceBuf,
        conv_v: DeviceBuf,
        ssm: DeviceBuf,
    },
    SparseMqa {
        k_cache: DeviceBuf,
        v_cache: DeviceBuf,
        idx_k_cache: Option<DeviceBuf>,
    },
}

struct Mistral5IndexerScratch {
    q_in: DeviceBuf,
    q_idx: DeviceBuf,
    k_raw: DeviceBuf,
    k_idx: DeviceBuf,
    w_idx: DeviceBuf,
    scores: DeviceBuf,
    topk: DeviceBuf,
}

struct Mistral5Scratch {
    emb_gpu: DeviceBuf,
    streams: DeviceBuf,
    attn_in: DeviceBuf,
    shortcut: DeviceBuf,
    attn_out: DeviceBuf,
    ffn_in: DeviceBuf,
    ffn_out: DeviceBuf,
    routed_out: DeviceBuf,
    final_h: DeviceBuf,
    // GDP scratch
    gdp_q_raw: DeviceBuf,
    gdp_q_c: DeviceBuf,
    gdp_k_raw: DeviceBuf,
    gdp_k_c: DeviceBuf,
    gdp_v_raw: DeviceBuf,
    gdp_v_c: DeviceBuf,
    gdp_gate: DeviceBuf,
    gdp_y: DeviceBuf,
    gdp_yn: DeviceBuf,
    gdp_decay: DeviceBuf,
    gdp_beta: DeviceBuf,
    // SparseMqa scratch
    mqa_q: DeviceBuf,
    mqa_k: DeviceBuf,
    mqa_v: DeviceBuf,
    mqa_ao: DeviceBuf,
    indexer: Option<Mistral5IndexerScratch>,
    // Dense FFN scratch
    dense_h1: DeviceBuf,
    // MoE scratch
    moe_r_logits: DeviceBuf,
    moe_latent: DeviceBuf,
    moe_routed_latent: DeviceBuf,
    moe_eh: DeviceBuf,
    moe_eo: DeviceBuf,
    moe_routed_norm: DeviceBuf,
    moe_sh: DeviceBuf,
    // Logits
    logits_gpu: DeviceBuf,
}

impl Mistral5Scratch {
    fn new(eng: &CudaEngine, cfg: &Mistral5Params, eff_max_seq: usize) -> Result<Self> {
        let d = cfg.dim;
        let ns = cfg.residual.wide_residual.num_residuals;
        let g = &cfg.gdp;
        let qd_gdp = g.n_qk_heads * g.qk_head_dim;
        let kd_gdp = g.n_qk_heads * g.num_householder * g.qk_head_dim;
        let vd_gdp = g.n_v_heads * g.num_householder * g.v_head_dim;
        let od_gdp = g.n_v_heads * g.v_head_dim;
        let qd_mqa = cfg.n_heads * cfg.head_dim;
        let kvd_mqa = cfg.n_kv_heads * cfg.head_dim;
        let m = &cfg.moe;
        let ld = m.expert_latent_dim;
        let eh = m.expert_hidden_dim;
        let sh = eh * m.num_shared_experts;

        let c = PREFILL_CHUNK;
        let indexer = if let Some(dsa) = cfg.dsa.as_ref() {
            Some(Mistral5IndexerScratch {
                q_in: eng.alloc(c * d * 2)?,
                q_idx: eng.alloc(c * dsa.n_heads * dsa.head_dim * 2)?,
                k_raw: eng.alloc(c * dsa.head_dim * 2)?,
                k_idx: eng.alloc(c * dsa.head_dim * 2)?,
                w_idx: eng.alloc(c * dsa.n_heads * 2)?,
                scores: eng.alloc(eff_max_seq.max(1) * 4)?,
                topk: eng.alloc(dsa.topk.max(1) * 4)?,
            })
        } else {
            None
        };

        Ok(Self {
            emb_gpu: eng.alloc(c * d * 2)?,
            streams: eng.alloc(c * ns * d * 4)?,
            attn_in: eng.alloc(c * d * 2)?,
            shortcut: eng.alloc(c * d * 2)?,
            attn_out: eng.alloc(c * d * 2)?,
            ffn_in: eng.alloc(c * d * 2)?,
            ffn_out: eng.alloc(c * d * 2)?,
            routed_out: eng.alloc(c * d * 2)?,
            final_h: eng.alloc(d * 2)?,
            gdp_q_raw: eng.alloc(c * qd_gdp * 2)?,
            gdp_q_c: eng.alloc(c * qd_gdp * 2)?,
            gdp_k_raw: eng.alloc(c * kd_gdp * 2)?,
            gdp_k_c: eng.alloc(c * kd_gdp * 2)?,
            gdp_v_raw: eng.alloc(c * vd_gdp * 2)?,
            gdp_v_c: eng.alloc(c * vd_gdp * 2)?,
            gdp_gate: eng.alloc(c * od_gdp * 2)?,
            gdp_y: eng.alloc(c * od_gdp * 2)?,
            gdp_yn: eng.alloc(c * od_gdp * 2)?,
            gdp_decay: eng.alloc(c * g.n_v_heads * 2)?,
            gdp_beta: eng.alloc(c * g.n_v_heads * g.num_householder * 2)?,
            mqa_q: eng.alloc(c * qd_mqa * 2)?,
            mqa_k: eng.alloc(c * kvd_mqa * 2)?,
            mqa_v: eng.alloc(c * kvd_mqa * 2)?,
            mqa_ao: eng.alloc(c * qd_mqa * 2)?,
            indexer,
            dense_h1: eng.alloc(c * cfg.hidden_dim * 2)?,
            moe_r_logits: eng.alloc(c * m.num_experts * 4)?,
            moe_latent: eng.alloc(c * ld * 2)?,
            moe_routed_latent: eng.alloc(c * ld * 2)?,
            moe_eh: eng.alloc(eh * 2)?,
            moe_eo: eng.alloc(ld * 2)?,
            moe_routed_norm: eng.alloc(c * ld * 2)?,
            moe_sh: eng.alloc(c * sh * 2)?,
            logits_gpu: eng.alloc(cfg.vocab_size * 4)?,
        })
    }
}

struct Mistral5KvState {
    seq_len: usize,
    blocks: Vec<MixerState>,
    scratch: Mistral5Scratch,
}

// ============================================================================
// 4. Main Executor: Mistral5TensxModel
// ============================================================================

pub struct Mistral5TensxModel {
    pub cfg: Mistral5Params,
    pub specs: Vec<Mistral5LayerSpec>,
    pub eng: Arc<CudaEngine>,
    pub kernels: Mistral5CudaKernels,
    pub tokenizer: Tokenizer,
    pub weight_vram_bytes: usize,
    pub max_seq: usize,
    bundle: Arc<TensxBundle>,
    embed_host: Vec<u16>,
    final_norm: DeviceBuf,
    final_read_logit: DeviceBuf,
    lm_head: Bf16Weight,
    stage_slab: Option<DeviceBuf>,
    blocks: Vec<Mistral5Block>,
    expert_cache: Mutex<Option<Mistral5ExpertCache>>,
    state: Mutex<Mistral5KvState>,
    vision_cfg: Option<Mistral5VisionConfig>,
    vision_enc: Mutex<Option<Mistral5VisionEncoder>>,
}

unsafe impl Send for Mistral5TensxModel {}
unsafe impl Sync for Mistral5TensxModel {}

fn upload_bf16_vec(eng: &CudaEngine, bundle: &TensxBundle, name: &str, verify: bool) -> Result<DeviceBuf> {
    let raw = bundle.read_raw_bytes(name, verify)?;
    match raw.dtype.as_str() {
        "BF16" => eng.upload_bytes(&raw.bytes),
        "F32" => {
            let b: Vec<u8> = raw
                .bytes
                .chunks_exact(4)
                .flat_map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes())
                .collect();
            eng.upload_bytes(&b)
        }
        other => bail!("Dtype inválido em {name}: {other}"),
    }
}

fn upload_bf16_vec_budgeted(
    eng: &CudaEngine,
    bundle: &TensxBundle,
    name: &str,
    verify: bool,
    vram_budget: &mut usize,
) -> Result<DeviceBuf> {
    let buf = upload_bf16_vec(eng, bundle, name, verify)?;
    *vram_budget = vram_budget.saturating_sub(buf.bytes);
    Ok(buf)
}

fn read_f32_vec(bundle: &TensxBundle, name: &str, verify: bool) -> Result<Vec<f32>> {
    let raw = bundle.read_raw_bytes(name, verify)?;
    ensure!(raw.dtype == "F32", "{name} exige F32, obtido {}", raw.dtype);
    Ok(raw
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl Mistral5TensxModel {
    pub fn load<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        expert_cache_slots: usize,
        verify_sha256: bool,
    ) -> Result<Self> {
        let bundle = Arc::new(TensxBundle::open(bundle_path)?);
        let cfg_bytes = bundle.read_config_resource()?;
        let cfg = Mistral5Params::from_bytes(&cfg_bytes)?;
        let specs = cfg.validate()?;
        validate_package(&bundle)?;
        let tokenizer = load_bundle_tokenizer(&bundle)?;

        let eng = CudaEngine::new(0)?;
        eng.bind_current_thread()?;
        let kernels = Mistral5CudaKernels::load(&eng)?;

        let (free_initial, _total_vram) = eng.mem_info().unwrap_or((0, 0));
        let d = cfg.dim;
        let eff_max_seq = max_seq.max(1).min(cfg.max_context());

        let embed_raw = bundle.read_raw_bytes("tok_embeddings.weight", verify_sha256)?;
        ensure!(embed_raw.dtype == "BF16", "tok_embeddings.weight exige BF16");
        let embed_host: Vec<u16> = embed_raw
            .bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        // Aloca TODO estado fixo (normas finais, scratch buffers, KV/SSM caches) antes de medir VRAM livre.
        let final_norm = upload_bf16_vec(&eng, &bundle, "norm.weight", verify_sha256)?;
        let final_read_logit =
            upload_bf16_vec(&eng, &bundle, "wide_residual_readout.read_logit", verify_sha256)?;
        let scratch = Mistral5Scratch::new(&eng, &cfg, eff_max_seq)?;

        let mut state_blocks = Vec::with_capacity(specs.len());
        for spec in &specs {
            match spec.mixer_kind {
                MixerKind::LinearGdp => {
                    let g = &cfg.gdp;
                    let qd = g.n_qk_heads * g.qk_head_dim;
                    let kd = g.n_qk_heads * g.num_householder * g.qk_head_dim;
                    let vd = g.n_v_heads * g.num_householder * g.v_head_dim;
                    let st_len = g.conv_kernel_size - 1;
                    let conv_q = eng.alloc(qd * st_len * 2)?;
                    let conv_k = eng.alloc(kd * st_len * 2)?;
                    let conv_v = eng.alloc(vd * st_len * 2)?;
                    let ssm = eng.alloc(g.n_v_heads * g.qk_head_dim * g.v_head_dim * 4)?;
                    eng.zero_buf(&conv_q)?;
                    eng.zero_buf(&conv_k)?;
                    eng.zero_buf(&conv_v)?;
                    eng.zero_buf(&ssm)?;
                    state_blocks.push(MixerState::Gdp { conv_q, conv_k, conv_v, ssm });
                }
                MixerKind::SparseMqa => {
                    let kvd = cfg.n_kv_heads * cfg.head_dim;
                    let k_cache = eng.alloc(eff_max_seq * kvd * 2)?;
                    let v_cache = eng.alloc(eff_max_seq * kvd * 2)?;
                    eng.zero_buf(&k_cache)?;
                    eng.zero_buf(&v_cache)?;
                    let idx_k_cache = if spec.has_indexer {
                        let dsa = cfg.dsa.as_ref().unwrap();
                        let ikc = eng.alloc(eff_max_seq * dsa.head_dim * 2)?;
                        eng.zero_buf(&ikc)?;
                        Some(ikc)
                    } else {
                        None
                    };
                    state_blocks.push(MixerState::SparseMqa {
                        k_cache,
                        v_cache,
                        idx_k_cache,
                    });
                }
            }
        }
        eng.sync()?;

        let (free_after_fixed, _) = eng.mem_info().unwrap_or((0, 0));
        let n_moe_layers = specs.iter().filter(|s| s.ffn_kind == FfnKind::Moe).count();
        let total_experts = n_moe_layers.saturating_mul(cfg.moe.num_experts);
        let expert_slot_bytes = Mistral5ExpertCache::slot_bytes_for(
            cfg.moe.expert_hidden_dim,
            cfg.moe.expert_latent_dim,
        );
        let requested_slots = if total_experts == 0 {
            0
        } else if expert_cache_slots > 0 {
            expert_cache_slots.min(total_experts)
        } else {
            256usize.min(total_experts)
        };
        let avail_pool = free_after_fixed
            .saturating_sub(VRAM_HEADROOM_BYTES.saturating_add(MAX_STAGE_SLAB_BYTES));
        let min_slots = if requested_slots == 0 {
            0
        } else {
            (cfg.moe.num_experts_per_tok * 16)
                .max(128)
                .min(requested_slots)
        };
        let min_expert_reserve = min_slots
            .saturating_mul(expert_slot_bytes)
            .min(avail_pool / 3);
        let mut vram_budget = avail_pool.saturating_sub(min_expert_reserve);
        let mut max_stage_bytes = 0usize;

        // Carrega camadas primeiro para priorizar pesos centrais na GPU antes de lm_head.
        let mut blocks = Vec::with_capacity(specs.len());
        for spec in &specs {
            let ap = format!("layers.{}", spec.attn_sublayer_idx);
            let attn_norm = upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention_norm.weight"), verify_sha256, &mut vram_budget)?;
            let attn_conn = WideConnGpu {
                read_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention_connection.reader.read_logit"), verify_sha256, &mut vram_budget)?,
                write_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention_connection.writer.write_logit"), verify_sha256, &mut vram_budget)?,
                retention_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention_connection.writer.discount.retention_logit"), verify_sha256, &mut vram_budget)?,
            };

            let mixer = match spec.mixer_kind {
                MixerKind::LinearGdp => {
                    let g = &cfg.gdp;
                    let qd = g.n_qk_heads * g.qk_head_dim;
                    let kd = g.n_qk_heads * g.num_householder * g.qk_head_dim;
                    let vd = g.n_v_heads * g.num_householder * g.v_head_dim;
                    let od = g.n_v_heads * g.v_head_dim;
                    MixerWeights::Gdp {
                        wq: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wq.weight"), qd, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wk: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wk.weight"), kd, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wv: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wv.weight"), vd, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wo: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wo.weight"), d, od, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wo_gate: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wo_gate.weight"), od, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        w_decay: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.w_decay.weight"), g.n_v_heads, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        w_beta: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.w_beta.weight"), g.n_v_heads * g.num_householder, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        q_conv: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.q_conv1d.weight"), verify_sha256, &mut vram_budget)?,
                        k_conv: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.k_conv1d.weight"), verify_sha256, &mut vram_budget)?,
                        v_conv: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.v_conv1d.weight"), verify_sha256, &mut vram_budget)?,
                        a_log: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.decay.A_log"), verify_sha256, &mut vram_budget)?,
                        dt_bias: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.decay.dt_bias"), verify_sha256, &mut vram_budget)?,
                        o_norm: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.o_norm.weight"), verify_sha256, &mut vram_budget)?,
                    }
                }
                MixerKind::SparseMqa => {
                    let qd = cfg.n_heads * cfg.head_dim;
                    let kvd = cfg.n_kv_heads * cfg.head_dim;
                    let indexer = if spec.has_indexer {
                        let dsa = cfg.dsa.as_ref().unwrap();
                        Some(IndexerWeights {
                            q_input_norm_w: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.indexer.q_input_norm.weight"), verify_sha256, &mut vram_budget)?,
                            q_input_norm_b: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.indexer.q_input_norm.bias"), verify_sha256, &mut vram_budget)?,
                            k_norm_w: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.indexer.k_norm.weight"), verify_sha256, &mut vram_budget)?,
                            k_norm_b: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{ap}.attention.indexer.k_norm.bias"), verify_sha256, &mut vram_budget)?,
                            wq_b: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.indexer.wq_b.weight"), dsa.n_heads * dsa.head_dim, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                            wk: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.indexer.wk.weight"), dsa.head_dim, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                            weights_proj: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.indexer.weights_proj.weight"), dsa.n_heads, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        })
                    } else {
                        None
                    };

                    MixerWeights::SparseMqa {
                        wq: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wq.weight"), qd, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wk: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wk.weight"), kvd, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wv: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wv.weight"), kvd, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        wo: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wo.weight"), d, qd, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        indexer,
                    }
                }
            };

            let ffn = match spec.ffn_kind {
                FfnKind::None => FfnWeights::None,
                FfnKind::Dense => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    FfnWeights::Dense {
                        ffn_norm: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_norm.weight"), verify_sha256, &mut vram_budget)?,
                        conn: WideConnGpu {
                            read_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_connection.reader.read_logit"), verify_sha256, &mut vram_budget)?,
                            write_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_connection.writer.write_logit"), verify_sha256, &mut vram_budget)?,
                            retention_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), verify_sha256, &mut vram_budget)?,
                        },
                        w1: Bf16Weight::load(&eng, &bundle, &format!("{fp}.ffn.ffn.w1.weight"), cfg.hidden_dim, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        w2: Bf16Weight::load(&eng, &bundle, &format!("{fp}.ffn.ffn.w2.weight"), d, cfg.hidden_dim, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                    }
                }
                FfnKind::Moe => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    let m = &cfg.moe;
                    let ld = m.expert_latent_dim;
                    let sh = m.expert_hidden_dim * m.num_shared_experts;
                    FfnWeights::Moe {
                        ffn_norm: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_norm.weight"), verify_sha256, &mut vram_budget)?,
                        conn: WideConnGpu {
                            read_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_connection.reader.read_logit"), verify_sha256, &mut vram_budget)?,
                            write_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_connection.writer.write_logit"), verify_sha256, &mut vram_budget)?,
                            retention_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), verify_sha256, &mut vram_budget)?,
                        },
                        shortcut_norm: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.shortcut_moe_pre_norm.weight"), verify_sha256, &mut vram_budget)?,
                        shortcut_read_logit: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.shortcut_moe_reader.read_logit"), verify_sha256, &mut vram_budget)?,
                        gate: Bf16Weight::load(&eng, &bundle, &format!("{fp}.gate.weight"), m.num_experts, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        router_biases: read_f32_vec(&bundle, &format!("{fp}.router_biases"), verify_sha256)?,
                        down_proj: Bf16Weight::load(&eng, &bundle, &format!("{fp}.routed_expert_down_proj.weight"), ld, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        latent_norm: upload_bf16_vec_budgeted(&eng, &bundle, &format!("{fp}.routed_expert_norm.weight"), verify_sha256, &mut vram_budget)?,
                        up_proj: Bf16Weight::load(&eng, &bundle, &format!("{fp}.routed_expert_up_proj.weight"), d, ld, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        shared_w1: Bf16Weight::load(&eng, &bundle, &format!("{fp}.shared_experts.w1.weight"), sh, d, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                        shared_w2: Bf16Weight::load(&eng, &bundle, &format!("{fp}.shared_experts.w2.weight"), d, sh, verify_sha256, &mut vram_budget, &mut max_stage_bytes)?,
                    }
                }
            };

            blocks.push(Mistral5Block {
                spec: *spec,
                attn_norm,
                attn_conn,
                mixer,
                ffn,
            });
        }

        // lm_head (grande: ~1.5 GiB no Nano) fica por último para não deslocar camadas.
        eng.sync()?;
        let (free_before_head, _) = eng.mem_info().unwrap_or((0, 0));
        let live_head_budget = free_before_head.saturating_sub(
            VRAM_HEADROOM_BYTES
                .saturating_add(MAX_STAGE_SLAB_BYTES)
                .saturating_add(min_expert_reserve),
        );
        vram_budget = vram_budget.min(live_head_budget);
        let lm_head = Bf16Weight::load(
            &eng,
            &bundle,
            "output.weight",
            cfg.vocab_size,
            d,
            verify_sha256,
            &mut vram_budget,
            &mut max_stage_bytes,
        )?;

        let stage_slab = if max_stage_bytes > 0 {
            let min_row_bytes = (d
                .max(cfg.hidden_dim)
                .max(cfg.n_heads * cfg.head_dim)
                .max(cfg.gdp.n_v_heads * cfg.gdp.v_head_dim)
                * 2)
            .max(16);
            let slab_bytes = max_stage_bytes
                .min(MAX_STAGE_SLAB_BYTES)
                .max(min_row_bytes);
            Some(
                eng.alloc(slab_bytes)
                    .with_context(|| format!("Falha ao alocar stage_slab ({slab_bytes}B)"))?,
            )
        } else {
            None
        };

        eng.sync()?;
        let (free_before_experts, _) = eng.mem_info().unwrap_or((0, 0));
        let mut actual_slots = plan_expert_cache_slots(
            expert_cache_slots,
            total_experts,
            expert_slot_bytes,
            free_before_experts,
            VRAM_HEADROOM_BYTES,
        );
        let expert_cache = if actual_slots > 0 {
            loop {
                match Mistral5ExpertCache::new(
                    &eng,
                    cfg.moe.expert_hidden_dim,
                    cfg.moe.expert_latent_dim,
                    actual_slots,
                ) {
                    Ok(cache) => break Some(cache),
                    Err(err) if actual_slots > 1 => {
                        let next = (actual_slots / 2).max(1);
                        eprintln!(
                            "[tensx-mistral5] Aviso ao alocar expert_cache ({actual_slots} slots): {err}; reduzindo para {next}"
                        );
                        actual_slots = next;
                    }
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!("Falha ao alocar Mistral5ExpertCache ({actual_slots} slots)")
                        });
                    }
                }
            }
        } else {
            None
        };

        eng.sync()?;
        let (free_final, _) = eng.mem_info().unwrap_or((free_initial, _total_vram));
        let weight_vram_bytes = free_initial.saturating_sub(free_final);
        let slab_mb = stage_slab.as_ref().map(|b| b.bytes).unwrap_or(0) as f64 / (1024.0 * 1024.0);
        let stage_slots = expert_cache.as_ref().map_or(0, Mistral5ExpertCache::staging_slots);
        eprintln!(
            "[tensx-mistral5] Carregado: vram={:.1} MiB, stage_slab={:.1} MiB, expert_cache={}/{} slots, staging={}, vram_livre={:.1} MiB",
            weight_vram_bytes as f64 / (1024.0 * 1024.0),
            slab_mb,
            actual_slots,
            requested_slots,
            stage_slots,
            free_final as f64 / (1024.0 * 1024.0),
        );

        let vision_cfg = Mistral5VisionConfig::from_config_bytes(&cfg_bytes)?
            .filter(|_| bundle.segment("vision_encoder.patch_conv.weight").is_some());

        Ok(Self {
            cfg,
            specs,
            eng,
            kernels,
            tokenizer,
            weight_vram_bytes,
            max_seq: eff_max_seq,
            bundle,
            embed_host,
            final_norm,
            final_read_logit,
            lm_head,
            stage_slab,
            blocks,
            expert_cache: Mutex::new(expert_cache),
            state: Mutex::new(Mistral5KvState {
                seq_len: 0,
                blocks: state_blocks,
                scratch,
            }),
            vision_cfg,
            vision_enc: Mutex::new(None),
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn expert_cache_stats(&self) -> (u64, u64) {
        let c = self.expert_cache.lock().unwrap_or_else(|e| e.into_inner());
        c.as_ref().map(|ec| (ec.hits, ec.misses)).unwrap_or((0, 0))
    }

    pub fn has_vision(&self) -> bool {
        self.vision_cfg.is_some()
    }

    pub fn image_token_id(&self) -> u32 {
        self.vision_cfg
            .as_ref()
            .map(|c| c.image_token_id)
            .unwrap_or(crate::mistral5_vision::IMAGE_TOKEN_ID)
    }

    pub fn encode_image_bytes_with_grid(
        &self,
        img_bytes: &[u8],
    ) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let vcfg = self
            .vision_cfg
            .clone()
            .ok_or_else(|| anyhow!("Este pacote Mistral 5 não contém codificador visual"))?;
        let mut guard = self.vision_enc.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(Mistral5VisionEncoder::load(&self.bundle, vcfg)?);
        }
        guard
            .as_ref()
            .unwrap()
            .encode_image_bytes_with_grid(&self.eng, img_bytes)
    }

    pub fn reset_state(&self) -> Result<()> {
        self.eng.bind_current_thread()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.seq_len = 0;
        for blk in &mut st.blocks {
            match blk {
                MixerState::Gdp { conv_q, conv_k, conv_v, ssm } => {
                    self.eng.zero_buf(conv_q)?;
                    self.eng.zero_buf(conv_k)?;
                    self.eng.zero_buf(conv_v)?;
                    self.eng.zero_buf(ssm)?;
                }
                MixerState::SparseMqa { k_cache, v_cache, idx_k_cache } => {
                    self.eng.zero_buf(k_cache)?;
                    self.eng.zero_buf(v_cache)?;
                    if let Some(ikc) = idx_k_cache {
                        self.eng.zero_buf(ikc)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Executa 1 token pelo modelo e retorna logits FP32 `[vocab_size]`.
    pub fn forward_embedding(&self, emb_bf16: &[u16]) -> Result<Vec<f32>> {
        self.forward_embedding_inner(emb_bf16, true)
    }

    fn forward_embedding_inner(
        &self,
        emb_bf16: &[u16],
        compute_logits: bool,
    ) -> Result<Vec<f32>> {
        self.forward_chunk_inner(emb_bf16, 1, compute_logits)
    }

    fn forward_chunk_inner(
        &self,
        embs_bf16: &[u16],
        t: usize,
        compute_logits: bool,
    ) -> Result<Vec<f32>> {
        self.eng.bind_current_thread()?;
        let cfg = &self.cfg;
        let k = &self.kernels;
        let slab = self.stage_slab.as_ref();
        let d = cfg.dim;
        let ns = cfg.residual.wide_residual.num_residuals;
        let max_forget = cfg.residual.wide_residual.retention.max_forget;
        let eps = cfg.norm_eps;
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

        ensure!(
            t >= 1 && t <= PREFILL_CHUNK && embs_bf16.len() == t * d,
            "Chunk de embeddings inválido: t={t}, len={}",
            embs_bf16.len()
        );

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Mistral5KvState {
            seq_len,
            blocks: state_blocks,
            scratch,
        } = &mut *st;
        let pos = *seq_len;
        ensure!(
            pos + t <= self.max_seq,
            "Contexto excedeu max_seq={} (pos={pos}, t={t})",
            self.max_seq
        );

        self.eng.upload_u16_async(&scratch.emb_gpu, embs_bf16)?;
        k.init_wide_streams(
            &self.eng,
            scratch.emb_gpu.ptr,
            scratch.streams.ptr,
            t as i32,
            ns as i32,
            d as i32,
        )?;

        let lb = cfg.gdp.decay.as_ref().and_then(|d| d.lower_bound);

        for (bi, blk) in self.blocks.iter().enumerate() {
            k.wide_read_rmsnorm(
                &self.eng,
                scratch.streams.ptr,
                blk.attn_conn.read_logit.ptr,
                blk.attn_norm.ptr,
                scratch.attn_in.ptr,
                t as i32,
                ns as i32,
                d as i32,
                eps,
            )?;

            // IMPORTANT: Shortcut MoE reads pre-attention streams!
            if let FfnWeights::Moe {
                shortcut_norm,
                shortcut_read_logit,
                ..
            } = &blk.ffn
            {
                k.wide_read_rmsnorm(
                    &self.eng,
                    scratch.streams.ptr,
                    shortcut_read_logit.ptr,
                    shortcut_norm.ptr,
                    scratch.shortcut.ptr,
                    t as i32,
                    ns as i32,
                    d as i32,
                    eps,
                )?;
            }

            match (&blk.mixer, &mut state_blocks[bi]) {
                (
                    MixerWeights::Gdp {
                        wq, wk, wv, wo, wo_gate, w_decay, w_beta,
                        q_conv, k_conv, v_conv, a_log, dt_bias, o_norm,
                    },
                    MixerState::Gdp { conv_q, conv_k, conv_v, ssm },
                ) => {
                    let g = &cfg.gdp;
                    let qd = g.n_qk_heads * g.qk_head_dim;
                    let kd = g.n_qk_heads * g.num_householder * g.qk_head_dim;
                    let vd = g.n_v_heads * g.num_householder * g.v_head_dim;
                    let od = g.n_v_heads * g.v_head_dim;
                    let bd = g.n_v_heads * g.num_householder;

                    wq.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.gdp_q_raw.ptr, t)?;
                    wk.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.gdp_k_raw.ptr, t)?;
                    wv.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.gdp_v_raw.ptr, t)?;
                    wo_gate.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.gdp_gate.ptr, t)?;
                    w_decay.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.gdp_decay.ptr, t)?;
                    w_beta.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.gdp_beta.ptr, t)?;

                    for ti in 0..t {
                        let q_in = scratch.gdp_q_raw.ptr + (ti * qd * 2) as u64;
                        let k_in = scratch.gdp_k_raw.ptr + (ti * kd * 2) as u64;
                        let v_in = scratch.gdp_v_raw.ptr + (ti * vd * 2) as u64;
                        let q_out = scratch.gdp_q_c.ptr + (ti * qd * 2) as u64;
                        let k_out = scratch.gdp_k_c.ptr + (ti * kd * 2) as u64;
                        let v_out = scratch.gdp_v_c.ptr + (ti * vd * 2) as u64;
                        let d_in = scratch.gdp_decay.ptr + (ti * g.n_v_heads * 2) as u64;
                        let b_in = scratch.gdp_beta.ptr + (ti * bd * 2) as u64;
                        let y_out = scratch.gdp_y.ptr + (ti * od * 2) as u64;

                        k.causal_conv1d_step(&self.eng, q_in, conv_q.ptr, q_conv.ptr, q_out, qd as i32, g.conv_kernel_size as i32, 1, 1)?;
                        k.causal_conv1d_step(&self.eng, k_in, conv_k.ptr, k_conv.ptr, k_out, kd as i32, g.conv_kernel_size as i32, 1, 1)?;
                        k.causal_conv1d_step(&self.eng, v_in, conv_v.ptr, v_conv.ptr, v_out, vd as i32, g.conv_kernel_size as i32, 1, 1)?;

                        k.gdp_step(
                            &self.eng,
                            q_out, k_out, v_out,
                            d_in, b_in,
                            a_log.ptr, dt_bias.ptr, ssm.ptr, y_out,
                            g.n_v_heads as i32, g.qk_head_dim as i32, g.v_head_dim as i32,
                            g.num_householder as i32, lb,
                        )?;
                    }
                    // norm_before_gate = False: RMSNorm(y * silu(gate)) * o_norm.weight
                    k.rmsnorm_gated_before(
                        &self.eng, scratch.gdp_y.ptr, scratch.gdp_gate.ptr, o_norm.ptr, scratch.gdp_yn.ptr,
                        (t * g.n_v_heads) as i32, g.n_v_heads as i32, g.v_head_dim as i32, eps,
                    )?;
                    wo.matmul_bf16(&self.eng, slab, scratch.gdp_yn.ptr, scratch.attn_out.ptr, t)?;
                }
                (
                    MixerWeights::SparseMqa { wq, wk, wv, wo, indexer },
                    MixerState::SparseMqa { k_cache, v_cache, idx_k_cache },
                ) => {
                    let qd = cfg.n_heads * cfg.head_dim;
                    let kvd = cfg.n_kv_heads * cfg.head_dim;

                    wq.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.mqa_q.ptr, t)?;
                    wk.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.mqa_k.ptr, t)?;
                    wv.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, scratch.mqa_v.ptr, t)?;

                    // Precompute indexer projections batched across all t tokens
                    if let (Some(iw), Some(dsa), Some(idx_sc)) = (
                        indexer.as_ref(),
                        cfg.dsa.as_ref(),
                        scratch.indexer.as_ref(),
                    ) {
                        k.layernorm(&self.eng, scratch.attn_in.ptr, iw.q_input_norm_w.ptr, iw.q_input_norm_b.ptr, idx_sc.q_in.ptr, t as i32, d as i32, dsa.norm_eps)?;
                        iw.wq_b.matmul_bf16(&self.eng, slab, idx_sc.q_in.ptr, idx_sc.q_idx.ptr, t)?;
                        iw.wk.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, idx_sc.k_raw.ptr, t)?;
                        k.layernorm(&self.eng, idx_sc.k_raw.ptr, iw.k_norm_w.ptr, iw.k_norm_b.ptr, idx_sc.k_idx.ptr, t as i32, dsa.head_dim as i32, dsa.norm_eps)?;
                        iw.weights_proj.matmul_bf16(&self.eng, slab, scratch.attn_in.ptr, idx_sc.w_idx.ptr, t)?;
                    }

                    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    for ti in 0..t {
                        let cur_pos = pos + ti;
                        let kv_off = (cur_pos * kvd * 2) as u64;
                        k.copy_bf16(&self.eng, k_cache.ptr + kv_off, scratch.mqa_k.ptr + (ti * kvd * 2) as u64, kvd as i32)?;
                        k.copy_bf16(&self.eng, v_cache.ptr + kv_off, scratch.mqa_v.ptr + (ti * kvd * 2) as u64, kvd as i32)?;
                        let cur_len = cur_pos + 1;

                        let (n_sel, topk_ptr) = if let (Some(ikc), Some(dsa), Some(idx_sc)) = (
                            idx_k_cache.as_ref(),
                            cfg.dsa.as_ref(),
                            scratch.indexer.as_ref(),
                        ) {
                            let id_d = dsa.head_dim;
                            let iq_d = dsa.n_heads * id_d;
                            // Mantém causalidade estrita: grava k_idx[ti] antes de pontuar token ti.
                            k.copy_bf16(
                                &self.eng,
                                ikc.ptr + (cur_pos * id_d * 2) as u64,
                                idx_sc.k_idx.ptr + (ti * id_d * 2) as u64,
                                id_d as i32,
                            )?;
                            if cur_len <= dsa.topk {
                                (cur_len, 0u64)
                            } else {
                                let ws = 1.0f32 / ((dsa.n_heads * id_d) as f32).sqrt();
                                k.indexer_score(
                                    &self.eng,
                                    idx_sc.q_idx.ptr + (ti * iq_d * 2) as u64,
                                    ikc.ptr,
                                    idx_sc.w_idx.ptr + (ti * dsa.n_heads * 2) as u64,
                                    idx_sc.scores.ptr,
                                    cur_len as i32,
                                    dsa.n_heads as i32,
                                    id_d as i32,
                                    ws,
                                )?;
                                self.eng.sync()?;
                                let scores_host = self.eng.download_f32(&idx_sc.scores, cur_len)?;
                                let mut idxs: Vec<usize> = (0..cur_len).collect();
                                idxs.sort_by(|&a, &b| scores_host[b].total_cmp(&scores_host[a]).then_with(|| a.cmp(&b)));
                                idxs.truncate(dsa.topk);
                                idxs.sort_unstable();
                                let idxs_i32: Vec<i32> = idxs.into_iter().map(|i| i as i32).collect();
                                self.eng.upload_i32_async(&idx_sc.topk, &idxs_i32)?;
                                (dsa.topk, idx_sc.topk.ptr)
                            }
                        } else {
                            (cur_len, 0u64)
                        };

                        k.sparse_mqa(
                            &self.eng,
                            scratch.mqa_q.ptr + (ti * qd * 2) as u64,
                            k_cache.ptr,
                            v_cache.ptr,
                            topk_ptr,
                            scratch.mqa_ao.ptr + (ti * qd * 2) as u64,
                            cfg.n_heads as i32,
                            cfg.n_kv_heads as i32,
                            cfg.head_dim as i32,
                            n_sel as i32,
                            scale,
                        )?;
                    }
                    wo.matmul_bf16(&self.eng, slab, scratch.mqa_ao.ptr, scratch.attn_out.ptr, t)?;
                }
                _ => unreachable!(),
            }

            k.wide_write(
                &self.eng,
                scratch.streams.ptr,
                scratch.attn_out.ptr,
                0,
                blk.attn_conn.write_logit.ptr,
                blk.attn_conn.retention_logit.ptr,
                max_forget,
                t as i32,
                ns as i32,
                d as i32,
            )?;

            match &blk.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense { ffn_norm, conn, w1, w2 } => {
                    k.wide_read_rmsnorm(
                        &self.eng, scratch.streams.ptr, conn.read_logit.ptr, ffn_norm.ptr, scratch.ffn_in.ptr,
                        t as i32, ns as i32, d as i32, eps,
                    )?;
                    w1.matmul_bf16(&self.eng, slab, scratch.ffn_in.ptr, scratch.dense_h1.ptr, t)?;
                    k.clamped_relu2(&self.eng, scratch.dense_h1.ptr, (t * cfg.hidden_dim) as i32, clamp_scale)?;
                    w2.matmul_bf16(&self.eng, slab, scratch.dense_h1.ptr, scratch.ffn_out.ptr, t)?;
                    k.wide_write(
                        &self.eng, scratch.streams.ptr, scratch.ffn_out.ptr, 0,
                        conn.write_logit.ptr, conn.retention_logit.ptr, max_forget,
                        t as i32, ns as i32, d as i32,
                    )?;
                }
                FfnWeights::Moe {
                    ffn_norm, conn, gate, router_biases,
                    down_proj, latent_norm, up_proj, shared_w1, shared_w2, ..
                } => {
                    let m = &cfg.moe;
                    let ld = m.expert_latent_dim;
                    let eh = m.expert_hidden_dim;
                    let sh = eh * m.num_shared_experts;

                    k.wide_read_rmsnorm(
                        &self.eng, scratch.streams.ptr, conn.read_logit.ptr, ffn_norm.ptr, scratch.ffn_in.ptr,
                        t as i32, ns as i32, d as i32, eps,
                    )?;

                    // Route all t tokens using pre-attention shortcut (single sync + download)
                    for ti in 0..t {
                        gate.matvec_f32(
                            &self.eng,
                            k,
                            slab,
                            scratch.shortcut.ptr + (ti * d * 2) as u64,
                            scratch.moe_r_logits.ptr + (ti * m.num_experts * 4) as u64,
                        )?;
                    }
                    self.eng.sync()?;
                    let all_r_logits = self.eng.download_f32(&scratch.moe_r_logits, t * m.num_experts)?;
                    let mut grouped: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                    for ti in 0..t {
                        let r_logits = &all_r_logits[ti * m.num_experts..(ti + 1) * m.num_experts];
                        let chosen = crate::mistral5_reference::route_sigmoid_bias(
                            r_logits,
                            router_biases,
                            m.num_experts_per_tok,
                            m.routed_scale,
                        );
                        for (eid, ew) in chosen {
                            grouped.entry(eid).or_default().push((ti, ew));
                        }
                    }
                    let expert_groups: Vec<(usize, Vec<(usize, f32)>)> =
                        grouped.into_iter().collect();

                    down_proj.matmul_bf16(&self.eng, slab, scratch.shortcut.ptr, scratch.moe_latent.ptr, t)?;
                    self.eng.zero_buf(&scratch.moe_routed_latent)?;

                    let sub_idx = blk.spec.ffn_sublayer_idx.unwrap();
                    let latent_base = scratch.moe_latent.ptr;
                    let routed_base = scratch.moe_routed_latent.ptr;
                    let eh_ptr = scratch.moe_eh.ptr;
                    let eo_ptr = scratch.moe_eo.ptr;
                    {
                        let mut guard = self.expert_cache.lock().unwrap_or_else(|e| e.into_inner());
                        let cache = guard
                            .as_mut()
                            .ok_or_else(|| anyhow!("Mistral5ExpertCache não inicializado"))?;
                        cache.execute_grouped_moe(
                            &self.eng,
                            &self.bundle,
                            sub_idx,
                            &expert_groups,
                            |w, tokens| {
                                for &(ti, ew) in tokens {
                                    let x_tok = latent_base + (ti * ld * 2) as u64;
                                    let out_tok = routed_base + (ti * ld * 2) as u64;
                                    k.fp4_matvec(&self.eng, w.w1_w, w.w1_s, x_tok, eh_ptr, eh as i32, ld as i32)?;
                                    k.clamped_relu2(&self.eng, eh_ptr, eh as i32, clamp_scale)?;
                                    k.fp4_matvec(&self.eng, w.w2_w, w.w2_s, eh_ptr, eo_ptr, ld as i32, eh as i32)?;
                                    k.weighted_add(&self.eng, out_tok, eo_ptr, ew, ld as i32)?;
                                }
                                Ok(())
                            },
                        )?;
                    }

                    k.rmsnorm(&self.eng, scratch.moe_routed_latent.ptr, latent_norm.ptr, scratch.moe_routed_norm.ptr, t as i32, ld as i32, eps)?;
                    up_proj.matmul_bf16(&self.eng, slab, scratch.moe_routed_norm.ptr, scratch.routed_out.ptr, t)?;

                    // Shared expert on post-attention ffn_in
                    shared_w1.matmul_bf16(&self.eng, slab, scratch.ffn_in.ptr, scratch.moe_sh.ptr, t)?;
                    k.clamped_relu2(&self.eng, scratch.moe_sh.ptr, (t * sh) as i32, clamp_scale)?;
                    shared_w2.matmul_bf16(&self.eng, slab, scratch.moe_sh.ptr, scratch.ffn_out.ptr, t)?;

                    k.wide_write(
                        &self.eng, scratch.streams.ptr, scratch.routed_out.ptr, scratch.ffn_out.ptr,
                        conn.write_logit.ptr, conn.retention_logit.ptr, max_forget,
                        t as i32, ns as i32, d as i32,
                    )?;
                }
            }
        }

        *seq_len += t;

        if !compute_logits {
            return Ok(Vec::new());
        }

        let last_streams = scratch.streams.ptr + ((t - 1) * ns * d * 4) as u64;
        k.wide_read_rmsnorm(
            &self.eng,
            last_streams,
            self.final_read_logit.ptr,
            self.final_norm.ptr,
            scratch.final_h.ptr,
            1,
            ns as i32,
            d as i32,
            eps,
        )?;
        self.lm_head
            .matvec_f32(&self.eng, k, slab, scratch.final_h.ptr, scratch.logits_gpu.ptr)?;
        self.eng.sync()?;
        self.eng.download_f32(&scratch.logits_gpu, cfg.vocab_size)
    }

    pub fn forward_token(&self, token_id: u32) -> Result<Vec<f32>> {
        self.forward_token_inner(token_id, true)
    }

    fn forward_token_inner(&self, token_id: u32, compute_logits: bool) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        let tid = token_id as usize;
        ensure!(tid < self.cfg.vocab_size, "Token ID fora do vocabulário: {tid}");
        let emb = &self.embed_host[tid * d..(tid + 1) * d];
        self.forward_embedding_inner(emb, compute_logits)
    }

    pub fn generate_controlled_with_progress<F>(
        &self,
        prompt_ids: &[u32],
        vision_embeds: Option<&[Vec<u16>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        progress: Option<&PrefillProgress>,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        self.reset_state()?;
        let t_prefill = Instant::now();
        if let Some(p) = progress {
            p.total.store(prompt_ids.len(), Ordering::Relaxed);
            p.done.store(0, Ordering::Relaxed);
        }

        let d = self.cfg.dim;
        let img_tok = self.image_token_id();
        let mut vis_idx = 0usize;
        let mut logits = Vec::new();
        let mut offset = 0usize;
        while offset < prompt_ids.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let end = (offset + PREFILL_CHUNK).min(prompt_ids.len());
            let chunk_t = end - offset;
            let mut embs = Vec::with_capacity(chunk_t * d);
            for &tid in &prompt_ids[offset..end] {
                if let Some(ve) = vision_embeds {
                    if tid == img_tok && vis_idx < ve.len() {
                        embs.extend_from_slice(&ve[vis_idx]);
                        vis_idx += 1;
                        continue;
                    }
                }
                let idx = tid as usize;
                ensure!(idx < self.cfg.vocab_size, "Token ID fora do vocabulário: {idx}");
                embs.extend_from_slice(&self.embed_host[idx * d..(idx + 1) * d]);
            }
            let compute_logits = end == prompt_ids.len();
            logits = self.forward_chunk_inner(&embs, chunk_t, compute_logits)?;
            offset = end;
            if let Some(p) = progress {
                p.done.store(offset, Ordering::Relaxed);
            }
        }
        let prefill_seconds = t_prefill.elapsed().as_secs_f64();

        let t_decode = Instant::now();
        let mut generated_ids = Vec::new();
        let mut token_latencies_ms = Vec::new();
        let mut rng = SplitMix64::new(sampling.seed);
        let mut history: Vec<u32> = prompt_ids.to_vec();
        let eos_id = self.cfg.eos_token_id;

        if !logits.is_empty() && max_new_tokens > 0 {
            for step in 0..max_new_tokens {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                let t_step = Instant::now();
                let next_id = if sampling.is_greedy() {
                    logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(eos_id)
                } else {
                    let logits_bf16: Vec<u16> = logits.iter().map(|&v| f32_to_bf16(v)).collect();
                    sample_from_bf16_logits(&logits_bf16, &history, sampling, &mut rng)
                };
                if stop_on_eos && next_id == eos_id {
                    break;
                }
                generated_ids.push(next_id);
                history.push(next_id);
                token_latencies_ms.push(t_step.elapsed().as_secs_f64() * 1000.0);
                if !on_token(next_id) {
                    break;
                }
                if step + 1 < max_new_tokens && history.len() < self.max_seq {
                    logits = self.forward_token(next_id)?;
                }
            }
        }
        let decode_seconds = t_decode.elapsed().as_secs_f64();
        let _ = strip_terminal_eos;

        Ok(GenerationResult {
            generated_ids,
            prefill_seconds,
            decode_seconds,
            token_latencies_ms,
            spec_proposed: 0,
            spec_accepted: 0,
        })
    }
}

// ============================================================================
// 5. Tests (CPU config validation + synthetic CUDA parity + streaming vision)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mistral5_reference::{
        forward_token_cpu, CpuMistral5Params, CpuMistral5State, CpuMistral5Weights,
    };
    use serde_json::json;
    use std::fs;
    use std::path::PathBuf;

    fn make_safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&data);
        out
    }

    fn bf16_bytes_from_f32(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
    }

    fn rand_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*seed >> 40) as f32) / (1u32 << 24) as f32;
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn synthetic_tekken_json(vocab_size: usize) -> Vec<u8> {
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD;
        let num_special = 40usize;
        let base_count = vocab_size.saturating_sub(num_special);
        let mut vocab = Vec::with_capacity(base_count);
        for r in 0..base_count {
            let b = (r % 256) as u8;
            let bytes = if r < 256 { vec![b] } else { vec![b, (r / 256) as u8] };
            vocab.push(json!({"rank": r, "token_bytes": b64.encode(bytes)}));
        }
        let specials = [
            (0, "<unk>"), (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"),
            (10, "[IMG]"), (12, "[IMG_BREAK]"), (13, "[IMG_END]"),
            (34, "[THINK]"), (35, "[/THINK]"),
        ];
        let special_tokens: Vec<serde_json::Value> = specials
            .iter()
            .map(|(r, s)| json!({"rank": r, "token_str": s, "is_control": true}))
            .collect();
        serde_json::to_vec(&json!({
            "config": {
                "pattern": r"\S+|\s+",
                "num_vocab_tokens": vocab_size,
                "default_vocab_size": vocab_size,
                "default_num_special_tokens": num_special,
                "version": "v15"
            },
            "vocab": vocab,
            "special_tokens": special_tokens
        }))
        .unwrap()
    }

    #[test]
    fn validates_real_nemochonk_nano_params_json() {
        let real_params = json!({
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 262144,
            "max_position_embeddings": 1048576,
            "nope": "nope",
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-6,
                "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
            },
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "num_shared_experts": 1,
                "expert_latent_dim": 768,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score"
            },
            "vision_encoder": {
                "image_token_id": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "spatial_merge_size": 2,
                "hidden_size": 2048,
                "num_channels": 3,
                "max_image_size": 1540,
                "patch_size": 14,
                "rope_theta": 10000.0,
                "projector_gelu_tanh_approximate": true
            },
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": 3
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "retention": {"init": 0.999, "max_forget": 0.1}
                }
            }
        });
        let bytes = serde_json::to_vec(&real_params).unwrap();
        validate_config(&bytes).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("tensx_{tag}_{}_{stamp}", std::process::id()))
    }

    #[test]
    fn plan_expert_cache_slots_caps_to_free_vram() {
        let slot_bytes = Mistral5ExpertCache::slot_bytes_for(4096, 768);
        assert_eq!(slot_bytes, 3_342_336);
        let total_experts = 28 * 512;
        // 1900 MiB free - 896 MiB headroom = 1004 MiB = 1_052_770_304 bytes -> 314 slots
        let slots = plan_expert_cache_slots(
            1050,
            total_experts,
            slot_bytes,
            1900 * 1024 * 1024,
            VRAM_HEADROOM_BYTES,
        );
        assert_eq!(slots, 314);
        assert!(slots * slot_bytes <= (1900 * 1024 * 1024 - VRAM_HEADROOM_BYTES));

        // Less free VRAM than headroom returns safe minimum 1 when total_experts > 0
        assert_eq!(
            plan_expert_cache_slots(1050, total_experts, slot_bytes, 500 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            1
        );
        // Zero experts returns 0
        assert_eq!(
            plan_expert_cache_slots(1050, 0, slot_bytes, 4 * 1024 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            0
        );
        // When requested_slots == 0, default auto cap is 256
        assert_eq!(
            plan_expert_cache_slots(0, total_experts, slot_bytes, 4 * 1024 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            256
        );
    }

    #[test]
    fn host_bf16_weight_chunked_stage_slab_matches_cpu() {
        let Ok(eng) = CudaEngine::new(0) else {
            eprintln!("SKIP: CUDA indisponível");
            return;
        };
        eng.bind_current_thread().unwrap();
        let kernels = Mistral5CudaKernels::load(&eng).unwrap();
        let rows = 17usize;
        let cols = 32usize;
        let mut seed = 0x51a7_cafe_1234_5678u64;
        let w_f32: Vec<f32> = rand_vec(&mut seed, rows * cols, 0.4)
            .into_iter()
            .map(|v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let x_f32: Vec<f32> = rand_vec(&mut seed, cols, 0.5)
            .into_iter()
            .map(|v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let w_bytes = bf16_bytes_from_f32(&w_f32);
        let x_u16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let expected: Vec<f32> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| w_f32[r * cols + c] * x_f32[c])
                    .sum::<f32>()
            })
            .collect();

        // Slab holds at most 4 rows (< 17 rows) to force multi-chunk row slicing.
        let slab = eng.alloc(4 * cols * 2).unwrap();
        let x_gpu = eng.upload_u16(&x_u16).unwrap();
        let out_f32 = eng.alloc(rows * 4).unwrap();
        let out_bf16 = eng.alloc(rows * 2).unwrap();

        let mut pinned = eng.alloc_pinned(w_bytes.len()).unwrap();
        pinned.as_mut_slice()[..w_bytes.len()].copy_from_slice(&w_bytes);
        let w_pinned = Bf16Weight::HostPinned {
            pinned,
            rows,
            cols,
        };
        let w_vec = Bf16Weight::HostVec {
            bytes: w_bytes,
            rows,
            cols,
        };

        for (label, w) in [("HostPinned", &w_pinned), ("HostVec", &w_vec)] {
            eng.zero_buf(&out_f32).unwrap();
            w.matvec_f32(&eng, &kernels, Some(&slab), x_gpu.ptr, out_f32.ptr)
                .unwrap();
            eng.sync().unwrap();
            let got_f32 = eng.download_f32(&out_f32, rows).unwrap();
            for r in 0..rows {
                let diff = (got_f32[r] - expected[r]).abs();
                assert!(diff < 1e-4, "{label} f32 row {r}: got={} expected={}", got_f32[r], expected[r]);
            }

            eng.zero_buf(&out_bf16).unwrap();
            w.matvec_bf16(&eng, &kernels, Some(&slab), x_gpu.ptr, out_bf16.ptr)
                .unwrap();
            eng.sync().unwrap();
            let got_bf16 = eng.download_u16(&out_bf16, rows).unwrap();
            for r in 0..rows {
                let exp_bf16 = bf16_to_f32(f32_to_bf16(expected[r]));
                let diff = (bf16_to_f32(got_bf16[r]) - exp_bf16).abs();
                assert!(diff < 1e-3, "{label} bf16 row {r}: got={} expected={}", bf16_to_f32(got_bf16[r]), exp_bf16);
            }
        }
    }

    #[test]
    fn synthetic_mistral5_cuda_matches_cpu_reference() {
        if CudaEngine::new(0).is_err() {
            eprintln!("SKIP: CUDA indisponível");
            return;
        }
        let pattern = "M-M*EMEM";
        let sharing = "off,off,off,full,off,off,off,off";
        let p = CpuMistral5Params {
            dim: 32,
            hidden_dim: 64,
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 16,
            norm_eps: 1e-5,
            vocab_size: 320,
            clamp_scale: 16.0,
            num_streams: 3,
            max_forget: 0.1,
            gdp_n_heads: 2,
            gdp_qk_dim: 16,
            gdp_v_dim: 8,
            gdp_conv_k: 4,
            gdp_hh: 3,
            gdp_lower_bound: None,
            dsa_topk: 2,
            dsa_n_heads: 2,
            dsa_head_dim: 8,
            dsa_norm_eps: 1e-6,
            num_experts: 4,
            top_k: 2,
            expert_hidden_dim: 32,
            expert_latent_dim: 32,
            shared_hidden_dim: 32,
            routed_scale: 3.16,
        };
        let specs = parse_hybrid_layer_pattern(pattern, Some(sharing), true).unwrap();
        let mut seed = 0xdead_beef_cafe_babeu64;
        let mut cpu_w = CpuMistral5Weights {
            bf16: HashMap::new(),
            f32_t: HashMap::new(),
            u8_t: HashMap::new(),
        };
        let mut st_tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();

        let add_bf16 = |seed: &mut u64,
                        st_tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                        cpu_w: &mut CpuMistral5Weights,
                        name: &str,
                        shape: Vec<usize>,
                        scale: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = rand_vec(seed, n, scale)
                .into_iter()
                .map(|x| bf16_to_f32(f32_to_bf16(x)))
                .collect();
            st_tensors.push((name.to_string(), "BF16".to_string(), shape, bf16_bytes_from_f32(&v)));
            cpu_w.bf16.insert(name.to_string(), v);
        };
        let add_f32 = |seed: &mut u64,
                       st_tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                       cpu_w: &mut CpuMistral5Weights,
                       name: &str,
                       shape: Vec<usize>,
                       scale: f32| {
            let n: usize = shape.iter().product();
            let v = rand_vec(seed, n, scale);
            st_tensors.push((name.to_string(), "F32".to_string(), shape, f32_bytes(&v)));
            cpu_w.f32_t.insert(name.to_string(), v);
        };
        let add_u8 = |st_tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                      cpu_w: &mut CpuMistral5Weights,
                      name: &str,
                      shape: Vec<usize>,
                      vals: Vec<u8>| {
            st_tensors.push((name.to_string(), "U8".to_string(), shape, vals.clone()));
            cpu_w.u8_t.insert(name.to_string(), vals);
        };

        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, "tok_embeddings.weight", vec![p.vocab_size, p.dim], 0.2);
        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, "norm.weight", vec![p.dim], 0.5);
        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, "output.weight", vec![p.vocab_size, p.dim], 0.2);
        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, "wide_residual_readout.read_logit", vec![p.num_streams], 0.3);

        for spec in &specs {
            let ap = format!("layers.{}", spec.attn_sublayer_idx);
            add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention_norm.weight"), vec![p.dim], 0.5);
            add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention_connection.reader.read_logit"), vec![p.num_streams], 0.3);
            add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention_connection.writer.write_logit"), vec![p.num_streams], 0.3);
            add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention_connection.writer.discount.retention_logit"), vec![p.num_streams], 0.5);
            match spec.mixer_kind {
                MixerKind::LinearGdp => {
                    let qd = p.gdp_n_heads * p.gdp_qk_dim;
                    let kd = p.gdp_n_heads * p.gdp_hh * p.gdp_qk_dim;
                    let vd = p.gdp_n_heads * p.gdp_hh * p.gdp_v_dim;
                    let od = p.gdp_n_heads * p.gdp_v_dim;
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wq.weight"), vec![qd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wk.weight"), vec![kd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wv.weight"), vec![vd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wo.weight"), vec![p.dim, od], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wo_gate.weight"), vec![od, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.w_decay.weight"), vec![p.gdp_n_heads, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.w_beta.weight"), vec![p.gdp_n_heads * p.gdp_hh, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.q_conv1d.weight"), vec![qd, p.gdp_conv_k], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.k_conv1d.weight"), vec![kd, p.gdp_conv_k], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.v_conv1d.weight"), vec![vd, p.gdp_conv_k], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.decay.A_log"), vec![p.gdp_n_heads], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.decay.dt_bias"), vec![p.gdp_n_heads], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.o_norm.weight"), vec![od], 0.5);
                }
                MixerKind::SparseMqa => {
                    let qd = p.n_heads * p.head_dim;
                    let kvd = p.n_kv_heads * p.head_dim;
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wq.weight"), vec![qd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wk.weight"), vec![kvd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wv.weight"), vec![kvd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.wo.weight"), vec![p.dim, qd], 0.2);
                    if spec.has_indexer {
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.q_input_norm.weight"), vec![p.dim], 0.5);
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.q_input_norm.bias"), vec![p.dim], 0.1);
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.k_norm.weight"), vec![p.dsa_head_dim], 0.5);
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.k_norm.bias"), vec![p.dsa_head_dim], 0.1);
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.wq_b.weight"), vec![p.dsa_n_heads * p.dsa_head_dim, p.dim], 0.2);
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.wk.weight"), vec![p.dsa_head_dim, p.dim], 0.2);
                        add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{ap}.attention.indexer.weights_proj.weight"), vec![p.dsa_n_heads, p.dim], 0.2);
                    }
                }
            }
            match spec.ffn_kind {
                FfnKind::None => {}
                FfnKind::Dense => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_norm.weight"), vec![p.dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_connection.reader.read_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_connection.writer.write_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), vec![p.num_streams], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn.ffn.w1.weight"), vec![p.hidden_dim, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn.ffn.w2.weight"), vec![p.dim, p.hidden_dim], 0.2);
                }
                FfnKind::Moe => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_norm.weight"), vec![p.dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_connection.reader.read_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_connection.writer.write_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), vec![p.num_streams], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.shortcut_moe_pre_norm.weight"), vec![p.dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.shortcut_moe_reader.read_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.gate.weight"), vec![p.num_experts, p.dim], 0.3);
                    add_f32(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.router_biases"), vec![p.num_experts], 0.1);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.routed_expert_down_proj.weight"), vec![p.expert_latent_dim, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.routed_expert_norm.weight"), vec![p.expert_latent_dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.routed_expert_up_proj.weight"), vec![p.dim, p.expert_latent_dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.shared_experts.w1.weight"), vec![p.shared_hidden_dim, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &mut cpu_w, &format!("{fp}.shared_experts.w2.weight"), vec![p.dim, p.shared_hidden_dim], 0.2);
                    for e in 0..p.num_experts {
                        let w1_sz = p.expert_hidden_dim * (p.expert_latent_dim / 2);
                        let s1_sz = p.expert_hidden_dim * (p.expert_latent_dim / 32);
                        let w2_sz = p.expert_latent_dim * (p.expert_hidden_dim / 2);
                        let s2_sz = p.expert_latent_dim * (p.expert_hidden_dim / 32);
                        let w1: Vec<u8> = (0..w1_sz).map(|i| (((i * 7 + e * 13) & 0x0f) | (((i * 3 + e * 5) & 0x0f) << 4)) as u8).collect();
                        let s1 = vec![123u8; s1_sz];
                        let w2: Vec<u8> = (0..w2_sz).map(|i| (((i * 11 + e * 3) & 0x0f) | (((i * 5 + e * 9) & 0x0f) << 4)) as u8).collect();
                        let s2 = vec![123u8; s2_sz];
                        add_u8(&mut st_tensors, &mut cpu_w, &format!("{fp}.experts.{e}.w1.weight"), vec![p.expert_hidden_dim, p.expert_latent_dim / 2], w1);
                        add_u8(&mut st_tensors, &mut cpu_w, &format!("{fp}.experts.{e}.w1.weight_scale"), vec![p.expert_hidden_dim, p.expert_latent_dim / 32], s1);
                        add_u8(&mut st_tensors, &mut cpu_w, &format!("{fp}.experts.{e}.w2.weight"), vec![p.expert_latent_dim, p.expert_hidden_dim / 2], w2);
                        add_u8(&mut st_tensors, &mut cpu_w, &format!("{fp}.experts.{e}.w2.weight_scale"), vec![p.expert_latent_dim, p.expert_hidden_dim / 32], s2);
                    }
                }
            }
        }

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = st_tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.clone(), b.clone()))
            .collect();
        let st_bytes = make_safetensors(&refs);

        let root = temp_dir("ml5_parity");
        let src = root.join("src");
        let dst = root.join("model.tensx");
        fs::create_dir_all(&src).unwrap();
        let params_json = json!({
            "dim": p.dim, "n_layers": pattern.len(), "head_dim": p.head_dim,
            "hidden_dim": p.hidden_dim, "n_heads": p.n_heads, "n_kv_heads": p.n_kv_heads,
            "norm_eps": p.norm_eps, "vocab_size": p.vocab_size, "nope": "nope",
            "dsa": {"topk": p.dsa_topk, "n_heads": p.dsa_n_heads, "head_dim": p.dsa_head_dim, "norm_eps": p.dsa_norm_eps, "sharing": sharing},
            "moe": {
                "num_experts": p.num_experts, "num_experts_per_tok": p.top_k,
                "routed_scale": p.routed_scale, "expert_hidden_dim": p.expert_hidden_dim,
                "num_shared_experts": 1, "expert_latent_dim": p.expert_latent_dim,
                "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true, "router_bias_space": "score"
            },
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": p.clamp_scale,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": p.gdp_n_heads, "n_v_heads": p.gdp_n_heads,
                "qk_head_dim": p.gdp_qk_dim, "v_head_dim": p.gdp_v_dim,
                "conv_kernel_size": p.gdp_conv_k, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": p.gdp_hh
            },
            "residual": {"wide_residual": {"num_residuals": p.num_streams, "wide_embedding": false, "retention": {"max_forget": p.max_forget}}}
        });
        fs::write(src.join("params.json"), serde_json::to_vec(&params_json).unwrap()).unwrap();
        fs::write(src.join("tekken.json"), synthetic_tekken_json(p.vocab_size)).unwrap();
        fs::write(src.join("consolidated.safetensors"), &st_bytes).unwrap();

        tensx_format::compiler::compile_model(&src, &dst, Some("ml5-synth"), None, None).unwrap();
        let model = Mistral5TensxModel::load(&dst, 16, 4, true).unwrap();
        let mut cpu_st = CpuMistral5State::new();

        // Warm up first token (ensures staging/upload pool slots are initialized)
        let (free_after_first, _) = {
            let gpu_logits = model.forward_token(1).unwrap();
            let cpu_logits = forward_token_cpu(&p, &specs, &cpu_w, &mut cpu_st, 1);
            let max_abs = gpu_logits
                .iter()
                .zip(cpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let gpu_top = gpu_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let cpu_top = cpu_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert!(
                max_abs < 0.05,
                "tok=1: max_abs={max_abs} muito alto (gpu_top={gpu_top}, cpu_top={cpu_top})"
            );
            assert_eq!(gpu_top, cpu_top, "tok=1: top-1 divergiu");
            model.eng.mem_info().unwrap()
        };

        for &tok in &[42u32, 7, 13] {
            let gpu_logits = model.forward_token(tok).unwrap();
            let cpu_logits = forward_token_cpu(&p, &specs, &cpu_w, &mut cpu_st, tok as usize);
            let max_abs = gpu_logits
                .iter()
                .zip(cpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let gpu_top = gpu_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let cpu_top = cpu_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert!(
                max_abs < 0.05,
                "tok={tok}: max_abs={max_abs} muito alto (gpu_top={gpu_top}, cpu_top={cpu_top})"
            );
            assert_eq!(gpu_top, cpu_top, "tok={tok}: top-1 divergiu");
        }
        let (free_after_all, _) = model.eng.mem_info().unwrap();
        assert_eq!(
            free_after_all, free_after_first,
            "VRAM livre caiu durante forward passes: {free_after_first} -> {free_after_all}"
        );
        let (hits, misses) = model.expert_cache_stats();
        assert!(hits + misses > 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn synthetic_mistral5_chunked_prefill_matches_single_token() {
        if CudaEngine::new(0).is_err() {
            eprintln!("SKIP: CUDA indisponível");
            return;
        }
        let pattern = "M-M*EMEM";
        let sharing = "off,off,off,full,off,off,off,off";
        let p = CpuMistral5Params {
            dim: 32,
            hidden_dim: 64,
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 16,
            norm_eps: 1e-5,
            vocab_size: 320,
            clamp_scale: 16.0,
            num_streams: 3,
            max_forget: 0.1,
            gdp_n_heads: 2,
            gdp_qk_dim: 16,
            gdp_v_dim: 8,
            gdp_conv_k: 4,
            gdp_hh: 3,
            gdp_lower_bound: None,
            dsa_topk: 2,
            dsa_n_heads: 2,
            dsa_head_dim: 8,
            dsa_norm_eps: 1e-6,
            num_experts: 4,
            top_k: 2,
            expert_hidden_dim: 32,
            expert_latent_dim: 32,
            shared_hidden_dim: 32,
            routed_scale: 3.16,
        };
        let specs = parse_hybrid_layer_pattern(pattern, Some(sharing), true).unwrap();
        let mut seed = 0x1357_2468_abcd_ef01u64;
        let mut st_tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();

        let add_bf16 = |seed: &mut u64, st_tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: &str, shape: Vec<usize>, scale: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = rand_vec(seed, n, scale).into_iter().map(|x| bf16_to_f32(f32_to_bf16(x))).collect();
            st_tensors.push((name.to_string(), "BF16".to_string(), shape, bf16_bytes_from_f32(&v)));
        };
        let add_f32 = |seed: &mut u64, st_tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: &str, shape: Vec<usize>, scale: f32| {
            let n: usize = shape.iter().product();
            let v = rand_vec(seed, n, scale);
            st_tensors.push((name.to_string(), "F32".to_string(), shape, f32_bytes(&v)));
        };

        add_bf16(&mut seed, &mut st_tensors, "tok_embeddings.weight", vec![p.vocab_size, p.dim], 0.2);
        add_bf16(&mut seed, &mut st_tensors, "norm.weight", vec![p.dim], 0.5);
        add_bf16(&mut seed, &mut st_tensors, "output.weight", vec![p.vocab_size, p.dim], 0.2);
        add_bf16(&mut seed, &mut st_tensors, "wide_residual_readout.read_logit", vec![p.num_streams], 0.3);
        for spec in &specs {
            let ap = format!("layers.{}", spec.attn_sublayer_idx);
            add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention_norm.weight"), vec![p.dim], 0.5);
            add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention_connection.reader.read_logit"), vec![p.num_streams], 0.3);
            add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention_connection.writer.write_logit"), vec![p.num_streams], 0.3);
            add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention_connection.writer.discount.retention_logit"), vec![p.num_streams], 0.5);
            match spec.mixer_kind {
                MixerKind::LinearGdp => {
                    let qd = p.gdp_n_heads * p.gdp_qk_dim;
                    let kd = p.gdp_n_heads * p.gdp_hh * p.gdp_qk_dim;
                    let vd = p.gdp_n_heads * p.gdp_hh * p.gdp_v_dim;
                    let od = p.gdp_n_heads * p.gdp_v_dim;
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wq.weight"), vec![qd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wk.weight"), vec![kd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wv.weight"), vec![vd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wo.weight"), vec![p.dim, od], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wo_gate.weight"), vec![od, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.w_decay.weight"), vec![p.gdp_n_heads, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.w_beta.weight"), vec![p.gdp_n_heads * p.gdp_hh, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.q_conv1d.weight"), vec![qd, p.gdp_conv_k], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.k_conv1d.weight"), vec![kd, p.gdp_conv_k], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.v_conv1d.weight"), vec![vd, p.gdp_conv_k], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.decay.A_log"), vec![p.gdp_n_heads], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.decay.dt_bias"), vec![p.gdp_n_heads], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.o_norm.weight"), vec![od], 0.5);
                }
                MixerKind::SparseMqa => {
                    let qd = p.n_heads * p.head_dim;
                    let kvd = p.n_kv_heads * p.head_dim;
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wq.weight"), vec![qd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wk.weight"), vec![kvd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wv.weight"), vec![kvd, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.wo.weight"), vec![p.dim, qd], 0.2);
                    if spec.has_indexer {
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.q_input_norm.weight"), vec![p.dim], 0.5);
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.q_input_norm.bias"), vec![p.dim], 0.1);
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.k_norm.weight"), vec![p.dsa_head_dim], 0.5);
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.k_norm.bias"), vec![p.dsa_head_dim], 0.1);
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.wq_b.weight"), vec![p.dsa_n_heads * p.dsa_head_dim, p.dim], 0.2);
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.wk.weight"), vec![p.dsa_head_dim, p.dim], 0.2);
                        add_bf16(&mut seed, &mut st_tensors, &format!("{ap}.attention.indexer.weights_proj.weight"), vec![p.dsa_n_heads, p.dim], 0.2);
                    }
                }
            }
            match spec.ffn_kind {
                FfnKind::None => {}
                FfnKind::Dense => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_norm.weight"), vec![p.dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_connection.reader.read_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_connection.writer.write_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), vec![p.num_streams], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn.ffn.w1.weight"), vec![p.hidden_dim, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn.ffn.w2.weight"), vec![p.dim, p.hidden_dim], 0.2);
                }
                FfnKind::Moe => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_norm.weight"), vec![p.dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_connection.reader.read_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_connection.writer.write_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), vec![p.num_streams], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.shortcut_moe_pre_norm.weight"), vec![p.dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.shortcut_moe_reader.read_logit"), vec![p.num_streams], 0.3);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.gate.weight"), vec![p.num_experts, p.dim], 0.3);
                    add_f32(&mut seed, &mut st_tensors, &format!("{fp}.router_biases"), vec![p.num_experts], 0.1);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.routed_expert_down_proj.weight"), vec![p.expert_latent_dim, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.routed_expert_norm.weight"), vec![p.expert_latent_dim], 0.5);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.routed_expert_up_proj.weight"), vec![p.dim, p.expert_latent_dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.shared_experts.w1.weight"), vec![p.shared_hidden_dim, p.dim], 0.2);
                    add_bf16(&mut seed, &mut st_tensors, &format!("{fp}.shared_experts.w2.weight"), vec![p.dim, p.shared_hidden_dim], 0.2);
                    for e in 0..p.num_experts {
                        let w1_sz = p.expert_hidden_dim * (p.expert_latent_dim / 2);
                        let s1_sz = p.expert_hidden_dim * (p.expert_latent_dim / 32);
                        let w2_sz = p.expert_latent_dim * (p.expert_hidden_dim / 2);
                        let s2_sz = p.expert_latent_dim * (p.expert_hidden_dim / 32);
                        let w1: Vec<u8> = (0..w1_sz).map(|i| (((i * 7 + e * 13) & 0x0f) | (((i * 3 + e * 5) & 0x0f) << 4)) as u8).collect();
                        let s1 = vec![123u8; s1_sz];
                        let w2: Vec<u8> = (0..w2_sz).map(|i| (((i * 11 + e * 3) & 0x0f) | (((i * 5 + e * 9) & 0x0f) << 4)) as u8).collect();
                        let s2 = vec![123u8; s2_sz];
                        st_tensors.push((format!("{fp}.experts.{e}.w1.weight"), "U8".to_string(), vec![p.expert_hidden_dim, p.expert_latent_dim / 2], w1));
                        st_tensors.push((format!("{fp}.experts.{e}.w1.weight_scale"), "U8".to_string(), vec![p.expert_hidden_dim, p.expert_latent_dim / 32], s1));
                        st_tensors.push((format!("{fp}.experts.{e}.w2.weight"), "U8".to_string(), vec![p.expert_latent_dim, p.expert_hidden_dim / 2], w2));
                        st_tensors.push((format!("{fp}.experts.{e}.w2.weight_scale"), "U8".to_string(), vec![p.expert_latent_dim, p.expert_hidden_dim / 32], s2));
                    }
                }
            }
        }
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = st_tensors.iter().map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.clone(), b.clone())).collect();
        let st_bytes = make_safetensors(&refs);
        let root = temp_dir("ml5_chunk_parity");
        let src = root.join("src");
        let dst = root.join("model.tensx");
        fs::create_dir_all(&src).unwrap();
        let params_json = json!({
            "dim": p.dim, "n_layers": pattern.len(), "head_dim": p.head_dim,
            "hidden_dim": p.hidden_dim, "n_heads": p.n_heads, "n_kv_heads": p.n_kv_heads,
            "norm_eps": p.norm_eps, "vocab_size": p.vocab_size, "nope": "nope",
            "dsa": {"topk": p.dsa_topk, "n_heads": p.dsa_n_heads, "head_dim": p.dsa_head_dim, "norm_eps": p.dsa_norm_eps, "sharing": sharing},
            "moe": {
                "num_experts": p.num_experts, "num_experts_per_tok": p.top_k,
                "routed_scale": p.routed_scale, "expert_hidden_dim": p.expert_hidden_dim,
                "num_shared_experts": 1, "expert_latent_dim": p.expert_latent_dim,
                "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true, "router_bias_space": "score"
            },
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": p.clamp_scale,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": p.gdp_n_heads, "n_v_heads": p.gdp_n_heads,
                "qk_head_dim": p.gdp_qk_dim, "v_head_dim": p.gdp_v_dim,
                "conv_kernel_size": p.gdp_conv_k, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": p.gdp_hh
            },
            "residual": {"wide_residual": {"num_residuals": p.num_streams, "wide_embedding": false, "retention": {"max_forget": p.max_forget}}}
        });
        fs::write(src.join("params.json"), serde_json::to_vec(&params_json).unwrap()).unwrap();
        fs::write(src.join("tekken.json"), synthetic_tekken_json(p.vocab_size)).unwrap();
        fs::write(src.join("consolidated.safetensors"), &st_bytes).unwrap();
        tensx_format::compiler::compile_model(&src, &dst, Some("ml5-chunk"), None, None).unwrap();

        let model = Mistral5TensxModel::load(&dst, 16, 4, true).unwrap();
        let toks = [1u32, 42, 7, 13];

        // 1-token sequential reference
        model.reset_state().unwrap();
        let mut seq_logits = Vec::new();
        for &tok in &toks {
            seq_logits = model.forward_token(tok).unwrap();
        }

        // 4-token chunked prefill
        model.reset_state().unwrap();
        let d = p.dim;
        let mut embs = Vec::with_capacity(toks.len() * d);
        for &tok in &toks {
            embs.extend_from_slice(&model.embed_host[tok as usize * d..(tok as usize + 1) * d]);
        }
        let chunk_logits = model.forward_chunk_inner(&embs, toks.len(), true).unwrap();
        let max_abs = seq_logits
            .iter()
            .zip(chunk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let seq_top = seq_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let chk_top = chunk_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!(max_abs < 0.05, "chunked prefill divergiu: max_abs={max_abs}");
        assert_eq!(seq_top, chk_top, "chunked prefill argmax divergiu");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn synthetic_mistral5_vision_cuda_encodes_image() {
        if CudaEngine::new(0).is_err() {
            eprintln!("SKIP: CUDA indisponível");
            return;
        }
        let d = 16usize;
        let inter = 32usize;
        let p_sz = 14usize;
        let m = 2usize;
        let th = 32usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add = |name: &str, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            let v = rand_vec(&mut seed, n, 0.15);
            tensors.push((name.to_string(), "BF16".to_string(), shape, bf16_bytes_from_f32(&v)));
        };
        add("vision_encoder.patch_conv.weight", vec![d, 3, p_sz, p_sz]);
        add("vision_encoder.ln_pre.weight", vec![d]);
        add("vision_encoder.transformer.layers.0.attention_norm.weight", vec![d]);
        add("vision_encoder.transformer.layers.0.attention.wq.weight", vec![d, d]);
        add("vision_encoder.transformer.layers.0.attention.wk.weight", vec![d, d]);
        add("vision_encoder.transformer.layers.0.attention.wv.weight", vec![d, d]);
        add("vision_encoder.transformer.layers.0.attention.wo.weight", vec![d, d]);
        add("vision_encoder.transformer.layers.0.ffn_norm.weight", vec![d]);
        add("vision_encoder.transformer.layers.0.feed_forward.w1.weight", vec![inter, d]);
        add("vision_encoder.transformer.layers.0.feed_forward.w2.weight", vec![d, inter]);
        add("vision_encoder.transformer.layers.0.feed_forward.w3.weight", vec![inter, d]);
        add("pre_mm_projector_norm.weight", vec![d]);
        add("patch_merger.merging_layer.weight", vec![d, d * m * m]);
        add("vision_language_adapter.w_in.weight", vec![th, d]);
        add("vision_language_adapter.w_out.weight", vec![th, th]);

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, dt, s, b)| (n.as_str(), dt.as_str(), s.clone(), b.clone()))
            .collect();
        let st_bytes = make_safetensors(&refs);

        let root = temp_dir("ml5_vis");
        let src = root.join("src");
        let dst = root.join("vis.tensx");
        fs::create_dir_all(&src).unwrap();
        let params = json!({
            "dim": th,
            "norm_eps": 1e-5,
            "vision_encoder": {
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "patch_size": p_sz,
                "max_image_size": 56,
                "spatial_merge_size": m,
                "num_channels": 3,
                "rope_theta": 10000.0,
                "projector_gelu_tanh_approximate": true
            }
        });
        let p_bytes = serde_json::to_vec(&params).unwrap();
        fs::write(src.join("params.json"), &p_bytes).unwrap();
        fs::write(src.join("consolidated.safetensors"), &st_bytes).unwrap();
        tensx_format::compiler::compile_model(&src, &dst, None, None, None).unwrap();

        let bundle = TensxBundle::open(&dst).unwrap();
        let vcfg = Mistral5VisionConfig::from_config_bytes(&p_bytes).unwrap().unwrap();
        vcfg.validate_bundle(&bundle).unwrap();
        let enc = Mistral5VisionEncoder::load(&bundle, vcfg).unwrap();

        let mut img = image::RgbImage::new(28, 28);
        for px in img.pixels_mut() {
            *px = image::Rgb([220, 30, 30]);
        }
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();

        let eng = CudaEngine::new(0).unwrap();
        let (free_before, _) = eng.mem_info().unwrap();
        let (embeds, mh, mw) = enc.encode_image_bytes_with_grid(&eng, &png).unwrap();
        let (free_after, _) = eng.mem_info().unwrap();
        assert_eq!((mh, mw), (1, 1));
        assert_eq!(embeds.len(), 1);
        assert_eq!(embeds[0].len(), th);
        assert!(embeds[0].iter().all(|&w| bf16_to_f32(w).is_finite()));
        assert!(free_before.saturating_sub(free_after) < 16 * 1024 * 1024);
        let _ = fs::remove_dir_all(&root);
    }
}

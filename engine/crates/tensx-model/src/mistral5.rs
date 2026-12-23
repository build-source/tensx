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
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tensx_cuda::mistral5::Mistral5CudaKernels;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf};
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

enum Bf16Weight {
    Gpu { buf: DeviceBuf, rows: usize, cols: usize },
    Host { bytes: Vec<u8>, rows: usize, cols: usize },
}

impl Bf16Weight {
    fn load(
        eng: &CudaEngine,
        bundle: &TensxBundle,
        name: &str,
        rows: usize,
        cols: usize,
        verify: bool,
        vram_budget: &mut usize,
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
        ensure!(
            bf16_bytes.len() == rows * cols * 2,
            "Tamanho inválido em {name}: {} != {}",
            bf16_bytes.len(),
            rows * cols * 2
        );
        if *vram_budget >= bf16_bytes.len() {
            let buf = eng.upload_bytes(&bf16_bytes)?;
            *vram_budget = vram_budget.saturating_sub(buf.bytes);
            Ok(Self::Gpu { buf, rows, cols })
        } else {
            Ok(Self::Host {
                bytes: bf16_bytes,
                rows,
                cols,
            })
        }
    }

    fn matvec_bf16(
        &self,
        eng: &CudaEngine,
        k: &Mistral5CudaKernels,
        x: CuDevicePtr,
        out: CuDevicePtr,
    ) -> Result<()> {
        match self {
            Self::Gpu { buf, rows, cols } => {
                k.bf16_matvec_bf16(eng, buf.ptr, x, out, *rows as i32, *cols as i32)
            }
            Self::Host { bytes, rows, cols } => {
                let tmp = eng.upload_bytes(bytes)?;
                let res = k.bf16_matvec_bf16(eng, tmp.ptr, x, out, *rows as i32, *cols as i32);
                eng.sync()?;
                res
            }
        }
    }

    fn matvec_f32(
        &self,
        eng: &CudaEngine,
        k: &Mistral5CudaKernels,
        x: CuDevicePtr,
        out: CuDevicePtr,
    ) -> Result<()> {
        match self {
            Self::Gpu { buf, rows, cols } => {
                k.bf16_matvec_f32(eng, buf.ptr, x, out, *rows as i32, *cols as i32)
            }
            Self::Host { bytes, rows, cols } => {
                let chunk_rows = ((64 * 1024 * 1024usize) / (cols * 2).max(1)).max(1).min(*rows);
                let mut r0 = 0usize;
                while r0 < *rows {
                    let nr = (r0 + chunk_rows).min(*rows) - r0;
                    let off_b = r0 * cols * 2;
                    let len_b = nr * cols * 2;
                    let tmp = eng.upload_bytes(&bytes[off_b..off_b + len_b])?;
                    k.bf16_matvec_f32(
                        eng,
                        tmp.ptr,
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

struct GpuExpertWeights {
    w1_w: DeviceBuf,
    w1_s: DeviceBuf,
    w2_w: DeviceBuf,
    w2_s: DeviceBuf,
}

struct Mistral5ExpertCache {
    capacity: usize,
    entries: HashMap<(usize, usize), GpuExpertWeights>,
    lru: Vec<(usize, usize)>,
    hits: u64,
    misses: u64,
}

impl Mistral5ExpertCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            lru: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn fetch_or_load<'a>(
        &'a mut self,
        eng: &CudaEngine,
        bundle: &TensxBundle,
        sublayer_idx: usize,
        expert_id: usize,
    ) -> Result<&'a GpuExpertWeights> {
        let key = (sublayer_idx, expert_id);
        if self.entries.contains_key(&key) {
            self.hits += 1;
            if let Some(pos) = self.lru.iter().position(|&k| k == key) {
                self.lru.remove(pos);
            }
            self.lru.push(key);
            return Ok(self.entries.get(&key).unwrap());
        }
        self.misses += 1;
        if self.capacity > 0 && self.entries.len() >= self.capacity {
            if let Some(old) = self.lru.first().copied() {
                self.lru.remove(0);
                self.entries.remove(&old);
            }
        }
        let fp = format!("layers.{sublayer_idx}.experts.{expert_id}");
        let w1_w_raw = bundle.read_raw_bytes(&format!("{fp}.w1.weight"), false)?;
        let w1_s_raw = bundle.read_raw_bytes(&format!("{fp}.w1.weight_scale"), false)?;
        let w2_w_raw = bundle.read_raw_bytes(&format!("{fp}.w2.weight"), false)?;
        let w2_s_raw = bundle.read_raw_bytes(&format!("{fp}.w2.weight_scale"), false)?;
        let ew = GpuExpertWeights {
            w1_w: eng.upload_bytes(&w1_w_raw.bytes)?,
            w1_s: eng.upload_bytes(&w1_s_raw.bytes)?,
            w2_w: eng.upload_bytes(&w2_w_raw.bytes)?,
            w2_s: eng.upload_bytes(&w2_s_raw.bytes)?,
        };
        self.lru.push(key);
        self.entries.insert(key, ew);
        Ok(self.entries.get(&key).unwrap())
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

struct Mistral5KvState {
    seq_len: usize,
    blocks: Vec<MixerState>,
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
    blocks: Vec<Mistral5Block>,
    expert_cache: Mutex<Mistral5ExpertCache>,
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

        let (free_vram, _total_vram) = eng.mem_info().unwrap_or((0, 0));
        // Reserve ~1.2 GiB headroom for expert cache, KV cache, and scratch buffers
        let mut vram_budget = free_vram.saturating_sub(1280 * 1024 * 1024);

        let d = cfg.dim;
        let embed_raw = bundle.read_raw_bytes("tok_embeddings.weight", verify_sha256)?;
        ensure!(embed_raw.dtype == "BF16", "tok_embeddings.weight exige BF16");
        let embed_host: Vec<u16> = embed_raw
            .bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        let final_norm = upload_bf16_vec(&eng, &bundle, "norm.weight", verify_sha256)?;
        let final_read_logit =
            upload_bf16_vec(&eng, &bundle, "wide_residual_readout.read_logit", verify_sha256)?;
        let lm_head = Bf16Weight::load(
            &eng,
            &bundle,
            "output.weight",
            cfg.vocab_size,
            d,
            verify_sha256,
            &mut vram_budget,
        )?;

        let mut blocks = Vec::with_capacity(specs.len());
        let mut state_blocks = Vec::with_capacity(specs.len());
        let eff_max_seq = max_seq.max(1).min(cfg.max_context());

        for spec in &specs {
            let ap = format!("layers.{}", spec.attn_sublayer_idx);
            let attn_norm = upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention_norm.weight"), verify_sha256)?;
            let attn_conn = WideConnGpu {
                read_logit: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention_connection.reader.read_logit"), verify_sha256)?,
                write_logit: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention_connection.writer.write_logit"), verify_sha256)?,
                retention_logit: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention_connection.writer.discount.retention_logit"), verify_sha256)?,
            };

            let mixer = match spec.mixer_kind {
                MixerKind::LinearGdp => {
                    let g = &cfg.gdp;
                    let qd = g.n_qk_heads * g.qk_head_dim;
                    let kd = g.n_qk_heads * g.num_householder * g.qk_head_dim;
                    let vd = g.n_v_heads * g.num_householder * g.v_head_dim;
                    let od = g.n_v_heads * g.v_head_dim;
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

                    MixerWeights::Gdp {
                        wq: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wq.weight"), qd, d, verify_sha256, &mut vram_budget)?,
                        wk: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wk.weight"), kd, d, verify_sha256, &mut vram_budget)?,
                        wv: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wv.weight"), vd, d, verify_sha256, &mut vram_budget)?,
                        wo: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wo.weight"), d, od, verify_sha256, &mut vram_budget)?,
                        wo_gate: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wo_gate.weight"), od, d, verify_sha256, &mut vram_budget)?,
                        w_decay: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.w_decay.weight"), g.n_v_heads, d, verify_sha256, &mut vram_budget)?,
                        w_beta: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.w_beta.weight"), g.n_v_heads * g.num_householder, d, verify_sha256, &mut vram_budget)?,
                        q_conv: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.q_conv1d.weight"), verify_sha256)?,
                        k_conv: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.k_conv1d.weight"), verify_sha256)?,
                        v_conv: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.v_conv1d.weight"), verify_sha256)?,
                        a_log: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.decay.A_log"), verify_sha256)?,
                        dt_bias: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.decay.dt_bias"), verify_sha256)?,
                        o_norm: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.o_norm.weight"), verify_sha256)?,
                    }
                }
                MixerKind::SparseMqa => {
                    let qd = cfg.n_heads * cfg.head_dim;
                    let kvd = cfg.n_kv_heads * cfg.head_dim;
                    let k_cache = eng.alloc(eff_max_seq * kvd * 2)?;
                    let v_cache = eng.alloc(eff_max_seq * kvd * 2)?;
                    eng.zero_buf(&k_cache)?;
                    eng.zero_buf(&v_cache)?;

                    let (indexer, idx_k_cache) = if spec.has_indexer {
                        let dsa = cfg.dsa.as_ref().unwrap();
                        let ikc = eng.alloc(eff_max_seq * dsa.head_dim * 2)?;
                        eng.zero_buf(&ikc)?;
                        let iw = IndexerWeights {
                            q_input_norm_w: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.indexer.q_input_norm.weight"), verify_sha256)?,
                            q_input_norm_b: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.indexer.q_input_norm.bias"), verify_sha256)?,
                            k_norm_w: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.indexer.k_norm.weight"), verify_sha256)?,
                            k_norm_b: upload_bf16_vec(&eng, &bundle, &format!("{ap}.attention.indexer.k_norm.bias"), verify_sha256)?,
                            wq_b: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.indexer.wq_b.weight"), dsa.n_heads * dsa.head_dim, d, verify_sha256, &mut vram_budget)?,
                            wk: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.indexer.wk.weight"), dsa.head_dim, d, verify_sha256, &mut vram_budget)?,
                            weights_proj: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.indexer.weights_proj.weight"), dsa.n_heads, d, verify_sha256, &mut vram_budget)?,
                        };
                        (Some(iw), Some(ikc))
                    } else {
                        (None, None)
                    };
                    state_blocks.push(MixerState::SparseMqa {
                        k_cache,
                        v_cache,
                        idx_k_cache,
                    });

                    MixerWeights::SparseMqa {
                        wq: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wq.weight"), qd, d, verify_sha256, &mut vram_budget)?,
                        wk: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wk.weight"), kvd, d, verify_sha256, &mut vram_budget)?,
                        wv: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wv.weight"), kvd, d, verify_sha256, &mut vram_budget)?,
                        wo: Bf16Weight::load(&eng, &bundle, &format!("{ap}.attention.wo.weight"), d, qd, verify_sha256, &mut vram_budget)?,
                        indexer,
                    }
                }
            };

            let ffn = match spec.ffn_kind {
                FfnKind::None => FfnWeights::None,
                FfnKind::Dense => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    FfnWeights::Dense {
                        ffn_norm: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_norm.weight"), verify_sha256)?,
                        conn: WideConnGpu {
                            read_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_connection.reader.read_logit"), verify_sha256)?,
                            write_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_connection.writer.write_logit"), verify_sha256)?,
                            retention_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), verify_sha256)?,
                        },
                        w1: Bf16Weight::load(&eng, &bundle, &format!("{fp}.ffn.ffn.w1.weight"), cfg.hidden_dim, d, verify_sha256, &mut vram_budget)?,
                        w2: Bf16Weight::load(&eng, &bundle, &format!("{fp}.ffn.ffn.w2.weight"), d, cfg.hidden_dim, verify_sha256, &mut vram_budget)?,
                    }
                }
                FfnKind::Moe => {
                    let fp = format!("layers.{}", spec.ffn_sublayer_idx.unwrap());
                    let m = &cfg.moe;
                    let ld = m.expert_latent_dim;
                    let sh = m.expert_hidden_dim * m.num_shared_experts;
                    FfnWeights::Moe {
                        ffn_norm: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_norm.weight"), verify_sha256)?,
                        conn: WideConnGpu {
                            read_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_connection.reader.read_logit"), verify_sha256)?,
                            write_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_connection.writer.write_logit"), verify_sha256)?,
                            retention_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.ffn_connection.writer.discount.retention_logit"), verify_sha256)?,
                        },
                        shortcut_norm: upload_bf16_vec(&eng, &bundle, &format!("{fp}.shortcut_moe_pre_norm.weight"), verify_sha256)?,
                        shortcut_read_logit: upload_bf16_vec(&eng, &bundle, &format!("{fp}.shortcut_moe_reader.read_logit"), verify_sha256)?,
                        gate: Bf16Weight::load(&eng, &bundle, &format!("{fp}.gate.weight"), m.num_experts, d, verify_sha256, &mut vram_budget)?,
                        router_biases: read_f32_vec(&bundle, &format!("{fp}.router_biases"), verify_sha256)?,
                        down_proj: Bf16Weight::load(&eng, &bundle, &format!("{fp}.routed_expert_down_proj.weight"), ld, d, verify_sha256, &mut vram_budget)?,
                        latent_norm: upload_bf16_vec(&eng, &bundle, &format!("{fp}.routed_expert_norm.weight"), verify_sha256)?,
                        up_proj: Bf16Weight::load(&eng, &bundle, &format!("{fp}.routed_expert_up_proj.weight"), d, ld, verify_sha256, &mut vram_budget)?,
                        shared_w1: Bf16Weight::load(&eng, &bundle, &format!("{fp}.shared_experts.w1.weight"), sh, d, verify_sha256, &mut vram_budget)?,
                        shared_w2: Bf16Weight::load(&eng, &bundle, &format!("{fp}.shared_experts.w2.weight"), d, sh, verify_sha256, &mut vram_budget)?,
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

        let (free_after, _) = eng.mem_info().unwrap_or((free_vram, _total_vram));
        let weight_vram_bytes = free_vram.saturating_sub(free_after);

        let vision_cfg = Mistral5VisionConfig::from_config_bytes(&cfg_bytes)?
            .filter(|_| bundle.segment("vision_encoder.patch_conv.weight").is_some());

        let auto_slots = if expert_cache_slots > 0 {
            expert_cache_slots
        } else {
            let per_exp = (cfg.moe.expert_hidden_dim * cfg.moe.expert_latent_dim / 2
                + cfg.moe.expert_hidden_dim * cfg.moe.expert_latent_dim / 32)
                * 2;
            let avail = free_after.saturating_sub(512 * 1024 * 1024);
            (avail / per_exp.max(1)).clamp(8, 256)
        };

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
            blocks,
            expert_cache: Mutex::new(Mistral5ExpertCache::new(auto_slots)),
            state: Mutex::new(Mistral5KvState {
                seq_len: 0,
                blocks: state_blocks,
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
        (c.hits, c.misses)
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
        self.eng.bind_current_thread()?;
        let cfg = &self.cfg;
        let k = &self.kernels;
        let d = cfg.dim;
        let ns = cfg.residual.wide_residual.num_residuals;
        let max_forget = cfg.residual.wide_residual.retention.max_forget;
        let eps = cfg.norm_eps;
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

        ensure!(emb_bf16.len() == d, "Embedding com dimensão inválida");

        let emb_gpu = self.eng.upload_u16(emb_bf16)?;
        let streams = self.eng.alloc(ns * d * 4)?;
        k.init_wide_streams(&self.eng, emb_gpu.ptr, streams.ptr, 1, ns as i32, d as i32)?;

        let attn_in = self.eng.alloc(d * 2)?;
        let shortcut = self.eng.alloc(d * 2)?;
        let attn_out = self.eng.alloc(d * 2)?;
        let ffn_in = self.eng.alloc(d * 2)?;
        let ffn_out = self.eng.alloc(d * 2)?;
        let routed_out = self.eng.alloc(d * 2)?;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let pos = st.seq_len;
        ensure!(pos < self.max_seq, "Contexto excedeu max_seq={}", self.max_seq);

        let lb = cfg.gdp.decay.as_ref().and_then(|d| d.lower_bound);

        for (bi, blk) in self.blocks.iter().enumerate() {
            k.wide_read_rmsnorm(
                &self.eng,
                streams.ptr,
                blk.attn_conn.read_logit.ptr,
                blk.attn_norm.ptr,
                attn_in.ptr,
                1,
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
                    streams.ptr,
                    shortcut_read_logit.ptr,
                    shortcut_norm.ptr,
                    shortcut.ptr,
                    1,
                    ns as i32,
                    d as i32,
                    eps,
                )?;
            }

            match (&blk.mixer, &mut st.blocks[bi]) {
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

                    let q_raw = self.eng.alloc(qd * 2)?;
                    let k_raw = self.eng.alloc(kd * 2)?;
                    let v_raw = self.eng.alloc(vd * 2)?;
                    let q_c = self.eng.alloc(qd * 2)?;
                    let k_c = self.eng.alloc(kd * 2)?;
                    let v_c = self.eng.alloc(vd * 2)?;
                    let gate_b = self.eng.alloc(od * 2)?;
                    let decay_b = self.eng.alloc(g.n_v_heads * 2)?;
                    let beta_b = self.eng.alloc(g.n_v_heads * g.num_householder * 2)?;
                    let y_b = self.eng.alloc(od * 2)?;
                    let yn_b = self.eng.alloc(od * 2)?;

                    wq.matvec_bf16(&self.eng, k, attn_in.ptr, q_raw.ptr)?;
                    wk.matvec_bf16(&self.eng, k, attn_in.ptr, k_raw.ptr)?;
                    wv.matvec_bf16(&self.eng, k, attn_in.ptr, v_raw.ptr)?;
                    wo_gate.matvec_bf16(&self.eng, k, attn_in.ptr, gate_b.ptr)?;
                    w_decay.matvec_bf16(&self.eng, k, attn_in.ptr, decay_b.ptr)?;
                    w_beta.matvec_bf16(&self.eng, k, attn_in.ptr, beta_b.ptr)?;

                    k.causal_conv1d_step(&self.eng, q_raw.ptr, conv_q.ptr, q_conv.ptr, q_c.ptr, qd as i32, g.conv_kernel_size as i32, 1, 1)?;
                    k.causal_conv1d_step(&self.eng, k_raw.ptr, conv_k.ptr, k_conv.ptr, k_c.ptr, kd as i32, g.conv_kernel_size as i32, 1, 1)?;
                    k.causal_conv1d_step(&self.eng, v_raw.ptr, conv_v.ptr, v_conv.ptr, v_c.ptr, vd as i32, g.conv_kernel_size as i32, 1, 1)?;

                    k.gdp_step(
                        &self.eng,
                        q_c.ptr, k_c.ptr, v_c.ptr, decay_b.ptr, beta_b.ptr,
                        a_log.ptr, dt_bias.ptr, ssm.ptr, y_b.ptr,
                        g.n_v_heads as i32, g.qk_head_dim as i32, g.v_head_dim as i32,
                        g.num_householder as i32, lb,
                    )?;
                    // norm_before_gate = False: RMSNorm(y * silu(gate)) * o_norm.weight
                    k.rmsnorm_gated_before(
                        &self.eng, y_b.ptr, gate_b.ptr, o_norm.ptr, yn_b.ptr,
                        g.n_v_heads as i32, g.n_v_heads as i32, g.v_head_dim as i32, eps,
                    )?;
                    wo.matvec_bf16(&self.eng, k, yn_b.ptr, attn_out.ptr)?;
                }
                (
                    MixerWeights::SparseMqa { wq, wk, wv, wo, indexer },
                    MixerState::SparseMqa { k_cache, v_cache, idx_k_cache },
                ) => {
                    let qd = cfg.n_heads * cfg.head_dim;
                    let kvd = cfg.n_kv_heads * cfg.head_dim;
                    let q_b = self.eng.alloc(qd * 2)?;
                    let k_b = self.eng.alloc(kvd * 2)?;
                    let v_b = self.eng.alloc(kvd * 2)?;
                    let ao_b = self.eng.alloc(qd * 2)?;

                    wq.matvec_bf16(&self.eng, k, attn_in.ptr, q_b.ptr)?;
                    wk.matvec_bf16(&self.eng, k, attn_in.ptr, k_b.ptr)?;
                    wv.matvec_bf16(&self.eng, k, attn_in.ptr, v_b.ptr)?;

                    let kv_off = (pos * kvd * 2) as u64;
                    k.copy_bf16(&self.eng, k_cache.ptr + kv_off, k_b.ptr, kvd as i32)?;
                    k.copy_bf16(&self.eng, v_cache.ptr + kv_off, v_b.ptr, kvd as i32)?;
                    let cur_len = pos + 1;

                    let mut topk_buf: Option<DeviceBuf> = None;
                    let n_sel = if let (Some(iw), Some(ikc), Some(dsa)) =
                        (indexer.as_ref(), idx_k_cache.as_ref(), cfg.dsa.as_ref())
                    {
                        let q_in = self.eng.alloc(d * 2)?;
                        let q_idx = self.eng.alloc(dsa.n_heads * dsa.head_dim * 2)?;
                        let k_raw = self.eng.alloc(dsa.head_dim * 2)?;
                        let k_idx = self.eng.alloc(dsa.head_dim * 2)?;
                        let w_idx = self.eng.alloc(dsa.n_heads * 2)?;

                        k.layernorm(&self.eng, attn_in.ptr, iw.q_input_norm_w.ptr, iw.q_input_norm_b.ptr, q_in.ptr, 1, d as i32, dsa.norm_eps)?;
                        iw.wq_b.matvec_bf16(&self.eng, k, q_in.ptr, q_idx.ptr)?;
                        iw.wk.matvec_bf16(&self.eng, k, attn_in.ptr, k_raw.ptr)?;
                        k.layernorm(&self.eng, k_raw.ptr, iw.k_norm_w.ptr, iw.k_norm_b.ptr, k_idx.ptr, 1, dsa.head_dim as i32, dsa.norm_eps)?;
                        iw.weights_proj.matvec_bf16(&self.eng, k, attn_in.ptr, w_idx.ptr)?;
                        k.copy_bf16(&self.eng, ikc.ptr + (pos * dsa.head_dim * 2) as u64, k_idx.ptr, dsa.head_dim as i32)?;

                        if cur_len <= dsa.topk {
                            cur_len
                        } else {
                            let scores_gpu = self.eng.alloc(cur_len * 4)?;
                            let ws = 1.0f32 / ((dsa.n_heads * dsa.head_dim) as f32).sqrt();
                            k.indexer_score(
                                &self.eng, q_idx.ptr, ikc.ptr, w_idx.ptr, scores_gpu.ptr,
                                cur_len as i32, dsa.n_heads as i32, dsa.head_dim as i32, ws,
                            )?;
                            self.eng.sync()?;
                            let scores_host = self.eng.download_f32(&scores_gpu, cur_len)?;
                            let mut idxs: Vec<usize> = (0..cur_len).collect();
                            idxs.sort_by(|&a, &b| scores_host[b].total_cmp(&scores_host[a]).then_with(|| a.cmp(&b)));
                            idxs.truncate(dsa.topk);
                            idxs.sort_unstable();
                            let i32_bytes: Vec<u8> = idxs.iter().flat_map(|&i| (i as i32).to_le_bytes()).collect();
                            topk_buf = Some(self.eng.upload_bytes(&i32_bytes)?);
                            dsa.topk
                        }
                    } else {
                        cur_len
                    };

                    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    let topk_ptr = topk_buf.as_ref().map(|b| b.ptr).unwrap_or(0);
                    k.sparse_mqa(
                        &self.eng, q_b.ptr, k_cache.ptr, v_cache.ptr, topk_ptr, ao_b.ptr,
                        cfg.n_heads as i32, cfg.n_kv_heads as i32, cfg.head_dim as i32,
                        n_sel as i32, scale,
                    )?;
                    wo.matvec_bf16(&self.eng, k, ao_b.ptr, attn_out.ptr)?;
                }
                _ => unreachable!(),
            }

            k.wide_write(
                &self.eng,
                streams.ptr,
                attn_out.ptr,
                0,
                blk.attn_conn.write_logit.ptr,
                blk.attn_conn.retention_logit.ptr,
                max_forget,
                1,
                ns as i32,
                d as i32,
            )?;

            match &blk.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense { ffn_norm, conn, w1, w2 } => {
                    k.wide_read_rmsnorm(
                        &self.eng, streams.ptr, conn.read_logit.ptr, ffn_norm.ptr, ffn_in.ptr,
                        1, ns as i32, d as i32, eps,
                    )?;
                    let h1 = self.eng.alloc(cfg.hidden_dim * 2)?;
                    w1.matvec_bf16(&self.eng, k, ffn_in.ptr, h1.ptr)?;
                    k.clamped_relu2(&self.eng, h1.ptr, cfg.hidden_dim as i32, clamp_scale)?;
                    w2.matvec_bf16(&self.eng, k, h1.ptr, ffn_out.ptr)?;
                    k.wide_write(
                        &self.eng, streams.ptr, ffn_out.ptr, 0,
                        conn.write_logit.ptr, conn.retention_logit.ptr, max_forget,
                        1, ns as i32, d as i32,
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
                        &self.eng, streams.ptr, conn.read_logit.ptr, ffn_norm.ptr, ffn_in.ptr,
                        1, ns as i32, d as i32, eps,
                    )?;

                    // Route using pre-attention shortcut
                    let r_logits_gpu = self.eng.alloc(m.num_experts * 4)?;
                    gate.matvec_f32(&self.eng, k, shortcut.ptr, r_logits_gpu.ptr)?;
                    self.eng.sync()?;
                    let r_logits = self.eng.download_f32(&r_logits_gpu, m.num_experts)?;
                    let chosen = crate::mistral5_reference::route_sigmoid_bias(
                        &r_logits,
                        router_biases,
                        m.num_experts_per_tok,
                        m.routed_scale,
                    );

                    let latent = self.eng.alloc(ld * 2)?;
                    down_proj.matvec_bf16(&self.eng, k, shortcut.ptr, latent.ptr)?;
                    let routed_latent = self.eng.alloc(ld * 2)?;
                    self.eng.zero_buf(&routed_latent)?;
                    let eh_buf = self.eng.alloc(eh * 2)?;
                    let eo_buf = self.eng.alloc(ld * 2)?;

                    let sub_idx = blk.spec.ffn_sublayer_idx.unwrap();
                    {
                        let mut cache = self.expert_cache.lock().unwrap_or_else(|e| e.into_inner());
                        for (eid, ew) in chosen {
                            let w = cache.fetch_or_load(&self.eng, &self.bundle, sub_idx, eid)?;
                            k.fp4_matvec(&self.eng, w.w1_w.ptr, w.w1_s.ptr, latent.ptr, eh_buf.ptr, eh as i32, ld as i32)?;
                            k.clamped_relu2(&self.eng, eh_buf.ptr, eh as i32, clamp_scale)?;
                            k.fp4_matvec(&self.eng, w.w2_w.ptr, w.w2_s.ptr, eh_buf.ptr, eo_buf.ptr, ld as i32, eh as i32)?;
                            k.weighted_add(&self.eng, routed_latent.ptr, eo_buf.ptr, ew, ld as i32)?;
                        }
                    }

                    let routed_norm = self.eng.alloc(ld * 2)?;
                    k.rmsnorm(&self.eng, routed_latent.ptr, latent_norm.ptr, routed_norm.ptr, 1, ld as i32, eps)?;
                    up_proj.matvec_bf16(&self.eng, k, routed_norm.ptr, routed_out.ptr)?;

                    // Shared expert on post-attention ffn_in
                    let sh_buf = self.eng.alloc(sh * 2)?;
                    shared_w1.matvec_bf16(&self.eng, k, ffn_in.ptr, sh_buf.ptr)?;
                    k.clamped_relu2(&self.eng, sh_buf.ptr, sh as i32, clamp_scale)?;
                    shared_w2.matvec_bf16(&self.eng, k, sh_buf.ptr, ffn_out.ptr)?;

                    k.wide_write(
                        &self.eng, streams.ptr, routed_out.ptr, ffn_out.ptr,
                        conn.write_logit.ptr, conn.retention_logit.ptr, max_forget,
                        1, ns as i32, d as i32,
                    )?;
                }
            }
        }

        st.seq_len += 1;

        let final_h = self.eng.alloc(d * 2)?;
        k.wide_read_rmsnorm(
            &self.eng,
            streams.ptr,
            self.final_read_logit.ptr,
            self.final_norm.ptr,
            final_h.ptr,
            1,
            ns as i32,
            d as i32,
            eps,
        )?;
        let logits_gpu = self.eng.alloc(cfg.vocab_size * 4)?;
        self.lm_head.matvec_f32(&self.eng, k, final_h.ptr, logits_gpu.ptr)?;
        self.eng.sync()?;
        self.eng.download_f32(&logits_gpu, cfg.vocab_size)
    }

    pub fn forward_token(&self, token_id: u32) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        let tid = token_id as usize;
        ensure!(tid < self.cfg.vocab_size, "Token ID fora do vocabulário: {tid}");
        let emb = &self.embed_host[tid * d..(tid + 1) * d];
        self.forward_embedding(emb)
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

        let img_tok = self.image_token_id();
        let mut vis_idx = 0usize;
        let mut logits = Vec::new();
        for (i, &tid) in prompt_ids.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            if let Some(ve) = vision_embeds {
                if tid == img_tok && vis_idx < ve.len() {
                    logits = self.forward_embedding(&ve[vis_idx])?;
                    vis_idx += 1;
                } else {
                    logits = self.forward_token(tid)?;
                }
            } else {
                logits = self.forward_token(tid)?;
            }
            if let Some(p) = progress {
                p.done.store(i + 1, Ordering::Relaxed);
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

        for &tok in &[1u32, 42, 7, 13] {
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
        let (hits, misses) = model.expert_cache_stats();
        assert!(hits + misses > 0);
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

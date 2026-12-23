//! Motor nativo Qwen4-35B-A3B (`qwen4_moe`) em Rust + CUDA sobre `.tensx` (BF16 100% sem perdas).
//!
//! Arquitetura híbrida otimizada para GPU 12 GiB (RTX 4070) + 125 GiB RAM:
//! - Pesos densos compartilhados (DeltaNet 30x, QSA 10x, Hyper-Connections, Shared Experts,
//!   Roteadores, PLE proj, lm_head) 100% residentes na VRAM em formato compactado WXE1 (~3,1 GiB).
//! - Tabela N-gram / PLE (~20B params, 128 shards) 100% em RAM via `mmap`/WXE1 (0 bytes de VRAM,
//!   lookup O(1) de 16 cabeças × 128 BF16 em ~20 µs na CPU).
//! - Especialistas MoE (40 camadas × 256 especialistas) com cache LRU em VRAM (~5–6 GiB ≈ 1.200+
//!   especialistas quentes em WXE1) + carregamento sob demanda direto do `.tensx` em RAM (0 SSD!).

use crate::GenerationResult;
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use tensx_cuda::{CuDevicePtr, CudaEngine, CudaGraphExec, DeviceBuf, MoeExpertViews, MoeSelection, PinnedBuf, Wxe1GpuTensor, Wxe1GpuView};
use tensx_format::{TensxBundle, Wxe1FrameIndex, Wxe1Parts};

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4RootConfig {
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4RopeParams {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
}

fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_partial_rotary() -> f32 {
    0.25
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub layer_types: Vec<String>,
    // Linear attention (Gated DeltaNet)
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    #[serde(default)]
    pub output_gate_type: Option<String>,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    // PLE / N-gram
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    pub split_ngram_parts: usize,
    // RoPE & EOS
    pub rope_parameters: Qwen4RopeParams,
    pub eos_token_id: serde_json::Value,
}

impl Qwen4TextConfig {
    pub fn eos_ids(&self) -> Vec<u32> {
        let mut ids = match &self.eos_token_id {
            serde_json::Value::Number(n) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
            serde_json::Value::Array(arr) => {
                arr.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()
            }
            _ => vec![248044],
        };
        // `<|im_end|>` no vocabulário Qwen4 = 248046 (parada de turno de chat!)
        if !ids.contains(&248046) {
            ids.push(248046);
        }
        ids
    }

    pub fn primary_eos(&self) -> u32 {
        self.eos_ids().first().copied().unwrap_or(248044)
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.rope_parameters.partial_rotary_factor).round() as usize
    }
}

/// Peso linear unificado: usa WXE1 fundido na GPU sempre que `cols % 256 == 0` e codec == `exponent3`,
/// ou cai automaticamente em BF16 bruto + cuBLAS (`rows=1..4` ou tensores `raw`).
pub enum Qwen4Linear {
    Wxe1(Wxe1GpuTensor),
    Raw { buf: DeviceBuf, rows: usize, cols: usize },
}

impl Qwen4Linear {
    pub fn load(bundle: &TensxBundle, eng: &CudaEngine, name: &str, verify: bool) -> Result<Self> {
        let seg = bundle
            .segment(name)
            .ok_or_else(|| anyhow!("Tensor '{}' ausente no pacote", name))?;
        let shape = seg.shape.as_ref().ok_or_else(|| anyhow!("Shape ausente em {}", name))?;
        if shape.len() != 2 {
            bail!("Esperado tensor 2D em {}, obtido {:?}", name, shape);
        }
        let (rows, cols) = (shape[0], shape[1]);
        if seg.codec == "exponent3" && cols % 256 == 0 {
            let parts = bundle.read_wxe1(name, verify)?;
            Ok(Self::Wxe1(eng.upload_wxe1(&parts)?))
        } else {
            let raw = bundle.read_raw_bytes(name, verify)?;
            let buf = eng.upload_bytes(&raw.bytes)?;
            Ok(Self::Raw { buf, rows, cols })
        }
    }

    pub fn nbytes(&self) -> usize {
        match self {
            Self::Wxe1(w) => w.nbytes(),
            Self::Raw { buf, .. } => buf.bytes,
        }
    }

    pub fn matvec(&self, eng: &CudaEngine, x_ptr: CuDevicePtr, out_ptr: CuDevicePtr) -> Result<()> {
        match self {
            Self::Wxe1(w) => w.matvec(eng, x_ptr, out_ptr),
            Self::Raw { buf, rows, cols } => {
                eng.bf16_gemm_nt(x_ptr, buf.ptr, out_ptr, 1, *rows as i32, *cols as i32)
            }
        }
    }

    pub fn matmul_batch(&self, eng: &CudaEngine, x_ptr: CuDevicePtr, out_ptr: CuDevicePtr, t: usize) -> Result<()> {
        if t == 1 {
            return self.matvec(eng, x_ptr, out_ptr);
        }
        match self {
            Self::Wxe1(w) => w.matmul_small_batch(eng, x_ptr, out_ptr, t),
            Self::Raw { buf, rows, cols } => {
                eng.bf16_gemm_nt(x_ptr, buf.ptr, out_ptr, t as i32, *rows as i32, *cols as i32)
            }
        }
    }
}

/// Tabela de hashing N-gram (PLE) 100% em RAM via `mmap`/WXE1 (0 VRAM!).
pub struct Qwen4NGramTable {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub eos_id: u64,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub rows_per_shard: usize,
    pub shard_indices: Vec<Wxe1FrameIndex>,
    pub shard_raw_names: Vec<Option<String>>,
}

impl Qwen4NGramTable {
    /// Carrega metadados e índices de frame dos 128 shards N-gram direto do `.tensx`.
    pub fn load(bundle: &TensxBundle, cfg: &Qwen4TextConfig, layer_idx: usize) -> Result<Self> {
        let prefix = format!("model.language_model.layers.{}.ple.ple_embedding", layer_idx);
        let read_i64_vec = |suffix: &str| -> Result<Vec<i64>> {
            let raw = bundle.read_raw_bytes(&format!("{}.{}", prefix, suffix), false)?;
            Ok(raw
                .bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let layer_multipliers = read_i64_vec("layer_multipliers")?;
        let head_vocab_sizes = read_i64_vec("ngram_heads_vocab_sizes")?;
        let head_offsets = read_i64_vec("ngram_heads_offsets")?;

        let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / ngram_heads;

        let mut shard_indices = Vec::with_capacity(cfg.split_ngram_parts);
        let mut shard_raw_names = Vec::with_capacity(cfg.split_ngram_parts);
        let mut rows_per_shard = 0usize;

        for s in 0..cfg.split_ngram_parts {
            let tname = format!("{}.ngram_embedding.shard_{}.weight", prefix, s);
            let seg = bundle
                .segment(&tname)
                .ok_or_else(|| anyhow!("Shard N-gram ausente: {}", tname))?;
            let sh = seg.shape.as_ref().ok_or_else(|| anyhow!("Shape ausente em {}", tname))?;
            if s == 0 {
                rows_per_shard = sh[0];
            }
            if seg.codec == "exponent3" {
                shard_indices.push(bundle.index_wxe1_frames(&tname)?);
                shard_raw_names.push(None);
            } else {
                shard_indices.push(Wxe1FrameIndex {
                    shard_idx: 0,
                    shape: sh.clone(),
                    table: [0; 7],
                    total_elems: 0,
                    frames: Vec::new(),
                });
                shard_raw_names.push(Some(tname));
            }
        }

        Ok(Self {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            head_dim,
            eos_id: cfg.primary_eos() as u64,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            rows_per_shard,
            shard_indices,
            shard_raw_names,
        })
    }

    /// Calcula os `ngram_heads` (= 16) IDs de linha globais para o último token de `ctx_window`
    /// (onde `ctx_window` tem os últimos `ngram_size` tokens terminando no token atual, preenchidos com `eos_id`).
    /// Fórmula 100% idêntica ao `Qwen4MoeTextNGramEmbedding.forward` do Transformers.
    pub fn compute_row_ids(
        ctx_window: &[u64],
        eos_id: u64,
        ngram_size: usize,
        heads_per_ngram: usize,
        multipliers: &[i64],
        head_vocab_sizes: &[i64],
        head_offsets: &[i64],
    ) -> Vec<usize> {
        // `_shift_right_ignore_eos` para o último elemento da janela de tamanho `ngram_size`:
        // Se algum token entre o atual (pos = L-1) e pos-shift (inclusive excluindo o atual para shift>0)
        // for EOS, o token deslocado vira `eos_id`!
        let l = ctx_window.len();
        let mut shifted = vec![eos_id as i64; ngram_size];
        shifted[0] = ctx_window[l - 1] as i64;
        for shift in 1..ngram_size {
            if shift < l {
                // Verifica se houve EOS em qualquer posição anterior dentro do segmento (l - 1 - shift .. l - 1)
                let mut blocked = false;
                for k in (l - shift)..l {
                    if ctx_window[k - 1] == eos_id {
                        blocked = true;
                        break;
                    }
                }
                if !blocked {
                    shifted[shift] = ctx_window[l - 1 - shift] as i64;
                }
            }
        }

        let mut out = Vec::with_capacity((ngram_size - 1) * heads_per_ngram);
        for ngram in 2..=ngram_size {
            let start_h = (ngram - 2) * heads_per_ngram;
            let end_h = start_h + heads_per_ngram;
            let mut mixed = shifted[0].wrapping_mul(multipliers[0]);
            for pos in 1..ngram {
                mixed ^= shifted[pos].wrapping_mul(multipliers[pos]);
            }
            for h in start_h..end_h {
                let rem = mixed.rem_euclid(head_vocab_sizes[h]);
                out.push((rem + head_offsets[h]) as usize);
            }
        }
        out
    }

    /// Extrai o vetor PLE completo (`2048` BF16 = 16 cabeças × 128 BF16) direto do `.tensx` em RAM.
    pub fn lookup_bf16(&self, bundle: &TensxBundle, ctx_window: &[u64]) -> Result<Vec<u16>> {
        let row_ids = Self::compute_row_ids(
            ctx_window,
            self.eos_id,
            self.ngram_size,
            self.heads_per_ngram,
            &self.layer_multipliers,
            &self.head_vocab_sizes,
            &self.head_offsets,
        );
        let mut out = Vec::with_capacity(row_ids.len() * self.head_dim);
        for row_id in row_ids {
            let s = row_id / self.rows_per_shard;
            let local_row = row_id % self.rows_per_shard;
            if let Some(raw_name) = &self.shard_raw_names[s] {
                let &(si, ei) = bundle.tensors.get(raw_name).unwrap();
                let seg = &bundle.shards[si].manifest.segments[ei];
                let base = seg.offset.unwrap() as usize + local_row * self.head_dim * 2;
                let slice = &bundle.shards[si].mmap[base..base + self.head_dim * 2];
                for ch in slice.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
            } else {
                let words = bundle.decode_wxe1_slice_bf16(
                    &self.shard_indices[s],
                    local_row * self.head_dim,
                    self.head_dim,
                )?;
                out.extend_from_slice(&words);
            }
        }
        Ok(out)
    }
}

const EXPERT_SLOT_STRIDE: usize = 4_700_000; // 4,48 MiB contíguos por especialista (gate_up + down WXE1)
const MAX_PINNED_RAM_EXPERTS: usize = 11_000; // Pina 100% dos 10.496 especialistas (~44,5 GiB nos 125 GiB de RAM!)
pub(crate) const MAX_BATCH: usize = 64;       // Prefill acelerado em lotes de até 64 tokens!
pub(crate) const MAX_DECODE_BATCH: usize = 4; // Verificação MTP (1 confirmado + até 3 rascunhos)
pub(crate) const MAX_DMA_STAGING_SLOTS: usize = 32; // Anel fixo enxuto de PinnedBufs para fallback pageable
pub(crate) const PREFILL_BYPASS_SLOTS: usize = 16;  // Janela circular dedicada para misses m==1 em prefill grande (anti-thrashing LRU)

#[inline]
fn align128(x: usize) -> usize {
    (x + 127) & !127
}

#[derive(Debug, Clone, Copy)]
struct Wxe1Offsets {
    rows: usize,
    cols: usize,
    common: usize,
    codes: usize,
    escapes: usize,
    table: usize,
    offsets: usize,
}

impl Wxe1Offsets {
    #[inline]
    fn to_view(&self, base: CuDevicePtr) -> Wxe1GpuView {
        Wxe1GpuView {
            rows: self.rows,
            cols: self.cols,
            common: base + self.common as u64,
            codes: base + self.codes as u64,
            escapes: base + self.escapes as u64,
            table: base + self.table as u64,
            offsets: base + self.offsets as u64,
        }
    }
}

/// Especialista empacotado em 1 único bloco contíguo em RAM (preferencialmente Pinned para DMA zero-copy).
enum ExpertRamBlob {
    Pinned { slab: Arc<PinnedBuf>, offset: usize, len: usize },
    OwnedPinned { buf: PinnedBuf, len: usize },
    Pageable(Vec<u8>),
}

/// Cada região é escrita uma única vez e permanece imutável enquanto estiver no cache.
/// Os especialistas mantêm uma referência ao slab durante as transferências DMA.
struct PinnedExpertPool {
    slab: Option<Arc<PinnedBuf>>,
    next: usize,
    unavailable: bool,
}

impl PinnedExpertPool {
    const SLOTS: usize = 32;

    fn new() -> Self {
        Self { slab: None, next: Self::SLOTS, unavailable: false }
    }

    fn store(&mut self, eng: &CudaEngine, data: &[u8]) -> Result<(Arc<PinnedBuf>, usize)> {
        if data.len() > EXPERT_SLOT_STRIDE || self.unavailable {
            bail!("Pool pinned indisponível");
        }
        if self.next == Self::SLOTS {
            match eng.alloc_pinned(Self::SLOTS * EXPERT_SLOT_STRIDE) {
                Ok(slab) => self.slab = Some(Arc::new(slab)),
                Err(e) => {
                    self.unavailable = true;
                    return Err(e);
                }
            }
            self.next = 0;
        }
        let slab = self.slab.as_ref().unwrap();
        let offset = self.next * EXPERT_SLOT_STRIDE;
        // Os slots nunca são reutilizados. Nenhuma outra referência lê esta região ainda.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), slab.ptr.add(offset), data.len()) };
        self.next += 1;
        Ok((Arc::clone(slab), offset))
    }
}

struct PackedExpertCpu {
    blob: ExpertRamBlob,
    gu: Wxe1Offsets,
    dn: Wxe1Offsets,
}

impl PackedExpertCpu {
    fn pack_pageable(gu: &Wxe1Parts, dn: &Wxe1Parts) -> Result<Self> {
        let mut blob = Vec::with_capacity(4_550_000);
        let push_part = |blob: &mut Vec<u8>, p: &Wxe1Parts| -> Wxe1Offsets {
            let push_slice = |b: &mut Vec<u8>, s: &[u8]| -> usize {
                let off = align128(b.len());
                b.resize(off, 0);
                b.extend_from_slice(s);
                off
            };
            let common = push_slice(blob, &p.common);
            let codes = push_slice(blob, &p.codes);
            let escapes = push_slice(blob, &p.escapes);
            let table = push_slice(blob, &p.table);
            let off_bytes = unsafe {
                std::slice::from_raw_parts(p.offsets.as_ptr() as *const u8, p.offsets.len() * 4)
            };
            let offsets = push_slice(blob, off_bytes);
            Wxe1Offsets {
                rows: p.shape[0],
                cols: p.shape[1],
                common,
                codes,
                escapes,
                table,
                offsets,
            }
        };
        let gu_off = push_part(&mut blob, gu);
        let dn_off = push_part(&mut blob, dn);
        if blob.len() > EXPERT_SLOT_STRIDE {
            bail!(
                "Especialista empacotado ({} bytes) excedeu EXPERT_SLOT_STRIDE ({})",
                blob.len(),
                EXPERT_SLOT_STRIDE
            );
        }
        Ok(Self {
            blob: ExpertRamBlob::Pageable(blob),
            gu: gu_off,
            dn: dn_off,
        })
    }

    fn promote_to_pinned(&mut self, eng: &CudaEngine, pool: &mut PinnedExpertPool) -> Result<()> {
        if let ExpertRamBlob::Pageable(vec) = &self.blob {
            let len = vec.len();
            self.blob = match pool.store(eng, vec) {
                Ok((slab, offset)) => ExpertRamBlob::Pinned { slab, offset, len },
                Err(_) => {
                    // Uma alocação grande pode falhar mesmo quando o especialista individual cabe.
                    let mut buf = eng.alloc_pinned(len)?;
                    buf.as_mut_slice()[..len].copy_from_slice(vec);
                    ExpertRamBlob::OwnedPinned { buf, len }
                }
            };
        }
        Ok(())
    }
}

/// Cache LRU verdadeiro em Slab Pool contíguo na VRAM (ZERO cuMemAlloc/cuMemFree em runtime)
/// + Cache L2 em RAM O(1) (125 GiB) + Janela bypass anti-thrashing + Anel fixo de 32 PinnedBufs para DMA PCIe 4.0!
struct SlotLruIndex {
    used: std::collections::BTreeSet<(u64, usize)>,
    free: std::collections::BTreeSet<usize>,
}

impl SlotLruIndex {
    fn new(cap: usize) -> Self {
        Self { used: Default::default(), free: (0..cap).collect() }
    }

    fn touch(&mut self, slot: usize, previous: Option<u64>, clock: u64) {
        if let Some(previous) = previous {
            self.used.remove(&(previous, slot));
        } else {
            self.free.remove(&slot);
        }
        self.used.insert((clock, slot));
    }

    fn select(&self, lo: usize, hi: usize, protected: &[usize], chosen: &[usize]) -> usize {
        let eligible = |s: usize| !protected.contains(&s) && !chosen.contains(&s);
        self.free.range(lo..hi).copied().find(|&s| eligible(s))
            .or_else(|| self.used.iter().map(|&(_, s)| s)
                .find(|&s| s >= lo && s < hi && eligible(s)))
            .unwrap_or(lo)
    }
}

#[cfg(test)]
mod slot_lru_index_tests {
    use super::SlotLruIndex;

    #[test]
    fn indexed_selection_matches_scan_with_partitions_and_ties() {
        let cap = 71;
        let mut index = SlotLruIndex::new(cap);
        let mut timestamps = vec![None; cap];
        let mut seed = 19u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for step in 0..20_000 {
            let lo = random() % cap;
            let hi = lo + 1 + random() % (cap - lo);
            let protected = [random() % cap, random() % cap, random() % cap];
            let chosen = [random() % cap];
            let eligible = |s: usize| !protected.contains(&s) && !chosen.contains(&s);
            let expected = (lo..hi).filter(|&s| eligible(s) && timestamps[s].is_none()).next()
                .or_else(|| (lo..hi).filter(|&s| eligible(s))
                    .min_by_key(|&s| (timestamps[s].unwrap(), s)))
                .unwrap_or(lo);
            assert_eq!(index.select(lo, hi, &protected, &chosen), expected);
            let slot = random() % cap;
            // Relógios iguais exercitam o desempate por slot.
            let clock = (step / 4) as u64;
            index.touch(slot, timestamps[slot], clock);
            timestamps[slot] = Some(clock);
        }
    }
}

pub struct ExpertLruCache {
    pub capacity: usize,
    pub num_experts: usize,
    pub mtp_layer_idx: usize,
    pub mtp_start_slot: usize,
    pub bypass_start_slot: usize,
    pub bypass_end_slot: usize,
    bypass_cursor: usize,
    pub gate_up_idx: Vec<Wxe1FrameIndex>,
    pub down_idx: Vec<Wxe1FrameIndex>,
    pub inter_size: usize,
    pub hidden_size: usize,
    slab: DeviceBuf,
    staging: Vec<PinnedBuf>,
    staging_ev: Vec<Option<usize>>,
    staging_cursor: usize,
    dma_ev_cursor: usize,
    key_to_slot: HashMap<(usize, usize), (usize, Wxe1Offsets, Wxe1Offsets)>,
    // Tabelas só existem para camadas integralmente residentes.
    resident_tables: HashMap<usize, (Vec<usize>, DeviceBuf)>,
    slot_key: Vec<Option<(usize, usize)>>,
    slot_last_used: Vec<u64>,
    // Índice LRU por (relógio, slot), com desempate idêntico à varredura.
    lru_index: Option<SlotLruIndex>,
    // Frequência com envelhecimento, opcional para comparar com LRU.
    frequencies: Option<Vec<u16>>,
    frequency_accesses: usize,
    ram_cache: Vec<Option<PackedExpertCpu>>,
    pinned_pool: PinnedExpertPool,
    ram_cache_count: usize,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub ram_hits: u64,
    pub cold_extract_ms: f64,
    pub dma_copy_ms: f64,
    pub(crate) router_profile: bool,
    router_wait_ms: f64,
    router_reads: u64,
}

const VRAM_HEADROOM_BYTES: usize = 896 * 1024 * 1024;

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
    (avail / slot_bytes).min(cap).max(8)
}

impl ExpertLruCache {
    pub fn new(bundle: &TensxBundle, eng: &CudaEngine, cfg: &Qwen4TextConfig, capacity: usize) -> Result<Self> {
        let cap = capacity.max(8);
        let mut gate_up_idx = Vec::with_capacity(cfg.num_hidden_layers + 1);
        let mut down_idx = Vec::with_capacity(cfg.num_hidden_layers + 1);
        for l in 0..cfg.num_hidden_layers {
            let gu = format!("model.language_model.layers.{}.mlp.experts.gate_up_proj", l);
            let dn = format!("model.language_model.layers.{}.mlp.experts.down_proj", l);
            gate_up_idx.push(bundle.index_wxe1_frames(&gu)?);
            down_idx.push(bundle.index_wxe1_frames(&dn)?);
        }
        // Camada 40 = MTP (`mtp.layers.0.mlp.experts.*`) se presente no pacote!
        let has_mtp = bundle.segment("mtp.layers.0.mlp.experts.gate_up_proj").is_some();
        if has_mtp {
            gate_up_idx.push(bundle.index_wxe1_frames("mtp.layers.0.mlp.experts.gate_up_proj")?);
            down_idx.push(bundle.index_wxe1_frames("mtp.layers.0.mlp.experts.down_proj")?);
        }
        // Isola 24 slots exclusivos no final do slab para a camada MTP (evita despejar especialistas quentes do backbone!)
        let mtp_start_slot = if has_mtp && cap >= 256 { cap - 24 } else { 0 };
        let backbone_end = if mtp_start_slot > 0 { mtp_start_slot } else { cap };
        // Isola 16 slots circulares no final da faixa backbone (logo antes do MTP) para misses m==1 em prefill grande!
        let (bypass_start_slot, bypass_end_slot) = if cap >= 256 {
            (backbone_end - PREFILL_BYPASS_SLOTS, backbone_end)
        } else {
            (backbone_end, backbone_end)
        };
        let slab = eng.alloc(cap * EXPERT_SLOT_STRIDE)?;
        let mut staging = Vec::with_capacity(MAX_DMA_STAGING_SLOTS);
        for _ in 0..MAX_DMA_STAGING_SLOTS {
            staging.push(eng.alloc_pinned(EXPERT_SLOT_STRIDE)?);
        }
        let total_ram_slots = gate_up_idx.len() * cfg.num_experts;
        let mut ram_cache = Vec::with_capacity(total_ram_slots);
        ram_cache.resize_with(total_ram_slots, || None);
        Ok(Self {
            capacity: cap,
            num_experts: cfg.num_experts,
            mtp_layer_idx: cfg.num_hidden_layers,
            mtp_start_slot,
            bypass_start_slot,
            bypass_end_slot,
            bypass_cursor: 0,
            gate_up_idx,
            down_idx,
            inter_size: cfg.moe_intermediate_size,
            hidden_size: cfg.hidden_size,
            slab,
            staging,
            staging_ev: vec![None; MAX_DMA_STAGING_SLOTS],
            staging_cursor: 0,
            dma_ev_cursor: 0,
            key_to_slot: HashMap::with_capacity(cap),
            resident_tables: HashMap::new(),
            slot_key: vec![None; cap],
            slot_last_used: vec![0; cap],
            lru_index: if std::env::var("TENSX_MOE_LRU_INDEX").as_deref() == Ok("1") {
                Some(SlotLruIndex::new(cap))
            } else {
                None
            },
            frequencies: if std::env::var("TENSX_MOE_CACHE").as_deref() == Ok("1") {
                Some(vec![0; total_ram_slots])
            } else { None },
            frequency_accesses: 0,
            ram_cache,
            pinned_pool: PinnedExpertPool::new(),
            ram_cache_count: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            ram_hits: 0,
            cold_extract_ms: 0.0,
            dma_copy_ms: 0.0,
            router_profile: std::env::var("TENSX_MOE_PROFILE").as_deref() == Ok("1"),
            router_wait_ms: 0.0,
            router_reads: 0,
        })
    }

    pub(crate) fn record_router_wait(&mut self, start: Option<Instant>) {
        if let Some(start) = start {
            self.router_wait_ms += start.elapsed().as_secs_f64() * 1000.0;
            self.router_reads += 1;
        }
    }

    #[inline]
    fn ram_idx(&self, layer: usize, eid: usize) -> usize {
        layer * self.num_experts + eid
    }

    #[inline]
    fn insert_ram_cache(&mut self, layer: usize, eid: usize, p: PackedExpertCpu) {
        let idx = self.ram_idx(layer, eid);
        if self.ram_cache[idx].is_none() {
            self.ram_cache_count += 1;
        }
        self.ram_cache[idx] = Some(p);
    }

    /// Pré-aquece todos os especialistas MoE (40 camadas + MTP) em paralelo com `rayon` para RAM,
    /// promovendo até `MAX_PINNED_RAM_EXPERTS` uniformemente distribuídos por camada para `PinnedBuf`
    /// (zerando `cold_extract` desde o 1º token!).
    pub fn prewarm_ram(&mut self, bundle: &TensxBundle, eng: &CudaEngine, num_experts: usize) -> Result<(usize, usize, f64)> {
        let t0 = Instant::now();
        let n_layers = self.gate_up_idx.len();
        let pin_per_layer = (MAX_PINNED_RAM_EXPERTS / n_layers.max(1)).min(num_experts);
        let gu_elems = 2 * self.inter_size * self.hidden_size;
        let dn_elems = self.hidden_size * self.inter_size;
        let inter = self.inter_size;
        let hidden = self.hidden_size;
        let mut total_loaded = 0usize;
        let mut total_pinned = 0usize;
        let mut pin_ok = true;

        for l in 0..n_layers {
            let gu_idx = &self.gate_up_idx[l];
            let dn_idx = &self.down_idx[l];
            let packed_layer: Vec<(usize, PackedExpertCpu)> = (0..num_experts)
                .into_par_iter()
                .map(|eid| -> Result<(usize, PackedExpertCpu)> {
                    let gu_parts = bundle.read_wxe1_slice(gu_idx, eid * gu_elems, gu_elems, vec![2 * inter, hidden])?;
                    let dn_parts = bundle.read_wxe1_slice(dn_idx, eid * dn_elems, dn_elems, vec![hidden, inter])?;
                    Ok((eid, PackedExpertCpu::pack_pageable(&gu_parts, &dn_parts)?))
                })
                .collect::<Result<Vec<_>>>()?;

            for (eid, mut p) in packed_layer {
                if pin_ok && eid < pin_per_layer && total_pinned < MAX_PINNED_RAM_EXPERTS {
                    if p.promote_to_pinned(eng, &mut self.pinned_pool).is_ok() {
                        total_pinned += 1;
                    } else {
                        pin_ok = false;
                    }
                }
                self.insert_ram_cache(l, eid, p);
                total_loaded += 1;
            }
            if (l + 1) % 10 == 0 || l + 1 == n_layers {
                eprintln!(
                    "[tensx-prewarm] {}/{} camadas em RAM ({} especialistas, {} pinned, {:.1}s)",
                    l + 1,
                    n_layers,
                    total_loaded,
                    total_pinned,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        Ok((total_loaded, total_pinned, t0.elapsed().as_secs_f64()))
    }

    #[inline]
    fn slot_ptr(&self, slot: usize) -> CuDevicePtr {
        self.slab.ptr + (slot * EXPERT_SLOT_STRIDE) as u64
    }

    #[inline]
    fn slot_range_for_layer(&self, layer: usize) -> (usize, usize) {
        if self.mtp_start_slot > 0 && layer == self.mtp_layer_idx {
            (self.mtp_start_slot, self.capacity)
        } else {
            (0, self.bypass_start_slot)
        }
    }

    #[inline]
    pub fn bypass_slot_count(&self) -> usize {
        self.bypass_end_slot - self.bypass_start_slot
    }

    #[inline]
    pub fn main_lru_capacity(&self, layer: usize) -> usize {
        let (lo, hi) = self.slot_range_for_layer(layer);
        hi - lo
    }

    pub fn main_lru_available(&self, layer: usize, protected_slots: &[usize]) -> usize {
        let (lo, hi) = self.slot_range_for_layer(layer);
        let protected_in_range = protected_slots.iter().filter(|&&s| s >= lo && s < hi).count();
        (hi - lo).saturating_sub(protected_in_range)
    }

    pub fn bypass_available(&self, protected_slots: &[usize]) -> usize {
        let lo = self.bypass_start_slot;
        let hi = self.bypass_end_slot;
        if lo >= hi {
            return 0;
        }
        let protected_in_range = protected_slots.iter().filter(|&&s| s >= lo && s < hi).count();
        (hi - lo).saturating_sub(protected_in_range)
    }

    fn record_frequency(&mut self, layer: usize, eid: usize) {
        let idx = self.ram_idx(layer, eid);
        if let Some(freq) = self.frequencies.as_mut() {
            freq[idx] = freq[idx].saturating_add(1);
            self.frequency_accesses += 1;
            if self.frequency_accesses >= 16_384 {
                for f in freq.iter_mut() { *f >>= 1; }
                self.frequency_accesses = 0;
            }
        }
    }

    fn eviction_score(&self, slot: usize) -> (u16, u64) {
        let frequency = self.frequencies.as_ref().and_then(|f| {
            self.slot_key[slot].map(|(layer, eid)| f[self.ram_idx(layer, eid)])
        }).unwrap_or(0);
        (frequency, self.slot_last_used[slot])
    }

    fn touch_slot(&mut self, slot: usize) {
        let previous = self.slot_key[slot].map(|_| self.slot_last_used[slot]);
        if let Some(index) = self.lru_index.as_mut() {
            index.touch(slot, previous, self.clock);
        }
        self.slot_last_used[slot] = self.clock;
    }

    fn indexed_lru_slot(&self, lo: usize, hi: usize, protected: &[usize], chosen: &[usize]) -> usize {
        if let Some(index) = &self.lru_index {
            return index.select(lo, hi, protected, chosen);
        }
        let eligible = |s: usize| !protected.contains(&s) && !chosen.contains(&s);
        (lo..hi).filter(|&s| eligible(s) && self.slot_key[s].is_none()).next()
            .or_else(|| (lo..hi).filter(|&s| eligible(s))
                .min_by_key(|&s| (self.slot_last_used[s], s)))
            .unwrap_or(lo)
    }

    /// Retorna uma tabela de descritores apenas quando toda a camada está residente.
    /// O snapshot de slots impede usar descritores antigos após uma expulsão do LRU.
    fn resident_table(&mut self, eng: &CudaEngine, layer: usize) -> Result<Option<CuDevicePtr>> {
        let mut slots = Vec::with_capacity(self.num_experts);
        let mut views = Vec::with_capacity(self.num_experts);
        for eid in 0..self.num_experts {
            let Some(&(slot, gu, dn)) = self.key_to_slot.get(&(layer, eid)) else {
                self.resident_tables.remove(&layer);
                return Ok(None);
            };
            slots.push(slot);
            let base = self.slot_ptr(slot);
            views.push(MoeExpertViews::new(gu.to_view(base), dn.to_view(base), eid));
        }
        let changed = self.resident_tables.get(&layer).map_or(true, |(old, _)| *old != slots);
        if changed {
            // Os descritores são inteiramente u64 e têm o mesmo layout da estrutura CUDA.
            let bytes = unsafe {
                std::slice::from_raw_parts(views.as_ptr() as *const u8, views.len() * std::mem::size_of::<MoeExpertViews>())
            };
            let table = eng.upload_bytes(bytes)?;
            self.resident_tables.insert(layer, (slots.clone(), table));
        }
        // Sem ler os índices da GPU, conservamos a camada inteira como recentemente usada.
        self.clock += 1;
        for slot in slots {
            self.touch_slot(slot);
        }
        self.hits += 8;
        Ok(self.resident_tables.get(&layer).map(|(_, buf)| buf.ptr))
    }

    /// Tenta obter um especialista já residente na VRAM (atualizando o relógio LRU e retornando o slot).
    pub fn try_get_hit_with_slot(&mut self, layer: usize, expert_id: usize) -> Option<(usize, Wxe1GpuView, Wxe1GpuView)> {
        let key = (layer, expert_id);
        if let Some(&(slot, gu_off, dn_off)) = self.key_to_slot.get(&key) {
            self.clock += 1;
            self.touch_slot(slot);
            self.hits += 1;
            self.record_frequency(layer, expert_id);
            let base = self.slot_ptr(slot);
            return Some((slot, gu_off.to_view(base), dn_off.to_view(base)));
        }
        None
    }

    /// Tenta obter um especialista já residente na VRAM (atualizando o relógio LRU).
    pub fn try_get_hit(&mut self, layer: usize, expert_id: usize) -> Option<(Wxe1GpuView, Wxe1GpuView)> {
        self.try_get_hit_with_slot(layer, expert_id).map(|(_, gu, dn)| (gu, dn))
    }

    /// Carrega misses em paralelo usando `dma_stream` dedicado + CUDA Events para sobrepor PCIe 4.0 DMA
    /// com computação dos HITS e dos misses anteriores! Retorna `(gu_view, dn_view, dma_event_idx)`.
    /// Quando `use_bypass` é true e há janela bypass configurada, usa os `PREFILL_BYPASS_SLOTS` circulares
    /// sem despejar especialistas quentes da área principal do LRU!
    pub fn load_misses_on_dma(
        &mut self,
        bundle: &TensxBundle,
        eng: &CudaEngine,
        layer: usize,
        miss_experts: &[usize],
        protected_slots: &[usize],
        use_bypass: bool,
    ) -> Result<Vec<(Wxe1GpuView, Wxe1GpuView, usize)>> {
        if miss_experts.is_empty() {
            return Ok(Vec::new());
        }
        // 1. Extrai em paralelo com rayon apenas os que não estão no cache L2 em RAM (lookup O(1))
        let mut cold: Vec<usize> = Vec::new();
        for &e in miss_experts {
            if self.ram_cache[self.ram_idx(layer, e)].is_none() {
                cold.push(e);
            }
        }
        if !cold.is_empty() {
            let tc = Instant::now();
            let gu_idx = &self.gate_up_idx[layer];
            let dn_idx = &self.down_idx[layer];
            let gu_elems = 2 * self.inter_size * self.hidden_size;
            let dn_elems = self.hidden_size * self.inter_size;
            let inter = self.inter_size;
            let hidden = self.hidden_size;
            let packed_list: Vec<(usize, PackedExpertCpu)> = cold
                .par_iter()
                .map(|&eid| -> Result<(usize, PackedExpertCpu)> {
                    let gu_parts = bundle.read_wxe1_slice(gu_idx, eid * gu_elems, gu_elems, vec![2 * inter, hidden])?;
                    let dn_parts = bundle.read_wxe1_slice(dn_idx, eid * dn_elems, dn_elems, vec![hidden, inter])?;
                    Ok((eid, PackedExpertCpu::pack_pageable(&gu_parts, &dn_parts)?))
                })
                .collect::<Result<Vec<_>>>()?;
            for (eid, mut p) in packed_list {
                if self.ram_cache_count < MAX_PINNED_RAM_EXPERTS {
                    let _ = p.promote_to_pinned(eng, &mut self.pinned_pool);
                }
                self.insert_ram_cache(layer, eid, p);
            }
            self.cold_extract_ms += tc.elapsed().as_secs_f64() * 1000.0;
        }

        // 2. Enfileira DMA no `dma_stream` dedicado (respeitando `protected_slots`, `batch_chosen` e ring `staging`)
        let (slot_lo, slot_hi) = self.slot_range_for_layer(layer);
        let bypass_len = self.bypass_end_slot - self.bypass_start_slot;
        let do_bypass = use_bypass && bypass_len > 0 && layer != self.mtp_layer_idx;
        let td = Instant::now();
        let mut views = Vec::with_capacity(miss_experts.len());
        let mut batch_chosen: Vec<usize> = Vec::with_capacity(miss_experts.len());
        for &eid in miss_experts {
            let key = (layer, eid);
            if cold.is_empty() || !cold.contains(&eid) {
                self.ram_hits += 1;
            }
            self.misses += 1;

            let chosen = if do_bypass {
                let mut found = None;
                for _ in 0..bypass_len {
                    let s = self.bypass_start_slot + (self.bypass_cursor % bypass_len);
                    self.bypass_cursor = self.bypass_cursor.wrapping_add(1);
                    if !protected_slots.contains(&s) && !batch_chosen.contains(&s) {
                        found = Some(s);
                        break;
                    }
                }
                if let Some(s) = found {
                    s
                } else {
                    // Fallback defensivo caso todos os slots bypass estejam protegidos
                    let mut c = slot_lo;
                    let mut best_ts = u64::MAX;
                    for s in slot_lo..slot_hi {
                        if protected_slots.contains(&s) || batch_chosen.contains(&s) {
                            continue;
                        }
                        if self.slot_key[s].is_none() {
                            c = s;
                            break;
                        }
                        if self.slot_last_used[s] < best_ts {
                            best_ts = self.slot_last_used[s];
                            c = s;
                        }
                    }
                    c
                }
            } else if self.frequencies.is_none() {
                self.indexed_lru_slot(slot_lo, slot_hi, protected_slots, &batch_chosen)
            } else {
                // Encontra primeiro slot livre ou o slot LRU na partição principal (nunca despejando hits nem misses deste lote!)
                let mut c = slot_lo;
                let mut best = (u16::MAX, u64::MAX);
                for s in slot_lo..slot_hi {
                    if protected_slots.contains(&s) || batch_chosen.contains(&s) {
                        continue;
                    }
                    if self.slot_key[s].is_none() {
                        c = s;
                        break;
                    }
                    let score = self.eviction_score(s);
                    if score < best {
                        best = score;
                        c = s;
                    }
                }
                c
            };
            batch_chosen.push(chosen);
            if let Some(old_k) = self.slot_key[chosen] {
                self.key_to_slot.remove(&old_k);
            }

            let ev_idx = self.dma_ev_cursor;
            self.dma_ev_cursor = (self.dma_ev_cursor + 1) % 256;

            let dst = self.slot_ptr(chosen);
            let ridx = self.ram_idx(layer, eid);
            let (gu_off, dn_off) = {
                let packed = self.ram_cache[ridx].as_ref().unwrap();
                let gu_off = packed.gu;
                let dn_off = packed.dn;
                match &packed.blob {
                    ExpertRamBlob::Pinned { slab, offset, len } => {
                        eng.copy_htod_on_dma(dst, unsafe { slab.ptr.add(*offset) }, *len, ev_idx)?;
                    }
                    ExpertRamBlob::OwnedPinned { buf, len } => {
                        eng.copy_htod_on_dma(dst, buf.ptr, *len, ev_idx)?;
                    }
                    ExpertRamBlob::Pageable(vec) => {
                        let len = vec.len();
                        let stg_idx = self.staging_cursor % self.staging.len();
                        self.staging_cursor = self.staging_cursor.wrapping_add(1);
                        if let Some(prev_ev) = self.staging_ev[stg_idx] {
                            eng.wait_dma_event_host(prev_ev)?;
                        }
                        let stage = &mut self.staging[stg_idx];
                        stage.as_mut_slice()[..len].copy_from_slice(vec);
                        eng.copy_htod_on_dma(dst, stage.ptr, len, ev_idx)?;
                        self.staging_ev[stg_idx] = Some(ev_idx);
                    }
                }
                (gu_off, dn_off)
            };

            self.clock += 1;
            self.touch_slot(chosen);
            self.slot_key[chosen] = Some(key);
            self.key_to_slot.insert(key, (chosen, gu_off, dn_off));
            self.record_frequency(layer, eid);
            views.push((gu_off.to_view(dst), dn_off.to_view(dst), ev_idx));
        }
        self.dma_copy_ms += td.elapsed().as_secs_f64() * 1000.0;
        Ok(views)
    }

    /// Prepara em paralelo (`rayon`) os especialistas que deram miss e ainda não estão no cache L2 em RAM,
    /// depois faz DMA assíncrono via `PinnedBuf` para slots LRU pré-alocados (ZERO cuMemAlloc/cuMemFree!).
    pub fn load_misses_batch(
        &mut self,
        bundle: &TensxBundle,
        eng: &CudaEngine,
        layer: usize,
        miss_experts: &[usize],
    ) -> Result<Vec<(Wxe1GpuView, Wxe1GpuView)>> {
        if miss_experts.is_empty() {
            return Ok(Vec::new());
        }
        // 1. Extrai em paralelo com rayon apenas os que não estão no cache L2 em RAM (lookup O(1))
        let mut cold: Vec<usize> = Vec::new();
        for &e in miss_experts {
            if self.ram_cache[self.ram_idx(layer, e)].is_none() {
                cold.push(e);
            }
        }
        if !cold.is_empty() {
            let tc = Instant::now();
            let gu_idx = &self.gate_up_idx[layer];
            let dn_idx = &self.down_idx[layer];
            let gu_elems = 2 * self.inter_size * self.hidden_size;
            let dn_elems = self.hidden_size * self.inter_size;
            let inter = self.inter_size;
            let hidden = self.hidden_size;
            let packed_list: Vec<(usize, PackedExpertCpu)> = cold
                .par_iter()
                .map(|&eid| -> Result<(usize, PackedExpertCpu)> {
                    let gu_parts = bundle.read_wxe1_slice(gu_idx, eid * gu_elems, gu_elems, vec![2 * inter, hidden])?;
                    let dn_parts = bundle.read_wxe1_slice(dn_idx, eid * dn_elems, dn_elems, vec![hidden, inter])?;
                    Ok((eid, PackedExpertCpu::pack_pageable(&gu_parts, &dn_parts)?))
                })
                .collect::<Result<Vec<_>>>()?;
            for (eid, mut p) in packed_list {
                if self.ram_cache_count < MAX_PINNED_RAM_EXPERTS {
                    let _ = p.promote_to_pinned(eng, &mut self.pinned_pool);
                }
                self.insert_ram_cache(layer, eid, p);
            }
            self.cold_extract_ms += tc.elapsed().as_secs_f64() * 1000.0;
        }

        // 2. Sobe cada miss via PinnedBuf + 1 único cuMemcpyHtoDAsync para o slot LRU despejado
        let (slot_lo, slot_hi) = self.slot_range_for_layer(layer);
        let td = Instant::now();
        let mut views = Vec::with_capacity(miss_experts.len());
        for (mi, &eid) in miss_experts.iter().enumerate() {
            let key = (layer, eid);
            if cold.is_empty() || !cold.contains(&eid) {
                self.ram_hits += 1;
            }
            self.misses += 1;

            // Encontra primeiro slot livre ou o slot com menor `slot_last_used` (verdadeiro LRU)
            let chosen = self.indexed_lru_slot(slot_lo, slot_hi, &[], &[]);
            if let Some(old_k) = self.slot_key[chosen] {
                self.key_to_slot.remove(&old_k);
            }

            let dst = self.slot_ptr(chosen);
            let ridx = self.ram_idx(layer, eid);
            let (gu_off, dn_off) = {
                let packed = self.ram_cache[ridx].as_ref().unwrap();
                let gu_off = packed.gu;
                let dn_off = packed.dn;
                match &packed.blob {
                    ExpertRamBlob::Pinned { slab, offset, len } => {
                        // ZERO-COPY DMA direto da RAM page-locked para a VRAM (sem memcpy CPU!)
                        eng.copy_htod_async(dst, unsafe { slab.ptr.add(*offset) }, *len)?;
                    }
                    ExpertRamBlob::OwnedPinned { buf, len } => {
                        eng.copy_htod_async(dst, buf.ptr, *len)?;
                    }
                    ExpertRamBlob::Pageable(vec) => {
                        let len = vec.len();
                        if mi >= self.staging.len() {
                            eng.sync()?;
                        }
                        let stg_idx = mi % self.staging.len();
                        let stage = &mut self.staging[stg_idx];
                        stage.as_mut_slice()[..len].copy_from_slice(vec);
                        eng.copy_htod_async(dst, stage.ptr, len)?;
                    }
                }
                (gu_off, dn_off)
            };

            self.clock += 1;
            self.touch_slot(chosen);
            self.slot_key[chosen] = Some(key);
            self.key_to_slot.insert(key, (chosen, gu_off, dn_off));
            views.push((gu_off.to_view(dst), dn_off.to_view(dst)));
        }
        self.dma_copy_ms += td.elapsed().as_secs_f64() * 1000.0;
        Ok(views)
    }

    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            self.hits as f64 / tot as f64
        }
    }
}

pub(crate) struct HyperConnWeights {
    pub(crate) hc_norm: DeviceBuf,
    pub(crate) down: Qwen4Linear,
    pub(crate) up: Qwen4Linear,
    pub(crate) inject: Option<Qwen4Linear>,
}

impl HyperConnWeights {
    pub(crate) fn load(bundle: &TensxBundle, eng: &CudaEngine, prefix: &str, with_inject: bool, verify: bool) -> Result<Self> {
        let hc_norm = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.hc_norm.weight", prefix), verify)?.bytes)?;
        let down = Qwen4Linear::load(bundle, eng, &format!("{}.input_mix_weight_down.weight", prefix), verify)?;
        let up = Qwen4Linear::load(bundle, eng, &format!("{}.input_mix_weight_up.weight", prefix), verify)?;
        let inject = if with_inject {
            Some(Qwen4Linear::load(bundle, eng, &format!("{}.block_inject_weight.weight", prefix), verify)?)
        } else {
            None
        };
        Ok(Self { hc_norm, down, up, inject })
    }

    pub(crate) fn nbytes(&self) -> usize {
        self.hc_norm.bytes + self.down.nbytes() + self.up.nbytes() + self.inject.as_ref().map(|x| x.nbytes()).unwrap_or(0)
    }
}

pub(crate) struct DeltaNetWeights {
    pub(crate) in_proj_qkv: Qwen4Linear,
    pub(crate) in_proj_z: Qwen4Linear,
    pub(crate) in_proj_a: Qwen4Linear,
    pub(crate) in_proj_b: Qwen4Linear,
    pub(crate) conv1d_w: DeviceBuf,
    pub(crate) a_log: DeviceBuf,
    pub(crate) dt_bias: DeviceBuf,
    pub(crate) norm_w: DeviceBuf,
    pub(crate) out_proj: Qwen4Linear,
}

pub(crate) struct QsaIndexerWeights {
    pub(crate) index_qk_proj: Qwen4Linear,
    #[allow(dead_code)]
    pub(crate) q_layernorm: DeviceBuf,
    #[allow(dead_code)]
    pub(crate) k_layernorm: DeviceBuf,
}

pub(crate) struct QsaWeights {
    pub(crate) q_proj: Qwen4Linear,
    pub(crate) k_proj: Qwen4Linear,
    pub(crate) v_proj: Qwen4Linear,
    pub(crate) o_proj: Qwen4Linear,
    pub(crate) q_norm: DeviceBuf,
    pub(crate) k_norm: DeviceBuf,
    pub(crate) kv_slot: usize,
    pub(crate) indexer: Option<QsaIndexerWeights>,
}

pub(crate) enum AttnBlock {
    Linear(DeltaNetWeights, usize), // usize = linear_slot (0..29)
    Full(QsaWeights),
}

pub(crate) struct PleLayerWeights {
    pub(crate) ngram: Qwen4NGramTable,
    pub(crate) key_proj: Qwen4Linear,
    pub(crate) value_proj: Qwen4Linear,
    pub(crate) norm_key: DeviceBuf,
    pub(crate) norm_query: DeviceBuf,
    pub(crate) norm_conv: DeviceBuf,
    pub(crate) conv1d_w: DeviceBuf,
}

pub(crate) struct Qwen4Layer {
    pub(crate) ple: Option<PleLayerWeights>,
    pub(crate) attn_hc: HyperConnWeights,
    pub(crate) attn: AttnBlock,
    pub(crate) mlp_hc: HyperConnWeights,
    pub(crate) router_gate: Qwen4Linear,
    pub(crate) shared_gate: Qwen4Linear,
    pub(crate) shared_up: Qwen4Linear,
    pub(crate) shared_down: Qwen4Linear,
    pub(crate) shared_expert_gate: Qwen4Linear,
}

pub(crate) struct Qwen4RuntimeState {
    // Estados DeltaNet (30 camadas)
    pub(crate) conv_states: Vec<DeviceBuf>, // [conv_dim, 3] BF16
    pub(crate) ssm_states: Vec<DeviceBuf>,  // [32, 128, 128] FP32
    // Estados PLE (camada 1)
    pub(crate) ple_conv_state: DeviceBuf,   // [hc*H, 9] BF16
    pub(crate) ple_token_ctx: Vec<u64>,     // últimos `ngram_size` tokens
    // KV Cache QSA (10 camadas + 1 camada MTP se existir)
    pub(crate) k_cache: Vec<DeviceBuf>,     // [2, max_seq, 256] BF16
    pub(crate) v_cache: Vec<DeviceBuf>,     // [2, max_seq, 256] BF16
    // QSA Indexer compressed K cache 100% na GPU (para seq > 2048):
    pub(crate) idx_k_comp: Vec<DeviceBuf>, // [max_groups, 128] BF16
    pub(crate) idx_k_tail: Vec<DeviceBuf>, // [4, 128] BF16
    pub(crate) idx_groups_filled: Vec<usize>,
    pub(crate) max_seq: usize,
}

pub(crate) struct Qwen4Scratch {
    pub(crate) hyper: DeviceBuf,      // [MAX_BATCH, hc * H] = 4 * 8192 BF16
    pub(crate) hc_normed: DeviceBuf,  // [MAX_BATCH, 8192]
    pub(crate) hc_low: DeviceBuf,     // [MAX_BATCH, 256]
    pub(crate) hc_up: DeviceBuf,      // [MAX_BATCH, 8192]
    pub(crate) hc_inj: DeviceBuf,     // [MAX_BATCH, 4]
    pub(crate) mixed: DeviceBuf,      // [MAX_BATCH, 2048]
    pub(crate) block_out: DeviceBuf,  // [MAX_BATCH, 2048]
    // DeltaNet
    pub(crate) qkv: DeviceBuf,        // [MAX_BATCH, 8192]
    pub(crate) qkv_conv: DeviceBuf,   // [MAX_BATCH, 8192]
    pub(crate) z: DeviceBuf,          // [MAX_BATCH, 4096]
    pub(crate) a_buf: DeviceBuf,      // [MAX_BATCH, 32]
    pub(crate) b_buf: DeviceBuf,      // [MAX_BATCH, 32]
    pub(crate) dn_out: DeviceBuf,     // [MAX_BATCH, 4096]
    pub(crate) dn_normed: DeviceBuf,  // [MAX_BATCH, 4096]
    // QSA + Indexer
    pub(crate) q_gate: DeviceBuf,     // [MAX_BATCH, 8192]
    pub(crate) q_rot: DeviceBuf,      // [MAX_BATCH, 4096]
    pub(crate) q_g: DeviceBuf,        // [MAX_BATCH, 4096]
    pub(crate) k_buf: DeviceBuf,      // [MAX_BATCH, 512]
    pub(crate) v_buf: DeviceBuf,      // [MAX_BATCH, 512]
    pub(crate) qsa_out: DeviceBuf,    // [MAX_BATCH, 4096]
    pub(crate) idx_qk: DeviceBuf,     // [640] BF16
    pub(crate) idx_scores: DeviceBuf, // [max_groups] F32
    pub(crate) idx_sel: DeviceBuf,    // [2052] i32
    pub(crate) mrope_t: DeviceBuf,    // [MAX_BATCH] i32 (3D M-RoPE T)
    pub(crate) mrope_h: DeviceBuf,    // [MAX_BATCH] i32 (3D M-RoPE H)
    pub(crate) mrope_w: DeviceBuf,    // [MAX_BATCH] i32 (3D M-RoPE W)
    // PLE
    pub(crate) ple_emb: DeviceBuf,    // [MAX_BATCH, 2048]
    pub(crate) ple_k: DeviceBuf,      // [MAX_BATCH, 8192]
    pub(crate) ple_kn: DeviceBuf,     // [MAX_BATCH, 8192]
    pub(crate) ple_qn: DeviceBuf,     // [MAX_BATCH, 8192]
    pub(crate) ple_v: DeviceBuf,      // [MAX_BATCH, 2048]
    pub(crate) ple_gv: DeviceBuf,     // [MAX_BATCH, 8192]
    pub(crate) ple_gvn: DeviceBuf,    // [MAX_BATCH, 8192]
    pub(crate) ple_conv: DeviceBuf,   // [MAX_BATCH, 8192]
    // MoE
    pub(crate) router_logits: DeviceBuf, // [MAX_BATCH, 256]
    pub(crate) top_idx: DeviceBuf,       // [MAX_BATCH, 8] i32
    pub(crate) top_w: DeviceBuf,         // [MAX_BATCH, 8] f32
    pub(crate) exp_in: DeviceBuf,        // [MAX_BATCH, 2048]
    pub(crate) exp_gu: DeviceBuf,        // [MAX_BATCH, 1024]
    pub(crate) exp_mid: DeviceBuf,       // [MAX_BATCH, 512]
    pub(crate) exp_out: DeviceBuf,       // [MAX_BATCH, 2048]
    pub(crate) sh_gate: DeviceBuf,       // [MAX_BATCH, 512]
    pub(crate) sh_up: DeviceBuf,         // [MAX_BATCH, 512]
    pub(crate) sh_mid: DeviceBuf,        // [MAX_BATCH, 512]
    pub(crate) sh_out: DeviceBuf,        // [MAX_BATCH, 2048]
    pub(crate) sh_scalar: DeviceBuf,     // [MAX_BATCH]
    // MTP + LM Head
    pub(crate) last_hyper: DeviceBuf,    // [MAX_BATCH, 8192] cópia do hyper pré-mixer para alimentar MTP
    pub(crate) mtp_emb: DeviceBuf,       // [2048]
    pub(crate) mtp_emb_n: DeviceBuf,     // [2048]
    pub(crate) mtp_e_proj: DeviceBuf,    // [2048]
    pub(crate) mtp_h_n: DeviceBuf,       // [8192]
    pub(crate) mtp_h_proj: DeviceBuf,    // [8192]
    pub(crate) logits: DeviceBuf,        // [MAX_BATCH, vocab_size]
    pub(crate) tok_out: DeviceBuf,       // [MAX_BATCH] i32
}

/// Recursos estáveis para o caminho agrupado de geração. O grafo cobre as operações
/// CUDA entre a seleção dos descritores e a combinação dos especialistas.
pub(crate) struct MoeDecodeWorkspace {
    selection: DeviceBuf,
    gate_lut: DeviceBuf,
    graph: Option<CudaGraphExec>,
    try_graph: bool,
    verify: bool,
}

impl MoeDecodeWorkspace {
    fn new(eng: &CudaEngine, cfg: &Qwen4TextConfig) -> Result<Option<Self>> {
        let enabled = std::env::var("TENSX_MOE_FUSED").as_deref() == Ok("1");
        // O kernel WXE1 trabalha com blocos de 256 colunas e 8 especialistas.
        if !enabled || cfg.num_experts_per_tok != 8 || cfg.hidden_size % 256 != 0
            || cfg.moe_intermediate_size % 256 != 0 || cfg.hidden_size < 8
            || cfg.moe_intermediate_size * 2 < 8 || cfg.hidden_size % 2 != 0 {
            return Ok(None);
        }
        // Reproduz a sigmoide f32 da referência CPU para cada entrada BF16.
        let gate_lut: Vec<f32> = (0..=u16::MAX).map(|bits| {
            let x = f32::from_bits((bits as u32) << 16);
            1.0f32 / (1.0f32 + (-x).exp())
        }).collect();
        Ok(Some(Self {
            selection: eng.alloc(8 * std::mem::size_of::<MoeExpertViews>())?,
            gate_lut: eng.upload_f32(&gate_lut)?,
            graph: None,
            try_graph: std::env::var("TENSX_MOE_GRAPH").as_deref() == Ok("1"),
            verify: std::env::var("TENSX_MOE_VERIFY").as_deref() == Ok("1"),
        }))
    }
}

pub struct Qwen4TensxModel {
    pub cfg: Qwen4TextConfig,
    pub tokenizer: Tokenizer,
    pub bundle: TensxBundle,
    pub(crate) embed_idx: Wxe1FrameIndex,
    pub(crate) layers: Vec<Qwen4Layer>,
    pub(crate) final_hc_mixer: HyperConnWeights,
    pub(crate) lm_head: Qwen4Linear,
    pub(crate) mtp: Option<crate::qwen4_mtp::MtpDraftHead>,
    pub(crate) experts: Mutex<ExpertLruCache>,
    pub(crate) moe_ws: Mutex<crate::qwen4_mtp::MoeBatchWorkspace>,
    pub(crate) moe_decode: Option<Mutex<MoeDecodeWorkspace>>,
    // Leitura assíncrona dos resultados do roteador em memória host pinned.
    router_pinned: Option<Mutex<PinnedBuf>>,
    pub(crate) state: Mutex<Qwen4RuntimeState>,
    pub(crate) snaps: Mutex<Option<Vec<crate::qwen4_mtp::StateSnapshot>>>,
    pub(crate) prefix_cache: Mutex<Option<crate::qwen4_mtp::PrefixCacheState>>,
    pub(crate) vision: Mutex<Option<crate::qwen4_vision::Qwen4VisionWeightsRam>>,
    pub(crate) sc: Qwen4Scratch,
    pub dense_vram_bytes: usize,
    pub load_seconds: f64,
    // Mantido por último para que todos os DeviceBufs sejam liberados antes de cuCtxDestroy!
    pub eng: Arc<CudaEngine>,
}

impl Qwen4TensxModel {
    /// Carrega um pacote `.tensx` do `Qwen4-35B-A3B` com orçamento configurável de especialistas em VRAM.
    pub fn load<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        expert_cache_slots: usize,
        verify_sha256: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let bundle = TensxBundle::open(&bundle_path)?;
        let cfg_bytes = bundle.read_resource("config.json")?;
        let root_cfg: Qwen4RootConfig = serde_json::from_slice(&cfg_bytes)
            .context("Erro ao interpretar config.json do Qwen4")?;
        let cfg = root_cfg.text_config;

        let tok_bytes = bundle.read_resource("tokenizer.json")?;
        let tokenizer = Tokenizer::from_bytes(&tok_bytes)
            .map_err(|e| anyhow!("Erro ao carregar tokenizer.json: {}", e))?;

        let eng = CudaEngine::new(0)?;
        let mut dense_vram_bytes = 0usize;

        // embed_tokens fica indexado em RAM (1 lookup = 4 KiB/token, economizando ~685 MiB de VRAM para +160 especialistas!)
        let embed_idx = bundle.index_wxe1_frames("model.language_model.embed_tokens.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut linear_slots = 0usize;
        let mut full_slots = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.language_model.layers.{}", l);
            let has_ple = cfg.ple_layer_ids.contains(&(l + 1));
            let ple = if has_ple {
                let ngram = Qwen4NGramTable::load(&bundle, &cfg, l)?;
                let key_proj = Qwen4Linear::load(&bundle, &eng, &format!("{}.ple.key_proj.weight", lp), verify_sha256)?;
                let value_proj = Qwen4Linear::load(&bundle, &eng, &format!("{}.ple.value_proj.weight", lp), verify_sha256)?;
                let norm_key = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.ple.norm_key.weight", lp), verify_sha256)?.bytes)?;
                let norm_query = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.ple.norm_query.weight", lp), verify_sha256)?.bytes)?;
                let norm_conv = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.ple.norm_conv.weight", lp), verify_sha256)?.bytes)?;
                let conv1d_w = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.ple.conv1d.weight", lp), verify_sha256)?.bytes)?;
                dense_vram_bytes += key_proj.nbytes() + value_proj.nbytes() + norm_key.bytes + norm_query.bytes + norm_conv.bytes + conv1d_w.bytes;
                Some(PleLayerWeights { ngram, key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d_w })
            } else {
                None
            };

            let attn_hc = HyperConnWeights::load(&bundle, &eng, &format!("{}.attn_hyper_connection", lp), true, verify_sha256)?;
            let mlp_hc = HyperConnWeights::load(&bundle, &eng, &format!("{}.mlp_hyper_connection", lp), true, verify_sha256)?;
            dense_vram_bytes += attn_hc.nbytes() + mlp_hc.nbytes();

            let attn = if cfg.layer_types[l] == "linear_attention" {
                let p = format!("{}.linear_attn", lp);
                let w = DeltaNetWeights {
                    in_proj_qkv: Qwen4Linear::load(&bundle, &eng, &format!("{}.in_proj_qkv.weight", p), verify_sha256)?,
                    in_proj_z: Qwen4Linear::load(&bundle, &eng, &format!("{}.in_proj_z.weight", p), verify_sha256)?,
                    in_proj_a: Qwen4Linear::load(&bundle, &eng, &format!("{}.in_proj_a.weight", p), verify_sha256)?,
                    in_proj_b: Qwen4Linear::load(&bundle, &eng, &format!("{}.in_proj_b.weight", p), verify_sha256)?,
                    conv1d_w: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.conv1d.weight", p), verify_sha256)?.bytes)?,
                    a_log: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.A_log", p), verify_sha256)?.bytes)?,
                    dt_bias: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.dt_bias", p), verify_sha256)?.bytes)?,
                    norm_w: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.norm.weight", p), verify_sha256)?.bytes)?,
                    out_proj: Qwen4Linear::load(&bundle, &eng, &format!("{}.out_proj.weight", p), verify_sha256)?,
                };
                dense_vram_bytes += w.in_proj_qkv.nbytes() + w.in_proj_z.nbytes() + w.in_proj_a.nbytes()
                    + w.in_proj_b.nbytes() + w.conv1d_w.bytes + w.a_log.bytes + w.dt_bias.bytes + w.norm_w.bytes + w.out_proj.nbytes();
                let slot = linear_slots;
                linear_slots += 1;
                AttnBlock::Linear(w, slot)
            } else {
                let p = format!("{}.self_attn", lp);
                let indexer = if max_seq > 2048 && bundle.segment(&format!("{}.indexer.index_qk_proj.weight", p)).is_some() {
                    let ip = Qwen4Linear::load(&bundle, &eng, &format!("{}.indexer.index_qk_proj.weight", p), verify_sha256)?;
                    let ql = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.indexer.q_layernorm.weight", p), verify_sha256)?.bytes)?;
                    let kl = eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.indexer.k_layernorm.weight", p), verify_sha256)?.bytes)?;
                    dense_vram_bytes += ip.nbytes() + ql.bytes + kl.bytes;
                    Some(QsaIndexerWeights { index_qk_proj: ip, q_layernorm: ql, k_layernorm: kl })
                } else {
                    None
                };
                let w = QsaWeights {
                    q_proj: Qwen4Linear::load(&bundle, &eng, &format!("{}.q_proj.weight", p), verify_sha256)?,
                    k_proj: Qwen4Linear::load(&bundle, &eng, &format!("{}.k_proj.weight", p), verify_sha256)?,
                    v_proj: Qwen4Linear::load(&bundle, &eng, &format!("{}.v_proj.weight", p), verify_sha256)?,
                    o_proj: Qwen4Linear::load(&bundle, &eng, &format!("{}.o_proj.weight", p), verify_sha256)?,
                    q_norm: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.q_norm.weight", p), verify_sha256)?.bytes)?,
                    k_norm: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.k_norm.weight", p), verify_sha256)?.bytes)?,
                    kv_slot: full_slots,
                    indexer,
                };
                dense_vram_bytes += w.q_proj.nbytes() + w.k_proj.nbytes() + w.v_proj.nbytes()
                    + w.o_proj.nbytes() + w.q_norm.bytes + w.k_norm.bytes;
                full_slots += 1;
                AttnBlock::Full(w)
            };

            let router_gate = Qwen4Linear::load(&bundle, &eng, &format!("{}.mlp.gate.weight", lp), verify_sha256)?;
            let shared_gate = Qwen4Linear::load(&bundle, &eng, &format!("{}.mlp.shared_expert.gate_proj.weight", lp), verify_sha256)?;
            let shared_up = Qwen4Linear::load(&bundle, &eng, &format!("{}.mlp.shared_expert.up_proj.weight", lp), verify_sha256)?;
            let shared_down = Qwen4Linear::load(&bundle, &eng, &format!("{}.mlp.shared_expert.down_proj.weight", lp), verify_sha256)?;
            let shared_expert_gate = Qwen4Linear::load(&bundle, &eng, &format!("{}.mlp.shared_expert_gate.weight", lp), verify_sha256)?;
            dense_vram_bytes += router_gate.nbytes() + shared_gate.nbytes() + shared_up.nbytes() + shared_down.nbytes() + shared_expert_gate.nbytes();

            layers.push(Qwen4Layer {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_gate,
                shared_gate,
                shared_up,
                shared_down,
                shared_expert_gate,
            });
        }

        let final_hc_mixer = HyperConnWeights::load(&bundle, &eng, "model.language_model.hyper_connection_mixer", false, verify_sha256)?;
        let lm_head = Qwen4Linear::load(&bundle, &eng, "lm_head.weight", verify_sha256)?;
        dense_vram_bytes += final_hc_mixer.nbytes() + lm_head.nbytes();

        // Carrega camada MTP nativa (`mtp.layers.0`) se presente no pacote (~56 MiB WXE1)
        let mtp = if bundle.segment("mtp.fc_embedding.weight").is_some() {
            let m = crate::qwen4_mtp::MtpDraftHead::load(&bundle, &eng, &cfg, full_slots, verify_sha256)?;
            dense_vram_bytes += m.nbytes();
            full_slots += 1; // KV cache da camada MTP fica no último slot
            Some(m)
        } else {
            None
        };

        // Aloca estados recorrentes e KV cache
        let conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_state_len = cfg.linear_conv_kernel_dim - 1;
        let mut conv_states = Vec::with_capacity(linear_slots);
        let mut ssm_states = Vec::with_capacity(linear_slots);
        for _ in 0..linear_slots {
            conv_states.push(eng.alloc_zeroed(conv_dim * conv_state_len * 2)?);
            ssm_states.push(eng.alloc_zeroed(cfg.linear_num_value_heads * 128 * 128 * 4)?);
        }
        let ple_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        let ple_conv_state = eng.alloc_zeroed(cfg.hc_count * cfg.hidden_size * ple_state_len * 2)?;

        let mut k_cache = Vec::with_capacity(full_slots);
        let mut v_cache = Vec::with_capacity(full_slots);
        let mut idx_k_comp = Vec::with_capacity(full_slots);
        let mut idx_k_tail = Vec::with_capacity(full_slots);
        let mut idx_groups_filled = Vec::with_capacity(full_slots);
        let kv_bytes = cfg.num_key_value_heads * max_seq * cfg.head_dim * 2;
        let max_groups = (max_seq / 4).max(16);
        for _ in 0..full_slots {
            k_cache.push(eng.alloc_zeroed(kv_bytes)?);
            v_cache.push(eng.alloc_zeroed(kv_bytes)?);
            idx_k_comp.push(eng.alloc_zeroed(max_groups * 128 * 2)?);
            idx_k_tail.push(eng.alloc_zeroed(4 * 128 * 2)?);
            idx_groups_filled.push(0);
        }

        let hc_h = cfg.hc_count * cfg.hidden_size;
        let v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let b = MAX_BATCH;
        let sc = Qwen4Scratch {
            hyper: eng.alloc(b * hc_h * 2)?,
            hc_normed: eng.alloc(b * hc_h * 2)?,
            hc_low: eng.alloc(b * cfg.hc_lowrank * 2)?,
            hc_up: eng.alloc(b * hc_h * 2)?,
            hc_inj: eng.alloc(b * cfg.hc_count * 2)?,
            mixed: eng.alloc(b * cfg.hidden_size * 2)?,
            block_out: eng.alloc(b * cfg.hidden_size * 2)?,
            qkv: eng.alloc(b * conv_dim * 2)?,
            qkv_conv: eng.alloc(b * conv_dim * 2)?,
            z: eng.alloc(b * v_dim * 2)?,
            a_buf: eng.alloc(b * cfg.linear_num_value_heads * 2)?,
            b_buf: eng.alloc(b * cfg.linear_num_value_heads * 2)?,
            dn_out: eng.alloc(b * v_dim * 2)?,
            dn_normed: eng.alloc(b * v_dim * 2)?,
            q_gate: eng.alloc(b * q_dim * 2 * 2)?,
            q_rot: eng.alloc(b * q_dim * 2)?,
            q_g: eng.alloc(b * q_dim * 2)?,
            k_buf: eng.alloc(b * kv_dim * 2)?,
            v_buf: eng.alloc(b * kv_dim * 2)?,
            qsa_out: eng.alloc(b * q_dim * 2)?,
            idx_qk: eng.alloc(640 * 2)?,
            idx_scores: eng.alloc(max_groups * 4)?,
            idx_sel: eng.alloc(2052 * 4)?,
            mrope_t: eng.alloc(b * 4)?,
            mrope_h: eng.alloc(b * 4)?,
            mrope_w: eng.alloc(b * 4)?,
            ple_emb: eng.alloc(b * cfg.ple_embed_dim * 2)?,
            ple_k: eng.alloc(b * hc_h * 2)?,
            ple_kn: eng.alloc(b * hc_h * 2)?,
            ple_qn: eng.alloc(b * hc_h * 2)?,
            ple_v: eng.alloc(b * cfg.hidden_size * 2)?,
            ple_gv: eng.alloc(b * hc_h * 2)?,
            ple_gvn: eng.alloc(b * hc_h * 2)?,
            ple_conv: eng.alloc(b * hc_h * 2)?,
            router_logits: eng.alloc(b * cfg.num_experts * 2)?,
            top_idx: eng.alloc(b * cfg.num_experts_per_tok * 4)?,
            top_w: eng.alloc(b * cfg.num_experts_per_tok * 4)?,
            exp_in: eng.alloc(b * cfg.hidden_size * 2)?,
            exp_gu: eng.alloc(b * 2 * cfg.moe_intermediate_size * 2)?,
            exp_mid: eng.alloc(b * cfg.moe_intermediate_size * 2)?,
            exp_out: eng.alloc(b * cfg.hidden_size * 2)?,
            sh_gate: eng.alloc(b * cfg.shared_expert_intermediate_size * 2)?,
            sh_up: eng.alloc(b * cfg.shared_expert_intermediate_size * 2)?,
            sh_mid: eng.alloc(b * cfg.shared_expert_intermediate_size * 2)?,
            sh_out: eng.alloc(b * cfg.hidden_size * 2)?,
            sh_scalar: eng.alloc(b * 2)?,
            last_hyper: eng.alloc(b * hc_h * 2)?,
            mtp_emb: eng.alloc(cfg.hidden_size * 2)?,
            mtp_emb_n: eng.alloc(cfg.hidden_size * 2)?,
            mtp_e_proj: eng.alloc(cfg.hidden_size * 2)?,
            mtp_h_n: eng.alloc(hc_h * 2)?,
            mtp_h_proj: eng.alloc(hc_h * 2)?,
            logits: eng.alloc(MAX_DECODE_BATCH * cfg.vocab_size * 2)?,
            tok_out: eng.alloc(MAX_DECODE_BATCH * 4)?,
        };

        let moe_ws = crate::qwen4_mtp::MoeBatchWorkspace::new(&eng, &cfg)?;
        let moe_decode = MoeDecodeWorkspace::new(&eng, &cfg)?.map(Mutex::new);
        eng.sync()?;
        let (free_before_experts, _) = eng.mem_info().unwrap_or((0, 0));
        let total_experts = (cfg.num_hidden_layers + usize::from(mtp.is_some()))
            .saturating_mul(cfg.num_experts);
        let requested_slots = if expert_cache_slots > 0 {
            expert_cache_slots.min(total_experts)
        } else {
            256usize.min(total_experts)
        };
        let mut actual_slots = plan_expert_cache_slots(
            expert_cache_slots,
            total_experts,
            EXPERT_SLOT_STRIDE,
            free_before_experts,
            VRAM_HEADROOM_BYTES,
        );
        let experts = loop {
            match ExpertLruCache::new(&bundle, &eng, &cfg, actual_slots) {
                Ok(cache) => break cache,
                Err(err) if actual_slots > 8 => {
                    let next = (actual_slots / 2).max(8);
                    eprintln!(
                        "[tensx-qwen4] Aviso ao alocar expert_cache ({actual_slots} slots): {err}; reduzindo para {next}"
                    );
                    actual_slots = next;
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Falha ao alocar ExpertLruCache ({actual_slots} slots)")
                    });
                }
            }
        };
        eng.sync()?;
        let (free_final, total_vram) = eng.mem_info().unwrap_or((0, 0));
        let used_vram_mb = total_vram.saturating_sub(free_final) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[tensx-qwen4] Carregado: vram={:.1} MiB, expert_cache={}/{} slots, vram_livre={:.1} MiB",
            used_vram_mb,
            actual_slots,
            requested_slots,
            free_final as f64 / (1024.0 * 1024.0),
        );
        let router_pinned = if std::env::var("TENSX_MOE_PINNED_ROUTER").as_deref() == Ok("1") {
            Some(Mutex::new(eng.alloc_pinned(cfg.num_experts_per_tok * 8 + 2)?))
        } else {
            None
        };
        let eos_id = cfg.primary_eos() as u64;
        let state = Qwen4RuntimeState {
            conv_states,
            ssm_states,
            ple_conv_state,
            ple_token_ctx: vec![eos_id; cfg.ngram_size],
            k_cache,
            v_cache,
            idx_k_comp,
            idx_k_tail,
            idx_groups_filled,
            max_seq,
        };

        Ok(Self {
            cfg,
            tokenizer,
            bundle,
            embed_idx,
            layers,
            final_hc_mixer,
            lm_head,
            mtp,
            experts: Mutex::new(experts),
            moe_ws: Mutex::new(moe_ws),
            moe_decode,
            router_pinned,
            state: Mutex::new(state),
            snaps: Mutex::new(None),
            prefix_cache: Mutex::new(None),
            vision: Mutex::new(None),
            sc,
            dense_vram_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
            eng,
        })
    }

    /// Pré-aquece todos os especialistas MoE (40 camadas + MTP) em RAM usando `rayon` + `PinnedBuf`.
    pub fn prewarm_ram(&self) -> Result<(usize, usize, f64)> {
        let mut exp = self.experts.lock().unwrap();
        exp.prewarm_ram(&self.bundle, &self.eng, self.cfg.num_experts)
    }

    pub fn max_seq(&self) -> usize {
        self.state.lock().unwrap().max_seq
    }

    pub fn has_vision(&self) -> bool {
        self.bundle.segment("model.visual.patch_embed.proj.weight").is_some()
    }

    /// Codifica uma imagem (PNG/JPEG/WebP) sob demanda usando o Vision Encoder nativo (0 VRAM permanente),
    /// retornando `(embeds_bf16, grid_h, grid_w)` para suportar 3D M-RoPE exato.
    pub fn encode_image_bytes_with_grid(&self, img_bytes: &[u8]) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let mut guard = self.vision.lock().unwrap();
        if guard.is_none() {
            *guard = Some(crate::qwen4_vision::Qwen4VisionWeightsRam::load(&self.bundle)?);
        }
        let vis = guard.as_ref().unwrap();
        vis.encode_image(&self.eng, img_bytes)
    }

    /// Codifica uma imagem (PNG/JPEG/WebP) sob demanda usando o Vision Encoder nativo (0 VRAM permanente).
    pub fn encode_image_bytes(&self, img_bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
        let (embeds, _gh, _gw) = self.encode_image_bytes_with_grid(img_bytes)?;
        Ok(embeds)
    }

    pub fn reset_state(&self) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        for b in &st.conv_states {
            self.eng.zero_buf(b)?;
        }
        for b in &st.ssm_states {
            self.eng.zero_buf(b)?;
        }
        self.eng.zero_buf(&st.ple_conv_state)?;
        for t in &st.idx_k_tail {
            self.eng.zero_buf(t)?;
        }
        for g in &mut st.idx_groups_filled {
            *g = 0;
        }
        let eos_id = self.cfg.primary_eos() as u64;
        st.ple_token_ctx.fill(eos_id);
        Ok(())
    }

    pub(crate) fn run_rmsnorm_q4_batch(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        out: CuDevicePtr,
        group_size: usize,
        num_groups: usize,
        num_tokens: usize,
    ) -> Result<()> {
        let mut xp = x;
        let mut wp = w;
        let mut op = out;
        let mut gs = group_size as i32;
        let mut ng = num_groups as i32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.eng.launch(
                self.eng.k_rmsnorm_qwen4,
                (num_tokens * num_groups) as u32,
                256,
                &mut params,
            )
        }
    }

    pub(crate) fn run_rmsnorm_q4(&self, x: CuDevicePtr, w: CuDevicePtr, out: CuDevicePtr, group_size: usize, num_groups: usize) -> Result<()> {
        self.run_rmsnorm_q4_batch(x, w, out, group_size, num_groups, 1)
    }

    fn run_hc_mix(&self, hc: &HyperConnWeights) -> Result<()> {
        let h = self.cfg.hidden_size;
        let c = self.cfg.hc_count;
        self.run_rmsnorm_q4(self.sc.hyper.ptr, hc.hc_norm.ptr, self.sc.hc_normed.ptr, h, c)?;
        hc.down.matvec(&self.eng, self.sc.hc_normed.ptr, self.sc.hc_low.ptr)?;
        {
            let mut xp = self.sc.hc_low.ptr;
            let mut n = self.cfg.hc_lowrank as i32;
            let mut inv_hc = 1.0f32 / (c as f32);
            let mut params: [*mut c_void; 3] = [
                &mut xp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_silu_div, ((self.cfg.hc_lowrank + 255) / 256) as u32, 256, &mut params)? };
        }
        hc.up.matvec(&self.eng, self.sc.hc_low.ptr, self.sc.hc_up.ptr)?;
        {
            let mut np = self.sc.hc_normed.ptr;
            let mut up = self.sc.hc_up.ptr;
            let mut mp = self.sc.mixed.ptr;
            let mut hs = h as i32;
            let mut hc_i = c as i32;
            let mut nt = 1i32;
            let mut params: [*mut c_void; 6] = [
                &mut np as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut mp as *mut _ as *mut c_void,
                &mut hs as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_hc_mix, ((h + 255) / 256) as u32, 256, &mut params)? };
        }
        if let Some(inj) = &hc.inject {
            inj.matvec(&self.eng, self.sc.hc_normed.ptr, self.sc.hc_inj.ptr)?;
        }
        Ok(())
    }

    fn run_hc_inject(&self) -> Result<()> {
        let h = self.cfg.hidden_size;
        let c = self.cfg.hc_count;
        let total = h * c;
        let mut hp = self.sc.hyper.ptr;
        let mut bp = self.sc.block_out.ptr;
        let mut ip = self.sc.hc_inj.ptr;
        let mut hs = h as i32;
        let mut hc_i = c as i32;
        let mut nt = 1i32;
        let mut params: [*mut c_void; 6] = [
            &mut hp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut hc_i as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
        ];
        unsafe { self.eng.launch(self.eng.k_hc_inject, ((total + 255) / 256) as u32, 256, &mut params) }
    }

    fn grouped_moe_ops(&self, selection: CuDevicePtr, gate_lut: CuDevicePtr) -> Result<()> {
        let c = &self.cfg;
        let e = &self.eng;
        let s = &self.sc;
        let n = c.num_experts_per_tok;
        e.moe_group_projection(selection, s.mixed.ptr, s.exp_gu.ptr,
            2 * c.moe_intermediate_size, c.hidden_size, n, false)?;
        e.moe_group_swiglu(s.exp_gu.ptr, s.exp_mid.ptr, c.moe_intermediate_size, n)?;
        e.moe_group_projection(selection, s.exp_mid.ptr, s.exp_out.ptr,
            c.hidden_size, c.moe_intermediate_size, n, true)?;
        e.moe_group_reduce(s.sh_out.ptr, s.sh_scalar.ptr, s.exp_out.ptr,
            s.top_w.ptr, selection, s.block_out.ptr, gate_lut, c.hidden_size, n)
    }

    // Diagnóstico caro, ativado apenas por TENSX_MOE_VERIFY. Compara as duas
    // implementações sobre as mesmas entradas e os mesmos especialistas.
    fn verify_grouped_moe(&self, layer: usize, selection: CuDevicePtr) -> Result<()> {
        let e = &self.eng;
        let s = &self.sc;
        let c = &self.cfg;
        let n = c.num_experts_per_tok;
        let h = c.hidden_size;
        let inter = c.moe_intermediate_size;
        e.sync()?;
        let actual = e.download_u16(&s.block_out, h)?;
        let raw = e.download_bytes_range(selection, n * std::mem::size_of::<MoeExpertViews>())?;
        let views: Vec<MoeExpertViews> = raw.chunks_exact(std::mem::size_of::<MoeExpertViews>())
            .map(|b| unsafe { std::ptr::read_unaligned(b.as_ptr() as *const MoeExpertViews) }).collect();
        let weights = e.download_f32(&s.top_w, n)?;
        let gate = f32::from_bits((e.download_u16(&s.sh_scalar, 1)?[0] as u32) << 16);
        let sig = 1.0f32 / (1.0f32 + (-gate).exp());
        let add = |src: CuDevicePtr, weight: f32, first: i32| -> Result<()> {
            let (mut a, mut b, mut w, mut size, mut z) = (s.block_out.ptr, src, weight, h as i32, first);
            let mut args = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void, &mut size as *mut _ as *mut c_void,
                &mut z as *mut _ as *mut c_void];
            unsafe { e.launch(e.k_weighted_add, ((h + 255) / 256) as u32, 256, &mut args) }
        };
        let view = |p: [u64; 5], rows: usize, cols: usize| Wxe1GpuView {
            rows, cols, common: p[0], codes: p[1], escapes: p[2], table: p[3], offsets: p[4],
        };
        add(s.sh_out.ptr, sig, 1)?;
        for v in views {
            view(v.gate_up, 2 * inter, h).matvec(e, s.mixed.ptr, s.exp_gu.ptr)?;
            let (mut g, mut m, mut i) = (s.exp_gu.ptr, s.exp_mid.ptr, inter as i32);
            let mut args = [&mut g as *mut _ as *mut c_void, &mut m as *mut _ as *mut c_void,
                &mut i as *mut _ as *mut c_void];
            unsafe { e.launch(e.k_moe_gate_up_swiglu, ((inter + 255) / 256) as u32, 256, &mut args)? };
            view(v.down, h, inter).matvec(e, s.exp_mid.ptr, s.exp_out.ptr)?;
            add(s.exp_out.ptr, weights[v.rank as usize], 0)?;
        }
        e.sync()?;
        let expected = e.download_u16(&s.block_out, h)?;
        if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            bail!("MoE agrupado diverge na camada {layer}, elemento {i}: GPU={:04x}, referência={:04x}", actual[i], expected[i]);
        }
        Ok(())
    }

    /// Lê os resultados do roteador após a execução dos kernels no stream de compute.
    /// O caminho pinned agrupa as cópias antes de uma única espera na CPU.
    fn read_router_results(&self, ids_only: bool) -> Result<(Vec<i32>, Vec<f32>, u16)> {
        let n = self.cfg.num_experts_per_tok;
        if let Some(pinned) = &self.router_pinned {
            let mut pinned = pinned.lock().unwrap();
            let queued = unsafe {
                (|| -> Result<()> {
                    self.eng.download_dtoh_async(pinned.ptr, self.sc.top_idx.ptr, n * 4)?;
                    if !ids_only {
                        self.eng.download_dtoh_async(pinned.ptr.add(n * 4), self.sc.top_w.ptr, n * 4)?;
                        self.eng.download_dtoh_async(pinned.ptr.add(n * 8), self.sc.sh_scalar.ptr, 2)?;
                    }
                    Ok(())
                })()
            };
            // Mesmo em caso de erro, aguarde cópias já enfileiradas antes de reutilizar o buffer.
            let synchronized = self.eng.sync();
            queued?;
            synchronized?;
            let bytes = pinned.as_mut_slice();
            let ids = bytes[..n * 4].chunks_exact(4)
                .map(|b| i32::from_ne_bytes(b.try_into().unwrap())).collect();
            if ids_only {
                return Ok((ids, Vec::new(), 0));
            }
            let weights = bytes[n * 4..n * 8].chunks_exact(4)
                .map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect();
            let gate = u16::from_ne_bytes(bytes[n * 8..n * 8 + 2].try_into().unwrap());
            Ok((ids, weights, gate))
        } else {
            self.eng.sync()?;
            let ids = self.eng.download_i32(&self.sc.top_idx, n)?;
            if ids_only {
                return Ok((ids, Vec::new(), 0));
            }
            let weights = self.eng.download_f32(&self.sc.top_w, n)?;
            let gate = self.eng.download_u16(&self.sc.sh_scalar, 1)?[0];
            Ok((ids, weights, gate))
        }
    }

    pub(crate) fn run_grouped_moe(&self, layer: usize, cache: &mut ExpertLruCache, ws: &mut MoeDecodeWorkspace) -> Result<()> {
        let n = self.cfg.num_experts_per_tok;
        if let Some(table) = cache.resident_table(&self.eng, layer)? {
            // Nenhuma leitura GPU -> CPU quando a camada inteira está residente.
            self.eng.select_resident_moe(table, self.sc.top_idx.ptr, &ws.selection, n, self.cfg.num_experts)?;
        } else {
            // O offload para RAM ainda exige os IDs na CPU. Pesos e gate permanecem na GPU.
            let started = cache.router_profile.then(Instant::now);
            let (ids, _, _) = self.read_router_results(true)?;
            cache.record_router_wait(started);
            if ids.iter().any(|&id| id < 0 || id as usize >= self.cfg.num_experts) {
                bail!("Roteador MoE retornou especialista inválido");
            }
            let mut selection = MoeSelection::default();
            let mut protected = Vec::with_capacity(n);
            let mut misses = Vec::with_capacity(n);
            // A ordem fixa por ID preserva a soma BF16 da referência em lote.
            let mut ranked: Vec<(usize, usize)> = ids.iter().enumerate().map(|(rank, &id)| (id as usize, rank)).collect();
            ranked.sort_unstable_by_key(|&(id, _)| id);
            for (pos, (id, rank)) in ranked.into_iter().enumerate() {
                if let Some((slot, gu, dn)) = cache.try_get_hit_with_slot(layer, id) {
                    protected.push(slot);
                    selection.entries[pos] = MoeExpertViews::new(gu, dn, rank);
                } else {
                    misses.push((id, rank, pos));
                }
            }
            if !misses.is_empty() {
                self.eng.dma_wait_compute()?;
                let ids: Vec<usize> = misses.iter().map(|&(id, _, _)| id).collect();
                let views = cache.load_misses_on_dma(&self.bundle, &self.eng, layer, &ids, &protected, false)?;
                for ((gu, dn, event), &(_, rank, pos)) in views.into_iter().zip(misses.iter()) {
                    self.eng.compute_wait_dma(event)?;
                    selection.entries[pos] = MoeExpertViews::new(gu, dn, rank);
                }
            }
            self.eng.set_moe_selection(&ws.selection, &selection, n)?;
        }
        if ws.try_graph && ws.graph.is_none() {
            // A seleção é atualizada fora do grafo. As alocações capturadas são estáveis.
            ws.try_graph = false;
            match self.eng.begin_graph_capture() {
                Ok(()) => {
                    let ops = self.grouped_moe_ops(ws.selection.ptr, ws.gate_lut.ptr);
                    let graph = self.eng.end_graph_capture();
                    match (ops, graph) {
                        (Ok(()), Ok(g)) => ws.graph = Some(g),
                        (Err(e), _) | (_, Err(e)) => eprintln!("[tensx-moe] captura indisponível: {e}"),
                    }
                }
                Err(e) => eprintln!("[tensx-moe] captura indisponível: {e}"),
            }
        }
        if let Some(graph) = &ws.graph {
            self.eng.launch_graph(graph)?;
        } else {
            self.grouped_moe_ops(ws.selection.ptr, ws.gate_lut.ptr)?;
        }
        if ws.verify {
            self.verify_grouped_moe(layer, ws.selection.ptr)?;
        }
        Ok(())
    }

    /// Executa 1 token completo através das 40 camadas do `Qwen4-35B-A3B`.
    /// Se `compute_logits` for false (durante o prefill exceto último token), pula o `lm_head`.
    pub fn step_token(&self, token_id: u32, pos: usize, compute_logits: bool) -> Result<Option<u32>> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let c = cfg.hc_count;
        let hc_h = h * c;

        // 1. Embedding lookup em RAM (4 KiB) + replicação nas 4 streams Hyper-Connection
        let emb_words = self.bundle.decode_wxe1_slice_bf16(&self.embed_idx, (token_id as usize) * h, h)?;
        let mut hyper_init = Vec::with_capacity(hc_h);
        for _ in 0..c {
            hyper_init.extend_from_slice(&emb_words);
        }
        self.eng.upload_u16_async(&self.sc.hyper, &hyper_init)?;

        let mut st = self.state.lock().unwrap();
        // Atualiza janela deslizante N-gram (PLE)
        let n_ctx = st.ple_token_ctx.len();
        st.ple_token_ctx.copy_within(1..n_ctx, 0);
        st.ple_token_ctx[n_ctx - 1] = token_id as u64;

        let mut exp_cache = self.experts.lock().unwrap();

        for (li, layer) in self.layers.iter().enumerate() {
            // A. PLE / N-gram (camada 1)
            if let Some(ple) = &layer.ple {
                let ple_words = ple.ngram.lookup_bf16(&self.bundle, &st.ple_token_ctx)?;
                self.eng.upload_u16_async(&self.sc.ple_emb, &ple_words)?;
                ple.key_proj.matvec(&self.eng, self.sc.ple_emb.ptr, self.sc.ple_k.ptr)?;
                ple.value_proj.matvec(&self.eng, self.sc.ple_emb.ptr, self.sc.ple_v.ptr)?;
                self.run_rmsnorm_q4(self.sc.ple_k.ptr, ple.norm_key.ptr, self.sc.ple_kn.ptr, h, c)?;
                self.run_rmsnorm_q4(self.sc.hyper.ptr, ple.norm_query.ptr, self.sc.ple_qn.ptr, h, c)?;
                {
                    let mut kn = self.sc.ple_kn.ptr;
                    let mut qn = self.sc.ple_qn.ptr;
                    let mut vp = self.sc.ple_v.ptr;
                    let mut gv = self.sc.ple_gv.ptr;
                    let mut hs = h as i32;
                    let mut hc_i = c as i32;
                    let mut params: [*mut c_void; 6] = [
                        &mut kn as *mut _ as *mut c_void,
                        &mut qn as *mut _ as *mut c_void,
                        &mut vp as *mut _ as *mut c_void,
                        &mut gv as *mut _ as *mut c_void,
                        &mut hs as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                    ];
                    unsafe { self.eng.launch(self.eng.k_ple_gate, c as u32, 256, &mut params)? };
                }
                self.run_rmsnorm_q4(self.sc.ple_gv.ptr, ple.norm_conv.ptr, self.sc.ple_gvn.ptr, h, c)?;
                {
                    let mut xin = self.sc.ple_gvn.ptr;
                    let mut stp = st.ple_conv_state.ptr;
                    let mut wp = ple.conv1d_w.ptr;
                    let mut op = self.sc.ple_conv.ptr;
                    let mut ch = hc_h as i32;
                    let mut ks = cfg.ple_conv_kernel_size as i32;
                    let mut dil = cfg.ngram_size as i32;
                    let mut silu = 1i32;
                    let mut params: [*mut c_void; 8] = [
                        &mut xin as *mut _ as *mut c_void,
                        &mut stp as *mut _ as *mut c_void,
                        &mut wp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut ch as *mut _ as *mut c_void,
                        &mut ks as *mut _ as *mut c_void,
                        &mut dil as *mut _ as *mut c_void,
                        &mut silu as *mut _ as *mut c_void,
                    ];
                    unsafe { self.eng.launch(self.eng.k_causal_conv1d_step, ((hc_h + 255) / 256) as u32, 256, &mut params)? };
                }
                // hyper += ple_gv + ple_conv
                for src_ptr in [self.sc.ple_gv.ptr, self.sc.ple_conv.ptr] {
                    let mut ap = self.sc.hyper.ptr;
                    let mut bp = src_ptr;
                    let mut n = hc_h as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut ap as *mut _ as *mut c_void,
                        &mut bp as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    unsafe { self.eng.launch(self.eng.k_residual_add, ((hc_h + 255) / 256) as u32, 256, &mut params)? };
                }
            }

            // B. Attention Hyper-Connection Mix
            self.run_hc_mix(&layer.attn_hc)?;

            // C. Atenção (Gated DeltaNet ou QSA)
            match &layer.attn {
                AttnBlock::Linear(dn, slot) => {
                    dn.in_proj_qkv.matvec(&self.eng, self.sc.mixed.ptr, self.sc.qkv.ptr)?;
                    dn.in_proj_z.matvec(&self.eng, self.sc.mixed.ptr, self.sc.z.ptr)?;
                    dn.in_proj_a.matvec(&self.eng, self.sc.mixed.ptr, self.sc.a_buf.ptr)?;
                    dn.in_proj_b.matvec(&self.eng, self.sc.mixed.ptr, self.sc.b_buf.ptr)?;
                    let conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                        + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                    {
                        let mut xin = self.sc.qkv.ptr;
                        let mut stp = st.conv_states[*slot].ptr;
                        let mut wp = dn.conv1d_w.ptr;
                        let mut op = self.sc.qkv_conv.ptr;
                        let mut ch = conv_dim as i32;
                        let mut ks = cfg.linear_conv_kernel_dim as i32;
                        let mut dil = 1i32;
                        let mut silu = 1i32;
                        let mut params: [*mut c_void; 8] = [
                            &mut xin as *mut _ as *mut c_void,
                            &mut stp as *mut _ as *mut c_void,
                            &mut wp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut ch as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut dil as *mut _ as *mut c_void,
                            &mut silu as *mut _ as *mut c_void,
                        ];
                        unsafe { self.eng.launch(self.eng.k_causal_conv1d_step, ((conv_dim + 255) / 256) as u32, 256, &mut params)? };
                    }
                    {
                        let mut qkvp = self.sc.qkv_conv.ptr;
                        let mut ap = self.sc.a_buf.ptr;
                        let mut bp = self.sc.b_buf.ptr;
                        let mut alp = dn.a_log.ptr;
                        let mut dtp = dn.dt_bias.ptr;
                        let mut ssp = st.ssm_states[*slot].ptr;
                        let mut op = self.sc.dn_out.ptr;
                        let mut nkh = cfg.linear_num_key_heads as i32;
                        let mut nvh = cfg.linear_num_value_heads as i32;
                        let mut params: [*mut c_void; 9] = [
                            &mut qkvp as *mut _ as *mut c_void,
                            &mut ap as *mut _ as *mut c_void,
                            &mut bp as *mut _ as *mut c_void,
                            &mut alp as *mut _ as *mut c_void,
                            &mut dtp as *mut _ as *mut c_void,
                            &mut ssp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut nkh as *mut _ as *mut c_void,
                            &mut nvh as *mut _ as *mut c_void,
                        ];
                        unsafe { self.eng.launch(self.eng.k_gated_delta_step, (cfg.linear_num_value_heads * 4) as u32, 128, &mut params)? };
                    }
                    {
                        let mut xp = self.sc.dn_out.ptr;
                        let mut gp = self.sc.z.ptr;
                        let mut wp = dn.norm_w.ptr;
                        let mut op = self.sc.dn_normed.ptr;
                        let mut dim = cfg.linear_value_head_dim as i32;
                        let mut eps = cfg.rms_norm_eps;
                        let mut act_mode = if cfg.output_gate_type.as_deref() == Some("sigmoid") { 1i32 } else { 0i32 };
                        let mut params: [*mut c_void; 7] = [
                            &mut xp as *mut _ as *mut c_void,
                            &mut gp as *mut _ as *mut c_void,
                            &mut wp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut dim as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                            &mut act_mode as *mut _ as *mut c_void,
                        ];
                        unsafe { self.eng.launch(self.eng.k_rmsnorm_gated, cfg.linear_num_value_heads as u32, 128, &mut params)? };
                    }
                    dn.out_proj.matvec(&self.eng, self.sc.dn_normed.ptr, self.sc.block_out.ptr)?;
                }
                AttnBlock::Full(qsa) => {
                    qsa.q_proj.matvec(&self.eng, self.sc.mixed.ptr, self.sc.q_gate.ptr)?;
                    qsa.k_proj.matvec(&self.eng, self.sc.mixed.ptr, self.sc.k_buf.ptr)?;
                    qsa.v_proj.matvec(&self.eng, self.sc.mixed.ptr, self.sc.v_buf.ptr)?;
                    {
                        let mut qgi = self.sc.q_gate.ptr;
                        let mut qo = self.sc.q_rot.ptr;
                        let mut go = self.sc.q_g.ptr;
                        let mut ki = self.sc.k_buf.ptr;
                        let mut vi = self.sc.v_buf.ptr;
                        let mut qnw = qsa.q_norm.ptr;
                        let mut knw = qsa.k_norm.ptr;
                        let mut kc = st.k_cache[qsa.kv_slot].ptr;
                        let mut vc = st.v_cache[qsa.kv_slot].ptr;
                        let mut sp = pos as i32;
                        let mut nqh = cfg.num_attention_heads as i32;
                        let mut nkvh = cfg.num_key_value_heads as i32;
                        let mut hd = cfg.head_dim as i32;
                        let mut rd = cfg.rotary_dim() as i32;
                        let mut ms = st.max_seq as i32;
                        let mut theta = cfg.rope_parameters.rope_theta;
                        let mut eps = cfg.rms_norm_eps;
                        let mut params: [*mut c_void; 17] = [
                            &mut qgi as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void,
                            &mut go as *mut _ as *mut c_void,
                            &mut ki as *mut _ as *mut c_void,
                            &mut vi as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void,
                            &mut knw as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void,
                            &mut vc as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut nqh as *mut _ as *mut c_void,
                            &mut nkvh as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut rd as *mut _ as *mut c_void,
                            &mut ms as *mut _ as *mut c_void,
                            &mut theta as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.eng.launch(
                                self.eng.k_qsa_qk_norm_rope_kv,
                                (cfg.num_attention_heads + cfg.num_key_value_heads) as u32,
                                cfg.head_dim as u32,
                                &mut params,
                            )?;
                        }
                    }
                    {
                        let mut qp = self.sc.q_rot.ptr;
                        let mut gp = self.sc.q_g.ptr;
                        let mut kc = st.k_cache[qsa.kv_slot].ptr;
                        let mut vc = st.v_cache[qsa.kv_slot].ptr;
                        let mut op = self.sc.qsa_out.ptr;
                        let mut sp = pos as i32;
                        let mut nqh = cfg.num_attention_heads as i32;
                        let mut nkvh = cfg.num_key_value_heads as i32;
                        let mut ms = st.max_seq as i32;
                        let mut sc = 1.0f32 / (cfg.head_dim as f32).sqrt();
                        let mut params: [*mut c_void; 10] = [
                            &mut qp as *mut _ as *mut c_void,
                            &mut gp as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void,
                            &mut vc as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut nqh as *mut _ as *mut c_void,
                            &mut nkvh as *mut _ as *mut c_void,
                            &mut ms as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                        ];
                        unsafe { self.eng.launch(self.eng.k_qsa_attn_gated, cfg.num_attention_heads as u32, 128, &mut params)? };
                    }
                    qsa.o_proj.matvec(&self.eng, self.sc.qsa_out.ptr, self.sc.block_out.ptr)?;
                }
            }
            self.run_hc_inject()?;

            // D. MLP Hyper-Connection Mix + Sparse MoE (8 Routed + 1 Shared)
            self.run_hc_mix(&layer.mlp_hc)?;

            // Shared expert (roda na GPU enquanto decidimos os 8 roteados!)
            layer.shared_gate.matvec(&self.eng, self.sc.mixed.ptr, self.sc.sh_gate.ptr)?;
            layer.shared_up.matvec(&self.eng, self.sc.mixed.ptr, self.sc.sh_up.ptr)?;
            {
                let mut gp = self.sc.sh_gate.ptr;
                let mut up = self.sc.sh_up.ptr;
                let mut op = self.sc.sh_mid.ptr;
                let mut n = cfg.shared_expert_intermediate_size as i32;
                let mut params: [*mut c_void; 4] = [
                    &mut gp as *mut _ as *mut c_void,
                    &mut up as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                unsafe { self.eng.launch(self.eng.k_swiglu, ((cfg.shared_expert_intermediate_size + 255) / 256) as u32, 256, &mut params)? };
            }
            layer.shared_down.matvec(&self.eng, self.sc.sh_mid.ptr, self.sc.sh_out.ptr)?;
            layer.shared_expert_gate.matvec(&self.eng, self.sc.mixed.ptr, self.sc.sh_scalar.ptr)?;

            // Roteador Top-8
            layer.router_gate.matvec(&self.eng, self.sc.mixed.ptr, self.sc.router_logits.ptr)?;
            {
                let mut lp = self.sc.router_logits.ptr;
                let mut ip = self.sc.top_idx.ptr;
                let mut wp = self.sc.top_w.ptr;
                let mut ne = cfg.num_experts as i32;
                let mut tk = cfg.num_experts_per_tok as i32;
                let mut params: [*mut c_void; 5] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut ip as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                unsafe { self.eng.launch(self.eng.k_moe_router_topk, 1, 256, &mut params)? };
            }
            // O caminho serial mantém a ordem de soma do top-k original.
            let started = exp_cache.router_profile.then(Instant::now);
            let (top_indices, top_weights, sh_gate_u16) = self.read_router_results(false)?;
            exp_cache.record_router_wait(started);
            let sh_gate_f = f32::from_bits((sh_gate_u16 as u32) << 16);
            let sh_sig = 1.0f32 / (1.0f32 + (-sh_gate_f).exp());

            // Inicializa `block_out` com `sigmoid(shared_expert_gate) * shared_out`
            {
                let mut ap = self.sc.block_out.ptr;
                let mut sp = self.sc.sh_out.ptr;
                let mut w = sh_sig;
                let mut n = h as i32;
                let mut zf = 1i32;
                let mut params: [*mut c_void; 5] = [
                    &mut ap as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                    &mut zf as *mut _ as *mut c_void,
                ];
                unsafe { self.eng.launch(self.eng.k_weighted_add, ((h + 255) / 256) as u32, 256, &mut params)? };
            }

            // Executa os 8 especialistas selecionados:
            // 1. Dispara imediatamente os HITS já residentes na VRAM (sobrepondo GPU com preparo CPU!)
            let run_expert = |gu: Wxe1GpuView, dn: Wxe1GpuView, ew: f32| -> Result<()> {
                gu.matvec(&self.eng, self.sc.mixed.ptr, self.sc.exp_gu.ptr)?;
                {
                    let mut gup = self.sc.exp_gu.ptr;
                    let mut mp = self.sc.exp_mid.ptr;
                    let mut inter = cfg.moe_intermediate_size as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut gup as *mut _ as *mut c_void,
                        &mut mp as *mut _ as *mut c_void,
                        &mut inter as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(
                            self.eng.k_moe_gate_up_swiglu,
                            ((cfg.moe_intermediate_size + 255) / 256) as u32,
                            256,
                            &mut params,
                        )?;
                    }
                }
                dn.matvec(&self.eng, self.sc.exp_mid.ptr, self.sc.exp_out.ptr)?;
                {
                    let mut ap = self.sc.block_out.ptr;
                    let mut sp = self.sc.exp_out.ptr;
                    let mut w = ew;
                    let mut n = h as i32;
                    let mut zf = 0i32;
                    let mut params: [*mut c_void; 5] = [
                        &mut ap as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                        &mut w as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                        &mut zf as *mut _ as *mut c_void,
                    ];
                    unsafe { self.eng.launch(self.eng.k_weighted_add, ((h + 255) / 256) as u32, 256, &mut params)? };
                }
                Ok(())
            };

            let mut miss_ids: Vec<usize> = Vec::new();
            let mut miss_ws: Vec<f32> = Vec::new();
            for (&eidx, &ew) in top_indices.iter().zip(top_weights.iter()) {
                if let Some((gu, dn)) = exp_cache.try_get_hit(li, eidx as usize) {
                    run_expert(gu, dn, ew)?;
                } else {
                    miss_ids.push(eidx as usize);
                    miss_ws.push(ew);
                }
            }
            // 2. Carrega todos os misses em paralelo (rayon + L2 RAM + Pinned DMA zero-alloc) e executa
            if !miss_ids.is_empty() {
                let views = exp_cache.load_misses_batch(&self.bundle, &self.eng, li, &miss_ids)?;
                for ((gu, dn), &ew) in views.into_iter().zip(miss_ws.iter()) {
                    run_expert(gu, dn, ew)?;
                }
            }
            self.run_hc_inject()?;
        }

        // Salva cópia do `hyper` pré-mixer para alimentar o MTP se ativo
        self.eng.copy_dtod_async(self.sc.last_hyper.ptr, self.sc.hyper.ptr, hc_h * 2)?;

        if !compute_logits {
            return Ok(None);
        }

        // Mistura final das 4 Hyper-Connections + lm_head + argmax
        self.run_hc_mix(&self.final_hc_mixer)?;
        self.lm_head.matvec(&self.eng, self.sc.mixed.ptr, self.sc.logits.ptr)?;
        {
            let mut lp = self.sc.logits.ptr;
            let mut tp = self.sc.tok_out.ptr;
            let mut null_ptr: CuDevicePtr = 0;
            let mut vs = cfg.vocab_size as i32;
            let mut params: [*mut c_void; 5] = [
                &mut lp as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut null_ptr as *mut _ as *mut c_void,
                &mut null_ptr as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_argmax_advance, 1, 256, &mut params)? };
        }
        self.eng.sync()?;
        let next_tok = self.eng.download_i32(&self.sc.tok_out, 1)?[0] as u32;
        Ok(Some(next_tok))
    }

    pub fn expert_cache_stats(&self) -> (u64, u64, f64, u64, f64, f64) {
        let e = self.experts.lock().unwrap();
        (e.hits, e.misses, e.hit_rate(), e.ram_hits, e.cold_extract_ms, e.dma_copy_ms)
    }

    pub(crate) fn router_profile_snapshot(&self) -> Option<(u64, f64)> {
        let cache = self.experts.lock().unwrap();
        cache.router_profile.then_some((cache.router_reads, cache.router_wait_ms))
    }

    pub(crate) fn report_router_profile(&self, start: Option<(u64, f64)>) {
        if let Some((reads, ms)) = start {
            let cache = self.experts.lock().unwrap();
            eprintln!(
                "[tensx-moe-profile] router_reads={} host_wait_ms={:.2} pinned={}",
                cache.router_reads - reads,
                cache.router_wait_ms - ms,
                self.router_pinned.is_some()
            );
        }
    }

    /// Gera `max_new_tokens` tokens (determinístico greedy) no `Qwen4-35B-A3B`.
    pub fn generate_greedy<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        if prompt_ids.is_empty() {
            bail!("Prompt vazio");
        }
        let router_profile = self.router_profile_snapshot();
        self.reset_state()?;
        let eos = self.cfg.eos_ids();

        let t_pre = Instant::now();
        let mut next_tok = 0u32;
        for (i, &tid) in prompt_ids.iter().enumerate() {
            let is_last = i + 1 == prompt_ids.len();
            if let Some(tok) = self.step_token(tid, i, is_last)? {
                next_tok = tok;
            }
        }
        let prefill_seconds = t_pre.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut latencies_ms = Vec::with_capacity(max_new_tokens);
        generated.push(next_tok);
        on_token(next_tok);
        if stop_on_eos && eos.contains(&next_tok) {
            self.report_router_profile(router_profile);
            return Ok(GenerationResult {
                generated_ids: generated,
                prefill_seconds,
                decode_seconds: 0.0,
                token_latencies_ms: latencies_ms,
                spec_proposed: 0,
                spec_accepted: 0,
            });
        }

        let t_dec = Instant::now();
        let mut pos = prompt_ids.len();
        while generated.len() < max_new_tokens && pos < self.state.lock().unwrap().max_seq - 1 {
            let ts = Instant::now();
            next_tok = self.step_token(next_tok, pos, true)?.unwrap();
            latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
            pos += 1;
            generated.push(next_tok);
            on_token(next_tok);
            if stop_on_eos && eos.contains(&next_tok) {
                break;
            }
        }
        let decode_seconds = t_dec.elapsed().as_secs_f64();
        self.report_router_profile(router_profile);
        Ok(GenerationResult {
            generated_ids: generated,
            prefill_seconds,
            decode_seconds,
            token_latencies_ms: latencies_ms,
            spec_proposed: 0,
            spec_accepted: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_hash_respects_eos_boundary() {
        let mults = vec![3i64, 5i64, 7i64];
        let sizes = vec![101i64, 103i64, 107i64, 109i64];
        let offs = vec![0i64, 101i64, 204i64, 311i64];
        let eos = 248044u64;
        // Sem EOS: janela [10, 20, 30] -> shift0=30, shift1=20, shift2=10
        let ids1 = Qwen4NGramTable::compute_row_ids(&[10, 20, 30], eos, 3, 2, &mults, &sizes, &offs);
        let m2 = (30i64 * 3) ^ (20i64 * 5);
        let m3 = m2 ^ (10i64 * 7);
        assert_eq!(ids1[0], (m2.rem_euclid(101) + 0) as usize);
        assert_eq!(ids1[1], (m2.rem_euclid(103) + 101) as usize);
        assert_eq!(ids1[2], (m3.rem_euclid(107) + 204) as usize);
        assert_eq!(ids1[3], (m3.rem_euclid(109) + 311) as usize);

        // Com EOS em pos-1: [10, eos, 30] -> shift0=30, shift1=eos, shift2=eos
        let ids2 = Qwen4NGramTable::compute_row_ids(&[10, eos, 30], eos, 3, 2, &mults, &sizes, &offs);
        let m2b = (30i64 * 3) ^ ((eos as i64) * 5);
        let m3b = m2b ^ ((eos as i64) * 7);
        assert_eq!(ids2[0], (m2b.rem_euclid(101) + 0) as usize);
        assert_eq!(ids2[2], (m3b.rem_euclid(107) + 204) as usize);
    }

    #[test]
    fn plan_expert_cache_slots_caps_to_free_vram() {
        let total_experts = 41 * 256;
        // 3000 MiB livres - 896 MiB de folga = 2104 MiB
        let free_after = 3000 * 1024 * 1024;
        let slots = plan_expert_cache_slots(
            1050,
            total_experts,
            EXPERT_SLOT_STRIDE,
            free_after,
            VRAM_HEADROOM_BYTES,
        );
        assert_eq!(slots, (free_after - VRAM_HEADROOM_BYTES) / EXPERT_SLOT_STRIDE);
        assert!(slots < 1050);
        assert!(slots * EXPERT_SLOT_STRIDE <= free_after - VRAM_HEADROOM_BYTES);

        assert_eq!(
            plan_expert_cache_slots(1050, total_experts, EXPERT_SLOT_STRIDE, 500 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            8
        );
        assert_eq!(
            plan_expert_cache_slots(1050, 0, EXPERT_SLOT_STRIDE, 8 * 1024 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            0
        );
        assert_eq!(
            plan_expert_cache_slots(0, total_experts, EXPERT_SLOT_STRIDE, 8 * 1024 * 1024 * 1024, VRAM_HEADROOM_BYTES),
            256
        );
    }
}

//! Extensão de alta velocidade do `Qwen4TensxModel`:
//! - **MTP nativo (`mtp.layers.0`)**: decodificação especulativa 100% sem perdas (lossless).
//! - **Verificação em lote WXE1 (`step_tokens_batch`, `T = 1..4`)**: lê os pesos densos e
//!   especialistas MoE compartilhados UMA ÚNICA VEZ para todo o lote de tokens.
//! - **Snapshot/Rollback DtoD assíncrono (`StateSnapshot`)**: garante paridade exata de estados
//!   recorrentes DeltaNet/PLE em caso de rejeição de rascunho.
//! - **QSA Indexer (`kv_len > 2048`)**: atenção esparsa de orçamento constante (512 blocos = 2.048 tok).

use crate::qwen4::{
    AttnBlock, HyperConnWeights, QsaWeights, Qwen4Layer, Qwen4Linear, Qwen4RuntimeState,
    Qwen4TextConfig, Qwen4TensxModel, MAX_BATCH, MAX_DECODE_BATCH, MAX_DMA_STAGING_SLOTS,
    PREFILL_BYPASS_SLOTS,
};
use crate::qwen4_vision::build_mrope_positions;
use crate::sampling::{sample_from_bf16_logits, SamplingParams, SplitMix64};
use crate::{GenerationResult, PrefillProgress};
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf, PinnedBuf, Wxe1GpuView};
use tensx_format::TensxBundle;

const IMAGE_PAD_TOKEN_ID: u32 = 248056;
const IM_END_TOKEN_ID: u32 = 248046;

/// Workspace reutilizável pré-alocado para `run_moe_layer_batch` (ZERO alocações por camada + 1 único sync de roteador!).
pub(crate) struct MoeBatchWorkspace {
    pub(crate) groups: Vec<Vec<(usize, f32)>>,
    pub(crate) active_eids: Vec<usize>,
    pub(crate) hit_groups: Vec<(Wxe1GpuView, Wxe1GpuView, usize)>,
    pub(crate) protected_slots: Vec<usize>,
    pub(crate) lru_miss_eids: Vec<usize>,
    pub(crate) bypass_miss_eids: Vec<usize>,
    pub(crate) router_pinned: PinnedBuf,
    pub(crate) top_w_off: usize,
    pub(crate) sh_gate_off: usize,
}

impl MoeBatchWorkspace {
    pub(crate) fn new(eng: &CudaEngine, cfg: &Qwen4TextConfig) -> Result<Self> {
        let ne = cfg.num_experts;
        let top_k = cfg.num_experts_per_tok;
        let top_idx_bytes = MAX_BATCH * top_k * 4;
        let top_w_off = (top_idx_bytes + 63) & !63;
        let top_w_bytes = MAX_BATCH * top_k * 4;
        let sh_gate_off = (top_w_off + top_w_bytes + 63) & !63;
        let total_bytes = sh_gate_off + MAX_BATCH * 2;
        let router_pinned = eng.alloc_pinned(total_bytes)?;
        let mut groups = Vec::with_capacity(ne);
        for _ in 0..ne {
            groups.push(Vec::with_capacity(4));
        }
        Ok(Self {
            groups,
            active_eids: Vec::with_capacity(ne),
            hit_groups: Vec::with_capacity(ne),
            protected_slots: Vec::with_capacity(ne),
            lru_miss_eids: Vec::with_capacity(ne),
            bypass_miss_eids: Vec::with_capacity(ne),
            router_pinned,
            top_w_off,
            sh_gate_off,
        })
    }

    #[inline]
    fn sh_gates_slice(&self, count: usize) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.router_pinned.ptr.add(self.sh_gate_off) as *const u16, count) }
    }

    fn populate_groups(&mut self, t: usize, top_k: usize) {
        let count = t * top_k;
        let top_indices = unsafe { std::slice::from_raw_parts(self.router_pinned.ptr as *const i32, count) };
        let top_weights = unsafe {
            std::slice::from_raw_parts(self.router_pinned.ptr.add(self.top_w_off) as *const f32, count)
        };
        for ti in 0..t {
            for k in 0..top_k {
                let eid = top_indices[ti * top_k + k] as usize;
                let ew = top_weights[ti * top_k + k];
                let g = &mut self.groups[eid];
                if g.is_empty() {
                    self.active_eids.push(eid);
                }
                g.push((ti, ew));
            }
        }
        // Mantém ordem crescente determinística (100% bit-exact com BTreeMap em acumulação BF16)
        self.active_eids.sort_unstable();
    }
}

/// Cabeça nativa de Multi-Token Prediction (`mtp.layers.0`, ~56 MiB WXE1 na VRAM).
pub(crate) struct MtpDraftHead {
    pub pre_fc_norm_embedding: DeviceBuf,
    pub pre_fc_norm_hidden: DeviceBuf,
    pub fc_embedding: Qwen4Linear,
    pub fc_hidden: Qwen4Linear,
    pub layer0: Qwen4Layer,
    pub hc_mixer: HyperConnWeights,
    pub expert_layer_idx: usize,
    pub kv_slot: usize,
}

impl MtpDraftHead {
    pub fn load(
        bundle: &TensxBundle,
        eng: &CudaEngine,
        cfg: &Qwen4TextConfig,
        kv_slot: usize,
        verify: bool,
    ) -> Result<Self> {
        let pre_fc_norm_embedding =
            eng.upload_bytes(&bundle.read_raw_bytes("mtp.pre_fc_norm_embedding.weight", verify)?.bytes)?;
        let pre_fc_norm_hidden =
            eng.upload_bytes(&bundle.read_raw_bytes("mtp.pre_fc_norm_hidden.weight", verify)?.bytes)?;
        let fc_embedding = Qwen4Linear::load(bundle, eng, "mtp.fc_embedding.weight", verify)?;
        let fc_hidden = Qwen4Linear::load(bundle, eng, "mtp.fc_hidden.weight", verify)?;

        let lp = "mtp.layers.0";
        let attn_hc = HyperConnWeights::load(bundle, eng, &format!("{}.attn_hyper_connection", lp), true, verify)?;
        let mlp_hc = HyperConnWeights::load(bundle, eng, &format!("{}.mlp_hyper_connection", lp), true, verify)?;
        let ap = format!("{}.self_attn", lp);
        let qsa = QsaWeights {
            q_proj: Qwen4Linear::load(bundle, eng, &format!("{}.q_proj.weight", ap), verify)?,
            k_proj: Qwen4Linear::load(bundle, eng, &format!("{}.k_proj.weight", ap), verify)?,
            v_proj: Qwen4Linear::load(bundle, eng, &format!("{}.v_proj.weight", ap), verify)?,
            o_proj: Qwen4Linear::load(bundle, eng, &format!("{}.o_proj.weight", ap), verify)?,
            q_norm: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.q_norm.weight", ap), verify)?.bytes)?,
            k_norm: eng.upload_bytes(&bundle.read_raw_bytes(&format!("{}.k_norm.weight", ap), verify)?.bytes)?,
            kv_slot,
            indexer: None,
        };
        let router_gate = Qwen4Linear::load(bundle, eng, &format!("{}.mlp.gate.weight", lp), verify)?;
        let shared_gate = Qwen4Linear::load(bundle, eng, &format!("{}.mlp.shared_expert.gate_proj.weight", lp), verify)?;
        let shared_up = Qwen4Linear::load(bundle, eng, &format!("{}.mlp.shared_expert.up_proj.weight", lp), verify)?;
        let shared_down = Qwen4Linear::load(bundle, eng, &format!("{}.mlp.shared_expert.down_proj.weight", lp), verify)?;
        let shared_expert_gate = Qwen4Linear::load(bundle, eng, &format!("{}.mlp.shared_expert_gate.weight", lp), verify)?;

        let hc_mixer = HyperConnWeights::load(bundle, eng, "mtp.hyper_connection_mixer", false, verify)?;
        let layer0 = Qwen4Layer {
            ple: None,
            attn_hc,
            attn: AttnBlock::Full(qsa),
            mlp_hc,
            router_gate,
            shared_gate,
            shared_up,
            shared_down,
            shared_expert_gate,
        };
        Ok(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer0,
            hc_mixer,
            expert_layer_idx: cfg.num_hidden_layers,
            kv_slot,
        })
    }

    pub fn nbytes(&self) -> usize {
        let mut s = self.pre_fc_norm_embedding.bytes
            + self.pre_fc_norm_hidden.bytes
            + self.fc_embedding.nbytes()
            + self.fc_hidden.nbytes()
            + self.hc_mixer.nbytes()
            + self.layer0.attn_hc.nbytes()
            + self.layer0.mlp_hc.nbytes()
            + self.layer0.router_gate.nbytes()
            + self.layer0.shared_gate.nbytes()
            + self.layer0.shared_up.nbytes()
            + self.layer0.shared_down.nbytes()
            + self.layer0.shared_expert_gate.nbytes();
        if let AttnBlock::Full(qsa) = &self.layer0.attn {
            s += qsa.q_proj.nbytes()
                + qsa.k_proj.nbytes()
                + qsa.v_proj.nbytes()
                + qsa.o_proj.nbytes()
                + qsa.q_norm.bytes
                + qsa.k_norm.bytes;
        }
        s
    }
}

/// Snapshot leve dos estados recorrentes (DeltaNet + PLE + QSA Indexer tail) para rollback/prefix-cache 100% lossless (~60 MiB VRAM).
pub(crate) struct StateSnapshot {
    pub conv_states: Vec<DeviceBuf>,
    pub ssm_states: Vec<DeviceBuf>,
    pub ple_conv_state: DeviceBuf,
    pub ple_token_ctx: Vec<u64>,
    pub idx_k_tail: Vec<DeviceBuf>,
    pub idx_groups_filled: Vec<usize>,
}

impl StateSnapshot {
    pub(crate) fn alloc_like(eng: &CudaEngine, st: &Qwen4RuntimeState) -> Result<Self> {
        let mut conv_states = Vec::with_capacity(st.conv_states.len());
        let mut ssm_states = Vec::with_capacity(st.ssm_states.len());
        for b in &st.conv_states {
            conv_states.push(eng.alloc(b.bytes)?);
        }
        for b in &st.ssm_states {
            ssm_states.push(eng.alloc(b.bytes)?);
        }
        let ple_conv_state = eng.alloc(st.ple_conv_state.bytes)?;
        let mut idx_k_tail = Vec::with_capacity(st.idx_k_tail.len());
        for b in &st.idx_k_tail {
            idx_k_tail.push(eng.alloc(b.bytes)?);
        }
        Ok(Self {
            conv_states,
            ssm_states,
            ple_conv_state,
            ple_token_ctx: st.ple_token_ctx.clone(),
            idx_k_tail,
            idx_groups_filled: st.idx_groups_filled.clone(),
        })
    }

    pub(crate) fn save_all(&mut self, eng: &CudaEngine, st: &Qwen4RuntimeState) -> Result<()> {
        for (dst, src) in self.conv_states.iter().zip(st.conv_states.iter()) {
            eng.copy_dtod_async(dst.ptr, src.ptr, dst.bytes)?;
        }
        for (dst, src) in self.ssm_states.iter().zip(st.ssm_states.iter()) {
            eng.copy_dtod_async(dst.ptr, src.ptr, dst.bytes)?;
        }
        eng.copy_dtod_async(self.ple_conv_state.ptr, st.ple_conv_state.ptr, st.ple_conv_state.bytes)?;
        self.ple_token_ctx.clone_from(&st.ple_token_ctx);
        for (dst, src) in self.idx_k_tail.iter().zip(st.idx_k_tail.iter()) {
            eng.copy_dtod_async(dst.ptr, src.ptr, dst.bytes)?;
        }
        self.idx_groups_filled.clone_from(&st.idx_groups_filled);
        Ok(())
    }

    fn save_layer_linear(&self, eng: &CudaEngine, st: &Qwen4RuntimeState, slot: usize) -> Result<()> {
        eng.copy_dtod_async(self.conv_states[slot].ptr, st.conv_states[slot].ptr, st.conv_states[slot].bytes)?;
        eng.copy_dtod_async(self.ssm_states[slot].ptr, st.ssm_states[slot].ptr, st.ssm_states[slot].bytes)?;
        Ok(())
    }

    fn save_layer_idx(&mut self, eng: &CudaEngine, st: &Qwen4RuntimeState, kv_slot: usize) -> Result<()> {
        eng.copy_dtod_async(self.idx_k_tail[kv_slot].ptr, st.idx_k_tail[kv_slot].ptr, st.idx_k_tail[kv_slot].bytes)?;
        self.idx_groups_filled[kv_slot] = st.idx_groups_filled[kv_slot];
        Ok(())
    }

    fn save_ple(&mut self, eng: &CudaEngine, st: &Qwen4RuntimeState) -> Result<()> {
        eng.copy_dtod_async(self.ple_conv_state.ptr, st.ple_conv_state.ptr, st.ple_conv_state.bytes)?;
        self.ple_token_ctx.clone_from(&st.ple_token_ctx);
        Ok(())
    }

    pub(crate) fn restore(&self, eng: &CudaEngine, st: &mut Qwen4RuntimeState) -> Result<()> {
        for (dst, src) in st.conv_states.iter().zip(self.conv_states.iter()) {
            eng.copy_dtod_async(dst.ptr, src.ptr, dst.bytes)?;
        }
        for (dst, src) in st.ssm_states.iter().zip(self.ssm_states.iter()) {
            eng.copy_dtod_async(dst.ptr, src.ptr, dst.bytes)?;
        }
        eng.copy_dtod_async(st.ple_conv_state.ptr, self.ple_conv_state.ptr, st.ple_conv_state.bytes)?;
        st.ple_token_ctx.clone_from(&self.ple_token_ctx);
        for (dst, src) in st.idx_k_tail.iter().zip(self.idx_k_tail.iter()) {
            eng.copy_dtod_async(dst.ptr, src.ptr, dst.bytes)?;
        }
        st.idx_groups_filled.clone_from(&self.idx_groups_filled);
        Ok(())
    }
}

const MAX_RAM_PREFIX_CONVS: usize = 4;

/// Snapshot completo de uma conversa em RAM DDR5 (0 bytes de VRAM extra! Restaura em ~4 ms via PCIe 4.0).
pub(crate) struct RamPrefixEntry {
    pub tokens: Vec<u32>,
    pub conv_states: Vec<Vec<u8>>,
    pub ssm_states: Vec<Vec<u8>>,
    pub ple_conv_state: Vec<u8>,
    pub ple_token_ctx: Vec<u64>,
    pub idx_k_tail: Vec<Vec<u8>>,
    pub idx_groups_filled: Vec<usize>,
    pub k_slices: Vec<Vec<Vec<u8>>>,
    pub v_slices: Vec<Vec<Vec<u8>>>,
    pub idx_k_comp_slices: Vec<Vec<u8>>,
    pub last_used: u64,
}

impl RamPrefixEntry {
    fn capture(
        eng: &CudaEngine,
        cfg: &Qwen4TextConfig,
        st: &Qwen4RuntimeState,
        tokens: Vec<u32>,
        last_used: u64,
    ) -> Result<Self> {
        eng.sync()?;
        let mut conv_states = Vec::with_capacity(st.conv_states.len());
        for b in &st.conv_states {
            conv_states.push(eng.download_bytes_range(b.ptr, b.bytes)?);
        }
        let mut ssm_states = Vec::with_capacity(st.ssm_states.len());
        for b in &st.ssm_states {
            ssm_states.push(eng.download_bytes_range(b.ptr, b.bytes)?);
        }
        let ple_conv_state = eng.download_bytes_range(st.ple_conv_state.ptr, st.ple_conv_state.bytes)?;
        let mut idx_k_tail = Vec::with_capacity(st.idx_k_tail.len());
        for b in &st.idx_k_tail {
            idx_k_tail.push(eng.download_bytes_range(b.ptr, b.bytes)?);
        }

        let kv_len = tokens.len();
        let slice_bytes = kv_len * cfg.head_dim * 2;
        let head_stride = st.max_seq * cfg.head_dim * 2;
        let mut k_slices = Vec::with_capacity(st.k_cache.len());
        let mut v_slices = Vec::with_capacity(st.v_cache.len());
        let mut idx_k_comp_slices = Vec::with_capacity(st.idx_k_comp.len());
        for slot in 0..st.k_cache.len() {
            let mut ks = Vec::with_capacity(cfg.num_key_value_heads);
            let mut vs = Vec::with_capacity(cfg.num_key_value_heads);
            for h in 0..cfg.num_key_value_heads {
                let off = (h * head_stride) as u64;
                ks.push(eng.download_bytes_range(st.k_cache[slot].ptr + off, slice_bytes)?);
                vs.push(eng.download_bytes_range(st.v_cache[slot].ptr + off, slice_bytes)?);
            }
            k_slices.push(ks);
            v_slices.push(vs);
            let g = st.idx_groups_filled[slot];
            let comp = if g > 0 {
                eng.download_bytes_range(st.idx_k_comp[slot].ptr, g * 128 * 2)?
            } else {
                Vec::new()
            };
            idx_k_comp_slices.push(comp);
        }

        Ok(Self {
            tokens,
            conv_states,
            ssm_states,
            ple_conv_state,
            ple_token_ctx: st.ple_token_ctx.clone(),
            idx_k_tail,
            idx_groups_filled: st.idx_groups_filled.clone(),
            k_slices,
            v_slices,
            idx_k_comp_slices,
            last_used,
        })
    }

    fn restore(&self, eng: &CudaEngine, cfg: &Qwen4TextConfig, st: &mut Qwen4RuntimeState) -> Result<()> {
        for (dst, src) in st.conv_states.iter().zip(self.conv_states.iter()) {
            eng.upload_bytes_range(dst.ptr, src)?;
        }
        for (dst, src) in st.ssm_states.iter().zip(self.ssm_states.iter()) {
            eng.upload_bytes_range(dst.ptr, src)?;
        }
        eng.upload_bytes_range(st.ple_conv_state.ptr, &self.ple_conv_state)?;
        st.ple_token_ctx.clone_from(&self.ple_token_ctx);
        for (dst, src) in st.idx_k_tail.iter().zip(self.idx_k_tail.iter()) {
            eng.upload_bytes_range(dst.ptr, src)?;
        }
        st.idx_groups_filled.clone_from(&self.idx_groups_filled);

        let head_stride = st.max_seq * cfg.head_dim * 2;
        for slot in 0..st.k_cache.len() {
            for h in 0..cfg.num_key_value_heads {
                let off = (h * head_stride) as u64;
                eng.upload_bytes_range(st.k_cache[slot].ptr + off, &self.k_slices[slot][h])?;
                eng.upload_bytes_range(st.v_cache[slot].ptr + off, &self.v_slices[slot][h])?;
            }
            if !self.idx_k_comp_slices[slot].is_empty() {
                eng.upload_bytes_range(st.idx_k_comp[slot].ptr, &self.idx_k_comp_slices[slot])?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum PrefixMatchSource {
    Gpu(usize),
    Ram(usize),
    SystemRam,
}

/// Checkpoint de prefixo para reutilizar KV + estados DeltaNet/PLE entre turnos e entre conversas simultâneas!
pub(crate) struct PrefixSlot {
    pub tokens: Vec<u32>,
    pub snap: StateSnapshot,
    pub valid: bool,
}

pub(crate) struct PrefixCacheState {
    pub slots: Vec<PrefixSlot>,              // Slot ativo em VRAM (~60 MiB, restaura em 0,12 ms DtoD)
    pub ram_entries: Vec<RamPrefixEntry>,    // LRU de até 4 conversas em RAM DDR5 (0 VRAM extra, ~4 ms PCIe)
    pub system_checkpoint: Option<RamPrefixEntry>, // Checkpoint dedicado de `system + tools` (NUNCA despejado pelo LRU!)
    pub clock: u64,
    pub hits: u64,
    pub ram_hits: u64,
    pub tokens_saved: u64,
}

impl PrefixCacheState {
    fn new(eng: &CudaEngine, st: &Qwen4RuntimeState) -> Result<Self> {
        let s0 = PrefixSlot {
            tokens: Vec::new(),
            snap: StateSnapshot::alloc_like(eng, st)?,
            valid: false,
        };
        Ok(Self {
            slots: vec![s0],
            ram_entries: Vec::with_capacity(MAX_RAM_PREFIX_CONVS),
            system_checkpoint: None,
            clock: 0,
            hits: 0,
            ram_hits: 0,
            tokens_saved: 0,
        })
    }

    fn best_match(&self, prompt: &[u32]) -> Option<(PrefixMatchSource, usize)> {
        let max_usable = prompt.len().saturating_sub(1);
        let mut best: Option<(PrefixMatchSource, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if !slot.valid || slot.tokens.len() < 4 || slot.tokens.len() > max_usable {
                continue;
            }
            if prompt.starts_with(&slot.tokens) {
                let len = slot.tokens.len();
                if best.map(|(_, bl)| len > bl).unwrap_or(true) {
                    best = Some((PrefixMatchSource::Gpu(idx), len));
                }
            }
        }
        for (idx, entry) in self.ram_entries.iter().enumerate() {
            if entry.tokens.len() < 4 || entry.tokens.len() > max_usable {
                continue;
            }
            if prompt.starts_with(&entry.tokens) {
                let len = entry.tokens.len();
                // Empate fica no GPU slot (0,12 ms); RAM vence se for prefixo estritamente mais longo
                if best.map(|(_, bl)| len > bl).unwrap_or(true) {
                    best = Some((PrefixMatchSource::Ram(idx), len));
                }
            }
        }
        if let Some(sys) = &self.system_checkpoint {
            if sys.tokens.len() >= 4 && sys.tokens.len() <= max_usable && prompt.starts_with(&sys.tokens) {
                let len = sys.tokens.len();
                if best.map(|(_, bl)| len > bl).unwrap_or(true) {
                    best = Some((PrefixMatchSource::SystemRam, len));
                }
            }
        }
        best
    }

    fn save_ram_entry(&mut self, entry: RamPrefixEntry) {
        // Se já existe entrada idêntica ou prefixo da mesma conversa, atualiza no lugar (não desperdiça slots LRU)
        if let Some(pos) = self
            .ram_entries
            .iter()
            .position(|e| e.tokens == entry.tokens || entry.tokens.starts_with(&e.tokens))
        {
            self.ram_entries[pos] = entry;
            return;
        }
        if self.ram_entries.len() < MAX_RAM_PREFIX_CONVS {
            self.ram_entries.push(entry);
        } else if let Some((lru_idx, _)) = self
            .ram_entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
        {
            self.ram_entries[lru_idx] = entry;
        }
    }

    fn has_exact_ram_entry(&self, prefix: &[u32]) -> bool {
        self.ram_entries.iter().any(|e| e.tokens.as_slice() == prefix)
    }

    fn invalidate_beyond(&mut self, start_pos: usize) {
        for slot in &mut self.slots {
            if slot.valid && slot.tokens.len() > start_pos {
                slot.valid = false;
            }
        }
    }
}

impl Qwen4TensxModel {
    fn ensure_snapshots(&self, count: usize, st: &Qwen4RuntimeState) -> Result<()> {
        let mut guard = self.snaps.lock().unwrap();
        let need = guard.as_ref().map(|v| v.len() < count).unwrap_or(true);
        if need {
            let mut snaps = Vec::with_capacity(count);
            for _ in 0..count {
                snaps.push(StateSnapshot::alloc_like(&self.eng, st)?);
            }
            *guard = Some(snaps);
        }
        Ok(())
    }

    fn run_hc_mix_batch(&self, hc: &HyperConnWeights, t: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        let c = self.cfg.hc_count;
        self.run_rmsnorm_q4_batch(self.sc.hyper.ptr, hc.hc_norm.ptr, self.sc.hc_normed.ptr, h, c, t)?;
        hc.down.matmul_batch(&self.eng, self.sc.hc_normed.ptr, self.sc.hc_low.ptr, t)?;
        {
            let mut xp = self.sc.hc_low.ptr;
            let mut n = (t * self.cfg.hc_lowrank) as i32;
            let mut inv_hc = 1.0f32 / (c as f32);
            let mut params: [*mut c_void; 3] = [
                &mut xp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            unsafe {
                self.eng.launch(
                    self.eng.k_silu_div,
                    ((t * self.cfg.hc_lowrank + 255) / 256) as u32,
                    256,
                    &mut params,
                )?;
            }
        }
        hc.up.matmul_batch(&self.eng, self.sc.hc_low.ptr, self.sc.hc_up.ptr, t)?;
        {
            let mut np = self.sc.hc_normed.ptr;
            let mut up = self.sc.hc_up.ptr;
            let mut mp = self.sc.mixed.ptr;
            let mut hs = h as i32;
            let mut hc_i = c as i32;
            let mut nt = t as i32;
            let mut params: [*mut c_void; 6] = [
                &mut np as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut mp as *mut _ as *mut c_void,
                &mut hs as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_hc_mix, ((t * h + 255) / 256) as u32, 256, &mut params)? };
        }
        if let Some(inj) = &hc.inject {
            inj.matmul_batch(&self.eng, self.sc.hc_normed.ptr, self.sc.hc_inj.ptr, t)?;
        }
        Ok(())
    }

    fn run_hc_inject_batch(&self, t: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        let c = self.cfg.hc_count;
        let total = t * h * c;
        let mut hp = self.sc.hyper.ptr;
        let mut bp = self.sc.block_out.ptr;
        let mut ip = self.sc.hc_inj.ptr;
        let mut hs = h as i32;
        let mut hc_i = c as i32;
        let mut nt = t as i32;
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

    /// Atualiza e consulta o QSA Indexer 100% na GPU (ZERO roundtrip CPU quando `pos + 1 <= 2048`).
    fn run_qsa_attention_with_indexer(
        &self,
        qsa: &QsaWeights,
        st: &mut Qwen4RuntimeState,
        snaps: &mut Option<Vec<StateSnapshot>>,
        save_snaps: bool,
        start_pos: usize,
        t: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;

        if let Some(indexer) = &qsa.indexer {
            let mut need_sparse = false;
            for ti in 0..t {
                let pos = start_pos + ti;
                let mix_ptr = self.sc.mixed.ptr + (ti * h * 2) as u64;
                indexer.index_qk_proj.matvec(&self.eng, mix_ptr, self.sc.idx_qk.ptr)?;
                // Normaliza Q [4,128] + Partial RoPE + atualiza k_tail/k_comp 100% na GPU!
                {
                    let mut qkp = self.sc.idx_qk.ptr;
                    let mut qlw = indexer.q_layernorm.ptr;
                    let mut klw = indexer.k_layernorm.ptr;
                    let mut ktp = st.idx_k_tail[qsa.kv_slot].ptr;
                    let mut kcp = st.idx_k_comp[qsa.kv_slot].ptr;
                    let mut pos_i = pos as i32;
                    let mut rdim = cfg.rotary_dim() as i32;
                    let mut theta = cfg.rope_parameters.rope_theta;
                    let mut eps = cfg.rms_norm_eps;
                    let mut params: [*mut c_void; 9] = [
                        &mut qkp as *mut _ as *mut c_void,
                        &mut qlw as *mut _ as *mut c_void,
                        &mut klw as *mut _ as *mut c_void,
                        &mut ktp as *mut _ as *mut c_void,
                        &mut kcp as *mut _ as *mut c_void,
                        &mut pos_i as *mut _ as *mut c_void,
                        &mut rdim as *mut _ as *mut c_void,
                        &mut theta as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(self.eng.k_qsa_indexer_update, 5, 128, &mut params)?;
                    }
                }
                if (pos & 3) == 3 {
                    st.idx_groups_filled[qsa.kv_slot] = (pos >> 2) + 1;
                }
                if save_snaps && ti + 1 < t {
                    if let Some(sv) = snaps.as_mut() {
                        sv[ti].save_layer_idx(&self.eng, st, qsa.kv_slot)?;
                    }
                }

                if pos + 1 > 2048 {
                    need_sparse = true;
                    let n_groups = st.idx_groups_filled[qsa.kv_slot];
                    let mut qp = self.sc.idx_qk.ptr;
                    let mut kp = st.idx_k_comp[qsa.kv_slot].ptr;
                    let mut sp = self.sc.idx_scores.ptr;
                    let mut ng = n_groups as i32;
                    let mut params: [*mut c_void; 4] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kp as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                        &mut ng as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(
                            self.eng.k_qsa_indexer_score,
                            ((n_groups + 127) / 128) as u32,
                            128,
                            &mut params,
                        )?;
                    }
                    self.eng.sync()?;
                    let scores = self.eng.download_f32(&self.sc.idx_scores, n_groups)?;
                    let mut order: Vec<usize> = (0..n_groups).collect();
                    let k_blk = 512.min(n_groups);
                    order.select_nth_unstable_by(k_blk.saturating_sub(1), |&a, &b| {
                        scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let mut sel: Vec<i32> = Vec::with_capacity(2052);
                    for &g in &order[..k_blk] {
                        let base = (g * 4) as i32;
                        sel.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
                    }
                    for tail_pos in (n_groups * 4)..=(pos) {
                        sel.push(tail_pos as i32);
                    }
                    self.eng.upload_i32_async(&self.sc.idx_sel, &sel)?;

                    let mut qp2 = self.sc.q_rot.ptr + (ti * q_dim * 2) as u64;
                    let mut gp2 = self.sc.q_g.ptr + (ti * q_dim * 2) as u64;
                    let mut kc = st.k_cache[qsa.kv_slot].ptr;
                    let mut vc = st.v_cache[qsa.kv_slot].ptr;
                    let mut selp = self.sc.idx_sel.ptr;
                    let mut op = self.sc.qsa_out.ptr + (ti * q_dim * 2) as u64;
                    let mut nsel = sel.len() as i32;
                    let mut nqh = cfg.num_attention_heads as i32;
                    let mut nkvh = cfg.num_key_value_heads as i32;
                    let mut ms = st.max_seq as i32;
                    let mut sc = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    let mut params: [*mut c_void; 11] = [
                        &mut qp2 as *mut _ as *mut c_void,
                        &mut gp2 as *mut _ as *mut c_void,
                        &mut kc as *mut _ as *mut c_void,
                        &mut vc as *mut _ as *mut c_void,
                        &mut selp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nsel as *mut _ as *mut c_void,
                        &mut nqh as *mut _ as *mut c_void,
                        &mut nkvh as *mut _ as *mut c_void,
                        &mut ms as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(
                            self.eng.k_qsa_attn_sparse_gated,
                            cfg.num_attention_heads as u32,
                            128,
                            &mut params,
                        )?;
                    }
                } else if need_sparse {
                    // Caso misto (raro): fallback por token quando lote cruza 2048
                    let mut qp2 = self.sc.q_rot.ptr + (ti * q_dim * 2) as u64;
                    let mut gp2 = self.sc.q_g.ptr + (ti * q_dim * 2) as u64;
                    let mut kc = st.k_cache[qsa.kv_slot].ptr;
                    let mut vc = st.v_cache[qsa.kv_slot].ptr;
                    let mut op = self.sc.qsa_out.ptr + (ti * q_dim * 2) as u64;
                    let mut sp = pos as i32;
                    let mut nqh = cfg.num_attention_heads as i32;
                    let mut nkvh = cfg.num_key_value_heads as i32;
                    let mut ms = st.max_seq as i32;
                    let mut sc = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    let mut params: [*mut c_void; 10] = [
                        &mut qp2 as *mut _ as *mut c_void,
                        &mut gp2 as *mut _ as *mut c_void,
                        &mut kc as *mut _ as *mut c_void,
                        &mut vc as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                        &mut nqh as *mut _ as *mut c_void,
                        &mut nkvh as *mut _ as *mut c_void,
                        &mut ms as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(self.eng.k_qsa_attn_gated, cfg.num_attention_heads as u32, 128, &mut params)?;
                    }
                }
            }
            if need_sparse {
                // Caso raro em que ti=0..k foi <= 2048 e ti=k+1 foi > 2048: preenche os primeiros ti <= 2048 se houver
                for ti in 0..t {
                    let pos = start_pos + ti;
                    if pos + 1 <= 2048 {
                        let mut qp2 = self.sc.q_rot.ptr + (ti * q_dim * 2) as u64;
                        let mut gp2 = self.sc.q_g.ptr + (ti * q_dim * 2) as u64;
                        let mut kc = st.k_cache[qsa.kv_slot].ptr;
                        let mut vc = st.v_cache[qsa.kv_slot].ptr;
                        let mut op = self.sc.qsa_out.ptr + (ti * q_dim * 2) as u64;
                        let mut sp = pos as i32;
                        let mut nqh = cfg.num_attention_heads as i32;
                        let mut nkvh = cfg.num_key_value_heads as i32;
                        let mut ms = st.max_seq as i32;
                        let mut sc = 1.0f32 / (cfg.head_dim as f32).sqrt();
                        let mut params: [*mut c_void; 10] = [
                            &mut qp2 as *mut _ as *mut c_void,
                            &mut gp2 as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void,
                            &mut vc as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut nqh as *mut _ as *mut c_void,
                            &mut nkvh as *mut _ as *mut c_void,
                            &mut ms as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.eng.launch(self.eng.k_qsa_attn_gated, cfg.num_attention_heads as u32, 128, &mut params)?;
                        }
                    }
                }
                return Ok(());
            }
        }

        // Caminho rápido sem Indexer (max_seq <= 2048): todos os T tokens em 1 único launch!
        let mut qp = self.sc.q_rot.ptr;
        let mut gp = self.sc.q_g.ptr;
        let mut kc = st.k_cache[qsa.kv_slot].ptr;
        let mut vc = st.v_cache[qsa.kv_slot].ptr;
        let mut op = self.sc.qsa_out.ptr;
        let mut sp = start_pos as i32;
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
        unsafe {
            self.eng.launch(
                self.eng.k_qsa_attn_gated,
                (t * cfg.num_attention_heads) as u32,
                128,
                &mut params,
            )
        }
    }

    /// Executa MoE (1 Shared + Top-8 Routed) em lote de `t` tokens (`1 <= t <= MAX_BATCH`),
    /// agrupando especialistas repetidos entre os tokens para ler cada especialista WXE1 **UMA ÚNICA VEZ**,
    /// com ZERO alocações por camada e janela circular `bypass-LRU` para misses `m == 1` em prefill!
    fn run_moe_layer_batch(
        &self,
        layer: &Qwen4Layer,
        exp_cache: &mut crate::qwen4::ExpertLruCache,
        moe_ws: &mut MoeBatchWorkspace,
        expert_layer_idx: usize,
        t: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let top_k = cfg.num_experts_per_tok;

        // Shared expert em lote
        layer.shared_gate.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.sh_gate.ptr, t)?;
        layer.shared_up.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.sh_up.ptr, t)?;
        {
            let mut gp = self.sc.sh_gate.ptr;
            let mut up = self.sc.sh_up.ptr;
            let mut op = self.sc.sh_mid.ptr;
            let mut n = (t * sh_inter) as i32;
            let mut params: [*mut c_void; 4] = [
                &mut gp as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.eng.launch(self.eng.k_swiglu, ((t * sh_inter + 255) / 256) as u32, 256, &mut params)?;
            }
        }
        layer.shared_down.matmul_batch(&self.eng, self.sc.sh_mid.ptr, self.sc.sh_out.ptr, t)?;
        layer.shared_expert_gate.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.sh_scalar.ptr, t)?;

        // Roteador Top-8 em lote: 3 cópias DtoH assíncronas para 1 PinnedBuf + 1 ÚNICO sync!
        layer.router_gate.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.router_logits.ptr, t)?;
        {
            let mut lp = self.sc.router_logits.ptr;
            let mut ip = self.sc.top_idx.ptr;
            let mut wp = self.sc.top_w.ptr;
            let mut ne = cfg.num_experts as i32;
            let mut tk = top_k as i32;
            let mut params: [*mut c_void; 5] = [
                &mut lp as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut wp as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_moe_router_topk, t as u32, 256, &mut params)? };
        }
        // Na geração de um token, o caminho agrupado mantém pesos e gate na GPU.
        if t == 1 {
            if let Some(ws) = &self.moe_decode {
                return self.run_grouped_moe(expert_layer_idx, exp_cache, &mut ws.lock().unwrap());
            }
        }
        let router_started = exp_cache.router_profile.then(Instant::now);
        unsafe {
            self.eng.download_dtoh_async(moe_ws.router_pinned.ptr, self.sc.top_idx.ptr, t * top_k * 4)?;
            self.eng.download_dtoh_async(
                moe_ws.router_pinned.ptr.add(moe_ws.top_w_off),
                self.sc.top_w.ptr,
                t * top_k * 4,
            )?;
            self.eng.download_dtoh_async(
                moe_ws.router_pinned.ptr.add(moe_ws.sh_gate_off),
                self.sc.sh_scalar.ptr,
                t * 2,
            )?;
        }
        self.eng.sync()?;
        exp_cache.record_router_wait(router_started);

        {
            let sh_gates = moe_ws.sh_gates_slice(t);
            for (ti, &sg_u16) in sh_gates.iter().enumerate() {
                let sg_f = f32::from_bits((sg_u16 as u32) << 16);
                let sh_sig = 1.0f32 / (1.0f32 + (-sg_f).exp());
                let mut ap = self.sc.block_out.ptr + (ti * h * 2) as u64;
                let mut sp = self.sc.sh_out.ptr + (ti * h * 2) as u64;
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
        }

        // Limpa apenas os especialistas ativos da camada anterior (ZERO alocações!)
        for &eid in &moe_ws.active_eids {
            moe_ws.groups[eid].clear();
        }
        moe_ws.active_eids.clear();
        moe_ws.hit_groups.clear();
        moe_ws.protected_slots.clear();
        moe_ws.lru_miss_eids.clear();
        moe_ws.bypass_miss_eids.clear();

        // Agrupa especialistas distintos entre os T tokens do lote em O(T * top_k) sem heap!
        moe_ws.populate_groups(t, top_k);

        let run_expert_group = |gu: Wxe1GpuView, dn: Wxe1GpuView, items: &[(usize, f32)]| -> Result<()> {
            let m = items.len();
            if m == 1 {
                let (ti, ew) = items[0];
                let x_ptr = self.sc.mixed.ptr + (ti * h * 2) as u64;
                gu.matvec(&self.eng, x_ptr, self.sc.exp_gu.ptr)?;
                {
                    let mut gup = self.sc.exp_gu.ptr;
                    let mut mp = self.sc.exp_mid.ptr;
                    let mut iv = inter as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut gup as *mut _ as *mut c_void,
                        &mut mp as *mut _ as *mut c_void,
                        &mut iv as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(self.eng.k_moe_gate_up_swiglu, ((inter + 255) / 256) as u32, 256, &mut params)?;
                    }
                }
                dn.matvec(&self.eng, self.sc.exp_mid.ptr, self.sc.exp_out.ptr)?;
                let mut ap = self.sc.block_out.ptr + (ti * h * 2) as u64;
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
            } else {
                // Reúne os `m` vetores `mixed[ti]` -> lê o especialista WXE1 UMA ÚNICA VEZ para todos!
                for (j, &(ti, _)) in items.iter().enumerate() {
                    self.eng.copy_dtod_async(
                        self.sc.exp_in.ptr + (j * h * 2) as u64,
                        self.sc.mixed.ptr + (ti * h * 2) as u64,
                        h * 2,
                    )?;
                }
                gu.matmul_small_batch(&self.eng, self.sc.exp_in.ptr, self.sc.exp_gu.ptr, m)?;
                for j in 0..m {
                    let mut gup = self.sc.exp_gu.ptr + (j * 2 * inter * 2) as u64;
                    let mut mp = self.sc.exp_mid.ptr + (j * inter * 2) as u64;
                    let mut iv = inter as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut gup as *mut _ as *mut c_void,
                        &mut mp as *mut _ as *mut c_void,
                        &mut iv as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(self.eng.k_moe_gate_up_swiglu, ((inter + 255) / 256) as u32, 256, &mut params)?;
                    }
                }
                dn.matmul_small_batch(&self.eng, self.sc.exp_mid.ptr, self.sc.exp_out.ptr, m)?;
                for (j, &(ti, ew)) in items.iter().enumerate() {
                    let mut ap = self.sc.block_out.ptr + (ti * h * 2) as u64;
                    let mut sp = self.sc.exp_out.ptr + (j * h * 2) as u64;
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
            }
            Ok(())
        };

        // 1. Classifica HITS vs MISSES (LRU principal vs bypass-LRU para m==1 em prefill grande t >= 8)
        let allow_bypass = t >= 8
            && expert_layer_idx != exp_cache.mtp_layer_idx
            && exp_cache.bypass_slot_count() > 0;
        for &eid in &moe_ws.active_eids {
            if let Some((slot, gu, dn)) = exp_cache.try_get_hit_with_slot(expert_layer_idx, eid) {
                moe_ws.protected_slots.push(slot);
                moe_ws.hit_groups.push((gu, dn, eid));
            } else if allow_bypass && moe_ws.groups[eid].len() == 1 {
                moe_ws.bypass_miss_eids.push(eid);
            } else {
                moe_ws.lru_miss_eids.push(eid);
            }
        }

        // 2. Fase A: enfileira a primeira fatia de misses no `dma_stream` ANTES de rodar os HITS (máxima sobreposição PCIe!)
        let main_avail = exp_cache.main_lru_available(expert_layer_idx, &moe_ws.protected_slots);
        let first_lru_n = moe_ws
            .lru_miss_eids
            .len()
            .min(MAX_DMA_STAGING_SLOTS)
            .min(main_avail);
        let first_lru_views = if first_lru_n > 0 {
            exp_cache.load_misses_on_dma(
                &self.bundle,
                &self.eng,
                expert_layer_idx,
                &moe_ws.lru_miss_eids[..first_lru_n],
                &moe_ws.protected_slots,
                false,
            )?
        } else {
            Vec::new()
        };

        let first_bypass_n = if first_lru_n == 0 && !moe_ws.bypass_miss_eids.is_empty() {
            let bypass_avail = exp_cache.bypass_available(&moe_ws.protected_slots);
            moe_ws
                .bypass_miss_eids
                .len()
                .min(PREFILL_BYPASS_SLOTS)
                .min(bypass_avail)
        } else {
            0
        };
        let first_bypass_views = if first_bypass_n > 0 {
            exp_cache.load_misses_on_dma(
                &self.bundle,
                &self.eng,
                expert_layer_idx,
                &moe_ws.bypass_miss_eids[..first_bypass_n],
                &moe_ws.protected_slots,
                true,
            )?
        } else {
            Vec::new()
        };

        // Em um token, a ordem das somas BF16 deve independer dos hits no cache.
        // Os misses já estão no stream DMA. Aguarde cada um na ordem dos IDs.
        if t == 1 && first_lru_n == moe_ws.lru_miss_eids.len() {
            for &eid in &moe_ws.active_eids {
                if let Some(&(gu, dn, _)) = moe_ws.hit_groups.iter().find(|&&(_, _, id)| id == eid) {
                    run_expert_group(gu, dn, &moe_ws.groups[eid])?;
                } else if let Some(i) = moe_ws.lru_miss_eids.iter().position(|&id| id == eid) {
                    let (gu, dn, event) = first_lru_views[i];
                    self.eng.compute_wait_dma(event)?;
                    run_expert_group(gu, dn, &moe_ws.groups[eid])?;
                }
            }
        } else {
            // Em lotes, sobrepõe os hits à transferência dos misses.
            for &(gu, dn, eid) in &moe_ws.hit_groups {
                run_expert_group(gu, dn, &moe_ws.groups[eid])?;
            }
            for ((gu, dn, ev_idx), &eid) in first_lru_views.into_iter().zip(moe_ws.lru_miss_eids[..first_lru_n].iter()) {
                self.eng.compute_wait_dma(ev_idx)?;
                run_expert_group(gu, dn, &moe_ws.groups[eid])?;
            }
            for ((gu, dn, ev_idx), &eid) in first_bypass_views
                .into_iter()
                .zip(moe_ws.bypass_miss_eids[..first_bypass_n].iter())
            {
                self.eng.compute_wait_dma(ev_idx)?;
                run_expert_group(gu, dn, &moe_ws.groups[eid])?;
            }
        }

        // 5. Fase D: fatias restantes de `lru_miss_eids` (em blocos seguros <= MAX_DMA_STAGING_SLOTS)
        let lru_chunk_cap = MAX_DMA_STAGING_SLOTS.min(exp_cache.main_lru_capacity(expert_layer_idx).max(1));
        let mut lru_off = first_lru_n;
        while lru_off < moe_ws.lru_miss_eids.len() {
            let end = (lru_off + lru_chunk_cap).min(moe_ws.lru_miss_eids.len());
            self.eng.dma_wait_compute()?;
            let views = exp_cache.load_misses_on_dma(
                &self.bundle,
                &self.eng,
                expert_layer_idx,
                &moe_ws.lru_miss_eids[lru_off..end],
                &[],
                false,
            )?;
            for ((gu, dn, ev_idx), &eid) in views.into_iter().zip(moe_ws.lru_miss_eids[lru_off..end].iter()) {
                self.eng.compute_wait_dma(ev_idx)?;
                run_expert_group(gu, dn, &moe_ws.groups[eid])?;
            }
            lru_off = end;
        }

        // 6. Fase E: fatias restantes de `bypass_miss_eids` (em blocos seguros <= PREFILL_BYPASS_SLOTS = 16)
        let bypass_chunk_cap = PREFILL_BYPASS_SLOTS.min(exp_cache.bypass_slot_count().max(1));
        let mut bp_off = first_bypass_n;
        while bp_off < moe_ws.bypass_miss_eids.len() {
            let end = (bp_off + bypass_chunk_cap).min(moe_ws.bypass_miss_eids.len());
            self.eng.dma_wait_compute()?;
            let views = exp_cache.load_misses_on_dma(
                &self.bundle,
                &self.eng,
                expert_layer_idx,
                &moe_ws.bypass_miss_eids[bp_off..end],
                &[],
                true,
            )?;
            for ((gu, dn, ev_idx), &eid) in views.into_iter().zip(moe_ws.bypass_miss_eids[bp_off..end].iter()) {
                self.eng.compute_wait_dma(ev_idx)?;
                run_expert_group(gu, dn, &moe_ws.groups[eid])?;
            }
            bp_off = end;
        }
        Ok(())
    }

    /// Executa `1 <= T <= MAX_BATCH (16)` tokens em lote pelo backbone de 40 camadas (prefill 16x ou verificação MTP).
    /// Suporta `embeds_override` (embeddings visuais `[2048]` BF16), `mrope_pos` (3D M-RoPE oficial Qwen4-VL),
    /// `last_logit_only` (prefill calcula `lm_head` só do último token!) e `do_argmax=false` (sampling).
    pub fn step_tokens_batch_ext(
        &self,
        tokens: &[u32],
        embeds_override: Option<&[Option<&[u16]>]>,
        mrope_pos: Option<(&[i32], &[i32], &[i32])>,
        start_pos: usize,
        save_snaps: bool,
        compute_logits: bool,
        last_logit_only: bool,
        do_argmax: bool,
    ) -> Result<Vec<u32>> {
        let t = tokens.len();
        if t == 0 || t > MAX_BATCH {
            bail!("Tamanho de lote inválido para Qwen4: {} (máx {})", t, MAX_BATCH);
        }
        if compute_logits && !last_logit_only && t > MAX_DECODE_BATCH {
            bail!(
                "compute_logits completo suporta até {} tokens (recebido {})",
                MAX_DECODE_BATCH,
                t
            );
        }
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let c = cfg.hc_count;
        let hc_h = h * c;

        // 1. Embedding lookup em RAM (ou embedding visual injetado) + replicação nas 4 streams
        let mut hyper_init = Vec::with_capacity(t * hc_h);
        for (ti, &tid) in tokens.iter().enumerate() {
            if let Some(ov) = embeds_override.and_then(|s| s.get(ti)).and_then(|x| *x) {
                for _ in 0..c {
                    hyper_init.extend_from_slice(ov);
                }
            } else {
                let emb = self.bundle.decode_wxe1_slice_bf16(&self.embed_idx, (tid as usize) * h, h)?;
                for _ in 0..c {
                    hyper_init.extend_from_slice(&emb);
                }
            }
        }
        self.eng.upload_u16_async(&self.sc.hyper, &hyper_init)?;
        if let Some((pt, ph, pw)) = mrope_pos {
            self.eng.upload_i32_async(&self.sc.mrope_t, pt)?;
            self.eng.upload_i32_async(&self.sc.mrope_h, ph)?;
            self.eng.upload_i32_async(&self.sc.mrope_w, pw)?;
        }

        let mut st = self.state.lock().unwrap();
        if save_snaps && t > 1 {
            self.ensure_snapshots(t - 1, &st)?;
        }
        let mut snaps_guard = self.snaps.lock().unwrap();
        let mut exp_cache = self.experts.lock().unwrap();
        let mut moe_ws = self.moe_ws.lock().unwrap();

        for (li, layer) in self.layers.iter().enumerate() {
            // A. PLE / N-gram (camada 1)
            if let Some(ple) = &layer.ple {
                let mut ple_batch = Vec::with_capacity(t * cfg.ple_embed_dim);
                let mut saved_ctx_after: Vec<Vec<u64>> = Vec::with_capacity(t);
                for &tid in tokens {
                    let n_ctx = st.ple_token_ctx.len();
                    st.ple_token_ctx.copy_within(1..n_ctx, 0);
                    st.ple_token_ctx[n_ctx - 1] = tid as u64;
                    let w = ple.ngram.lookup_bf16(&self.bundle, &st.ple_token_ctx)?;
                    ple_batch.extend_from_slice(&w);
                    saved_ctx_after.push(st.ple_token_ctx.clone());
                }
                self.eng.upload_u16_async(&self.sc.ple_emb, &ple_batch)?;
                ple.key_proj.matmul_batch(&self.eng, self.sc.ple_emb.ptr, self.sc.ple_k.ptr, t)?;
                ple.value_proj.matmul_batch(&self.eng, self.sc.ple_emb.ptr, self.sc.ple_v.ptr, t)?;
                self.run_rmsnorm_q4_batch(self.sc.ple_k.ptr, ple.norm_key.ptr, self.sc.ple_kn.ptr, h, c, t)?;
                self.run_rmsnorm_q4_batch(self.sc.hyper.ptr, ple.norm_query.ptr, self.sc.ple_qn.ptr, h, c, t)?;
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
                    unsafe { self.eng.launch(self.eng.k_ple_gate, (t * c) as u32, 256, &mut params)? };
                }
                self.run_rmsnorm_q4_batch(self.sc.ple_gv.ptr, ple.norm_conv.ptr, self.sc.ple_gvn.ptr, h, c, t)?;
                // Conv1d causal passo-a-passo salvando snapshots intermediários
                for ti in 0..t {
                    let mut xin = self.sc.ple_gvn.ptr + (ti * hc_h * 2) as u64;
                    let mut stp = st.ple_conv_state.ptr;
                    let mut wp = ple.conv1d_w.ptr;
                    let mut op = self.sc.ple_conv.ptr + (ti * hc_h * 2) as u64;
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
                    if save_snaps && ti + 1 < t {
                        if let Some(snaps) = snaps_guard.as_mut() {
                            snaps[ti].save_ple(&self.eng, &st)?;
                            snaps[ti].ple_token_ctx = saved_ctx_after[ti].clone();
                        }
                    }
                }
                for src_ptr in [self.sc.ple_gv.ptr, self.sc.ple_conv.ptr] {
                    let mut ap = self.sc.hyper.ptr;
                    let mut bp = src_ptr;
                    let mut n = (t * hc_h) as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut ap as *mut _ as *mut c_void,
                        &mut bp as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    unsafe { self.eng.launch(self.eng.k_residual_add, ((t * hc_h + 255) / 256) as u32, 256, &mut params)? };
                }
            }

            // B. Attention Hyper-Connection Mix em lote
            self.run_hc_mix_batch(&layer.attn_hc, t)?;

            // C. Atenção (Gated DeltaNet ou QSA)
            match &layer.attn {
                AttnBlock::Linear(dn, slot) => {
                    dn.in_proj_qkv.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.qkv.ptr, t)?;
                    dn.in_proj_z.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.z.ptr, t)?;
                    dn.in_proj_a.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.a_buf.ptr, t)?;
                    dn.in_proj_b.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.b_buf.ptr, t)?;
                    let conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                        + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                    let v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;

                    for ti in 0..t {
                        {
                            let mut xin = self.sc.qkv.ptr + (ti * conv_dim * 2) as u64;
                            let mut stp = st.conv_states[*slot].ptr;
                            let mut wp = dn.conv1d_w.ptr;
                            let mut op = self.sc.qkv_conv.ptr + (ti * conv_dim * 2) as u64;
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
                            let mut qkvp = self.sc.qkv_conv.ptr + (ti * conv_dim * 2) as u64;
                            let mut ap = self.sc.a_buf.ptr + (ti * cfg.linear_num_value_heads * 2) as u64;
                            let mut bp = self.sc.b_buf.ptr + (ti * cfg.linear_num_value_heads * 2) as u64;
                            let mut alp = dn.a_log.ptr;
                            let mut dtp = dn.dt_bias.ptr;
                            let mut ssp = st.ssm_states[*slot].ptr;
                            let mut op = self.sc.dn_out.ptr + (ti * v_dim * 2) as u64;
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
                        if save_snaps && ti + 1 < t {
                            if let Some(snaps) = snaps_guard.as_ref() {
                                snaps[ti].save_layer_linear(&self.eng, &st, *slot)?;
                            }
                        }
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
                        unsafe { self.eng.launch(self.eng.k_rmsnorm_gated, (t * cfg.linear_num_value_heads) as u32, 128, &mut params)? };
                    }
                    dn.out_proj.matmul_batch(&self.eng, self.sc.dn_normed.ptr, self.sc.block_out.ptr, t)?;
                }
                AttnBlock::Full(qsa) => {
                    qsa.q_proj.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.q_gate.ptr, t)?;
                    qsa.k_proj.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.k_buf.ptr, t)?;
                    qsa.v_proj.matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.v_buf.ptr, t)?;
                    if mrope_pos.is_some() {
                        let mut qgi = self.sc.q_gate.ptr;
                        let mut qo = self.sc.q_rot.ptr;
                        let mut go = self.sc.q_g.ptr;
                        let mut ki = self.sc.k_buf.ptr;
                        let mut vi = self.sc.v_buf.ptr;
                        let mut qnw = qsa.q_norm.ptr;
                        let mut knw = qsa.k_norm.ptr;
                        let mut kc = st.k_cache[qsa.kv_slot].ptr;
                        let mut vc = st.v_cache[qsa.kv_slot].ptr;
                        let mut pt_p = self.sc.mrope_t.ptr;
                        let mut ph_p = self.sc.mrope_h.ptr;
                        let mut pw_p = self.sc.mrope_w.ptr;
                        let mut sp = start_pos as i32;
                        let mut nqh = cfg.num_attention_heads as i32;
                        let mut nkvh = cfg.num_key_value_heads as i32;
                        let mut hd = cfg.head_dim as i32;
                        let mut rd = cfg.rotary_dim() as i32;
                        let mut ms = st.max_seq as i32;
                        let mut theta = cfg.rope_parameters.rope_theta;
                        let mut eps = cfg.rms_norm_eps;
                        let mut params: [*mut c_void; 20] = [
                            &mut qgi as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void,
                            &mut go as *mut _ as *mut c_void,
                            &mut ki as *mut _ as *mut c_void,
                            &mut vi as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void,
                            &mut knw as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void,
                            &mut vc as *mut _ as *mut c_void,
                            &mut pt_p as *mut _ as *mut c_void,
                            &mut ph_p as *mut _ as *mut c_void,
                            &mut pw_p as *mut _ as *mut c_void,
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
                                self.eng.k_qsa_qk_norm_mrope_kv,
                                (t * (cfg.num_attention_heads + cfg.num_key_value_heads)) as u32,
                                cfg.head_dim as u32,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut qgi = self.sc.q_gate.ptr;
                        let mut qo = self.sc.q_rot.ptr;
                        let mut go = self.sc.q_g.ptr;
                        let mut ki = self.sc.k_buf.ptr;
                        let mut vi = self.sc.v_buf.ptr;
                        let mut qnw = qsa.q_norm.ptr;
                        let mut knw = qsa.k_norm.ptr;
                        let mut kc = st.k_cache[qsa.kv_slot].ptr;
                        let mut vc = st.v_cache[qsa.kv_slot].ptr;
                        let mut sp = start_pos as i32;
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
                                (t * (cfg.num_attention_heads + cfg.num_key_value_heads)) as u32,
                                cfg.head_dim as u32,
                                &mut params,
                            )?;
                        }
                    }
                    self.run_qsa_attention_with_indexer(qsa, &mut st, &mut snaps_guard, save_snaps, start_pos, t)?;
                    qsa.o_proj.matmul_batch(&self.eng, self.sc.qsa_out.ptr, self.sc.block_out.ptr, t)?;
                }
            }
            self.run_hc_inject_batch(t)?;

            // D. MLP Hyper-Connection + Sparse MoE agrupado em lote!
            self.run_hc_mix_batch(&layer.mlp_hc, t)?;
            self.run_moe_layer_batch(layer, &mut exp_cache, &mut moe_ws, li, t)?;
            self.run_hc_inject_batch(t)?;
        }

        // Salva `last_hyper` [T, 8192] pré-mixer para alimentar o MTP!
        self.eng.copy_dtod_async(self.sc.last_hyper.ptr, self.sc.hyper.ptr, t * hc_h * 2)?;

        if !compute_logits {
            return Ok(Vec::new());
        }

        // Mistura final + lm_head: no prefill (`last_logit_only=true`) calcula só para o último token!
        let logit_t = if last_logit_only {
            if t > 1 {
                self.eng.copy_dtod_async(
                    self.sc.hyper.ptr,
                    self.sc.hyper.ptr + ((t - 1) * hc_h * 2) as u64,
                    hc_h * 2,
                )?;
            }
            1
        } else {
            t
        };
        self.run_hc_mix_batch(&self.final_hc_mixer, logit_t)?;
        self.lm_head
            .matmul_batch(&self.eng, self.sc.mixed.ptr, self.sc.logits.ptr, logit_t)?;
        if !do_argmax {
            self.eng.sync()?;
            return Ok(Vec::new());
        }
        let mut null_ptr: CuDevicePtr = 0;
        let mut vs = cfg.vocab_size as i32;
        for ti in 0..logit_t {
            let mut lp = self.sc.logits.ptr + (ti * cfg.vocab_size * 2) as u64;
            let mut tp = self.sc.tok_out.ptr + (ti * 4) as u64;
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
        let ids = self.eng.download_i32(&self.sc.tok_out, logit_t)?;
        Ok(ids.into_iter().map(|x| x as u32).collect())
    }

    pub fn step_tokens_batch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        save_snaps: bool,
        compute_logits: bool,
    ) -> Result<Vec<u32>> {
        self.step_tokens_batch_ext(tokens, None, None, start_pos, save_snaps, compute_logits, false, true)
    }

    /// Popula apenas o KV Cache da camada MTP (`mtp.layers.0`) durante o prefill (~0,04 ms/token, sem MoE nem lm_head!),
    /// para que o MTP atenda sobre o prompt real em vez de zeros e aumente a taxa de aceite!
    fn mtp_prefill_kv_one(&self, prev_hyper_ptr: CuDevicePtr, next_tok_id: u32, pos: usize) -> Result<()> {
        let mtp = match &self.mtp {
            Some(m) => m,
            None => return Ok(()),
        };
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let c = cfg.hc_count;
        let hc_h = h * c;

        let emb = self.bundle.decode_wxe1_slice_bf16(&self.embed_idx, (next_tok_id as usize) * h, h)?;
        self.eng.upload_u16_async(&self.sc.mtp_emb, &emb)?;
        self.run_rmsnorm_q4(self.sc.mtp_emb.ptr, mtp.pre_fc_norm_embedding.ptr, self.sc.mtp_emb_n.ptr, h, 1)?;
        mtp.fc_embedding.matvec(&self.eng, self.sc.mtp_emb_n.ptr, self.sc.mtp_e_proj.ptr)?;
        self.run_rmsnorm_q4(prev_hyper_ptr, mtp.pre_fc_norm_hidden.ptr, self.sc.mtp_h_n.ptr, h, c)?;
        mtp.fc_hidden.matmul_batch(&self.eng, self.sc.mtp_h_n.ptr, self.sc.mtp_h_proj.ptr, c)?;
        {
            let mut hp = self.sc.mtp_h_proj.ptr;
            let mut ep = self.sc.mtp_e_proj.ptr;
            let mut op = self.sc.hyper.ptr;
            let mut hs = h as i32;
            let mut hc_i = c as i32;
            let mut params: [*mut c_void; 5] = [
                &mut hp as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut hs as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_mtp_fuse_streams, ((hc_h + 255) / 256) as u32, 256, &mut params)? };
        }
        let st = self.state.lock().unwrap();
        self.run_hc_mix_batch(&mtp.layer0.attn_hc, 1)?;
        if let AttnBlock::Full(qsa) = &mtp.layer0.attn {
            qsa.q_proj.matvec(&self.eng, self.sc.mixed.ptr, self.sc.q_gate.ptr)?;
            qsa.k_proj.matvec(&self.eng, self.sc.mixed.ptr, self.sc.k_buf.ptr)?;
            qsa.v_proj.matvec(&self.eng, self.sc.mixed.ptr, self.sc.v_buf.ptr)?;
            let mut qgi = self.sc.q_gate.ptr;
            let mut qo = self.sc.q_rot.ptr;
            let mut go = self.sc.q_g.ptr;
            let mut ki = self.sc.k_buf.ptr;
            let mut vi = self.sc.v_buf.ptr;
            let mut qnw = qsa.q_norm.ptr;
            let mut knw = qsa.k_norm.ptr;
            let mut kc = st.k_cache[mtp.kv_slot].ptr;
            let mut vc = st.v_cache[mtp.kv_slot].ptr;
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
        Ok(())
    }

    /// Usa a camada nativa `mtp.layers.0` para propor 1 token rascunho a partir de `prev_hyper_ptr` e `tok_id` em `pos`.
    fn mtp_draft_one(&self, prev_hyper_ptr: CuDevicePtr, tok_id: u32, pos: usize) -> Result<u32> {
        let mtp = match &self.mtp {
            Some(m) => m,
            None => bail!("Camada MTP ausente"),
        };
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let c = cfg.hc_count;
        let hc_h = h * c;

        // 1. Embedding do token `tok_id` + pre_fc_norm_embedding + fc_embedding
        let emb = self.bundle.decode_wxe1_slice_bf16(&self.embed_idx, (tok_id as usize) * h, h)?;
        self.eng.upload_u16_async(&self.sc.mtp_emb, &emb)?;
        self.run_rmsnorm_q4(self.sc.mtp_emb.ptr, mtp.pre_fc_norm_embedding.ptr, self.sc.mtp_emb_n.ptr, h, 1)?;
        mtp.fc_embedding.matvec(&self.eng, self.sc.mtp_emb_n.ptr, self.sc.mtp_e_proj.ptr)?;

        // 2. pre_fc_norm_hidden nas 4 streams `prev_hyper` + fc_hidden em lote de 4 streams
        self.run_rmsnorm_q4(prev_hyper_ptr, mtp.pre_fc_norm_hidden.ptr, self.sc.mtp_h_n.ptr, h, c)?;
        mtp.fc_hidden.matmul_batch(&self.eng, self.sc.mtp_h_n.ptr, self.sc.mtp_h_proj.ptr, c)?;

        // 3. Funde streams: hyper[c] = h_proj[c] + e_proj
        {
            let mut hp = self.sc.mtp_h_proj.ptr;
            let mut ep = self.sc.mtp_e_proj.ptr;
            let mut op = self.sc.hyper.ptr;
            let mut hs = h as i32;
            let mut hc_i = c as i32;
            let mut params: [*mut c_void; 5] = [
                &mut hp as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut hs as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_mtp_fuse_streams, ((hc_h + 255) / 256) as u32, 256, &mut params)? };
        }

        // 4. Executa `mtp.layers.0` (QSA + MoE camada 40)
        let st = self.state.lock().unwrap();
        let mut exp_cache = self.experts.lock().unwrap();
        let mut moe_ws = self.moe_ws.lock().unwrap();
        self.run_hc_mix_batch(&mtp.layer0.attn_hc, 1)?;
        if let AttnBlock::Full(qsa) = &mtp.layer0.attn {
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
                let mut kc = st.k_cache[mtp.kv_slot].ptr;
                let mut vc = st.v_cache[mtp.kv_slot].ptr;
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
                let mut kc = st.k_cache[mtp.kv_slot].ptr;
                let mut vc = st.v_cache[mtp.kv_slot].ptr;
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
        self.run_hc_inject_batch(1)?;
        self.run_hc_mix_batch(&mtp.layer0.mlp_hc, 1)?;
        self.run_moe_layer_batch(&mtp.layer0, &mut exp_cache, &mut moe_ws, mtp.expert_layer_idx, 1)?;
        self.run_hc_inject_batch(1)?;

        // Salva saída do MTP em `last_hyper[0]` para permitir encadear o 2º/3º rascunho!
        self.eng.copy_dtod_async(self.sc.last_hyper.ptr, self.sc.hyper.ptr, hc_h * 2)?;

        // 5. Mistura final MTP + lm_head compartilhado -> argmax
        self.run_hc_mix_batch(&mtp.hc_mixer, 1)?;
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
        Ok(self.eng.download_i32(&self.sc.tok_out, 1)?[0] as u32)
    }

    /// Estatísticas do Prefix Cache multi-turno + multi-conversa RAM `(hits_totais, tokens_poupados)`.
    pub fn prefix_cache_stats(&self) -> (u64, u64) {
        let guard = self.prefix_cache.lock().unwrap();
        guard.as_ref().map(|pc| (pc.hits, pc.tokens_saved)).unwrap_or((0, 0))
    }

    /// Geração completa no `Qwen4-35B-A3B` com:
    /// - **Prefix Cache multi-turno (VRAM) + multi-conversa (RAM LRU 4 conversas) + checkpoint dedicado `system + tools`**,
    /// - **Prefill ultrarrápido em lotes de até 64 tokens** + preenchimento do KV da camada MTP (`mtp.layers.0`),
    /// - **Progresso atômico de prefill (`PrefillProgress`)** e cancelamento instantâneo (`cancel`),
    /// - **3D M-RoPE oficial (`[11, 11, 10]`)** para imagens/OCR/tabelas quando `image_grids` é fornecido,
    /// - **Amostragem completa** ou modo **greedy 100% lossless com MTP nativo (`mtp_k = 1..3`)**.
    pub fn generate_mtp_controlled_with_progress<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        image_grids: &[(usize, usize)],
        max_new_tokens: usize,
        stop_on_eos: bool,
        mtp_k: usize,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() {
            bail!("Prompt vazio");
        }
        let router_profile = self.router_profile_snapshot();
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        let eos = self.cfg.eos_ids();
        let max_seq = self.state.lock().unwrap().max_seq;
        if prompt_ids.len() >= max_seq {
            bail!(
                "Prompt ({} tokens) excede ou iguala o limite de contexto max_seq={}",
                prompt_ids.len(),
                max_seq
            );
        }
        let hc_h = self.cfg.hc_count * self.cfg.hidden_size;
        let use_sampling = !sampling.is_greedy();
        let has_images = visual_embeds.is_some_and(|v| !v.is_empty());

        // Mapeia cada ocorrência de <|image_pad|> (248056) para seu embedding visual [2048]
        let mut img_pos_map: Vec<Option<usize>> = vec![None; prompt_ids.len()];
        if let Some(ve) = visual_embeds {
            let mut vi = 0usize;
            for (pi, &tid) in prompt_ids.iter().enumerate() {
                if tid == IMAGE_PAD_TOKEN_ID && vi < ve.len() {
                    img_pos_map[pi] = Some(vi);
                    vi += 1;
                }
            }
        }

        // Calcula posições 3D M-RoPE oficiais quando há imagens com grade conhecida
        let mrope_data = if has_images && !image_grids.is_empty() {
            Some(build_mrope_positions(prompt_ids, image_grids))
        } else {
            None
        };
        let rope_delta = mrope_data.as_ref().map(|x| x.3).unwrap_or(0);

        // 0. Prefix Cache (VRAM ativo 0,12ms + RAM LRU 4 conversas ~4ms + system_checkpoint dedicado; em multimodal reseta limpo)
        let t_pre = Instant::now();
        let mut start_pos = 0usize;
        if !has_images {
            let mut pc_guard = self.prefix_cache.lock().unwrap();
            if pc_guard.is_none() {
                let st = self.state.lock().unwrap();
                if let Ok(pc) = PrefixCacheState::new(&self.eng, &st) {
                    *pc_guard = Some(pc);
                }
            }
            if let Some(pc) = pc_guard.as_mut() {
                if let Some((source, matched_len)) = pc.best_match(prompt_ids) {
                    let mut st = self.state.lock().unwrap();
                    match source {
                        PrefixMatchSource::Gpu(slot_idx) => {
                            pc.slots[slot_idx].snap.restore(&self.eng, &mut st)?;
                        }
                        PrefixMatchSource::Ram(ram_idx) => {
                            pc.clock += 1;
                            pc.ram_entries[ram_idx].last_used = pc.clock;
                            pc.ram_entries[ram_idx].restore(&self.eng, &self.cfg, &mut st)?;
                            pc.slots[0].snap.save_all(&self.eng, &st)?;
                            pc.slots[0].tokens = pc.ram_entries[ram_idx].tokens.clone();
                            pc.slots[0].valid = true;
                            pc.ram_hits += 1;
                        }
                        PrefixMatchSource::SystemRam => {
                            if let Some(sys) = pc.system_checkpoint.as_mut() {
                                pc.clock += 1;
                                sys.last_used = pc.clock;
                                sys.restore(&self.eng, &self.cfg, &mut st)?;
                                pc.slots[0].snap.save_all(&self.eng, &st)?;
                                pc.slots[0].tokens = sys.tokens.clone();
                                pc.slots[0].valid = true;
                                pc.ram_hits += 1;
                            }
                        }
                    }
                    pc.hits += 1;
                    pc.tokens_saved += matched_len as u64;
                    start_pos = matched_len;
                    pc.invalidate_beyond(start_pos);
                } else {
                    pc.invalidate_beyond(0);
                    drop(pc_guard);
                    self.reset_state()?;
                }
            } else {
                drop(pc_guard);
                self.reset_state()?;
            }
        } else {
            if let Some(pc) = self.prefix_cache.lock().unwrap().as_mut() {
                pc.invalidate_beyond(0);
            }
            self.reset_state()?;
        }

        if let Some(pp) = prefill_progress {
            pp.total.store(prompt_ids.len(), Ordering::Relaxed);
            pp.cached.store(start_pos, Ordering::Relaxed);
            pp.done.store(start_pos, Ordering::Relaxed);
        }

        // Fronteira do bloco `system + tools` (primeiro `<|im_end|>` com prefixo >= 24 tokens) para checkpoint permanente em RAM!
        let sys_ckpt_len = if !has_images {
            let search_limit = prompt_ids.len().saturating_sub(2);
            prompt_ids[..search_limit]
                .iter()
                .position(|&id| id == IM_END_TOKEN_ID)
                .map(|idx| idx + 1)
                .filter(|&l| l >= 24 && l < prompt_ids.len())
        } else {
            None
        };

        // Ponto de checkpoint inteligente: última fronteira `<|im_end|>` (ideal para chat multi-turno)
        // ou penúltimo token do prompt (ideal para continuações / prompts repetidos).
        let ckpt_len = if !has_images {
            prompt_ids
                .iter()
                .rposition(|&id| id == IM_END_TOKEN_ID)
                .map(|idx| idx + 1)
                .filter(|&l| l >= 4 && l < prompt_ids.len())
                .or_else(|| if prompt_ids.len() >= 5 { Some(prompt_ids.len() - 1) } else { None })
        } else {
            None
        };

        let mut rng = SplitMix64::new(sampling.seed);
        let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
        history.extend_from_slice(prompt_ids);

        // 1. Prefill ultrarrápido em lotes de até 64 tokens (respeitando fronteiras de checkpoint!)
        let populate_mtp_kv = self.mtp.is_some() && !use_sampling && mtp_k > 0 && rope_delta == 0;
        let mut next_tok = 0u32;
        let mut p_off = start_pos;
        while p_off < prompt_ids.len() {
            if is_cancelled() {
                self.report_router_profile(router_profile);
                return Ok(GenerationResult {
                    generated_ids: Vec::new(),
                    prefill_seconds: t_pre.elapsed().as_secs_f64(),
                    decode_seconds: 0.0,
                    token_latencies_ms: Vec::new(),
                    spec_proposed: 0,
                    spec_accepted: 0,
                });
            }
            let mut take = (prompt_ids.len() - p_off).min(MAX_BATCH);
            // Permite verificar a pré-carga token a token durante o diagnóstico.
            if std::env::var("TENSX_QWEN4_SERIAL_PREFILL").as_deref() == Ok("1") {
                take = 1;
            }
            if let Some(sys_ckpt) = sys_ckpt_len {
                if sys_ckpt > p_off && sys_ckpt < p_off + take {
                    take = sys_ckpt - p_off;
                }
            }
            if let Some(ckpt) = ckpt_len {
                if ckpt > p_off && ckpt < p_off + take {
                    take = ckpt - p_off;
                }
            }
            let is_last = p_off + take == prompt_ids.len();
            let mut ov_refs: [Option<&[u16]>; MAX_BATCH] = [None; MAX_BATCH];
            let mut any_ov = false;
            if let Some(ve) = visual_embeds {
                for i in 0..take {
                    if let Some(vi) = img_pos_map[p_off + i] {
                        ov_refs[i] = Some(ve[vi].as_slice());
                        any_ov = true;
                    }
                }
            }
            let mrope_slice = mrope_data.as_ref().map(|(pt, ph, pw, _)| {
                (
                    &pt[p_off..p_off + take],
                    &ph[p_off..p_off + take],
                    &pw[p_off..p_off + take],
                )
            });
            let preds = self.step_tokens_batch_ext(
                &prompt_ids[p_off..p_off + take],
                if any_ov { Some(&ov_refs[..take]) } else { None },
                mrope_slice,
                p_off,
                false,
                is_last,
                true,
                !use_sampling,
            )?;

            // Popula KV da camada MTP para os tokens do prompt (custa ~0,04 ms/tok, melhora aceite do MTP!)
            if populate_mtp_kv {
                for ti in 0..take {
                    let gpos = p_off + ti;
                    if gpos + 1 < prompt_ids.len() {
                        let hyp_ptr = self.sc.last_hyper.ptr + (ti * hc_h * 2) as u64;
                        self.mtp_prefill_kv_one(hyp_ptr, prompt_ids[gpos + 1], gpos)?;
                    }
                }
            }

            let new_off = p_off + take;
            if let Some(pp) = prefill_progress {
                pp.done.store(new_off, Ordering::Relaxed);
            }

            // Salva/atualiza checkpoint dedicado de `system + tools` em RAM (nunca despejado pelo LRU!)
            if !has_images && sys_ckpt_len == Some(new_off) {
                let st = self.state.lock().unwrap();
                if let Some(pc) = self.prefix_cache.lock().unwrap().as_mut() {
                    let prefix_slice = &prompt_ids[..new_off];
                    let already_same = pc
                        .system_checkpoint
                        .as_ref()
                        .is_some_and(|e| e.tokens.as_slice() == prefix_slice);
                    if !already_same {
                        pc.clock += 1;
                        let clk = pc.clock;
                        if let Ok(entry) = RamPrefixEntry::capture(
                            &self.eng,
                            &self.cfg,
                            &st,
                            prefix_slice.to_vec(),
                            clk,
                        ) {
                            pc.system_checkpoint = Some(entry);
                        }
                    }
                }
            }

            if !has_images && ckpt_len == Some(new_off) {
                let st = self.state.lock().unwrap();
                if let Some(pc) = self.prefix_cache.lock().unwrap().as_mut() {
                    let prefix_slice = &prompt_ids[..new_off];
                    pc.slots[0].snap.save_all(&self.eng, &st)?;
                    pc.slots[0].tokens = prefix_slice.to_vec();
                    pc.slots[0].valid = true;
                    // Também persiste na LRU de 4 conversas em RAM (0 VRAM extra!)
                    if !pc.has_exact_ram_entry(prefix_slice) {
                        pc.clock += 1;
                        let clk = pc.clock;
                        if let Ok(entry) = RamPrefixEntry::capture(
                            &self.eng,
                            &self.cfg,
                            &st,
                            prefix_slice.to_vec(),
                            clk,
                        ) {
                            pc.save_ram_entry(entry);
                        }
                    }
                }
            }

            if is_last {
                if use_sampling {
                    let v = self.cfg.vocab_size;
                    let last_logits = self.eng.download_u16(&self.sc.logits, v)?;
                    next_tok = sample_from_bf16_logits(&last_logits, &history, sampling, &mut rng);
                } else {
                    next_tok = preds[0];
                }
                if take > 1 {
                    self.eng.copy_dtod_async(
                        self.sc.last_hyper.ptr,
                        self.sc.last_hyper.ptr + ((take - 1) * hc_h * 2) as u64,
                        hc_h * 2,
                    )?;
                }
            }
            p_off = new_off;
        }
        let prefill_seconds = t_pre.elapsed().as_secs_f64();

        if is_cancelled() {
            self.report_router_profile(router_profile);
            return Ok(GenerationResult {
                generated_ids: Vec::new(),
                prefill_seconds,
                decode_seconds: 0.0,
                token_latencies_ms: Vec::new(),
                spec_proposed: 0,
                spec_accepted: 0,
            });
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut latencies_ms = Vec::with_capacity(max_new_tokens);
        generated.push(next_tok);
        history.push(next_tok);
        let keep_going = on_token(next_tok);
        if !keep_going || (stop_on_eos && eos.contains(&next_tok)) {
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

        let eff_k = if self.mtp.is_some() && !use_sampling && rope_delta == 0 {
            mtp_k.min(MAX_DECODE_BATCH - 1)
        } else {
            0
        };
        let mut spec_proposed = 0usize;
        let mut spec_accepted = 0usize;
        let t_dec = Instant::now();
        let mut pos = prompt_ids.len();

        while generated.len() < max_new_tokens && pos < max_seq - 1 {
            if is_cancelled() {
                break;
            }
            let remaining = (max_new_tokens - generated.len()).min(max_seq - 1 - pos);
            let k_now = eff_k.min(remaining.saturating_sub(1));

            if k_now == 0 {
                let ts = Instant::now();
                let mpos = [(pos as i32) + rope_delta];
                let mrope_dec = if rope_delta != 0 {
                    Some((&mpos[..], &mpos[..], &mpos[..]))
                } else {
                    None
                };
                let preds = self.step_tokens_batch_ext(
                    &[next_tok],
                    None,
                    mrope_dec,
                    pos,
                    false,
                    true,
                    true,
                    !use_sampling,
                )?;
                next_tok = if use_sampling {
                    let logits = self.eng.download_u16(&self.sc.logits, self.cfg.vocab_size)?;
                    sample_from_bf16_logits(&logits, &history, sampling, &mut rng)
                } else {
                    preds[0]
                };
                latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
                pos += 1;
                generated.push(next_tok);
                history.push(next_tok);
                let cont = on_token(next_tok);
                if !cont || (stop_on_eos && eos.contains(&next_tok)) {
                    break;
                }
                continue;
            }

            // 2. Propõe `k_now` tokens rascunho usando `mtp.layers.0` (1 camada só!)
            let ts = Instant::now();
            let mut drafts = Vec::with_capacity(k_now);
            let mut cur_tok = next_tok;
            let mut cur_pos = pos - 1;
            for _ in 0..k_now {
                let d = self.mtp_draft_one(self.sc.last_hyper.ptr, cur_tok, cur_pos)?;
                drafts.push(d);
                cur_tok = d;
                cur_pos += 1;
            }
            spec_proposed += k_now;

            // 3. Verifica `[next_tok, d0, ..., d_{k-1}]` em UMA ÚNICA PASSAGEM WXE1 em lote!
            let mut batch = Vec::with_capacity(1 + k_now);
            batch.push(next_tok);
            batch.extend_from_slice(&drafts);
            let preds = self.step_tokens_batch(&batch, pos, true, true)?;
            let step_ms = ts.elapsed().as_secs_f64() * 1000.0;

            let gen_before = generated.len();
            let mut accepted = 0usize;
            let mut stop_now = false;
            for i in 0..k_now {
                let exact = preds[i];
                generated.push(exact);
                history.push(exact);
                let cont = on_token(exact);
                if !cont || (stop_on_eos && eos.contains(&exact)) {
                    stop_now = true;
                    break;
                }
                if exact == drafts[i] {
                    accepted += 1;
                    spec_accepted += 1;
                } else {
                    next_tok = exact;
                    break;
                }
            }

            if !stop_now && accepted == k_now {
                let bonus = preds[k_now];
                generated.push(bonus);
                history.push(bonus);
                let cont = on_token(bonus);
                next_tok = bonus;
                if !cont || (stop_on_eos && eos.contains(&bonus)) {
                    stop_now = true;
                }
                self.eng.copy_dtod_async(
                    self.sc.last_hyper.ptr,
                    self.sc.last_hyper.ptr + (k_now * hc_h * 2) as u64,
                    hc_h * 2,
                )?;
                pos += 1 + k_now;
            } else {
                if accepted < k_now {
                    let mut st = self.state.lock().unwrap();
                    if let Some(snaps) = self.snaps.lock().unwrap().as_ref() {
                        snaps[accepted].restore(&self.eng, &mut st)?;
                    }
                    if accepted > 0 {
                        self.eng.copy_dtod_async(
                            self.sc.last_hyper.ptr,
                            self.sc.last_hyper.ptr + (accepted * hc_h * 2) as u64,
                            hc_h * 2,
                        )?;
                    }
                }
                pos += 1 + accepted;
            }

            let produced = generated.len() - gen_before;
            let per_tok = step_ms / (produced.max(1) as f64);
            for _ in 0..produced {
                latencies_ms.push(per_tok);
            }
            if stop_now || is_cancelled() {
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
            spec_proposed,
            spec_accepted,
        })
    }

    pub fn generate_mtp_controlled<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        image_grids: &[(usize, usize)],
        max_new_tokens: usize,
        stop_on_eos: bool,
        mtp_k: usize,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_mtp_controlled_with_progress(
            prompt_ids,
            visual_embeds,
            image_grids,
            max_new_tokens,
            stop_on_eos,
            mtp_k,
            sampling,
            cancel,
            None,
            on_token,
        )
    }

    /// Wrapper com amostragem completa (sem cancelamento externo).
    pub fn generate_mtp_sampled<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
        mtp_k: usize,
        sampling: &SamplingParams,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        self.generate_mtp_controlled(
            prompt_ids,
            visual_embeds,
            &[],
            max_new_tokens,
            stop_on_eos,
            mtp_k,
            sampling,
            None,
            |tid| {
                on_token(tid);
                true
            },
        )
    }

    /// Wrapper greedy lossless com MTP nativo (mantém 100% compatibilidade com CLI/benchmarks).
    pub fn generate_mtp_greedy<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        mtp_k: usize,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        self.generate_mtp_sampled(
            prompt_ids,
            None,
            max_new_tokens,
            stop_on_eos,
            mtp_k,
            &SamplingParams::greedy(),
            on_token,
        )
    }
}

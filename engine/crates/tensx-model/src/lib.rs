//! Executor nativo Qwen3 e Qwen4-35B-A3B em Rust + CUDA sobre pesos `.tensx` (zero Python/PyTorch).

pub mod bundle_tokenizer;
pub mod bundle_weights;
pub mod deepseek;
pub mod deepseek_engram;
pub mod deepseek_reference;
pub mod deepseek_vision;
pub mod expert_reference;
pub mod kimi;
pub mod kimi_reference;
pub mod kimi_vision;
pub mod ministral;
pub mod ministral_vision;
pub mod mistral5;
pub mod mistral5_reference;
pub mod mistral5_vision;
pub mod moe_reference;
pub mod native_weights;
pub mod qwen4;
pub mod qwen4_mtp;
pub mod qwen4_vision;
pub mod sampling;
pub mod validation;

pub use sampling::SamplingParams;

use anyhow::{anyhow, bail, Context, Result};

/// Lê a identidade declarada pelo pacote. Tipos desconhecidos são preservados para inspeção.
pub fn detect_model_type<P: AsRef<Path>>(bundle_path: P) -> Result<String> {
    let bundle = TensxBundle::open(bundle_path)?;
    let config: serde_json::Value = serde_json::from_slice(&bundle.read_config_resource()?)
        .context("config.json/params.json inválido")?;
    Ok(tensx_architectures::model_type(&config)?.to_owned())
}

/// Resolve o executor registrado antes de alocar recursos CUDA.
pub fn require_supported_model_type<P: AsRef<Path>>(
    bundle_path: P,
) -> Result<&'static tensx_architectures::Architecture> {
    let bundle = TensxBundle::open(bundle_path)?;
    let bytes = bundle.read_config_resource()?;
    let config: serde_json::Value =
        serde_json::from_slice(&bytes).context("config.json/params.json inválido")?;
    let arch = tensx_architectures::require(tensx_architectures::model_type(&config)?)?;
    validation::validate_package(&bundle)?;
    Ok(arch)
}
use rayon::prelude::*;
use serde::Deserialize;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokenizers::Tokenizer;
use tensx_cuda::{CuDevicePtr, CudaEngine, CudaGraphExec, DeviceBuf, PinnedBuf, Wxe1GpuTensor, Wxe1GpuView};
use tensx_format::{TensxBundle, Wxe1FrameIndex, Wxe1Parts};

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(skip)]
    pub is_mistral: bool,
}

fn default_true() -> bool {
    true
}

fn strip_terminal_eos(tokens: &mut Vec<u32>, stop_on_eos: bool, eos: &[u32]) {
    if stop_on_eos && tokens.last().is_some_and(|id| eos.contains(id)) {
        tokens.pop();
    }
}

#[cfg(test)]
mod terminal_token_tests {
    use super::strip_terminal_eos;

    #[test]
    fn removes_only_terminal_stop_tokens_when_enabled() {
        let mut stopped = vec![42, 2];
        strip_terminal_eos(&mut stopped, true, &[2]);
        assert_eq!(stopped, vec![42]);
        let mut raw = vec![42, 2];
        strip_terminal_eos(&mut raw, false, &[2]);
        assert_eq!(raw, vec![42, 2]);
        let mut normal = vec![2, 42];
        strip_terminal_eos(&mut normal, true, &[2]);
        assert_eq!(normal, vec![2, 42]);
    }
}

impl Qwen3Config {
    pub fn eos_ids(&self) -> Vec<u32> {
        if self.is_mistral {
            return vec![2];
        }
        let mut out = vec![151645u32, 151643u32]; // <|im_end|>, <|endoftext|>
        if let Some(v) = &self.eos_token_id {
            if let Some(id) = v.as_u64() {
                if !out.contains(&(id as u32)) {
                    out.push(id as u32);
                }
            } else if let Some(arr) = v.as_array() {
                for item in arr {
                    if let Some(id) = item.as_u64() {
                        if !out.contains(&(id as u32)) {
                            out.push(id as u32);
                        }
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct SlabTensorDesc {
    rows: usize,
    cols: usize,
    common_off: usize,
    codes_off: usize,
    escapes_off: usize,
    table_off: usize,
    offsets_off: usize,
}

impl SlabTensorDesc {
    fn to_view(self, base: CuDevicePtr) -> Wxe1GpuView {
        Wxe1GpuView {
            rows: self.rows,
            cols: self.cols,
            common: base + self.common_off as u64,
            codes: base + self.codes_off as u64,
            escapes: base + self.escapes_off as u64,
            table: base + self.table_off as u64,
            offsets: base + self.offsets_off as u64,
        }
    }
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn wxe1_parts_slab_bytes(parts: &Wxe1Parts) -> usize {
    align256(parts.common.len().max(1))
        + align256(parts.codes.len().max(1))
        + align256(parts.escapes.len().max(1))
        + align256(parts.table.len().max(1))
        + align256((parts.offsets.len() * 4).max(4))
}

fn pack_layer_to_pinned(eng: &CudaEngine, cl: &CpuLayer) -> Result<(PinnedBuf, usize, [SlabTensorDesc; 7])> {
    let projs: [&Wxe1Parts; 7] = [
        &cl.q_proj,
        &cl.k_proj,
        &cl.v_proj,
        &cl.o_proj,
        &cl.gate_proj,
        &cl.up_proj,
        &cl.down_proj,
    ];
    let total_bytes: usize = projs.iter().map(|p| wxe1_parts_slab_bytes(p)).sum();
    let mut pinned = eng.alloc_pinned(total_bytes)?;
    let dst = pinned.as_mut_slice();
    let mut cursor = 0usize;
    let mut descs = [SlabTensorDesc {
        rows: 0,
        cols: 0,
        common_off: 0,
        codes_off: 0,
        escapes_off: 0,
        table_off: 0,
        offsets_off: 0,
    }; 7];

    for (i, p) in projs.iter().enumerate() {
        let common_off = cursor;
        dst[cursor..cursor + p.common.len()].copy_from_slice(&p.common);
        cursor += align256(p.common.len().max(1));

        let codes_off = cursor;
        dst[cursor..cursor + p.codes.len()].copy_from_slice(&p.codes);
        cursor += align256(p.codes.len().max(1));

        let escapes_off = cursor;
        if !p.escapes.is_empty() {
            dst[cursor..cursor + p.escapes.len()].copy_from_slice(&p.escapes);
        }
        cursor += align256(p.escapes.len().max(1));

        let table_off = cursor;
        dst[cursor..cursor + p.table.len()].copy_from_slice(&p.table);
        cursor += align256(p.table.len().max(1));

        let offsets_off = cursor;
        let off_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(p.offsets.as_ptr() as *const u8, p.offsets.len() * 4)
        };
        dst[cursor..cursor + off_bytes.len()].copy_from_slice(off_bytes);
        cursor += align256(off_bytes.len().max(4));

        descs[i] = SlabTensorDesc {
            rows: p.shape[0],
            cols: p.shape[1],
            common_off,
            codes_off,
            escapes_off,
            table_off,
            offsets_off,
        };
    }
    Ok((pinned, total_bytes, descs))
}

enum Qwen3LayerWeights {
    Gpu {
        q_proj: Wxe1GpuTensor,
        k_proj: Wxe1GpuTensor,
        v_proj: Wxe1GpuTensor,
        o_proj: Wxe1GpuTensor,
        gate_proj: Wxe1GpuTensor,
        up_proj: Wxe1GpuTensor,
        down_proj: Wxe1GpuTensor,
    },
    PinnedRam {
        pinned: PinnedBuf,
        total_bytes: usize,
        descs: [SlabTensorDesc; 7],
    },
}

pub struct Qwen3Layer {
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub q_norm: Option<DeviceBuf>,
    pub k_norm: Option<DeviceBuf>,
    weights: Qwen3LayerWeights,
}

impl Qwen3Layer {
    fn resolve_views(&self, eng: &CudaEngine, stage_slab: Option<&DeviceBuf>) -> Result<[Wxe1GpuView; 7]> {
        match &self.weights {
            Qwen3LayerWeights::Gpu {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
            } => Ok([
                q_proj.as_view(),
                k_proj.as_view(),
                v_proj.as_view(),
                o_proj.as_view(),
                gate_proj.as_view(),
                up_proj.as_view(),
                down_proj.as_view(),
            ]),
            Qwen3LayerWeights::PinnedRam {
                pinned,
                total_bytes,
                descs,
            } => {
                let slab = stage_slab.ok_or_else(|| anyhow!("Staging slab ausente para camada em RAM"))?;
                eng.copy_htod_async(slab.ptr, pinned.ptr, *total_bytes)?;
                Ok([
                    descs[0].to_view(slab.ptr),
                    descs[1].to_view(slab.ptr),
                    descs[2].to_view(slab.ptr),
                    descs[3].to_view(slab.ptr),
                    descs[4].to_view(slab.ptr),
                    descs[5].to_view(slab.ptr),
                    descs[6].to_view(slab.ptr),
                ])
            }
        }
    }
}

pub struct KvCache {
    pub max_seq: usize,
    pub k: Vec<DeviceBuf>,
    pub v: Vec<DeviceBuf>,
}

impl KvCache {
    pub fn new(eng: &CudaEngine, cfg: &Qwen3Config, max_seq: usize) -> Result<Self> {
        let layer_bytes = cfg.num_key_value_heads * max_seq * cfg.head_dim * 2;
        let mut k = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k.push(eng.alloc_zeroed(layer_bytes)?);
            v.push(eng.alloc_zeroed(layer_bytes)?);
        }
        Ok(Self { max_seq, k, v })
    }

    pub fn nbytes(&self) -> usize {
        self.k.iter().map(|b| b.bytes).sum::<usize>() + self.v.iter().map(|b| b.bytes).sum::<usize>()
    }
}

const FLASH_DECODE_SPLITS: usize = 8;

/// Buffers de trabalho reutilizáveis para decodificação unitária (usados no CUDA Graph!).
pub struct DecodeBuffers {
    pub token_id: DeviceBuf,   // [1] int32
    pub pos_dev: DeviceBuf,    // [1] int32 (posição atual de escrita KV)
    pub seq_len_dev: DeviceBuf,// [1] int32 (comprimento total da sequência = pos + 1)
    pub hidden: DeviceBuf,     // [hidden] bf16
    pub normed: DeviceBuf,     // [hidden] bf16
    pub q: DeviceBuf,          // [num_q_heads * head_dim] bf16
    pub k: DeviceBuf,          // [num_kv_heads * head_dim] bf16
    pub v: DeviceBuf,          // [num_kv_heads * head_dim] bf16
    pub attn_out: DeviceBuf,   // [num_q_heads * head_dim] bf16
    pub partial_m: DeviceBuf,  // [num_q_heads * FLASH_DECODE_SPLITS] f32
    pub partial_l: DeviceBuf,  // [num_q_heads * FLASH_DECODE_SPLITS] f32
    pub partial_o: DeviceBuf,  // [num_q_heads * FLASH_DECODE_SPLITS * head_dim] f32
    pub o_out: DeviceBuf,      // [hidden] bf16
    pub gate: DeviceBuf,       // [intermediate] bf16
    pub up: DeviceBuf,         // [intermediate] bf16
    pub mlp_mid: DeviceBuf,    // [intermediate] bf16
    pub mlp_out: DeviceBuf,    // [hidden] bf16
    pub logits: DeviceBuf,     // [vocab_size] bf16
}

impl DecodeBuffers {
    pub fn new(eng: &CudaEngine, cfg: &Qwen3Config) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let n_partials = cfg.num_attention_heads * FLASH_DECODE_SPLITS;
        Ok(Self {
            token_id: eng.alloc_zeroed(4)?,
            pos_dev: eng.alloc_zeroed(4)?,
            seq_len_dev: eng.alloc_zeroed(4)?,
            hidden: eng.alloc(cfg.hidden_size * 2)?,
            normed: eng.alloc(cfg.hidden_size * 2)?,
            q: eng.alloc(q_dim * 2)?,
            k: eng.alloc(kv_dim * 2)?,
            v: eng.alloc(kv_dim * 2)?,
            attn_out: eng.alloc(q_dim * 2)?,
            partial_m: eng.alloc(n_partials * 4)?,
            partial_l: eng.alloc(n_partials * 4)?,
            partial_o: eng.alloc(n_partials * cfg.head_dim * 4)?,
            o_out: eng.alloc(cfg.hidden_size * 2)?,
            gate: eng.alloc(cfg.intermediate_size * 2)?,
            up: eng.alloc(cfg.intermediate_size * 2)?,
            mlp_mid: eng.alloc(cfg.intermediate_size * 2)?,
            mlp_out: eng.alloc(cfg.hidden_size * 2)?,
            logits: eng.alloc(cfg.vocab_size * 2)?,
        })
    }
}

pub struct Qwen3TensxModel {
    pub cfg: Qwen3Config,
    mistral_reasoning_system: Option<String>,
    mistral_default_system: Option<ministral::DefaultSystemTemplate>,
    rope_frequencies: Option<(DeviceBuf, f32, f32, i32)>,
    pub tokenizer: Tokenizer,
    /// Cabeça `lm_head` em VRAM (WXE1). Em modelos tied (0.6B/4B) também serve `embed_tokens`.
    pub tied_head: Wxe1GpuTensor,
    /// Em modelos untied (`tie_word_embeddings=false`, ex.: Qwen3-8B), `embed_tokens` fica em RAM via mmap (0 VRAM!).
    embed_cpu: Option<(Arc<TensxBundle>, Wxe1FrameIndex)>,
    bundle_for_vision: Option<Arc<TensxBundle>>,
    ministral_vision_cfg: Option<ministral_vision::MinistralVisionConfig>,
    ministral_vision: OnceLock<ministral_vision::MinistralVisionEncoder>,
    pub final_norm: DeviceBuf,
    pub layers: Vec<Qwen3Layer>,
    /// Slab reutilizável em VRAM para camadas em Pinned RAM (streaming híbrido automático em GPUs menores).
    stage_slab: Option<DeviceBuf>,
    pub streamed_layers_count: usize,
    /// Scratch BF16 reutilizável (maior matriz linear) para prefill via cuBLAS Tensor Core.
    pub prefill_scratch: DeviceBuf,
    pub kv: KvCache,
    pub dec: DecodeBuffers,
    pub decode_graph: Option<CudaGraphExec>,
    pub weight_vram_bytes: usize,
    pub load_seconds: f64,
    /// Mantido por último para destruir o contexto CUDA somente após liberar todos os buffers/grafos.
    pub eng: Arc<CudaEngine>,
}

struct CpuLayer {
    input_layernorm: Vec<u8>,
    post_attention_layernorm: Vec<u8>,
    q_norm: Vec<u8>,
    k_norm: Vec<u8>,
    q_proj: Wxe1Parts,
    k_proj: Wxe1Parts,
    v_proj: Wxe1Parts,
    o_proj: Wxe1Parts,
    gate_proj: Wxe1Parts,
    up_proj: Wxe1Parts,
    down_proj: Wxe1Parts,
}

impl Qwen3TensxModel {
    /// Carrega um pacote `.tensx` diretamente via `mmap` para a GPU (paralelo em CPU com `rayon`).
    pub fn load<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        verify_sha256: bool,
        use_cuda_graph: bool,
    ) -> Result<Self> {
        Self::load_dense(
            bundle_path.as_ref(),
            max_seq,
            verify_sha256,
            use_cuda_graph,
            false,
        )
    }

    /// Executor nativo para Ministral 3 BF16 (texto + visão Pixtral em streaming).
    pub fn load_ministral<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        verify_sha256: bool,
        use_cuda_graph: bool,
    ) -> Result<Self> {
        Self::load_dense(
            bundle_path.as_ref(),
            max_seq,
            verify_sha256,
            use_cuda_graph,
            true,
        )
    }

    fn load_dense(
        bundle_path: &Path,
        max_seq: usize,
        verify_sha256: bool,
        use_cuda_graph: bool,
        mistral: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let bundle = Arc::new(TensxBundle::open(bundle_path)?);
        let template = if mistral { bundle.read_resource("chat_template.jinja").ok() } else { None };
        let mistral_reasoning_system = if mistral {
            template.as_deref()
                .and_then(ministral::reasoning_system_prompt).map(str::to_owned)
        } else {
            None
        };
        let mistral_default_system = if mistral_reasoning_system.is_none() {
            template.as_deref().and_then(ministral::DefaultSystemTemplate::parse)
        } else { None };
        let cfg_bytes = bundle.read_resource("config.json")?;
        let (cfg, rope, ministral_vision_cfg) = if mistral {
            let (cfg, rope) = ministral::parse_config(&cfg_bytes)?;
            ministral::validate_bundle(&bundle, &cfg)?;
            let vcfg = if bundle.segment("vision_tower.patch_conv.weight").is_some() {
                ministral_vision::MinistralVisionConfig::from_config_bytes(&cfg_bytes)?
            } else {
                None
            };
            (cfg, Some(rope), vcfg)
        } else {
            let cfg: Qwen3Config = serde_json::from_slice(&cfg_bytes)
                .context("Erro ao ler config.json embutido no pacote .tensx")?;
            (cfg, None, None)
        };
        let prefix = if mistral {
            "language_model.model"
        } else {
            "model"
        };
        let tok_bytes = bundle.read_resource("tokenizer.json")?;
        let tokenizer = Tokenizer::from_bytes(&tok_bytes)
            .map_err(|e| anyhow!("Erro ao carregar tokenizer.json: {}", e))?;

        let eng = CudaEngine::new(0)?;

        // Resolve lm_head e embed_tokens:
        // - tied (0.6B/4B): um único WXE1 em VRAM para ambos
        // - untied (8B/14B): lm_head em VRAM + embed_tokens indexado em RAM via mmap (poupa ~1 GiB VRAM!)
        let lm_head_name = if mistral {
            "language_model.lm_head.weight"
        } else {
            "lm_head.weight"
        };
        let embed_name = format!("{prefix}.embed_tokens.weight");
        let has_lm_head = (!mistral || !cfg.tie_word_embeddings)
            && bundle
                .segment(lm_head_name)
                .is_some_and(|s| s.codec == "exponent3");
        let has_embed = bundle
            .segment(&embed_name)
            .is_some_and(|s| s.codec == "exponent3");
        let head_name = if has_lm_head {
            lm_head_name
        } else if has_embed {
            &embed_name
        } else {
            bail!("Não foi encontrado tensor WXE1 para lm_head/embed_tokens no pacote .tensx")
        };
        let untied_embed_idx = if !cfg.tie_word_embeddings && has_lm_head && has_embed {
            Some(bundle.index_wxe1_frames(&embed_name)?)
        } else {
            None
        };

        // Extrai todas as camadas em paralelo na CPU (leitura mmap + contagem rápida de offsets)
        let cpu_layers: Vec<CpuLayer> = (0..cfg.num_hidden_layers)
            .into_par_iter()
            .map(|l| -> Result<CpuLayer> {
                let p = format!("{prefix}.layers.{l}");
                Ok(CpuLayer {
                    input_layernorm: bundle
                        .read_raw_bytes(&format!("{}.input_layernorm.weight", p), verify_sha256)?
                        .bytes,
                    post_attention_layernorm: bundle
                        .read_raw_bytes(
                            &format!("{}.post_attention_layernorm.weight", p),
                            verify_sha256,
                        )?
                        .bytes,
                    q_norm: if mistral {
                        Vec::new()
                    } else {
                        bundle
                            .read_raw_bytes(
                                &format!("{}.self_attn.q_norm.weight", p),
                                verify_sha256,
                            )?
                            .bytes
                    },
                    k_norm: if mistral {
                        Vec::new()
                    } else {
                        bundle
                            .read_raw_bytes(
                                &format!("{}.self_attn.k_norm.weight", p),
                                verify_sha256,
                            )?
                            .bytes
                    },
                    q_proj: bundle
                        .read_wxe1(&format!("{}.self_attn.q_proj.weight", p), verify_sha256)?,
                    k_proj: bundle
                        .read_wxe1(&format!("{}.self_attn.k_proj.weight", p), verify_sha256)?,
                    v_proj: bundle
                        .read_wxe1(&format!("{}.self_attn.v_proj.weight", p), verify_sha256)?,
                    o_proj: bundle
                        .read_wxe1(&format!("{}.self_attn.o_proj.weight", p), verify_sha256)?,
                    gate_proj: bundle
                        .read_wxe1(&format!("{}.mlp.gate_proj.weight", p), verify_sha256)?,
                    up_proj: bundle
                        .read_wxe1(&format!("{}.mlp.up_proj.weight", p), verify_sha256)?,
                    down_proj: bundle
                        .read_wxe1(&format!("{}.mlp.down_proj.weight", p), verify_sha256)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let head_cpu = bundle.read_wxe1(head_name, verify_sha256)?;
        let final_norm_cpu = bundle
            .read_raw_bytes(&format!("{prefix}.norm.weight"), verify_sha256)?
            .bytes;

        // Aloca estruturas fixas em VRAM primeiro para medir exatamente quanta VRAM livre sobra para as camadas
        let rope_frequencies = rope
            .map(|rope| -> Result<_> {
                let bytes: Vec<u8> = rope
                    .frequencies
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                Ok((
                    eng.upload_bytes(&bytes)?,
                    rope.scale,
                    rope.query_scale_beta,
                    rope.original_positions,
                ))
            })
            .transpose()?;
        let tied_head = eng.upload_wxe1(&head_cpu)?;
        let final_norm = eng.upload_bytes(&final_norm_cpu)?;
        let mut weight_vram_bytes = tied_head.nbytes() + final_norm.bytes;

        let mut max_linear_elems = 0usize;
        let mut max_layer_slab_bytes = 0usize;
        let mut total_layers_vram_need = 0usize;
        for cl in &cpu_layers {
            let mut lbytes = cl.input_layernorm.len()
                + cl.post_attention_layernorm.len()
                + cl.q_norm.len()
                + cl.k_norm.len();
            let mut lslab = 0usize;
            for p in [
                &cl.q_proj,
                &cl.k_proj,
                &cl.v_proj,
                &cl.o_proj,
                &cl.gate_proj,
                &cl.up_proj,
                &cl.down_proj,
            ] {
                max_linear_elems = max_linear_elems.max(p.shape[0] * p.shape[1]);
                let pb = p.common.len() + p.codes.len() + p.escapes.len() + p.table.len() + p.offsets.len() * 4;
                lbytes += pb;
                lslab += wxe1_parts_slab_bytes(p);
            }
            total_layers_vram_need += lbytes;
            max_layer_slab_bytes = max_layer_slab_bytes.max(lslab);
        }

        let prefill_scratch = eng.alloc(max_linear_elems * 2)?;
        let kv = KvCache::new(&eng, &cfg, max_seq)?;
        let dec = DecodeBuffers::new(&eng, &cfg)?;
        eng.sync()?;

        let (free_after_fixed, _total_vram) = eng.mem_info()?;
        let headroom_bytes: usize = 480 * 1024 * 1024;
        let need_hybrid = total_layers_vram_need + headroom_bytes > free_after_fixed;

        let stage_slab = if need_hybrid {
            Some(eng.alloc(max_layer_slab_bytes)?)
        } else {
            None
        };
        let (free_for_layers, _) = eng.mem_info()?;
        let layer_vram_budget = free_for_layers.saturating_sub(headroom_bytes);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut used_layer_vram = 0usize;
        let mut streamed_layers_count = 0usize;

        for cl in cpu_layers {
            let input_layernorm = eng.upload_bytes(&cl.input_layernorm)?;
            let post_attention_layernorm = eng.upload_bytes(&cl.post_attention_layernorm)?;
            let q_norm = if mistral {
                None
            } else {
                Some(eng.upload_bytes(&cl.q_norm)?)
            };
            let k_norm = if mistral {
                None
            } else {
                Some(eng.upload_bytes(&cl.k_norm)?)
            };
            let norm_bytes = input_layernorm.bytes
                + post_attention_layernorm.bytes
                + q_norm.as_ref().map_or(0, |b| b.bytes)
                + k_norm.as_ref().map_or(0, |b| b.bytes);
            weight_vram_bytes += norm_bytes;

            let proj_bytes: usize = [
                &cl.q_proj,
                &cl.k_proj,
                &cl.v_proj,
                &cl.o_proj,
                &cl.gate_proj,
                &cl.up_proj,
                &cl.down_proj,
            ]
            .iter()
            .map(|p| p.common.len() + p.codes.len() + p.escapes.len() + p.table.len() + p.offsets.len() * 4)
            .sum();

            let put_on_gpu = !need_hybrid || (used_layer_vram + proj_bytes <= layer_vram_budget);
            let weights = if put_on_gpu {
                let q_proj = eng.upload_wxe1(&cl.q_proj)?;
                let k_proj = eng.upload_wxe1(&cl.k_proj)?;
                let v_proj = eng.upload_wxe1(&cl.v_proj)?;
                let o_proj = eng.upload_wxe1(&cl.o_proj)?;
                let gate_proj = eng.upload_wxe1(&cl.gate_proj)?;
                let up_proj = eng.upload_wxe1(&cl.up_proj)?;
                let down_proj = eng.upload_wxe1(&cl.down_proj)?;
                let gbytes = q_proj.nbytes()
                    + k_proj.nbytes()
                    + v_proj.nbytes()
                    + o_proj.nbytes()
                    + gate_proj.nbytes()
                    + up_proj.nbytes()
                    + down_proj.nbytes();
                weight_vram_bytes += gbytes;
                used_layer_vram += gbytes;
                Qwen3LayerWeights::Gpu {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    gate_proj,
                    up_proj,
                    down_proj,
                }
            } else {
                let (pinned, total_bytes, descs) = pack_layer_to_pinned(&eng, &cl)?;
                streamed_layers_count += 1;
                Qwen3LayerWeights::PinnedRam {
                    pinned,
                    total_bytes,
                    descs,
                }
            };

            layers.push(Qwen3Layer {
                input_layernorm,
                post_attention_layernorm,
                q_norm,
                k_norm,
                weights,
            });
        }
        if streamed_layers_count > 0 {
            eprintln!(
                "[tensx-qwen3] Modo híbrido automático: {}/{} camadas residentes em VRAM + {} camadas em Pinned RAM (PCIe DMA)",
                cfg.num_hidden_layers - streamed_layers_count,
                cfg.num_hidden_layers,
                streamed_layers_count
            );
        }
        eng.sync()?;

        let bundle_for_vision = ministral_vision_cfg.as_ref().map(|_| Arc::clone(&bundle));
        let embed_cpu = untied_embed_idx.map(|idx| (bundle, idx));
        let mut model = Self {
            eng,
            cfg,
            mistral_reasoning_system,
            mistral_default_system,
            rope_frequencies,
            tokenizer,
            tied_head,
            embed_cpu,
            bundle_for_vision,
            ministral_vision_cfg,
            ministral_vision: OnceLock::new(),
            final_norm,
            layers,
            stage_slab,
            streamed_layers_count,
            prefill_scratch,
            kv,
            dec,
            decode_graph: None,
            weight_vram_bytes,
            load_seconds: t0.elapsed().as_secs_f64(),
        };

        if use_cuda_graph && model.streamed_layers_count == 0 {
            model.capture_decode_graph()?;
        }
        Ok(model)
    }

    fn run_rmsnorm(
        &self,
        x_ptr: CuDevicePtr,
        w_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        num_tokens: usize,
    ) -> Result<()> {
        let mut xp = x_ptr;
        let mut wp = w_ptr;
        let mut op = out_ptr;
        let mut hid = self.cfg.hidden_size as i32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hid as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.eng.launch(self.eng.k_rmsnorm, num_tokens as u32, 256, &mut params) }
    }

    fn run_swiglu(&self, g_ptr: CuDevicePtr, u_ptr: CuDevicePtr, out_ptr: CuDevicePtr, n: usize) -> Result<()> {
        let mut gp = g_ptr;
        let mut up = u_ptr;
        let mut op = out_ptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.eng
                .launch(self.eng.k_swiglu, ((n + 255) / 256) as u32, 256, &mut params)
        }
    }

    fn run_res_add(&self, a_ptr: CuDevicePtr, b_ptr: CuDevicePtr, n: usize) -> Result<()> {
        let mut ap = a_ptr;
        let mut bp = b_ptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.eng
                .launch(self.eng.k_residual_add, ((n + 255) / 256) as u32, 256, &mut params)
        }
    }

    /// Em modelos untied (ex.: Qwen3-8B), busca a linha BF16 de `embed_tokens` na RAM (0 VRAM) e sobe 8 KiB para `dec.hidden`.
    fn upload_cpu_embed_token(&self, token_id: u32) -> Result<()> {
        if let Some((bundle, idx)) = &self.embed_cpu {
            let h = self.cfg.hidden_size;
            let row = bundle.decode_wxe1_slice_bf16(idx, (token_id as usize) * h, h)?;
            self.eng.upload_u16_async(&self.dec.hidden, &row)?;
        }
        Ok(())
    }

    fn upload_cpu_embed_batch(&self, token_ids: &[u32], dst: &DeviceBuf) -> Result<bool> {
        let Some((bundle, idx)) = &self.embed_cpu else {
            return Ok(false);
        };
        let h = self.cfg.hidden_size;
        let mut all = Vec::with_capacity(token_ids.len() * h);
        for &tid in token_ids {
            let row = bundle.decode_wxe1_slice_bf16(idx, (tid as usize) * h, h)?;
            all.extend_from_slice(&row);
        }
        self.eng.upload_u16_async(dst, &all)?;
        Ok(true)
    }

    /// Executa 1 passo de decodificação unitária usando buffers estáticos `self.dec` (capturável em CUDA Graph!).
    fn enqueue_decode_step_with_argmax(&self) -> Result<()> {
        let cfg = &self.cfg;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let total_heads = (cfg.num_attention_heads + cfg.num_key_value_heads) as u32;

        // 1) Embedding lookup direto em WXE1 na GPU quando tied; quando untied, `dec.hidden` já foi preenchido via RAM!
        if self.embed_cpu.is_none() {
            self.tied_head
                .embed_gather(&self.eng, self.dec.token_id.ptr, self.dec.hidden.ptr, 1)?;
        }

        // 2) Camadas Transformer
        for (li, layer) in self.layers.iter().enumerate() {
            let [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj] =
                layer.resolve_views(&self.eng, self.stage_slab.as_ref())?;
            self.run_rmsnorm(self.dec.hidden.ptr, layer.input_layernorm.ptr, self.dec.normed.ptr, 1)?;

            q_proj.matvec(&self.eng, self.dec.normed.ptr, self.dec.q.ptr)?;
            k_proj.matvec(&self.eng, self.dec.normed.ptr, self.dec.k.ptr)?;
            v_proj.matvec(&self.eng, self.dec.normed.ptr, self.dec.v.ptr)?;

            // QK-Norm + RoPE + escrita direta no KV Cache na posição `dec.pos_dev`
            {
                let mut qp = self.dec.q.ptr;
                let mut kp = self.dec.k.ptr;
                let mut vp = self.dec.v.ptr;
                let mut qnw = layer.q_norm.as_ref().map_or(0, |b| b.ptr);
                let mut knw = layer.k_norm.as_ref().map_or(0, |b| b.ptr);
                let mut kc = self.kv.k[li].ptr;
                let mut vc = self.kv.v[li].ptr;
                let mut pos_ptr = self.dec.pos_dev.ptr;
                let mut start_pos = 0i32;
                let mut nqh = cfg.num_attention_heads as i32;
                let mut nkvh = cfg.num_key_value_heads as i32;
                let mut hd = cfg.head_dim as i32;
                let mut ms = self.kv.max_seq as i32;
                let mut theta = cfg.rope_theta;
                let mut eps = cfg.rms_norm_eps;
                let mut inv_freqs: CuDevicePtr = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(0, |(b, _, _, _)| b.ptr);
                let mut rope_scale = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(1.0, |(_, scale, _, _)| *scale);
                let mut query_beta = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(0.0, |(_, _, beta, _)| *beta);
                let mut original_positions = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(1, |(_, _, _, pos)| *pos);
                let mut mistral_bf16_rope = i32::from(cfg.is_mistral);
                let mut params: [*mut c_void; 20] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut qnw as *mut _ as *mut c_void,
                    &mut knw as *mut _ as *mut c_void,
                    &mut kc as *mut _ as *mut c_void,
                    &mut vc as *mut _ as *mut c_void,
                    &mut pos_ptr as *mut _ as *mut c_void,
                    &mut start_pos as *mut _ as *mut c_void,
                    &mut nqh as *mut _ as *mut c_void,
                    &mut nkvh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ms as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut inv_freqs as *mut _ as *mut c_void,
                    &mut rope_scale as *mut _ as *mut c_void,
                    &mut query_beta as *mut _ as *mut c_void,
                    &mut original_positions as *mut _ as *mut c_void,
                    &mut mistral_bf16_rope as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.eng.launch(
                        self.eng.k_qk_norm_rope_kv,
                        total_heads,
                        (cfg.head_dim / 2) as u32,
                        &mut params,
                    )?;
                }
            }

            if cfg.is_mistral {
                // O kernel unitário reproduziu a referência nos testes de Ministral.
                // O caminho Split-KV precisa de validação numérica para esta família.
                let mut qp = self.dec.q.ptr;
                let mut kc = self.kv.k[li].ptr;
                let mut vc = self.kv.v[li].ptr;
                let mut op = self.dec.attn_out.ptr;
                let mut slp = self.dec.seq_len_dev.ptr;
                let mut fixed_sl = 0i32;
                let mut nqh = cfg.num_attention_heads as i32;
                let mut nkvh = cfg.num_key_value_heads as i32;
                let mut hd = cfg.head_dim as i32;
                let mut ms = self.kv.max_seq as i32;
                let mut sc = scale;
                let mut params: [*mut c_void; 11] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kc as *mut _ as *mut c_void,
                    &mut vc as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut slp as *mut _ as *mut c_void,
                    &mut fixed_sl as *mut _ as *mut c_void,
                    &mut nqh as *mut _ as *mut c_void,
                    &mut nkvh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ms as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.eng.launch(
                        self.eng.k_gqa_flash_decode,
                        cfg.num_attention_heads as u32,
                        256,
                        &mut params,
                    )?;
                }
            } else {
                // FlashDecoding GQA Split-KV compartilhado (Stage 1: 4x menos tráfego KV + 64 blocos em 46 SMs)
                {
                    let mut qp = self.dec.q.ptr;
                    let mut kc = self.kv.k[li].ptr;
                    let mut vc = self.kv.v[li].ptr;
                    let mut pm = self.dec.partial_m.ptr;
                    let mut pl = self.dec.partial_l.ptr;
                    let mut po = self.dec.partial_o.ptr;
                    let mut slp = self.dec.seq_len_dev.ptr;
                    let mut fixed_sl = 0i32;
                    let mut nqh = cfg.num_attention_heads as i32;
                    let mut nkvh = cfg.num_key_value_heads as i32;
                    let mut nspl = FLASH_DECODE_SPLITS as i32;
                    let mut ms = self.kv.max_seq as i32;
                    let mut sc = scale;
                    let mut params: [*mut c_void; 13] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kc as *mut _ as *mut c_void,
                        &mut vc as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pl as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut slp as *mut _ as *mut c_void,
                        &mut fixed_sl as *mut _ as *mut c_void,
                        &mut nqh as *mut _ as *mut c_void,
                        &mut nkvh as *mut _ as *mut c_void,
                        &mut nspl as *mut _ as *mut c_void,
                        &mut ms as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(
                            self.eng.k_gqa_flash_decode_split,
                            (cfg.num_key_value_heads * FLASH_DECODE_SPLITS) as u32,
                            256,
                            &mut params,
                        )?;
                    }
                }
                // Stage 2: Redução dos 8 splits por cabeça Q (< 2 us)
                {
                    let mut pm = self.dec.partial_m.ptr;
                    let mut pl = self.dec.partial_l.ptr;
                    let mut po = self.dec.partial_o.ptr;
                    let mut op = self.dec.attn_out.ptr;
                    let mut nspl = FLASH_DECODE_SPLITS as i32;
                    let mut params: [*mut c_void; 5] = [
                        &mut pm as *mut _ as *mut c_void,
                        &mut pl as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nspl as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.eng.launch(
                            self.eng.k_gqa_flash_decode_reduce,
                            cfg.num_attention_heads as u32,
                            32,
                            &mut params,
                        )?;
                    }
                }
            }

            o_proj.matvec(&self.eng, self.dec.attn_out.ptr, self.dec.o_out.ptr)?;
            self.run_res_add(self.dec.hidden.ptr, self.dec.o_out.ptr, cfg.hidden_size)?;

            self.run_rmsnorm(
                self.dec.hidden.ptr,
                layer.post_attention_layernorm.ptr,
                self.dec.normed.ptr,
                1,
            )?;
            gate_proj.matvec(&self.eng, self.dec.normed.ptr, self.dec.gate.ptr)?;
            up_proj.matvec(&self.eng, self.dec.normed.ptr, self.dec.up.ptr)?;
            self.run_swiglu(
                self.dec.gate.ptr,
                self.dec.up.ptr,
                self.dec.mlp_mid.ptr,
                cfg.intermediate_size,
            )?;
            down_proj.matvec(&self.eng, self.dec.mlp_mid.ptr, self.dec.mlp_out.ptr)?;
            self.run_res_add(self.dec.hidden.ptr, self.dec.mlp_out.ptr, cfg.hidden_size)?;
        }

        // 3) Final RMSNorm + lm_head (WXE1) + argmax com avanço automático de pos_dev e seq_len_dev!
        self.run_rmsnorm(self.dec.hidden.ptr, self.final_norm.ptr, self.dec.normed.ptr, 1)?;
        self.tied_head.matvec(&self.eng, self.dec.normed.ptr, self.dec.logits.ptr)?;

        {
            let mut lp = self.dec.logits.ptr;
            let mut tp = self.dec.token_id.ptr;
            let mut pp = self.dec.pos_dev.ptr;
            let mut slp = self.dec.seq_len_dev.ptr;
            let mut vs = cfg.vocab_size as i32;
            let mut params: [*mut c_void; 5] = [
                &mut lp as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut slp as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
            ];
            unsafe { self.eng.launch(self.eng.k_argmax_advance, 1, 256, &mut params)? };
        }
        Ok(())
    }

    pub fn capture_decode_graph(&mut self) -> Result<()> {
        // Warmup de 2 passos fora da captura
        self.eng.upload_i32_async(&self.dec.token_id, &[1])?;
        self.eng.upload_i32_async(&self.dec.pos_dev, &[0])?;
        self.eng.upload_i32_async(&self.dec.seq_len_dev, &[1])?;
        self.enqueue_decode_step_with_argmax()?;
        self.eng.sync()?;

        self.eng.begin_graph_capture()?;
        self.enqueue_decode_step_with_argmax()?;
        let graph = self.eng.end_graph_capture()?;
        self.decode_graph = Some(graph);
        Ok(())
    }

    pub fn has_vision(&self) -> bool {
        self.ministral_vision_cfg.is_some()
    }

    pub fn image_token_id(&self) -> Option<u32> {
        self.ministral_vision_cfg.as_ref().map(|c| c.image_token_index)
    }

    fn get_or_load_vision(&self) -> Result<&ministral_vision::MinistralVisionEncoder> {
        if let Some(enc) = self.ministral_vision.get() {
            return Ok(enc);
        }
        let cfg = self
            .ministral_vision_cfg
            .as_ref()
            .ok_or_else(|| anyhow!("Este modelo não possui codificador visual Pixtral"))?;
        let bundle = self
            .bundle_for_vision
            .as_ref()
            .ok_or_else(|| anyhow!("Bundle indisponível para carregar codificador visual"))?;
        let enc = ministral_vision::MinistralVisionEncoder::load(bundle, cfg.clone())?;
        let _ = self.ministral_vision.set(enc);
        Ok(self.ministral_vision.get().unwrap())
    }

    pub fn encode_image_bytes_with_grid(&self, img_bytes: &[u8]) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let enc = self.get_or_load_vision()?;
        enc.encode_image_bytes_with_grid(&self.eng, img_bytes)
    }

    pub fn encode_image_bytes(&self, img_bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
        let (embeds, _, _) = self.encode_image_bytes_with_grid(img_bytes)?;
        Ok(embeds)
    }

    /// Executa forward em lote para `batch_ids` iniciando na posição `start_pos` do cache KV.
    /// Retorna os argmax exatos em BF16 para cada posição `0..batch_ids.len()` (usado em prefill e verificação especulativa).
    pub fn forward_batch_argmax(&self, batch_ids: &[u32], start_pos: usize, all_positions: bool) -> Result<Vec<u32>> {
        self.forward_batch_argmax_with_embeds(batch_ids, None, start_pos, all_positions)
    }

    pub fn forward_batch_argmax_with_embeds(
        &self,
        batch_ids: &[u32],
        embeds_override: Option<&[Option<&[u16]>]>,
        start_pos: usize,
        all_positions: bool,
    ) -> Result<Vec<u32>> {
        let t = batch_ids.len();
        if t == 0 || start_pos + t >= self.kv.max_seq {
            bail!("Lote fora do limite max_seq: start={} len={} max={}", start_pos, t, self.kv.max_seq);
        }
        let cfg = &self.cfg;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let ids_i32: Vec<i32> = batch_ids.iter().map(|&x| x as i32).collect();
        let ids_dev = self.eng.alloc(t * 4)?;
        self.eng.upload_i32_async(&ids_dev, &ids_i32)?;

        let hidden = self.eng.alloc(t * cfg.hidden_size * 2)?;
        let normed = self.eng.alloc(t * cfg.hidden_size * 2)?;
        let q = self.eng.alloc(t * q_dim * 2)?;
        let k = self.eng.alloc(t * kv_dim * 2)?;
        let v = self.eng.alloc(t * kv_dim * 2)?;
        let attn_out = self.eng.alloc(t * q_dim * 2)?;
        let o_out = self.eng.alloc(t * cfg.hidden_size * 2)?;
        let gate = self.eng.alloc(t * cfg.intermediate_size * 2)?;
        let up = self.eng.alloc(t * cfg.intermediate_size * 2)?;
        let mlp_mid = self.eng.alloc(t * cfg.intermediate_size * 2)?;
        let mlp_out = self.eng.alloc(t * cfg.hidden_size * 2)?;

        let has_override = embeds_override.is_some_and(|s| s.iter().any(|x| x.is_some()));
        if has_override {
            let ovs = embeds_override.unwrap();
            let h = cfg.hidden_size;
            if let Some((bundle, idx)) = &self.embed_cpu {
                let mut all = Vec::with_capacity(t * h);
                for (ti, &tid) in batch_ids.iter().enumerate() {
                    if let Some(ov) = ovs.get(ti).and_then(|x| *x) {
                        if ov.len() != h {
                            bail!("Embedding visual com dimensão inválida: esperado {h}, obtido {}", ov.len());
                        }
                        all.extend_from_slice(ov);
                    } else {
                        let row = bundle.decode_wxe1_slice_bf16(idx, (tid as usize) * h, h)?;
                        all.extend_from_slice(&row);
                    }
                }
                self.eng.upload_u16_async(&hidden, &all)?;
            } else {
                self.tied_head.embed_gather(&self.eng, ids_dev.ptr, hidden.ptr, t)?;
                let mut ti = 0usize;
                while ti < t {
                    if ovs.get(ti).and_then(|x| *x).is_some() {
                        let start = ti;
                        let mut packed = Vec::new();
                        while ti < t {
                            if let Some(ov) = ovs.get(ti).and_then(|x| *x) {
                                if ov.len() != h {
                                    bail!("Embedding visual com dimensão inválida: esperado {h}, obtido {}", ov.len());
                                }
                                packed.extend_from_slice(ov);
                                ti += 1;
                            } else {
                                break;
                            }
                        }
                        let bytes = unsafe {
                            std::slice::from_raw_parts(packed.as_ptr() as *const u8, packed.len() * 2)
                        };
                        self.eng
                            .upload_bytes_range(hidden.ptr + (start * h * 2) as u64, bytes)?;
                        self.eng.sync()?;
                    } else {
                        ti += 1;
                    }
                }
            }
        } else if !self.upload_cpu_embed_batch(batch_ids, &hidden)? {
            self.tied_head.embed_gather(&self.eng, ids_dev.ptr, hidden.ptr, t)?;
        }

        let total_heads = (t * (cfg.num_attention_heads + cfg.num_key_value_heads)) as u32;
        for (li, layer) in self.layers.iter().enumerate() {
            let [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj] =
                layer.resolve_views(&self.eng, self.stage_slab.as_ref())?;
            self.run_rmsnorm(hidden.ptr, layer.input_layernorm.ptr, normed.ptr, t)?;
            q_proj.matmul_prefill(&self.eng, normed.ptr, q.ptr, &self.prefill_scratch, t)?;
            k_proj.matmul_prefill(&self.eng, normed.ptr, k.ptr, &self.prefill_scratch, t)?;
            v_proj.matmul_prefill(&self.eng, normed.ptr, v.ptr, &self.prefill_scratch, t)?;

            {
                let mut qp = q.ptr;
                let mut kp = k.ptr;
                let mut vp = v.ptr;
                let mut qnw = layer.q_norm.as_ref().map_or(0, |b| b.ptr);
                let mut knw = layer.k_norm.as_ref().map_or(0, |b| b.ptr);
                let mut kc = self.kv.k[li].ptr;
                let mut vc = self.kv.v[li].ptr;
                let mut pos_ptr: CuDevicePtr = 0;
                let mut sp = start_pos as i32;
                let mut nqh = cfg.num_attention_heads as i32;
                let mut nkvh = cfg.num_key_value_heads as i32;
                let mut hd = cfg.head_dim as i32;
                let mut ms = self.kv.max_seq as i32;
                let mut theta = cfg.rope_theta;
                let mut eps = cfg.rms_norm_eps;
                let mut inv_freqs: CuDevicePtr = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(0, |(b, _, _, _)| b.ptr);
                let mut rope_scale = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(1.0, |(_, scale, _, _)| *scale);
                let mut query_beta = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(0.0, |(_, _, beta, _)| *beta);
                let mut original_positions = self
                    .rope_frequencies
                    .as_ref()
                    .map_or(1, |(_, _, _, pos)| *pos);
                let mut mistral_bf16_rope = i32::from(cfg.is_mistral);
                let mut params: [*mut c_void; 20] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut qnw as *mut _ as *mut c_void,
                    &mut knw as *mut _ as *mut c_void,
                    &mut kc as *mut _ as *mut c_void,
                    &mut vc as *mut _ as *mut c_void,
                    &mut pos_ptr as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut nqh as *mut _ as *mut c_void,
                    &mut nkvh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ms as *mut _ as *mut c_void,
                    &mut theta as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut inv_freqs as *mut _ as *mut c_void,
                    &mut rope_scale as *mut _ as *mut c_void,
                    &mut query_beta as *mut _ as *mut c_void,
                    &mut original_positions as *mut _ as *mut c_void,
                    &mut mistral_bf16_rope as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.eng.launch(
                        self.eng.k_qk_norm_rope_kv,
                        total_heads,
                        (cfg.head_dim / 2) as u32,
                        &mut params,
                    )?;
                }
            }

            {
                let mut qp = q.ptr;
                let mut kc = self.kv.k[li].ptr;
                let mut vc = self.kv.v[li].ptr;
                let mut op = attn_out.ptr;
                let mut sp = start_pos as i32;
                let mut nt = t as i32;
                let mut nqh = cfg.num_attention_heads as i32;
                let mut nkvh = cfg.num_key_value_heads as i32;
                let mut hd = cfg.head_dim as i32;
                let mut ms = self.kv.max_seq as i32;
                let mut sc = scale;
                let mut params: [*mut c_void; 11] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kc as *mut _ as *mut c_void,
                    &mut vc as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut nt as *mut _ as *mut c_void,
                    &mut nqh as *mut _ as *mut c_void,
                    &mut nkvh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ms as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                unsafe {
                    let total_work = t * cfg.num_attention_heads;
                    self.eng.launch(
                        self.eng.k_gqa_flash_prefill,
                        ((total_work + 3) / 4) as u32,
                        128,
                        &mut params,
                    )?;
                }
            }

            o_proj.matmul_prefill(&self.eng, attn_out.ptr, o_out.ptr, &self.prefill_scratch, t)?;
            self.run_res_add(hidden.ptr, o_out.ptr, t * cfg.hidden_size)?;

            self.run_rmsnorm(hidden.ptr, layer.post_attention_layernorm.ptr, normed.ptr, t)?;
            gate_proj.matmul_prefill(&self.eng, normed.ptr, gate.ptr, &self.prefill_scratch, t)?;
            up_proj.matmul_prefill(&self.eng, normed.ptr, up.ptr, &self.prefill_scratch, t)?;
            self.run_swiglu(gate.ptr, up.ptr, mlp_mid.ptr, t * cfg.intermediate_size)?;
            down_proj.matmul_prefill(&self.eng, mlp_mid.ptr, mlp_out.ptr, &self.prefill_scratch, t)?;
            self.run_res_add(hidden.ptr, mlp_out.ptr, t * cfg.hidden_size)?;
        }

        if !all_positions {
            let last_hidden = hidden.ptr + ((t - 1) * cfg.hidden_size * 2) as u64;
            self.run_rmsnorm(last_hidden, self.final_norm.ptr, self.dec.normed.ptr, 1)?;
            self.tied_head.matvec(&self.eng, self.dec.normed.ptr, self.dec.logits.ptr)?;
            let mut lp = self.dec.logits.ptr;
            let mut tp = self.dec.token_id.ptr;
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
            self.eng.sync()?;
            let tok0 = self.eng.download_i32(&self.dec.token_id, 1)?[0] as u32;
            return Ok(vec![tok0]);
        }

        // Calcula argmax de cada uma das `t` posições lendo `tied_head` UMA ÚNICA VEZ quando `t <= 8`!
        let out_ids_dev = self.eng.alloc(t * 4)?;
        let mut null_ptr: CuDevicePtr = 0;
        let mut vs = cfg.vocab_size as i32;
        if t <= 8 {
            self.run_rmsnorm(hidden.ptr, self.final_norm.ptr, normed.ptr, t)?;
            let batch_logits = self.eng.alloc(t * cfg.vocab_size * 2)?;
            self.tied_head.matmul_small_batch(&self.eng, normed.ptr, batch_logits.ptr, t)?;
            for i in 0..t {
                let mut lp = batch_logits.ptr + (i * cfg.vocab_size * 2) as u64;
                let mut tp = out_ids_dev.ptr + (i * 4) as u64;
                let mut params: [*mut c_void; 5] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut tp as *mut _ as *mut c_void,
                    &mut null_ptr as *mut _ as *mut c_void,
                    &mut null_ptr as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                ];
                unsafe { self.eng.launch(self.eng.k_argmax_advance, 1, 256, &mut params)? };
            }
        } else {
            for i in 0..t {
                let h_i = hidden.ptr + (i * cfg.hidden_size * 2) as u64;
                self.run_rmsnorm(h_i, self.final_norm.ptr, self.dec.normed.ptr, 1)?;
                self.tied_head.matvec(&self.eng, self.dec.normed.ptr, self.dec.logits.ptr)?;
                let mut lp = self.dec.logits.ptr;
                let mut tp = out_ids_dev.ptr + (i * 4) as u64;
                let mut params: [*mut c_void; 5] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut tp as *mut _ as *mut c_void,
                    &mut null_ptr as *mut _ as *mut c_void,
                    &mut null_ptr as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                ];
                unsafe { self.eng.launch(self.eng.k_argmax_advance, 1, 256, &mut params)? };
            }
        }
        self.eng.sync()?;
        let ids = self.eng.download_i32(&out_ids_dev, t)?;
        Ok(ids.into_iter().map(|x| x as u32).collect())
    }

    /// Prefill em lote de `prompt_ids`. Retorna o primeiro token gerado (argmax do último logit).
    pub fn prefill(&self, prompt_ids: &[u32]) -> Result<u32> {
        let t = prompt_ids.len();
        let tok0 = self.forward_batch_argmax(prompt_ids, 0, false)?[0];
        self.eng.upload_i32_async(&self.dec.token_id, &[tok0 as i32])?;
        self.eng.upload_i32_async(&self.dec.pos_dev, &[t as i32])?;
        self.eng.upload_i32_async(&self.dec.seq_len_dev, &[(t + 1) as i32])?;
        self.eng.sync()?;
        Ok(tok0)
    }

    /// Prefill em chunks com suporte a embeddings visuais, cancelamento instantâneo e progresso atômico.
    pub fn prefill_cancelable_with_progress_embeds(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
    ) -> Result<Option<u32>> {
        let t = prompt_ids.len();
        if t == 0 {
            bail!("Prompt vazio");
        }
        let img_tok = self.image_token_id();
        let active_vis = visual_embeds.filter(|v| !v.is_empty());
        if active_vis.is_some() && img_tok.is_none() {
            bail!("Embeddings visuais fornecidos para modelo sem token de imagem configurado");
        }
        if let Some(pp) = prefill_progress {
            pp.total.store(t, Ordering::Relaxed);
            pp.cached.store(0, Ordering::Relaxed);
            pp.done.store(0, Ordering::Relaxed);
        }
        const CHUNK: usize = 256;
        let mut off = 0usize;
        let mut vis_cursor = 0usize;
        let mut tok0 = 0u32;
        while off < t {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok(None);
            }
            let end = (off + CHUNK).min(t);
            if let (Some(vembeds), Some(itok)) = (active_vis, img_tok) {
                let chunk = &prompt_ids[off..end];
                let mut overrides: Vec<Option<&[u16]>> = Vec::with_capacity(chunk.len());
                let mut any_ov = false;
                for &tid in chunk {
                    if tid == itok {
                        if vis_cursor >= vembeds.len() {
                            bail!(
                                "Mais tokens [IMG] no prompt do que embeddings visuais codificados ({})",
                                vembeds.len()
                            );
                        }
                        overrides.push(Some(vembeds[vis_cursor].as_slice()));
                        vis_cursor += 1;
                        any_ov = true;
                    } else {
                        overrides.push(None);
                    }
                }
                let ov_arg = if any_ov { Some(overrides.as_slice()) } else { None };
                tok0 = self.forward_batch_argmax_with_embeds(chunk, ov_arg, off, false)?[0];
            } else {
                tok0 = self.forward_batch_argmax(&prompt_ids[off..end], off, false)?[0];
            }
            off = end;
            if let Some(pp) = prefill_progress {
                pp.done.store(off, Ordering::Relaxed);
            }
        }
        if let Some(vembeds) = active_vis {
            if vis_cursor != vembeds.len() {
                bail!(
                    "Embeddings visuais não consumidos integralmente: consumidos {vis_cursor}, total {}",
                    vembeds.len()
                );
            }
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        self.eng.upload_i32_async(&self.dec.token_id, &[tok0 as i32])?;
        self.eng.upload_i32_async(&self.dec.pos_dev, &[t as i32])?;
        self.eng.upload_i32_async(&self.dec.seq_len_dev, &[(t + 1) as i32])?;
        self.eng.sync()?;
        Ok(Some(tok0))
    }

    /// Prefill em chunks com cancelamento instantâneo e progresso atômico entre lotes de 256 tokens.
    pub fn prefill_cancelable_with_progress(
        &self,
        prompt_ids: &[u32],
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
    ) -> Result<Option<u32>> {
        self.prefill_cancelable_with_progress_embeds(prompt_ids, None, cancel, prefill_progress)
    }

    /// Prefill em chunks com cancelamento instantâneo entre lotes de 256 tokens.
    pub fn prefill_cancelable(&self, prompt_ids: &[u32], cancel: Option<&AtomicBool>) -> Result<Option<u32>> {
        self.prefill_cancelable_with_progress(prompt_ids, cancel, None)
    }

    /// Busca sufixo n-grama no histórico para propor até `draft_k` tokens candidatos (especulação sem perdas).
    fn propose_ngram(history: &[u32], draft_k: usize) -> Vec<u32> {
        for n in [5usize, 4] {
            if history.len() < n + 1 {
                continue;
            }
            let needle = &history[history.len() - n..];
            // Procura a ocorrência mais recente antes do final
            for i in (0..history.len() - n).rev() {
                if &history[i..i + n] == needle {
                    let avail = (history.len() - (i + n)).min(draft_k);
                    if avail > 0 {
                        return history[i + n..i + n + avail].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }

    /// Gera `max_new_tokens` tokens com decodificação especulativa exata por n-grama (0 perda de qualidade).
    /// Quando não há match de n-grama, cai automaticamente no CUDA Graph unitário ultrarrápido!
    pub fn generate_speculative_greedy<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        let eos = self.cfg.eos_ids();
        let t_pre = Instant::now();
        let first_tok = self.prefill(prompt_ids)?;
        let prefill_seconds = t_pre.elapsed().as_secs_f64();

        let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
        history.extend_from_slice(prompt_ids);
        history.push(first_tok);

        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(first_tok);
        if stop_on_eos && eos.contains(&first_tok) {
            strip_terminal_eos(&mut generated, stop_on_eos, &eos);
            return Ok(GenerationResult {
                generated_ids: generated,
                prefill_seconds,
                decode_seconds: 0.0,
                token_latencies_ms: Vec::new(),
                spec_proposed: 0,
                spec_accepted: 0,
            });
        }
        on_token(first_tok);

        let mut latencies_ms = Vec::with_capacity(max_new_tokens);
        let mut spec_proposed = 0usize;
        let mut spec_accepted = 0usize;
        let t_dec = Instant::now();

        while generated.len() < max_new_tokens && history.len() < self.kv.max_seq - 1 {
            let remaining = (max_new_tokens - generated.len()).min(self.kv.max_seq - 1 - history.len());
            let draft = if draft_k > 0 && remaining >= 2 {
                Self::propose_ngram(&history, draft_k.min(remaining - 1))
            } else {
                Vec::new()
            };

            if draft.len() >= 2 {
                // Verifica [last_tok, d0, d1, ..., d_{k-1}] em UMA passagem em lote exata!
                let ts = Instant::now();
                let start_pos = history.len() - 1;
                let mut batch = Vec::with_capacity(1 + draft.len());
                batch.push(*history.last().unwrap());
                batch.extend_from_slice(&draft);
                spec_proposed += draft.len();

                let preds = self.forward_batch_argmax(&batch, start_pos, true)?;
                let step_ms = ts.elapsed().as_secs_f64() * 1000.0;

                // Aceita prefixo exato + 1 token exato adicional
                let gen_before = generated.len();
                let mut accepted_here = 0usize;
                let mut hit_eos = false;
                for i in 0..draft.len() {
                    let exact_tok = preds[i];
                    generated.push(exact_tok);
                    history.push(exact_tok);
                    if stop_on_eos && eos.contains(&exact_tok) {
                        hit_eos = true;
                        break;
                    }
                    on_token(exact_tok);
                    if exact_tok == draft[i] {
                        accepted_here += 1;
                        spec_accepted += 1;
                    } else {
                        break;
                    }
                }
                if !hit_eos && accepted_here == draft.len() && generated.len() < max_new_tokens {
                    let bonus = preds[draft.len()];
                    generated.push(bonus);
                    history.push(bonus);
                    if stop_on_eos && eos.contains(&bonus) {
                        hit_eos = true;
                    } else {
                        on_token(bonus);
                    }
                }
                let produced = generated.len() - gen_before;
                let per_tok = step_ms / (produced.max(1) as f64);
                for _ in 0..produced {
                    latencies_ms.push(per_tok);
                }

                // Sincroniza buffers do CUDA Graph para a posição real após o aceite!
                let last_tok = *history.last().unwrap();
                let next_pos = (history.len() - 1) as i32;
                self.eng.upload_i32_async(&self.dec.token_id, &[last_tok as i32])?;
                self.eng.upload_i32_async(&self.dec.pos_dev, &[next_pos])?;
                self.eng.upload_i32_async(&self.dec.seq_len_dev, &[next_pos + 1])?;
                self.eng.sync()?;
                if hit_eos {
                    break;
                }
            } else {
                // Caminho normal: 1 passo unitário via CUDA Graph!
                let ts = Instant::now();
                let cur_tok = *history.last().unwrap();
                self.upload_cpu_embed_token(cur_tok)?;
                if let Some(graph) = &self.decode_graph {
                    self.eng.launch_graph(graph)?;
                } else {
                    self.enqueue_decode_step_with_argmax()?;
                }
                self.eng.sync()?;
                let next_tok = self.eng.download_i32(&self.dec.token_id, 1)?[0] as u32;
                latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
                generated.push(next_tok);
                history.push(next_tok);
                if stop_on_eos && eos.contains(&next_tok) {
                    break;
                }
                on_token(next_tok);
            }
        }
        let decode_seconds = t_dec.elapsed().as_secs_f64();
        strip_terminal_eos(&mut generated, stop_on_eos, &eos);
        Ok(GenerationResult {
            generated_ids: generated,
            prefill_seconds,
            decode_seconds,
            token_latencies_ms: latencies_ms,
            spec_proposed,
            spec_accepted,
        })
    }

    /// Gera `max_new_tokens` tokens (determinístico greedy) chamando `on_token` em streaming.
    pub fn generate_greedy<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        self.generate_speculative_greedy(prompt_ids, max_new_tokens, stop_on_eos, 0, on_token)
    }

    /// Gera `max_new_tokens` tokens com suporte a visão (Ministral Pixtral), progresso atômico de prefill, cancelamento instantâneo e parada antecipada (`on_token -> bool`).
    pub fn generate_controlled_with_progress<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        if prompt_ids.is_empty() {
            bail!("Prompt vazio");
        }
        if prompt_ids.len() >= self.kv.max_seq {
            bail!(
                "Prompt ({} tokens) excede ou iguala o limite de contexto max_seq={}",
                prompt_ids.len(),
                self.kv.max_seq
            );
        }
        if is_cancelled() {
            return Ok(GenerationResult {
                generated_ids: Vec::new(),
                prefill_seconds: 0.0,
                decode_seconds: 0.0,
                token_latencies_ms: Vec::new(),
                spec_proposed: 0,
                spec_accepted: 0,
            });
        }
        let has_visual = visual_embeds.is_some_and(|v| !v.is_empty());
        if sampling.is_greedy() && cancel.is_none() && prefill_progress.is_none() && !has_visual {
            // Fast path legado para benchmarks sem cancelamento, progresso ou visão
            return self.generate_speculative_greedy(prompt_ids, max_new_tokens, stop_on_eos, draft_k, |tid| {
                let _ = on_token(tid);
            });
        }

        let eos = self.cfg.eos_ids();
        let t_pre = Instant::now();
        let Some(first_greedy) = self.prefill_cancelable_with_progress_embeds(
            prompt_ids,
            visual_embeds,
            cancel,
            prefill_progress,
        )? else {
            return Ok(GenerationResult {
                generated_ids: Vec::new(),
                prefill_seconds: t_pre.elapsed().as_secs_f64(),
                decode_seconds: 0.0,
                token_latencies_ms: Vec::new(),
                spec_proposed: 0,
                spec_accepted: 0,
            });
        };
        let prefill_seconds = t_pre.elapsed().as_secs_f64();
        if is_cancelled() {
            return Ok(GenerationResult {
                generated_ids: Vec::new(),
                prefill_seconds,
                decode_seconds: 0.0,
                token_latencies_ms: Vec::new(),
                spec_proposed: 0,
                spec_accepted: 0,
            });
        }
        let mut rng = sampling::SplitMix64::new(sampling.seed);
        let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
        history.extend_from_slice(prompt_ids);

        let first_tok = if sampling.is_greedy() {
            first_greedy
        } else {
            let last_p_pos = (prompt_ids.len() - 1) as i32;
            let last_p_tok = *prompt_ids.last().unwrap();
            self.eng.upload_i32_async(&self.dec.token_id, &[last_p_tok as i32])?;
            self.eng.upload_i32_async(&self.dec.pos_dev, &[last_p_pos])?;
            self.eng.upload_i32_async(&self.dec.seq_len_dev, &[last_p_pos + 1])?;
            self.upload_cpu_embed_token(last_p_tok)?;
            self.enqueue_decode_step_with_argmax()?;
            self.eng.sync()?;
            let logits0 = self.eng.download_u16(&self.dec.logits, self.cfg.vocab_size)?;
            sampling::sample_from_bf16_logits(&logits0, &history, sampling, &mut rng)
        };

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut latencies_ms = Vec::with_capacity(max_new_tokens);
        generated.push(first_tok);
        history.push(first_tok);
        if (stop_on_eos && eos.contains(&first_tok)) || !on_token(first_tok) {
            strip_terminal_eos(&mut generated, stop_on_eos, &eos);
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
        let mut cur_tok = first_tok;
        while generated.len() < max_new_tokens && history.len() < self.kv.max_seq - 1 {
            if is_cancelled() {
                break;
            }
            let ts = Instant::now();
            if sampling.is_greedy() {
                self.upload_cpu_embed_token(cur_tok)?;
                if let Some(graph) = &self.decode_graph {
                    self.eng.launch_graph(graph)?;
                } else {
                    self.enqueue_decode_step_with_argmax()?;
                }
                self.eng.sync()?;
                cur_tok = self.eng.download_i32(&self.dec.token_id, 1)?[0] as u32;
            } else {
                let pos = (history.len() - 1) as i32;
                self.eng.upload_i32_async(&self.dec.token_id, &[cur_tok as i32])?;
                self.eng.upload_i32_async(&self.dec.pos_dev, &[pos])?;
                self.eng.upload_i32_async(&self.dec.seq_len_dev, &[pos + 1])?;
                self.upload_cpu_embed_token(cur_tok)?;
                if let Some(graph) = &self.decode_graph {
                    self.eng.launch_graph(graph)?;
                } else {
                    self.enqueue_decode_step_with_argmax()?;
                }
                self.eng.sync()?;
                let logits = self.eng.download_u16(&self.dec.logits, self.cfg.vocab_size)?;
                cur_tok = sampling::sample_from_bf16_logits(&logits, &history, sampling, &mut rng);
            }
            latencies_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
            generated.push(cur_tok);
            history.push(cur_tok);
            if (stop_on_eos && eos.contains(&cur_tok)) || !on_token(cur_tok) {
                break;
            }
        }
        let decode_seconds = t_dec.elapsed().as_secs_f64();
        strip_terminal_eos(&mut generated, stop_on_eos, &eos);
        Ok(GenerationResult {
            generated_ids: generated,
            prefill_seconds,
            decode_seconds,
            token_latencies_ms: latencies_ms,
            spec_proposed: 0,
            spec_accepted: 0,
        })
    }

    /// Gera `max_new_tokens` tokens com suporte a cancelamento instantâneo e parada antecipada (`on_token -> bool`).
    pub fn generate_controlled<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_controlled_with_progress(
            prompt_ids,
            None,
            max_new_tokens,
            stop_on_eos,
            draft_k,
            sampling,
            cancel,
            None,
            on_token,
        )
    }

    /// Gera `max_new_tokens` tokens com amostragem completa (temperature, top_p, top_k, min_p, penalties).
    /// Quando `sampling.is_greedy()`, usa o caminho CUDA Graph + n-gram especulativo com zero overhead!
    pub fn generate_with_sampling<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        sampling: &SamplingParams,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        self.generate_controlled(prompt_ids, max_new_tokens, stop_on_eos, draft_k, sampling, None, |tid| {
            on_token(tid);
            true
        })
    }
}

#[derive(Debug, Default)]
pub struct PrefillProgress {
    pub done: std::sync::atomic::AtomicUsize,
    pub total: std::sync::atomic::AtomicUsize,
    pub cached: std::sync::atomic::AtomicUsize,
}

pub struct GenerationResult {
    pub generated_ids: Vec<u32>,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub token_latencies_ms: Vec<f64>,
    pub spec_proposed: usize,
    pub spec_accepted: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ModelMetrics {
    pub moe_hits: u64,
    pub moe_misses: u64,
    pub prefix_hits: u64,
    pub prefix_tokens_saved: u64,
    pub vram_free_bytes: usize,
    pub vram_total_bytes: usize,
}

/// Motor unificado que despacha automaticamente entre `Qwen3`, `Qwen4-35B-A3B` (`qwen4_moe`),
/// `Ministral 3` (`mistral3`), `Mistral 5` (`mistral_large5`), `Kimi K2.5/K2.6` (`kimi_k25`) e `DeepSeek V4.1` (`deepseek_v41`).
pub enum AnyTensxModel {
    Qwen3(Qwen3TensxModel),
    Qwen4(qwen4::Qwen4TensxModel),
    Mistral5(mistral5::Mistral5TensxModel),
    Kimi(kimi::KimiTensxModel),
    Deepseek(deepseek::DeepseekTensxModel),
}

impl AnyTensxModel {
    pub fn load<P: AsRef<Path>>(
        bundle_path: P,
        max_seq: usize,
        verify_sha256: bool,
        use_cuda_graph: bool,
        expert_cache_slots: usize,
        prewarm: bool,
    ) -> Result<Self> {
        let architecture = require_supported_model_type(&bundle_path)?;
        match architecture.executor {
            tensx_architectures::Executor::Mistral3Text => {
                Ok(Self::Qwen3(Qwen3TensxModel::load_ministral(
                    bundle_path,
                    max_seq,
                    verify_sha256,
                    use_cuda_graph,
                )?))
            }
            tensx_architectures::Executor::Mistral5 => Ok(Self::Mistral5(
                mistral5::Mistral5TensxModel::load(
                    bundle_path,
                    max_seq,
                    expert_cache_slots,
                    verify_sha256,
                )?,
            )),
            tensx_architectures::Executor::Qwen4Moe => {
                let model = qwen4::Qwen4TensxModel::load(
                    bundle_path,
                    max_seq,
                    expert_cache_slots,
                    verify_sha256,
                )?;
                if prewarm {
                    let _ = model.prewarm_ram()?;
                }
                Ok(Self::Qwen4(model))
            }
            tensx_architectures::Executor::Qwen3 => Ok(Self::Qwen3(Qwen3TensxModel::load(
                bundle_path,
                max_seq,
                verify_sha256,
                use_cuda_graph,
            )?)),
            tensx_architectures::Executor::KimiK25 => Ok(Self::Kimi(kimi::KimiTensxModel::load(
                bundle_path,
                max_seq,
                expert_cache_slots,
                verify_sha256,
            )?)),
            tensx_architectures::Executor::DeepseekV41 => Ok(Self::Deepseek(
                deepseek::DeepseekTensxModel::load(
                    bundle_path,
                    max_seq,
                    expert_cache_slots,
                    verify_sha256,
                )?,
            )),
        }
    }

    pub fn family(&self) -> &'static str {
        match self {
            Self::Qwen3(m) if m.cfg.is_mistral => "mistral3",
            Self::Qwen3(_) => "qwen3",
            Self::Qwen4(_) => "qwen4_moe",
            Self::Mistral5(_) => "mistral_large5",
            Self::Kimi(_) => "kimi_k25",
            Self::Deepseek(_) => "deepseek_v41",
        }
    }

    pub fn gpu_name(&self) -> &str {
        match self {
            Self::Qwen3(m) => &m.eng.device_name,
            Self::Qwen4(m) => &m.eng.device_name,
            Self::Mistral5(m) => &m.eng.device_name,
            Self::Kimi(m) => &m.eng.device_name,
            Self::Deepseek(m) => &m.eng.device_name,
        }
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Qwen3(m) => m.weight_vram_bytes,
            Self::Qwen4(m) => m.dense_vram_bytes,
            Self::Mistral5(m) => m.weight_vram_bytes,
            Self::Kimi(m) => m.weight_vram_bytes,
            Self::Deepseek(m) => m.weight_vram_bytes,
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Qwen3(m) => &m.tokenizer,
            Self::Qwen4(m) => &m.tokenizer,
            Self::Mistral5(m) => &m.tokenizer,
            Self::Kimi(m) => &m.tokenizer,
            Self::Deepseek(m) => &m.tokenizer,
        }
    }

    pub fn bind_current_thread(&self) -> Result<()> {
        match self {
            Self::Qwen3(m) => m.eng.bind_current_thread(),
            Self::Qwen4(m) => m.eng.bind_current_thread(),
            Self::Mistral5(m) => m.eng.bind_current_thread(),
            Self::Kimi(m) => m.eng.bind_current_thread(),
            Self::Deepseek(m) => m.eng.bind_current_thread(),
        }
    }

    pub fn max_seq(&self) -> usize {
        match self {
            Self::Qwen3(m) => m.kv.max_seq,
            Self::Qwen4(m) => m.max_seq(),
            Self::Mistral5(m) => m.max_seq(),
            Self::Kimi(m) => m.max_seq(),
            Self::Deepseek(m) => m.max_seq(),
        }
    }

    pub fn metrics_snapshot(&self) -> ModelMetrics {
        match self {
            Self::Qwen3(m) => {
                let _ = m.eng.bind_current_thread();
                let (free, total) = m.eng.mem_info().unwrap_or((0, 0));
                ModelMetrics {
                    vram_free_bytes: free,
                    vram_total_bytes: total,
                    ..Default::default()
                }
            }
            Self::Qwen4(m) => {
                let _ = m.eng.bind_current_thread();
                let (free, total) = m.eng.mem_info().unwrap_or((0, 0));
                let (moe_hits, moe_misses, _, _, _, _) = m.expert_cache_stats();
                let (prefix_hits, prefix_tokens_saved) = m.prefix_cache_stats();
                ModelMetrics {
                    moe_hits,
                    moe_misses,
                    prefix_hits,
                    prefix_tokens_saved,
                    vram_free_bytes: free,
                    vram_total_bytes: total,
                }
            }
            Self::Mistral5(m) => {
                let _ = m.eng.bind_current_thread();
                let (free, total) = m.eng.mem_info().unwrap_or((0, 0));
                let (moe_hits, moe_misses) = m.expert_cache_stats();
                ModelMetrics {
                    moe_hits,
                    moe_misses,
                    vram_free_bytes: free,
                    vram_total_bytes: total,
                    ..Default::default()
                }
            }
            Self::Kimi(m) => {
                let _ = m.eng.bind_current_thread();
                let (free, total) = m.eng.mem_info().unwrap_or((0, 0));
                let (moe_hits, moe_misses) = m.expert_cache_stats();
                ModelMetrics {
                    moe_hits,
                    moe_misses,
                    vram_free_bytes: free,
                    vram_total_bytes: total,
                    ..Default::default()
                }
            }
            Self::Deepseek(m) => {
                let _ = m.eng.bind_current_thread();
                let (free, total) = m.eng.mem_info().unwrap_or((0, 0));
                let (moe_hits, moe_misses) = m.expert_cache_stats();
                ModelMetrics {
                    moe_hits,
                    moe_misses,
                    vram_free_bytes: free,
                    vram_total_bytes: total,
                    ..Default::default()
                }
            }
        }
    }

    pub fn has_vision(&self) -> bool {
        match self {
            Self::Qwen3(m) => m.has_vision(),
            Self::Qwen4(m) => m.has_vision(),
            Self::Mistral5(m) => m.has_vision(),
            Self::Kimi(m) => m.has_vision(),
            Self::Deepseek(m) => m.has_vision(),
        }
    }

    /// Retorna `(start_id, pad_id, end_id)` usados para delimitar embeddings visuais no prompt.
    pub fn vision_token_layout(&self) -> Option<(Option<u32>, u32, Option<u32>)> {
        match self {
            Self::Qwen3(m) if m.cfg.is_mistral && m.has_vision() => Some((
                None,
                m.image_token_id().unwrap_or(ministral_vision::IMAGE_TOKEN_ID),
                None,
            )),
            Self::Qwen3(_) => None,
            Self::Qwen4(_) => Some((
                Some(qwen4_vision::VISION_START_TOKEN_ID),
                qwen4_vision::IMAGE_PAD_TOKEN_ID,
                Some(qwen4_vision::VISION_END_TOKEN_ID),
            )),
            Self::Mistral5(m) if m.has_vision() => Some((None, m.image_token_id(), None)),
            Self::Mistral5(_) => None,
            Self::Kimi(m) => Some((None, m.media_placeholder_token_id(), None)),
            Self::Deepseek(m) => Some((None, m.image_token_id(), None)),
        }
    }

    /// Expande os tokens delimitadores/placeholders para uma imagem `(gh, gw)` conforme a família.
    pub fn expand_image_placeholder_ids(&self, count: usize, gh: usize, gw: usize) -> Vec<u32> {
        match self {
            Self::Qwen3(m) if m.cfg.is_mistral => ministral_vision::expand_image_tokens(
                m.image_token_id().unwrap_or(ministral_vision::IMAGE_TOKEN_ID),
                gh,
                gw,
            ),
            Self::Mistral5(m) => mistral5_vision::expand_image_tokens(m.image_token_id(), gh, gw),
            _ => {
                let (start_id, pad_id, end_id) = self.vision_token_layout().unwrap_or((
                    Some(qwen4_vision::VISION_START_TOKEN_ID),
                    qwen4_vision::IMAGE_PAD_TOKEN_ID,
                    Some(qwen4_vision::VISION_END_TOKEN_ID),
                ));
                let mut out = Vec::with_capacity(count + 2);
                if let Some(sid) = start_id {
                    out.push(sid);
                }
                out.extend(std::iter::repeat(pad_id).take(count));
                if let Some(eid) = end_id {
                    out.push(eid);
                }
                out
            }
        }
    }

    /// Instrução de raciocínio publicada no template do checkpoint Ministral.
    pub fn mistral_reasoning_system(&self) -> Option<&str> {
        match self {
            Self::Qwen3(m) => m.mistral_reasoning_system.as_deref(),
            Self::Qwen4(_) | Self::Mistral5(_) | Self::Kimi(_) | Self::Deepseek(_) => None,
        }
    }

    pub fn mistral_default_system(&self) -> Option<&ministral::DefaultSystemTemplate> {
        match self {
            Self::Qwen3(m) => m.mistral_default_system.as_ref(),
            Self::Qwen4(_) | Self::Mistral5(_) | Self::Kimi(_) | Self::Deepseek(_) => None,
        }
    }

    pub fn encode_image_bytes_with_grid(&self, img_bytes: &[u8]) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        match self {
            Self::Qwen3(m) => m.encode_image_bytes_with_grid(img_bytes),
            Self::Qwen4(m) => m.encode_image_bytes_with_grid(img_bytes),
            Self::Mistral5(m) => m.encode_image_bytes_with_grid(img_bytes),
            Self::Kimi(m) => m.encode_image_bytes_with_grid(img_bytes),
            Self::Deepseek(m) => m.encode_image_bytes_with_grid(img_bytes),
        }
    }

    pub fn encode_image_bytes(&self, img_bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
        match self {
            Self::Qwen3(m) => m.encode_image_bytes(img_bytes),
            Self::Qwen4(m) => m.encode_image_bytes(img_bytes),
            Self::Mistral5(m) => Ok(m.encode_image_bytes_with_grid(img_bytes)?.0),
            Self::Kimi(m) => m.encode_image_bytes(img_bytes),
            Self::Deepseek(m) => m.encode_image_bytes(img_bytes),
        }
    }

    pub fn generate_controlled_with_progress<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        image_grids: &[(usize, usize)],
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        prefill_progress: Option<&PrefillProgress>,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        match self {
            Self::Qwen3(m) => m.generate_controlled_with_progress(
                prompt_ids,
                visual_embeds,
                max_new_tokens,
                stop_on_eos,
                draft_k,
                sampling,
                cancel,
                prefill_progress,
                on_token,
            ),
            Self::Qwen4(m) => m.generate_mtp_controlled_with_progress(
                prompt_ids,
                visual_embeds,
                image_grids,
                max_new_tokens,
                stop_on_eos,
                draft_k,
                sampling,
                cancel,
                prefill_progress,
                on_token,
            ),
            Self::Mistral5(m) => m.generate_controlled_with_progress(
                prompt_ids,
                visual_embeds,
                max_new_tokens,
                stop_on_eos,
                sampling,
                cancel,
                prefill_progress,
                on_token,
            ),
            Self::Kimi(m) => m.generate_controlled_with_progress(
                prompt_ids,
                visual_embeds,
                image_grids,
                max_new_tokens,
                stop_on_eos,
                sampling,
                cancel,
                prefill_progress,
                on_token,
            ),
            Self::Deepseek(m) => m.generate_controlled_with_progress(
                prompt_ids,
                visual_embeds,
                image_grids,
                max_new_tokens,
                stop_on_eos,
                sampling,
                cancel,
                prefill_progress,
                on_token,
            ),
        }
    }

    pub fn generate_controlled<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        image_grids: &[(usize, usize)],
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        sampling: &SamplingParams,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_controlled_with_progress(
            prompt_ids,
            visual_embeds,
            image_grids,
            max_new_tokens,
            stop_on_eos,
            draft_k,
            sampling,
            cancel,
            None,
            on_token,
        )
    }

    pub fn generate_speculative_greedy<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        self.generate_with_sampling(
            prompt_ids,
            None,
            max_new_tokens,
            stop_on_eos,
            draft_k,
            &SamplingParams::greedy(),
            on_token,
        )
    }

    pub fn generate_with_sampling<F>(
        &self,
        prompt_ids: &[u32],
        visual_embeds: Option<&[Vec<u16>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
        draft_k: usize,
        sampling: &SamplingParams,
        mut on_token: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32),
    {
        match self {
            Self::Qwen3(m) => {
                m.generate_with_sampling(prompt_ids, max_new_tokens, stop_on_eos, draft_k, sampling, on_token)
            }
            Self::Qwen4(m) => m.generate_mtp_sampled(
                prompt_ids,
                visual_embeds,
                max_new_tokens,
                stop_on_eos,
                draft_k,
                sampling,
                on_token,
            ),
            Self::Mistral5(m) => m.generate_controlled_with_progress(
                prompt_ids,
                visual_embeds,
                max_new_tokens,
                stop_on_eos,
                sampling,
                None,
                None,
                |tid| {
                    on_token(tid);
                    true
                },
            ),
            Self::Kimi(m) => m.generate_with_sampling(
                prompt_ids,
                visual_embeds,
                max_new_tokens,
                stop_on_eos,
                sampling,
                on_token,
            ),
            Self::Deepseek(m) => m.generate_with_sampling(
                prompt_ids,
                visual_embeds,
                max_new_tokens,
                stop_on_eos,
                sampling,
                on_token,
            ),
        }
    }
}

#[cfg(test)]
mod tie_diagnostics {
    use super::*;

    // Diagnóstico opt-in. Requer GPU e uma captura gerada por validate_ministral_parity.py.
    #[test]
    #[ignore = "Requer GPU, pacote Ministral e TENSX_TIE_CAPTURE/TENSX_TIE_BUNDLE"]
    fn ministral_bf16_tie_logits() -> Result<()> {
        let capture: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::env::var("TENSX_TIE_CAPTURE")?,
        )?)?;
        let case = capture["cases"].as_array().unwrap().iter()
            .find(|c| c["name"] == "request-003").unwrap();
        let input: Vec<u32> = serde_json::from_value(case["input_ids"].clone())?;
        let expected: Vec<u32> = serde_json::from_value(case["generated"]["graph"].clone())?;
        let bundle = std::env::var("TENSX_TIE_BUNDLE")?;
        for graph in [false, true] {
            let model = Qwen3TensxModel::load_ministral(Path::new(&bundle), 4096, false, graph)?;
            let mut token = model.prefill(&input)?;
            assert_eq!(token, expected[0]);
            for step in 1..=12 {
                model.upload_cpu_embed_token(token)?;
                if let Some(ref g) = model.decode_graph {
                    model.eng.launch_graph(g)?;
                } else {
                    model.enqueue_decode_step_with_argmax()?;
                }
                model.eng.sync()?;
                token = model.eng.download_i32(&model.dec.token_id, 1)?[0] as u32;
                assert_eq!(token, expected[step], "trajetória no passo {step}");
            }
            let logits = model.eng.download_u16(&model.dec.logits, model.cfg.vocab_size)?;
            let score = |id: usize| f32::from_bits((logits[id] as u32) << 16);
            let mut top: Vec<usize> = (0..logits.len()).collect();
            top.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
            let report = serde_json::json!({
                "graph": graph, "step": 12, "selected_id": token,
                "candidates": [{"id": 2860, "logit": score(2860)}, {"id": 2379, "logit": score(2379)}],
                "top5": top.iter().take(5).map(|&id| serde_json::json!({"id": id, "logit": score(id)})).collect::<Vec<_>>()
            });
            println!("TENSX_TIE_REPORT={report}");
        }
        Ok(())
    }
}

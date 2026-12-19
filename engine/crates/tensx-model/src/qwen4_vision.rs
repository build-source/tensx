//! Codificador visual nativo do `Qwen4-35B-A3B` (ViT 27 blocos, D=1152, 16 heads × 72, PatchMerger -> 2048).
//!
//! Projetado com **carregamento sob demanda (lazy-load)** e **streaming por bloco (~65 MiB de pico de VRAM)**:
//! - Em uso somente-texto: **0 bytes de VRAM e 0 bytes de RAM**.
//! - Quando chega uma imagem: carrega `model.visual.*` uma única vez em paralelo para a RAM (~893 MB)
//!   e transmite cada um dos 27 blocos ViT sob demanda via PCIe 4.0 (~38 ms total) sem roubar nenhum
//!   slot do cache LRU de especialistas MoE na RTX 4070!

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use image::imageops::FilterType;
use rayon::prelude::*;
use std::ffi::c_void;
use std::time::Instant;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf};
use tensx_format::TensxBundle;

pub const VISION_START_TOKEN_ID: u32 = 248053;
pub const VISION_END_TOKEN_ID: u32 = 248054;
pub const IMAGE_PAD_TOKEN_ID: u32 = 248056;

const VIT_DEPTH: usize = 27;
const VIT_HIDDEN: usize = 1152;
const VIT_HEADS: usize = 16;
const VIT_HEAD_DIM: usize = 72;
const VIT_INTER: usize = 4304;
const VIT_OUT_HIDDEN: usize = 2048;
const VIT_POS_GRID: usize = 48;
const VIT_PATCH: usize = 16;
const VIT_MERGE: usize = 2;
const VIT_EPS: f32 = 1e-6;
const VIT_MIN_PIXELS: usize = 65_536;     // 256×256 -> 64 tokens visuais
const VIT_MAX_PIXELS: usize = 1_003_520;  // ~1024×980 -> até ~980 tokens visuais (cabe folgado em max_seq=4096)

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

/// Redimensionamento oficial `smart_resize` do `Qwen2VLImageProcessorFast` (múltiplo de 32).
pub fn smart_resize(h: usize, w: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    if h == 0 || w == 0 {
        bail!("Dimensões de imagem inválidas: {}x{}", w, h);
    }
    let ratio = (h.max(w) as f64) / (h.min(w) as f64);
    if ratio > 200.0 {
        bail!("Proporção de imagem extrema ({:.1}:1 > 200:1)", ratio);
    }
    let factor = (VIT_PATCH * VIT_MERGE) as f64; // 32.0
    let mut h_bar = ((h as f64 / factor).round() as usize).max(1) * 32;
    let mut w_bar = ((w as f64 / factor).round() as usize).max(1) * 32;
    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) as f64 / max_pixels as f64).sqrt();
        h_bar = ((h as f64 / beta / factor).floor() as usize).max(1) * 32;
        w_bar = ((w as f64 / beta / factor).floor() as usize).max(1) * 32;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w) as f64).sqrt();
        h_bar = ((h as f64 * beta / factor).ceil() as usize).max(1) * 32;
        w_bar = ((w as f64 * beta / factor).ceil() as usize).max(1) * 32;
    }
    Ok((h_bar, w_bar))
}

/// Decodifica URL `data:image/...;base64,...`, base64 puro ou caminho `file://` local em bytes de imagem.
pub fn decode_image_source(src: &str) -> Result<Vec<u8>> {
    let trimmed = src.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(",")
            .ok_or_else(|| anyhow!("Data URL de imagem inválida (sem vírgula base64)"))?;
        let clean: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(clean)
            .context("Falha ao decodificar base64 da imagem");
    }
    if let Some(path) = trimmed.strip_prefix("file://") {
        return std::fs::read(path).with_context(|| format!("Erro ao ler imagem local '{}'", path));
    }
    if std::path::Path::new(trimmed).exists() {
        return std::fs::read(trimmed).with_context(|| format!("Erro ao ler imagem '{}'", trimmed));
    }
    // Assume base64 bruto (formato Ollama `images: ["..."]`)
    let clean: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(clean)
        .context("Falha ao decodificar imagem base64")
}

/// Pré-processa imagem RGB para `pixel_values [N, 1536]` BF16 na ordem de blocos 2×2 de merge,
/// retornando `(pixel_values_bf16, grid_h, grid_w)`.
pub fn preprocess_image_bytes(img_bytes: &[u8]) -> Result<(Vec<u16>, usize, usize)> {
    let dyn_img = image::load_from_memory(img_bytes).context("Formato de imagem não suportado (use PNG/JPEG/WebP)")?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (h_bar, w_bar) = smart_resize(h, w, VIT_MIN_PIXELS, VIT_MAX_PIXELS)?;
    let resized = if h_bar == h && w_bar == w {
        rgb
    } else {
        image::imageops::resize(&rgb, w_bar as u32, h_bar as u32, FilterType::CatmullRom)
    };

    let grid_h = h_bar / VIT_PATCH;
    let grid_w = w_bar / VIT_PATCH;
    let n_patches = grid_h * grid_w;
    let mut pixels = Vec::with_capacity(n_patches * 1536);

    // Ordem exata (grid_t=1, bh, bw, mh=2, mw=2, C=3, tp=2, ph=16, pw=16)
    let raw = resized.as_raw();
    for bh in 0..(grid_h / 2) {
        for bw in 0..(grid_w / 2) {
            for mh in 0..2 {
                for mw in 0..2 {
                    let r = bh * 2 + mh;
                    let c = bw * 2 + mw;
                    for ch in 0..3 {
                        for _tp in 0..2 {
                            for ph in 0..16 {
                                let py = r * 16 + ph;
                                let row_off = py * w_bar * 3;
                                for pw in 0..16 {
                                    let px = c * 16 + pw;
                                    let p = raw[row_off + px * 3 + ch] as f32;
                                    let norm = p * (2.0 / 255.0) - 1.0;
                                    pixels.push(f32_to_bf16(norm));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((pixels, grid_h, grid_w))
}

fn build_axial_2d_rope(grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
    let n = grid_h * grid_w;
    let mut inv_freq = [0f32; 18];
    for k in 0..18 {
        inv_freq[k] = 1.0f32 / 10_000.0f32.powf((2 * k) as f32 / 36.0);
    }
    let mut cos_tbl = Vec::with_capacity(n * VIT_HEAD_DIM);
    let mut sin_tbl = Vec::with_capacity(n * VIT_HEAD_DIM);
    for bh in 0..(grid_h / 2) {
        for bw in 0..(grid_w / 2) {
            for mh in 0..2 {
                for mw in 0..2 {
                    let r = (bh * 2 + mh) as f32;
                    let c = (bw * 2 + mw) as f32;
                    let mut freq36 = [0f32; 36];
                    for k in 0..18 {
                        freq36[k] = r * inv_freq[k];
                        freq36[18 + k] = c * inv_freq[k];
                    }
                    for _rep in 0..2 {
                        for &ang in &freq36 {
                            cos_tbl.push(ang.cos());
                            sin_tbl.push(ang.sin());
                        }
                    }
                }
            }
        }
    }
    (cos_tbl, sin_tbl)
}

struct VitBlockRam {
    norm1_w: Vec<u8>,
    norm1_b: Vec<u8>,
    qkv_w: Vec<u8>,
    qkv_b: Vec<u8>,
    proj_w: Vec<u8>,
    proj_b: Vec<u8>,
    norm2_w: Vec<u8>,
    norm2_b: Vec<u8>,
    fc1_w: Vec<u8>,
    fc1_b: Vec<u8>,
    fc2_w: Vec<u8>,
    fc2_b: Vec<u8>,
}

/// Pesos do Vision Encoder mantidos em RAM (lazy-loaded na 1ª imagem; 0 VRAM quando ocioso!).
pub struct Qwen4VisionWeightsRam {
    patch_w: Vec<u8>,
    patch_b: Vec<u8>,
    pos_embed_u16: Vec<u16>, // [2304 * 1152]
    blocks: Vec<VitBlockRam>,
    merger_norm_w: Vec<u8>,
    merger_norm_b: Vec<u8>,
    merger_fc1_w: Vec<u8>,
    merger_fc1_b: Vec<u8>,
    merger_fc2_w: Vec<u8>,
    merger_fc2_b: Vec<u8>,
}

impl Qwen4VisionWeightsRam {
    pub fn load(bundle: &TensxBundle) -> Result<Self> {
        let t0 = Instant::now();
        if bundle.segment("model.visual.patch_embed.proj.weight").is_none() {
            bail!("Este pacote .tensx não contém pesos visuais (model.visual.*)");
        }
        let read_b = |name: &str| -> Result<Vec<u8>> { Ok(bundle.read_raw_bytes(name, false)?.bytes) };

        let patch_w = read_b("model.visual.patch_embed.proj.weight")?;
        let patch_b = read_b("model.visual.patch_embed.proj.bias")?;
        let pos_raw = read_b("model.visual.pos_embed.weight")?;
        let pos_embed_u16: Vec<u16> = pos_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        let blocks: Vec<VitBlockRam> = (0..VIT_DEPTH)
            .into_par_iter()
            .map(|i| -> Result<VitBlockRam> {
                let p = format!("model.visual.blocks.{}", i);
                Ok(VitBlockRam {
                    norm1_w: bundle.read_raw_bytes(&format!("{}.norm1.weight", p), false)?.bytes,
                    norm1_b: bundle.read_raw_bytes(&format!("{}.norm1.bias", p), false)?.bytes,
                    qkv_w: bundle.read_raw_bytes(&format!("{}.attn.qkv.weight", p), false)?.bytes,
                    qkv_b: bundle.read_raw_bytes(&format!("{}.attn.qkv.bias", p), false)?.bytes,
                    proj_w: bundle.read_raw_bytes(&format!("{}.attn.proj.weight", p), false)?.bytes,
                    proj_b: bundle.read_raw_bytes(&format!("{}.attn.proj.bias", p), false)?.bytes,
                    norm2_w: bundle.read_raw_bytes(&format!("{}.norm2.weight", p), false)?.bytes,
                    norm2_b: bundle.read_raw_bytes(&format!("{}.norm2.bias", p), false)?.bytes,
                    fc1_w: bundle.read_raw_bytes(&format!("{}.mlp.linear_fc1.weight", p), false)?.bytes,
                    fc1_b: bundle.read_raw_bytes(&format!("{}.mlp.linear_fc1.bias", p), false)?.bytes,
                    fc2_w: bundle.read_raw_bytes(&format!("{}.mlp.linear_fc2.weight", p), false)?.bytes,
                    fc2_b: bundle.read_raw_bytes(&format!("{}.mlp.linear_fc2.bias", p), false)?.bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let merger_norm_w = read_b("model.visual.merger.norm.weight")?;
        let merger_norm_b = read_b("model.visual.merger.norm.bias")?;
        let merger_fc1_w = read_b("model.visual.merger.linear_fc1.weight")?;
        let merger_fc1_b = read_b("model.visual.merger.linear_fc1.bias")?;
        let merger_fc2_w = read_b("model.visual.merger.linear_fc2.weight")?;
        let merger_fc2_b = read_b("model.visual.merger.linear_fc2.bias")?;

        eprintln!(
            "[tensx-vision] Pesos ViT carregados sob demanda na RAM (27 blocos, {:.2}s, 0 VRAM permanente)",
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            patch_w,
            patch_b,
            pos_embed_u16,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
        })
    }

    fn interpolate_pos_embed(&self, grid_h: usize, grid_w: usize) -> Vec<u16> {
        let n = grid_h * grid_w;
        let mut out = Vec::with_capacity(n * VIT_HIDDEN);
        let max_g = (VIT_POS_GRID - 1) as f32;
        let denom_h = (grid_h.saturating_sub(1)).max(1) as f32;
        let denom_w = (grid_w.saturating_sub(1)).max(1) as f32;

        for bh in 0..(grid_h / 2) {
            for bw in 0..(grid_w / 2) {
                for mh in 0..2 {
                    for mw in 0..2 {
                        let r = bh * 2 + mh;
                        let c = bw * 2 + mw;
                        let hy = (r as f32) * max_g / denom_h;
                        let wx = (c as f32) * max_g / denom_w;
                        let hf = (hy.floor() as usize).min(VIT_POS_GRID - 1);
                        let hc = (hf + 1).min(VIT_POS_GRID - 1);
                        let dh = hy - hf as f32;
                        let wf = (wx.floor() as usize).min(VIT_POS_GRID - 1);
                        let wc = (wf + 1).min(VIT_POS_GRID - 1);
                        let dw = wx - wf as f32;

                        let w00 = (1.0 - dh) * (1.0 - dw);
                        let w01 = (1.0 - dh) * dw;
                        let w10 = dh * (1.0 - dw);
                        let w11 = dh * dw;

                        let p00 = (hf * VIT_POS_GRID + wf) * VIT_HIDDEN;
                        let p01 = (hf * VIT_POS_GRID + wc) * VIT_HIDDEN;
                        let p10 = (hc * VIT_POS_GRID + wf) * VIT_HIDDEN;
                        let p11 = (hc * VIT_POS_GRID + wc) * VIT_HIDDEN;
                        for d in 0..VIT_HIDDEN {
                            let v = w00 * bf16_to_f32(self.pos_embed_u16[p00 + d])
                                + w01 * bf16_to_f32(self.pos_embed_u16[p01 + d])
                                + w10 * bf16_to_f32(self.pos_embed_u16[p10 + d])
                                + w11 * bf16_to_f32(self.pos_embed_u16[p11 + d]);
                            out.push(f32_to_bf16(v));
                        }
                    }
                }
            }
        }
        out
    }

    fn launch_ln(eng: &CudaEngine, x: CuDevicePtr, w: CuDevicePtr, b: CuDevicePtr, out: CuDevicePtr, rows: usize, dim: usize) -> Result<()> {
        let mut xp = x;
        let mut wp = w;
        let mut bp = b;
        let mut op = out;
        let mut d_i = dim as i32;
        let mut eps = VIT_EPS;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_vit_layernorm, rows as u32, 256, &mut params) }
    }

    fn launch_add_bias(eng: &CudaEngine, x: CuDevicePtr, b: CuDevicePtr, rows: usize, cols: usize) -> Result<()> {
        let mut xp = x;
        let mut bp = b;
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut params: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_vit_add_bias, ((rows * cols + 255) / 256) as u32, 256, &mut params) }
    }

    fn launch_gelu(eng: &CudaEngine, x: CuDevicePtr, n: usize, exact_erf: bool) -> Result<()> {
        let mut xp = x;
        let mut n_i = n as i32;
        let mut ex = if exact_erf { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut ex as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_vit_gelu, ((n + 255) / 256) as u32, 256, &mut params) }
    }

    fn launch_res_add(eng: &CudaEngine, a: CuDevicePtr, b: CuDevicePtr, n: usize) -> Result<()> {
        let mut ap = a;
        let mut bp = b;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_residual_add, ((n + 255) / 256) as u32, 256, &mut params) }
    }

    /// Codifica uma imagem (bytes PNG/JPEG/WebP) em embeddings BF16 `[num_merged, 2048]`
    /// usando streaming por bloco (~65 MiB de pico de VRAM, liberados imediatamente ao sair).
    pub fn encode_image(&self, eng: &CudaEngine, img_bytes: &[u8]) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let t0 = Instant::now();
        let (pixels, grid_h, grid_w) = preprocess_image_bytes(img_bytes)?;
        let n = grid_h * grid_w;
        let n_merged = n / 4;

        let (cos_tbl, sin_tbl) = build_axial_2d_rope(grid_h, grid_w);
        let pos_emb = self.interpolate_pos_embed(grid_h, grid_w);

        // Buffers de ativação (para 512x512 -> N=1024 -> ~20 MiB total!)
        let d_pix: DeviceBuf = eng.upload_u16(&pixels)?;
        let d_hidden: DeviceBuf = eng.alloc(n * VIT_HIDDEN * 2)?;
        let d_norm: DeviceBuf = eng.alloc(n * VIT_HIDDEN * 2)?;
        let d_qkv: DeviceBuf = eng.alloc(n * 3 * VIT_HIDDEN * 2)?;
        let d_q: DeviceBuf = eng.alloc(n * VIT_HIDDEN * 2)?;
        let d_k: DeviceBuf = eng.alloc(n * VIT_HIDDEN * 2)?;
        let d_v: DeviceBuf = eng.alloc(n * VIT_HIDDEN * 2)?;
        let d_attn: DeviceBuf = eng.alloc(n * VIT_HIDDEN * 2)?;
        let d_mlp: DeviceBuf = eng.alloc(n * VIT_INTER * 2)?;
        let d_cos: DeviceBuf = eng.upload_f32(&cos_tbl)?;
        let d_sin: DeviceBuf = eng.upload_f32(&sin_tbl)?;

        // 1. PatchEmbed + pos_embed
        {
            let d_pw = eng.upload_bytes(&self.patch_w)?;
            let d_pb = eng.upload_bytes(&self.patch_b)?;
            eng.bf16_gemm_nt(d_pix.ptr, d_pw.ptr, d_hidden.ptr, n as i32, VIT_HIDDEN as i32, 1536)?;
            Self::launch_add_bias(eng, d_hidden.ptr, d_pb.ptr, n, VIT_HIDDEN)?;
            let d_pos = eng.upload_u16(&pos_emb)?;
            Self::launch_res_add(eng, d_hidden.ptr, d_pos.ptr, n * VIT_HIDDEN)?;
            eng.sync()?;
        }
        drop(d_pix);

        // 2. 27 Blocos ViT em streaming (1 bloco ~30 MiB por vez na VRAM!)
        let scale = 1.0f32 / (VIT_HEAD_DIM as f32).sqrt();
        for blk in &self.blocks {
            let d_n1w = eng.upload_bytes(&blk.norm1_w)?;
            let d_n1b = eng.upload_bytes(&blk.norm1_b)?;
            let d_qkvw = eng.upload_bytes(&blk.qkv_w)?;
            let d_qkvb = eng.upload_bytes(&blk.qkv_b)?;
            let d_pw = eng.upload_bytes(&blk.proj_w)?;
            let d_pb = eng.upload_bytes(&blk.proj_b)?;

            Self::launch_ln(eng, d_hidden.ptr, d_n1w.ptr, d_n1b.ptr, d_norm.ptr, n, VIT_HIDDEN)?;
            eng.bf16_gemm_nt(d_norm.ptr, d_qkvw.ptr, d_qkv.ptr, n as i32, (3 * VIT_HIDDEN) as i32, VIT_HIDDEN as i32)?;
            Self::launch_add_bias(eng, d_qkv.ptr, d_qkvb.ptr, n, 3 * VIT_HIDDEN)?;

            {
                let mut qkvp = d_qkv.ptr;
                let mut cp = d_cos.ptr;
                let mut sp = d_sin.ptr;
                let mut qp = d_q.ptr;
                let mut kp = d_k.ptr;
                let mut vp = d_v.ptr;
                let mut nh = VIT_HEADS as i32;
                let mut hd = VIT_HEAD_DIM as i32;
                let mut params: [*mut c_void; 8] = [
                    &mut qkvp as *mut _ as *mut c_void,
                    &mut cp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                ];
                unsafe { eng.launch(eng.k_vit_qkv_split_rope, (n * VIT_HEADS) as u32, 128, &mut params)? };
            }
            {
                let mut qp = d_q.ptr;
                let mut kp = d_k.ptr;
                let mut vp = d_v.ptr;
                let mut op = d_attn.ptr;
                let mut sl = n as i32;
                let mut nh = VIT_HEADS as i32;
                let mut hd = VIT_HEAD_DIM as i32;
                let mut sc = scale;
                let mut params: [*mut c_void; 8] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut sl as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                unsafe { eng.launch(eng.k_vit_mha_bidir, (n * VIT_HEADS) as u32, 128, &mut params)? };
            }
            eng.bf16_gemm_nt(d_attn.ptr, d_pw.ptr, d_norm.ptr, n as i32, VIT_HIDDEN as i32, VIT_HIDDEN as i32)?;
            Self::launch_add_bias(eng, d_norm.ptr, d_pb.ptr, n, VIT_HIDDEN)?;
            Self::launch_res_add(eng, d_hidden.ptr, d_norm.ptr, n * VIT_HIDDEN)?;
            eng.sync()?;
            drop((d_n1w, d_n1b, d_qkvw, d_qkvb, d_pw, d_pb));

            // MLP do bloco
            let d_n2w = eng.upload_bytes(&blk.norm2_w)?;
            let d_n2b = eng.upload_bytes(&blk.norm2_b)?;
            let d_fc1w = eng.upload_bytes(&blk.fc1_w)?;
            let d_fc1b = eng.upload_bytes(&blk.fc1_b)?;
            let d_fc2w = eng.upload_bytes(&blk.fc2_w)?;
            let d_fc2b = eng.upload_bytes(&blk.fc2_b)?;

            Self::launch_ln(eng, d_hidden.ptr, d_n2w.ptr, d_n2b.ptr, d_norm.ptr, n, VIT_HIDDEN)?;
            eng.bf16_gemm_nt(d_norm.ptr, d_fc1w.ptr, d_mlp.ptr, n as i32, VIT_INTER as i32, VIT_HIDDEN as i32)?;
            Self::launch_add_bias(eng, d_mlp.ptr, d_fc1b.ptr, n, VIT_INTER)?;
            Self::launch_gelu(eng, d_mlp.ptr, n * VIT_INTER, false)?;
            eng.bf16_gemm_nt(d_mlp.ptr, d_fc2w.ptr, d_norm.ptr, n as i32, VIT_HIDDEN as i32, VIT_INTER as i32)?;
            Self::launch_add_bias(eng, d_norm.ptr, d_fc2b.ptr, n, VIT_HIDDEN)?;
            Self::launch_res_add(eng, d_hidden.ptr, d_norm.ptr, n * VIT_HIDDEN)?;
            eng.sync()?;
        }

        // 3. PatchMerger (pre-merge LN -> view [N/4, 4608] -> fc1 -> GELU_exact -> fc2 -> [N/4, 2048])
        let out_u16 = {
            let d_mnw = eng.upload_bytes(&self.merger_norm_w)?;
            let d_mnb = eng.upload_bytes(&self.merger_norm_b)?;
            let d_m1w = eng.upload_bytes(&self.merger_fc1_w)?;
            let d_m1b = eng.upload_bytes(&self.merger_fc1_b)?;
            let d_m2w = eng.upload_bytes(&self.merger_fc2_w)?;
            let d_m2b = eng.upload_bytes(&self.merger_fc2_b)?;

            Self::launch_ln(eng, d_hidden.ptr, d_mnw.ptr, d_mnb.ptr, d_norm.ptr, n, VIT_HIDDEN)?;
            let d_m1 = eng.alloc(n_merged * 4608 * 2)?;
            let d_out = eng.alloc(n_merged * VIT_OUT_HIDDEN * 2)?;
            eng.bf16_gemm_nt(d_norm.ptr, d_m1w.ptr, d_m1.ptr, n_merged as i32, 4608, 4608)?;
            Self::launch_add_bias(eng, d_m1.ptr, d_m1b.ptr, n_merged, 4608)?;
            Self::launch_gelu(eng, d_m1.ptr, n_merged * 4608, true)?;
            eng.bf16_gemm_nt(d_m1.ptr, d_m2w.ptr, d_out.ptr, n_merged as i32, VIT_OUT_HIDDEN as i32, 4608)?;
            Self::launch_add_bias(eng, d_out.ptr, d_m2b.ptr, n_merged, VIT_OUT_HIDDEN)?;
            eng.sync()?;
            eng.download_u16(&d_out, n_merged * VIT_OUT_HIDDEN)?
        };

        let embeds: Vec<Vec<u16>> = out_u16.chunks_exact(VIT_OUT_HIDDEN).map(|c| c.to_vec()).collect();
        eprintln!(
            "[tensx-vision] Imagem codificada: grid={}×{} ({} tokens visuais × 2048 BF16) em {:.1} ms",
            grid_w,
            grid_h,
            n_merged,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((embeds, grid_h, grid_w))
    }
}

/// Constrói posições 3D M-RoPE `(pos_t, pos_h, pos_w, rope_delta)` oficiais do `Qwen4-VL`
/// (`mrope_section = [11, 11, 10]` intercalado T/H/W):
/// - Tokens de texto avançam `(cur_pos, cur_pos, cur_pos)` e incrementam `cur_pos += 1`.
/// - Cada bloco contíguo de `<|image_pad|>` correspondente a `image_grids[i] = (grid_h, grid_w)`
///   tem grade pós-merge `(llm_h = grid_h / 2, llm_w = grid_w / 2)` e recebe posições
///   `(cur_pos, cur_pos + r, cur_pos + c)` em ordem row-major, avançando `cur_pos += max(llm_h, llm_w)`.
/// - Retorna `rope_delta = cur_pos - prompt_ids.len()` para aplicar na fase de decode.
pub fn build_mrope_positions(
    prompt_ids: &[u32],
    image_grids: &[(usize, usize)],
) -> (Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    let n = prompt_ids.len();
    let mut pos_t = Vec::with_capacity(n);
    let mut pos_h = Vec::with_capacity(n);
    let mut pos_w = Vec::with_capacity(n);
    let mut cur_pos: i32 = 0;
    let mut img_idx = 0usize;
    let mut i = 0usize;

    while i < n {
        if prompt_ids[i] == IMAGE_PAD_TOKEN_ID && img_idx < image_grids.len() {
            let (grid_h, grid_w) = image_grids[img_idx];
            let llm_h = (grid_h / VIT_MERGE).max(1);
            let llm_w = (grid_w / VIT_MERGE).max(1);
            let expected = llm_h * llm_w;
            let mut k = 0usize;
            while i < n && prompt_ids[i] == IMAGE_PAD_TOKEN_ID && k < expected {
                let r = (k / llm_w) as i32;
                let c = (k % llm_w) as i32;
                pos_t.push(cur_pos);
                pos_h.push(cur_pos + r);
                pos_w.push(cur_pos + c);
                i += 1;
                k += 1;
            }
            cur_pos += llm_h.max(llm_w) as i32;
            img_idx += 1;
        } else {
            pos_t.push(cur_pos);
            pos_h.push(cur_pos);
            pos_w.push(cur_pos);
            cur_pos += 1;
            i += 1;
        }
    }

    let rope_delta = cur_pos - (n as i32);
    (pos_t, pos_h, pos_w, rope_delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_resize_multiples_of_32() {
        let (h, w) = smart_resize(100, 100, VIT_MIN_PIXELS, VIT_MAX_PIXELS).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w >= VIT_MIN_PIXELS);

        let (h2, w2) = smart_resize(4000, 3000, VIT_MIN_PIXELS, VIT_MAX_PIXELS).unwrap();
        assert_eq!(h2 % 32, 0);
        assert_eq!(w2 % 32, 0);
        assert!(h2 * w2 <= VIT_MAX_PIXELS);
    }

    #[test]
    fn test_axial_2d_rope_dimensions_and_symmetry() {
        let (cos_t, sin_t) = build_axial_2d_rope(4, 4);
        assert_eq!(cos_t.len(), 16 * 72);
        assert_eq!(sin_t.len(), 16 * 72);
        // Token 0 = (r=0, c=0) -> cos = 1, sin = 0
        for d in 0..72 {
            assert!((cos_t[d] - 1.0).abs() < 1e-6);
            assert!(sin_t[d].abs() < 1e-6);
        }
        // Duplicação [freq36, freq36]
        for tok in 0..16 {
            for j in 0..36 {
                assert!((cos_t[tok * 72 + j] - cos_t[tok * 72 + 36 + j]).abs() < 1e-6);
                assert!((sin_t[tok * 72 + j] - sin_t[tok * 72 + 36 + j]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_mrope_positions_3d_layout() {
        // Texto (2 tokens) + vision_start (1) + imagem 4x6 patches (= 2x3 merged = 6 pads) + vision_end (1) + texto (1)
        let mut ids = vec![10, 11, VISION_START_TOKEN_ID];
        ids.extend(std::iter::repeat(IMAGE_PAD_TOKEN_ID).take(6));
        ids.push(VISION_END_TOKEN_ID);
        ids.push(42);

        let (pt, ph, pw, delta) = build_mrope_positions(&ids, &[(4, 6)]);
        assert_eq!(pt.len(), ids.len());
        // Tokens iniciais: 0, 1, 2
        assert_eq!(&pt[0..3], &[0, 1, 2]);
        assert_eq!(&ph[0..3], &[0, 1, 2]);
        assert_eq!(&pw[0..3], &[0, 1, 2]);
        // Imagem 2x3 começa em cur_pos = 3:
        // t = [3,3,3,3,3,3], h = [3,3,3,4,4,4], w = [3,4,5,3,4,5]
        assert_eq!(&pt[3..9], &[3, 3, 3, 3, 3, 3]);
        assert_eq!(&ph[3..9], &[3, 3, 3, 4, 4, 4]);
        assert_eq!(&pw[3..9], &[3, 4, 5, 3, 4, 5]);
        // cur_pos avança max(2, 3) = 3 -> 6 para vision_end e 7 para token 42
        assert_eq!(&pt[9..11], &[6, 7]);
        assert_eq!(&ph[9..11], &[6, 7]);
        assert_eq!(&pw[9..11], &[6, 7]);
        // cur_pos final = 8, len = 11 -> rope_delta = -3
        assert_eq!(delta, -3);
    }
}

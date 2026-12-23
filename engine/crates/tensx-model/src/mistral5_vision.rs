//! Codificador visual nativo Pixtral para **Mistral 5 (`mistral_large5` / NemoChonk)**.
//! Carregamento sob demanda (lazy-load) e streaming por camada: **0 bytes de VRAM ociosa**.
//!
//! Layout de tensores no checkpoint consolidado Mistral 5:
//! - `vision_encoder.patch_conv.weight` (`BF16 [D, 3, P, P]`)
//! - `vision_encoder.ln_pre.weight` (`BF16 [D]`)
//! - `vision_encoder.transformer.layers.{l}.attention.{wq,wk,wv,wo}.weight` (`BF16 [D, D]`)
//! - `vision_encoder.transformer.layers.{l}.attention_norm.weight` (`BF16 [D]`)
//! - `vision_encoder.transformer.layers.{l}.feed_forward.{w1,w2,w3}.weight` (`w1=gate, w2=down, w3=up`)
//! - `vision_encoder.transformer.layers.{l}.ffn_norm.weight` (`BF16 [D]`)
//! - `pre_mm_projector_norm.weight` (`BF16 [D]`)
//! - `patch_merger.merging_layer.weight` (`BF16 [D, D * m * m]`)
//! - `vision_language_adapter.w_in.weight` (`BF16 [text_dim, D]`)
//! - `vision_language_adapter.w_out.weight` (`BF16 [text_dim, text_dim]`)

use crate::ministral_vision::{
    build_pixtral_rope_tables, expand_image_tokens as pixtral_expand_image_tokens,
    pixtral_resize_dims, unfold_patch_merge_bf16,
};
use anyhow::{ensure, Context, Result};
use image::imageops::FilterType;
use rayon::prelude::*;
use serde::Deserialize;
use std::ffi::c_void;
use std::sync::Arc;
use tensx_cuda::{CuDevicePtr, CudaEngine, DeviceBuf};
use tensx_format::TensxBundle;

pub const IMAGE_TOKEN_ID: u32 = 10;
pub const IMAGE_BREAK_TOKEN_ID: u32 = 12;
pub const IMAGE_END_TOKEN_ID: u32 = 13;

const PIXTRAL_NORM_EPS: f32 = 1e-5;
const PIXTRAL_MAX_LONGEST_EDGE: usize = 1540;
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[derive(Debug, Clone)]
pub struct Mistral5VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub num_channels: usize,
    pub rope_theta: f64,
    pub spatial_merge_size: usize,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub projector_gelu_tanh_approximate: bool,
    pub text_hidden_size: usize,
    pub text_rms_norm_eps: f32,
}

#[derive(Deserialize)]
struct RawMistral5VisionRoot {
    #[serde(default)]
    vision_encoder: Option<RawVisionEncoder>,
    #[serde(default)]
    vision_config: Option<RawVisionEncoder>,
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default)]
    norm_eps: Option<f32>,
    #[serde(default)]
    text_config: Option<RawTextDims>,
}

#[derive(Deserialize)]
struct RawTextDims {
    hidden_size: usize,
    #[serde(default = "default_norm_eps")]
    rms_norm_eps: f32,
}

#[derive(Deserialize)]
struct RawVisionEncoder {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    patch_size: usize,
    #[serde(default = "default_image_size")]
    image_size: usize,
    #[serde(default)]
    max_image_size: Option<usize>,
    #[serde(default = "default_channels")]
    num_channels: usize,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default = "default_merge")]
    spatial_merge_size: usize,
    #[serde(default = "default_img_token")]
    image_token_id: u32,
    #[serde(default = "default_img_break")]
    image_break_token_id: u32,
    #[serde(default = "default_img_end")]
    image_end_token_id: u32,
    #[serde(default)]
    projector_gelu_tanh_approximate: bool,
}

fn default_norm_eps() -> f32 {
    1e-5
}
fn default_image_size() -> usize {
    1540
}
fn default_channels() -> usize {
    3
}
fn default_rope_theta() -> f64 {
    10000.0
}
fn default_merge() -> usize {
    2
}
fn default_img_token() -> u32 {
    IMAGE_TOKEN_ID
}
fn default_img_break() -> u32 {
    IMAGE_BREAK_TOKEN_ID
}
fn default_img_end() -> u32 {
    IMAGE_END_TOKEN_ID
}

impl Mistral5VisionConfig {
    pub fn from_config_bytes(bytes: &[u8]) -> Result<Option<Self>> {
        let root: RawMistral5VisionRoot =
            serde_json::from_slice(bytes).context("Configuração visual Mistral 5 inválida")?;
        let Some(v) = root.vision_encoder.or(root.vision_config) else {
            return Ok(None);
        };
        let (text_hidden_size, text_rms_norm_eps) = if let Some(t) = root.text_config {
            (t.hidden_size, t.rms_norm_eps)
        } else {
            (
                root.dim.unwrap_or(0),
                root.norm_eps.unwrap_or(default_norm_eps()),
            )
        };
        let head_dim = v.head_dim.unwrap_or_else(|| {
            if v.num_attention_heads > 0 {
                v.hidden_size / v.num_attention_heads
            } else {
                0
            }
        });
        let cfg = Self {
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads,
            head_dim,
            patch_size: v.patch_size,
            image_size: v.max_image_size.unwrap_or(v.image_size),
            num_channels: v.num_channels,
            rope_theta: v.rope_theta,
            spatial_merge_size: v.spatial_merge_size,
            image_token_id: v.image_token_id,
            image_break_token_id: v.image_break_token_id,
            image_end_token_id: v.image_end_token_id,
            projector_gelu_tanh_approximate: v.projector_gelu_tanh_approximate,
            text_hidden_size,
            text_rms_norm_eps,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden_size > 0
                && self.intermediate_size > 0
                && self.num_hidden_layers > 0
                && self.num_attention_heads > 0
                && self.head_dim > 0
                && self.head_dim <= 128
                && self.head_dim % 4 == 0
                && self.num_attention_heads * self.head_dim == self.hidden_size
                && self.patch_size > 0
                && self.image_size >= self.patch_size
                && self.num_channels == 3
                && self.spatial_merge_size > 0
                && self.rope_theta.is_finite()
                && self.rope_theta > 1.0
                && self.text_hidden_size > 0
                && self.text_rms_norm_eps.is_finite()
                && self.text_rms_norm_eps > 0.0,
            "Parâmetros visuais Pixtral (Mistral 5) inválidos"
        );
        Ok(())
    }

    pub fn validate_bundle(&self, bundle: &TensxBundle) -> Result<()> {
        let d = self.hidden_size;
        let i = self.intermediate_size;
        let p = self.patch_size;
        let m = self.spatial_merge_size;
        let th = self.text_hidden_size;
        let check = |name: &str, expected: &[usize]| -> Result<()> {
            let seg = bundle
                .segment(name)
                .with_context(|| format!("Tensor visual Mistral 5 ausente: {name}"))?;
            ensure!(seg.dtype.as_deref() == Some("BF16"), "{name} exige BF16");
            ensure!(
                seg.shape.as_deref() == Some(expected),
                "Dimensões incompatíveis em {name}: esperado {:?}, obtido {:?}",
                expected,
                seg.shape
            );
            Ok(())
        };
        check(
            "vision_encoder.patch_conv.weight",
            &[d, self.num_channels, p, p],
        )?;
        check("vision_encoder.ln_pre.weight", &[d])?;
        for l in 0..self.num_hidden_layers {
            let lp = format!("vision_encoder.transformer.layers.{l}");
            check(&format!("{lp}.attention_norm.weight"), &[d])?;
            check(&format!("{lp}.attention.wq.weight"), &[d, d])?;
            check(&format!("{lp}.attention.wk.weight"), &[d, d])?;
            check(&format!("{lp}.attention.wv.weight"), &[d, d])?;
            check(&format!("{lp}.attention.wo.weight"), &[d, d])?;
            check(&format!("{lp}.ffn_norm.weight"), &[d])?;
            check(&format!("{lp}.feed_forward.w1.weight"), &[i, d])?;
            check(&format!("{lp}.feed_forward.w2.weight"), &[d, i])?;
            check(&format!("{lp}.feed_forward.w3.weight"), &[i, d])?;
        }
        check("pre_mm_projector_norm.weight", &[d])?;
        check("patch_merger.merging_layer.weight", &[d, d * m * m])?;
        check("vision_language_adapter.w_in.weight", &[th, d])?;
        check("vision_language_adapter.w_out.weight", &[th, th])?;
        Ok(())
    }
}

pub fn expand_image_tokens(
    image_token_id: u32,
    merged_h: usize,
    merged_w: usize,
) -> Vec<u32> {
    pixtral_expand_image_tokens(image_token_id, merged_h, merged_w)
}

fn preprocess_image_bytes(
    img_bytes: &[u8],
    cfg: &Mistral5VisionConfig,
) -> Result<(Vec<u16>, usize, usize, usize, usize)> {
    let dyn_img = image::load_from_memory(img_bytes)
        .context("Formato de imagem não suportado (use PNG/JPEG/WebP)")?;
    let rgb = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = (rgba.width(), rgba.height());
        let mut out = image::RgbImage::new(w, h);
        for (x, y, px) in rgba.enumerate_pixels() {
            let a = px[3] as f32 / 255.0;
            let inv = 1.0 - a;
            let r = (px[0] as f32 * a + 255.0 * inv).round().clamp(0.0, 255.0) as u8;
            let g = (px[1] as f32 * a + 255.0 * inv).round().clamp(0.0, 255.0) as u8;
            let b = (px[2] as f32 * a + 255.0 * inv).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, image::Rgb([r, g, b]));
        }
        out
    } else {
        dyn_img.to_rgb8()
    };

    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let max_edge = PIXTRAL_MAX_LONGEST_EDGE.min(cfg.image_size);
    let (target_h, target_w, grid_h, grid_w, merged_h, merged_w) =
        pixtral_resize_dims(h, w, cfg.patch_size, cfg.spatial_merge_size, max_edge)?;
    let resized = if target_h == h && target_w == w {
        rgb
    } else {
        image::imageops::resize(&rgb, target_w as u32, target_h as u32, FilterType::CatmullRom)
    };

    let p = cfg.patch_size;
    let patch_dim = 3 * p * p;
    let n_patches = grid_h * grid_w;
    let mut patches = vec![0u16; n_patches * patch_dim];
    let raw = resized.as_raw();
    let rescale = 1.0f32 / 255.0;

    for pr in 0..grid_h {
        for pc in 0..grid_w {
            let dst_base = (pr * grid_w + pc) * patch_dim;
            for ch in 0..3 {
                let mean = CLIP_MEAN[ch];
                let inv_std = 1.0 / CLIP_STD[ch];
                let ch_base = dst_base + ch * p * p;
                for py in 0..p {
                    let y = pr * p + py;
                    let row_off = y * target_w * 3;
                    for px in 0..p {
                        let x = pc * p + px;
                        let val = raw[row_off + x * 3 + ch] as f32 * rescale;
                        patches[ch_base + py * p + px] = f32_to_bf16((val - mean) * inv_std);
                    }
                }
            }
        }
    }
    Ok((patches, grid_h, grid_w, merged_h, merged_w))
}

struct Mistral5VitLayer {
    attn_norm: Vec<u16>,
    wq: Vec<u16>,
    wk: Vec<u16>,
    wv: Vec<u16>,
    wo: Vec<u16>,
    ffn_norm: Vec<u16>,
    w1_gate: Vec<u16>,
    w2_down: Vec<u16>,
    w3_up: Vec<u16>,
}

pub struct Mistral5VisionEncoder {
    cfg: Mistral5VisionConfig,
    patch_conv: Vec<u16>,
    ln_pre: Vec<u16>,
    layers: Vec<Mistral5VitLayer>,
    pre_proj_norm: Vec<u16>,
    merge_layer: Vec<u16>,
    adapter_in: Vec<u16>,
    adapter_out: Vec<u16>,
}

fn read_bf16(bundle: &TensxBundle, name: &str, expected_elems: usize) -> Result<Vec<u16>> {
    let raw = bundle
        .read_raw_bytes(name, false)
        .with_context(|| format!("Erro ao ler tensor visual Mistral 5 '{name}'"))?;
    ensure!(raw.dtype == "BF16", "'{name}' exige BF16, obtido {}", raw.dtype);
    ensure!(
        raw.bytes.len() == expected_elems * 2,
        "Tamanho inválido em '{name}': esperado {} bytes, obtido {}",
        expected_elems * 2,
        raw.bytes.len()
    );
    Ok(raw
        .bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect())
}

impl Mistral5VisionEncoder {
    pub fn load(bundle: &TensxBundle, cfg: Mistral5VisionConfig) -> Result<Self> {
        cfg.validate()?;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let patch_dim = cfg.num_channels * cfg.patch_size * cfg.patch_size;
        let mm = cfg.spatial_merge_size * cfg.spatial_merge_size;
        let th = cfg.text_hidden_size;

        let patch_conv = read_bf16(bundle, "vision_encoder.patch_conv.weight", d * patch_dim)?;
        let ln_pre = read_bf16(bundle, "vision_encoder.ln_pre.weight", d)?;
        let layers: Vec<Mistral5VitLayer> = (0..cfg.num_hidden_layers)
            .into_par_iter()
            .map(|l| -> Result<Mistral5VitLayer> {
                let lp = format!("vision_encoder.transformer.layers.{l}");
                Ok(Mistral5VitLayer {
                    attn_norm: read_bf16(bundle, &format!("{lp}.attention_norm.weight"), d)?,
                    wq: read_bf16(bundle, &format!("{lp}.attention.wq.weight"), d * d)?,
                    wk: read_bf16(bundle, &format!("{lp}.attention.wk.weight"), d * d)?,
                    wv: read_bf16(bundle, &format!("{lp}.attention.wv.weight"), d * d)?,
                    wo: read_bf16(bundle, &format!("{lp}.attention.wo.weight"), d * d)?,
                    ffn_norm: read_bf16(bundle, &format!("{lp}.ffn_norm.weight"), d)?,
                    w1_gate: read_bf16(bundle, &format!("{lp}.feed_forward.w1.weight"), inter * d)?,
                    w2_down: read_bf16(bundle, &format!("{lp}.feed_forward.w2.weight"), d * inter)?,
                    w3_up: read_bf16(bundle, &format!("{lp}.feed_forward.w3.weight"), inter * d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let pre_proj_norm = read_bf16(bundle, "pre_mm_projector_norm.weight", d)?;
        let merge_layer = read_bf16(bundle, "patch_merger.merging_layer.weight", d * d * mm)?;
        let adapter_in = read_bf16(bundle, "vision_language_adapter.w_in.weight", th * d)?;
        let adapter_out = read_bf16(bundle, "vision_language_adapter.w_out.weight", th * th)?;

        Ok(Self {
            cfg,
            patch_conv,
            ln_pre,
            layers,
            pre_proj_norm,
            merge_layer,
            adapter_in,
            adapter_out,
        })
    }

    pub fn config(&self) -> &Mistral5VisionConfig {
        &self.cfg
    }

    pub fn encode_image_bytes_with_grid(
        &self,
        eng: &Arc<CudaEngine>,
        img_bytes: &[u8],
    ) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let (patches, grid_h, grid_w, merged_h, merged_w) =
            preprocess_image_bytes(img_bytes, &self.cfg)?;
        let embeds = self.encode_patches_cuda(eng, &patches, grid_h, grid_w, merged_h, merged_w)?;
        Ok((embeds, merged_h, merged_w))
    }

    fn run_rmsnorm(
        eng: &CudaEngine,
        x_ptr: CuDevicePtr,
        w_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        n_tok: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        let (mut xp, mut wp, mut op) = (x_ptr, w_ptr, out_ptr);
        let (mut hid, mut e) = (hidden as i32, eps);
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hid as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_rmsnorm, n_tok as u32, 256, &mut params) }
    }

    fn run_swiglu(
        eng: &CudaEngine,
        g_ptr: CuDevicePtr,
        u_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        let (mut gp, mut up, mut op, mut ni) = (g_ptr, u_ptr, out_ptr, n as i32);
        let mut params: [*mut c_void; 4] = [
            &mut gp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_swiglu, ((n + 255) / 256) as u32, 256, &mut params) }
    }

    fn run_res_add(eng: &CudaEngine, a_ptr: CuDevicePtr, b_ptr: CuDevicePtr, n: usize) -> Result<()> {
        let (mut ap, mut bp, mut ni) = (a_ptr, b_ptr, n as i32);
        let mut params: [*mut c_void; 3] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(eng.k_residual_add, ((n + 255) / 256) as u32, 256, &mut params) }
    }

    fn encode_patches_cuda(
        &self,
        eng: &Arc<CudaEngine>,
        patches: &[u16],
        grid_h: usize,
        grid_w: usize,
        merged_h: usize,
        merged_w: usize,
    ) -> Result<Vec<Vec<u16>>> {
        eng.bind_current_thread()?;
        let cfg = &self.cfg;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let h = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let p = cfg.patch_size;
        let m = cfg.spatial_merge_size;
        let th = cfg.text_hidden_size;
        let patch_dim = cfg.num_channels * p * p;
        let n = grid_h * grid_w;
        let n_merged = merged_h * merged_w;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let hidden = eng.alloc(n * d * 2)?;
        let normed = eng.alloc(n * d * 2)?;
        {
            let patches_gpu = eng.upload_u16(patches)?;
            let conv_w_gpu = eng.upload_u16(&self.patch_conv)?;
            eng.bf16_gemm_nt(patches_gpu.ptr, conv_w_gpu.ptr, normed.ptr, n as i32, d as i32, patch_dim as i32)?;
            let ln_pre_gpu = eng.upload_u16(&self.ln_pre)?;
            Self::run_rmsnorm(eng, normed.ptr, ln_pre_gpu.ptr, hidden.ptr, n, d, PIXTRAL_NORM_EPS)?;
            eng.sync()?;
        }

        let (cos_tbl, sin_tbl) = build_pixtral_rope_tables(grid_h, grid_w, hd, cfg.rope_theta);
        let cos_gpu = eng.upload_f32(&cos_tbl)?;
        let sin_gpu = eng.upload_f32(&sin_tbl)?;

        let q = eng.alloc(n * d * 2)?;
        let k = eng.alloc(n * d * 2)?;
        let v = eng.alloc(n * d * 2)?;
        let attn_out = eng.alloc(n * d * 2)?;
        let gate = eng.alloc(n * inter * 2)?;
        let up = eng.alloc(n * inter * 2)?;
        let mid = eng.alloc(n * inter * 2)?;
        let proj_out = eng.alloc(n * d * 2)?;

        let w_norm_gpu = eng.alloc(d * 2)?;
        let w_dd_gpu = eng.alloc(d * d * 2)?;
        let w_id_gpu = eng.alloc(inter * d * 2)?;
        let w_di_gpu = eng.alloc(d * inter * 2)?;

        for layer in &self.layers {
            eng.upload_u16_async(&w_norm_gpu, &layer.attn_norm)?;
            Self::run_rmsnorm(eng, hidden.ptr, w_norm_gpu.ptr, normed.ptr, n, d, PIXTRAL_NORM_EPS)?;

            eng.upload_u16_async(&w_dd_gpu, &layer.wq)?;
            eng.bf16_gemm_nt(normed.ptr, w_dd_gpu.ptr, q.ptr, n as i32, d as i32, d as i32)?;
            eng.upload_u16_async(&w_dd_gpu, &layer.wk)?;
            eng.bf16_gemm_nt(normed.ptr, w_dd_gpu.ptr, k.ptr, n as i32, d as i32, d as i32)?;
            eng.upload_u16_async(&w_dd_gpu, &layer.wv)?;
            eng.bf16_gemm_nt(normed.ptr, w_dd_gpu.ptr, v.ptr, n as i32, d as i32, d as i32)?;

            {
                let (mut qp, mut kp, mut cp, mut sp) = (q.ptr, k.ptr, cos_gpu.ptr, sin_gpu.ptr);
                let (mut nh, mut hdi) = (h as i32, hd as i32);
                let mut params: [*mut c_void; 6] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut cp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hdi as *mut _ as *mut c_void,
                ];
                unsafe {
                    eng.launch(eng.k_vit_qk_rope, (n * h) as u32, 128, &mut params)?;
                }
            }
            {
                let (mut qp, mut kp, mut vp, mut op) = (q.ptr, k.ptr, v.ptr, attn_out.ptr);
                let (mut sl, mut nh, mut hdi, mut sc) = (n as i32, h as i32, hd as i32, scale);
                let mut params: [*mut c_void; 8] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut sl as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hdi as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                ];
                unsafe {
                    eng.launch(eng.k_vit_mha_bidir, (n * h) as u32, 128, &mut params)?;
                }
            }

            eng.upload_u16_async(&w_dd_gpu, &layer.wo)?;
            eng.bf16_gemm_nt(attn_out.ptr, w_dd_gpu.ptr, proj_out.ptr, n as i32, d as i32, d as i32)?;
            Self::run_res_add(eng, hidden.ptr, proj_out.ptr, n * d)?;

            eng.upload_u16_async(&w_norm_gpu, &layer.ffn_norm)?;
            Self::run_rmsnorm(eng, hidden.ptr, w_norm_gpu.ptr, normed.ptr, n, d, PIXTRAL_NORM_EPS)?;

            eng.upload_u16_async(&w_id_gpu, &layer.w1_gate)?;
            eng.bf16_gemm_nt(normed.ptr, w_id_gpu.ptr, gate.ptr, n as i32, inter as i32, d as i32)?;
            eng.upload_u16_async(&w_id_gpu, &layer.w3_up)?;
            eng.bf16_gemm_nt(normed.ptr, w_id_gpu.ptr, up.ptr, n as i32, inter as i32, d as i32)?;
            Self::run_swiglu(eng, gate.ptr, up.ptr, mid.ptr, n * inter)?;

            eng.upload_u16_async(&w_di_gpu, &layer.w2_down)?;
            eng.bf16_gemm_nt(mid.ptr, w_di_gpu.ptr, proj_out.ptr, n as i32, d as i32, inter as i32)?;
            Self::run_res_add(eng, hidden.ptr, proj_out.ptr, n * d)?;
        }

        drop((q, k, v, attn_out, gate, up, mid, proj_out, w_dd_gpu, w_id_gpu, w_di_gpu, cos_gpu, sin_gpu));

        eng.upload_u16_async(&w_norm_gpu, &self.pre_proj_norm)?;
        Self::run_rmsnorm(eng, hidden.ptr, w_norm_gpu.ptr, normed.ptr, n, d, cfg.text_rms_norm_eps)?;
        eng.sync()?;
        let normed_host = eng.download_u16(&normed, n * d)?;
        drop((hidden, normed, w_norm_gpu));

        let merged_host = unfold_patch_merge_bf16(&normed_host, grid_h, grid_w, d, m);
        let merge_in_dim = d * m * m;
        let out_flat = {
            let merged_in_gpu: DeviceBuf = eng.upload_u16(&merged_host)?;
            let merge_w_gpu = eng.upload_u16(&self.merge_layer)?;
            let merged_gpu = eng.alloc(n_merged * d * 2)?;
            eng.bf16_gemm_nt(
                merged_in_gpu.ptr,
                merge_w_gpu.ptr,
                merged_gpu.ptr,
                n_merged as i32,
                d as i32,
                merge_in_dim as i32,
            )?;
            drop((merged_in_gpu, merge_w_gpu));

            let l1_w_gpu = eng.upload_u16(&self.adapter_in)?;
            let l1_out_gpu = eng.alloc(n_merged * th * 2)?;
            eng.bf16_gemm_nt(
                merged_gpu.ptr,
                l1_w_gpu.ptr,
                l1_out_gpu.ptr,
                n_merged as i32,
                th as i32,
                d as i32,
            )?;
            drop((merged_gpu, l1_w_gpu));

            {
                let mut xp = l1_out_gpu.ptr;
                let mut n_i = (n_merged * th) as i32;
                let mut exact = if cfg.projector_gelu_tanh_approximate {
                    0i32
                } else {
                    1i32
                };
                let mut params: [*mut c_void; 3] = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut exact as *mut _ as *mut c_void,
                ];
                unsafe {
                    eng.launch(
                        eng.k_vit_gelu,
                        ((n_merged * th + 255) / 256) as u32,
                        256,
                        &mut params,
                    )?;
                }
            }

            let l2_w_gpu = eng.upload_u16(&self.adapter_out)?;
            let l2_out_gpu = eng.alloc(n_merged * th * 2)?;
            eng.bf16_gemm_nt(
                l1_out_gpu.ptr,
                l2_w_gpu.ptr,
                l2_out_gpu.ptr,
                n_merged as i32,
                th as i32,
                th as i32,
            )?;
            eng.sync()?;
            eng.download_u16(&l2_out_gpu, n_merged * th)?
        };

        Ok(out_flat.chunks_exact(th).map(|c| c.to_vec()).collect())
    }
}

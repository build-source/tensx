//! Codificador visual nativo Pixtral para `Ministral 3` (`mistral3` + `multi_modal_projector`).
//!
//! Projetado com **carregamento sob demanda (lazy-load)** e **streaming por camada (~30-45 MiB de pico de VRAM)**:
//! - Em uso somente-texto: **0 bytes de VRAM e 0 bytes de RAM**.
//! - Na primeira imagem: carrega `vision_tower.*` e `multi_modal_projector.*` em paralelo para RAM
//!   (BF16 decodificado do WXE1) e transmite cada uma das 24 camadas sob demanda para a GPU,
//!   liberando todos os buffers temporários ao retornar (0 VRAM retida após a chamada).

use anyhow::{anyhow, ensure, Context, Result};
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
const PIXTRAL_MAX_LONGEST_EDGE: usize = 1024;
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

#[cfg(test)]
#[inline]
fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

#[derive(Debug, Clone)]
pub struct MinistralVisionConfig {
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
    pub image_token_index: u32,
    pub projector_hidden_act: String,
    pub multimodal_projector_bias: bool,
    pub vision_feature_layer: i32,
    pub text_hidden_size: usize,
    pub text_rms_norm_eps: f32,
}

#[derive(Deserialize)]
struct RawRoot {
    #[serde(default = "default_image_token")]
    image_token_index: u32,
    #[serde(default = "default_merge")]
    spatial_merge_size: usize,
    #[serde(default = "default_gelu")]
    projector_hidden_act: String,
    #[serde(default)]
    multimodal_projector_bias: bool,
    #[serde(default = "default_feature_layer")]
    vision_feature_layer: i32,
    vision_config: Option<RawVision>,
    text_config: RawText,
}

#[derive(Deserialize)]
struct RawVision {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    patch_size: usize,
    image_size: usize,
    #[serde(default = "default_channels")]
    num_channels: usize,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
}

#[derive(Deserialize)]
struct RawText {
    hidden_size: usize,
    rms_norm_eps: f32,
}

fn default_image_token() -> u32 {
    IMAGE_TOKEN_ID
}
fn default_merge() -> usize {
    2
}
fn default_gelu() -> String {
    "gelu".to_string()
}
fn default_feature_layer() -> i32 {
    -1
}
fn default_channels() -> usize {
    3
}
fn default_rope_theta() -> f64 {
    10000.0
}

impl MinistralVisionConfig {
    pub fn from_config_bytes(bytes: &[u8]) -> Result<Option<Self>> {
        let root: RawRoot =
            serde_json::from_slice(bytes).context("config.json inválido para visão Ministral 3")?;
        let Some(v) = root.vision_config else {
            return Ok(None);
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
            image_size: v.image_size,
            num_channels: v.num_channels,
            rope_theta: v.rope_theta,
            spatial_merge_size: root.spatial_merge_size,
            image_token_index: root.image_token_index,
            projector_hidden_act: root.projector_hidden_act,
            multimodal_projector_bias: root.multimodal_projector_bias,
            vision_feature_layer: root.vision_feature_layer,
            text_hidden_size: root.text_config.hidden_size,
            text_rms_norm_eps: root.text_config.rms_norm_eps,
        };
        ensure!(
            v.model_type == "pixtral",
            "vision_config.model_type não suportado: {}",
            v.model_type
        );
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
            "Parâmetros Pixtral inválidos no config.json"
        );
        ensure!(
            !self.multimodal_projector_bias,
            "multi_modal_projector com bias ainda não suportado"
        );
        ensure!(
            self.projector_hidden_act == "gelu",
            "projector_hidden_act não suportado: {}",
            self.projector_hidden_act
        );
        ensure!(
            self.vision_feature_layer == -1,
            "vision_feature_layer não suportado: {}",
            self.vision_feature_layer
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
                .with_context(|| format!("Tensor visual ausente: {name}"))?;
            ensure!(seg.dtype.as_deref() == Some("BF16"), "{name} exige BF16");
            ensure!(
                seg.shape.as_deref() == Some(expected),
                "Dimensões incompatíveis em {name}: esperado {:?}, obtido {:?}",
                expected,
                seg.shape
            );
            Ok(())
        };
        check("vision_tower.patch_conv.weight", &[d, self.num_channels, p, p])?;
        check("vision_tower.ln_pre.weight", &[d])?;
        for l in 0..self.num_hidden_layers {
            let lp = format!("vision_tower.transformer.layers.{l}");
            check(&format!("{lp}.attention_norm.weight"), &[d])?;
            check(&format!("{lp}.attention.q_proj.weight"), &[d, d])?;
            check(&format!("{lp}.attention.k_proj.weight"), &[d, d])?;
            check(&format!("{lp}.attention.v_proj.weight"), &[d, d])?;
            check(&format!("{lp}.attention.o_proj.weight"), &[d, d])?;
            check(&format!("{lp}.ffn_norm.weight"), &[d])?;
            check(&format!("{lp}.feed_forward.gate_proj.weight"), &[i, d])?;
            check(&format!("{lp}.feed_forward.up_proj.weight"), &[i, d])?;
            check(&format!("{lp}.feed_forward.down_proj.weight"), &[d, i])?;
        }
        check("multi_modal_projector.norm.weight", &[d])?;
        check(
            "multi_modal_projector.patch_merger.merging_layer.weight",
            &[d, d * m * m],
        )?;
        check("multi_modal_projector.linear_1.weight", &[th, d])?;
        check("multi_modal_projector.linear_2.weight", &[th, th])?;
        Ok(())
    }
}

/// Expande uma imagem `(merged_h, merged_w)` nos tokens especiais 2D do Pixtral:
/// cada linha tem `merged_w` tokens `[IMG]`, seguidos de `[IMG_BREAK]` nas linhas intermediárias
/// e `[IMG_END]` ao final da última linha.
pub fn expand_image_tokens(image_token_id: u32, merged_h: usize, merged_w: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(merged_h * (merged_w + 1));
    for r in 0..merged_h {
        out.extend(std::iter::repeat(image_token_id).take(merged_w));
        if r + 1 < merged_h {
            out.push(IMAGE_BREAK_TOKEN_ID);
        } else {
            out.push(IMAGE_END_TOKEN_ID);
        }
    }
    out
}

/// Calcula as dimensões-alvo `(target_h, target_w, grid_h, grid_w, merged_h, merged_w)`
/// seguindo `get_resize_output_image_size` de `image_processing_pixtral.py`.
pub fn pixtral_resize_dims(
    h: usize,
    w: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    max_longest_edge: usize,
) -> Result<(usize, usize, usize, usize, usize, usize)> {
    ensure!(h > 0 && w > 0, "Dimensões de imagem inválidas: {w}x{h}");
    let effective_patch = patch_size * spatial_merge_size;
    let longest = max_longest_edge.max(effective_patch) as f64;
    let ratio = (h as f64 / longest).max(w as f64 / longest);
    let (rh, rw) = if ratio > 1.0 {
        (
            ((h as f64 / ratio).floor() as usize).max(1),
            ((w as f64 / ratio).floor() as usize).max(1),
        )
    } else {
        (h, w)
    };
    let merged_h = (rh - 1) / effective_patch + 1;
    let merged_w = (rw - 1) / effective_patch + 1;
    let target_h = merged_h * effective_patch;
    let target_w = merged_w * effective_patch;
    let grid_h = target_h / patch_size;
    let grid_w = target_w / patch_size;
    Ok((target_h, target_w, grid_h, grid_w, merged_h, merged_w))
}

/// Pré-processa imagem (PNG/JPEG/WebP) para patches `[grid_h * grid_w, 3 * P * P]` em BF16.
/// Pixels transparentes são compostos sobre fundo branco (compatível com `convert_to_rgb`).
pub fn preprocess_image_bytes(
    img_bytes: &[u8],
    cfg: &MinistralVisionConfig,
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

/// Constrói tabelas 2D RoPE `(cos_tbl, sin_tbl)` de shape `[grid_h * grid_w, head_dim]`
/// idênticas a `PixtralRotaryEmbedding` em `modeling_pixtral.py`.
pub fn build_pixtral_rope_tables(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let freqs: Vec<f64> = (0..half)
        .map(|k| 1.0 / rope_theta.powf((2 * k) as f64 / head_dim as f64))
        .collect();
    let freqs_h: Vec<f64> = (0..quarter).map(|j| freqs[2 * j]).collect();
    let freqs_w: Vec<f64> = (0..quarter).map(|j| freqs[2 * j + 1]).collect();

    let n = grid_h * grid_w;
    let mut cos_tbl = vec![0.0f32; n * head_dim];
    let mut sin_tbl = vec![0.0f32; n * head_dim];
    for r in 0..grid_h {
        for c in 0..grid_w {
            let base = (r * grid_w + c) * head_dim;
            for j in 0..quarter {
                let ah = (r as f64) * freqs_h[j];
                let aw = (c as f64) * freqs_w[j];
                let ch = ah.cos() as f32;
                let sh = ah.sin() as f32;
                let cw = aw.cos() as f32;
                let sw = aw.sin() as f32;
                cos_tbl[base + j] = ch;
                sin_tbl[base + j] = sh;
                cos_tbl[base + half + j] = ch;
                sin_tbl[base + half + j] = sh;
                cos_tbl[base + quarter + j] = cw;
                sin_tbl[base + quarter + j] = sw;
                cos_tbl[base + half + quarter + j] = cw;
                sin_tbl[base + half + quarter + j] = sw;
            }
        }
    }
    (cos_tbl, sin_tbl)
}

/// Rearranja `[grid_h * grid_w, d]` na ordem exata de `F.unfold` do `Mistral3PatchMerger`:
/// para cada bloco `(bh, bw)`, cada elemento em `c * (m * m) + mh * m + mw` vem de
/// `src[(bh * m + mh) * grid_w + (bw * m + mw), c]`.
pub fn unfold_patch_merge_bf16(
    src: &[u16],
    grid_h: usize,
    grid_w: usize,
    d: usize,
    m: usize,
) -> Vec<u16> {
    let merged_h = grid_h / m;
    let merged_w = grid_w / m;
    let mm = m * m;
    let out_dim = d * mm;
    let mut dst = vec![0u16; merged_h * merged_w * out_dim];
    for bh in 0..merged_h {
        for bw in 0..merged_w {
            let out_row = (bh * merged_w + bw) * out_dim;
            for mh in 0..m {
                for mw in 0..m {
                    let src_row = ((bh * m + mh) * grid_w + (bw * m + mw)) * d;
                    let slot = mh * m + mw;
                    for c in 0..d {
                        dst[out_row + c * mm + slot] = src[src_row + c];
                    }
                }
            }
        }
    }
    dst
}

struct PixtralLayerWeights {
    attn_norm: Vec<u16>,
    q_proj: Vec<u16>,
    k_proj: Vec<u16>,
    v_proj: Vec<u16>,
    o_proj: Vec<u16>,
    ffn_norm: Vec<u16>,
    gate_proj: Vec<u16>,
    up_proj: Vec<u16>,
    down_proj: Vec<u16>,
}

/// Pesos Pixtral + Projetor Multimodal mantidos em RAM do host (0 VRAM ociosa).
pub struct MinistralVisionEncoder {
    cfg: MinistralVisionConfig,
    patch_conv: Vec<u16>,
    ln_pre: Vec<u16>,
    layers: Vec<PixtralLayerWeights>,
    proj_norm: Vec<u16>,
    proj_merge: Vec<u16>,
    proj_linear_1: Vec<u16>,
    proj_linear_2: Vec<u16>,
}

fn read_bf16_tensor(bundle: &TensxBundle, name: &str, expected_elems: usize) -> Result<Vec<u16>> {
    let raw = bundle
        .read_raw_bytes(name, false)
        .with_context(|| format!("Erro ao ler tensor visual '{name}'"))?;
    ensure!(
        raw.dtype == "BF16",
        "Tensor visual '{name}' exige BF16, obtido {}",
        raw.dtype
    );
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

impl MinistralVisionEncoder {
    pub fn load(bundle: &TensxBundle, cfg: MinistralVisionConfig) -> Result<Self> {
        cfg.validate()?;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let patch_dim = cfg.num_channels * cfg.patch_size * cfg.patch_size;
        let mm = cfg.spatial_merge_size * cfg.spatial_merge_size;
        let th = cfg.text_hidden_size;

        let patch_conv = read_bf16_tensor(bundle, "vision_tower.patch_conv.weight", d * patch_dim)?;
        let ln_pre = read_bf16_tensor(bundle, "vision_tower.ln_pre.weight", d)?;

        let layers: Vec<PixtralLayerWeights> = (0..cfg.num_hidden_layers)
            .into_par_iter()
            .map(|l| -> Result<PixtralLayerWeights> {
                let lp = format!("vision_tower.transformer.layers.{l}");
                Ok(PixtralLayerWeights {
                    attn_norm: read_bf16_tensor(bundle, &format!("{lp}.attention_norm.weight"), d)?,
                    q_proj: read_bf16_tensor(bundle, &format!("{lp}.attention.q_proj.weight"), d * d)?,
                    k_proj: read_bf16_tensor(bundle, &format!("{lp}.attention.k_proj.weight"), d * d)?,
                    v_proj: read_bf16_tensor(bundle, &format!("{lp}.attention.v_proj.weight"), d * d)?,
                    o_proj: read_bf16_tensor(bundle, &format!("{lp}.attention.o_proj.weight"), d * d)?,
                    ffn_norm: read_bf16_tensor(bundle, &format!("{lp}.ffn_norm.weight"), d)?,
                    gate_proj: read_bf16_tensor(
                        bundle,
                        &format!("{lp}.feed_forward.gate_proj.weight"),
                        inter * d,
                    )?,
                    up_proj: read_bf16_tensor(
                        bundle,
                        &format!("{lp}.feed_forward.up_proj.weight"),
                        inter * d,
                    )?,
                    down_proj: read_bf16_tensor(
                        bundle,
                        &format!("{lp}.feed_forward.down_proj.weight"),
                        d * inter,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let proj_norm = read_bf16_tensor(bundle, "multi_modal_projector.norm.weight", d)?;
        let proj_merge = read_bf16_tensor(
            bundle,
            "multi_modal_projector.patch_merger.merging_layer.weight",
            d * d * mm,
        )?;
        let proj_linear_1 =
            read_bf16_tensor(bundle, "multi_modal_projector.linear_1.weight", th * d)?;
        let proj_linear_2 =
            read_bf16_tensor(bundle, "multi_modal_projector.linear_2.weight", th * th)?;

        Ok(Self {
            cfg,
            patch_conv,
            ln_pre,
            layers,
            proj_norm,
            proj_merge,
            proj_linear_1,
            proj_linear_2,
        })
    }

    pub fn config(&self) -> &MinistralVisionConfig {
        &self.cfg
    }

    /// Executa pré-processamento + ViT (streaming camada a camada) + PatchMerger + Projetor.
    /// Retorna `(embeddings [merged_h * merged_w][text_hidden_size], merged_h, merged_w)`.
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
        let mut xp = x_ptr;
        let mut wp = w_ptr;
        let mut op = out_ptr;
        let mut hid = hidden as i32;
        let mut e = eps;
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
        unsafe { eng.launch(eng.k_swiglu, ((n + 255) / 256) as u32, 256, &mut params) }
    }

    fn run_res_add(eng: &CudaEngine, a_ptr: CuDevicePtr, b_ptr: CuDevicePtr, n: usize) -> Result<()> {
        let mut ap = a_ptr;
        let mut bp = b_ptr;
        let mut n_i = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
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

        // Buffers de trabalho compartilhados (desalocados ao sair da função -> 0 VRAM retida)
        let hidden = eng.alloc(n * d * 2)?;
        let normed = eng.alloc(n * d * 2)?;

        // 1. patch_conv (equivalente a GEMM [N, 3*P*P] @ [D, 3*P*P]^T) + ln_pre
        {
            let patches_gpu = eng.upload_u16(patches)?;
            let conv_w_gpu = eng.upload_u16(&self.patch_conv)?;
            eng.bf16_gemm_nt(patches_gpu.ptr, conv_w_gpu.ptr, normed.ptr, n as i32, d as i32, patch_dim as i32)?;
            let ln_pre_gpu = eng.upload_u16(&self.ln_pre)?;
            Self::run_rmsnorm(eng, normed.ptr, ln_pre_gpu.ptr, hidden.ptr, n, d, PIXTRAL_NORM_EPS)?;
            eng.sync()?;
        }

        // 2. Tabelas 2D RoPE em FP32
        let (cos_tbl, sin_tbl) = build_pixtral_rope_tables(grid_h, grid_w, hd, cfg.rope_theta);
        let cos_gpu = eng.upload_f32(&cos_tbl)?;
        let sin_gpu = eng.upload_f32(&sin_tbl)?;

        // 3. Buffers reutilizáveis para todas as 24 camadas em streaming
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
            // Attention norm + Q/K/V
            eng.upload_u16_async(&w_norm_gpu, &layer.attn_norm)?;
            Self::run_rmsnorm(eng, hidden.ptr, w_norm_gpu.ptr, normed.ptr, n, d, PIXTRAL_NORM_EPS)?;

            eng.upload_u16_async(&w_dd_gpu, &layer.q_proj)?;
            eng.bf16_gemm_nt(normed.ptr, w_dd_gpu.ptr, q.ptr, n as i32, d as i32, d as i32)?;
            eng.upload_u16_async(&w_dd_gpu, &layer.k_proj)?;
            eng.bf16_gemm_nt(normed.ptr, w_dd_gpu.ptr, k.ptr, n as i32, d as i32, d as i32)?;
            eng.upload_u16_async(&w_dd_gpu, &layer.v_proj)?;
            eng.bf16_gemm_nt(normed.ptr, w_dd_gpu.ptr, v.ptr, n as i32, d as i32, d as i32)?;

            // 2D RoPE in-place em Q e K
            {
                let mut qp = q.ptr;
                let mut kp = k.ptr;
                let mut cp = cos_gpu.ptr;
                let mut sp = sin_gpu.ptr;
                let mut nh = h as i32;
                let mut hdi = hd as i32;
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

            // Atenção bidirecional completa
            {
                let mut qp = q.ptr;
                let mut kp = k.ptr;
                let mut vp = v.ptr;
                let mut op = attn_out.ptr;
                let mut sl = n as i32;
                let mut nh = h as i32;
                let mut hdi = hd as i32;
                let mut sc = scale;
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

            // o_proj + residual
            eng.upload_u16_async(&w_dd_gpu, &layer.o_proj)?;
            eng.bf16_gemm_nt(attn_out.ptr, w_dd_gpu.ptr, proj_out.ptr, n as i32, d as i32, d as i32)?;
            Self::run_res_add(eng, hidden.ptr, proj_out.ptr, n * d)?;

            // FFN norm + SwiGLU MLP + residual
            eng.upload_u16_async(&w_norm_gpu, &layer.ffn_norm)?;
            Self::run_rmsnorm(eng, hidden.ptr, w_norm_gpu.ptr, normed.ptr, n, d, PIXTRAL_NORM_EPS)?;

            eng.upload_u16_async(&w_id_gpu, &layer.gate_proj)?;
            eng.bf16_gemm_nt(normed.ptr, w_id_gpu.ptr, gate.ptr, n as i32, inter as i32, d as i32)?;
            eng.upload_u16_async(&w_id_gpu, &layer.up_proj)?;
            eng.bf16_gemm_nt(normed.ptr, w_id_gpu.ptr, up.ptr, n as i32, inter as i32, d as i32)?;
            Self::run_swiglu(eng, gate.ptr, up.ptr, mid.ptr, n * inter)?;

            eng.upload_u16_async(&w_di_gpu, &layer.down_proj)?;
            eng.bf16_gemm_nt(mid.ptr, w_di_gpu.ptr, proj_out.ptr, n as i32, d as i32, inter as i32)?;
            Self::run_res_add(eng, hidden.ptr, proj_out.ptr, n * d)?;
        }

        // Libera buffers das camadas antes de alocar os do projetor multimodal
        drop((q, k, v, attn_out, gate, up, mid, proj_out, w_dd_gpu, w_id_gpu, w_di_gpu, cos_gpu, sin_gpu));

        // 4. Projetor multimodal: RMSNorm (eps do texto) -> PatchMerger unfold -> merging_layer -> linear_1 -> GELU(erf) -> linear_2
        eng.upload_u16_async(&w_norm_gpu, &self.proj_norm)?;
        Self::run_rmsnorm(
            eng,
            hidden.ptr,
            w_norm_gpu.ptr,
            normed.ptr,
            n,
            d,
            cfg.text_rms_norm_eps,
        )?;
        eng.sync()?;
        let normed_host = eng.download_u16(&normed, n * d)?;
        drop((hidden, normed, w_norm_gpu));

        let merged_host = unfold_patch_merge_bf16(&normed_host, grid_h, grid_w, d, m);
        let merge_in_dim = d * m * m;
        let out_flat = {
            let merged_in_gpu: DeviceBuf = eng.upload_u16(&merged_host)?;
            let merge_w_gpu = eng.upload_u16(&self.proj_merge)?;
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

            let l1_w_gpu = eng.upload_u16(&self.proj_linear_1)?;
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

            // GELU exato (erf) in-place
            {
                let mut xp = l1_out_gpu.ptr;
                let mut n_i = (n_merged * th) as i32;
                let mut exact = 1i32;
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

            let l2_w_gpu = eng.upload_u16(&self.proj_linear_2)?;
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

        let embeds = out_flat
            .chunks_exact(th)
            .map(|c| c.to_vec())
            .collect();
        Ok(embeds)
    }
}

/// Codifica um erro explícito se chamado sem configuração visual.
pub fn ensure_vision_enabled(has_vision: bool) -> Result<()> {
    if !has_vision {
        return Err(anyhow!("Este pacote Ministral 3 não contém o codificador visual Pixtral"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_rmsnorm(x: &[f32], w: &[f32], n: usize, d: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; n * d];
        for t in 0..n {
            let row = &x[t * d..(t + 1) * d];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for j in 0..d {
                out[t * d + j] = row[j] * inv * w[j];
            }
        }
        out
    }

    fn cpu_gemm_nt(x: &[f32], w: &[f32], t: usize, rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * rows];
        for ti in 0..t {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += x[ti * cols + c] * w[r * cols + c];
                }
                out[ti * rows + r] = acc;
            }
        }
        out
    }

    fn cpu_gelu_erf(x: f32) -> f32 {
        // Aproximação Abramowitz-Stegun de erf com erro < 1.5e-7
        let v = x * std::f32::consts::FRAC_1_SQRT_2;
        let sign = if v < 0.0 { -1.0 } else { 1.0 };
        let a = v.abs();
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t
                * (-a * a).exp();
        0.5 * x * (1.0 + sign * y)
    }

    fn cpu_encode_reference(
        enc: &MinistralVisionEncoder,
        patches: &[u16],
        grid_h: usize,
        grid_w: usize,
        merged_h: usize,
        merged_w: usize,
    ) -> Vec<Vec<f32>> {
        let cfg = &enc.cfg;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let h = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let p = cfg.patch_size;
        let m = cfg.spatial_merge_size;
        let th = cfg.text_hidden_size;
        let patch_dim = cfg.num_channels * p * p;
        let n = grid_h * grid_w;
        let to_f32 = |s: &[u16]| s.iter().map(|&w| bf16_to_f32(w)).collect::<Vec<f32>>();

        let mut hidden = cpu_gemm_nt(&to_f32(patches), &to_f32(&enc.patch_conv), n, d, patch_dim);
        hidden = cpu_rmsnorm(&hidden, &to_f32(&enc.ln_pre), n, d, PIXTRAL_NORM_EPS);
        let (cos_tbl, sin_tbl) = build_pixtral_rope_tables(grid_h, grid_w, hd, cfg.rope_theta);
        let scale = 1.0 / (hd as f32).sqrt();

        for layer in &enc.layers {
            let normed = cpu_rmsnorm(&hidden, &to_f32(&layer.attn_norm), n, d, PIXTRAL_NORM_EPS);
            let mut q = cpu_gemm_nt(&normed, &to_f32(&layer.q_proj), n, d, d);
            let mut k = cpu_gemm_nt(&normed, &to_f32(&layer.k_proj), n, d, d);
            let v = cpu_gemm_nt(&normed, &to_f32(&layer.v_proj), n, d, d);

            let half = hd / 2;
            for tok in 0..n {
                for hi in 0..h {
                    let base = (tok * h + hi) * hd;
                    let q0: Vec<f32> = q[base..base + hd].to_vec();
                    let k0: Vec<f32> = k[base..base + hd].to_vec();
                    for tid in 0..hd {
                        let c = cos_tbl[tok * hd + tid];
                        let s = sin_tbl[tok * hd + tid];
                        if tid < half {
                            q[base + tid] = q0[tid] * c - q0[tid + half] * s;
                            k[base + tid] = k0[tid] * c - k0[tid + half] * s;
                        } else {
                            q[base + tid] = q0[tid] * c + q0[tid - half] * s;
                            k[base + tid] = k0[tid] * c + k0[tid - half] * s;
                        }
                    }
                }
            }

            let mut attn_out = vec![0.0f32; n * d];
            for tok in 0..n {
                for hi in 0..h {
                    let q_off = (tok * h + hi) * hd;
                    let mut scores = vec![0.0f32; n];
                    let mut max_s = f32::NEG_INFINITY;
                    for kt in 0..n {
                        let k_off = (kt * h + hi) * hd;
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += q[q_off + j] * k[k_off + j];
                        }
                        let s = dot * scale;
                        scores[kt] = s;
                        max_s = max_s.max(s);
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    for j in 0..hd {
                        let mut acc = 0.0f32;
                        for kt in 0..n {
                            acc += (scores[kt] / sum_e) * v[(kt * h + hi) * hd + j];
                        }
                        attn_out[q_off + j] = acc;
                    }
                }
            }
            let o = cpu_gemm_nt(&attn_out, &to_f32(&layer.o_proj), n, d, d);
            for idx in 0..n * d {
                hidden[idx] += o[idx];
            }

            let normed2 = cpu_rmsnorm(&hidden, &to_f32(&layer.ffn_norm), n, d, PIXTRAL_NORM_EPS);
            let gate = cpu_gemm_nt(&normed2, &to_f32(&layer.gate_proj), n, inter, d);
            let up = cpu_gemm_nt(&normed2, &to_f32(&layer.up_proj), n, inter, d);
            let mid: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let mlp = cpu_gemm_nt(&mid, &to_f32(&layer.down_proj), n, d, inter);
            for idx in 0..n * d {
                hidden[idx] += mlp[idx];
            }
        }

        let pnorm = cpu_rmsnorm(&hidden, &to_f32(&enc.proj_norm), n, d, cfg.text_rms_norm_eps);
        let pnorm_bf16: Vec<u16> = pnorm.iter().map(|&x| f32_to_bf16(x)).collect();
        let merged_in = unfold_patch_merge_bf16(&pnorm_bf16, grid_h, grid_w, d, m);
        let n_merged = merged_h * merged_w;
        let merged = cpu_gemm_nt(&to_f32(&merged_in), &to_f32(&enc.proj_merge), n_merged, d, d * m * m);
        let mut l1 = cpu_gemm_nt(&merged, &to_f32(&enc.proj_linear_1), n_merged, th, d);
        for v in &mut l1 {
            *v = cpu_gelu_erf(*v);
        }
        let l2 = cpu_gemm_nt(&l1, &to_f32(&enc.proj_linear_2), n_merged, th, th);
        l2.chunks_exact(th).map(|c| c.to_vec()).collect()
    }

    #[test]
    fn expand_and_resize_and_unfold_order() {
        let toks = expand_image_tokens(10, 2, 3);
        assert_eq!(toks, vec![10, 10, 10, 12, 10, 10, 10, 13]);

        let (th, tw, gh, gw, mh, mw) = pixtral_resize_dims(50, 70, 14, 2, 1024).unwrap();
        assert_eq!((mh, mw), (2, 3));
        assert_eq!((gh, gw), (4, 6));
        assert_eq!((th, tw), (56, 84));

        // Verifica ordem F.unfold [1, D, h, w] -> [merged_h*merged_w, D*m*m]
        // grid 2x2, D=2, m=2:
        // (0,0)=[1,10], (0,1)=[2,20], (1,0)=[3,30], (1,1)=[4,40]
        // Esperado: canal 0 [1,2,3,4], canal 1 [10,20,30,40]
        let src = vec![1u16, 10, 2, 20, 3, 30, 4, 40];
        let unfolded = unfold_patch_merge_bf16(&src, 2, 2, 2, 2);
        assert_eq!(unfolded, vec![1, 2, 3, 4, 10, 20, 30, 40]);
    }

    #[test]
    fn synthetic_ministral_vision_cuda_matches_cpu_reference() {
        let Ok(eng) = CudaEngine::new(0) else {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        };
        let d = 16usize;
        let inter = 32usize;
        let h = 2usize;
        let hd = 8usize;
        let p = 14usize;
        let m = 2usize;
        let th = 16usize;
        let cfg = MinistralVisionConfig {
            hidden_size: d,
            intermediate_size: inter,
            num_hidden_layers: 2,
            num_attention_heads: h,
            head_dim: hd,
            patch_size: p,
            image_size: 280,
            num_channels: 3,
            rope_theta: 10000.0,
            spatial_merge_size: m,
            image_token_index: IMAGE_TOKEN_ID,
            projector_hidden_act: "gelu".to_string(),
            multimodal_projector_bias: false,
            vision_feature_layer: -1,
            text_hidden_size: th,
            text_rms_norm_eps: 1e-5,
        };
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_bf16 = |scale: f32| -> u16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = (((seed >> 33) as f32) / (u32::MAX as f32 / 2.0)) - 1.0;
            f32_to_bf16(x * scale)
        };
        let mut vec_w = |n: usize, scale: f32| -> Vec<u16> { (0..n).map(|_| next_bf16(scale)).collect() };
        let ones = |n: usize| vec![f32_to_bf16(1.0); n];

        let enc = MinistralVisionEncoder {
            cfg: cfg.clone(),
            patch_conv: vec_w(d * 3 * p * p, 0.05),
            ln_pre: ones(d),
            layers: (0..cfg.num_hidden_layers)
                .map(|_| PixtralLayerWeights {
                    attn_norm: ones(d),
                    q_proj: vec_w(d * d, 0.15),
                    k_proj: vec_w(d * d, 0.15),
                    v_proj: vec_w(d * d, 0.15),
                    o_proj: vec_w(d * d, 0.15),
                    ffn_norm: ones(d),
                    gate_proj: vec_w(inter * d, 0.15),
                    up_proj: vec_w(inter * d, 0.15),
                    down_proj: vec_w(d * inter, 0.15),
                })
                .collect(),
            proj_norm: ones(d),
            proj_merge: vec_w(d * d * m * m, 0.1),
            proj_linear_1: vec_w(th * d, 0.15),
            proj_linear_2: vec_w(th * th, 0.15),
        };

        let img = image::RgbImage::from_fn(56, 28, |x, y| {
            image::Rgb([(x * 4) as u8, (y * 8) as u8, ((x + y) * 3) as u8])
        });
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();

        let (patches, gh, gw, mh, mw) = preprocess_image_bytes(&png_bytes, &cfg).unwrap();
        assert_eq!((gh, gw, mh, mw), (2, 4, 1, 2));

        let cpu_out = cpu_encode_reference(&enc, &patches, gh, gw, mh, mw);
        let (gpu_out, out_h, out_w) = enc.encode_image_bytes_with_grid(&eng, &png_bytes).unwrap();
        assert_eq!((out_h, out_w), (mh, mw));
        assert_eq!(gpu_out.len(), cpu_out.len());

        let mut max_abs = 0.0f32;
        for (row_g, row_c) in gpu_out.iter().zip(cpu_out.iter()) {
            assert_eq!(row_g.len(), th);
            for (&vg, &vc) in row_g.iter().zip(row_c.iter()) {
                let fg = bf16_to_f32(vg);
                assert!(fg.is_finite());
                max_abs = max_abs.max((fg - vc).abs());
            }
        }
        assert!(
            max_abs < 0.05,
            "Divergência máxima CUDA vs CPU referência excedeu tolerância BF16: {max_abs}"
        );
    }
}

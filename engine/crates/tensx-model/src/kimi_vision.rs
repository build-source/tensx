//! Codificador visual nativo para Kimi K2.6 (`MoonViT3d` + `PatchMergerMLP`).
//!
//! Os pesos ficam em RAM e cada bloco do ViT é transmitido sob demanda para a GPU
//! (~100 MiB de pico de VRAM), evitando disputar slots do cache LRU de especialistas MoE.

use crate::kimi::KimiVisionConfig;
use anyhow::{bail, ensure, Context, Result};
use image::imageops::FilterType;
use rayon::prelude::*;
use std::sync::Arc;
use tensx_cuda::kimi::KimiCudaKernels;
use tensx_cuda::{CuDevicePtr, CudaEngine};
use tensx_format::TensxBundle;

const VIT_MAX_PATCHES: usize = 1024; // máx. 1024 patches (256 tokens pós-merge 2x2)
const VIT_MIN_SIDE_PATCHES: usize = 2;
const VIT_NORM_EPS: f32 = 1e-5;
const VIT_ROPE_THETA: f64 = 10000.0;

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

fn read_bf16_vec(bundle: &TensxBundle, name: &str, expected_elems: usize) -> Result<Vec<u16>> {
    let raw = bundle
        .read_raw_bytes(name, false)
        .with_context(|| format!("Erro ao ler tensor visual '{name}'"))?;
    match raw.dtype.as_str() {
        "BF16" => {
            ensure!(
                raw.bytes.len() == expected_elems * 2,
                "Tamanho BF16 inválido em '{name}': esperado {} bytes, obtido {}",
                expected_elems * 2,
                raw.bytes.len()
            );
            Ok(raw
                .bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect())
        }
        "F32" => {
            ensure!(
                raw.bytes.len() == expected_elems * 4,
                "Tamanho F32 inválido em '{name}': esperado {} bytes, obtido {}",
                expected_elems * 4,
                raw.bytes.len()
            );
            Ok(raw
                .bytes
                .chunks_exact(4)
                .map(|b| f32_to_bf16(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                .collect())
        }
        other => bail!("Dtype não suportado em '{name}': {other}"),
    }
}

fn read_optional_bf16_vec(
    bundle: &TensxBundle,
    name: &str,
    expected_elems: usize,
) -> Result<Option<Vec<u16>>> {
    if bundle.segment(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_bf16_vec(bundle, name, expected_elems)?))
}

fn read_f32_vec(bundle: &TensxBundle, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
    let raw = bundle
        .read_raw_bytes(name, false)
        .with_context(|| format!("Erro ao ler tensor visual '{name}'"))?;
    match raw.dtype.as_str() {
        "BF16" => {
            ensure!(
                raw.bytes.len() == expected_elems * 2,
                "Tamanho BF16 inválido em '{name}'"
            );
            Ok(raw
                .bytes
                .chunks_exact(2)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect())
        }
        "F32" => {
            ensure!(
                raw.bytes.len() == expected_elems * 4,
                "Tamanho F32 inválido em '{name}'"
            );
            Ok(raw
                .bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        }
        other => bail!("Dtype não suportado em '{name}': {other}"),
    }
}

fn u16_slice_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

/// Redimensiona dimensões `(h, w)` para múltiplos de `patch_size * merge_kernel`,
/// respeitando `max_patches`.
pub fn compute_resized_dims(
    h: usize,
    w: usize,
    patch_size: usize,
    merge_h: usize,
    merge_w: usize,
    max_patches: usize,
) -> Result<(usize, usize)> {
    ensure!(
        h > 0 && w > 0 && patch_size > 0 && merge_h > 0 && merge_w > 0 && max_patches > 0,
        "Dimensões de imagem ou patch inválidas"
    );
    let step_h = patch_size * merge_h;
    let step_w = patch_size * merge_w;
    let mut target_h = ((h + step_h / 2) / step_h).max(1) * step_h;
    let mut target_w = ((w + step_w / 2) / step_w).max(1) * step_w;

    let patches = (target_h / patch_size) * (target_w / patch_size);
    if patches > max_patches {
        let scale = (max_patches as f64 / patches as f64).sqrt();
        let nh = ((target_h as f64 * scale / step_h as f64).floor() as usize).max(1);
        let nw = ((target_w as f64 * scale / step_w as f64).floor() as usize).max(1);
        target_h = nh * step_h;
        target_w = nw * step_w;
        while (target_h / patch_size) * (target_w / patch_size) > max_patches {
            if target_h >= target_w && target_h > step_h {
                target_h -= step_h;
            } else if target_w > step_w {
                target_w -= step_w;
            } else {
                break;
            }
        }
    }
    let min_h = VIT_MIN_SIDE_PATCHES.max(merge_h) * patch_size;
    let min_w = VIT_MIN_SIDE_PATCHES.max(merge_w) * patch_size;
    if target_h < min_h {
        target_h = ((min_h + step_h - 1) / step_h) * step_h;
    }
    if target_w < min_w {
        target_w = ((min_w + step_w - 1) / step_w) * step_w;
    }
    Ok((target_h, target_w))
}

/// Interpolação bilinear 2D de `pos_emb [src_h, src_w, dim]` para `[dst_h, dst_w, dim]`.
/// (Aproxima `Learnable2DInterpPosEmbDivided_fixed` sem exigir CUDA/PyTorch.)
pub fn interpolate_pos_emb_2d(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    dim: usize,
) -> Vec<f32> {
    if src_h == dst_h && src_w == dst_w {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dst_h * dst_w * dim];
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * (src_h as f32 / dst_h as f32) - 0.5)
            .clamp(0.0, (src_h.saturating_sub(1)) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * (src_w as f32 / dst_w as f32) - 0.5)
                .clamp(0.0, (src_w.saturating_sub(1)) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;

            let w00 = (1.0 - fy) * (1.0 - fx);
            let w01 = (1.0 - fy) * fx;
            let w10 = fy * (1.0 - fx);
            let w11 = fy * fx;

            let i00 = (y0 * src_w + x0) * dim;
            let i01 = (y0 * src_w + x1) * dim;
            let i10 = (y1 * src_w + x0) * dim;
            let i11 = (y1 * src_w + x1) * dim;
            let o = (dy * dst_w + dx) * dim;
            for d in 0..dim {
                out[o + d] =
                    w00 * src[i00 + d] + w01 * src[i01 + d] + w10 * src[i10 + d] + w11 * src[i11 + d];
            }
        }
    }
    out
}

/// Constrói tabelas 2D RoPE `(cos_tbl, sin_tbl)` de forma `[grid_h * grid_w, head_dim / 2]`
/// seguindo exatamente `modeling_kimi_k25.py::Rope2DPosEmbRepeated._precompute_freqs_cis`.
pub fn build_rope_2d_tables(grid_h: usize, grid_w: usize, head_dim: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        head_dim > 0 && head_dim % 4 == 0,
        "head_dim do ViT ({head_dim}) deve ser múltiplo de 4"
    );
    let quarter = head_dim / 4;
    let half = head_dim / 2;
    let seq_len = grid_h * grid_w;
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| (1.0 / VIT_ROPE_THETA.powf((4 * i) as f64 / head_dim as f64)) as f32)
        .collect();
    let mut cos_tbl = vec![0.0f32; seq_len * half];
    let mut sin_tbl = vec![0.0f32; seq_len * half];
    for y in 0..grid_h {
        for x in 0..grid_w {
            let row = (y * grid_w + x) * half;
            for i in 0..quarter {
                // modeling_kimi_k25.py concatena [x_cis, y_cis] -> 2*i = x, 2*i+1 = y
                let (xs, xc) = (x as f32 * freqs[i]).sin_cos();
                let (ys, yc) = (y as f32 * freqs[i]).sin_cos();
                cos_tbl[row + 2 * i] = xc;
                sin_tbl[row + 2 * i] = xs;
                cos_tbl[row + 2 * i + 1] = yc;
                sin_tbl[row + 2 * i + 1] = ys;
            }
        }
    }
    Ok((cos_tbl, sin_tbl))
}

/// Reorganiza patches `[grid_h * grid_w, dim]` em blocos de merge `kh x kw`
/// (`tpool_patch_merger` com `t = 1`), retornando `[merged_h * merged_w, kh * kw, dim]`.
pub fn patch_merge_2d<T: Copy>(
    x: &[T],
    grid_h: usize,
    grid_w: usize,
    dim: usize,
    kh: usize,
    kw: usize,
) -> Result<(Vec<T>, usize, usize)> {
    ensure!(
        grid_h > 0 && grid_w > 0 && grid_h % kh == 0 && grid_w % kw == 0,
        "Grade {grid_h}x{grid_w} não é divisível pelo kernel {kh}x{kw}"
    );
    ensure!(x.len() == grid_h * grid_w * dim, "Tamanho de tensor inválido no patch_merge_2d");
    let mh = grid_h / kh;
    let mw = grid_w / kw;
    let mut out = Vec::with_capacity(x.len());
    for by in 0..mh {
        for bx in 0..mw {
            for ky in 0..kh {
                for kx in 0..kw {
                    let y = by * kh + ky;
                    let xx = bx * kw + kx;
                    let start = (y * grid_w + xx) * dim;
                    out.extend_from_slice(&x[start..start + dim]);
                }
            }
        }
    }
    Ok((out, mh, mw))
}

fn add_bias_inplace_bf16(x: &mut [u16], bias: &[u16], dim: usize) {
    for row in x.chunks_exact_mut(dim) {
        for (v, &b) in row.iter_mut().zip(bias) {
            *v = f32_to_bf16(bf16_to_f32(*v) + bf16_to_f32(b));
        }
    }
}

/// Função erro `erf(x)` em FP32 via aproximação racional Abramowitz & Stegun 7.1.26
/// (erro máximo absoluto < 1.5e-7 em toda a reta real).
#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    (sign * y) as f32
}

/// GELU exato (`torch.nn.GELU(approximate='none')`), usado em `PatchMergerMLP`.
#[inline]
fn gelu_exact_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_exact_inplace_bf16(x: &mut [u16]) {
    x.par_iter_mut().for_each(|v| {
        *v = f32_to_bf16(gelu_exact_f32(bf16_to_f32(*v)));
    });
}

struct VitBlockWeights {
    norm0_w: Vec<u16>,
    norm0_b: Option<Vec<u16>>,
    wqkv_w: Vec<u16>,
    wqkv_b: Option<Vec<u16>>,
    wo_w: Vec<u16>,
    wo_b: Option<Vec<u16>>,
    norm1_w: Vec<u16>,
    norm1_b: Option<Vec<u16>>,
    fc0_w: Vec<u16>,
    fc0_b: Option<Vec<u16>>,
    fc1_w: Vec<u16>,
    fc1_b: Option<Vec<u16>>,
}

pub struct KimiVisionEncoder {
    cfg: KimiVisionConfig,
    text_hidden_size: usize,
    kernels: KimiCudaKernels,
    patch_proj_w: Vec<f32>, // [vt_hidden, 3 * patch * patch] (CHW order)
    patch_proj_b: Option<Vec<f32>>,
    pos_emb_w: Vec<f32>,    // [init_h, init_w, vt_hidden]
    blocks: Vec<VitBlockWeights>,
    final_ln_w: Vec<u16>,
    final_ln_b: Option<Vec<u16>>,
    proj_pre_norm_w: Vec<u16>,
    proj_pre_norm_b: Option<Vec<u16>>,
    proj_0_w: Vec<u16>,
    proj_0_b: Option<Vec<u16>>,
    proj_2_w: Vec<u16>,
    proj_2_b: Option<Vec<u16>>,
    eng: Arc<CudaEngine>,
}

impl KimiVisionEncoder {
    /// Tenta carregar o codificador visual caso `vision_tower.patch_embed.proj.weight` exista no pacote.
    /// Retorna `Ok(None)` para pacotes somente-texto.
    pub fn try_load(
        bundle: &TensxBundle,
        eng: &Arc<CudaEngine>,
        cfg: &KimiVisionConfig,
        text_hidden_size: usize,
    ) -> Result<Option<Self>> {
        let probe = "vision_tower.patch_embed.proj.weight";
        if bundle.segment(probe).is_none() {
            return Ok(None);
        }

        let kernels = KimiCudaKernels::load(eng)?;
        let d = cfg.vt_hidden_size;
        let inter = cfg.vt_intermediate_size;
        let p = cfg.patch_size;
        let kh = cfg.merge_kernel_size[0];
        let kw = cfg.merge_kernel_size[1];
        let patch_dim = 3 * p * p;
        let mm_d = cfg.mm_hidden_size;
        let merged_dim = mm_d * kh * kw;

        let patch_proj_w = read_f32_vec(bundle, probe, d * patch_dim)?;
        let patch_proj_b = if bundle.segment("vision_tower.patch_embed.proj.bias").is_some() {
            Some(read_f32_vec(bundle, "vision_tower.patch_embed.proj.bias", d)?)
        } else {
            None
        };
        let pos_emb_w = read_f32_vec(
            bundle,
            "vision_tower.patch_embed.pos_emb.weight",
            cfg.init_pos_emb_height * cfg.init_pos_emb_width * d,
        )?;

        let mut blocks = Vec::with_capacity(cfg.vt_num_hidden_layers);
        for i in 0..cfg.vt_num_hidden_layers {
            let bp = format!("vision_tower.encoder.blocks.{i}");
            blocks.push(VitBlockWeights {
                norm0_w: read_bf16_vec(bundle, &format!("{bp}.norm0.weight"), d)?,
                norm0_b: read_optional_bf16_vec(bundle, &format!("{bp}.norm0.bias"), d)?,
                wqkv_w: read_bf16_vec(bundle, &format!("{bp}.wqkv.weight"), 3 * d * d)?,
                wqkv_b: read_optional_bf16_vec(bundle, &format!("{bp}.wqkv.bias"), 3 * d)?,
                wo_w: read_bf16_vec(bundle, &format!("{bp}.wo.weight"), d * d)?,
                wo_b: read_optional_bf16_vec(bundle, &format!("{bp}.wo.bias"), d)?,
                norm1_w: read_bf16_vec(bundle, &format!("{bp}.norm1.weight"), d)?,
                norm1_b: read_optional_bf16_vec(bundle, &format!("{bp}.norm1.bias"), d)?,
                fc0_w: read_bf16_vec(bundle, &format!("{bp}.mlp.fc0.weight"), inter * d)?,
                fc0_b: read_optional_bf16_vec(bundle, &format!("{bp}.mlp.fc0.bias"), inter)?,
                fc1_w: read_bf16_vec(bundle, &format!("{bp}.mlp.fc1.weight"), d * inter)?,
                fc1_b: read_optional_bf16_vec(bundle, &format!("{bp}.mlp.fc1.bias"), d)?,
            });
        }

        let final_ln_w = read_bf16_vec(bundle, "vision_tower.encoder.final_layernorm.weight", d)?;
        let final_ln_b =
            read_optional_bf16_vec(bundle, "vision_tower.encoder.final_layernorm.bias", d)?;

        let proj_pre_norm_w = read_bf16_vec(bundle, "mm_projector.pre_norm.weight", mm_d)?;
        let proj_pre_norm_b = read_optional_bf16_vec(bundle, "mm_projector.pre_norm.bias", mm_d)?;
        let proj_0_w = read_bf16_vec(bundle, "mm_projector.proj.0.weight", merged_dim * merged_dim)?;
        let proj_0_b =
            read_optional_bf16_vec(bundle, "mm_projector.proj.0.bias", merged_dim)?;
        let proj_2_w =
            read_bf16_vec(bundle, "mm_projector.proj.2.weight", text_hidden_size * merged_dim)?;
        let proj_2_b =
            read_optional_bf16_vec(bundle, "mm_projector.proj.2.bias", text_hidden_size)?;

        Ok(Some(Self {
            cfg: cfg.clone(),
            text_hidden_size,
            kernels,
            patch_proj_w,
            patch_proj_b,
            pos_emb_w,
            blocks,
            final_ln_w,
            final_ln_b,
            proj_pre_norm_w,
            proj_pre_norm_b,
            proj_0_w,
            proj_0_b,
            proj_2_w,
            proj_2_b,
            eng: Arc::clone(eng),
        }))
    }

    /// Codifica bytes de imagem (PNG/JPEG/WebP) em `(embeddings, merged_h, merged_w)`.
    pub fn encode_image_bytes_with_grid(
        &self,
        img_bytes: &[u8],
    ) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        self.eng.bind_current_thread()?;
        let dyn_img = image::load_from_memory(img_bytes)
            .context("Formato de imagem não suportado (use PNG/JPEG/WebP)")?;
        let rgb = dyn_img.to_rgb8();
        let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);

        let p = self.cfg.patch_size;
        let kh = self.cfg.merge_kernel_size[0];
        let kw = self.cfg.merge_kernel_size[1];
        let d = self.cfg.vt_hidden_size;
        let inter = self.cfg.vt_intermediate_size;
        let n_heads = self.cfg.vt_num_attention_heads;
        let head_dim = d / n_heads;

        let (target_h, target_w) =
            compute_resized_dims(orig_h, orig_w, p, kh, kw, VIT_MAX_PATCHES)?;
        let resized = if target_h == orig_h && target_w == orig_w {
            rgb
        } else {
            image::imageops::resize(&rgb, target_w as u32, target_h as u32, FilterType::CatmullRom)
        };

        let grid_h = target_h / p;
        let grid_w = target_w / p;
        let seq_len = grid_h * grid_w;
        let patch_dim = 3 * p * p;

        // 1. Extração e projeção dos patches em ordem CHW com normalização mean=0.5, std=0.5.
        let raw = resized.as_raw();
        let pos_interp = interpolate_pos_emb_2d(
            &self.pos_emb_w,
            self.cfg.init_pos_emb_height,
            self.cfg.init_pos_emb_width,
            grid_h,
            grid_w,
            d,
        );

        let mut hidden_bf16 = vec![0u16; seq_len * d];
        hidden_bf16
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(s, out_row)| {
                let gy = s / grid_w;
                let gx = s % grid_w;
                let mut patch = vec![0.0f32; patch_dim];
                for c in 0..3 {
                    for py in 0..p {
                        let iy = gy * p + py;
                        for px in 0..p {
                            let ix = gx * p + px;
                            let v = raw[(iy * target_w + ix) * 3 + c] as f32 / 255.0;
                            patch[c * p * p + py * p + px] = (v - 0.5) / 0.5;
                        }
                    }
                }
                let pos_off = s * d;
                for od in 0..d {
                    let wrow = &self.patch_proj_w[od * patch_dim..(od + 1) * patch_dim];
                    let mut sum = self.patch_proj_b.as_ref().map_or(0.0, |b| b[od]);
                    for k in 0..patch_dim {
                        sum += patch[k] * wrow[k];
                    }
                    out_row[od] = f32_to_bf16(sum + pos_interp[pos_off + od]);
                }
            });

        // 2. Tabelas 2D RoPE na GPU.
        let (cos_tbl, sin_tbl) = build_rope_2d_tables(grid_h, grid_w, head_dim)?;
        let d_cos = self.eng.upload_bytes(f32_slice_as_bytes(&cos_tbl))?;
        let d_sin = self.eng.upload_bytes(f32_slice_as_bytes(&sin_tbl))?;

        let mut d_hidden = self.eng.upload_bytes(u16_slice_as_bytes(&hidden_bf16))?;
        let d_norm = self.eng.alloc(seq_len * d * 2)?;
        let d_qkv = self.eng.alloc(seq_len * 3 * d * 2)?;
        let d_attn_out = self.eng.alloc(seq_len * d * 2)?;
        let d_proj_out = self.eng.alloc(seq_len * d * 2)?;
        let d_mlp_mid = self.eng.alloc(seq_len * inter * 2)?;
        let d_q_head = self.eng.alloc(seq_len * n_heads * head_dim * 2)?;
        let d_k_head = self.eng.alloc(seq_len * n_heads * head_dim * 2)?;

        let attn_scale = (head_dim as f32).sqrt().recip();

        // 3. Executa cada bloco do encoder ViT com streaming de pesos por bloco.
        for blk in &self.blocks {
            let d_n0w = self.eng.upload_bytes(u16_slice_as_bytes(&blk.norm0_w))?;
            let d_n0b = blk
                .norm0_b
                .as_deref()
                .map(|b| self.eng.upload_bytes(u16_slice_as_bytes(b)))
                .transpose()?;
            self.kernels.layernorm_bf16(
                &self.eng,
                d_hidden.ptr,
                d_n0w.ptr,
                d_n0b.as_ref().map(|b| b.ptr),
                d_norm.ptr,
                seq_len,
                d,
                VIT_NORM_EPS,
            )?;

            let d_wqkv = self.eng.upload_bytes(u16_slice_as_bytes(&blk.wqkv_w))?;
            self.eng.bf16_gemm_nt(
                d_norm.ptr,
                d_wqkv.ptr,
                d_qkv.ptr,
                seq_len as i32,
                (3 * d) as i32,
                d as i32,
            )?;
            let mut qkv = self.eng.download_u16(&d_qkv, seq_len * 3 * d)?;
            if let Some(ref b) = blk.wqkv_b {
                add_bias_inplace_bf16(&mut qkv, b, 3 * d);
            }

            // Separa Q, K, V [seq_len, n_heads, head_dim] e aplica 2D RoPE em Q e K na GPU.
            let mut q = vec![0u16; seq_len * d];
            let mut k = vec![0u16; seq_len * d];
            let mut v = vec![0u16; seq_len * d];
            for s in 0..seq_len {
                let src = &qkv[s * 3 * d..(s + 1) * 3 * d];
                q[s * d..(s + 1) * d].copy_from_slice(&src[0..d]);
                k[s * d..(s + 1) * d].copy_from_slice(&src[d..2 * d]);
                v[s * d..(s + 1) * d].copy_from_slice(&src[2 * d..3 * d]);
            }
            self.eng.upload_bytes_range(d_q_head.ptr, u16_slice_as_bytes(&q))?;
            self.eng.upload_bytes_range(d_k_head.ptr, u16_slice_as_bytes(&k))?;
            self.kernels.vit_rope_2d_bf16(
                &self.eng,
                d_q_head.ptr,
                d_cos.ptr,
                d_sin.ptr,
                seq_len,
                n_heads,
                head_dim,
            )?;
            self.kernels.vit_rope_2d_bf16(
                &self.eng,
                d_k_head.ptr,
                d_cos.ptr,
                d_sin.ptr,
                seq_len,
                n_heads,
                head_dim,
            )?;
            let q_rot = self.eng.download_u16(&d_q_head, seq_len * d)?;
            let k_rot = self.eng.download_u16(&d_k_head, seq_len * d)?;

            // Atenção bidirecional exata em FP32 por cabeça (paralela em CPU).
            let attn_heads: Vec<Vec<u16>> = (0..n_heads)
                .into_par_iter()
                .map(|h| {
                    let mut out_h = vec![0u16; seq_len * head_dim];
                    let mut scores = vec![0.0f32; seq_len];
                    for sq in 0..seq_len {
                        let q_off = sq * d + h * head_dim;
                        let mut max_s = f32::NEG_INFINITY;
                        for sk in 0..seq_len {
                            let k_off = sk * d + h * head_dim;
                            let mut dot = 0.0f32;
                            for i in 0..head_dim {
                                dot += bf16_to_f32(q_rot[q_off + i]) * bf16_to_f32(k_rot[k_off + i]);
                            }
                            let sc = dot * attn_scale;
                            scores[sk] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for sc in &mut scores {
                            let e = (*sc - max_s).exp();
                            *sc = e;
                            sum_e += e;
                        }
                        let inv_e = 1.0 / sum_e;
                        for i in 0..head_dim {
                            let mut acc = 0.0f32;
                            for sk in 0..seq_len {
                                let v_off = sk * d + h * head_dim + i;
                                acc += scores[sk] * bf16_to_f32(v[v_off]);
                            }
                            out_h[sq * head_dim + i] = f32_to_bf16(acc * inv_e);
                        }
                    }
                    out_h
                })
                .collect();

            let mut attn_flat = vec![0u16; seq_len * d];
            for (h, out_h) in attn_heads.into_iter().enumerate() {
                for s in 0..seq_len {
                    attn_flat[s * d + h * head_dim..s * d + (h + 1) * head_dim]
                        .copy_from_slice(&out_h[s * head_dim..(s + 1) * head_dim]);
                }
            }
            self.eng.upload_bytes_range(d_attn_out.ptr, u16_slice_as_bytes(&attn_flat))?;
            self.eng.sync()?;

            let d_wo = self.eng.upload_bytes(u16_slice_as_bytes(&blk.wo_w))?;
            self.eng.bf16_gemm_nt(
                d_attn_out.ptr,
                d_wo.ptr,
                d_proj_out.ptr,
                seq_len as i32,
                d as i32,
                d as i32,
            )?;
            if let Some(ref b) = blk.wo_b {
                let mut tmp = self.eng.download_u16(&d_proj_out, seq_len * d)?;
                add_bias_inplace_bf16(&mut tmp, b, d);
                self.eng.upload_bytes_range(d_proj_out.ptr, u16_slice_as_bytes(&tmp))?;
                self.eng.sync()?;
            }
            self.kernels
                .residual_add_bf16(&self.eng, d_hidden.ptr, d_proj_out.ptr, seq_len * d)?;

            // norm1 -> MLP (fc0 -> GELUTanh -> fc1) + residual
            let d_n1w = self.eng.upload_bytes(u16_slice_as_bytes(&blk.norm1_w))?;
            let d_n1b = blk
                .norm1_b
                .as_deref()
                .map(|b| self.eng.upload_bytes(u16_slice_as_bytes(b)))
                .transpose()?;
            self.kernels.layernorm_bf16(
                &self.eng,
                d_hidden.ptr,
                d_n1w.ptr,
                d_n1b.as_ref().map(|b| b.ptr),
                d_norm.ptr,
                seq_len,
                d,
                VIT_NORM_EPS,
            )?;

            let d_fc0 = self.eng.upload_bytes(u16_slice_as_bytes(&blk.fc0_w))?;
            self.eng.bf16_gemm_nt(
                d_norm.ptr,
                d_fc0.ptr,
                d_mlp_mid.ptr,
                seq_len as i32,
                inter as i32,
                d as i32,
            )?;
            if let Some(ref b) = blk.fc0_b {
                let mut tmp = self.eng.download_u16(&d_mlp_mid, seq_len * inter)?;
                add_bias_inplace_bf16(&mut tmp, b, inter);
                self.eng.upload_bytes_range(d_mlp_mid.ptr, u16_slice_as_bytes(&tmp))?;
                self.eng.sync()?;
            }
            self.kernels.gelu_tanh_bf16(&self.eng, d_mlp_mid.ptr, seq_len * inter)?;

            let d_fc1 = self.eng.upload_bytes(u16_slice_as_bytes(&blk.fc1_w))?;
            self.eng.bf16_gemm_nt(
                d_mlp_mid.ptr,
                d_fc1.ptr,
                d_proj_out.ptr,
                seq_len as i32,
                d as i32,
                inter as i32,
            )?;
            if let Some(ref b) = blk.fc1_b {
                let mut tmp = self.eng.download_u16(&d_proj_out, seq_len * d)?;
                add_bias_inplace_bf16(&mut tmp, b, d);
                self.eng.upload_bytes_range(d_proj_out.ptr, u16_slice_as_bytes(&tmp))?;
                self.eng.sync()?;
            }
            self.kernels
                .residual_add_bf16(&self.eng, d_hidden.ptr, d_proj_out.ptr, seq_len * d)?;
        }

        // 4. final_layernorm
        let d_flnw = self.eng.upload_bytes(u16_slice_as_bytes(&self.final_ln_w))?;
        let d_flnb = self
            .final_ln_b
            .as_deref()
            .map(|b| self.eng.upload_bytes(u16_slice_as_bytes(b)))
            .transpose()?;
        self.kernels.layernorm_bf16(
            &self.eng,
            d_hidden.ptr,
            d_flnw.ptr,
            d_flnb.as_ref().map(|b| b.ptr),
            d_norm.ptr,
            seq_len,
            d,
            VIT_NORM_EPS,
        )?;
        let encoded = self.eng.download_u16(&d_norm, seq_len * d)?;

        // 5. tpool_patch_merger + PatchMergerMLP (pre_norm em mm_hidden_size antes de achatar!).
        let (merged_tokens, merged_h, merged_w) =
            patch_merge_2d(&encoded, grid_h, grid_w, d, kh, kw)?;
        let n_merged = merged_h * merged_w;
        let mm_d = self.cfg.mm_hidden_size;
        let merged_dim = mm_d * kh * kw;

        let d_pre_in = self.eng.upload_bytes(u16_slice_as_bytes(&merged_tokens))?;
        let d_pre_out = self.eng.alloc(merged_tokens.len() * 2)?;
        let d_pnw = self.eng.upload_bytes(u16_slice_as_bytes(&self.proj_pre_norm_w))?;
        let d_pnb = self
            .proj_pre_norm_b
            .as_deref()
            .map(|b| self.eng.upload_bytes(u16_slice_as_bytes(b)))
            .transpose()?;
        self.kernels.layernorm_bf16(
            &self.eng,
            d_pre_in.ptr,
            d_pnw.ptr,
            d_pnb.as_ref().map(|b| b.ptr),
            d_pre_out.ptr,
            n_merged * kh * kw,
            mm_d,
            self.cfg.projector_ln_eps,
        )?;

        let d_p0w = self.eng.upload_bytes(u16_slice_as_bytes(&self.proj_0_w))?;
        let d_p0_out = self.eng.alloc(n_merged * merged_dim * 2)?;
        self.eng.bf16_gemm_nt(
            d_pre_out.ptr,
            d_p0w.ptr,
            d_p0_out.ptr,
            n_merged as i32,
            merged_dim as i32,
            merged_dim as i32,
        )?;
        let mut p0_tmp = self.eng.download_u16(&d_p0_out, n_merged * merged_dim)?;
        if let Some(ref b) = self.proj_0_b {
            add_bias_inplace_bf16(&mut p0_tmp, b, merged_dim);
        }
        // modeling_kimi_k25.py:747 usa nn.GELU() exato no PatchMergerMLP (diferente do PytorchGELUTanh do ViT).
        gelu_exact_inplace_bf16(&mut p0_tmp);
        self.eng.upload_bytes_range(d_p0_out.ptr, u16_slice_as_bytes(&p0_tmp))?;
        self.eng.sync()?;

        let d_p2w = self.eng.upload_bytes(u16_slice_as_bytes(&self.proj_2_w))?;
        let d_p2_out = self.eng.alloc(n_merged * self.text_hidden_size * 2)?;
        self.eng.bf16_gemm_nt(
            d_p0_out.ptr,
            d_p2w.ptr,
            d_p2_out.ptr,
            n_merged as i32,
            self.text_hidden_size as i32,
            merged_dim as i32,
        )?;
        let mut final_flat = self
            .eng
            .download_u16(&d_p2_out, n_merged * self.text_hidden_size)?;
        if let Some(ref b) = self.proj_2_b {
            add_bias_inplace_bf16(&mut final_flat, b, self.text_hidden_size);
        }

        // Mantém d_hidden explicitamente vivo até o fim do uso dos buffers.
        let _ = d_hidden.ptr as CuDevicePtr;
        let _ = &mut d_hidden;

        let rows: Vec<Vec<u16>> = final_flat
            .chunks_exact(self.text_hidden_size)
            .map(|r| r.to_vec())
            .collect();
        Ok((rows, merged_h, merged_w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_respects_patch_merge_multiples_and_max_patches() {
        let (h, w) = compute_resized_dims(280, 560, 14, 2, 2, 1024).unwrap();
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 14) * (w / 14) <= 1024);

        let (h2, w2) = compute_resized_dims(4096, 4096, 14, 2, 2, 256).unwrap();
        assert_eq!(h2 % 28, 0);
        assert_eq!(w2 % 28, 0);
        assert!((h2 / 14) * (w2 / 14) <= 256);
    }

    #[test]
    fn rope_2d_matches_x_then_y_interleaving() {
        let (cos_tbl, sin_tbl) = build_rope_2d_tables(2, 3, 8).unwrap();
        assert_eq!(cos_tbl.len(), 6 * 4);
        assert_eq!(sin_tbl.len(), 6 * 4);
        // Posição (y=0, x=0): todos ângulos são 0 -> cos=1, sin=0
        assert_eq!(&cos_tbl[0..4], &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(&sin_tbl[0..4], &[0.0, 0.0, 0.0, 0.0]);
        // Posição (y=0, x=1): par 0 gira por x=1, par 1 permanece 0 (y=0)
        let row_01 = &sin_tbl[4..8];
        assert!((row_01[0] - 1.0f32.sin()).abs() < 1e-6);
        assert!(row_01[1].abs() < 1e-6);
        // Posição (y=1, x=0): par 0 permanece 0 (x=0), par 1 gira por y=1
        let row_10 = &sin_tbl[3 * 4..3 * 4 + 4];
        assert!(row_10[0].abs() < 1e-6);
        assert!((row_10[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn patch_merge_2x2_orders_subpatches_correctly() {
        // Grade 4x4, dim=1, valores 0..16
        let input: Vec<u32> = (0..16).collect();
        let (merged, mh, mw) = patch_merge_2d(&input, 4, 4, 1, 2, 2).unwrap();
        assert_eq!((mh, mw), (2, 2));
        assert_eq!(
            merged,
            vec![
                0, 1, 4, 5, // bloco (0,0)
                2, 3, 6, 7, // bloco (0,1)
                8, 9, 12, 13, // bloco (1,0)
                10, 11, 14, 15, // bloco (1,1)
            ]
        );
    }

    #[test]
    fn pos_emb_interpolation_preserves_corners() {
        let src = vec![0.0f32, 1.0, 2.0, 3.0]; // 2x2x1
        let same = interpolate_pos_emb_2d(&src, 2, 2, 2, 2, 1);
        assert_eq!(same, src);
        let up = interpolate_pos_emb_2d(&src, 2, 2, 4, 4, 1);
        assert_eq!(up.len(), 16);
        assert!((up[0] - 0.0).abs() < 1e-6);
        assert!((up[15] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn exact_gelu_matches_reference_values() {
        assert!(gelu_exact_f32(0.0).abs() < 1e-7);
        // Phi(1) = 0.84134475 -> GELU(1.0) = 0.84134475
        let g1 = gelu_exact_f32(1.0);
        assert!((g1 - 0.84134475).abs() < 1e-6, "gelu(1.0) = {g1}");
        // Phi(-1) = 0.15865525 -> GELU(-1.0) = -0.15865525
        let gn1 = gelu_exact_f32(-1.0);
        assert!((gn1 - (-0.15865525)).abs() < 1e-6, "gelu(-1.0) = {gn1}");
        // Phi(2) = 0.97724987 -> GELU(2.0) = 1.95449974
        let g2 = gelu_exact_f32(2.0);
        assert!((g2 - 1.95449974).abs() < 1e-5, "gelu(2.0) = {g2}");
        // Confirms exact GELU is distinct from tanh approximation near x=1.5
        let x = 1.5f32;
        let k = (2.0f32 / std::f32::consts::PI).sqrt();
        let g_tanh = 0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh());
        assert!((gelu_exact_f32(x) - g_tanh).abs() > 1e-4);
    }

    #[test]
    fn synthetic_kimi_vision_cuda_encodes_image() {
        let Ok(eng) = CudaEngine::new(0) else {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        };
        use image::{ImageBuffer, ImageFormat, Rgb};
        use serde_json::json;
        use std::fs;
        use std::io::Cursor;
        use tensx_format::compiler::compile_model;

        let pid = std::process::id();
        let root_dir = std::env::temp_dir().join(format!("tensx_kimi_vision_{pid}"));
        let src_dir = root_dir.join("src");
        let bundle_path = root_dir.join("vision.tensx");
        let _ = fs::remove_dir_all(&root_dir);
        fs::create_dir_all(&src_dir).unwrap();

        let p = 4usize;
        let kh = 2usize;
        let kw = 2usize;
        let d = 16usize;
        let inter = 32usize;
        let n_heads = 2usize;
        let init_h = 4usize;
        let init_w = 4usize;
        let text_h = 32usize;
        let merged_d = d * kh * kw;

        let vc = KimiVisionConfig {
            init_pos_emb_height: init_h,
            init_pos_emb_width: init_w,
            init_pos_emb_time: 1,
            merge_kernel_size: [kh, kw],
            mm_hidden_size: d,
            patch_size: p,
            projector_ln_eps: 1e-5,
            text_hidden_size: text_h,
            vt_hidden_size: d,
            vt_intermediate_size: inter,
            vt_num_attention_heads: n_heads,
            vt_num_hidden_layers: 1,
        };

        let cfg = json!({
            "model_type": "kimi_k25",
            "vision_config": {
                "init_pos_emb_height": init_h,
                "init_pos_emb_width": init_w,
                "init_pos_emb_time": 1,
                "merge_kernel_size": [kh, kw],
                "mm_hidden_size": d,
                "patch_size": p,
                "projector_ln_eps": 1e-5,
                "text_hidden_size": text_h,
                "vt_hidden_size": d,
                "vt_intermediate_size": inter,
                "vt_num_attention_heads": n_heads,
                "vt_num_hidden_layers": 1
            }
        });
        fs::write(src_dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let next_f32 = |s: &mut u64, scale: f32| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*s >> 33) as f32) / (u32::MAX as f32 / 2.0);
            (u - 1.0) * scale
        };
        let mk_bf16 = |s: &mut u64, n: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&f32_to_bf16(next_f32(s, scale)).to_le_bytes());
            }
            out
        };
        let mk_f32 = |s: &mut u64, n: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&next_f32(s, scale).to_le_bytes());
            }
            out
        };
        let mk_ones_bf16 = |n: usize| -> Vec<u8> {
            let one = f32_to_bf16(1.0).to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&one);
            }
            out
        };

        let patch_dim = 3 * p * p;
        let bp = "vision_tower.encoder.blocks.0";
        let tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
            (
                "vision_tower.patch_embed.proj.weight".into(),
                "F32",
                vec![d, 3, p, p],
                mk_f32(&mut seed, d * patch_dim, 0.05),
            ),
            (
                "vision_tower.patch_embed.proj.bias".into(),
                "F32",
                vec![d],
                mk_f32(&mut seed, d, 0.01),
            ),
            (
                "vision_tower.patch_embed.pos_emb.weight".into(),
                "F32",
                vec![init_h, init_w, d],
                mk_f32(&mut seed, init_h * init_w * d, 0.02),
            ),
            (format!("{bp}.norm0.weight"), "BF16", vec![d], mk_ones_bf16(d)),
            (format!("{bp}.norm0.bias"), "BF16", vec![d], mk_bf16(&mut seed, d, 0.01)),
            (format!("{bp}.wqkv.weight"), "BF16", vec![3 * d, d], mk_bf16(&mut seed, 3 * d * d, 0.05)),
            (format!("{bp}.wqkv.bias"), "BF16", vec![3 * d], mk_bf16(&mut seed, 3 * d, 0.01)),
            (format!("{bp}.wo.weight"), "BF16", vec![d, d], mk_bf16(&mut seed, d * d, 0.05)),
            (format!("{bp}.wo.bias"), "BF16", vec![d], mk_bf16(&mut seed, d, 0.01)),
            (format!("{bp}.norm1.weight"), "BF16", vec![d], mk_ones_bf16(d)),
            (format!("{bp}.norm1.bias"), "BF16", vec![d], mk_bf16(&mut seed, d, 0.01)),
            (format!("{bp}.mlp.fc0.weight"), "BF16", vec![inter, d], mk_bf16(&mut seed, inter * d, 0.05)),
            (format!("{bp}.mlp.fc0.bias"), "BF16", vec![inter], mk_bf16(&mut seed, inter, 0.01)),
            (format!("{bp}.mlp.fc1.weight"), "BF16", vec![d, inter], mk_bf16(&mut seed, d * inter, 0.05)),
            (format!("{bp}.mlp.fc1.bias"), "BF16", vec![d], mk_bf16(&mut seed, d, 0.01)),
            (
                "vision_tower.encoder.final_layernorm.weight".into(),
                "BF16",
                vec![d],
                mk_ones_bf16(d),
            ),
            (
                "vision_tower.encoder.final_layernorm.bias".into(),
                "BF16",
                vec![d],
                mk_bf16(&mut seed, d, 0.01),
            ),
            (
                "mm_projector.pre_norm.weight".into(),
                "BF16",
                vec![d],
                mk_ones_bf16(d),
            ),
            (
                "mm_projector.pre_norm.bias".into(),
                "BF16",
                vec![d],
                mk_bf16(&mut seed, d, 0.01),
            ),
            (
                "mm_projector.proj.0.weight".into(),
                "BF16",
                vec![merged_d, merged_d],
                mk_bf16(&mut seed, merged_d * merged_d, 0.05),
            ),
            (
                "mm_projector.proj.0.bias".into(),
                "BF16",
                vec![merged_d],
                mk_bf16(&mut seed, merged_d, 0.01),
            ),
            (
                "mm_projector.proj.2.weight".into(),
                "BF16",
                vec![text_h, merged_d],
                mk_bf16(&mut seed, text_h * merged_d, 0.05),
            ),
            (
                "mm_projector.proj.2.bias".into(),
                "BF16",
                vec![text_h],
                mk_bf16(&mut seed, text_h, 0.01),
            ),
        ];

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blob = Vec::new();
        for (name, dtype, shape, bytes) in &tensors {
            let start = offset;
            let end = offset + bytes.len();
            header.insert(
                name.clone(),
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
        let mut st_out = Vec::with_capacity(8 + hdr_bytes.len() + blob.len());
        st_out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_out.extend_from_slice(&hdr_bytes);
        st_out.extend_from_slice(&blob);
        fs::write(src_dir.join("model.safetensors"), st_out).unwrap();

        let test_res = (|| -> Result<()> {
            compile_model(&src_dir, &bundle_path, Some("synthetic-kimi-vision"), None, None)?;
            let bundle = TensxBundle::open(&bundle_path)?;
            eng.bind_current_thread()?;
            let encoder = KimiVisionEncoder::try_load(&bundle, &eng, &vc, text_h)?
                .expect("vision encoder should load");

            // 16x16 image -> 4x4 patches -> 2x2 merged tokens
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_fn(16, 16, |x, y| Rgb([(x * 16) as u8, (y * 16) as u8, 128]));
            let mut png = Vec::new();
            img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;

            let (embeds, mh, mw) = encoder.encode_image_bytes_with_grid(&png)?;
            assert_eq!((mh, mw), (2, 2));
            assert_eq!(embeds.len(), 4);
            for row in &embeds {
                assert_eq!(row.len(), text_h);
                for &bits in row {
                    let v = bf16_to_f32(bits);
                    assert!(v.is_finite(), "non-finite visual embedding: {v}");
                }
            }

            // 24x16 image -> 6x4 patches -> 3x2 merged tokens (exercises pos_emb interpolation)
            let img2: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_fn(24, 16, |x, y| Rgb([(x * 10) as u8, (y * 16) as u8, 64]));
            let mut png2 = Vec::new();
            img2.write_to(&mut Cursor::new(&mut png2), ImageFormat::Png)?;
            let (embeds2, mh2, mw2) = encoder.encode_image_bytes_with_grid(&png2)?;
            assert_eq!((mh2, mw2), (2, 3));
            assert_eq!(embeds2.len(), 6);
            assert!(embeds2
                .iter()
                .all(|r| r.len() == text_h && r.iter().all(|&b| bf16_to_f32(b).is_finite())));
            Ok(())
        })();

        let _ = fs::remove_dir_all(&root_dir);
        test_res.unwrap();
    }
}

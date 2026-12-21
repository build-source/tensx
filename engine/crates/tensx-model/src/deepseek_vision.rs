//! Codificador visual nativo para DeepSeek V4.1 Flash (`inference/vision.py`).
//! ViT bidirecional com RMSNorm + 2D split-half RoPE + SwiGLU + Aligner 3×3 pad/unfold/GELU.

use anyhow::{bail, Context, Result};
use image::imageops::FilterType;
use serde::Deserialize;
use std::sync::Arc;
use tensx_cuda::deepseek::DeepseekCudaKernels;
use tensx_cuda::{CudaEngine, DeviceBuf};
use tensx_format::TensxBundle;

#[derive(Debug, Clone, Deserialize)]
pub struct DeepseekVisionConfig {
    #[serde(default = "default_vision_model_type")]
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_downsample_ratio")]
    pub downsample_ratio: usize,
    #[serde(default = "default_max_image_tokens")]
    pub max_image_tokens: usize,
    #[serde(default = "default_min_pixels")]
    pub min_pixels: usize,
    #[serde(default)]
    pub max_wh_ratio: Option<f32>,
}

fn default_vision_model_type() -> String {
    "deepseek_v41_vision".to_string()
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_downsample_ratio() -> usize {
    3
}
fn default_max_image_tokens() -> usize {
    1024
}
fn default_min_pixels() -> usize {
    295_936
}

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

fn read_bf16_vec(bundle: &TensxBundle, candidates: &[String]) -> Result<Vec<u16>> {
    for name in candidates {
        if bundle.segment(name).is_some() {
            let raw = bundle.read_raw_bytes(name, false)?;
            return match raw.dtype.as_str() {
                "BF16" => Ok(raw
                    .bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect()),
                "F32" => Ok(raw
                    .bytes
                    .chunks_exact(4)
                    .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                    .collect()),
                other => bail!("Dtype não suportado em {name}: {other}"),
            };
        }
    }
    bail!("Tensor visual ausente: {:?}", candidates)
}

fn read_f32_vec(bundle: &TensxBundle, candidates: &[String]) -> Result<Vec<f32>> {
    for name in candidates {
        if bundle.segment(name).is_some() {
            let raw = bundle.read_raw_bytes(name, false)?;
            return match raw.dtype.as_str() {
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
                other => bail!("Dtype não suportado em {name}: {other}"),
            };
        }
    }
    bail!("Tensor visual ausente: {:?}", candidates)
}

fn upload_bf16(eng: &CudaEngine, data: &[u16]) -> Result<DeviceBuf> {
    eng.upload_u16(data)
}

fn upload_f32(eng: &CudaEngine, data: &[f32]) -> Result<DeviceBuf> {
    eng.upload_f32(data)
}

fn names(base: &str) -> [String; 2] {
    [base.to_string(), format!("model.{base}")]
}

/// Calcula `(grid_h, grid_w)` e `(resized_h, resized_w)` respeitando `patch_size`, `downsample_ratio`, `min_pixels` e `max_image_tokens`.
pub fn compute_patch_grid(
    orig_h: usize,
    orig_w: usize,
    cfg: &DeepseekVisionConfig,
) -> Result<(usize, usize, usize, usize)> {
    if orig_h == 0 || orig_w == 0 {
        bail!("Dimensões de imagem inválidas: {orig_w}x{orig_h}");
    }
    let patch = cfg.patch_size.max(1);
    let r = cfg.downsample_ratio.max(1);
    let max_pixels = cfg.max_image_tokens * (patch * r) * (patch * r);
    let mut scale = 1.0f64;
    let cur_pixels = (orig_h as f64) * (orig_w as f64);
    if cur_pixels > max_pixels as f64 {
        scale = (max_pixels as f64 / cur_pixels).sqrt();
    } else if cur_pixels < cfg.min_pixels as f64 {
        scale = (cfg.min_pixels as f64 / cur_pixels).sqrt();
    }
    let target_h = ((orig_h as f64 * scale).round() as usize).max(patch);
    let target_w = ((orig_w as f64 * scale).round() as usize).max(patch);
    let grid_h = (target_h / patch).max(1);
    let grid_w = (target_w / patch).max(1);
    Ok((grid_h, grid_w, grid_h * patch, grid_w * patch))
}

/// Calcula tabelas `(cos, sin)` de RoPE 2D split-half conforme `inference/vision.py::get_vision_cos_sin`.
pub fn compute_vision_cos_sin(
    n_h: usize,
    n_w: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let rope_dim = head_dim / 2;
    let n_inv = rope_dim / 2;
    let inv_freq: Vec<f32> = (0..n_inv)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / rope_dim as f32))
        .collect();
    let half = head_dim / 2; // == 2 * n_inv
    let mut cos_tbl = Vec::with_capacity(n_h * n_w * half);
    let mut sin_tbl = Vec::with_capacity(n_h * n_w * half);
    for h in 0..n_h {
        for w in 0..n_w {
            for &f in &inv_freq {
                let (s, c) = (h as f32 * f).sin_cos();
                cos_tbl.push(c);
                sin_tbl.push(s);
            }
            for &f in &inv_freq {
                let (s, c) = (w as f32 * f).sin_cos();
                cos_tbl.push(c);
                sin_tbl.push(s);
            }
        }
    }
    (cos_tbl, sin_tbl)
}

/// Aplica RoPE 2D split-half em CPU (para testes e validação).
pub fn apply_vision_rope_2d_cpu(x: &mut [f32], cos: &[f32], sin: &[f32], head_dim: usize) {
    let half = head_dim / 2;
    for i in 0..half {
        let x1 = x[i];
        let x2 = x[i + half];
        let c = cos[i];
        let s = sin[i];
        x[i] = x1 * c - x2 * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

/// Aligner 3×3: pad até múltiplos de `r` e unfold em ordem `(c, kh, kw)` idêntica a `F.unfold`.
pub fn aligner_pad_unfold_f32(
    x: &[f32],
    n_h: usize,
    n_w: usize,
    dim: usize,
    r: usize,
) -> (Vec<f32>, usize, usize) {
    let pad_h = n_h.div_ceil(r) * r;
    let pad_w = n_w.div_ceil(r) * r;
    let out_h = pad_h / r;
    let out_w = pad_w / r;
    let in_dim = dim * r * r;
    let mut out = vec![0.0f32; out_h * out_w * in_dim];
    for oh in 0..out_h {
        for ow in 0..out_w {
            let row = (oh * out_w + ow) * in_dim;
            for c in 0..dim {
                for kh in 0..r {
                    let ih = oh * r + kh;
                    for kw in 0..r {
                        let iw = ow * r + kw;
                        let val = if ih < n_h && iw < n_w {
                            x[(ih * n_w + iw) * dim + c]
                        } else {
                            0.0
                        };
                        out[row + c * r * r + kh * r + kw] = val;
                    }
                }
            }
        }
    }
    (out, out_h, out_w)
}

struct VitBlock {
    norm1: Vec<f32>,
    wqkv_w: Vec<u16>,
    wqkv_b: Vec<u16>,
    wo_w: Vec<u16>,
    wo_b: Vec<u16>,
    norm2: Vec<f32>,
    w1: Vec<u16>,
    w2: Vec<u16>,
}

pub struct DeepseekVisionEncoder {
    eng: Arc<CudaEngine>,
    kernels: DeepseekCudaKernels,
    pub cfg: DeepseekVisionConfig,
    pub text_hidden_size: usize,
    patch_w: Vec<u16>,
    patch_b: Vec<u16>,
    blocks: Vec<VitBlock>,
    final_norm: Vec<f32>,
    aligner_w1: Vec<u16>,
    aligner_b1: Vec<u16>,
    aligner_w2: Vec<u16>,
    aligner_b2: Vec<u16>,
    pub image_start: Vec<u16>,
    pub image_end: Vec<u16>,
    pub image_newline: Vec<u16>,
}

impl DeepseekVisionEncoder {
    pub fn try_load(
        bundle: &TensxBundle,
        eng: &Arc<CudaEngine>,
        cfg: &DeepseekVisionConfig,
        text_hidden_size: usize,
    ) -> Result<Option<Self>> {
        if cfg.num_hidden_layers == 0 {
            return Ok(None);
        }
        let has_vision = bundle.segment("vision.patch_embed.proj.weight").is_some()
            || bundle.segment("model.vision.patch_embed.proj.weight").is_some();
        if !has_vision {
            return Ok(None);
        }

        let kernels = DeepseekCudaKernels::load(eng)?;
        // Mantém os pesos visuais em RAM do host (0 MiB de VRAM ociosa) e envia sob demanda.
        let patch_w = read_bf16_vec(bundle, &names("vision.patch_embed.proj.weight"))?;
        let patch_b = read_bf16_vec(bundle, &names("vision.patch_embed.proj.bias"))?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("vision.blocks.{i}");
            blocks.push(VitBlock {
                norm1: read_f32_vec(bundle, &names(&format!("{p}.norm1.weight")))?,
                wqkv_w: read_bf16_vec(bundle, &names(&format!("{p}.attn.wqkv.weight")))?,
                wqkv_b: read_bf16_vec(bundle, &names(&format!("{p}.attn.wqkv.bias")))?,
                wo_w: read_bf16_vec(bundle, &names(&format!("{p}.attn.wo.weight")))?,
                wo_b: read_bf16_vec(bundle, &names(&format!("{p}.attn.wo.bias")))?,
                norm2: read_f32_vec(bundle, &names(&format!("{p}.norm2.weight")))?,
                w1: read_bf16_vec(bundle, &names(&format!("{p}.mlp.w1.weight")))?,
                w2: read_bf16_vec(bundle, &names(&format!("{p}.mlp.w2.weight")))?,
            });
        }

        let final_norm = read_f32_vec(bundle, &names("vision.norm.weight"))?;
        let aligner_w1 = read_bf16_vec(bundle, &names("aligner.w1.weight"))?;
        let aligner_b1 = read_bf16_vec(bundle, &names("aligner.w1.bias"))?;
        let aligner_w2 = read_bf16_vec(bundle, &names("aligner.w2.weight"))?;
        let aligner_b2 = read_bf16_vec(bundle, &names("aligner.w2.bias"))?;

        let image_start = read_bf16_vec(bundle, &names("image_start"))?;
        let image_end = read_bf16_vec(bundle, &names("image_end"))?;
        let image_newline = read_bf16_vec(bundle, &names("image_newline"))?;

        Ok(Some(Self {
            eng: Arc::clone(eng),
            kernels,
            cfg: cfg.clone(),
            text_hidden_size,
            patch_w,
            patch_b,
            blocks,
            final_norm,
            aligner_w1,
            aligner_b1,
            aligner_w2,
            aligner_b2,
            image_start,
            image_end,
            image_newline,
        }))
    }

    /// Codifica imagem PNG/JPEG/WebP em `(embeddings_bf16, out_grid_h, out_grid_w)`.
    pub fn encode_image_bytes_with_grid(
        &self,
        img_bytes: &[u8],
    ) -> Result<(Vec<Vec<u16>>, usize, usize)> {
        let dyn_img = image::load_from_memory(img_bytes)
            .context("Formato de imagem não suportado pelo encoder DeepSeek")?;
        let rgb = dyn_img.to_rgb8();
        let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);
        let (n_h, n_w, res_h, res_w) = compute_patch_grid(orig_h, orig_w, &self.cfg)?;
        let resized = if orig_h == res_h && orig_w == res_w {
            rgb
        } else {
            image::imageops::resize(&rgb, res_w as u32, res_h as u32, FilterType::CatmullRom)
        };

        let p = self.cfg.patch_size;
        let n_patches = n_h * n_w;
        let patch_in_dim = 3 * p * p;
        let raw = resized.as_raw();
        let mut patches_bf16 = Vec::with_capacity(n_patches * patch_in_dim);
        for ph in 0..n_h {
            for pw in 0..n_w {
                for c in 0..3 {
                    for py in 0..p {
                        for px in 0..p {
                            let y = ph * p + py;
                            let x = pw * p + px;
                            let px_val = raw[(y * res_w + x) * 3 + c] as f32 / 255.0;
                            // Normalize to [-1, 1] (mean=0.5, std=0.5).
                            patches_bf16.push(f32_to_bf16((px_val - 0.5) / 0.5));
                        }
                    }
                }
            }
        }

        let dim = self.cfg.hidden_size;
        let n_heads = self.cfg.num_attention_heads;
        let head_dim = dim / n_heads;
        let inter = self.cfg.intermediate_size;
        let (cos_tbl, sin_tbl) = compute_vision_cos_sin(n_h, n_w, head_dim, self.cfg.rope_theta);

        let vit_host: Vec<f32> = {
            let patches_dev = self.eng.upload_u16(&patches_bf16)?;
            let mut x_dev = self.eng.alloc(n_patches * dim * 2)?;
            {
                let patch_w_dev = upload_bf16(&self.eng, &self.patch_w)?;
                let patch_b_dev = upload_bf16(&self.eng, &self.patch_b)?;
                self.eng.bf16_gemm_nt(
                    patches_dev.ptr,
                    patch_w_dev.ptr,
                    x_dev.ptr,
                    n_patches as i32,
                    dim as i32,
                    patch_in_dim as i32,
                )?;
                self.kernels
                    .add_bias(&self.eng, x_dev.ptr, patch_b_dev.ptr, n_patches as i32, dim as i32)?;
                self.eng.sync()?;
            }
            drop(patches_dev);

            let cos_dev = self.eng.upload_f32(&cos_tbl)?;
            let sin_dev = self.eng.upload_f32(&sin_tbl)?;
            let norm_buf = self.eng.alloc(n_patches * dim * 2)?;
            let qkv_buf = self.eng.alloc(n_patches * 3 * dim * 2)?;
            let q_buf = self.eng.alloc(n_patches * dim * 2)?;
            let k_buf = self.eng.alloc(n_patches * dim * 2)?;
            let v_buf = self.eng.alloc(n_patches * dim * 2)?;
            let attn_out_buf = self.eng.alloc(n_patches * dim * 2)?;
            let proj_buf = self.eng.alloc(n_patches * dim * 2)?;
            let mlp_w1_buf = self.eng.alloc(n_patches * 2 * inter * 2)?;
            let mlp_mid_buf = self.eng.alloc(n_patches * inter * 2)?;

            let scale = (head_dim as f32).sqrt().recip();
            for blk in &self.blocks {
                // Self-attention
                {
                    let norm1_dev = upload_f32(&self.eng, &blk.norm1)?;
                    self.kernels.rmsnorm(
                        &self.eng,
                        x_dev.ptr,
                        norm1_dev.ptr,
                        norm_buf.ptr,
                        n_patches as u32,
                        dim as i32,
                        1e-6,
                        true,
                    )?;
                    self.eng.sync()?;
                }
                {
                    let wqkv_w_dev = upload_bf16(&self.eng, &blk.wqkv_w)?;
                    let wqkv_b_dev = upload_bf16(&self.eng, &blk.wqkv_b)?;
                    self.eng.bf16_gemm_nt(
                        norm_buf.ptr,
                        wqkv_w_dev.ptr,
                        qkv_buf.ptr,
                        n_patches as i32,
                        (3 * dim) as i32,
                        dim as i32,
                    )?;
                    self.kernels.add_bias(
                        &self.eng,
                        qkv_buf.ptr,
                        wqkv_b_dev.ptr,
                        n_patches as i32,
                        (3 * dim) as i32,
                    )?;
                    self.eng.sync()?;
                }

                // De-interleave [N, 3*dim] -> q, k, v [N, dim] on host (clean & exact).
                let qkv_host = self.eng.download_u16(&qkv_buf, n_patches * 3 * dim)?;
                let mut q_h = vec![0u16; n_patches * dim];
                let mut k_h = vec![0u16; n_patches * dim];
                let mut v_h = vec![0u16; n_patches * dim];
                for s in 0..n_patches {
                    let row = &qkv_host[s * 3 * dim..(s + 1) * 3 * dim];
                    q_h[s * dim..(s + 1) * dim].copy_from_slice(&row[..dim]);
                    k_h[s * dim..(s + 1) * dim].copy_from_slice(&row[dim..2 * dim]);
                    v_h[s * dim..(s + 1) * dim].copy_from_slice(&row[2 * dim..]);
                }
                self.eng.upload_u16_async(&q_buf, &q_h)?;
                self.eng.upload_u16_async(&k_buf, &k_h)?;
                self.eng.upload_u16_async(&v_buf, &v_h)?;

                self.kernels.vit_rope_2d(
                    &self.eng,
                    q_buf.ptr,
                    cos_dev.ptr,
                    sin_dev.ptr,
                    n_patches as i32,
                    n_heads as i32,
                    head_dim as i32,
                )?;
                self.kernels.vit_rope_2d(
                    &self.eng,
                    k_buf.ptr,
                    cos_dev.ptr,
                    sin_dev.ptr,
                    n_patches as i32,
                    n_heads as i32,
                    head_dim as i32,
                )?;
                self.eng.sync()?;

                // Full bidirectional multi-head attention (CPU fallback for guaranteed correctness across all head_dims).
                let q_rot = self.eng.download_u16(&q_buf, n_patches * dim)?;
                let k_rot = self.eng.download_u16(&k_buf, n_patches * dim)?;
                let mut o_host = vec![0u16; n_patches * dim];
                for h in 0..n_heads {
                    for qi in 0..n_patches {
                        let qv = &q_rot[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                        let mut scores = vec![0.0f32; n_patches];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..n_patches {
                            let kv = &k_rot[(ki * n_heads + h) * head_dim..(ki * n_heads + h + 1) * head_dim];
                            let dot: f32 = qv
                                .iter()
                                .zip(kv)
                                .map(|(&a, &b)| bf16_to_f32(a) * bf16_to_f32(b))
                                .sum();
                            let s = dot * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut denom = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            denom += *s;
                        }
                        let mut acc = vec![0.0f32; head_dim];
                        for ki in 0..n_patches {
                            let w = scores[ki] / denom;
                            let vv = &v_h[(ki * n_heads + h) * head_dim..(ki * n_heads + h + 1) * head_dim];
                            for d in 0..head_dim {
                                acc[d] += w * bf16_to_f32(vv[d]);
                            }
                        }
                        let dst = &mut o_host[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
                        for d in 0..head_dim {
                            dst[d] = f32_to_bf16(acc[d]);
                        }
                    }
                }
                self.eng.upload_u16_async(&attn_out_buf, &o_host)?;
                {
                    let wo_w_dev = upload_bf16(&self.eng, &blk.wo_w)?;
                    let wo_b_dev = upload_bf16(&self.eng, &blk.wo_b)?;
                    self.eng.bf16_gemm_nt(
                        attn_out_buf.ptr,
                        wo_w_dev.ptr,
                        proj_buf.ptr,
                        n_patches as i32,
                        dim as i32,
                        dim as i32,
                    )?;
                    self.kernels.add_bias(
                        &self.eng,
                        proj_buf.ptr,
                        wo_b_dev.ptr,
                        n_patches as i32,
                        dim as i32,
                    )?;
                    self.kernels
                        .residual_add(&self.eng, x_dev.ptr, proj_buf.ptr, (n_patches * dim) as i32)?;
                    self.eng.sync()?;
                }

                // SwiGLU MLP (w1 outputs [gate | up])
                {
                    let norm2_dev = upload_f32(&self.eng, &blk.norm2)?;
                    self.kernels.rmsnorm(
                        &self.eng,
                        x_dev.ptr,
                        norm2_dev.ptr,
                        norm_buf.ptr,
                        n_patches as u32,
                        dim as i32,
                        1e-6,
                        true,
                    )?;
                    self.eng.sync()?;
                }
                {
                    let w1_dev = upload_bf16(&self.eng, &blk.w1)?;
                    self.eng.bf16_gemm_nt(
                        norm_buf.ptr,
                        w1_dev.ptr,
                        mlp_w1_buf.ptr,
                        n_patches as i32,
                        (2 * inter) as i32,
                        dim as i32,
                    )?;
                    self.eng.sync()?;
                }
                let w1_host = self.eng.download_u16(&mlp_w1_buf, n_patches * 2 * inter)?;
                let mut mid_host = vec![0u16; n_patches * inter];
                for s in 0..n_patches {
                    let g = &w1_host[s * 2 * inter..s * 2 * inter + inter];
                    let u = &w1_host[s * 2 * inter + inter..(s + 1) * 2 * inter];
                    let dst = &mut mid_host[s * inter..(s + 1) * inter];
                    for i in 0..inter {
                        let gf = bf16_to_f32(g[i]);
                        let uf = bf16_to_f32(u[i]);
                        let sig = 1.0 / (1.0 + (-gf).exp());
                        dst[i] = f32_to_bf16((gf * sig) * uf);
                    }
                }
                self.eng.upload_u16_async(&mlp_mid_buf, &mid_host)?;
                {
                    let w2_dev = upload_bf16(&self.eng, &blk.w2)?;
                    self.eng.bf16_gemm_nt(
                        mlp_mid_buf.ptr,
                        w2_dev.ptr,
                        proj_buf.ptr,
                        n_patches as i32,
                        dim as i32,
                        inter as i32,
                    )?;
                    self.kernels
                        .residual_add(&self.eng, x_dev.ptr, proj_buf.ptr, (n_patches * dim) as i32)?;
                    self.eng.sync()?;
                }
            }

            // Final ViT norm
            {
                let final_norm_dev = upload_f32(&self.eng, &self.final_norm)?;
                self.kernels.rmsnorm(
                    &self.eng,
                    x_dev.ptr,
                    final_norm_dev.ptr,
                    norm_buf.ptr,
                    n_patches as u32,
                    dim as i32,
                    1e-6,
                    true,
                )?;
                self.eng.sync()?;
            }
            let out: Vec<f32> = self
                .eng
                .download_u16(&norm_buf, n_patches * dim)?
                .into_iter()
                .map(bf16_to_f32)
                .collect();
            let _ = &mut x_dev;
            out
        };

        // Aligner 3x3 pad + unfold + GELU MLP (após liberar todos os buffers GPU do ViT).
        let r = self.cfg.downsample_ratio;
        let (unfolded, out_h, out_w) = aligner_pad_unfold_f32(&vit_host, n_h, n_w, dim, r);
        let n_out = out_h * out_w;
        let in_dim = dim * r * r;
        let unfolded_bf16: Vec<u16> = unfolded.into_iter().map(f32_to_bf16).collect();
        let unf_dev = self.eng.upload_u16(&unfolded_bf16)?;
        let a1_dev = self.eng.alloc(n_out * self.text_hidden_size * 2)?;
        {
            let aligner_w1_dev = upload_bf16(&self.eng, &self.aligner_w1)?;
            let aligner_b1_dev = upload_bf16(&self.eng, &self.aligner_b1)?;
            self.eng.bf16_gemm_nt(
                unf_dev.ptr,
                aligner_w1_dev.ptr,
                a1_dev.ptr,
                n_out as i32,
                self.text_hidden_size as i32,
                in_dim as i32,
            )?;
            self.kernels.add_bias(
                &self.eng,
                a1_dev.ptr,
                aligner_b1_dev.ptr,
                n_out as i32,
                self.text_hidden_size as i32,
            )?;
            self.kernels
                .gelu(&self.eng, a1_dev.ptr, (n_out * self.text_hidden_size) as i32)?;
            self.eng.sync()?;
        }
        drop(unf_dev);
        let a2_dev = self.eng.alloc(n_out * self.text_hidden_size * 2)?;
        {
            let aligner_w2_dev = upload_bf16(&self.eng, &self.aligner_w2)?;
            let aligner_b2_dev = upload_bf16(&self.eng, &self.aligner_b2)?;
            self.eng.bf16_gemm_nt(
                a1_dev.ptr,
                aligner_w2_dev.ptr,
                a2_dev.ptr,
                n_out as i32,
                self.text_hidden_size as i32,
                self.text_hidden_size as i32,
            )?;
            self.kernels.add_bias(
                &self.eng,
                a2_dev.ptr,
                aligner_b2_dev.ptr,
                n_out as i32,
                self.text_hidden_size as i32,
            )?;
            self.eng.sync()?;
        }
        let flat = self.eng.download_u16(&a2_dev, n_out * self.text_hidden_size)?;
        let tokens = flat
            .chunks_exact(self.text_hidden_size)
            .map(|c| c.to_vec())
            .collect();
        Ok((tokens, out_h, out_w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_grid_respects_bounds_and_patch_multiple() {
        let cfg = DeepseekVisionConfig {
            model_type: "deepseek_v41_vision".into(),
            num_hidden_layers: 2,
            hidden_size: 64,
            num_attention_heads: 4,
            intermediate_size: 128,
            patch_size: 14,
            rope_theta: 10000.0,
            downsample_ratio: 3,
            max_image_tokens: 16,
            min_pixels: 196 * 4,
            max_wh_ratio: None,
        };
        let (gh, gw, rh, rw) = compute_patch_grid(100, 200, &cfg).unwrap();
        assert!(gh >= 1 && gw >= 1);
        assert_eq!(rh, gh * 14);
        assert_eq!(rw, gw * 14);
    }

    #[test]
    fn rope_2d_split_half_preserves_norm() {
        let (cos, sin) = compute_vision_cos_sin(2, 3, 16, 10000.0);
        assert_eq!(cos.len(), 6 * 8);
        assert_eq!(sin.len(), 6 * 8);
        let mut v: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let before: f32 = v.iter().map(|x| x * x).sum();
        apply_vision_rope_2d_cpu(&mut v, &cos[8..16], &sin[8..16], 16);
        let after: f32 = v.iter().map(|x| x * x).sum();
        assert!((before - after).abs() < 1e-4);
    }

    #[test]
    fn aligner_pads_and_unfolds_channel_major() {
        // 2x2 grid with dim=2, downsample_ratio=3 -> padded to 3x3 -> 1 output cell of dim 2*9=18
        let x = vec![
            1.0, 10.0, // (0,0)
            2.0, 20.0, // (0,1)
            3.0, 30.0, // (1,0)
            4.0, 40.0, // (1,1)
        ];
        let (out, oh, ow) = aligner_pad_unfold_f32(&x, 2, 2, 2, 3);
        assert_eq!((oh, ow), (1, 1));
        assert_eq!(out.len(), 18);
        // Channel 0: [1, 2, 0, 3, 4, 0, 0, 0, 0]
        assert_eq!(&out[0..9], &[1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        // Channel 1: [10, 20, 0, 30, 40, 0, 0, 0, 0]
        assert_eq!(
            &out[9..18],
            &[10.0, 20.0, 0.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    fn write_safetensors(path: &std::path::Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Result<()> {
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
    fn synthetic_deepseek_vision_cuda_encodes_image() {
        let Ok(eng) = CudaEngine::new(0) else {
            eprintln!("skipping CUDA test: no NVIDIA GPU / CUDA runtime available");
            return;
        };
        let dim = 32usize;
        let n_heads = 2usize;
        let inter = 64usize;
        let patch = 4usize;
        let ratio = 3usize;
        let text_dim = 32usize;

        let cfg = DeepseekVisionConfig {
            model_type: "deepseek_v41_vision".into(),
            num_hidden_layers: 1,
            hidden_size: dim,
            num_attention_heads: n_heads,
            intermediate_size: inter,
            patch_size: patch,
            rope_theta: 10000.0,
            downsample_ratio: ratio,
            max_image_tokens: 16,
            min_pixels: 1,
            max_wh_ratio: None,
        };

        let mut seed = 42424242u64;
        let mut next_f = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let mut make_bf16 = |len: usize, scale: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(len * 2);
            for _ in 0..len {
                b.extend_from_slice(&f32_to_bf16(next_f(scale)).to_le_bytes());
            }
            b
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let patch_in = 3 * patch * patch;
        let align_in = dim * ratio * ratio;
        let ones = vec![1.0f32; dim];

        let tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            ("vision.patch_embed.proj.weight".into(), "BF16", vec![dim, patch_in], make_bf16(dim * patch_in, 0.2)),
            ("vision.patch_embed.proj.bias".into(), "BF16", vec![dim], make_bf16(dim, 0.05)),
            ("vision.blocks.0.norm1.weight".into(), "F32", vec![dim], f32_bytes(&ones)),
            ("vision.blocks.0.attn.wqkv.weight".into(), "BF16", vec![3 * dim, dim], make_bf16(3 * dim * dim, 0.2)),
            ("vision.blocks.0.attn.wqkv.bias".into(), "BF16", vec![3 * dim], make_bf16(3 * dim, 0.05)),
            ("vision.blocks.0.attn.wo.weight".into(), "BF16", vec![dim, dim], make_bf16(dim * dim, 0.2)),
            ("vision.blocks.0.attn.wo.bias".into(), "BF16", vec![dim], make_bf16(dim, 0.05)),
            ("vision.blocks.0.norm2.weight".into(), "F32", vec![dim], f32_bytes(&ones)),
            ("vision.blocks.0.mlp.w1.weight".into(), "BF16", vec![2 * inter, dim], make_bf16(2 * inter * dim, 0.2)),
            ("vision.blocks.0.mlp.w2.weight".into(), "BF16", vec![dim, inter], make_bf16(dim * inter, 0.2)),
            ("vision.norm.weight".into(), "F32", vec![dim], f32_bytes(&ones)),
            ("aligner.w1.weight".into(), "BF16", vec![text_dim, align_in], make_bf16(text_dim * align_in, 0.15)),
            ("aligner.w1.bias".into(), "BF16", vec![text_dim], make_bf16(text_dim, 0.05)),
            ("aligner.w2.weight".into(), "BF16", vec![text_dim, text_dim], make_bf16(text_dim * text_dim, 0.15)),
            ("aligner.w2.bias".into(), "BF16", vec![text_dim], make_bf16(text_dim, 0.05)),
            ("image_start".into(), "BF16", vec![text_dim], make_bf16(text_dim, 0.1)),
            ("image_end".into(), "BF16", vec![text_dim], make_bf16(text_dim, 0.1)),
            ("image_newline".into(), "BF16", vec![text_dim], make_bf16(text_dim, 0.1)),
        ];

        let tmp = std::env::temp_dir().join(format!("tensx_ds_vis_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let src = tmp.join("hf");
        let dst = tmp.join("bundle.tensx");
        std::fs::create_dir_all(&src).unwrap();

        let cfg_val = serde_json::json!({
            "model_type": "deepseek_v41",
            "vision_config": {
                "model_type": "deepseek_v41_vision",
                "num_hidden_layers": 1,
                "hidden_size": dim,
                "num_attention_heads": n_heads,
                "intermediate_size": inter,
                "patch_size": patch,
                "rope_theta": 10000.0,
                "downsample_ratio": ratio,
                "max_image_tokens": 16,
                "min_pixels": 1
            }
        });
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": { "a": 0, "<unk>": 1 }, "unk_token": "<unk>" },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        std::fs::write(src.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        std::fs::write(src.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        let ref_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&src.join("model.safetensors"), &ref_tensors).unwrap();
        tensx_format::compiler::compile_model(&src, &dst, Some("synthetic-ds-vis"), None, None).unwrap();

        let bundle = TensxBundle::open(&dst).unwrap();
        eng.bind_current_thread().unwrap();
        let encoder = DeepseekVisionEncoder::try_load(&bundle, &eng, &cfg, text_dim)
            .unwrap()
            .expect("vision encoder should load");

        // Build an in-memory 20x16 PNG (5x4 patches -> padded to 6x6 -> 2x2 output grid).
        let img = image::RgbImage::from_fn(20, 16, |x, y| {
            image::Rgb([(x * 12) as u8, (y * 15) as u8, ((x + y) * 7) as u8])
        });
        let mut png_bytes = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut png_bytes);
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .unwrap();

        let (tokens, out_h, out_w) = encoder.encode_image_bytes_with_grid(&png_bytes).unwrap();
        assert_eq!((out_h, out_w), (2, 2));
        assert_eq!(tokens.len(), 4);
        let mut any_nonzero = false;
        for tok in &tokens {
            assert_eq!(tok.len(), text_dim);
            for &v in tok {
                let f = bf16_to_f32(v);
                assert!(f.is_finite(), "non-finite visual embedding: {f}");
                if f != 0.0 {
                    any_nonzero = true;
                }
            }
        }
        assert!(any_nonzero, "expected non-zero visual embeddings");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

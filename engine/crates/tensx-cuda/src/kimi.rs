//! Kernels CUDA específicos do executor Kimi K2.6 (`kimi_k25`).

use crate::{CuDevicePtr, CuFunction, CudaEngine};
use anyhow::{ensure, Result};
use std::ffi::c_void;

/// Handles compilados dos kernels CUDA `kimi_*` e wrappers seguros de lançamento.
pub struct KimiCudaKernels {
    pub k_int4_matvec: CuFunction,
    pub k_int4_matmul: CuFunction,
    pub k_rmsnorm: CuFunction,
    pub k_rope_pair: CuFunction,
    pub k_mla_absorb_q: CuFunction,
    pub k_mla_attn: CuFunction,
    pub k_mla_project_v: CuFunction,
    pub k_swiglu: CuFunction,
    pub k_residual_add: CuFunction,
    pub k_weighted_add: CuFunction,
    pub k_copy_row: CuFunction,
    pub k_vit_rope_2d: CuFunction,
    pub k_gelu_tanh: CuFunction,
    pub k_layernorm: CuFunction,
}

// SAFETY: CuFunction handles são imutáveis após carregamento do módulo e usados
// de forma serializada no contexto CUDA da engine.
unsafe impl Send for KimiCudaKernels {}
unsafe impl Sync for KimiCudaKernels {}

impl KimiCudaKernels {
    pub fn load(eng: &CudaEngine) -> Result<Self> {
        Ok(Self {
            k_int4_matvec: eng.get_function("kimi_int4_matvec_bf16")?,
            k_int4_matmul: eng.get_function("kimi_int4_matmul_bf16")?,
            k_rmsnorm: eng.get_function("kimi_rmsnorm_bf16")?,
            k_rope_pair: eng.get_function("kimi_rope_pair_bf16")?,
            k_mla_absorb_q: eng.get_function("kimi_mla_absorb_q_bf16")?,
            k_mla_attn: eng.get_function("kimi_mla_attn_bf16")?,
            k_mla_project_v: eng.get_function("kimi_mla_project_v_bf16")?,
            k_swiglu: eng.get_function("kimi_swiglu_bf16")?,
            k_residual_add: eng.get_function("kimi_residual_add_bf16")?,
            k_weighted_add: eng.get_function("kimi_weighted_add_bf16")?,
            k_copy_row: eng.get_function("kimi_copy_row_bf16")?,
            k_vit_rope_2d: eng.get_function("kimi_vit_rope_2d_bf16")?,
            k_gelu_tanh: eng.get_function("kimi_gelu_tanh_bf16")?,
            k_layernorm: eng.get_function("kimi_layernorm_bf16")?,
        })
    }

    /// MatVec INT4 simétrico (`group_size=32`, offset `8`): `out[rows] = W[rows, cols] @ x[cols]`.
    pub fn int4_matvec_bf16(
        &self,
        eng: &CudaEngine,
        packed: CuDevicePtr,
        scales: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        cols: usize,
        scale_is_f32: bool,
    ) -> Result<()> {
        ensure!(rows > 0 && cols > 0 && cols % 32 == 0, "Dimensões INT4 inválidas");
        let mut p = packed;
        let mut s = scales;
        let mut xp = x;
        let mut op = out;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut sf = scale_is_f32 as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut sf as *mut _ as *mut c_void,
        ];
        let gx = ((rows + 3) / 4) as u32;
        unsafe { eng.launch(self.k_int4_matvec, gx, 128, &mut params) }
    }

    /// MatMul INT4 em lote: `out[t, rows] = x[t, cols] @ W[rows, cols]^T`.
    pub fn int4_matmul_bf16(
        &self,
        eng: &CudaEngine,
        packed: CuDevicePtr,
        scales: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        t: usize,
        rows: usize,
        cols: usize,
        scale_is_f32: bool,
    ) -> Result<()> {
        if t == 1 {
            return self.int4_matvec_bf16(eng, packed, scales, x, out, rows, cols, scale_is_f32);
        }
        ensure!(t > 0 && rows > 0 && cols > 0 && cols % 32 == 0, "Dimensões INT4 inválidas");
        let mut p = packed;
        let mut s = scales;
        let mut xp = x;
        let mut op = out;
        let mut ti = t as i32;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut sf = scale_is_f32 as i32;
        let mut params: [*mut c_void; 8] = [
            &mut p as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut sf as *mut _ as *mut c_void,
        ];
        let gx = ((rows + 3) / 4) as u32;
        unsafe { eng.launch(self.k_int4_matmul, gx, 128, &mut params) }
    }

    /// RMSNorm BF16 em `num_tokens` linhas de largura `dim` (pesos BF16 ou F32).
    pub fn rmsnorm_bf16(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        w: CuDevicePtr,
        out: CuDevicePtr,
        num_tokens: usize,
        dim: usize,
        eps: f32,
        w_is_f32: bool,
    ) -> Result<()> {
        ensure!(num_tokens > 0 && dim > 0, "Dimensões RMSNorm inválidas");
        let mut xp = x;
        let mut wp = w;
        let mut op = out;
        let mut d = dim as i32;
        let mut e = eps;
        let mut wf = w_is_f32 as i32;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.k_rmsnorm, num_tokens as u32, 256, &mut params) }
    }

    /// RoPE par-adjacente -> metades divididas in-place (exato com `kimi_reference::rotary`).
    pub fn rope_pair_bf16(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        freqs: CuDevicePtr,
        n_heads: usize,
        head_stride: usize,
        nope_offset: usize,
        rope_dim: usize,
        pos: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            n_heads > 0 && rope_dim > 0 && rope_dim % 2 == 0 && rope_dim <= 2048,
            "Dimensões RoPE inválidas"
        );
        let mut xp = x;
        let mut fp = freqs;
        let mut nh = n_heads as i32;
        let mut hs = head_stride as i32;
        let mut no = nope_offset as i32;
        let mut rd = rope_dim as i32;
        let mut p = pos as i32;
        let mut sc = scale;
        let mut params: [*mut c_void; 8] = [
            &mut xp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let bx = (rope_dim / 2).min(256).max(32) as u32;
        unsafe { eng.launch(self.k_rope_pair, n_heads as u32, bx, &mut params) }
    }

    /// Absorção de Q: `q_nope_abs[h, r] = sum_d q_nope[h, d] * w_uk[h, d, r]`.
    pub fn mla_absorb_q_bf16(
        &self,
        eng: &CudaEngine,
        q_nope: CuDevicePtr,
        w_uk: CuDevicePtr,
        q_nope_abs: CuDevicePtr,
        n_heads: usize,
        nope_dim: usize,
        kv_lora_rank: usize,
    ) -> Result<()> {
        ensure!(n_heads > 0 && nope_dim > 0 && kv_lora_rank > 0, "Dimensões MLA inválidas");
        let mut qn = q_nope;
        let mut uk = w_uk;
        let mut qa = q_nope_abs;
        let mut nh = n_heads as i32;
        let mut nd = nope_dim as i32;
        let mut rk = kv_lora_rank as i32;
        let mut params: [*mut c_void; 6] = [
            &mut qn as *mut _ as *mut c_void,
            &mut uk as *mut _ as *mut c_void,
            &mut qa as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nd as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
        ];
        let r_blocks = (kv_lora_rank + 127) / 128;
        let gx = (n_heads * r_blocks) as u32;
        unsafe { eng.launch(self.k_mla_absorb_q, gx, 128, &mut params) }
    }

    /// Atenção causal MLA sobre o cache latente comprimido `[seq_len, kv_lora_rank]`.
    pub fn mla_attn_bf16(
        &self,
        eng: &CudaEngine,
        q_nope_abs: CuDevicePtr,
        q_pe: CuDevicePtr,
        kv_latent_cache: CuDevicePtr,
        k_pe_cache: CuDevicePtr,
        ctx_out: CuDevicePtr,
        n_heads: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        seq_len: usize,
        attn_scale: f32,
    ) -> Result<()> {
        ensure!(
            n_heads > 0 && kv_lora_rank > 0 && kv_lora_rank <= 2048 && rope_dim > 0 && seq_len > 0,
            "Dimensões de atenção MLA inválidas"
        );
        let mut qa = q_nope_abs;
        let mut qp = q_pe;
        let mut kvl = kv_latent_cache;
        let mut kpe = k_pe_cache;
        let mut co = ctx_out;
        let mut nh = n_heads as i32;
        let mut rk = kv_lora_rank as i32;
        let mut rd = rope_dim as i32;
        let mut sl = seq_len as i32;
        let mut sc = attn_scale;
        let mut params: [*mut c_void; 10] = [
            &mut qa as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut kvl as *mut _ as *mut c_void,
            &mut kpe as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.k_mla_attn, n_heads as u32, 256, &mut params) }
    }

    /// Projeção de V após atenção: `v_out[h, d] = sum_r ctx[h, r] * w_uv[h, d, r]`.
    pub fn mla_project_v_bf16(
        &self,
        eng: &CudaEngine,
        ctx: CuDevicePtr,
        w_uv: CuDevicePtr,
        v_out: CuDevicePtr,
        n_heads: usize,
        v_dim: usize,
        kv_lora_rank: usize,
    ) -> Result<()> {
        ensure!(n_heads > 0 && v_dim > 0 && kv_lora_rank > 0, "Dimensões V MLA inválidas");
        let mut c = ctx;
        let mut uv = w_uv;
        let mut vo = v_out;
        let mut nh = n_heads as i32;
        let mut vd = v_dim as i32;
        let mut rk = kv_lora_rank as i32;
        let mut params: [*mut c_void; 6] = [
            &mut c as *mut _ as *mut c_void,
            &mut uv as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
        ];
        let total = n_heads * v_dim;
        let gx = ((total + 3) / 4) as u32;
        unsafe { eng.launch(self.k_mla_project_v, gx, 128, &mut params) }
    }

    pub fn swiglu_bf16(
        &self,
        eng: &CudaEngine,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        out: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        let mut g = gate;
        let mut u = up;
        let mut o = out;
        let mut ni = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut g as *mut _ as *mut c_void,
            &mut u as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { eng.launch(self.k_swiglu, gx, 256, &mut params) }
    }

    pub fn residual_add_bf16(
        &self,
        eng: &CudaEngine,
        a: CuDevicePtr,
        b: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        let mut ap = a;
        let mut bp = b;
        let mut ni = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { eng.launch(self.k_residual_add, gx, 256, &mut params) }
    }

    pub fn weighted_add_bf16(
        &self,
        eng: &CudaEngine,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        weight: f32,
        n: usize,
    ) -> Result<()> {
        let mut dp = dst;
        let mut sp = src;
        let mut w = weight;
        let mut ni = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { eng.launch(self.k_weighted_add, gx, 256, &mut params) }
    }

    pub fn copy_row_bf16(
        &self,
        eng: &CudaEngine,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: usize,
    ) -> Result<()> {
        let mut dp = dst;
        let mut sp = src;
        let mut ni = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { eng.launch(self.k_copy_row, gx, 256, &mut params) }
    }

    pub fn vit_rope_2d_bf16(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        cos_tbl: CuDevicePtr,
        sin_tbl: CuDevicePtr,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        ensure!(head_dim > 0 && head_dim % 2 == 0, "head_dim ViT inválido");
        let mut xp = x;
        let mut cp = cos_tbl;
        let mut sp = sin_tbl;
        let mut sl = seq_len as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let total = seq_len * n_heads * (head_dim / 2);
        let gx = ((total + 255) / 256) as u32;
        unsafe { eng.launch(self.k_vit_rope_2d, gx, 256, &mut params) }
    }

    pub fn gelu_tanh_bf16(&self, eng: &CudaEngine, x: CuDevicePtr, n: usize) -> Result<()> {
        let mut xp = x;
        let mut ni = n as i32;
        let mut params: [*mut c_void; 2] = [
            &mut xp as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        unsafe { eng.launch(self.k_gelu_tanh, gx, 256, &mut params) }
    }

    pub fn layernorm_bf16(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        w: CuDevicePtr,
        b: Option<CuDevicePtr>,
        out: CuDevicePtr,
        num_rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        ensure!(num_rows > 0 && dim > 0, "Dimensões LayerNorm inválidas");
        let mut xp = x;
        let mut wp = w;
        let mut bp = b.unwrap_or(0);
        let mut op = out;
        let mut d = dim as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 6] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.k_layernorm, num_rows as u32, 256, &mut params) }
    }
}

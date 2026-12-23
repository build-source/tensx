//! Wrappers Rust seguros para os kernels CUDA nativos do Mistral 5 (`ml5_*` + reuso FP4/conv/rmsnorm).

use crate::{CuDevicePtr, CuFunction, CudaEngine};
use anyhow::Result;
use std::ffi::c_void;

pub struct Mistral5CudaKernels {
    pub init_wide_streams: CuFunction,
    pub wide_read_rmsnorm: CuFunction,
    pub wide_write: CuFunction,
    pub clamped_relu2: CuFunction,
    pub rmsnorm_gated_before: CuFunction,
    pub gdp_step: CuFunction,
    pub layernorm: CuFunction,
    pub indexer_score: CuFunction,
    pub sparse_mqa: CuFunction,
    pub bf16_matvec_f32: CuFunction,
    pub bf16_matvec_bf16: CuFunction,
    pub gelu_tanh: CuFunction,
    // Reused kernels from tensx_kernels.cu and deepseek_kernels.cu
    pub fp4_matvec: CuFunction,
    pub fp4_matmul: CuFunction,
    pub causal_conv1d_step: CuFunction,
    pub rmsnorm_bf16: CuFunction,
    pub residual_add_bf16: CuFunction,
    pub weighted_add_bf16: CuFunction,
    pub copy_bf16: CuFunction,
}

unsafe impl Send for Mistral5CudaKernels {}
unsafe impl Sync for Mistral5CudaKernels {}

impl Mistral5CudaKernels {
    pub fn load(eng: &CudaEngine) -> Result<Self> {
        Ok(Self {
            init_wide_streams: eng.get_function("ml5_init_wide_streams_f32")?,
            wide_read_rmsnorm: eng.get_function("ml5_wide_read_rmsnorm_bf16")?,
            wide_write: eng.get_function("ml5_wide_write_f32")?,
            clamped_relu2: eng.get_function("ml5_clamped_relu2_bf16")?,
            rmsnorm_gated_before: eng.get_function("ml5_rmsnorm_gated_before_bf16")?,
            gdp_step: eng.get_function("ml5_gdp_step_f32")?,
            layernorm: eng.get_function("ml5_layernorm_bf16")?,
            indexer_score: eng.get_function("ml5_indexer_score_bf16")?,
            sparse_mqa: eng.get_function("ml5_sparse_mqa_bf16")?,
            bf16_matvec_f32: eng.get_function("ml5_bf16_matvec_f32")?,
            bf16_matvec_bf16: eng.get_function("ml5_bf16_matvec_bf16")?,
            gelu_tanh: eng.get_function("ml5_gelu_tanh_bf16")?,
            fp4_matvec: eng.get_function("ds_fp4_matvec_bf16")?,
            fp4_matmul: eng.get_function("ds_fp4_matmul_bf16")?,
            causal_conv1d_step: eng.get_function("causal_conv1d_step_bf16")?,
            rmsnorm_bf16: eng.get_function("ds_rmsnorm_bf16")?,
            residual_add_bf16: eng.get_function("ds_residual_add_bf16")?,
            weighted_add_bf16: eng.get_function("ds_weighted_add_bf16")?,
            copy_bf16: eng.get_function("ds_copy_bf16")?,
        })
    }

    pub fn init_wide_streams(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        streams: CuDevicePtr,
        t: i32,
        num_streams: i32,
        hidden_size: i32,
    ) -> Result<()> {
        let (mut x, mut s) = (x, streams);
        let (mut ti, mut ns, mut hs) = (t, num_streams, hidden_size);
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let total = (t as u64) * (num_streams as u64) * (hidden_size as u64);
        let gx = ((total + 255) / 256).max(1) as u32;
        unsafe { eng.launch(self.init_wide_streams, gx, 256, &mut params) }
    }

    pub fn wide_read_rmsnorm(
        &self,
        eng: &CudaEngine,
        streams: CuDevicePtr,
        read_logit: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        t: i32,
        num_streams: i32,
        hidden_size: i32,
        eps: f32,
    ) -> Result<()> {
        let (mut s, mut rl, mut w, mut o) = (streams, read_logit, weight, out);
        let (mut ns, mut hs, mut e) = (num_streams, hidden_size, eps);
        let mut params: [*mut c_void; 7] = [
            &mut s as *mut _ as *mut c_void,
            &mut rl as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.wide_read_rmsnorm, (t as u32).max(1), 256, &mut params) }
    }

    pub fn wide_write(
        &self,
        eng: &CudaEngine,
        streams: CuDevicePtr,
        update: CuDevicePtr,
        extra_update: CuDevicePtr,
        write_logit: CuDevicePtr,
        retention_logit: CuDevicePtr,
        max_forget: f32,
        t: i32,
        num_streams: i32,
        hidden_size: i32,
    ) -> Result<()> {
        let (mut s, mut u, mut eu, mut wl, mut rl) =
            (streams, update, extra_update, write_logit, retention_logit);
        let (mut mf, mut ti, mut ns, mut hs) = (max_forget, t, num_streams, hidden_size);
        let mut params: [*mut c_void; 9] = [
            &mut s as *mut _ as *mut c_void,
            &mut u as *mut _ as *mut c_void,
            &mut eu as *mut _ as *mut c_void,
            &mut wl as *mut _ as *mut c_void,
            &mut rl as *mut _ as *mut c_void,
            &mut mf as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let total = (t as u64) * (num_streams as u64) * (hidden_size as u64);
        let gx = ((total + 255) / 256).max(1) as u32;
        unsafe { eng.launch(self.wide_write, gx, 256, &mut params) }
    }

    pub fn clamped_relu2(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        n: i32,
        clamp_scale: f32,
    ) -> Result<()> {
        let (mut x, mut ni, mut sc, mut inv) = (x, n, clamp_scale, 1.0f32 / clamp_scale);
        let mut params: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.clamped_relu2, gx.max(1), 256, &mut params) }
    }

    pub fn rmsnorm_gated_before(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        gate: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        num_rows: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<()> {
        let (mut x, mut g, mut w, mut o) = (x, gate, weight, out);
        let (mut nh, mut hd, mut e) = (n_heads, head_dim, eps);
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.rmsnorm_gated_before, (num_rows as u32).max(1), 64, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdp_step(
        &self,
        eng: &CudaEngine,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        decay: CuDevicePtr,
        beta: CuDevicePtr,
        a_log: CuDevicePtr,
        dt_bias: CuDevicePtr,
        state: CuDevicePtr,
        out: CuDevicePtr,
        n_heads: i32,
        qk_dim: i32,
        v_dim: i32,
        num_householder: i32,
        lower_bound: Option<f32>,
    ) -> Result<()> {
        let (mut q, mut k, mut v, mut d, mut b) = (q, k, v, decay, beta);
        let (mut al, mut dt, mut st, mut o) = (a_log, dt_bias, state, out);
        let (mut nh, mut qkd, mut vd, mut hh) = (n_heads, qk_dim, v_dim, num_householder);
        let (mut has_lb, mut lb) = match lower_bound {
            Some(v) => (1i32, v),
            None => (0i32, 0.0f32),
        };
        let mut params: [*mut c_void; 15] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut al as *mut _ as *mut c_void,
            &mut dt as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut qkd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut hh as *mut _ as *mut c_void,
            &mut has_lb as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.gdp_step, (n_heads as u32).max(1), 128, &mut params) }
    }

    pub fn layernorm(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: CuDevicePtr,
        out: CuDevicePtr,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> Result<()> {
        let (mut x, mut w, mut b, mut o) = (x, weight, bias, out);
        let (mut d, mut e) = (dim, eps);
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.layernorm, (rows as u32).max(1), 128, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_score(
        &self,
        eng: &CudaEngine,
        q_idx: CuDevicePtr,
        k_cache: CuDevicePtr,
        weights: CuDevicePtr,
        scores: CuDevicePtr,
        seq_len: i32,
        n_idx_heads: i32,
        idx_dim: i32,
        weights_scale: f32,
    ) -> Result<()> {
        let (mut q, mut k, mut w, mut s) = (q_idx, k_cache, weights, scores);
        let (mut sl, mut nh, mut id, mut ws) = (seq_len, n_idx_heads, idx_dim, weights_scale);
        let mut params: [*mut c_void; 8] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
        ];
        let gx = ((seq_len as u32) + 127) / 128;
        unsafe { eng.launch(self.indexer_score, gx.max(1), 128, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mqa(
        &self,
        eng: &CudaEngine,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        topk_indices: CuDevicePtr,
        out: CuDevicePtr,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        n_sel: i32,
        scale: f32,
    ) -> Result<()> {
        let (mut q, mut k, mut v, mut ti, mut o) = (q, k_cache, v_cache, topk_indices, out);
        let (mut nh, mut nkv, mut hd, mut ns, mut sc) =
            (n_heads, n_kv_heads, head_dim, n_sel, scale);
        let mut params: [*mut c_void; 10] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.sparse_mqa, (n_heads as u32).max(1), 128, &mut params) }
    }

    pub fn bf16_matvec_f32(
        &self,
        eng: &CudaEngine,
        w: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        rows: i32,
        cols: i32,
    ) -> Result<()> {
        let (mut w, mut x, mut o) = (w, x, out);
        let (mut r, mut c) = (rows, cols);
        let mut params: [*mut c_void; 5] = [
            &mut w as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let gx = ((rows as u32) + 3) / 4;
        unsafe { eng.launch(self.bf16_matvec_f32, gx.max(1), 128, &mut params) }
    }

    pub fn bf16_matvec_bf16(
        &self,
        eng: &CudaEngine,
        w: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        rows: i32,
        cols: i32,
    ) -> Result<()> {
        let (mut w, mut x, mut o) = (w, x, out);
        let (mut r, mut c) = (rows, cols);
        let mut params: [*mut c_void; 5] = [
            &mut w as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let gx = ((rows as u32) + 3) / 4;
        unsafe { eng.launch(self.bf16_matvec_bf16, gx.max(1), 128, &mut params) }
    }

    pub fn fp4_matvec(
        &self,
        eng: &CudaEngine,
        w_packed: CuDevicePtr,
        scale: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        rows: i32,
        cols: i32,
    ) -> Result<()> {
        let (mut w, mut s, mut x, mut o) = (w_packed, scale, x, out);
        let (mut r, mut c) = (rows, cols);
        let mut params: [*mut c_void; 6] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let gx = ((rows as u32) + 3) / 4;
        unsafe { eng.launch(self.fp4_matvec, gx.max(1), 128, &mut params) }
    }

    pub fn fp4_matmul(
        &self,
        eng: &CudaEngine,
        w_packed: CuDevicePtr,
        scale: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        t: i32,
        rows: i32,
        cols: i32,
    ) -> Result<()> {
        if t == 1 {
            return self.fp4_matvec(eng, w_packed, scale, x, out, rows, cols);
        }
        let (mut w, mut s, mut x, mut o) = (w_packed, scale, x, out);
        let (mut ti, mut r, mut c) = (t, rows, cols);
        let mut params: [*mut c_void; 7] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let total = (t as u64) * (rows as u64);
        let gx = ((total + 3) / 4) as u32;
        unsafe { eng.launch(self.fp4_matmul, gx.max(1), 128, &mut params) }
    }

    pub fn causal_conv1d_step(
        &self,
        eng: &CudaEngine,
        x_in: CuDevicePtr,
        state: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        apply_silu: i32,
    ) -> Result<()> {
        let (mut x, mut st, mut w, mut o) = (x_in, state, weight, out);
        let (mut ch, mut ks, mut dil, mut silu) = (channels, kernel_size, dilation, apply_silu);
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
            &mut silu as *mut _ as *mut c_void,
        ];
        let gx = ((channels as u32) + 255) / 256;
        unsafe { eng.launch(self.causal_conv1d_step, gx.max(1), 256, &mut params) }
    }

    pub fn rmsnorm(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> Result<()> {
        let (mut x, mut w, mut o) = (x, weight, out);
        let (mut d, mut e, mut w_is_f32) = (dim, eps, 0i32);
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut w_is_f32 as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.rmsnorm_bf16, (rows as u32).max(1), 256, &mut params) }
    }

    pub fn residual_add(
        &self,
        eng: &CudaEngine,
        y: CuDevicePtr,
        x: CuDevicePtr,
        n: i32,
    ) -> Result<()> {
        let (mut y, mut x, mut ni) = (y, x, n);
        let mut params: [*mut c_void; 3] = [
            &mut y as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.residual_add_bf16, gx.max(1), 256, &mut params) }
    }

    pub fn weighted_add(
        &self,
        eng: &CudaEngine,
        acc: CuDevicePtr,
        src: CuDevicePtr,
        weight: f32,
        n: i32,
    ) -> Result<()> {
        let (mut a, mut s, mut w, mut ni) = (acc, src, weight, n);
        let mut params: [*mut c_void; 4] = [
            &mut a as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.weighted_add_bf16, gx.max(1), 256, &mut params) }
    }

    pub fn copy_bf16(
        &self,
        eng: &CudaEngine,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: i32,
    ) -> Result<()> {
        let (mut d, mut s, mut ni) = (dst, src, n);
        let mut params: [*mut c_void; 3] = [
            &mut d as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.copy_bf16, gx.max(1), 256, &mut params) }
    }

    pub fn gelu_tanh(&self, eng: &CudaEngine, x: CuDevicePtr, n: i32) -> Result<()> {
        let (mut x, mut ni) = (x, n);
        let mut params: [*mut c_void; 2] = [
            &mut x as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.gelu_tanh, gx.max(1), 256, &mut params) }
    }
}

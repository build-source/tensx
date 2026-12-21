//! Wrappers Rust seguros para os kernels CUDA nativos do DeepSeek V4.1 Flash (`ds_*`).

use crate::{CuDevicePtr, CuFunction, CudaEngine};
use anyhow::Result;
use std::ffi::c_void;

pub struct DeepseekCudaKernels {
    pub fp8_matvec: CuFunction,
    pub fp8_matmul: CuFunction,
    pub fp4_matvec: CuFunction,
    pub fp4_matmul: CuFunction,
    pub act_quant_fp8_inplace: CuFunction,
    pub fp4_act_quant_inplace: CuFunction,
    pub rmsnorm: CuFunction,
    pub rope_adjacent: CuFunction,
    pub hc_split_sinkhorn: CuFunction,
    pub hc_pre: CuFunction,
    pub hc_post: CuFunction,
    pub sparse_attn: CuFunction,
    pub indexer_score: CuFunction,
    pub engram_inject: CuFunction,
    pub swiglu_clamped: CuFunction,
    pub residual_add: CuFunction,
    pub weighted_add: CuFunction,
    pub copy_bf16: CuFunction,
    pub vit_rope_2d: CuFunction,
    pub gelu: CuFunction,
    pub add_bias: CuFunction,
}

unsafe impl Send for DeepseekCudaKernels {}
unsafe impl Sync for DeepseekCudaKernels {}

impl DeepseekCudaKernels {
    pub fn load(eng: &CudaEngine) -> Result<Self> {
        Ok(Self {
            fp8_matvec: eng.get_function("ds_fp8_matvec_bf16")?,
            fp8_matmul: eng.get_function("ds_fp8_matmul_bf16")?,
            fp4_matvec: eng.get_function("ds_fp4_matvec_bf16")?,
            fp4_matmul: eng.get_function("ds_fp4_matmul_bf16")?,
            act_quant_fp8_inplace: eng.get_function("ds_act_quant_fp8_inplace_bf16")?,
            fp4_act_quant_inplace: eng.get_function("ds_fp4_act_quant_inplace_bf16")?,
            rmsnorm: eng.get_function("ds_rmsnorm_bf16")?,
            rope_adjacent: eng.get_function("ds_rope_adjacent_bf16")?,
            hc_split_sinkhorn: eng.get_function("ds_hc_split_sinkhorn_f32")?,
            hc_pre: eng.get_function("ds_hc_pre_bf16")?,
            hc_post: eng.get_function("ds_hc_post_bf16")?,
            sparse_attn: eng.get_function("ds_sparse_attn_bf16")?,
            indexer_score: eng.get_function("ds_indexer_score_bf16")?,
            engram_inject: eng.get_function("ds_engram_inject_bf16")?,
            swiglu_clamped: eng.get_function("ds_swiglu_clamped_bf16")?,
            residual_add: eng.get_function("ds_residual_add_bf16")?,
            weighted_add: eng.get_function("ds_weighted_add_bf16")?,
            copy_bf16: eng.get_function("ds_copy_bf16")?,
            vit_rope_2d: eng.get_function("ds_vit_rope_2d_bf16")?,
            gelu: eng.get_function("ds_gelu_bf16")?,
            add_bias: eng.get_function("ds_add_bias_bf16")?,
        })
    }

    pub fn fp8_matvec(
        &self,
        eng: &CudaEngine,
        w: CuDevicePtr,
        scale: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        rows: i32,
        cols: i32,
        block_r: i32,
        block_c: i32,
    ) -> Result<()> {
        let (mut w, mut s, mut x, mut o) = (w, scale, x, out);
        let (mut r, mut c, mut br, mut bc) = (rows, cols, block_r, block_c);
        let mut params: [*mut c_void; 8] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut br as *mut _ as *mut c_void,
            &mut bc as *mut _ as *mut c_void,
        ];
        let gx = ((rows as u32) + 3) / 4;
        unsafe { eng.launch(self.fp8_matvec, gx.max(1), 128, &mut params) }
    }

    pub fn fp8_matmul(
        &self,
        eng: &CudaEngine,
        w: CuDevicePtr,
        scale: CuDevicePtr,
        x: CuDevicePtr,
        out: CuDevicePtr,
        t: i32,
        rows: i32,
        cols: i32,
        block_r: i32,
        block_c: i32,
    ) -> Result<()> {
        if t == 1 {
            return self.fp8_matvec(eng, w, scale, x, out, rows, cols, block_r, block_c);
        }
        let (mut w, mut s, mut x, mut o) = (w, scale, x, out);
        let (mut ti, mut r, mut c, mut br, mut bc) = (t, rows, cols, block_r, block_c);
        let mut params: [*mut c_void; 9] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut br as *mut _ as *mut c_void,
            &mut bc as *mut _ as *mut c_void,
        ];
        let total = (t as u64) * (rows as u64);
        let gx = ((total + 3) / 4) as u32;
        unsafe { eng.launch(self.fp8_matmul, gx.max(1), 128, &mut params) }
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

    pub fn act_quant_fp8_inplace(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        n_tokens: i32,
        dim: i32,
        block_size: i32,
    ) -> Result<()> {
        let (mut x, mut nt, mut d, mut bs) = (x, n_tokens, dim, block_size);
        let mut params: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        let total = (n_tokens as u64) * ((dim / block_size) as u64);
        let gx = ((total + 3) / 4) as u32;
        unsafe { eng.launch(self.act_quant_fp8_inplace, gx.max(1), 128, &mut params) }
    }

    pub fn fp4_act_quant_inplace(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        n_tokens: i32,
        dim: i32,
        block_size: i32,
        use_e4m3_scale: bool,
    ) -> Result<()> {
        let (mut x, mut nt, mut d, mut bs, mut ue) =
            (x, n_tokens, dim, block_size, i32::from(use_e4m3_scale));
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void,
        ];
        let total = (n_tokens as u64) * ((dim / block_size) as u64);
        let gx = ((total + 3) / 4) as u32;
        unsafe { eng.launch(self.fp4_act_quant_inplace, gx.max(1), 128, &mut params) }
    }

    pub fn rmsnorm(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        w: CuDevicePtr,
        out: CuDevicePtr,
        n_tokens: u32,
        dim: i32,
        eps: f32,
        w_is_f32: bool,
    ) -> Result<()> {
        let (mut x, mut w, mut o) = (x, w, out);
        let (mut d, mut e, mut wf) = (dim, eps, i32::from(w_is_f32));
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void,
        ];
        let bx = if dim >= 256 { 256 } else { 128 };
        unsafe { eng.launch(self.rmsnorm, n_tokens.max(1), bx, &mut params) }
    }

    pub fn rope_adjacent(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        freqs: CuDevicePtr,
        n_tokens: u32,
        n_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        pos: i32,
        inverse: bool,
    ) -> Result<()> {
        let (mut x, mut f) = (x, freqs);
        let (mut nh, mut hd, mut rd, mut p, mut inv) =
            (n_heads, head_dim, rope_dim, pos, i32::from(inverse));
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut f as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
        ];
        let gx = n_tokens.saturating_mul(n_heads as u32).max(1);
        unsafe { eng.launch(self.rope_adjacent, gx, 64, &mut params) }
    }

    pub fn hc_split_sinkhorn(
        &self,
        eng: &CudaEngine,
        mixes: CuDevicePtr,
        hc_scale: CuDevicePtr,
        hc_base: CuDevicePtr,
        pre: CuDevicePtr,
        post: CuDevicePtr,
        comb: CuDevicePtr,
        n_tokens: u32,
        hc_mult: i32,
        sinkhorn_iters: i32,
        hc_eps: f32,
    ) -> Result<()> {
        let (mut m, mut hs, mut hb, mut pr, mut po, mut co) =
            (mixes, hc_scale, hc_base, pre, post, comb);
        let (mut hm, mut si, mut he) = (hc_mult, sinkhorn_iters, hc_eps);
        let mut params: [*mut c_void; 9] = [
            &mut m as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut hb as *mut _ as *mut c_void,
            &mut pr as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut he as *mut _ as *mut c_void,
        ];
        unsafe { eng.launch(self.hc_split_sinkhorn, n_tokens.max(1), 32, &mut params) }
    }

    pub fn hc_pre(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        pre_mix: CuDevicePtr,
        out: CuDevicePtr,
        n_tokens: u32,
        hc_mult: i32,
        dim: i32,
    ) -> Result<()> {
        let (mut x, mut p, mut o) = (x, pre_mix, out);
        let (mut hm, mut d) = (hc_mult, dim);
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
        ];
        let gx = ((dim as u32) + 255) / 256;
        unsafe {
            let res = (eng.api.cu_launch_kernel)(
                self.hc_pre,
                gx.max(1),
                n_tokens.max(1),
                1,
                256,
                1,
                1,
                0,
                eng.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if res != 0 {
                anyhow::bail!("cuLaunchKernel(ds_hc_pre_bf16) falhou com código {res}");
            }
            Ok(())
        }
    }

    pub fn hc_post(
        &self,
        eng: &CudaEngine,
        sub_out: CuDevicePtr,
        residual: CuDevicePtr,
        post: CuDevicePtr,
        comb: CuDevicePtr,
        out: CuDevicePtr,
        n_tokens: u32,
        hc_mult: i32,
        dim: i32,
    ) -> Result<()> {
        let (mut so, mut res_p, mut po, mut co, mut o) = (sub_out, residual, post, comb, out);
        let (mut hm, mut d) = (hc_mult, dim);
        let mut params: [*mut c_void; 7] = [
            &mut so as *mut _ as *mut c_void,
            &mut res_p as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
        ];
        let gx = ((dim as u32) + 255) / 256;
        unsafe {
            let res = (eng.api.cu_launch_kernel)(
                self.hc_post,
                gx.max(1),
                n_tokens.max(1),
                1,
                256,
                1,
                1,
                0,
                eng.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if res != 0 {
                anyhow::bail!("cuLaunchKernel(ds_hc_post_bf16) falhou com código {res}");
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sparse_attn(
        &self,
        eng: &CudaEngine,
        q: CuDevicePtr,
        kv: CuDevicePtr,
        attn_sink: CuDevicePtr,
        topk_idxs: CuDevicePtr,
        out: CuDevicePtr,
        n_tokens: u32,
        n_heads: i32,
        head_dim: i32,
        topk: i32,
        kv_len: i32,
        scale: f32,
    ) -> Result<()> {
        let (mut q, mut kv, mut s, mut idx, mut o) = (q, kv, attn_sink, topk_idxs, out);
        let (mut nh, mut hd, mut tk, mut kl, mut sc) = (n_heads, head_dim, topk, kv_len, scale);
        let mut params: [*mut c_void; 10] = [
            &mut q as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut idx as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut kl as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let gx = n_tokens.saturating_mul(n_heads as u32).max(1);
        unsafe { eng.launch(self.sparse_attn, gx, 256, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_score(
        &self,
        eng: &CudaEngine,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        weights: CuDevicePtr,
        scores: CuDevicePtr,
        n_heads: i32,
        head_dim: i32,
        n_kv: i32,
        scale: f32,
    ) -> Result<()> {
        let (mut q, mut k, mut w, mut sc_out) = (q, k_cache, weights, scores);
        let (mut nh, mut hd, mut nk, mut s) = (n_heads, head_dim, n_kv, scale);
        let mut params: [*mut c_void; 8] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut sc_out as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
        ];
        let gx = ((n_kv as u32) + 127) / 128;
        unsafe { eng.launch(self.indexer_score, gx.max(1), 128, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn engram_inject(
        &self,
        eng: &CudaEngine,
        streams: CuDevicePtr,
        keys: CuDevicePtr,
        value: CuDevicePtr,
        q_weight: CuDevicePtr,
        k_weight: CuDevicePtr,
        n_tokens: u32,
        hc_mult: i32,
        dim: i32,
        eps: f32,
        enabled: bool,
        w_is_bf16: bool,
    ) -> Result<()> {
        let (mut st, mut k, mut v, mut qw, mut kw) = (streams, keys, value, q_weight, k_weight);
        let (mut hm, mut d, mut e, mut en, mut wb) =
            (hc_mult, dim, eps, i32::from(enabled), i32::from(w_is_bf16));
        let mut params: [*mut c_void; 10] = [
            &mut st as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut qw as *mut _ as *mut c_void,
            &mut kw as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut en as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
        ];
        let gx = n_tokens.saturating_mul(hc_mult as u32).max(1);
        let bx = if dim >= 256 { 256 } else { 128 };
        unsafe { eng.launch(self.engram_inject, gx, bx, &mut params) }
    }

    pub fn swiglu_clamped(
        &self,
        eng: &CudaEngine,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        out: CuDevicePtr,
        n: i32,
        limit: f32,
    ) -> Result<()> {
        let (mut g, mut u, mut o, mut ni, mut l) = (gate, up, out, n, limit);
        let mut params: [*mut c_void; 5] = [
            &mut g as *mut _ as *mut c_void,
            &mut u as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut l as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.swiglu_clamped, gx.max(1), 256, &mut params) }
    }

    pub fn residual_add(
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
        unsafe { eng.launch(self.residual_add, gx.max(1), 256, &mut params) }
    }

    pub fn weighted_add(
        &self,
        eng: &CudaEngine,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        weight: f32,
        n: i32,
    ) -> Result<()> {
        let (mut d, mut s, mut w, mut ni) = (dst, src, weight, n);
        let mut params: [*mut c_void; 4] = [
            &mut d as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.weighted_add, gx.max(1), 256, &mut params) }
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

    pub fn vit_rope_2d(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        cos_tbl: CuDevicePtr,
        sin_tbl: CuDevicePtr,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    ) -> Result<()> {
        let (mut x, mut c, mut s) = (x, cos_tbl, sin_tbl);
        let (mut sl, mut nh, mut hd) = (seq_len, n_heads, head_dim);
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let gx = (seq_len as u32).saturating_mul(n_heads as u32).max(1);
        unsafe { eng.launch(self.vit_rope_2d, gx, 64, &mut params) }
    }

    pub fn gelu(&self, eng: &CudaEngine, x: CuDevicePtr, n: i32) -> Result<()> {
        let (mut x, mut ni) = (x, n);
        let mut params: [*mut c_void; 2] = [
            &mut x as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = ((n as u32) + 255) / 256;
        unsafe { eng.launch(self.gelu, gx.max(1), 256, &mut params) }
    }

    pub fn add_bias(
        &self,
        eng: &CudaEngine,
        x: CuDevicePtr,
        b: CuDevicePtr,
        rows: i32,
        cols: i32,
    ) -> Result<()> {
        let (mut x, mut b, mut r, mut c) = (x, b, rows, cols);
        let mut params: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let total = (rows as u64) * (cols as u64);
        let gx = ((total + 255) / 256) as u32;
        unsafe { eng.launch(self.add_bias, gx.max(1), 256, &mut params) }
    }
}

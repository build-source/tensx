// TensX DeepSeek V4.1 Flash (`deepseek_v41`) Native CUDA Kernels.
// Compiled via NVRTC (-std=c++14) concatenated after tensx_kernels.cu and kimi_kernels.cu.
// NO #include headers; pure bit-level IEEE-754 helpers; ALL symbols prefixed with ds_.

// ============================================================================
// 1. Bit-level IEEE-754 conversion & quantization helpers
// ============================================================================

static __device__ __forceinline__ float ds_bf16_to_f32(unsigned short w) {
    return __uint_as_float((unsigned int)w << 16);
}

static __device__ __forceinline__ unsigned short ds_f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float ds_ue8m0_to_f32(unsigned char b) {
    if (b == 255u) return __uint_as_float(0x7fc00000u);
    if (b == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float((unsigned int)b << 23);
}

static __device__ __forceinline__ float ds_e4m3fn_to_f32(unsigned char b) {
    unsigned int exp = (b >> 3) & 15u;
    unsigned int mant = b & 7u;
    if (exp == 15u && mant == 7u) return __uint_as_float(0x7fc00000u);
    float mag;
    if (exp == 0u) {
        mag = (float)mant * (1.0f / 512.0f);
    } else {
        mag = (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, (int)exp - 7);
    }
    return (b & 128u) ? -mag : mag;
}

static __device__ __forceinline__ unsigned char ds_f32_to_e4m3fn(float x) {
    unsigned int sign = (__float_as_uint(x) >> 31) ? 0x80u : 0u;
    float a = fabsf(x);
    if (!(a >= 0.0f)) return (unsigned char)(sign | 0x7fu); // NaN
    if (a >= 448.0f) return (unsigned char)(sign | 0x7eu);  // max finite E4M3FN = 448
    // Subnormal range: max subnormal is 7 * 2^-9 = 0.013671875; min normal is 2^-6 = 0.015625.
    // Midpoint between 7*2^-9 and 8*2^-9 (=2^-6) is 7.5 * 2^-9.
    if (a < 0.0146484375f) {
        float scaled = a * 512.0f;
        int m = (int)scaled;
        float frac = scaled - (float)m;
        if (frac > 0.5f || (frac == 0.5f && (m & 1))) m += 1;
        if (m >= 8) return (unsigned char)(sign | 0x08u); // min normal
        if (m < 0) m = 0;
        return (unsigned char)(sign | (unsigned int)m);
    }
    // Normal range: 1 <= exp <= 15, value = (1 + mant/8) * 2^(exp - 7)
    unsigned int bits = __float_as_uint(a);
    int f_exp = (int)((bits >> 23) & 0xffu) - 127;
    int e = f_exp + 7;
    if (e < 1) {
        return (unsigned char)(sign | 0x08u);
    }
    if (e > 15) {
        return (unsigned char)(sign | 0x7eu);
    }
    unsigned int f_mant = bits & 0x7fffffu; // 23 bits -> keep top 3 bits with RTNE
    unsigned int mant = f_mant >> 20;
    unsigned int rem = f_mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            e += 1;
        }
    }
    if (e > 15 || (e == 15 && mant >= 7u)) {
        return (unsigned char)(sign | 0x7eu); // clamp to 448 (avoid 0x7f NaN)
    }
    return (unsigned char)(sign | ((unsigned int)e << 3) | mant);
}

static __device__ __forceinline__ float ds_e2m1_to_f32(unsigned char nib) {
    const float mag_tbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag_tbl[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static __device__ __forceinline__ unsigned char ds_f32_to_e2m1(float x) {
    unsigned int sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    unsigned int code;
    if (a <= 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a <= 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a <= 5.0f) code = 6u;
    else code = 7u;
    return (unsigned char)(sign | code);
}

// Matches inference/kernel.py::fast_round_scale (ceil(log2(amax * max_inv)) as UE8M0).
static __device__ __forceinline__ float ds_fast_round_scale_ue8m0(float amax, float max_inv) {
    float scaled = amax * max_inv;
    unsigned int bits = __float_as_uint(scaled);
    int exp_x = (int)((bits >> 23) & 0xffu);
    unsigned int man_bits = bits & 0x7fffffu;
    int ceil_exp = exp_x - 127 + (man_bits != 0u ? 1 : 0);
    int biased = ceil_exp + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return ds_ue8m0_to_f32((unsigned char)biased);
}

static __device__ __forceinline__ float ds_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float ds_warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

static __device__ __forceinline__ float ds_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

// ============================================================================
// 2. FP8 E4M3FN + UE8M0 block-scaled matvec / matmul
// ============================================================================

extern "C" __global__ void ds_fp8_matvec_bf16(
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ scale,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int rows,
    int cols,
    int block_r,
    int block_c) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= rows) return;

    const int scale_cols = (cols + block_c - 1) / block_c;
    const int scale_row_off = (row / block_r) * scale_cols;
    const unsigned char* w_row = w + (unsigned long long)row * (unsigned long long)cols;

    float acc = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        float sc = ds_ue8m0_to_f32(scale[scale_row_off + col / block_c]);
        float wv = ds_e4m3fn_to_f32(w_row[col]) * sc;
        acc += wv * ds_bf16_to_f32(x[col]);
    }
    acc = ds_warp_sum(acc);
    if (lane == 0) {
        out[row] = ds_f32_to_bf16(acc);
    }
}

extern "C" __global__ void ds_fp8_matmul_bf16(
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ scale,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int t,
    int rows,
    int cols,
    int block_r,
    int block_c) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_id = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = t * rows;
    if (warp_id >= total) return;

    const int tok = warp_id / rows;
    const int row = warp_id - tok * rows;
    const int scale_cols = (cols + block_c - 1) / block_c;
    const int scale_row_off = (row / block_r) * scale_cols;
    const unsigned char* w_row = w + (unsigned long long)row * (unsigned long long)cols;
    const unsigned short* x_row = x + (unsigned long long)tok * (unsigned long long)cols;

    float acc = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        float sc = ds_ue8m0_to_f32(scale[scale_row_off + col / block_c]);
        float wv = ds_e4m3fn_to_f32(w_row[col]) * sc;
        acc += wv * ds_bf16_to_f32(x_row[col]);
    }
    acc = ds_warp_sum(acc);
    if (lane == 0) {
        out[(unsigned long long)tok * (unsigned long long)rows + row] = ds_f32_to_bf16(acc);
    }
}

// ============================================================================
// 3. FP4 E2M1x2 + UE8M0 group-32 matvec / matmul
// ============================================================================

extern "C" __global__ void ds_fp4_matvec_bf16(
    const unsigned char* __restrict__ w_packed,
    const unsigned char* __restrict__ scale,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int rows,
    int cols) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= rows) return;

    const int groups = cols >> 5; // cols / 32
    const unsigned char* w_row = w_packed + (unsigned long long)row * (unsigned long long)(cols >> 1);
    const unsigned char* s_row = scale + (unsigned long long)row * (unsigned long long)groups;

    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float sc = ds_ue8m0_to_f32(s_row[g]);
        int col = (g << 5) + lane;
        unsigned char byte = w_row[col >> 1];
        unsigned char nib = (unsigned char)((byte >> (4 * (col & 1))) & 0x0fu);
        acc += ds_bf16_to_f32(x[col]) * ds_e2m1_to_f32(nib) * sc;
    }
    acc = ds_warp_sum(acc);
    if (lane == 0) {
        out[row] = ds_f32_to_bf16(acc);
    }
}

extern "C" __global__ void ds_fp4_matmul_bf16(
    const unsigned char* __restrict__ w_packed,
    const unsigned char* __restrict__ scale,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int t,
    int rows,
    int cols) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_id = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = t * rows;
    if (warp_id >= total) return;

    const int tok = warp_id / rows;
    const int row = warp_id - tok * rows;
    const int groups = cols >> 5;
    const unsigned char* w_row = w_packed + (unsigned long long)row * (unsigned long long)(cols >> 1);
    const unsigned char* s_row = scale + (unsigned long long)row * (unsigned long long)groups;
    const unsigned short* x_row = x + (unsigned long long)tok * (unsigned long long)cols;

    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float sc = ds_ue8m0_to_f32(s_row[g]);
        int col = (g << 5) + lane;
        unsigned char byte = w_row[col >> 1];
        unsigned char nib = (unsigned char)((byte >> (4 * (col & 1))) & 0x0fu);
        acc += ds_bf16_to_f32(x_row[col]) * ds_e2m1_to_f32(nib) * sc;
    }
    acc = ds_warp_sum(acc);
    if (lane == 0) {
        out[(unsigned long long)tok * (unsigned long long)rows + row] = ds_f32_to_bf16(acc);
    }
}

// ============================================================================
// 4. In-place activation quantization (FP8 UE8M0 & FP4 E8M0/E4M3)
// ============================================================================

extern "C" __global__ void ds_act_quant_fp8_inplace_bf16(
    unsigned short* __restrict__ x,
    int n_tokens,
    int dim,
    int block_size) {
    const int n_blocks_per_row = dim / block_size;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total = n_tokens * n_blocks_per_row;
    if (gid >= total) return;

    const int tok = gid / n_blocks_per_row;
    const int blk = gid - tok * n_blocks_per_row;
    unsigned short* ptr = x + (unsigned long long)tok * (unsigned long long)dim + (unsigned long long)blk * (unsigned long long)block_size;

    float amax = 0.0f;
    for (int i = lane; i < block_size; i += 32) {
        amax = fmaxf(amax, fabsf(ds_bf16_to_f32(ptr[i])));
    }
    amax = ds_warp_max(amax);
    amax = __shfl_sync(0xffffffffu, amax, 0);
    amax = fmaxf(amax, 1e-4f);
    float sc = ds_fast_round_scale_ue8m0(amax, 1.0f / 448.0f);
    float inv_sc = 1.0f / sc;

    for (int i = lane; i < block_size; i += 32) {
        float v = ds_bf16_to_f32(ptr[i]) * inv_sc;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        unsigned char q = ds_f32_to_e4m3fn(v);
        ptr[i] = ds_f32_to_bf16(ds_e4m3fn_to_f32(q) * sc);
    }
}

extern "C" __global__ void ds_fp4_act_quant_inplace_bf16(
    unsigned short* __restrict__ x,
    int n_tokens,
    int dim,
    int block_size,
    int use_e4m3_scale) {
    const int n_blocks_per_row = dim / block_size;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total = n_tokens * n_blocks_per_row;
    if (gid >= total) return;

    const int tok = gid / n_blocks_per_row;
    const int blk = gid - tok * n_blocks_per_row;
    unsigned short* ptr = x + (unsigned long long)tok * (unsigned long long)dim + (unsigned long long)blk * (unsigned long long)block_size;

    float amax = 0.0f;
    for (int i = lane; i < block_size; i += 32) {
        amax = fmaxf(amax, fabsf(ds_bf16_to_f32(ptr[i])));
    }
    amax = ds_warp_max(amax);
    amax = __shfl_sync(0xffffffffu, amax, 0);

    float sc;
    if (use_e4m3_scale != 0) {
        // Compressed KV: clamp amax >= 6 * 2^-9, E4M3FN scale
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -9));
        unsigned char sb = ds_f32_to_e4m3fn(amax / 6.0f);
        sc = ds_e4m3fn_to_f32(sb);
    } else {
        // Indexer Q/K: clamp amax >= 6 * 2^-126, UE8M0 scale
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
        sc = ds_fast_round_scale_ue8m0(amax, 1.0f / 6.0f);
    }
    float inv_sc = 1.0f / sc;

    for (int i = lane; i < block_size; i += 32) {
        float v = ds_bf16_to_f32(ptr[i]) * inv_sc;
        v = fminf(fmaxf(v, -6.0f), 6.0f);
        unsigned char q = ds_f32_to_e2m1(v);
        ptr[i] = ds_f32_to_bf16(ds_e2m1_to_f32(q) * sc);
    }
}

// ============================================================================
// 5. RMSNorm (supports eps = 1e-20 safely in FP32)
// ============================================================================

extern "C" __global__ void ds_rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const void* __restrict__ w,
    unsigned short* __restrict__ out,
    int dim,
    float eps,
    int w_is_f32) {
    const int row = blockIdx.x;
    const unsigned short* xr = x + (unsigned long long)row * (unsigned long long)dim;
    unsigned short* yr = out + (unsigned long long)row * (unsigned long long)dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = ds_bf16_to_f32(xr[i]);
        sum_sq += v * v;
    }

    __shared__ float s_sum[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = ds_warp_sum(sum_sq);
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    float total = (lane < n_warps) ? s_sum[lane] : 0.0f;
    if (warp == 0) {
        total = ds_warp_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];

    if (w_is_f32 != 0) {
        const float* wf = (const float*)w;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            yr[i] = ds_f32_to_bf16(ds_bf16_to_f32(xr[i]) * inv * wf[i]);
        }
    } else {
        const unsigned short* wb = (const unsigned short*)w;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            yr[i] = ds_f32_to_bf16(ds_bf16_to_f32(xr[i]) * inv * ds_bf16_to_f32(wb[i]));
        }
    }
}

// ============================================================================
// 6. Adjacent-pair RoPE on trailing rope_dim (forward & inverse)
// ============================================================================

extern "C" __global__ void ds_rope_adjacent_bf16(
    unsigned short* __restrict__ x,
    const float* __restrict__ freqs,
    int n_heads,
    int head_dim,
    int rope_dim,
    int pos,
    int inverse) {
    const int idx = blockIdx.x;
    const int tok = idx / n_heads;
    const int head = idx - tok * n_heads;
    const int half = rope_dim >> 1;
    const int split = head_dim - rope_dim;
    const float* frow = freqs + (unsigned long long)(pos + tok) * (unsigned long long)half;
    unsigned short* vec = x + ((unsigned long long)tok * (unsigned long long)n_heads + (unsigned long long)head) * (unsigned long long)head_dim + split;
    const float sign = (inverse != 0) ? -1.0f : 1.0f;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float a = ds_bf16_to_f32(vec[2 * i]);
        float b = ds_bf16_to_f32(vec[2 * i + 1]);
        float angle = frow[i] * sign;
        float s = sinf(angle);
        float c = cosf(angle);
        vec[2 * i] = ds_f32_to_bf16(a * c - b * s);
        vec[2 * i + 1] = ds_f32_to_bf16(b * c + a * s);
    }
}

// ============================================================================
// 7. Hyper-Connections (HC) Sinkhorn split, pre-collapse, post-expand
// ============================================================================

extern "C" __global__ void ds_hc_split_sinkhorn_f32(
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    int hc_mult,
    int sinkhorn_iters,
    float hc_eps) {
    const int tok = blockIdx.x;
    if (threadIdx.x != 0) return;

    const int mix_hc = (2 + hc_mult) * hc_mult;
    const float* m = mixes + (unsigned long long)tok * (unsigned long long)mix_hc;
    float* p_pre = pre + (unsigned long long)tok * (unsigned long long)hc_mult;
    float* p_post = post + (unsigned long long)tok * (unsigned long long)hc_mult;
    float* p_comb = comb + (unsigned long long)tok * (unsigned long long)(hc_mult * hc_mult);

    float s0 = hc_scale[0];
    float s1 = hc_scale[1];
    float s2 = hc_scale[2];

    for (int j = 0; j < hc_mult; ++j) {
        p_pre[j] = ds_sigmoid(m[j] * s0 + hc_base[j]) + hc_eps;
        p_post[j] = 2.0f * ds_sigmoid(m[j + hc_mult] * s1 + hc_base[j + hc_mult]);
    }

    for (int r = 0; r < hc_mult; ++r) {
        float rmax = -1e38f;
        for (int c = 0; c < hc_mult; ++c) {
            int off = 2 * hc_mult + r * hc_mult + c;
            float val = m[off] * s2 + hc_base[off];
            p_comb[r * hc_mult + c] = val;
            if (val > rmax) rmax = val;
        }
        float rsum = 0.0f;
        for (int c = 0; c < hc_mult; ++c) {
            float e = expf(p_comb[r * hc_mult + c] - rmax);
            p_comb[r * hc_mult + c] = e;
            rsum += e;
        }
        float inv_rsum = 1.0f / rsum;
        for (int c = 0; c < hc_mult; ++c) {
            p_comb[r * hc_mult + c] = p_comb[r * hc_mult + c] * inv_rsum + hc_eps;
        }
    }

    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
        if (iter > 0) {
            for (int r = 0; r < hc_mult; ++r) {
                float rsum = hc_eps;
                for (int c = 0; c < hc_mult; ++c) rsum += p_comb[r * hc_mult + c];
                float inv = 1.0f / rsum;
                for (int c = 0; c < hc_mult; ++c) p_comb[r * hc_mult + c] *= inv;
            }
        }
        for (int c = 0; c < hc_mult; ++c) {
            float csum = hc_eps;
            for (int r = 0; r < hc_mult; ++r) csum += p_comb[r * hc_mult + c];
            float inv = 1.0f / csum;
            for (int r = 0; r < hc_mult; ++r) p_comb[r * hc_mult + c] *= inv;
        }
    }
}

extern "C" __global__ void ds_hc_pre_bf16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ pre_mix,
    unsigned short* __restrict__ out,
    int hc_mult,
    int dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const int tok = blockIdx.y;
    const unsigned short* x_tok = x + (unsigned long long)tok * (unsigned long long)(hc_mult * dim);
    const float* p = pre_mix + (unsigned long long)tok * (unsigned long long)hc_mult;
    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        acc += p[s] * ds_bf16_to_f32(x_tok[s * dim + d]);
    }
    out[(unsigned long long)tok * (unsigned long long)dim + d] = ds_f32_to_bf16(acc);
}

extern "C" __global__ void ds_hc_post_bf16(
    const unsigned short* __restrict__ sub_out,
    const unsigned short* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    unsigned short* __restrict__ out,
    int hc_mult,
    int dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const int tok = blockIdx.y;
    const float sub_v = ds_bf16_to_f32(sub_out[(unsigned long long)tok * (unsigned long long)dim + d]);
    const unsigned short* r_tok = residual + (unsigned long long)tok * (unsigned long long)(hc_mult * dim);
    unsigned short* o_tok = out + (unsigned long long)tok * (unsigned long long)(hc_mult * dim);
    const float* p_post = post + (unsigned long long)tok * (unsigned long long)hc_mult;
    const float* p_comb = comb + (unsigned long long)tok * (unsigned long long)(hc_mult * hc_mult);

    for (int dst = 0; dst < hc_mult; ++dst) {
        float acc = p_post[dst] * sub_v;
        for (int src = 0; src < hc_mult; ++src) {
            acc += p_comb[src * hc_mult + dst] * ds_bf16_to_f32(r_tok[src * dim + d]);
        }
        o_tok[dst * dim + d] = ds_f32_to_bf16(acc);
    }
}

// ============================================================================
// 8. Sparse multi-head attention with learned attn_sink
// ============================================================================

extern "C" __global__ void ds_sparse_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ kv,
    const float* __restrict__ attn_sink,
    const int* __restrict__ topk_idxs,
    unsigned short* __restrict__ out,
    int n_heads,
    int head_dim,
    int topk,
    int kv_len,
    float scale) {
    const int idx = blockIdx.x;
    const int tok = idx / n_heads;
    const int h = idx - tok * n_heads;
    const unsigned short* q_vec = q + ((unsigned long long)tok * (unsigned long long)n_heads + (unsigned long long)h) * (unsigned long long)head_dim;
    unsigned short* o_vec = out + ((unsigned long long)tok * (unsigned long long)n_heads + (unsigned long long)h) * (unsigned long long)head_dim;
    const int* idxs = topk_idxs + (unsigned long long)tok * (unsigned long long)topk;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    __shared__ float s_sum[32];
    __shared__ float s_max;
    __shared__ float s_denom;

    // Online softmax pass over topk slots
    float running_max = attn_sink[h];
    float running_denom = 1.0f; // exp(sink - running_max) when running_max == sink

    // Accumulate output directly in registers (each thread owns d = tid, tid+blockDim.x, ...)
    const int max_d_per_t = (head_dim + 255) / 256;
    float acc_o[4]; // supports head_dim up to 1024 with blockDim.x >= 256
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc_o[j] = 0.0f;

    for (int k = 0; k < topk; ++k) {
        int slot = idxs[k];
        if (slot < 0 || slot >= kv_len) continue;
        const unsigned short* kv_vec = kv + (unsigned long long)slot * (unsigned long long)head_dim;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot += ds_bf16_to_f32(q_vec[d]) * ds_bf16_to_f32(kv_vec[d]);
        }
        dot = ds_warp_sum(dot);
        if (lane == 0) s_sum[warp] = dot;
        __syncthreads();
        float total = (lane < n_warps) ? s_sum[lane] : 0.0f;
        if (warp == 0) {
            total = ds_warp_sum(total);
            if (lane == 0) {
                float s = total * scale;
                float new_max = fmaxf(running_max, s);
                float alpha = expf(running_max - new_max);
                float w = expf(s - new_max);
                running_denom = running_denom * alpha + w;
                running_max = new_max;
                s_sum[0] = alpha;
                s_sum[1] = w;
                s_max = running_max;
                s_denom = running_denom;
            }
        }
        __syncthreads();
        float alpha = s_sum[0];
        float w = s_sum[1];
        running_max = s_max;
        running_denom = s_denom;
        int j = 0;
        for (int d = threadIdx.x; d < head_dim && j < 4; d += blockDim.x, ++j) {
            acc_o[j] = acc_o[j] * alpha + w * ds_bf16_to_f32(kv_vec[d]);
        }
        __syncthreads();
    }

    (void)max_d_per_t;
    float inv_denom = (running_denom > 0.0f) ? (1.0f / running_denom) : 0.0f;
    int j = 0;
    for (int d = threadIdx.x; d < head_dim && j < 4; d += blockDim.x, ++j) {
        o_vec[d] = ds_f32_to_bf16(acc_o[j] * inv_denom);
    }
}

// ============================================================================
// 9. Indexer scoring: score[t] = sum_h relu(dot(q[h], k[t])) * weights[h] * scale
// ============================================================================

extern "C" __global__ void ds_indexer_score_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ weights,
    float* __restrict__ scores,
    int n_heads,
    int head_dim,
    int n_kv,
    float scale) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_kv) return;
    const unsigned short* kv = k_cache + (unsigned long long)t * (unsigned long long)head_dim;
    float acc = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const unsigned short* qh = q + (unsigned long long)h * (unsigned long long)head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += ds_bf16_to_f32(qh[d]) * ds_bf16_to_f32(kv[d]);
        }
        if (dot > 0.0f) {
            acc += dot * ds_bf16_to_f32(weights[h]) * scale;
        }
    }
    scores[t] = acc;
}

// ============================================================================
// 10. Engram gated injection into HC residual streams
// ============================================================================

extern "C" __global__ void ds_engram_inject_bf16(
    unsigned short* __restrict__ streams,
    const unsigned short* __restrict__ keys,
    const unsigned short* __restrict__ value,
    const void* __restrict__ q_weight,
    const void* __restrict__ k_weight,
    int hc_mult,
    int dim,
    float eps,
    int enabled,
    int w_is_bf16) {
    if (enabled == 0) return;
    const int idx = blockIdx.x; // tok * hc_mult + s
    const int tok = idx / hc_mult;
    const int s = idx - tok * hc_mult;

    unsigned short* h = streams + ((unsigned long long)tok * (unsigned long long)hc_mult + (unsigned long long)s) * (unsigned long long)dim;
    const unsigned short* k = keys + ((unsigned long long)tok * (unsigned long long)hc_mult + (unsigned long long)s) * (unsigned long long)dim;
    const unsigned short* v = value + (unsigned long long)tok * (unsigned long long)dim;
    const int w_off = s * dim;

    float h_sq = 0.0f;
    float k_sq = 0.0f;
    float dot = 0.0f;

    if (w_is_bf16 != 0) {
        const unsigned short* qw = (const unsigned short*)q_weight + w_off;
        const unsigned short* kw = (const unsigned short*)k_weight + w_off;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = ds_bf16_to_f32(h[d]);
            float kv = ds_bf16_to_f32(k[d]);
            h_sq += hv * hv;
            k_sq += kv * kv;
            dot += hv * ds_bf16_to_f32(qw[d]) * ds_bf16_to_f32(kw[d]) * kv;
        }
    } else {
        const float* qw = (const float*)q_weight + w_off;
        const float* kw = (const float*)k_weight + w_off;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = ds_bf16_to_f32(h[d]);
            float kv = ds_bf16_to_f32(k[d]);
            h_sq += hv * hv;
            k_sq += kv * kv;
            dot += hv * qw[d] * kw[d] * kv;
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    __shared__ float s_h[32];
    __shared__ float s_k[32];
    __shared__ float s_d[32];
    __shared__ float s_gate;

    h_sq = ds_warp_sum(h_sq);
    k_sq = ds_warp_sum(k_sq);
    dot = ds_warp_sum(dot);
    if (lane == 0) {
        s_h[warp] = h_sq;
        s_k[warp] = k_sq;
        s_d[warp] = dot;
    }
    __syncthreads();

    if (warp == 0) {
        float th = (lane < n_warps) ? s_h[lane] : 0.0f;
        float tk = (lane < n_warps) ? s_k[lane] : 0.0f;
        float td = (lane < n_warps) ? s_d[lane] : 0.0f;
        th = ds_warp_sum(th);
        tk = ds_warp_sum(tk);
        td = ds_warp_sum(td);
        if (lane == 0) {
            float rstd = rsqrtf(th / (float)dim + eps) * rsqrtf(tk / (float)dim + eps);
            float scaled = td * rstd * rsqrtf((float)dim);
            float mag = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
            s_gate = ds_sigmoid(copysignf(mag, scaled));
        }
    }
    __syncthreads();
    float gate = s_gate;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float out = ds_bf16_to_f32(h[d]) + gate * ds_bf16_to_f32(v[d]);
        h[d] = ds_f32_to_bf16(out);
    }
}

// ============================================================================
// 11. Asymmetric clamped SwiGLU, residual/weighted add, copy
// ============================================================================

extern "C" __global__ void ds_swiglu_clamped_bf16(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int n,
    float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = ds_bf16_to_f32(gate[i]);
    float u = ds_bf16_to_f32(up[i]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[i] = ds_f32_to_bf16((g * ds_sigmoid(g)) * u);
}

extern "C" __global__ void ds_residual_add_bf16(
    unsigned short* __restrict__ dst,
    const unsigned short* __restrict__ src,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = ds_f32_to_bf16(ds_bf16_to_f32(dst[i]) + ds_bf16_to_f32(src[i]));
}

extern "C" __global__ void ds_weighted_add_bf16(
    unsigned short* __restrict__ dst,
    const unsigned short* __restrict__ src,
    float weight,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = ds_f32_to_bf16(ds_bf16_to_f32(dst[i]) + weight * ds_bf16_to_f32(src[i]));
}

extern "C" __global__ void ds_copy_bf16(
    unsigned short* __restrict__ dst,
    const unsigned short* __restrict__ src,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[i];
}

// ============================================================================
// 12. Vision helpers: 2D split-half RoPE, exact GELU, add bias
// ============================================================================

extern "C" __global__ void ds_vit_rope_2d_bf16(
    unsigned short* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int seq_len,
    int n_heads,
    int head_dim) {
    const int half = head_dim >> 1;
    const int idx = blockIdx.x;
    if (idx >= seq_len * n_heads) return;
    const int s = idx / n_heads;
    const int h = idx - s * n_heads;
    unsigned short* vec = x + ((unsigned long long)s * (unsigned long long)n_heads + (unsigned long long)h) * (unsigned long long)head_dim;
    const float* c = cos_tbl + (unsigned long long)s * (unsigned long long)half;
    const float* sn = sin_tbl + (unsigned long long)s * (unsigned long long)half;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x1 = ds_bf16_to_f32(vec[i]);
        float x2 = ds_bf16_to_f32(vec[i + half]);
        float ci = c[i];
        float si = sn[i];
        vec[i] = ds_f32_to_bf16(x1 * ci - x2 * si);
        vec[i + half] = ds_f32_to_bf16(x2 * ci + x1 * si);
    }
}

extern "C" __global__ void ds_gelu_bf16(unsigned short* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = ds_bf16_to_f32(x[i]);
    x[i] = ds_f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

extern "C" __global__ void ds_add_bias_bf16(
    unsigned short* __restrict__ x,
    const unsigned short* __restrict__ b,
    int rows,
    int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int col = i % cols;
    x[i] = ds_f32_to_bf16(ds_bf16_to_f32(x[i]) + ds_bf16_to_f32(b[col]));
}

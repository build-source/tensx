// TensX Native CUDA Kernels — Kimi K2.6 (kimi_k25)
// Compilado via NVRTC (-std=c++14) concatenado após tensx_kernels.cu.
// Todos os símbolos possuem prefixo `kimi_` para evitar colisões.

static __device__ __forceinline__ float kimi_bf16_to_f32(unsigned short word) {
    return __uint_as_float((unsigned int)word << 16);
}

static __device__ __forceinline__ unsigned short kimi_f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float kimi_load_scale(
    const void* __restrict__ scales,
    unsigned long long idx,
    int scale_is_f32
) {
    if (scale_is_f32) {
        return reinterpret_cast<const float*>(scales)[idx];
    }
    return kimi_bf16_to_f32(reinterpret_cast<const unsigned short*>(scales)[idx]);
}

static __device__ __forceinline__ float kimi_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

static __device__ __forceinline__ float kimi_silu(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }
    float e = expf(x);
    return x * (e / (1.0f + e));
}

// ============================================================================
// 1. Kimi INT4 compressed-tensors (group_size = 32, symmetric offset = 8)
//    packed: [rows, cols / 2] bytes (equivalente a I32 [rows, cols / 8] LE)
//    scales: [rows, cols / 32] BF16 (scale_is_f32 == 0) ou F32 (!= 0)
// ============================================================================

extern "C" __global__ void kimi_int4_matvec_bf16(
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int rows,
    int cols,
    int scale_is_f32
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= rows) return;

    const int n_groups = cols >> 5;
    const unsigned long long row_byte_off = (unsigned long long)row * (unsigned long long)(cols >> 1);
    const unsigned long long row_scale_off = (unsigned long long)row * (unsigned long long)n_groups;

    float sum = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const float scale = kimi_load_scale(scales, row_scale_off + (unsigned long long)g, scale_is_f32);
        const int col_base = g << 5;
        const unsigned char* gp = packed + row_byte_off + (unsigned long long)(g << 4);
        float gsum = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            unsigned int byte = (unsigned int)gp[b];
            int lo = (int)(byte & 0x0fu) - 8;
            int hi = (int)((byte >> 4) & 0x0fu) - 8;
            int c = col_base + (b << 1);
            gsum = __fmaf_rn((float)lo, kimi_bf16_to_f32(x[c]), gsum);
            gsum = __fmaf_rn((float)hi, kimi_bf16_to_f32(x[c + 1]), gsum);
        }
        sum = __fmaf_rn(gsum, scale, sum);
    }

    sum = kimi_warp_reduce_sum(sum);
    if (lane == 0) {
        out[row] = kimi_f32_to_bf16(sum);
    }
}

extern "C" __global__ void kimi_int4_matmul_bf16(
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int t,
    int rows,
    int cols,
    int scale_is_f32
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= rows) return;

    const int n_groups = cols >> 5;
    const unsigned long long row_byte_off = (unsigned long long)row * (unsigned long long)(cols >> 1);
    const unsigned long long row_scale_off = (unsigned long long)row * (unsigned long long)n_groups;

    for (int tok0 = 0; tok0 < t; tok0 += 4) {
        const int bt = (t - tok0) < 4 ? (t - tok0) : 4;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;

        for (int g = lane; g < n_groups; g += 32) {
            const float scale = kimi_load_scale(scales, row_scale_off + (unsigned long long)g, scale_is_f32);
            const int col_base = g << 5;
            const unsigned char* gp = packed + row_byte_off + (unsigned long long)(g << 4);
            float g0 = 0.0f;
            float g1 = 0.0f;
            float g2 = 0.0f;
            float g3 = 0.0f;

            #pragma unroll
            for (int b = 0; b < 16; ++b) {
                unsigned int byte = (unsigned int)gp[b];
                float w0 = (float)((int)(byte & 0x0fu) - 8);
                float w1 = (float)((int)((byte >> 4) & 0x0fu) - 8);
                int c = col_base + (b << 1);

                const unsigned short* x0 = x + (unsigned long long)tok0 * (unsigned long long)cols + c;
                g0 = __fmaf_rn(w0, kimi_bf16_to_f32(x0[0]), g0);
                g0 = __fmaf_rn(w1, kimi_bf16_to_f32(x0[1]), g0);
                if (bt > 1) {
                    const unsigned short* x1 = x0 + cols;
                    g1 = __fmaf_rn(w0, kimi_bf16_to_f32(x1[0]), g1);
                    g1 = __fmaf_rn(w1, kimi_bf16_to_f32(x1[1]), g1);
                }
                if (bt > 2) {
                    const unsigned short* x2 = x0 + (unsigned long long)cols * 2ULL;
                    g2 = __fmaf_rn(w0, kimi_bf16_to_f32(x2[0]), g2);
                    g2 = __fmaf_rn(w1, kimi_bf16_to_f32(x2[1]), g2);
                }
                if (bt > 3) {
                    const unsigned short* x3 = x0 + (unsigned long long)cols * 3ULL;
                    g3 = __fmaf_rn(w0, kimi_bf16_to_f32(x3[0]), g3);
                    g3 = __fmaf_rn(w1, kimi_bf16_to_f32(x3[1]), g3);
                }
            }
            sum0 = __fmaf_rn(g0, scale, sum0);
            if (bt > 1) sum1 = __fmaf_rn(g1, scale, sum1);
            if (bt > 2) sum2 = __fmaf_rn(g2, scale, sum2);
            if (bt > 3) sum3 = __fmaf_rn(g3, scale, sum3);
        }

        sum0 = kimi_warp_reduce_sum(sum0);
        if (lane == 0) out[(unsigned long long)tok0 * (unsigned long long)rows + row] = kimi_f32_to_bf16(sum0);
        if (bt > 1) {
            sum1 = kimi_warp_reduce_sum(sum1);
            if (lane == 0) out[(unsigned long long)(tok0 + 1) * (unsigned long long)rows + row] = kimi_f32_to_bf16(sum1);
        }
        if (bt > 2) {
            sum2 = kimi_warp_reduce_sum(sum2);
            if (lane == 0) out[(unsigned long long)(tok0 + 2) * (unsigned long long)rows + row] = kimi_f32_to_bf16(sum2);
        }
        if (bt > 3) {
            sum3 = kimi_warp_reduce_sum(sum3);
            if (lane == 0) out[(unsigned long long)(tok0 + 3) * (unsigned long long)rows + row] = kimi_f32_to_bf16(sum3);
        }
    }
}

// ============================================================================
// 2. RMSNorm (suporta qualquer dim >= 1 e pesos BF16 ou F32)
// ============================================================================

extern "C" __global__ void kimi_rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const void* __restrict__ w,
    unsigned short* __restrict__ out,
    int dim,
    float eps,
    int w_is_f32
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* xr = x + (unsigned long long)row * (unsigned long long)dim;
    unsigned short* orow = out + (unsigned long long)row * (unsigned long long)dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = kimi_bf16_to_f32(xr[i]);
        sum_sq = __fmaf_rn(v, v, sum_sq);
    }

    __shared__ float smem[32];
    sum_sq = kimi_warp_reduce_sum(sum_sq);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = kimi_warp_reduce_sum(val);
        if (lane == 0) {
            smem[0] = rsqrtf(val / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = kimi_bf16_to_f32(xr[i]) * inv_rms;
        float wt = kimi_load_scale(w, (unsigned long long)i, w_is_f32);
        orow[i] = kimi_f32_to_bf16(v * wt);
    }
}

// ============================================================================
// 3. RoPE par-adjacente -> metades divididas (exato com kimi_reference::rotary)
//    out[i]        = (x[2*i]   * cos - x[2*i+1] * sin) * scale
//    out[i + half] = (x[2*i+1] * cos + x[2*i]   * sin) * scale
// ============================================================================

extern "C" __global__ void kimi_rope_pair_bf16(
    unsigned short* __restrict__ x,
    const float* __restrict__ freqs,
    int n_heads,
    int head_stride,
    int nope_offset,
    int rope_dim,
    int pos,
    float scale
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int tid = threadIdx.x;
    const int half = rope_dim >> 1;
    unsigned short* head = x + (unsigned long long)h * (unsigned long long)head_stride + nope_offset;

    __shared__ unsigned short buf[2048];
    for (int i = tid; i < rope_dim; i += blockDim.x) {
        buf[i] = head[i];
    }
    __syncthreads();

    for (int i = tid; i < half; i += blockDim.x) {
        float angle = (float)pos * freqs[i];
        float s = sinf(angle);
        float c = cosf(angle);
        float a = kimi_bf16_to_f32(buf[2 * i]);
        float b = kimi_bf16_to_f32(buf[2 * i + 1]);
        head[i]        = kimi_f32_to_bf16((a * c - b * s) * scale);
        head[i + half] = kimi_f32_to_bf16((b * c + a * s) * scale);
    }
}

// ============================================================================
// 4. MLA Absorvido: absorção de Q, atenção causal comprimida, projeção de V
// ============================================================================

extern "C" __global__ void kimi_mla_absorb_q_bf16(
    const unsigned short* __restrict__ q_nope,
    const unsigned short* __restrict__ w_uk,
    unsigned short* __restrict__ q_nope_abs,
    int n_heads,
    int nope_dim,
    int kv_lora_rank
) {
    const int r_blocks = (kv_lora_rank + blockDim.x - 1) / blockDim.x;
    const int h = blockIdx.x / r_blocks;
    if (h >= n_heads) return;
    const int r = (blockIdx.x % r_blocks) * blockDim.x + threadIdx.x;
    if (r >= kv_lora_rank) return;

    const unsigned short* qh = q_nope + (unsigned long long)h * (unsigned long long)nope_dim;
    const unsigned short* wh = w_uk + (unsigned long long)h * (unsigned long long)nope_dim * (unsigned long long)kv_lora_rank;

    float sum = 0.0f;
    for (int d = 0; d < nope_dim; ++d) {
        float qv = kimi_bf16_to_f32(qh[d]);
        float wv = kimi_bf16_to_f32(wh[(unsigned long long)d * (unsigned long long)kv_lora_rank + r]);
        sum = __fmaf_rn(qv, wv, sum);
    }
    q_nope_abs[(unsigned long long)h * (unsigned long long)kv_lora_rank + r] = kimi_f32_to_bf16(sum);
}

extern "C" __global__ void kimi_mla_attn_bf16(
    const unsigned short* __restrict__ q_nope_abs,
    const unsigned short* __restrict__ q_pe,
    const unsigned short* __restrict__ kv_latent_cache,
    const unsigned short* __restrict__ k_pe_cache,
    unsigned short* __restrict__ ctx_out,
    int n_heads,
    int kv_lora_rank,
    int rope_dim,
    int seq_len,
    float attn_scale
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    const unsigned short* q_abs = q_nope_abs + (unsigned long long)h * (unsigned long long)kv_lora_rank;
    const unsigned short* q_r = q_pe + (unsigned long long)h * (unsigned long long)rope_dim;
    unsigned short* out_h = ctx_out + (unsigned long long)h * (unsigned long long)kv_lora_rank;

    __shared__ float smem[32];
    __shared__ float s_score;
    __shared__ float acc[2048];

    for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
        acc[r] = 0.0f;
    }
    __syncthreads();

    float m = -3.402823466e+38f;
    float l = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const unsigned short* kvl = kv_latent_cache + (unsigned long long)t * (unsigned long long)kv_lora_rank;
        const unsigned short* kpe = k_pe_cache + (unsigned long long)t * (unsigned long long)rope_dim;

        float dot = 0.0f;
        for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
            dot = __fmaf_rn(kimi_bf16_to_f32(q_abs[r]), kimi_bf16_to_f32(kvl[r]), dot);
        }
        for (int d = tid; d < rope_dim; d += blockDim.x) {
            dot = __fmaf_rn(kimi_bf16_to_f32(q_r[d]), kimi_bf16_to_f32(kpe[d]), dot);
        }

        dot = kimi_warp_reduce_sum(dot);
        if (lane == 0) smem[warp] = dot;
        __syncthreads();

        if (warp == 0) {
            float val = (lane < n_warps) ? smem[lane] : 0.0f;
            val = kimi_warp_reduce_sum(val);
            if (lane == 0) s_score = val * attn_scale;
        }
        __syncthreads();

        const float score = s_score;
        if (t == 0) {
            m = score;
            l = 1.0f;
            for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
                acc[r] = kimi_bf16_to_f32(kvl[r]);
            }
        } else {
            const float new_m = fmaxf(m, score);
            const float alpha = expf(m - new_m);
            const float beta = expf(score - new_m);
            for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
                acc[r] = __fmaf_rn(acc[r], alpha, beta * kimi_bf16_to_f32(kvl[r]));
            }
            l = __fmaf_rn(l, alpha, beta);
            m = new_m;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int r = tid; r < kv_lora_rank; r += blockDim.x) {
        out_h[r] = kimi_f32_to_bf16(acc[r] * inv_l);
    }
}

extern "C" __global__ void kimi_mla_project_v_bf16(
    const unsigned short* __restrict__ ctx,
    const unsigned short* __restrict__ w_uv,
    unsigned short* __restrict__ v_out,
    int n_heads,
    int v_dim,
    int kv_lora_rank
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total_rows = n_heads * v_dim;
    if (row >= total_rows) return;

    const int h = row / v_dim;
    const unsigned short* ch = ctx + (unsigned long long)h * (unsigned long long)kv_lora_rank;
    const unsigned short* wr = w_uv + (unsigned long long)row * (unsigned long long)kv_lora_rank;

    float sum = 0.0f;
    for (int r = lane; r < kv_lora_rank; r += 32) {
        sum = __fmaf_rn(kimi_bf16_to_f32(ch[r]), kimi_bf16_to_f32(wr[r]), sum);
    }
    sum = kimi_warp_reduce_sum(sum);
    if (lane == 0) {
        v_out[row] = kimi_f32_to_bf16(sum);
    }
}

// ============================================================================
// 5. Operações element-wise BF16
// ============================================================================

extern "C" __global__ void kimi_swiglu_bf16(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = kimi_bf16_to_f32(gate[i]);
    float u = kimi_bf16_to_f32(up[i]);
    out[i] = kimi_f32_to_bf16(kimi_silu(g) * u);
}

extern "C" __global__ void kimi_residual_add_bf16(
    unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = kimi_f32_to_bf16(kimi_bf16_to_f32(a[i]) + kimi_bf16_to_f32(b[i]));
}

extern "C" __global__ void kimi_weighted_add_bf16(
    unsigned short* __restrict__ dst,
    const unsigned short* __restrict__ src,
    float weight,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = kimi_bf16_to_f32(dst[i]);
    float s = kimi_bf16_to_f32(src[i]);
    dst[i] = kimi_f32_to_bf16(__fmaf_rn(weight, s, d));
}

extern "C" __global__ void kimi_copy_row_bf16(
    unsigned short* __restrict__ dst,
    const unsigned short* __restrict__ src,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[i];
}

// ============================================================================
// 6. Kernels do Vision Encoder (MoonViT3d)
// ============================================================================

extern "C" __global__ void kimi_vit_rope_2d_bf16(
    unsigned short* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int seq_len,
    int n_heads,
    int head_dim
) {
    const int half = head_dim >> 1;
    const int total = seq_len * n_heads * half;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int pair = idx % half;
    const int t = idx / half;
    const int s = t / n_heads;

    const float c = cos_tbl[(unsigned long long)s * (unsigned long long)half + pair];
    const float sn = sin_tbl[(unsigned long long)s * (unsigned long long)half + pair];

    const unsigned long long base = (unsigned long long)t * (unsigned long long)head_dim + (unsigned long long)(pair << 1);
    const float x0 = kimi_bf16_to_f32(x[base]);
    const float x1 = kimi_bf16_to_f32(x[base + 1]);
    x[base]     = kimi_f32_to_bf16(x0 * c - x1 * sn);
    x[base + 1] = kimi_f32_to_bf16(x0 * sn + x1 * c);
}

extern "C" __global__ void kimi_gelu_tanh_bf16(
    unsigned short* __restrict__ x,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = kimi_bf16_to_f32(x[i]);
    const float k = 0.7978845608028654f; // sqrt(2 / pi)
    const float inner = k * (v + 0.044715f * v * v * v);
    x[i] = kimi_f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
}

extern "C" __global__ void kimi_layernorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ out,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    const unsigned short* xr = x + (unsigned long long)row * (unsigned long long)dim;
    unsigned short* orow = out + (unsigned long long)row * (unsigned long long)dim;

    __shared__ float smem[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += kimi_bf16_to_f32(xr[i]);
    }
    sum = kimi_warp_reduce_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = kimi_warp_reduce_sum(val);
        if (lane == 0) s_mean = val / (float)dim;
    }
    __syncthreads();

    const float mean = s_mean;
    float var = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = kimi_bf16_to_f32(xr[i]) - mean;
        var = __fmaf_rn(d, d, var);
    }
    var = kimi_warp_reduce_sum(var);
    if (lane == 0) smem[warp] = var;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = kimi_warp_reduce_sum(val);
        if (lane == 0) s_inv_std = rsqrtf(val / (float)dim + eps);
    }
    __syncthreads();

    const float inv_std = s_inv_std;
    for (int i = tid; i < dim; i += blockDim.x) {
        float norm = (kimi_bf16_to_f32(xr[i]) - mean) * inv_std;
        float val = norm * kimi_bf16_to_f32(w[i]);
        if (b != 0) {
            val += kimi_bf16_to_f32(b[i]);
        }
        orow[i] = kimi_f32_to_bf16(val);
    }
}

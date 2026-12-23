// TensX Mistral 5 (`mistral_large5` / NemoChonk) Native CUDA Kernels.
// Compiled via NVRTC (-std=c++14) concatenated after tensx_kernels.cu, kimi_kernels.cu, and deepseek_kernels.cu.
// NO #include headers; pure bit-level IEEE-754 helpers; ALL symbols prefixed with ml5_.

// ============================================================================
// 1. Bit-level BF16 & warp reduction helpers
// ============================================================================

static __device__ __forceinline__ float ml5_bf16_to_f32(unsigned short w) {
    return __uint_as_float((unsigned int)w << 16);
}

static __device__ __forceinline__ unsigned short ml5_f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float ml5_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float ml5_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float ml5_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float ml5_block_sum(float v, float* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;
    v = ml5_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (tid == 0) {
        for (int w = 0; w < num_warps; ++w) {
            total += smem[w];
        }
        smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 2. Wide Residual Streams (FP32)
// ============================================================================

// Replicates BF16 token embeddings [T, H] into FP32 wide residual streams [T, S, H].
extern "C" __global__ void ml5_init_wide_streams_f32(
    const unsigned short* __restrict__ x,
    float* __restrict__ streams,
    int t,
    int num_streams,
    int hidden_size) {
    const unsigned long long total = (unsigned long long)t * (unsigned long long)num_streams * (unsigned long long)hidden_size;
    const unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= total) return;
    const unsigned long long h = idx % (unsigned long long)hidden_size;
    const unsigned long long tok = idx / ((unsigned long long)num_streams * (unsigned long long)hidden_size);
    streams[idx] = ml5_bf16_to_f32(x[tok * (unsigned long long)hidden_size + h]);
}

// Reads weighted mix of FP32 wide streams -> BF16 cast -> RMSNorm(weight, eps) -> BF16 out.
// Grid: T blocks, Block: 256 threads.
extern "C" __global__ void ml5_wide_read_rmsnorm_bf16(
    const float* __restrict__ streams,
    const unsigned short* __restrict__ read_logit,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int num_streams,
    int hidden_size,
    float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float* s_tok = streams + (unsigned long long)tok * (unsigned long long)num_streams * (unsigned long long)hidden_size;
    unsigned short* o_tok = out + (unsigned long long)tok * (unsigned long long)hidden_size;

    __shared__ float s_factors[16];
    __shared__ float s_red[16];
    if (tid < num_streams && tid < 16) {
        s_factors[tid] = ml5_sigmoid(ml5_bf16_to_f32(read_logit[tid]));
    }
    __syncthreads();

    float ss = 0.0f;
    for (int j = tid; j < hidden_size; j += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < num_streams; ++s) {
            mix = __fmaf_rn(s_factors[s], s_tok[(unsigned long long)s * (unsigned long long)hidden_size + j], mix);
        }
        float mb = ml5_bf16_to_f32(ml5_f32_to_bf16(mix));
        ss = __fmaf_rn(mb, mb, ss);
    }
    float total = ml5_block_sum(ss, s_red);
    float inv = rsqrtf(total / (float)hidden_size + eps);

    for (int j = tid; j < hidden_size; j += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < num_streams; ++s) {
            mix = __fmaf_rn(s_factors[s], s_tok[(unsigned long long)s * (unsigned long long)hidden_size + j], mix);
        }
        float mb = ml5_bf16_to_f32(ml5_f32_to_bf16(mix));
        o_tok[j] = ml5_f32_to_bf16(mb * inv * ml5_bf16_to_f32(weight[j]));
    }
}

// Writes update (+ optional extra_update) into FP32 wide streams in-place.
// retention[s] = 1 - max_forget * sigmoid(-retention_logit[s])
// write[s]     = 2 * sigmoid(write_logit[s])
extern "C" __global__ void ml5_wide_write_f32(
    float* __restrict__ streams,
    const unsigned short* __restrict__ update,
    const unsigned short* __restrict__ extra_update,
    const unsigned short* __restrict__ write_logit,
    const unsigned short* __restrict__ retention_logit,
    float max_forget,
    int t,
    int num_streams,
    int hidden_size) {
    const unsigned long long total = (unsigned long long)t * (unsigned long long)num_streams * (unsigned long long)hidden_size;
    const unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= total) return;

    const unsigned long long sh = (unsigned long long)num_streams * (unsigned long long)hidden_size;
    const unsigned long long tok = idx / sh;
    const unsigned long long rem = idx - tok * sh;
    const int s = (int)(rem / (unsigned long long)hidden_size);
    const unsigned long long h = rem - (unsigned long long)s * (unsigned long long)hidden_size;

    const unsigned long long u_idx = tok * (unsigned long long)hidden_size + h;
    float u = ml5_bf16_to_f32(update[u_idx]);
    if (extra_update != 0) {
        u += ml5_bf16_to_f32(extra_update[u_idx]);
    }
    float w = 2.0f * ml5_sigmoid(ml5_bf16_to_f32(write_logit[s]));
    float ret = 1.0f - max_forget * ml5_sigmoid(-ml5_bf16_to_f32(retention_logit[s]));
    streams[idx] = __fmaf_rn(u, w, streams[idx] * ret);
}

// ============================================================================
// 3. Clamped Squared ReLU activation (BF16 in-place)
// ============================================================================

extern "C" __global__ void ml5_clamped_relu2_bf16(
    unsigned short* __restrict__ x,
    int n,
    float clamp_scale,
    float inv_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = ml5_bf16_to_f32(x[i]);
    float clamped = ml5_bf16_to_f32(ml5_f32_to_bf16(clamp_scale * tanhf(v * inv_scale)));
    float r = (clamped > 0.0f) ? clamped : 0.0f;
    x[i] = ml5_f32_to_bf16(r * r);
}

// ============================================================================
// 4. GDP RMSNormGated with norm_before_gate = False
// ============================================================================
// out = rms_norm(x * silu(gate), eps) * weight[head]
// Grid: num_rows (= T * n_heads), Block: 64 or 128 threads.
extern "C" __global__ void ml5_rmsnorm_gated_before_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int n_heads,
    int head_dim,
    float eps) {
    const int row = blockIdx.x;
    const int head = row % n_heads;
    const int tid = threadIdx.x;
    const unsigned short* xr = x + (unsigned long long)row * (unsigned long long)head_dim;
    const unsigned short* gr = gate + (unsigned long long)row * (unsigned long long)head_dim;
    const unsigned short* wr = weight + (unsigned long long)head * (unsigned long long)head_dim;
    unsigned short* orow = out + (unsigned long long)row * (unsigned long long)head_dim;

    __shared__ float s_red[16];
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float g = ml5_bf16_to_f32(gr[i]);
        float xg = ml5_bf16_to_f32(xr[i]) * (g * ml5_sigmoid(g));
        ss = __fmaf_rn(xg, xg, ss);
    }
    float total = ml5_block_sum(ss, s_red);
    float inv = rsqrtf(total / (float)head_dim + eps);

    for (int i = tid; i < head_dim; i += blockDim.x) {
        float g = ml5_bf16_to_f32(gr[i]);
        float xg = ml5_bf16_to_f32(xr[i]) * (g * ml5_sigmoid(g));
        orow[i] = ml5_f32_to_bf16(xg * inv * ml5_bf16_to_f32(wr[i]));
    }
}

// ============================================================================
// 5. Gated DeltaProduct (GDP) 1-token recurrence (FP32 state)
// ============================================================================
// Single decay applied BEFORE m=0; H Householder delta-rule updates; final q readout.
// q:       BF16 [n_heads, qk_dim]
// k:       BF16 [n_heads, num_householder, qk_dim]
// v:       BF16 [n_heads, num_householder, v_dim]
// decay:   BF16 [n_heads]
// beta:    BF16 [n_heads, num_householder]
// a_log:   BF16 [n_heads]
// dt_bias: BF16 [n_heads]
// state:   FP32 [n_heads, qk_dim, v_dim]
// out:     BF16 [n_heads, v_dim]
// Requires qk_dim <= 128, v_dim <= 128.
// Grid: n_heads blocks, Block: 128 threads.
extern "C" __global__ void ml5_gdp_step_f32(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const unsigned short* __restrict__ decay,
    const unsigned short* __restrict__ beta,
    const unsigned short* __restrict__ a_log,
    const unsigned short* __restrict__ dt_bias,
    float* __restrict__ state,
    unsigned short* __restrict__ out,
    int n_heads,
    int qk_dim,
    int v_dim,
    int num_householder,
    int has_lower_bound,
    float lower_bound) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int tid = threadIdx.x;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_red[4];
    __shared__ float s_decay_factor;
    __shared__ float s_beta_m;

    if (tid == 0) {
        float x_d = ml5_bf16_to_f32(decay[h]) + ml5_bf16_to_f32(dt_bias[h]);
        float log_decay = -expf(ml5_bf16_to_f32(a_log[h])) * ml5_softplus(x_d);
        if (has_lower_bound && log_decay < lower_bound) {
            log_decay = lower_bound;
        }
        s_decay_factor = expf(log_decay);
    }
    __syncthreads();

    float* S = state + (unsigned long long)h * (unsigned long long)qk_dim * (unsigned long long)v_dim;
    const float decay_factor = s_decay_factor;

    // 1. Apply token decay ONCE before Householder step 0.
    const int state_elems = qk_dim * v_dim;
    for (int idx = tid; idx < state_elems; idx += blockDim.x) {
        S[idx] *= decay_factor;
    }
    __syncthreads();

    // 2. Apply num_householder delta-rule updates.
    for (int m = 0; m < num_householder; ++m) {
        const unsigned short* k_ptr = k + ((unsigned long long)h * (unsigned long long)num_householder + (unsigned long long)m) * (unsigned long long)qk_dim;
        const unsigned short* v_ptr = v + ((unsigned long long)h * (unsigned long long)num_householder + (unsigned long long)m) * (unsigned long long)v_dim;

        float kv = (tid < qk_dim) ? ml5_bf16_to_f32(k_ptr[tid]) : 0.0f;
        float k_ss = ml5_block_sum(kv * kv, s_red);
        if (tid < qk_dim) {
            s_k[tid] = kv * rsqrtf(k_ss + 1e-6f);
        }
        if (tid < v_dim) {
            s_v[tid] = ml5_bf16_to_f32(v_ptr[tid]);
        }
        if (tid == 0) {
            float b_raw = ml5_bf16_to_f32(beta[h * num_householder + m]);
            s_beta_m = ml5_sigmoid(b_raw);
        }
        __syncthreads();

        const float beta_m = s_beta_m;
        if (tid < v_dim) {
            float kv_mem = 0.0f;
            for (int ki = 0; ki < qk_dim; ++ki) {
                kv_mem = __fmaf_rn(S[ki * v_dim + tid], s_k[ki], kv_mem);
            }
            float delta = (s_v[tid] - kv_mem) * beta_m;
            for (int ki = 0; ki < qk_dim; ++ki) {
                S[ki * v_dim + tid] = __fmaf_rn(s_k[ki], delta, S[ki * v_dim + tid]);
            }
        }
        __syncthreads();
    }

    // 3. Readout with L2-normalized q scaled by rsqrt(qk_dim).
    const unsigned short* q_ptr = q + (unsigned long long)h * (unsigned long long)qk_dim;
    float qv = (tid < qk_dim) ? ml5_bf16_to_f32(q_ptr[tid]) : 0.0f;
    float q_ss = ml5_block_sum(qv * qv, s_red);
    if (tid < qk_dim) {
        s_q[tid] = qv * rsqrtf(q_ss + 1e-6f) * rsqrtf((float)qk_dim);
    }
    __syncthreads();

    if (tid < v_dim) {
        float acc = 0.0f;
        for (int ki = 0; ki < qk_dim; ++ki) {
            acc = __fmaf_rn(S[ki * v_dim + tid], s_q[ki], acc);
        }
        out[(unsigned long long)h * (unsigned long long)v_dim + (unsigned long long)tid] = ml5_f32_to_bf16(acc);
    }
}

// ============================================================================
// 6. LayerNorm (for DSA Indexer q_input_norm and k_norm)
// ============================================================================

extern "C" __global__ void ml5_layernorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ out,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* xr = x + (unsigned long long)row * (unsigned long long)dim;
    unsigned short* orow = out + (unsigned long long)row * (unsigned long long)dim;

    __shared__ float s_red[16];
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += ml5_bf16_to_f32(xr[i]);
    }
    float mean = ml5_block_sum(sum, s_red) / (float)dim;

    float var_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = ml5_bf16_to_f32(xr[i]) - mean;
        var_sum = __fmaf_rn(d, d, var_sum);
    }
    float rstd = rsqrtf(ml5_block_sum(var_sum, s_red) / (float)dim + eps);

    for (int i = tid; i < dim; i += blockDim.x) {
        float y = (ml5_bf16_to_f32(xr[i]) - mean) * rstd;
        y = y * ml5_bf16_to_f32(weight[i]);
        if (bias != 0) {
            y += ml5_bf16_to_f32(bias[i]);
        }
        orow[i] = ml5_f32_to_bf16(y);
    }
}

// ============================================================================
// 7. DSA Indexer Score (NoPE) & Sparse MQA Attention (NoPE)
// ============================================================================

// scores[p] = sum_{h=0..n_idx_heads-1} (weights[h] * weights_scale) * relu(dot(q_idx[h], k_cache[p]))
extern "C" __global__ void ml5_indexer_score_bf16(
    const unsigned short* __restrict__ q_idx,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ weights,
    float* __restrict__ scores,
    int seq_len,
    int n_idx_heads,
    int idx_dim,
    float weights_scale) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= seq_len) return;
    const unsigned short* kp = k_cache + (unsigned long long)pos * (unsigned long long)idx_dim;
    float total = 0.0f;
    for (int h = 0; h < n_idx_heads; ++h) {
        const unsigned short* qp = q_idx + (unsigned long long)h * (unsigned long long)idx_dim;
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            dot = __fmaf_rn(ml5_bf16_to_f32(qp[d]), ml5_bf16_to_f32(kp[d]), dot);
        }
        if (dot > 0.0f) {
            total = __fmaf_rn(ml5_bf16_to_f32(weights[h]) * weights_scale, dot, total);
        }
    }
    scores[pos] = total;
}

// NoPE Sparse MQA / GQA attention for 1 token over selected positions (or 0..n_sel-1 if topk_indices == 0).
// Grid: n_heads blocks, Block: 128 threads. Supports head_dim <= 256.
extern "C" __global__ void ml5_sparse_mqa_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    const int* __restrict__ topk_indices,
    unsigned short* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int n_sel,
    float scale) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int tid = threadIdx.x;
    const int kv_h = h / (n_heads / n_kv_heads);
    const unsigned short* qp = q + (unsigned long long)h * (unsigned long long)head_dim;
    unsigned short* op = out + (unsigned long long)h * (unsigned long long)head_dim;

    __shared__ float s_q[256];
    __shared__ float s_red[4];
    __shared__ float s_m;
    __shared__ float s_l;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = ml5_bf16_to_f32(qp[d]);
    }
    if (tid == 0) {
        s_m = -1e30f;
        s_l = 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = tid;
    const int d1 = tid + 128;

    for (int idx = 0; idx < n_sel; ++idx) {
        const int pos = (topk_indices != 0) ? topk_indices[idx] : idx;
        if (pos < 0) continue;
        const unsigned long long kv_off = ((unsigned long long)pos * (unsigned long long)n_kv_heads + (unsigned long long)kv_h) * (unsigned long long)head_dim;
        const unsigned short* kp = k_cache + kv_off;
        const unsigned short* vp = v_cache + kv_off;

        float dot = 0.0f;
        if (d0 < head_dim) dot = __fmaf_rn(s_q[d0], ml5_bf16_to_f32(kp[d0]), dot);
        if (d1 < head_dim) dot = __fmaf_rn(s_q[d1], ml5_bf16_to_f32(kp[d1]), dot);
        float score = ml5_block_sum(dot, s_red) * scale;

        float old_m = s_m;
        float new_m = (score > old_m) ? score : old_m;
        float alpha = (old_m < -1e29f) ? 0.0f : expf(old_m - new_m);
        float p = expf(score - new_m);

        if (d0 < head_dim) acc0 = __fmaf_rn(p, ml5_bf16_to_f32(vp[d0]), acc0 * alpha);
        if (d1 < head_dim) acc1 = __fmaf_rn(p, ml5_bf16_to_f32(vp[d1]), acc1 * alpha);
        if (tid == 0) {
            s_l = s_l * alpha + p;
            s_m = new_m;
        }
        __syncthreads();
    }

    float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    if (d0 < head_dim) op[d0] = ml5_f32_to_bf16(acc0 * inv_l);
    if (d1 < head_dim) op[d1] = ml5_f32_to_bf16(acc1 * inv_l);
}

// ============================================================================
// 8. BF16 Matvec -> FP32 (for router logits and FP32 lm_head)
// ============================================================================

extern "C" __global__ void ml5_bf16_matvec_f32(
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= rows) return;
    const unsigned short* w_row = w + (unsigned long long)row * (unsigned long long)cols;
    float acc = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        acc = __fmaf_rn(ml5_bf16_to_f32(w_row[col]), ml5_bf16_to_f32(x[col]), acc);
    }
    acc = ml5_warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

// BF16 Matvec -> BF16 (general dense linear projection for unquantized BF16 weights).
extern "C" __global__ void ml5_bf16_matvec_bf16(
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int rows,
    int cols) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= rows) return;
    const unsigned short* w_row = w + (unsigned long long)row * (unsigned long long)cols;
    float acc = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        acc = __fmaf_rn(ml5_bf16_to_f32(w_row[col]), ml5_bf16_to_f32(x[col]), acc);
    }
    acc = ml5_warp_sum(acc);
    if (lane == 0) {
        out[row] = ml5_f32_to_bf16(acc);
    }
}

// GELU tanh approximation (used by Mistral 5 Pixtral vision adapter).
extern "C" __global__ void ml5_gelu_tanh_bf16(
    unsigned short* __restrict__ x,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = ml5_bf16_to_f32(x[i]);
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    x[i] = ml5_f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
}

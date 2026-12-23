// TensX Native CUDA Kernels (WXE1 Fused BF16 + Qwen3 Transformer Ops)
// Compilado via NVRTC diretamente para a arquitetura da GPU ativa (ex.: sm_89).

__device__ __forceinline__ float bf16_to_f32(unsigned short word) {
    return __uint_as_float((unsigned int)word << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ unsigned long long load_tbl64(const unsigned char* __restrict__ table) {
    unsigned int lo = (unsigned int)table[0]
                    | ((unsigned int)table[1] << 8)
                    | ((unsigned int)table[2] << 16)
                    | ((unsigned int)table[3] << 24);
    unsigned int hi = (unsigned int)table[4]
                    | ((unsigned int)table[5] << 8)
                    | ((unsigned int)table[6] << 16);
    return (unsigned long long)lo | ((unsigned long long)hi << 32);
}

// ============================================================================
// 1. Kernels WXE1 Exatos (idênticos bit a bit à redução validada na RTX 4070)
// ============================================================================

extern "C" __global__ void unpack_vector(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    unsigned short* __restrict__ output,
    int tiles) {
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (tile >= tiles) return;
    const unsigned long long tbl64 = load_tbl64(table);
    const unsigned long long idx = (unsigned long long)tile * 32ULL + lane;
    const unsigned char* p = codes + idx * 3ULL;
    unsigned int bits = (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16);
    unsigned int hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
    uint2 bytes = reinterpret_cast<const uint2*>(common)[idx];
    unsigned int count = __popc(hits);
    unsigned int prefix = count;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        unsigned int prev = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += prev;
    }
    unsigned int esc_ptr = offsets[tile] + prefix - count;
    unsigned int pairs[4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int code = (bits >> (3 * i)) & 7u;
        unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                       : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
        unsigned int c = ((i < 4 ? bytes.x : bytes.y) >> (8 * (i & 3))) & 255u;
        unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
        if ((i & 1) == 0) pairs[i >> 1] = word; else pairs[i >> 1] |= (word << 16);
    }
    reinterpret_cast<uint4*>(output)[idx] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

extern "C" __global__ void __launch_bounds__(128, 12) fused_opt_w16(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int hlane = lane & 15;
    const int warp_in_block = threadIdx.x >> 5;
    const int half_in_block = (warp_in_block << 1) | half;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int row = (warp_id << 1) | half;
    if (row >= rows) return;

    const int tiles_per_row = cols >> 8;
    __shared__ unsigned short smem[8][256];
    const unsigned long long tbl64 = load_tbl64(table);

    const int u32_0 = (6 * hlane) >> 2;
    const int u32_1 = u32_0 + 1;
    const int odd_h = hlane & 1;
    const unsigned int hmask = half ? 0xffff0000u : 0x0000ffffu;
    const uint4* common_u4 = reinterpret_cast<const uint4*>(common);
    const uint2* codes_u2 = reinterpret_cast<const uint2*>(codes);

    const unsigned long long row_tile_base = (unsigned long long)row * tiles_per_row;
    float sum = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const unsigned long long tile = row_tile_base + t;
        uint4 cbytes = common_u4[tile * 16ULL + hlane];
        uint2 cw = (hlane < 12) ? codes_u2[tile * 12ULL + hlane] : make_uint2(0u, 0u);
        unsigned int tile_off = (hlane == 0) ? offsets[tile] : 0u;
        tile_off = __shfl_sync(hmask, tile_off, 0, 16);

        unsigned int e0 = __shfl_sync(hmask, cw.x, u32_0 >> 1, 16);
        unsigned int o0 = __shfl_sync(hmask, cw.y, u32_0 >> 1, 16);
        unsigned int w0 = (u32_0 & 1) ? o0 : e0;
        unsigned int e1 = __shfl_sync(hmask, cw.x, u32_1 >> 1, 16);
        unsigned int o1 = __shfl_sync(hmask, cw.y, u32_1 >> 1, 16);
        unsigned int w1 = (u32_1 & 1) ? o1 : e1;

        unsigned int lo24 = (!odd_h) ? (w0 & 0xffffffu) : (((w0 >> 16) | (w1 << 16)) & 0xffffffu);
        unsigned int hi24 = (!odd_h) ? (((w0 >> 24) | (w1 << 8)) & 0xffffffu) : ((w1 >> 8) & 0xffffffu);

        unsigned int hits0 = lo24 & (lo24 >> 1) & (lo24 >> 2) & 0x249249u;
        unsigned int hits1 = hi24 & (hi24 >> 1) & (hi24 >> 2) & 0x249249u;
        unsigned int count = __popc(hits0) + __popc(hits1);
        unsigned int prefix = count;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            unsigned int prev = __shfl_up_sync(hmask, prefix, d, 16);
            if (hlane >= d) prefix += prev;
        }
        unsigned int esc_ptr = tile_off + prefix - count;

        unsigned int p0[4], p1[4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (lo24 >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) p0[i >> 1] = word; else p0[i >> 1] |= (word << 16);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (hi24 >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.z : cbytes.w) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) p1[i >> 1] = word; else p1[i >> 1] |= (word << 16);
        }
        uint4* dst4 = reinterpret_cast<uint4*>(&smem[half_in_block][hlane * 16]);
        dst4[0] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        dst4[1] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
        __syncwarp(hmask);

        const int col_base = t << 8;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            int pos = (g << 4) + hlane;
            sum = __fmaf_rn(bf16_to_f32(smem[half_in_block][pos]), bf16_to_f32(input[col_base + pos]), sum);
        }
        __syncwarp(hmask);
    }
    #pragma unroll
    for (int d = 8; d; d >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(hmask, sum, d, 16));
    if (hlane == 0) output[row] = f32_to_bf16(sum);
}

// Especializações ultrarrápidas (2 linhas/warp, zero branch interno, 100% bandwidth-bound)
// para verificação especulativa MTP T=2 e T=3 sobre WXE1!
template <int BT>
__device__ __forceinline__ void fused_opt_w16_small_t(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int hlane = lane & 15;
    const int warp_in_block = threadIdx.x >> 5;
    const int half_in_block = (warp_in_block << 1) | half;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int row = (warp_id << 1) | half;
    if (row >= rows) return;

    const int tiles_per_row = cols >> 8;
    __shared__ unsigned short smem[8][256];
    const unsigned long long tbl64 = load_tbl64(table);

    const int u32_0 = (6 * hlane) >> 2;
    const int u32_1 = u32_0 + 1;
    const int odd_h = hlane & 1;
    const unsigned int hmask = half ? 0xffff0000u : 0x0000ffffu;
    const uint4* common_u4 = reinterpret_cast<const uint4*>(common);
    const uint2* codes_u2 = reinterpret_cast<const uint2*>(codes);

    const unsigned long long row_tile_base = (unsigned long long)row * tiles_per_row;
    float sum[BT];
    #pragma unroll
    for (int b = 0; b < BT; ++b) sum[b] = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const unsigned long long tile = row_tile_base + t;
        uint4 cbytes = common_u4[tile * 16ULL + hlane];
        uint2 cw = (hlane < 12) ? codes_u2[tile * 12ULL + hlane] : make_uint2(0u, 0u);
        unsigned int tile_off = (hlane == 0) ? offsets[tile] : 0u;
        tile_off = __shfl_sync(hmask, tile_off, 0, 16);

        unsigned int e0 = __shfl_sync(hmask, cw.x, u32_0 >> 1, 16);
        unsigned int o0 = __shfl_sync(hmask, cw.y, u32_0 >> 1, 16);
        unsigned int w0 = (u32_0 & 1) ? o0 : e0;
        unsigned int e1 = __shfl_sync(hmask, cw.x, u32_1 >> 1, 16);
        unsigned int o1 = __shfl_sync(hmask, cw.y, u32_1 >> 1, 16);
        unsigned int w1 = (u32_1 & 1) ? o1 : e1;

        unsigned int lo24 = (!odd_h) ? (w0 & 0xffffffu) : (((w0 >> 16) | (w1 << 16)) & 0xffffffu);
        unsigned int hi24 = (!odd_h) ? (((w0 >> 24) | (w1 << 8)) & 0xffffffu) : ((w1 >> 8) & 0xffffffu);

        unsigned int hits0 = lo24 & (lo24 >> 1) & (lo24 >> 2) & 0x249249u;
        unsigned int hits1 = hi24 & (hi24 >> 1) & (hi24 >> 2) & 0x249249u;
        unsigned int count = __popc(hits0) + __popc(hits1);
        unsigned int prefix = count;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            unsigned int prev = __shfl_up_sync(hmask, prefix, d, 16);
            if (hlane >= d) prefix += prev;
        }
        unsigned int esc_ptr = tile_off + prefix - count;

        unsigned int p0[4], p1[4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (lo24 >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) p0[i >> 1] = word; else p0[i >> 1] |= (word << 16);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (hi24 >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.z : cbytes.w) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) p1[i >> 1] = word; else p1[i >> 1] |= (word << 16);
        }
        uint4* dst4 = reinterpret_cast<uint4*>(&smem[half_in_block][hlane * 16]);
        dst4[0] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        dst4[1] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
        __syncwarp(hmask);

        const int col_base = t << 8;
        const unsigned long long cstride = (unsigned long long)cols;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            int pos = (g << 4) + hlane;
            float wv = bf16_to_f32(smem[half_in_block][pos]);
            const unsigned short* xptr = input + (col_base + pos);
            #pragma unroll
            for (int b = 0; b < BT; ++b) {
                sum[b] = __fmaf_rn(wv, bf16_to_f32(xptr[(unsigned long long)b * cstride]), sum[b]);
            }
        }
        __syncwarp(hmask);
    }
    const unsigned long long rstride = (unsigned long long)rows;
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
        float s = sum[b];
        #pragma unroll
        for (int d = 8; d; d >>= 1)
            s = __fadd_rn(s, __shfl_down_sync(hmask, s, d, 16));
        if (hlane == 0) output[(unsigned long long)b * rstride + row] = f32_to_bf16(s);
    }
}

extern "C" __global__ void __launch_bounds__(128, 12) fused_opt_w16_b2(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
    fused_opt_w16_small_t<2>(common, codes, escapes, table, offsets, input, output, rows, cols);
}

extern "C" __global__ void __launch_bounds__(128, 12) fused_opt_w16_b3(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
    fused_opt_w16_small_t<3>(common, codes, escapes, table, offsets, input, output, rows, cols);
}

extern "C" __global__ void __launch_bounds__(128, 10) fused_opt_w16_b4(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
    fused_opt_w16_small_t<4>(common, codes, escapes, table, offsets, input, output, rows, cols);
}

extern "C" __global__ void __launch_bounds__(128, 12) fused_opt_w32(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total_warps = gridDim.x * (blockDim.x >> 5);
    const int tiles_per_row = cols >> 8;

    __shared__ unsigned short smem[4][256];
    const unsigned long long tbl64 = load_tbl64(table);
    const int word_idx = (3 * lane) >> 2;
    const int byte_shift = ((3 * lane) & 3) * 8;
    const int next_word_idx = (word_idx < 23) ? (word_idx + 1) : 23;
    const uint2* common_u2 = reinterpret_cast<const uint2*>(common);
    const unsigned int* codes_u32 = reinterpret_cast<const unsigned int*>(codes);

    for (int row = warp_id; row < rows; row += total_warps) {
        const unsigned long long row_tile_base = (unsigned long long)row * tiles_per_row;
        float sum = 0.0f;
        for (int t = 0; t < tiles_per_row; ++t) {
            const unsigned long long tile = row_tile_base + t;
            uint2 cbytes = common_u2[tile * 32ULL + lane];
            unsigned int cword = (lane < 24) ? codes_u32[tile * 24ULL + lane] : 0u;
            unsigned int tile_off = (lane == 0) ? offsets[tile] : 0u;
            tile_off = __shfl_sync(0xffffffffu, tile_off, 0);

            unsigned int w0 = __shfl_sync(0xffffffffu, cword, word_idx);
            unsigned int w1 = __shfl_sync(0xffffffffu, cword, next_word_idx);
            unsigned int bits = __funnelshift_r(w0, w1, byte_shift) & 0xffffffu;

            unsigned int hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
            unsigned int count = __popc(hits);
            unsigned int prefix = count;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                unsigned int prev = __shfl_up_sync(0xffffffffu, prefix, d);
                if (lane >= d) prefix += prev;
            }
            unsigned int esc_ptr = tile_off + prefix - count;

            unsigned int pairs[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned int code = (bits >> (3 * i)) & 7u;
                unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                               : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
                unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
                unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
                if ((i & 1) == 0) pairs[i >> 1] = word; else pairs[i >> 1] |= (word << 16);
            }
            *reinterpret_cast<uint4*>(&smem[warp_in_block][lane * 8]) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            __syncwarp();

            const int col_base = t << 8;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                int pos = (g << 5) + lane;
                sum = __fmaf_rn(bf16_to_f32(smem[warp_in_block][pos]), bf16_to_f32(input[col_base + pos]), sum);
            }
            __syncwarp();
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d));
        if (lane == 0) output[row] = f32_to_bf16(sum);
    }
}

// Kernel fundido WXE1 para pequenos lotes (2 <= batch <= 8, ex.: verificação especulativa):
// Lê os pesos compactados WXE1 UMA ÚNICA VEZ da VRAM e calcula todos os `batch` vetores de saída
// usando a mesma ordem de redução do fused_opt_w32 (zero unpack intermediário, zero cuBLAS).
extern "C" __global__ void __launch_bounds__(128, 8) fused_opt_w32_batch(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols, int batch) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int total_warps = gridDim.x * (blockDim.x >> 5);
    const int tiles_per_row = cols >> 8;

    __shared__ unsigned short smem[4][256];
    const unsigned long long tbl64 = load_tbl64(table);
    const int word_idx = (3 * lane) >> 2;
    const int byte_shift = ((3 * lane) & 3) * 8;
    const int next_word_idx = (word_idx < 23) ? (word_idx + 1) : 23;
    const uint2* common_u2 = reinterpret_cast<const uint2*>(common);
    const unsigned int* codes_u32 = reinterpret_cast<const unsigned int*>(codes);

    for (int row = warp_id; row < rows; row += total_warps) {
        const unsigned long long row_tile_base = (unsigned long long)row * tiles_per_row;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        float sum4 = 0.0f, sum5 = 0.0f, sum6 = 0.0f, sum7 = 0.0f;
        for (int t = 0; t < tiles_per_row; ++t) {
            const unsigned long long tile = row_tile_base + t;
            uint2 cbytes = common_u2[tile * 32ULL + lane];
            unsigned int cword = (lane < 24) ? codes_u32[tile * 24ULL + lane] : 0u;
            unsigned int tile_off = (lane == 0) ? offsets[tile] : 0u;
            tile_off = __shfl_sync(0xffffffffu, tile_off, 0);

            unsigned int w0 = __shfl_sync(0xffffffffu, cword, word_idx);
            unsigned int w1 = __shfl_sync(0xffffffffu, cword, next_word_idx);
            unsigned int bits = __funnelshift_r(w0, w1, byte_shift) & 0xffffffu;

            unsigned int hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
            unsigned int count = __popc(hits);
            unsigned int prefix = count;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                unsigned int prev = __shfl_up_sync(0xffffffffu, prefix, d);
                if (lane >= d) prefix += prev;
            }
            unsigned int esc_ptr = tile_off + prefix - count;

            unsigned int pairs[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned int code = (bits >> (3 * i)) & 7u;
                unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                               : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
                unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
                unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
                if ((i & 1) == 0) pairs[i >> 1] = word; else pairs[i >> 1] |= (word << 16);
            }
            *reinterpret_cast<uint4*>(&smem[warp_in_block][lane * 8]) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            __syncwarp();

            const int col_base = t << 8;
            const unsigned long long cstride = (unsigned long long)cols;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                int pos = (g << 5) + lane;
                float wv = bf16_to_f32(smem[warp_in_block][pos]);
                const unsigned short* xptr = input + (col_base + pos);
                sum0 = __fmaf_rn(wv, bf16_to_f32(xptr[0]), sum0);
                if (batch > 1) sum1 = __fmaf_rn(wv, bf16_to_f32(xptr[cstride]), sum1);
                if (batch > 2) sum2 = __fmaf_rn(wv, bf16_to_f32(xptr[2ULL * cstride]), sum2);
                if (batch > 3) sum3 = __fmaf_rn(wv, bf16_to_f32(xptr[3ULL * cstride]), sum3);
                if (batch > 4) sum4 = __fmaf_rn(wv, bf16_to_f32(xptr[4ULL * cstride]), sum4);
                if (batch > 5) sum5 = __fmaf_rn(wv, bf16_to_f32(xptr[5ULL * cstride]), sum5);
                if (batch > 6) sum6 = __fmaf_rn(wv, bf16_to_f32(xptr[6ULL * cstride]), sum6);
                if (batch > 7) sum7 = __fmaf_rn(wv, bf16_to_f32(xptr[7ULL * cstride]), sum7);
            }
            __syncwarp();
        }
        const unsigned long long rstride = (unsigned long long)rows;
        #define REDUCE_AND_STORE(B_IDX, ACC) \
            if (batch > (B_IDX)) { \
                float s_ = (ACC); \
                for (int d = 16; d; d >>= 1) \
                    s_ = __fadd_rn(s_, __shfl_down_sync(0xffffffffu, s_, d)); \
                if (lane == 0) output[(unsigned long long)(B_IDX) * rstride + row] = f32_to_bf16(s_); \
            }
        REDUCE_AND_STORE(0, sum0);
        REDUCE_AND_STORE(1, sum1);
        REDUCE_AND_STORE(2, sum2);
        REDUCE_AND_STORE(3, sum3);
        REDUCE_AND_STORE(4, sum4);
        REDUCE_AND_STORE(5, sum5);
        REDUCE_AND_STORE(6, sum6);
        REDUCE_AND_STORE(7, sum7);
        #undef REDUCE_AND_STORE
    }
}

extern "C" __global__ void __launch_bounds__(512, 3) fused_opt_mma16(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int rows, int cols) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_base = blockIdx.x * 16;
    if (row_base >= rows) return;

    __shared__ unsigned short smem[16][256];
    const unsigned long long tbl64 = load_tbl64(table);

    const int word_idx = (3 * lane) >> 2;
    const int byte_shift = ((3 * lane) & 3) * 8;
    const int next_word_idx = (word_idx < 23) ? (word_idx + 1) : 23;
    const uint2* common_u2 = reinterpret_cast<const uint2*>(common);
    const unsigned int* codes_u32 = reinterpret_cast<const unsigned int*>(codes);

    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;
    const int c0 = tid_in_group * 2;
    const int c1 = c0 + 8;
    const int tiles_per_row = cols >> 8;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const unsigned long long tile = (unsigned long long)(row_base + warp) * tiles_per_row + t;
        uint2 cbytes = common_u2[tile * 32ULL + lane];
        unsigned int cword = (lane < 24) ? codes_u32[tile * 24ULL + lane] : 0u;
        unsigned int tile_off = (lane == 0) ? offsets[tile] : 0u;
        tile_off = __shfl_sync(0xffffffffu, tile_off, 0);

        unsigned int w0 = __shfl_sync(0xffffffffu, cword, word_idx);
        unsigned int w1 = __shfl_sync(0xffffffffu, cword, next_word_idx);
        unsigned int bits = __funnelshift_r(w0, w1, byte_shift) & 0xffffffu;

        unsigned int hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
        unsigned int count = __popc(hits);
        unsigned int prefix = count;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            unsigned int prev = __shfl_up_sync(0xffffffffu, prefix, d);
            if (lane >= d) prefix += prev;
        }
        unsigned int esc_ptr = tile_off + prefix - count;

        unsigned int pairs[4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (bits >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) pairs[i >> 1] = word; else pairs[i >> 1] |= (word << 16);
        }
        *reinterpret_cast<uint4*>(&smem[warp][lane * 8]) =
            make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        __syncthreads();

        if (warp == 0) {
            const int col_base = t << 8;
            #pragma unroll
            for (int kc = 0; kc < 16; ++kc) {
                const int k0 = (kc << 4) + c0;
                const int k1 = (kc << 4) + c1;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem[groupID][k0]);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem[groupID + 8][k0]);
                unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem[groupID][k1]);
                unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem[groupID + 8][k1]);
                unsigned int b0 = (groupID == 0) ? *reinterpret_cast<const unsigned int*>(input + col_base + k0) : 0u;
                unsigned int b1 = (groupID == 0) ? *reinterpret_cast<const unsigned int*>(input + col_base + k1) : 0u;

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }
    if (warp == 0 && tid_in_group == 0) {
        output[row_base + groupID] = f32_to_bf16(d0);
        output[row_base + groupID + 8] = f32_to_bf16(d2);
    }
#endif
}

extern "C" __global__ void embed_gather_wxe1(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const int* __restrict__ token_ids,
    unsigned short* __restrict__ output,
    int num_tokens, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int tiles_per_row = cols >> 8;
    const int total_work = num_tokens * tiles_per_row;
    if (warp_id >= total_work) return;

    const int tok_idx = warp_id / tiles_per_row;
    const int t = warp_id - tok_idx * tiles_per_row;
    const int row = token_ids[tok_idx];
    const unsigned long long tile = (unsigned long long)row * tiles_per_row + t;

    const unsigned long long tbl64 = load_tbl64(table);
    const int word_idx = (3 * lane) >> 2;
    const int byte_shift = ((3 * lane) & 3) * 8;
    const int next_word_idx = (word_idx < 23) ? (word_idx + 1) : 23;

    uint2 cbytes = reinterpret_cast<const uint2*>(common)[tile * 32ULL + lane];
    unsigned int cword = (lane < 24) ? reinterpret_cast<const unsigned int*>(codes)[tile * 24ULL + lane] : 0u;
    unsigned int tile_off = (lane == 0) ? offsets[tile] : 0u;
    tile_off = __shfl_sync(0xffffffffu, tile_off, 0);

    unsigned int w0 = __shfl_sync(0xffffffffu, cword, word_idx);
    unsigned int w1 = __shfl_sync(0xffffffffu, cword, next_word_idx);
    unsigned int bits = __funnelshift_r(w0, w1, byte_shift) & 0xffffffu;

    unsigned int hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
    unsigned int count = __popc(hits);
    unsigned int prefix = count;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        unsigned int prev = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += prev;
    }
    unsigned int esc_ptr = tile_off + prefix - count;

    unsigned int pairs[4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int code = (bits >> (3 * i)) & 7u;
        unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                       : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
        unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
        unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
        if ((i & 1) == 0) pairs[i >> 1] = word; else pairs[i >> 1] |= (word << 16);
    }
    unsigned long long out_u4_idx = ((unsigned long long)tok_idx * tiles_per_row + t) * 32ULL + lane;
    reinterpret_cast<uint4*>(output)[out_u4_idx] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// ============================================================================
// 2. Kernels Transformer Qwen3 Fundidos em CUDA C++ (BF16 I/O, FP32 acum.)
// ============================================================================

// RMSNorm: 1 bloco de 256 threads por token.
extern "C" __global__ void rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int hidden, float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* x_row = x + (unsigned long long)tok * hidden;
    unsigned short* out_row = out + (unsigned long long)tok * hidden;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(x_row[i]);
        sum_sq = __fmaf_rn(v, v, sum_sq);
    }
    // Redução intra-bloco (256 threads = 8 warps)
    for (int d = 16; d > 0; d >>= 1)
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, d);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid < 8) {
        float val = warp_sums[tid];
        for (int d = 4; d > 0; d >>= 1)
            val += __shfl_down_sync(0xffu, val, d);
        if (tid == 0) warp_sums[0] = rsqrtf(val / (float)hidden + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(x_row[i]) * inv_rms;
        float w = bf16_to_f32(weight[i]);
        // Qwen3RMSNorm: weight * (x_fp32 * inv_rms).to(bf16) -> em BF16
        unsigned short normed = f32_to_bf16(v);
        out_row[i] = f32_to_bf16(w * bf16_to_f32(normed));
    }
}

// Kernel fundido QK-RMSNorm + RoPE (NeoX half-split) + gravação no Cache KV!
// Grid: (num_tokens * (num_q_heads + num_kv_heads)), Block: 64 threads (para head_dim=128: cada thread trata par (i, i+64)!).
// Suporta pos_ptr (na GPU, para CUDA Graph!) ou start_pos fixo quando pos_ptr == nullptr.
extern "C" __global__ void qk_norm_rope_kv_bf16(
    unsigned short* __restrict__ q,          // [T, num_q_heads, head_dim] (modificado in-place)
    const unsigned short* __restrict__ k_in, // [T, num_kv_heads, head_dim]
    const unsigned short* __restrict__ v_in, // [T, num_kv_heads, head_dim]
    const unsigned short* __restrict__ q_norm_w, // [head_dim]
    const unsigned short* __restrict__ k_norm_w, // [head_dim]
    unsigned short* __restrict__ k_cache,    // [num_kv_heads, max_seq, head_dim]
    unsigned short* __restrict__ v_cache,    // [num_kv_heads, max_seq, head_dim]
    const int* __restrict__ pos_ptr,         // se != nullptr, usa *pos_ptr + tok
    int start_pos,
    int num_q_heads, int num_kv_heads, int head_dim, int max_seq,
    float rope_theta, float eps,
    const float* __restrict__ inv_freqs, float rope_scale,
    float query_scale_beta, int original_positions, int mistral_bf16_rope) {
    const int total_heads = num_q_heads + num_kv_heads;
    const int tok = blockIdx.x / total_heads;
    const int h_idx = blockIdx.x - tok * total_heads;
    const int tid = threadIdx.x; // 0 .. head_dim/2 - 1 (64 threads para head_dim=128)
    const int half = head_dim >> 1;
    if (tid >= half) return;

    const int pos = (pos_ptr ? *pos_ptr : start_pos) + tok;
    const bool is_q = (h_idx < num_q_heads);
    const int kv_h = h_idx - num_q_heads;

    const unsigned short* src = is_q
        ? (q + ((unsigned long long)tok * num_q_heads + h_idx) * head_dim)
        : (k_in + ((unsigned long long)tok * num_kv_heads + kv_h) * head_dim);
    const unsigned short* nw = is_q ? q_norm_w : k_norm_w;

    float v0 = bf16_to_f32(src[tid]);
    float v1 = bf16_to_f32(src[tid + half]);

    // Qwen3 usa RMSNorm por cabeça. Ministral aplica RoPE diretamente a Q e K.
    float n0 = v0;
    float n1 = v1;
    if (q_norm_w && k_norm_w) {
        float sq = v0 * v0 + v1 * v1;
        for (int d = 16; d > 0; d >>= 1)
            sq += __shfl_down_sync(0xffffffffu, sq, d);
        __shared__ float ws[2];
        if ((tid & 31) == 0) ws[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((ws[0] + ws[1]) / (float)head_dim + eps);
        n0 = bf16_to_f32(nw[tid]) * bf16_to_f32(f32_to_bf16(v0 * inv_rms));
        n1 = bf16_to_f32(nw[tid + half]) * bf16_to_f32(f32_to_bf16(v1 * inv_rms));
        n0 = bf16_to_f32(f32_to_bf16(n0));
        n1 = bf16_to_f32(f32_to_bf16(n1));
    }

    // 2) RoPE (NeoX half-split: freq = theta^(-2*tid / head_dim))
    float inv_freq = inv_freqs ? inv_freqs[tid] : powf(rope_theta, -2.0f * (float)tid / (float)head_dim);
    float angle = (float)pos * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);
    float r0, r1;
    if (mistral_bf16_rope) {
        // Transformers applies RoPE to BF16 tensors, rounding the trigonometric
        // values and each product before the final addition.
        c = bf16_to_f32(f32_to_bf16(c * rope_scale));
        s = bf16_to_f32(f32_to_bf16(s * rope_scale));
        r0 = bf16_to_f32(f32_to_bf16(n0 * c)) - bf16_to_f32(f32_to_bf16(n1 * s));
        r1 = bf16_to_f32(f32_to_bf16(n1 * c)) + bf16_to_f32(f32_to_bf16(n0 * s));
        r0 = bf16_to_f32(f32_to_bf16(r0));
        r1 = bf16_to_f32(f32_to_bf16(r1));
    } else {
        r0 = (n0 * c - n1 * s) * rope_scale;
        r1 = (n1 * c + n0 * s) * rope_scale;
    }

    if (is_q) {
        if (query_scale_beta > 0.0f) {
            float scale = 1.0f + query_scale_beta * logf(1.0f + (float)(pos / original_positions));
            scale = bf16_to_f32(f32_to_bf16(scale));
            r0 = bf16_to_f32(f32_to_bf16(r0)) * scale;
            r1 = bf16_to_f32(f32_to_bf16(r1)) * scale;
        }
        unsigned short* q_dst = q + ((unsigned long long)tok * num_q_heads + h_idx) * head_dim;
        q_dst[tid] = f32_to_bf16(r0);
        q_dst[tid + half] = f32_to_bf16(r1);
    } else {
        unsigned long long kv_off = ((unsigned long long)kv_h * max_seq + pos) * head_dim;
        k_cache[kv_off + tid] = f32_to_bf16(r0);
        k_cache[kv_off + tid + half] = f32_to_bf16(r1);
        const unsigned short* v_src = v_in + ((unsigned long long)tok * num_kv_heads + kv_h) * head_dim;
        v_cache[kv_off + tid] = v_src[tid];
        v_cache[kv_off + tid + half] = v_src[tid + half];
    }
}

// Stage 1: GQA-grouped Split-KV FlashDecoding!
// Grid: (num_kv_heads * num_splits), Block: 256 threads (8 warps).
// Cada bloco compartilha leituras de K e V entre TODAS as cabeças Q do grupo (até 4 cabeças Q por cabeça KV -> 4x menos tráfego KV!).
// Escreve parciais (m, l, o[128]) em `partial_m`, `partial_l`, `partial_o` para redução final no Stage 2.
extern "C" __global__ void gqa_flash_decode_split_bf16(
    const unsigned short* __restrict__ q,       // [num_q_heads, 128]
    const unsigned short* __restrict__ k_cache, // [num_kv_heads, max_seq, 128]
    const unsigned short* __restrict__ v_cache, // [num_kv_heads, max_seq, 128]
    float* __restrict__ partial_m,              // [num_q_heads, num_splits]
    float* __restrict__ partial_l,              // [num_q_heads, num_splits]
    float* __restrict__ partial_o,              // [num_q_heads, num_splits, 128]
    const int* __restrict__ seq_len_ptr,
    int fixed_seq_len,
    int num_q_heads, int num_kv_heads, int num_splits, int max_seq, float scale) {
    const int kvh = blockIdx.x / num_splits;
    const int split_id = blockIdx.x - kvh * num_splits;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5; // 0..7
    const int seq_len = seq_len_ptr ? *seq_len_ptr : fixed_seq_len;
    const int group = num_q_heads / num_kv_heads; // 2 (0.6B) ou 4 (4B)
    const int qh_base = kvh * group;

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split_id * chunk;
    const int t_end = min(seq_len, t_start + chunk);

    if (t_start >= t_end) {
        if (warp == 0 && lane == 0) {
            for (int g = 0; g < group; ++g) {
                int idx = (qh_base + g) * num_splits + split_id;
                partial_m[idx] = -1e30f;
                partial_l[idx] = 0.0f;
            }
        }
        return;
    }

    // Carrega todas as cabeças Q do grupo (máx 4) em registradores (4 dims por lane via uint2)
    float q0[4], q1[4], q2[4], q3[4];
    float m_max[4], l_sum[4], a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < group) {
            uint2 qr = reinterpret_cast<const uint2*>(q + (unsigned long long)(qh_base + g) * 128ULL)[lane];
            q0[g] = bf16_to_f32((unsigned short)(qr.x & 0xffffu)) * scale;
            q1[g] = bf16_to_f32((unsigned short)(qr.x >> 16)) * scale;
            q2[g] = bf16_to_f32((unsigned short)(qr.y & 0xffffu)) * scale;
            q3[g] = bf16_to_f32((unsigned short)(qr.y >> 16)) * scale;
        }
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
        a0[g] = a1[g] = a2[g] = a3[g] = 0.0f;
    }

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache + (unsigned long long)kvh * max_seq * 128ULL);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache + (unsigned long long)kvh * max_seq * 128ULL);

    for (int t = t_start + warp; t < t_end; t += 8) {
        const unsigned long long off = (unsigned long long)t * 32ULL + lane;
        uint2 kr = __ldg(&k_base[off]);
        float k0 = bf16_to_f32((unsigned short)(kr.x & 0xffffu));
        float k1 = bf16_to_f32((unsigned short)(kr.x >> 16));
        float k2 = bf16_to_f32((unsigned short)(kr.y & 0xffffu));
        float k3 = bf16_to_f32((unsigned short)(kr.y >> 16));

        uint2 vr = __ldg(&v_base[off]);
        float v0 = bf16_to_f32((unsigned short)(vr.x & 0xffffu));
        float v1 = bf16_to_f32((unsigned short)(vr.x >> 16));
        float v2 = bf16_to_f32((unsigned short)(vr.y & 0xffffu));
        float v3 = bf16_to_f32((unsigned short)(vr.y >> 16));

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= group) break;
            float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, d);
            float nm = fmaxf(m_max[g], dot);
            float alpha = __expf(m_max[g] - nm);
            float p = __expf(dot - nm);
            a0[g] = a0[g] * alpha + p * v0;
            a1[g] = a1[g] * alpha + p * v1;
            a2[g] = a2[g] * alpha + p * v2;
            a3[g] = a3[g] * alpha + p * v3;
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = nm;
        }
    }

    // Redução dos 8 warps por cabeça do grupo em shared memory (4 KiB reutilizados por g)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][128];

    for (int g = 0; g < group; ++g) {
        if (lane == 0) {
            s_m[warp] = m_max[g];
            s_l[warp] = l_sum[g];
        }
        s_o[warp][lane * 4 + 0] = a0[g];
        s_o[warp][lane * 4 + 1] = a1[g];
        s_o[warp][lane * 4 + 2] = a2[g];
        s_o[warp][lane * 4 + 3] = a3[g];
        __syncthreads();

        if (warp == 0) {
            float gm = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
            float gl = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float lw = s_l[w];
                if (lw > 0.0f) {
                    float sw = __expf(s_m[w] - gm);
                    gl += lw * sw;
                    o0 += s_o[w][lane * 4 + 0] * sw;
                    o1 += s_o[w][lane * 4 + 1] * sw;
                    o2 += s_o[w][lane * 4 + 2] * sw;
                    o3 += s_o[w][lane * 4 + 3] * sw;
                }
            }
            int pidx = (qh_base + g) * num_splits + split_id;
            if (lane == 0) {
                partial_m[pidx] = gm;
                partial_l[pidx] = gl;
            }
            float* po = partial_o + (unsigned long long)pidx * 128ULL;
            po[lane * 4 + 0] = o0;
            po[lane * 4 + 1] = o1;
            po[lane * 4 + 2] = o2;
            po[lane * 4 + 3] = o3;
        }
        __syncthreads();
    }
}

// Stage 2: Reduz os `num_splits` parciais para cada cabeça Q (1 warp/cabeça -> < 2 us!)
extern "C" __global__ void gqa_flash_decode_reduce_bf16(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    unsigned short* __restrict__ out,
    int num_splits) {
    const int qh = blockIdx.x;
    const int lane = threadIdx.x & 31;

    float gm = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        gm = fmaxf(gm, partial_m[qh * num_splits + s]);
    }
    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int pidx = qh * num_splits + s;
        float ls = partial_l[pidx];
        if (ls > 0.0f) {
            float sw = __expf(partial_m[pidx] - gm);
            gl += ls * sw;
            const float* po = partial_o + (unsigned long long)pidx * 128ULL;
            o0 += po[lane * 4 + 0] * sw;
            o1 += po[lane * 4 + 1] * sw;
            o2 += po[lane * 4 + 2] * sw;
            o3 += po[lane * 4 + 3] * sw;
        }
    }
    float inv_l = 1.0f / gl;
    unsigned int p0 = (unsigned int)f32_to_bf16(o0 * inv_l)
                    | ((unsigned int)f32_to_bf16(o1 * inv_l) << 16);
    unsigned int p1 = (unsigned int)f32_to_bf16(o2 * inv_l)
                    | ((unsigned int)f32_to_bf16(o3 * inv_l) << 16);
    reinterpret_cast<uint2*>(out + (unsigned long long)qh * 128ULL)[lane] = make_uint2(p0, p1);
}

// FlashAttention Decode GQA legado (1 bloco por cabeça Q) mantido como referência.
extern "C" __global__ void gqa_flash_decode_bf16(
    const unsigned short* __restrict__ q,       // [num_q_heads, head_dim]
    const unsigned short* __restrict__ k_cache, // [num_kv_heads, max_seq, head_dim]
    const unsigned short* __restrict__ v_cache, // [num_kv_heads, max_seq, head_dim]
    unsigned short* __restrict__ out,           // [num_q_heads, head_dim]
    const int* __restrict__ seq_len_ptr,        // se != nullptr, usa *seq_len_ptr (CUDA Graph!)
    int fixed_seq_len,
    int num_q_heads, int num_kv_heads, int head_dim, int max_seq, float scale) {
    const int qh = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5; // 0..7
    const int seq_len = seq_len_ptr ? *seq_len_ptr : fixed_seq_len;
    const int group = num_q_heads / num_kv_heads;
    const int kvh = qh / group;

    // Cada lane carrega 4 elementos BF16 (uint2 = 8 bytes) de Q (32 * 4 = 128 = head_dim)
    const uint2* q_u2 = reinterpret_cast<const uint2*>(q + (unsigned long long)qh * 128ULL);
    uint2 q_raw = q_u2[lane];
    const float q0 = bf16_to_f32((unsigned short)(q_raw.x & 0xffffu)) * scale;
    const float q1 = bf16_to_f32((unsigned short)(q_raw.x >> 16)) * scale;
    const float q2 = bf16_to_f32((unsigned short)(q_raw.y & 0xffffu)) * scale;
    const float q3 = bf16_to_f32((unsigned short)(q_raw.y >> 16)) * scale;

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache + (unsigned long long)kvh * max_seq * 128ULL);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache + (unsigned long long)kvh * max_seq * 128ULL);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // Cada um dos 8 warps processa t = warp, warp+8, warp+16... SEM NENHUM __syncthreads()!
    for (int t = warp; t < seq_len; t += 8) {
        const unsigned long long off = (unsigned long long)t * 32ULL + lane;
        uint2 kr = __ldg(&k_base[off]);
        float dot = q0 * bf16_to_f32((unsigned short)(kr.x & 0xffffu))
                  + q1 * bf16_to_f32((unsigned short)(kr.x >> 16))
                  + q2 * bf16_to_f32((unsigned short)(kr.y & 0xffffu))
                  + q3 * bf16_to_f32((unsigned short)(kr.y >> 16));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, d);

        float new_max = fmaxf(m_max, dot);
        float alpha = __expf(m_max - new_max);
        float p = __expf(dot - new_max);

        uint2 vr = __ldg(&v_base[off]);
        a0 = a0 * alpha + p * bf16_to_f32((unsigned short)(vr.x & 0xffffu));
        a1 = a1 * alpha + p * bf16_to_f32((unsigned short)(vr.x >> 16));
        a2 = a2 * alpha + p * bf16_to_f32((unsigned short)(vr.y & 0xffffu));
        a3 = a3 * alpha + p * bf16_to_f32((unsigned short)(vr.y >> 16));
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    // Única combinação final dos 8 warps em shared memory (4 KiB + 64 B)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][128];

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_o[warp][lane * 4 + 0] = a0;
    s_o[warp][lane * 4 + 1] = a1;
    s_o[warp][lane * 4 + 2] = a2;
    s_o[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float g_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

        float g_l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float l_w = s_l[w];
            if (l_w > 0.0f) {
                float scale_w = __expf(s_m[w] - g_max);
                g_l += l_w * scale_w;
                o0 += s_o[w][lane * 4 + 0] * scale_w;
                o1 += s_o[w][lane * 4 + 1] * scale_w;
                o2 += s_o[w][lane * 4 + 2] * scale_w;
                o3 += s_o[w][lane * 4 + 3] * scale_w;
            }
        }
        float inv_l = 1.0f / g_l;
        unsigned int p0 = (unsigned int)f32_to_bf16(o0 * inv_l)
                        | ((unsigned int)f32_to_bf16(o1 * inv_l) << 16);
        unsigned int p1 = (unsigned int)f32_to_bf16(o2 * inv_l)
                        | ((unsigned int)f32_to_bf16(o3 * inv_l) << 16);
        reinterpret_cast<uint2*>(out + (unsigned long long)qh * 128ULL)[lane] = make_uint2(p0, p1);
    }
}

// FlashAttention Prefill Causal GQA otimizado:
// 1 warp independente por (token, q_head) — 4 warps por bloco (128 threads), ZERO __syncthreads()!
// Cada lane carrega 4 BF16s (uint2 = 8B coalesced) de K e V.
extern "C" __global__ void gqa_flash_prefill_bf16(
    const unsigned short* __restrict__ q,       // [T, num_q_heads, head_dim]
    const unsigned short* __restrict__ k_cache, // [num_kv_heads, max_seq, head_dim]
    const unsigned short* __restrict__ v_cache, // [num_kv_heads, max_seq, head_dim]
    unsigned short* __restrict__ out,           // [T, num_q_heads, head_dim]
    int start_pos, int num_tokens,
    int num_q_heads, int num_kv_heads, int head_dim, int max_seq, float scale) {
    const int lane = threadIdx.x & 31;
    const int work_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_work = num_tokens * num_q_heads;
    if (work_id >= total_work) return;

    const int tok = work_id / num_q_heads;
    const int qh = work_id - tok * num_q_heads;
    const int kv_len = start_pos + tok + 1;
    const int group = num_q_heads / num_kv_heads;
    const int kvh = qh / group;

    const unsigned long long q_off = ((unsigned long long)tok * num_q_heads + qh) * 128ULL;
    uint2 q_raw = reinterpret_cast<const uint2*>(q + q_off)[lane];
    const float q0 = bf16_to_f32((unsigned short)(q_raw.x & 0xffffu)) * scale;
    const float q1 = bf16_to_f32((unsigned short)(q_raw.x >> 16)) * scale;
    const float q2 = bf16_to_f32((unsigned short)(q_raw.y & 0xffffu)) * scale;
    const float q3 = bf16_to_f32((unsigned short)(q_raw.y >> 16)) * scale;

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache + (unsigned long long)kvh * max_seq * 128ULL);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache + (unsigned long long)kvh * max_seq * 128ULL);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = 0; t < kv_len; ++t) {
        const unsigned long long off = (unsigned long long)t * 32ULL + lane;
        uint2 kr = __ldg(&k_base[off]);
        float dot = q0 * bf16_to_f32((unsigned short)(kr.x & 0xffffu))
                  + q1 * bf16_to_f32((unsigned short)(kr.x >> 16))
                  + q2 * bf16_to_f32((unsigned short)(kr.y & 0xffffu))
                  + q3 * bf16_to_f32((unsigned short)(kr.y >> 16));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, d);

        float new_max = fmaxf(m_max, dot);
        float alpha = __expf(m_max - new_max);
        float p = __expf(dot - new_max);

        uint2 vr = __ldg(&v_base[off]);
        a0 = a0 * alpha + p * bf16_to_f32((unsigned short)(vr.x & 0xffffu));
        a1 = a1 * alpha + p * bf16_to_f32((unsigned short)(vr.x >> 16));
        a2 = a2 * alpha + p * bf16_to_f32((unsigned short)(vr.y & 0xffffu));
        a3 = a3 * alpha + p * bf16_to_f32((unsigned short)(vr.y >> 16));
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }
    float inv_l = 1.0f / l_sum;
    unsigned int p0 = (unsigned int)f32_to_bf16(a0 * inv_l)
                    | ((unsigned int)f32_to_bf16(a1 * inv_l) << 16);
    unsigned int p1 = (unsigned int)f32_to_bf16(a2 * inv_l)
                    | ((unsigned int)f32_to_bf16(a3 * inv_l) << 16);
    reinterpret_cast<uint2*>(out + q_off)[lane] = make_uint2(p0, p1);
}

// SwiGLU: out[i] = bf16(silu(gate[i]) * up[i])
extern "C" __global__ void swiglu_bf16(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    float silu = g / (1.0f + expf(-g));
    out[i] = f32_to_bf16(bf16_to_f32(f32_to_bf16(silu)) * u);
}

// Residual Add in-place: a[i] = bf16(a[i] + b[i])
extern "C" __global__ void residual_add_bf16(
    unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
}

// Argmax em GPU: 1 bloco de 256 threads -> escreve 1 int32 (próximo token) e avança pos/seq_len!
extern "C" __global__ void argmax_advance_bf16(
    const unsigned short* __restrict__ logits,
    int* __restrict__ out_token,
    int* __restrict__ pos_ptr,
    int* __restrict__ seq_len_ptr,
    int vocab_size) {
    const int tid = threadIdx.x;
    float best_val = -1e30f;
    int best_idx = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = bf16_to_f32(logits[i]);
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_val, d);
        int oi = __shfl_down_sync(0xffffffffu, best_idx, d);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best_val;
        s_idx[tid >> 5] = best_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        *out_token = bi;
        if (pos_ptr) (*pos_ptr) += 1;
        if (seq_len_ptr) (*seq_len_ptr) += 1;
    }
}

// ============================================================================
// 3. Kernels Nativos Qwen4-35B-A3B (Zero-Centered RMSNorm, Gated DeltaNet,
//    Hyper-Connections, PLE/N-gram, Partial-RoPE QSA e MoE 256/Top-8)
// ============================================================================

// Qwen4MoeTextRMSNorm: output = (x / rms(x)) * (1.0 + weight), suportando group_size
// Grid: num_tokens * num_groups blocos, Block: 256 threads
extern "C" __global__ void rmsnorm_qwen4_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int group_size,
    int num_groups,
    float eps) {
    const int blk = blockIdx.x;
    const int tok = blk / num_groups;
    const int grp = blk - tok * num_groups;
    const int tid = threadIdx.x;
    const int total_dim = num_groups * group_size;
    const unsigned short* row_in = x + (unsigned long long)tok * total_dim + (unsigned long long)grp * group_size;
    const unsigned short* w_row = weight + (unsigned long long)grp * group_size;
    unsigned short* row_out = out + (unsigned long long)tok * total_dim + (unsigned long long)grp * group_size;

    float ss = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = bf16_to_f32(row_in[i]);
        ss = __fmaf_rn(v, v, ss);
    }
    for (int d = 16; d > 0; d >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, d);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) total += smem[w];
        smem[0] = rsqrtf(total / (float)group_size + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = bf16_to_f32(row_in[i]) * inv;
        float w = 1.0f + bf16_to_f32(w_row[i]);
        row_out[i] = f32_to_bf16(v * w);
    }
}

// Qwen4MoeTextRMSNormGated: norm(x) -> bf16 * weight * act(gate) (act_mode: 0=silu, 1=sigmoid)
// Grid: num_rows blocos (ex.: num_v_heads = 32), Block: 128 threads (head_v_dim = 128)
extern "C" __global__ void rmsnorm_gated_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int dim,
    float eps,
    int act_mode) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* xr = x + (unsigned long long)row * dim;
    const unsigned short* gr = gate + (unsigned long long)row * dim;
    unsigned short* orow = out + (unsigned long long)row * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        ss = __fmaf_rn(v, v, ss);
    }
    for (int d = 16; d > 0; d >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, d);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) total += smem[w];
        smem[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        float xn = bf16_to_f32(f32_to_bf16(bf16_to_f32(xr[i]) * inv));
        float w = bf16_to_f32(weight[i]);
        float xw = bf16_to_f32(f32_to_bf16(xn * w));
        float g = bf16_to_f32(gr[i]);
        float ga = (act_mode == 1) ? (1.0f / (1.0f + expf(-g))) : (g / (1.0f + expf(-g)));
        orow[i] = f32_to_bf16(xw * ga);
    }
}

// Causal depthwise Conv1d passo unitário com dilation (suporta DeltaNet d=1,K=4 e PLE d=3,K=4).
// state tem shape [channels, state_len] onde state_len = (kernel_size - 1) * dilation.
extern "C" __global__ void causal_conv1d_step_bf16(
    const unsigned short* __restrict__ x_in,
    unsigned short* __restrict__ state,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int channels,
    int kernel_size,
    int dilation,
    int apply_silu) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int state_len = (kernel_size - 1) * dilation;
    unsigned short* st = state + (unsigned long long)c * state_len;
    const unsigned short* w = weight + (unsigned long long)c * kernel_size;

    float x_cur = bf16_to_f32(x_in[c]);
    // Convolução causal: taps em t-(K-1)*d, ..., t-d, t
    float acc = 0.0f;
    for (int k = 0; k < kernel_size - 1; ++k) {
        int pos = k * dilation;
        acc = __fmaf_rn(bf16_to_f32(st[pos]), bf16_to_f32(w[k]), acc);
    }
    acc = __fmaf_rn(x_cur, bf16_to_f32(w[kernel_size - 1]), acc);

    // Desloca estado para a esquerda e grava x_cur no final
    for (int i = 0; i < state_len - 1; ++i) {
        st[i] = st[i + 1];
    }
    if (state_len > 0) {
        st[state_len - 1] = x_in[c];
    }

    if (apply_silu) {
        acc = acc / (1.0f + expf(-acc));
    }
    out[c] = f32_to_bf16(acc);
}

// Kernel fundido de 1 passo recorrente do Gated DeltaNet (Qwen4):
// num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128.
// Grid: num_v_heads * 4 blocos (128 blocos), Block: 128 threads.
// Cada bloco cuida de 32 colunas de V (v_sub = 0..31) e toda a dimensão K=128!
// state tem shape [num_v_heads, 128 (K), 128 (V)] em FP32.
extern "C" __global__ void gated_delta_rule_step_f32(
    const unsigned short* __restrict__ qkv,     // [key_dim*2 + value_dim]
    const unsigned short* __restrict__ a_proj,  // [num_v_heads]
    const unsigned short* __restrict__ b_proj,  // [num_v_heads]
    const unsigned short* __restrict__ a_log,   // [num_v_heads] (BF16)
    const unsigned short* __restrict__ dt_bias, // [num_v_heads] (BF16)
    float* __restrict__ state,                  // [num_v_heads, 128, 128] (FP32)
    unsigned short* __restrict__ out,           // [num_v_heads, 128] (BF16)
    int num_k_heads,
    int num_v_heads) {
    const int vh = blockIdx.x >> 2;
    const int v_chunk = blockIdx.x & 3;
    const int v_base = v_chunk * 32;
    const int tid = threadIdx.x; // 0..127 (indexa K ou redução)
    if (vh >= num_v_heads) return;

    const int kh = vh / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * 128;
    const unsigned short* q_ptr = qkv + kh * 128;
    const unsigned short* k_ptr = qkv + key_dim + kh * 128;
    const unsigned short* v_ptr = qkv + key_dim * 2 + vh * 128;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[32];
    __shared__ float s_decay;
    __shared__ float s_beta;

    // 1. Carrega q[tid], k[tid] e calcula L2-norm em FP32 (eps = 1e-6)
    float qv = bf16_to_f32(q_ptr[tid]);
    float kv = bf16_to_f32(k_ptr[tid]);
    float q2 = qv * qv;
    float k2 = kv * kv;
    for (int d = 16; d > 0; d >>= 1) {
        q2 += __shfl_down_sync(0xffffffffu, q2, d);
        k2 += __shfl_down_sync(0xffffffffu, k2, d);
    }
    __shared__ float red_q[4], red_k[4];
    if ((tid & 31) == 0) {
        red_q[tid >> 5] = q2;
        red_k[tid >> 5] = k2;
    }
    __syncthreads();
    if (tid == 0) {
        float sq = red_q[0] + red_q[1] + red_q[2] + red_q[3];
        float sk = red_k[0] + red_k[1] + red_k[2] + red_k[3];
        red_q[0] = rsqrtf(sq + 1e-6f) * rsqrtf(128.0f);
        red_k[0] = rsqrtf(sk + 1e-6f);
        float a_val = bf16_to_f32(a_proj[vh]) + bf16_to_f32(dt_bias[vh]);
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float g_val = -expf(bf16_to_f32(a_log[vh])) * sp;
        s_decay = expf(g_val);
        float b_val = bf16_to_f32(b_proj[vh]);
        s_beta = 1.0f / (1.0f + expf(-b_val));
    }
    if (tid < 32) {
        s_v[tid] = bf16_to_f32(v_ptr[v_base + tid]);
    }
    __syncthreads();

    s_q[tid] = qv * red_q[0];
    s_k[tid] = kv * red_k[0];
    __syncthreads();

    // 2. Cada warp (4 warps de 32 threads) atualiza 8 colunas de V (tid&31 percorre K em 4 passos)
    // Melhor ainda: 32 threads por bloco (tid < 32) cuidam cada uma de 1 coluna V completa (0..127 em K),
    // mas com 128 threads dividimos K em 4 fatias de 32 e usamos shared memory [4][32]!
    const int k_slice = tid >> 5;  // 0..3
    const int v_col = tid & 31;    // 0..31
    const int k_start = k_slice * 32;
    const float decay = s_decay;
    const float beta = s_beta;
    float* S_base = state + (unsigned long long)vh * 16384ULL + (unsigned long long)v_base + v_col;

    // Passagem A: decay + kv_mem parcial em registradores
    float s_reg[32];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int k_idx = k_start + i;
        float sv = S_base[(unsigned long long)k_idx * 128ULL] * decay;
        s_reg[i] = sv;
        kv_part = __fmaf_rn(sv, s_k[k_idx], kv_part);
    }

    __shared__ float s_kv_mem[4][32];
    s_kv_mem[k_slice][v_col] = kv_part;
    __syncthreads();

    float kv_total = s_kv_mem[0][v_col] + s_kv_mem[1][v_col] + s_kv_mem[2][v_col] + s_kv_mem[3][v_col];
    float delta = (s_v[v_col] - kv_total) * beta;
    // Todos os warps precisam terminar a leitura antes de reutilizar s_kv_mem.
    __syncthreads();

    // Passagem B: S += k * delta, escreve S atualizado e acumula out = S * q
    float out_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int k_idx = k_start + i;
        float sv = __fmaf_rn(s_k[k_idx], delta, s_reg[i]);
        S_base[(unsigned long long)k_idx * 128ULL] = sv;
        out_part = __fmaf_rn(sv, s_q[k_idx], out_part);
    }
    s_kv_mem[k_slice][v_col] = out_part;
    __syncthreads();

    if (k_slice == 0) {
        float o_tot = s_kv_mem[0][v_col] + s_kv_mem[1][v_col] + s_kv_mem[2][v_col] + s_kv_mem[3][v_col];
        out[(unsigned long long)vh * 128ULL + v_base + v_col] = f32_to_bf16(o_tot);
    }
}

// Hyper-Connection: silu(x / hc_count) in-place
extern "C" __global__ void silu_div_bf16(unsigned short* __restrict__ x, int n, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]) * inv_hc;
    x[i] = f32_to_bf16(v / (1.0f + expf(-v)));
}

// Hyper-Connection mix: mixed[tok, d] = mean_{c=0..hc-1}(sigmoid(up[tok, c*H+d]) * normed[tok, c*H+d])
extern "C" __global__ void hc_mix_bf16(
    const unsigned short* __restrict__ normed,
    const unsigned short* __restrict__ mix_up,
    unsigned short* __restrict__ mixed_out,
    int hidden_size,
    int hc_count,
    int num_tokens) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hidden_size;
    if (idx >= total) return;
    int tok = idx / hidden_size;
    int d = idx - tok * hidden_size;
    const unsigned long long base = (unsigned long long)tok * hc_count * hidden_size + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        unsigned long long pos = base + (unsigned long long)c * hidden_size;
        float w = 1.0f / (1.0f + expf(-bf16_to_f32(mix_up[pos])));
        acc = __fmaf_rn(w, bf16_to_f32(normed[pos]), acc);
    }
    mixed_out[idx] = f32_to_bf16(acc / (float)hc_count);
}

// Hyper-Connection inject: hyper[tok, c*H+d] += block_out[tok, d] * (2 * sigmoid(inj_raw[tok, c] / hc_count))
extern "C" __global__ void hc_inject_bf16(
    unsigned short* __restrict__ hyper,
    const unsigned short* __restrict__ block_out,
    const unsigned short* __restrict__ inj_raw,
    int hidden_size,
    int hc_count,
    int num_tokens) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hc_count * hidden_size;
    if (idx >= total) return;
    int tok = idx / (hc_count * hidden_size);
    int rem = idx - tok * hc_count * hidden_size;
    int c = rem / hidden_size;
    int d = rem - c * hidden_size;
    float inj_w = 2.0f / (1.0f + expf(-(bf16_to_f32(inj_raw[tok * hc_count + c]) / (float)hc_count)));
    float v = bf16_to_f32(hyper[idx]) + bf16_to_f32(block_out[tok * hidden_size + d]) * inj_w;
    hyper[idx] = f32_to_bf16(v);
}

// PLE Gate: g = dot(key_normed, query_normed) / sqrt(H); g = sqrt(max(|g|,1e-6))*sign(g); out = sigmoid(g) * value
// Grid: num_tokens * hc_count blocos, Block: 256 threads
extern "C" __global__ void ple_gate_bf16(
    const unsigned short* __restrict__ key_normed,
    const unsigned short* __restrict__ query_normed,
    const unsigned short* __restrict__ value,
    unsigned short* __restrict__ gated_out,
    int hidden_size,
    int hc_count) {
    int blk = blockIdx.x;
    int tok = blk / hc_count;
    int c = blk - tok * hc_count;
    int tid = threadIdx.x;
    const unsigned short* kr = key_normed + (unsigned long long)blk * hidden_size;
    const unsigned short* qr = query_normed + (unsigned long long)blk * hidden_size;
    const unsigned short* vr = value + (unsigned long long)tok * hidden_size;
    unsigned short* out = gated_out + (unsigned long long)blk * hidden_size;

    float dot = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        dot = __fmaf_rn(bf16_to_f32(kr[i]), bf16_to_f32(qr[i]), dot);
    }
    for (int d = 16; d > 0; d >>= 1)
        dot += __shfl_down_sync(0xffffffffu, dot, d);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += smem[w];
        float g = tot * rsqrtf((float)hidden_size);
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
        smem[0] = 1.0f / (1.0f + expf(-gs));
    }
    __syncthreads();
    float sig = smem[0];
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        out[i] = f32_to_bf16(sig * bf16_to_f32(vr[i]));
    }
}

// Qwen4 QSA: separa q_proj_out [num_q, 2*head_dim] -> q_out + gate_out, aplica (1+w) RMSNorm em Q e K,
// aplica Partial RoPE nos primeiros `rotary_dim` (64 de 256) e grava K, V no cache KV.
// Grid: num_tokens * (num_q_heads + num_kv_heads), Block: head_dim (256)
extern "C" __global__ void qsa_qk_norm_partial_rope_kv_bf16(
    const unsigned short* __restrict__ q_gate_in, // [T, num_q, 2*head_dim]
    unsigned short* __restrict__ q_out,           // [T, num_q, head_dim]
    unsigned short* __restrict__ gate_out,        // [T, num_q, head_dim]
    const unsigned short* __restrict__ k_in,      // [T, num_kv, head_dim]
    const unsigned short* __restrict__ v_in,      // [T, num_kv, head_dim]
    const unsigned short* __restrict__ q_norm_w,  // [head_dim]
    const unsigned short* __restrict__ k_norm_w,  // [head_dim]
    unsigned short* __restrict__ k_cache,         // [num_kv, max_seq, head_dim]
    unsigned short* __restrict__ v_cache,         // [num_kv, max_seq, head_dim]
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int max_seq,
    float rope_theta,
    float eps) {
    const int total_heads = num_q_heads + num_kv_heads;
    const int tok = blockIdx.x / total_heads;
    const int h = blockIdx.x - tok * total_heads;
    const int tid = threadIdx.x; // 0..head_dim-1
    const int pos = start_pos + tok;
    const bool is_q = (h < num_q_heads);

    __shared__ float s_x[256];
    float val = 0.0f;
    if (is_q) {
        const unsigned long long base = ((unsigned long long)tok * num_q_heads + h) * (head_dim * 2ULL);
        val = bf16_to_f32(q_gate_in[base + tid]);
        gate_out[((unsigned long long)tok * num_q_heads + h) * head_dim + tid] = q_gate_in[base + head_dim + tid];
    } else {
        const int kvh = h - num_q_heads;
        val = bf16_to_f32(k_in[((unsigned long long)tok * num_kv_heads + kvh) * head_dim + tid]);
    }
    s_x[tid] = val;

    float sq = val * val;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    const unsigned short* nw = is_q ? q_norm_w : k_norm_w;
    s_x[tid] = s_x[tid] * smem[0] * (1.0f + bf16_to_f32(nw[tid]));
    __syncthreads();

    float out_v = s_x[tid];
    const int half_rot = rotary_dim >> 1;
    if (tid < rotary_dim) {
        int j = (tid < half_rot) ? tid : (tid - half_rot);
        float freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rotary_dim);
        float ang = (float)pos * freq;
        float c, s;
        __sincosf(ang, &s, &c);
        float x0 = s_x[j];
        float x1 = s_x[j + half_rot];
        out_v = (tid < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        q_out[((unsigned long long)tok * num_q_heads + h) * head_dim + tid] = f32_to_bf16(out_v);
    } else {
        const int kvh = h - num_q_heads;
        const unsigned long long dst = ((unsigned long long)kvh * max_seq + pos) * head_dim + tid;
        k_cache[dst] = f32_to_bf16(out_v);
        v_cache[dst] = v_in[((unsigned long long)tok * num_kv_heads + kvh) * head_dim + tid];
    }
}

// Qwen4 QSA 3D M-RoPE oficial (mrope_section = [11, 11, 10] intercalado T/H/W nos 32 pares de rotary_dim=64):
// j % 3 == 0 -> pos_t[tok] (11 pares: 0,3,6,...,30)
// j % 3 == 1 -> pos_h[tok] (11 pares: 1,4,7,...,31)
// j % 3 == 2 -> pos_w[tok] (10 pares: 2,5,8,...,29)
extern "C" __global__ void qsa_qk_norm_mrope_kv_bf16(
    const unsigned short* __restrict__ q_gate_in,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ gate_out,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const unsigned short* __restrict__ q_norm_w,
    const unsigned short* __restrict__ k_norm_w,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const int* __restrict__ pos_t,
    const int* __restrict__ pos_h,
    const int* __restrict__ pos_w,
    int kv_start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int max_seq,
    float rope_theta,
    float eps) {
    const int total_heads = num_q_heads + num_kv_heads;
    const int tok = blockIdx.x / total_heads;
    const int h = blockIdx.x - tok * total_heads;
    const int tid = threadIdx.x;
    const int kv_pos = kv_start_pos + tok;
    const bool is_q = (h < num_q_heads);

    __shared__ float s_x[256];
    float val = 0.0f;
    if (is_q) {
        const unsigned long long base = ((unsigned long long)tok * num_q_heads + h) * (head_dim * 2ULL);
        val = bf16_to_f32(q_gate_in[base + tid]);
        gate_out[((unsigned long long)tok * num_q_heads + h) * head_dim + tid] = q_gate_in[base + head_dim + tid];
    } else {
        const int kvh = h - num_q_heads;
        val = bf16_to_f32(k_in[((unsigned long long)tok * num_kv_heads + kvh) * head_dim + tid]);
    }
    s_x[tid] = val;

    float sq = val * val;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    const unsigned short* nw = is_q ? q_norm_w : k_norm_w;
    s_x[tid] = s_x[tid] * smem[0] * (1.0f + bf16_to_f32(nw[tid]));
    __syncthreads();

    float out_v = s_x[tid];
    const int half_rot = rotary_dim >> 1;
    if (tid < rotary_dim) {
        int j = (tid < half_rot) ? tid : (tid - half_rot);
        int axis = j % 3;
        int mpos = (axis == 0) ? pos_t[tok] : ((axis == 1) ? pos_h[tok] : pos_w[tok]);
        float freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rotary_dim);
        float ang = (float)mpos * freq;
        float c, s;
        __sincosf(ang, &s, &c);
        float x0 = s_x[j];
        float x1 = s_x[j + half_rot];
        out_v = (tid < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        q_out[((unsigned long long)tok * num_q_heads + h) * head_dim + tid] = f32_to_bf16(out_v);
    } else {
        const int kvh = h - num_q_heads;
        const unsigned long long dst = ((unsigned long long)kvh * max_seq + kv_pos) * head_dim + tid;
        k_cache[dst] = f32_to_bf16(out_v);
        v_cache[dst] = v_in[((unsigned long long)tok * num_kv_heads + kvh) * head_dim + tid];
    }
}

// QSA GQA Decode/Prefill com head_dim=256 + sigmoid(gate) fundido na saída!
// Grid: num_tokens * num_q_heads, Block: 128 threads (cada thread cuida de 2 elementos de D=256)
extern "C" __global__ void qsa_attn_gated_bf16(
    const unsigned short* __restrict__ q,       // [T, num_q, 256]
    const unsigned short* __restrict__ gate,    // [T, num_q, 256]
    const unsigned short* __restrict__ k_cache, // [num_kv, max_seq, 256]
    const unsigned short* __restrict__ v_cache, // [num_kv, max_seq, 256]
    unsigned short* __restrict__ out,           // [T, num_q, 256]
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int max_seq,
    float scale) {
    const int tok = blockIdx.x / num_q_heads;
    const int qh = blockIdx.x - tok * num_q_heads;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int kv_len = start_pos + tok + 1;
    const int tid = threadIdx.x; // 0..127 (elementos tid e tid+128)

    const unsigned long long q_off = ((unsigned long long)tok * num_q_heads + qh) * 256ULL;
    const float q0 = bf16_to_f32(q[q_off + tid]) * scale;
    const float q1 = bf16_to_f32(q[q_off + tid + 128]) * scale;

    const unsigned short* kb = k_cache + (unsigned long long)kvh * max_seq * 256ULL;
    const unsigned short* vb = v_cache + (unsigned long long)kvh * max_seq * 256ULL;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    __shared__ float red[4];

    for (int t = 0; t < kv_len; ++t) {
        const unsigned long long off = (unsigned long long)t * 256ULL;
        float dot = q0 * bf16_to_f32(kb[off + tid]) + q1 * bf16_to_f32(kb[off + tid + 128]);
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
        if ((tid & 31) == 0) red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) red[0] = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        float s = red[0];
        // Protege a leitura antes de reutilizar red na próxima posição de KV.
        __syncthreads();

        float nm = fmaxf(m_max, s);
        float alpha = __expf(m_max - nm);
        float p = __expf(s - nm);
        a0 = a0 * alpha + p * bf16_to_f32(vb[off + tid]);
        a1 = a1 * alpha + p * bf16_to_f32(vb[off + tid + 128]);
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    float inv_l = 1.0f / l_sum;
    float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[q_off + tid])));
    float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[q_off + tid + 128])));
    out[q_off + tid] = f32_to_bf16((a0 * inv_l) * g0);
    out[q_off + tid + 128] = f32_to_bf16((a1 * inv_l) * g1);
}

// MoE Top-K Router (num_experts <= 256, top_k <= 8): Softmax FP32 + Top-K + Renormalização
// Grid: num_tokens, Block: 256 threads
extern "C" __global__ void moe_router_topk_bf16(
    const unsigned short* __restrict__ logits, // [T, num_experts]
    int* __restrict__ top_indices,             // [T, top_k]
    float* __restrict__ top_weights,           // [T, top_k]
    int num_experts,
    int top_k) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* row = logits + (unsigned long long)tok * num_experts;

    __shared__ float s_prob[256];
    float v = (tid < num_experts) ? bf16_to_f32(row[tid]) : -1e30f;
    float mx = v;
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, d));
    __shared__ float smx[8];
    if ((tid & 31) == 0) smx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = smx[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, smx[w]);
        smx[0] = m;
    }
    __syncthreads();
    float p = (tid < num_experts) ? expf(v - smx[0]) : 0.0f;
    // A redução seguinte reutiliza smx. Todos os warps devem ler o máximo antes.
    __syncthreads();
    float sum = p;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if ((tid & 31) == 0) smx[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += smx[w];
        smx[0] = 1.0f / s;
    }
    __syncthreads();
    s_prob[tid] = p * smx[0];
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        int* idx_out = top_indices + (unsigned long long)tok * top_k;
        float* w_out = top_weights + (unsigned long long)tok * top_k;
        for (int k = 0; k < top_k; ++k) {
            int bi = 0;
            float bv = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                if (s_prob[e] > bv) {
                    bv = s_prob[e];
                    bi = e;
                }
            }
            idx_out[k] = bi;
            w_out[k] = bv;
            wsum += bv;
            s_prob[bi] = -1.0f;
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            w_out[k] = bf16_to_f32(f32_to_bf16(w_out[k] * inv_w));
        }
    }
}

// MoE: SwiGLU sobre saída concatenada gate_up [2 * inter] -> mid [inter]
extern "C" __global__ void moe_gate_up_swiglu_bf16(
    const unsigned short* __restrict__ gate_up,
    unsigned short* __restrict__ mid,
    int inter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    float g = bf16_to_f32(gate_up[i]);
    float u = bf16_to_f32(gate_up[inter + i]);
    float silu = g / (1.0f + expf(-g));
    mid[i] = f32_to_bf16(bf16_to_f32(f32_to_bf16(silu)) * u);
}

// MoE: acumula acc[i] += weight * expert_out[i] (ou com sigmoid(gate_scalar) para shared_expert)
extern "C" __global__ void weighted_add_bf16(
    unsigned short* __restrict__ acc,
    const unsigned short* __restrict__ src,
    float weight,
    int n,
    int zero_first) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float base = zero_first ? 0.0f : bf16_to_f32(acc[i]);
    acc[i] = f32_to_bf16(base + weight * bf16_to_f32(src[i]));
}

// QSA Sparse Attention (para kv_len > 2048): atende apenas aos `num_sel` índices selecionados pelo Indexer!
// Grid: num_q_heads (16), Block: 128 threads (2 elementos por thread -> D=256)
extern "C" __global__ void qsa_attn_sparse_gated_bf16(
    const unsigned short* __restrict__ q,       // [num_q, 256]
    const unsigned short* __restrict__ gate,    // [num_q, 256]
    const unsigned short* __restrict__ k_cache, // [num_kv, max_seq, 256]
    const unsigned short* __restrict__ v_cache, // [num_kv, max_seq, 256]
    const int* __restrict__ sel_indices,        // [num_sel]
    unsigned short* __restrict__ out,           // [num_q, 256]
    int num_sel,
    int num_q_heads,
    int num_kv_heads,
    int max_seq,
    float scale) {
    const int qh = blockIdx.x;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int tid = threadIdx.x;

    const unsigned long long q_off = (unsigned long long)qh * 256ULL;
    const float q0 = bf16_to_f32(q[q_off + tid]) * scale;
    const float q1 = bf16_to_f32(q[q_off + tid + 128]) * scale;

    const unsigned short* kb = k_cache + (unsigned long long)kvh * max_seq * 256ULL;
    const unsigned short* vb = v_cache + (unsigned long long)kvh * max_seq * 256ULL;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    __shared__ float red[4];

    for (int idx_i = 0; idx_i < num_sel; ++idx_i) {
        int t = sel_indices[idx_i];
        if (t < 0) continue;
        const unsigned long long off = (unsigned long long)t * 256ULL;
        float dot = q0 * bf16_to_f32(kb[off + tid]) + q1 * bf16_to_f32(kb[off + tid + 128]);
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
        if ((tid & 31) == 0) red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) red[0] = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        float s = red[0];

        float nm = fmaxf(m_max, s);
        float alpha = __expf(m_max - nm);
        float p = __expf(s - nm);
        a0 = a0 * alpha + p * bf16_to_f32(vb[off + tid]);
        a1 = a1 * alpha + p * bf16_to_f32(vb[off + tid + 128]);
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[q_off + tid])));
    float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[q_off + tid + 128])));
    out[q_off + tid] = f32_to_bf16((a0 * inv_l) * g0);
    out[q_off + tid + 128] = f32_to_bf16((a1 * inv_l) * g1);
}

// MTP Fuse: out[c*H + d] = h_proj[c*H + d] + e_proj[d] (para c = 0..hc_count-1)
extern "C" __global__ void mtp_fuse_streams_bf16(
    const unsigned short* __restrict__ h_proj, // [hc_count * H]
    const unsigned short* __restrict__ e_proj, // [H]
    unsigned short* __restrict__ out,          // [hc_count * H]
    int hidden_size,
    int hc_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hc_count * hidden_size;
    if (idx >= total) return;
    int d = idx % hidden_size;
    out[idx] = f32_to_bf16(bf16_to_f32(h_proj[idx]) + bf16_to_f32(e_proj[d]));
}

// QSA Indexer 100% GPU: normaliza Q [4,128] com (1+q_ln_w) + Partial RoPE(pos) in-place em idx_qk[0..512],
// armazena K [128] bruto em k_tail[pos & 3] e, quando (pos & 3) == 3, agrega a média dos 4 vetores,
// aplica RMSNorm (1+k_ln_w) + Partial RoPE(pos - 3) e grava em k_comp[pos >> 2].
// Grid: 5 blocos (0..3 = heads Q, 4 = K tail/compress), Block: 128 threads. ZERO roundtrip CPU!
extern "C" __global__ void qsa_indexer_update_gpu_bf16(
    unsigned short* __restrict__ idx_qk,        // [640] BF16 (0..512 = 4x128 Q, 512..640 = 128 K)
    const unsigned short* __restrict__ q_ln_w,  // [128] BF16
    const unsigned short* __restrict__ k_ln_w,  // [128] BF16
    unsigned short* __restrict__ k_tail,        // [4, 128] BF16
    unsigned short* __restrict__ k_comp,        // [max_groups, 128] BF16
    int pos,
    int rotary_dim,
    float rope_theta,
    float eps) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    __shared__ float s_x[128];
    __shared__ float red[4];

    if (blk < 4) {
        // Head Q `blk`: RMSNorm (1 + q_ln_w) + Partial RoPE(pos)
        unsigned short* qh = idx_qk + (unsigned long long)blk * 128ULL;
        float v = bf16_to_f32(qh[tid]);
        s_x[tid] = v;
        float sq = v * v;
        for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
        if ((tid & 31) == 0) red[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = red[0] + red[1] + red[2] + red[3];
            red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        s_x[tid] = s_x[tid] * red[0] * (1.0f + bf16_to_f32(q_ln_w[tid]));
        __syncthreads();

        float out_v = s_x[tid];
        const int half_rot = rotary_dim >> 1;
        if (tid < rotary_dim) {
            int j = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rotary_dim);
            float ang = (float)pos * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[j];
            float x1 = s_x[j + half_rot];
            out_v = (tid < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        qh[tid] = f32_to_bf16(out_v);
    } else if (blk == 4) {
        // K tail append + compress a cada 4 tokens
        const int slot = pos & 3;
        unsigned short kv_u16 = idx_qk[512 + tid];
        k_tail[(unsigned long long)slot * 128ULL + tid] = kv_u16;
        __syncthreads();
        if (slot == 3) {
            float m = 0.25f * (
                bf16_to_f32(k_tail[0 * 128 + tid]) +
                bf16_to_f32(k_tail[1 * 128 + tid]) +
                bf16_to_f32(k_tail[2 * 128 + tid]) +
                bf16_to_f32(kv_u16)
            );
            s_x[tid] = m;
            float sq = m * m;
            for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
            if ((tid & 31) == 0) red[tid >> 5] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = red[0] + red[1] + red[2] + red[3];
                red[0] = rsqrtf(tot / 128.0f + eps);
            }
            __syncthreads();
            s_x[tid] = s_x[tid] * red[0] * (1.0f + bf16_to_f32(k_ln_w[tid]));
            __syncthreads();

            float out_v = s_x[tid];
            const int half_rot = rotary_dim >> 1;
            const int g_pos = pos - 3;
            if (tid < rotary_dim) {
                int j = (tid < half_rot) ? tid : (tid - half_rot);
                float freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)rotary_dim);
                float ang = (float)g_pos * freq;
                float c, s;
                __sincosf(ang, &s, &c);
                float x0 = s_x[j];
                float x1 = s_x[j + half_rot];
                out_v = (tid < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            const int g_idx = pos >> 2;
            k_comp[(unsigned long long)g_idx * 128ULL + tid] = f32_to_bf16(out_v);
        }
    }
}

// QSA Indexer: pontua `num_groups` blocos comprimidos de 4 tokens contra q [4, 128] -> scores [num_groups]
// Grid: ceil(num_groups / 128), Block: 128 threads
extern "C" __global__ void qsa_indexer_score_bf16(
    const unsigned short* __restrict__ q_idx,   // [4, 128] (já normalizado + partial RoPE)
    const unsigned short* __restrict__ k_comp,  // [num_groups, 128]
    float* __restrict__ scores_out,             // [num_groups]
    int num_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= num_groups) return;
    const unsigned short* kg = k_comp + (unsigned long long)g * 128ULL;
    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        const unsigned short* qh = q_idx + (unsigned long long)h * 128ULL;
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) {
            dot = __fmaf_rn(bf16_to_f32(qh[d]), bf16_to_f32(kg[d]), dot);
        }
        if (dot > 0.0f) total += dot;
    }
    scores_out[g] = total * rsqrtf(128.0f);
}

// ============================================================================
// Kernels Vision Encoder Qwen4-VL (ViT 27 camadas, D=1152, 16 heads x 72)
// ============================================================================

// Standard LayerNorm(dim, eps=1e-6) com weight e bias em BF16 (stats em FP32).
// Grid: num_tokens, Block: 256 threads
extern "C" __global__ void vit_layernorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ out,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* xr = x + (unsigned long long)row * dim;
    unsigned short* orow = out + (unsigned long long)row * dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += bf16_to_f32(xr[i]);
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += smem[w];
        smem[0] = tot / (float)dim;
    }
    __syncthreads();
    float mean = smem[0];

    float var = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float diff = bf16_to_f32(xr[i]) - mean;
        var = __fmaf_rn(diff, diff, var);
    }
    for (int d = 16; d > 0; d >>= 1) var += __shfl_down_sync(0xffffffffu, var, d);
    if ((tid & 31) == 0) smem[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int i = tid; i < dim; i += blockDim.x) {
        float v = (bf16_to_f32(xr[i]) - mean) * inv;
        float y = v * bf16_to_f32(weight[i]) + bf16_to_f32(bias[i]);
        orow[i] = f32_to_bf16(y);
    }
}

// Soma bias[col] in-place em x[row, col] (BF16).
extern "C" __global__ void vit_add_bias_bf16(
    unsigned short* __restrict__ x,
    const unsigned short* __restrict__ bias,
    int rows,
    int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int c = idx % cols;
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[c]));
}

// GELU in-place: exact_erf=0 -> gelu_pytorch_tanh (ViT blocks), exact_erf=1 -> exact erf GELU (PatchMerger)
extern "C" __global__ void vit_gelu_bf16(
    unsigned short* __restrict__ x,
    int n,
    int exact_erf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    float y;
    if (exact_erf) {
        y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    } else {
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        y = 0.5f * v * (1.0f + tanhf(inner));
    }
    x[i] = f32_to_bf16(y);
}

// Separa QKV [N, 3, H, D] -> Q, K, V [N, H, D] aplicando Axial 2D RoPE em Q e K.
// Grid: N * H, Block: 128 threads (head_dim = 72 <= 128)
extern "C" __global__ void vit_qkv_split_rope_bf16(
    const unsigned short* __restrict__ qkv, // [N, 3 * H * D]
    const float* __restrict__ cos_tbl,      // [N, D]
    const float* __restrict__ sin_tbl,      // [N, D]
    unsigned short* __restrict__ q_out,     // [N, H, D]
    unsigned short* __restrict__ k_out,     // [N, H, D]
    unsigned short* __restrict__ v_out,     // [N, H, D]
    int num_heads,
    int head_dim) {
    const int blk = blockIdx.x;
    const int tok = blk / num_heads;
    const int h = blk - tok * num_heads;
    const int tid = threadIdx.x;
    if (tid >= head_dim) return;

    const int hd_all = num_heads * head_dim;
    const unsigned long long base = (unsigned long long)tok * 3ULL * hd_all;
    const unsigned long long q_src = base + (unsigned long long)h * head_dim;
    const unsigned long long k_src = base + (unsigned long long)hd_all + (unsigned long long)h * head_dim;
    const unsigned long long v_src = base + 2ULL * (unsigned long long)hd_all + (unsigned long long)h * head_dim;

    __shared__ float sq[128];
    __shared__ float sk[128];
    sq[tid] = bf16_to_f32(qkv[q_src + tid]);
    sk[tid] = bf16_to_f32(qkv[k_src + tid]);
    __syncthreads();

    const int half = head_dim >> 1;
    const float c = cos_tbl[(unsigned long long)tok * head_dim + tid];
    const float s = sin_tbl[(unsigned long long)tok * head_dim + tid];
    float q_rot, k_rot;
    if (tid < half) {
        q_rot = sq[tid] * c - sq[tid + half] * s;
        k_rot = sk[tid] * c - sk[tid + half] * s;
    } else {
        q_rot = sq[tid] * c + sq[tid - half] * s;
        k_rot = sk[tid] * c + sk[tid - half] * s;
    }

    const unsigned long long dst = ((unsigned long long)tok * num_heads + h) * head_dim + tid;
    q_out[dst] = f32_to_bf16(q_rot);
    k_out[dst] = f32_to_bf16(k_rot);
    v_out[dst] = qkv[v_src + tid];
}

// Aplica 2D RoPE (rotate_half) in-place em Q e K separados [N, H, D] (Pixtral / Ministral 3).
// Grid: N * H, Block: 128 threads (head_dim <= 128, ex.: head_dim = 64)
extern "C" __global__ void vit_qk_rope_bf16(
    unsigned short* __restrict__ q,      // [N, H, D]
    unsigned short* __restrict__ k,      // [N, H, D]
    const float* __restrict__ cos_tbl,   // [N, D]
    const float* __restrict__ sin_tbl,   // [N, D]
    int num_heads,
    int head_dim) {
    const int blk = blockIdx.x;
    const int tok = blk / num_heads;
    const int h = blk - tok * num_heads;
    const int tid = threadIdx.x;
    if (tid >= head_dim) return;

    const unsigned long long off = ((unsigned long long)tok * num_heads + h) * head_dim;
    __shared__ float sq[128];
    __shared__ float sk[128];
    sq[tid] = bf16_to_f32(q[off + tid]);
    sk[tid] = bf16_to_f32(k[off + tid]);
    __syncthreads();

    const int half = head_dim >> 1;
    const float c = cos_tbl[(unsigned long long)tok * head_dim + tid];
    const float s = sin_tbl[(unsigned long long)tok * head_dim + tid];
    float q_rot, k_rot;
    if (tid < half) {
        q_rot = sq[tid] * c - sq[tid + half] * s;
        k_rot = sk[tid] * c - sk[tid + half] * s;
    } else {
        q_rot = sq[tid] * c + sq[tid - half] * s;
        k_rot = sk[tid] * c + sk[tid - half] * s;
    }

    q[off + tid] = f32_to_bf16(q_rot);
    k[off + tid] = f32_to_bf16(k_rot);
}

// Atenção bidirecional completa (não-causal) do ViT dentro de um bloco de `seq_len` patches.
// Grid: seq_len * num_heads, Block: 128 threads (head_dim = 72 <= 128)
extern "C" __global__ void vit_mha_bidir_bf16(
    const unsigned short* __restrict__ q, // [seq_len, H, D]
    const unsigned short* __restrict__ k, // [seq_len, H, D]
    const unsigned short* __restrict__ v, // [seq_len, H, D]
    unsigned short* __restrict__ out,     // [seq_len, H, D]
    int seq_len,
    int num_heads,
    int head_dim,
    float scale) {
    const int blk = blockIdx.x;
    const int tok = blk / num_heads;
    const int h = blk - tok * num_heads;
    const int tid = threadIdx.x;
    const bool active = (tid < head_dim);

    const unsigned long long q_off = ((unsigned long long)tok * num_heads + h) * head_dim;
    const float qv = active ? (bf16_to_f32(q[q_off + tid]) * scale) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    __shared__ float red[4];

    for (int t = 0; t < seq_len; ++t) {
        const unsigned long long kv_off = ((unsigned long long)t * num_heads + h) * head_dim;
        float dot = active ? (qv * bf16_to_f32(k[kv_off + tid])) : 0.0f;
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
        if ((tid & 31) == 0) red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) red[0] = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        float s = red[0];

        float nm = fmaxf(m_max, s);
        float alpha = __expf(m_max - nm);
        float p = __expf(s - nm);
        if (active) {
            acc = acc * alpha + p * bf16_to_f32(v[kv_off + tid]);
        }
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    if (active) {
        out[q_off + tid] = f32_to_bf16(acc / fmaxf(l_sum, 1e-20f));
    }
}

// Seleção e projeções agrupadas para a geração MoE de um token.
// O layout deve corresponder a MoeExpertViews/MoeSelection no Rust.
struct MoeExpertViews {
    unsigned long long gate_up[5];
    unsigned long long down[5];
    unsigned long long rank;
};
struct MoeSelection { MoeExpertViews entries[8]; };

extern "C" __global__ void moe_set_selection(
    MoeExpertViews* dst, MoeSelection selection, int count) {
    int i = threadIdx.x;
    if (i < count) dst[i] = selection.entries[i];
}

// Para camadas cujos especialistas estão todos residentes, a seleção permanece na GPU.
extern "C" __global__ void moe_select_resident(
    const MoeExpertViews* table, const int* indices, MoeExpertViews* dst,
    int count, int num_experts) {
    int i = threadIdx.x;
    if (i < count) {
        int eid = indices[i];
        if (eid >= 0 && eid < num_experts) {
            // A referência acumula os especialistas em ordem crescente de ID.
            int pos = 0;
            for (int j = 0; j < count; ++j) pos += indices[j] < eid;
            MoeExpertViews v = table[eid];
            v.rank = i;
            dst[pos] = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 12) moe_group_w16(
    const MoeExpertViews* selection,
    const unsigned short* input, unsigned short* output,
    int rows, int cols, int blocks_per_expert, int count, int down) {
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int hlane = lane & 15;
    const int warp_in_block = threadIdx.x >> 5;
    const int half_in_block = (warp_in_block << 1) | half;
    const int expert = blockIdx.x / blocks_per_expert;
    const int local_block = blockIdx.x % blocks_per_expert;
    if (expert >= count) return;
    const unsigned long long* w = down ? selection[expert].down : selection[expert].gate_up;
    const unsigned char* common = reinterpret_cast<const unsigned char*>(w[0]);
    const unsigned char* codes = reinterpret_cast<const unsigned char*>(w[1]);
    const unsigned char* escapes = reinterpret_cast<const unsigned char*>(w[2]);
    const unsigned char* table = reinterpret_cast<const unsigned char*>(w[3]);
    const unsigned int* offsets = reinterpret_cast<const unsigned int*>(w[4]);
    if (down) input += (unsigned long long)expert * cols;
    output += (unsigned long long)expert * rows;
    const int warp_id = local_block * (blockDim.x >> 5) + warp_in_block;
    const int row = (warp_id << 1) | half;
    if (row >= rows) return;

    const int tiles_per_row = cols >> 8;
    __shared__ unsigned short smem[8][256];
    const unsigned long long tbl64 = load_tbl64(table);

    const int u32_0 = (6 * hlane) >> 2;
    const int u32_1 = u32_0 + 1;
    const int odd_h = hlane & 1;
    const unsigned int hmask = half ? 0xffff0000u : 0x0000ffffu;
    const uint4* common_u4 = reinterpret_cast<const uint4*>(common);
    const uint2* codes_u2 = reinterpret_cast<const uint2*>(codes);

    const unsigned long long row_tile_base = (unsigned long long)row * tiles_per_row;
    float sum = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const unsigned long long tile = row_tile_base + t;
        uint4 cbytes = common_u4[tile * 16ULL + hlane];
        uint2 cw = (hlane < 12) ? codes_u2[tile * 12ULL + hlane] : make_uint2(0u, 0u);
        unsigned int tile_off = (hlane == 0) ? offsets[tile] : 0u;
        tile_off = __shfl_sync(hmask, tile_off, 0, 16);

        unsigned int e0 = __shfl_sync(hmask, cw.x, u32_0 >> 1, 16);
        unsigned int o0 = __shfl_sync(hmask, cw.y, u32_0 >> 1, 16);
        unsigned int w0 = (u32_0 & 1) ? o0 : e0;
        unsigned int e1 = __shfl_sync(hmask, cw.x, u32_1 >> 1, 16);
        unsigned int o1 = __shfl_sync(hmask, cw.y, u32_1 >> 1, 16);
        unsigned int w1 = (u32_1 & 1) ? o1 : e1;

        unsigned int lo24 = (!odd_h) ? (w0 & 0xffffffu) : (((w0 >> 16) | (w1 << 16)) & 0xffffffu);
        unsigned int hi24 = (!odd_h) ? (((w0 >> 24) | (w1 << 8)) & 0xffffffu) : ((w1 >> 8) & 0xffffffu);

        unsigned int hits0 = lo24 & (lo24 >> 1) & (lo24 >> 2) & 0x249249u;
        unsigned int hits1 = hi24 & (hi24 >> 1) & (hi24 >> 2) & 0x249249u;
        unsigned int count = __popc(hits0) + __popc(hits1);
        unsigned int prefix = count;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            unsigned int prev = __shfl_up_sync(hmask, prefix, d, 16);
            if (hlane >= d) prefix += prev;
        }
        unsigned int esc_ptr = tile_off + prefix - count;

        unsigned int p0[4], p1[4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (lo24 >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) p0[i >> 1] = word; else p0[i >> 1] |= (word << 16);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int code = (hi24 >> (3 * i)) & 7u;
            unsigned int ex = (code == 7u) ? (unsigned int)escapes[esc_ptr++]
                                           : ((unsigned int)(tbl64 >> (code << 3)) & 255u);
            unsigned int c = ((i < 4 ? cbytes.z : cbytes.w) >> (8 * (i & 3))) & 255u;
            unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
            if ((i & 1) == 0) p1[i >> 1] = word; else p1[i >> 1] |= (word << 16);
        }
        uint4* dst4 = reinterpret_cast<uint4*>(&smem[half_in_block][hlane * 16]);
        dst4[0] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        dst4[1] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
        __syncwarp(hmask);

        const int col_base = t << 8;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            int pos = (g << 4) + hlane;
            sum = __fmaf_rn(bf16_to_f32(smem[half_in_block][pos]), bf16_to_f32(input[col_base + pos]), sum);
        }
        __syncwarp(hmask);
    }
    #pragma unroll
    for (int d = 8; d; d >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(hmask, sum, d, 16));
    if (hlane == 0) output[row] = f32_to_bf16(sum);
}


extern "C" __global__ void moe_group_swiglu(
    const unsigned short* gate_up, unsigned short* mid, int inter, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inter * count) return;
    int expert = idx / inter;
    int i = idx % inter;
    const unsigned short* gu = gate_up + (unsigned long long)expert * 2 * inter;
    float g = bf16_to_f32(gu[i]);
    float u = bf16_to_f32(gu[inter + i]);
    float silu = g / (1.0f + expf(-g));
    mid[idx] = f32_to_bf16(bf16_to_f32(f32_to_bf16(silu)) * u);
}

// Preserva o arredondamento BF16 após cada soma, na ordem dos descritores.
extern "C" __global__ void moe_group_reduce(
    const unsigned short* shared_out, const unsigned short* shared_gate,
    const unsigned short* expert_out, const float* weights,
    const MoeExpertViews* selection, unsigned short* output, const float* gate_lut,
    int hidden, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float gate = gate_lut[shared_gate[0]];
    unsigned short acc = f32_to_bf16(gate * bf16_to_f32(shared_out[i]));
    for (int k = 0; k < count; ++k) {
        float w = weights[selection[k].rank];
        acc = f32_to_bf16(bf16_to_f32(acc) + w * bf16_to_f32(expert_out[(unsigned long long)k * hidden + i]));
    }
    output[i] = acc;
}

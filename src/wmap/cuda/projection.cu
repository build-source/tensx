// Projeção BF16 por vetor com acumulação FP32 e ordem de redução explícita.
__device__ __forceinline__ float bf16_float(unsigned short word) {
    return __uint_as_float((unsigned int)word << 16);
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int delta = 16; delta > 0; delta >>= 1)
        value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, delta));
    return value;
}

__device__ __forceinline__ unsigned short decode_word(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, int tile, int pos, int lane, int& running) {
    unsigned long long index = (unsigned long long)tile * 256 + pos;
    unsigned long long bit = index * 3;
    unsigned long long byte = bit >> 3;
    int shift = bit & 7;
    unsigned int packed = codes[byte];
    if (shift > 5) packed |= (unsigned int)codes[byte + 1] << 8;
    int code = (packed >> shift) & 7;
    unsigned int mask = __ballot_sync(0xffffffffu, code == 7);
    unsigned int before = __popc(mask & ((1u << lane) - 1u));
    unsigned int ex = code == 7 ? escapes[offsets[tile] + running + before] : table[code];
    running += __popc(mask);
    unsigned int c = common[index];
    return (unsigned short)(((c & 128u) << 8) | (ex << 7) | (c & 127u));
}

extern "C" __global__ void native_mv(
    const unsigned short* weights, const unsigned short* input, float* output,
    int rows, int cols) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int tile = 0; tile < cols / 256; ++tile) {
        for (int group = 0; group < 8; ++group) {
            int col = tile * 256 + group * 32 + lane;
            float w = bf16_float(weights[(unsigned long long)row * cols + col]);
            sum = __fmaf_rn(w, bf16_float(input[col]), sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) output[row] = sum;
}

extern "C" __global__ void fused_mv(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input, float* output,
    int rows, int cols) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int t = 0; t < cols / 256; ++t) {
        int tile = row * (cols / 256) + t;
        int running = 0;
        for (int group = 0; group < 8; ++group) {
            int pos = group * 32 + lane;
            unsigned short word = decode_word(common, codes, escapes, table, offsets, tile, pos, lane, running);
            sum = __fmaf_rn(bf16_float(word), bf16_float(input[t * 256 + pos]), sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) output[row] = sum;
}

extern "C" __global__ void unpack_weights(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, unsigned short* output, int tiles) {
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tile >= tiles) return;
    int running = 0;
    for (int group = 0; group < 8; ++group) {
        int pos = group * 32 + lane;
        output[(unsigned long long)tile * 256 + pos] =
            decode_word(common, codes, escapes, table, offsets, tile, pos, lane, running);
    }
}

// Variante de quatro bits. O bit alto do índice indica ausência de escapes no bloco.
__device__ __forceinline__ unsigned short decode_word4(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, int tile, int pos, int lane, int& running) {
    unsigned long long index = (unsigned long long)tile * 256 + pos;
    unsigned int code = (codes[index >> 1] >> ((index & 1) * 4)) & 15;
    unsigned int offset = offsets[tile];
    unsigned int ex;
    if (offset & 0x80000000u) {
        ex = table[code];
    } else {
        unsigned int mask = __ballot_sync(0xffffffffu, code == 15);
        unsigned int before = __popc(mask & ((1u << lane) - 1u));
        ex = code == 15 ? escapes[offset + running + before] : table[code];
        running += __popc(mask);
    }
    unsigned int c = common[index];
    return (unsigned short)(((c & 128u) << 8) | (ex << 7) | (c & 127u));
}

extern "C" __global__ void fused_mv4(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input, float* output,
    int rows, int cols) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int t = 0; t < cols / 256; ++t) {
        int tile = row * (cols / 256) + t;
        int running = 0;
        for (int group = 0; group < 8; ++group) {
            int pos = group * 32 + lane;
            unsigned short word = decode_word4(common, codes, escapes, table, offsets, tile, pos, lane, running);
            sum = __fmaf_rn(bf16_float(word), bf16_float(input[t * 256 + pos]), sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) output[row] = sum;
}

extern "C" __global__ void unpack_weights4(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, unsigned short* output, int tiles) {
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tile >= tiles) return;
    int running = 0;
    for (int group = 0; group < 8; ++group) {
        int pos = group * 32 + lane;
        output[(unsigned long long)tile * 256 + pos] =
            decode_word4(common, codes, escapes, table, offsets, tile, pos, lane, running);
    }
}

// Três planos de bits por grupo de 32 pesos, com índice de escapes por grupo.
__device__ __forceinline__ unsigned short decode_planes(
    const unsigned char* common, const unsigned int* planes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, int group, int lane) {
    const unsigned int* p = planes + (unsigned long long)group * 3;
    unsigned int code = ((p[0] >> lane) & 1u) | (((p[1] >> lane) & 1u) << 1) |
                        (((p[2] >> lane) & 1u) << 2);
    unsigned int offset = offsets[group];
    unsigned int ex;
    if (offset & 0x80000000u) {
        ex = table[code];
    } else {
        unsigned int mask = __ballot_sync(0xffffffffu, code == 7);
        unsigned int before = __popc(mask & ((1u << lane) - 1u));
        ex = code == 7 ? escapes[offset + before] : table[code];
    }
    unsigned int c = common[(unsigned long long)group * 32 + lane];
    return (unsigned short)(((c & 128u) << 8) | (ex << 7) | (c & 127u));
}

extern "C" __global__ void fused_planes(
    const unsigned char* common, const unsigned int* planes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input, float* output,
    int rows, int cols) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int group = 0; group < cols / 32; ++group) {
        int index = row * (cols / 32) + group;
        unsigned short word = decode_planes(common, planes, escapes, table, offsets, index, lane);
        sum = __fmaf_rn(bf16_float(word), bf16_float(input[group * 32 + lane]), sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) output[row] = sum;
}

extern "C" __global__ void unpack_planes(
    const unsigned char* common, const unsigned int* planes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, unsigned short* output, int groups) {
    int lane = threadIdx.x & 31;
    int group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= groups) return;
    output[(unsigned long long)group * 32 + lane] =
        decode_planes(common, planes, escapes, table, offsets, group, lane);
}

// WXE1, oito palavras contíguas por thread. A soma prefixada do warp
// localiza os escapes sem alterar a ordem dos pesos enviados a F.linear.
extern "C" __global__ void unpack_vector(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, unsigned short* output, int tiles) {
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tile >= tiles) return;
    unsigned long long idx = (unsigned long long)tile * 32 + lane;
    const unsigned char *p = codes + idx * 3;
    unsigned bits = p[0] | (p[1] << 8) | (p[2] << 16);
    unsigned hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
    uint2 bytes = reinterpret_cast<const uint2*>(common)[idx];
    unsigned count = __popc(hits), prefix = count;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned prev = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += prev;
    }
    unsigned base = offsets[tile] + prefix - count;
    unsigned pairs[4] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned code = (bits >> (3*i)) & 7;
        unsigned rank = __popc(hits & ((1u << (3*i))-1));
        unsigned ex = (code == 7) ? escapes[base + rank] : table[code];
        unsigned c = ((i < 4 ? bytes.x : bytes.y) >> (8*(i%4))) & 255;
        unsigned word = ((c & 128) << 8) | (ex << 7) | (c & 127);
        pairs[i/2] |= word << (16*(i%2));
    }
    reinterpret_cast<uint4*>(output)[idx] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// Assinatura observada com F.linear em BF16, lote 1 na RTX 4070.
// A seleção e os testes de compatibilidade ficam no host.
__device__ __forceinline__ unsigned short round_bf16(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

template<int Width>
__device__ __forceinline__ void exact_row(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input,
    unsigned short* output, int row, int cols) {
    const int lane = threadIdx.x & 31;
    float sum = 0.0f;
    for (int t = 0; t < cols / 256; ++t) {
        int tile = row * (cols / 256) + t;
        int running = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int pos = g * 32 + lane;
            unsigned short word = decode_word(common, codes, escapes, table, offsets,
                                              tile, pos, lane, running);
            float w = bf16_float(word), x = bf16_float(input[t * 256 + pos]);
            if (Width == 16) {
                // Cada faixa soma, em ordem, as colunas i, i+16, i+32...
                float wh = __shfl_down_sync(0xffffffffu, w, 16);
                float xh = __shfl_down_sync(0xffffffffu, x, 16);
                sum = __fmaf_rn(wh, xh, __fmaf_rn(w, x, sum));
            } else {
                sum = __fmaf_rn(w, x, sum);
            }
        }
    }
    #pragma unroll
    for (int d = Width/2; d; d >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d, Width));
    if (lane == 0) output[row] = round_bf16(sum);
}

extern "C" __global__ void fused_exact_w16(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input,
    unsigned short* output, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    exact_row<16>(common, codes, escapes, table, offsets, input, output, row, cols);
}

extern "C" __global__ void fused_exact_w32(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input,
    unsigned short* output, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    exact_row<32>(common, codes, escapes, table, offsets, input, output, row, cols);
}

// Reproduz CUTLASS WMMA BF16 s161616 (ex.: 2048x1024 no Qwen3-0.6B) usando
// mma.sync.aligned.m16n8k16 diretamente sobre pesos decodificados de WXE1.
extern "C" __global__ void fused_exact_mma16(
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
    const int warp_in_block = threadIdx.x >> 5;
    const int warp = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int row_base = warp * 16;
    if (row_base >= rows) return;

    __shared__ unsigned short smem[4][16][16];

    unsigned int tbl[7];
    #pragma unroll
    for (int i = 0; i < 7; ++i) tbl[i] = table[i];

    const int r_local = lane >> 1;
    const int side = lane & 1;
    const int my_row = row_base + r_local;
    const int tiles_per_row = cols >> 8;

    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const unsigned long long tile = (unsigned long long)my_row * tiles_per_row + t;
        unsigned int running = offsets[tile];
        const unsigned char* tile_common = common + (tile << 8);
        const unsigned char* tile_codes = codes + tile * 96ULL;

        #pragma unroll 4
        for (int kc = 0; kc < 16; ++kc) {
            const int sub = kc * 2 + side;
            const unsigned char* cp_ptr = tile_codes + sub * 3;
            unsigned int bits = (unsigned int)cp_ptr[0]
                              | ((unsigned int)cp_ptr[1] << 8)
                              | ((unsigned int)cp_ptr[2] << 16);
            unsigned int hits = bits & (bits >> 1) & (bits >> 2) & 0x249249u;
            unsigned int my_cnt = __popc(hits);
            unsigned int other_cnt = __shfl_xor_sync(0xffffffffu, my_cnt, 1);
            unsigned int esc_base = running + (side ? other_cnt : 0u);
            running += my_cnt + other_cnt;

            uint2 cbytes = reinterpret_cast<const uint2*>(tile_common)[sub];
            unsigned int pairs[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned int code = (bits >> (3 * i)) & 7u;
                unsigned int ex;
                if (code == 7u) {
                    unsigned int rank = __popc(hits & ((1u << (3 * i)) - 1u));
                    ex = escapes[esc_base + rank];
                } else {
                    ex = tbl[code];
                }
                unsigned int c = ((i < 4 ? cbytes.x : cbytes.y) >> (8 * (i & 3))) & 255u;
                unsigned int word = ((c & 128u) << 8) | (ex << 7) | (c & 127u);
                if ((i & 1) == 0) pairs[i >> 1] = word;
                else pairs[i >> 1] |= (word << 16);
            }
            *reinterpret_cast<uint4*>(&smem[warp_in_block][r_local][side * 8]) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            __syncwarp();

            int c0 = tid_in_group * 2;
            int c1 = c0 + 8;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem[warp_in_block][groupID][c0]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem[warp_in_block][groupID + 8][c0]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem[warp_in_block][groupID][c1]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem[warp_in_block][groupID + 8][c1]);

            int k_col = (t << 8) + (kc << 4);
            unsigned int b0 = (groupID == 0) ? *reinterpret_cast<const unsigned int*>(input + k_col + c0) : 0u;
            unsigned int b1 = (groupID == 0) ? *reinterpret_cast<const unsigned int*>(input + k_col + c1) : 0u;

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            __syncwarp();
        }
    }

    if (tid_in_group == 0) {
        output[row_base + groupID] = round_bf16(d0);
        output[row_base + groupID + 8] = round_bf16(d2);
    }
#endif
}

extern "C" __global__ void fused_exact(
    const unsigned char* common, const unsigned char* codes,
    const unsigned char* escapes, const unsigned char* table,
    const unsigned int* offsets, const unsigned short* input,
    unsigned short* output, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    if (cols == 9728 || (rows == 1024 && cols == 1024))
        exact_row<32>(common, codes, escapes, table, offsets, input, output, row, cols);
    else
        exact_row<16>(common, codes, escapes, table, offsets, input, output, row, cols);
}

// ============================================================================
// Variante otimizada (fused_opt): mesma ordem exata de redução, sem spills de
// tabela em memória local (tbl64 em registradores), leituras coalescidas
// vetorizadas (uint4/uint2/uint32), 2 linhas/warp em W=16 e 16 warps/bloco em MMA16.
// ============================================================================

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
            sum = __fmaf_rn(bf16_float(smem[half_in_block][pos]), bf16_float(input[col_base + pos]), sum);
        }
        __syncwarp(hmask);
    }
    #pragma unroll
    for (int d = 8; d; d >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(hmask, sum, d, 16));
    if (hlane == 0) output[row] = round_bf16(sum);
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
                sum = __fmaf_rn(bf16_float(smem[warp_in_block][pos]), bf16_float(input[col_base + pos]), sum);
            }
            __syncwarp();
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d));
        if (lane == 0) output[row] = round_bf16(sum);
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
        output[row_base + groupID] = round_bf16(d0);
        output[row_base + groupID + 8] = round_bf16(d2);
    }
#endif
}

// Decodifica sob demanda apenas as linhas solicitadas de uma tabela de embeddings WXE1.
// 1 warp decodifica 1 bloco de 256 pesos (cols/256 blocos por token).
extern "C" __global__ void embed_gather_wxe1(
    const unsigned char* __restrict__ common,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ escapes,
    const unsigned char* __restrict__ table,
    const unsigned int* __restrict__ offsets,
    const long long* __restrict__ token_ids,
    unsigned short* __restrict__ output,
    int num_tokens, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int tiles_per_row = cols >> 8;
    const int total_work = num_tokens * tiles_per_row;
    if (warp_id >= total_work) return;

    const int tok_idx = warp_id / tiles_per_row;
    const int t = warp_id - tok_idx * tiles_per_row;
    const long long row = token_ids[tok_idx];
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

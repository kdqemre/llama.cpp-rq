#include "common.cuh"
#include "dense-compress.cuh"
#include "rq4-signs.cuh"
#include "unary.cuh"

#include <cstdlib>
#include <cstring>

// ============================================================================
// Codec helpers
// ============================================================================

static __device__ __forceinline__ float c12_bf16_bits_to_f32(uint16_t w) {
    return __uint_as_float((uint32_t) w << 16);
}

static __device__ __forceinline__ float c12_e4m3_to_f32(uint8_t c) {
    const int s = c >> 7;
    const int e = (c >> 3) & 0x0F;
    const int m = c & 0x07;
    float v;
    if (e == 0) {
        v = (float) m * 0.001953125f;
    } else if (e == 15) {
        if (m == 7) {
            return __uint_as_float(0x7FC00000u);
        }
        v = (1.0f + (float) m * 0.125f) * 256.0f;
    } else {
        v = (1.0f + (float) m * 0.125f) * __int_as_float((e + 120) << 23);
    }
    return s ? -v : v;
}

// Branchless conversion matching c12_e4m3_to_f32 for all 256 byte values.
static __device__ __forceinline__ float mxfp8_e4m3_bits(uint8_t c) {
    const uint32_t s = (c >> 7) & 1u;
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 15u && m == 7u) {
        return __uint_as_float(0x7FC00000u); // E4M3FN NaN (0x7F/0xFF)
    }
    const float normal = __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
    const float sub = ((s != 0) ? -(float) m : (float) m) * 0.001953125f;
    return e ? normal : sub;
}

static __device__ __forceinline__ float mxfp8_e8m0_scale(uint8_t sc) {
    // Fast path for normal E8M0 exponents 1..254; preserve 2^-127 and NaN.
    if (__builtin_expect((uint32_t) (uint8_t) (sc - 1) < 254u, 1)) {
        return __uint_as_float((uint32_t) sc << 23);
    }
    return sc == 0 ? __uint_as_float(0x00400000u) : __uint_as_float(0x7FC00000u);
}

static __device__ __forceinline__ float2 mxfp8_hw_decode2(uint8_t c0, uint8_t c1) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t pair = (uint16_t) c0 | ((uint16_t) c1 << 8);
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) pair, __NV_E4M3);
    __half2 h2;
    memcpy(&h2, &hr, sizeof(h2));
    return __half22float2(h2);
#else
    return make_float2(mxfp8_e4m3_bits(c0), mxfp8_e4m3_bits(c1));
#endif
}
static __device__ __forceinline__ float mxfp8_hw_decode1(uint8_t c) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    __half h;
    memcpy(&h, &hr, sizeof(h));
    return __half2float(h);
#else
    return mxfp8_e4m3_bits(c);
#endif
}

static __device__ __forceinline__ float mxint8_code_f32(uint8_t c) {
    return (float) (int8_t) c;
}

static __device__ __forceinline__ float mxint8_scale_f32(uint8_t s) {
    // scale = (1 + m/16) * 2^(e - 19), e=0..15, m=0..15; all bytes are valid normals.
    const uint32_t e = (uint32_t) (s >> 4);
    const uint32_t m = (uint32_t) (s & 0x0F);
    const uint32_t u = ((e + (127u - 19u)) << 23) | (m << 19);
    return __uint_as_float(u);
}

static __device__ __forceinline__ uint16_t c12_f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return (uint16_t) ((u >> 16) | 0x0040u); // preserve NaN, set BF16 quiet bit
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ float c12_decode_elem(const uint8_t * blk, int i, int bs, int bb) {
    (void) bb;
    const int tail_off = bs + bs / 2;
    const uint16_t t0 = (uint16_t) blk[tail_off] | ((uint16_t) blk[tail_off + 1] << 8);
    const int base = t0 & 0xFF;
    const int count = t0 >> 8;
    const uint8_t packed = blk[bs + (i >> 3) * 4 + (i & 3)];
    const uint8_t code = (i & 4) ? (packed >> 4) : (packed & 0x0F);
    int hi = base + (code & 7);
    for (int s = 0; s < count; ++s) {
        const uint16_t e = (uint16_t) blk[tail_off + 2 + 2 * s] |
                           ((uint16_t) blk[tail_off + 3 + 2 * s] << 8);
        if ((int) (e & 0x1FF) == i) {
            hi = e >> 9;
            break;
        }
    }
    const uint16_t word = (uint16_t) blk[i] | ((uint16_t) hi << 8) | ((uint16_t) (code & 8) << 12);
    return c12_bf16_bits_to_f32(word);
}

// ============================================================================
// Dequantization fallback kernels
// ============================================================================

template <int BS, int BB>
static __global__ void dequant_bf16_c12_kernel(const uint8_t * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int64_t b = idx / BS;
    const int i = (int) (idx - b * BS);
    const uint8_t * blk = src + b * BB;
    const int tail_off = BS + BS / 2;
    const uint16_t t0 = (uint16_t) blk[tail_off] | ((uint16_t) blk[tail_off + 1] << 8);
    const int base = t0 & 0xFF;
    const int count = t0 >> 8;
    const uint8_t packed = blk[BS + (i >> 3) * 4 + (i & 3)];
    const uint8_t code = (i & 4) ? (packed >> 4) : (packed & 0x0F);
    int hi = base + (code & 7);
    for (int s = 0; s < count; ++s) {
        const uint16_t e = (uint16_t) blk[tail_off + 2 + 2 * s] |
                           ((uint16_t) blk[tail_off + 3 + 2 * s] << 8);
        if ((int) (e & 0x1FF) == i) {
            hi = e >> 9;
            break;
        }
    }
    dst[idx] = (uint16_t) blk[i] | ((uint16_t) hi << 8) | ((uint16_t) (code & 8) << 12);
}

static __global__ void dequant_mxint8_kernel(const uint8_t * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int64_t b = idx >> 5;
    const int i = (int) (idx & 31);
    const uint8_t * blk = src + b * 33;
    const float scale = mxint8_scale_f32(blk[32]);
    dst[idx] = c12_f32_to_bf16_bits(mxint8_code_f32(blk[i]) * scale);
}

static __global__ void dequant_mxfp8_kernel(const uint8_t * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int64_t b = idx >> 5;
    const int i = (int) (idx & 31);
    const uint8_t * blk = src + b * 33;
    const uint8_t sc = blk[32];
    const float scale = mxfp8_e8m0_scale(sc);
    dst[idx] = c12_f32_to_bf16_bits(mxfp8_e4m3_bits(blk[i]) * scale);
}

// Vectorized hardware-FP8 dequant: one half-warp per 32-code MXFP8 block.
// Loads 2 adjacent codes per lane, converts via native cvt.e4m3x2 and writes one 32-bit BF16 pair.
static __global__ void __launch_bounds__(256) dequant_mxfp8_vec_kernel(const uint8_t * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int l16  = lane & 15;
    const int64_t warp_id = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t bid = warp_id * 2 + half;
    if ((bid + 1) * 32 > n) {
        return;
    }
    const uint8_t * blk = src + bid * 33;
    const uint8_t c0 = blk[2 * l16];
    const uint8_t c1 = blk[2 * l16 + 1];
    const float2 fv = mxfp8_hw_decode2(c0, c1);
    const float scale = mxfp8_e8m0_scale(blk[32]);
    const uint32_t packed = (uint32_t) c12_f32_to_bf16_bits(fv.x * scale) |
                            ((uint32_t) c12_f32_to_bf16_bits(fv.y * scale) << 16);
    reinterpret_cast<uint32_t *>(dst + bid * 32)[l16] = packed;
}

// ============================================================================
// Legacy direct decode kernels (reference, selectable for A/B)
// ============================================================================

template <bool BF16>
static __device__ __forceinline__ float load_act_value(const void * p, int64_t i) {
    if constexpr (BF16) {
        return __uint_as_float((uint32_t) ((const uint16_t *) p)[i] << 16);
    } else {
        return ((const float *) p)[i];
    }
}

template <int BS, int BB, bool BF16>
static __global__ void legacy_c12_direct_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    const int64_t n = blockIdx.x;
    if (n >= n_rows) {
        return;
    }
    const uint8_t * row = src0 + (size_t) n * row_stride;
    float acc = 0.0f;
    const int64_t nblocks = K / BS;
    for (int64_t b = 0; b < nblocks; ++b) {
        const uint8_t * blk = row + (size_t) b * BB;
        for (int i = threadIdx.x; i < BS; i += blockDim.x) {
            const int64_t k = b * BS + i;
            acc += c12_decode_elem(blk, i, BS, BB) * load_act_value<BF16>(src1, k);
        }
    }
    __shared__ float smem[32];
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (int) (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            dst[n] = v;
        }
    }
}

template <bool BF16>
static __global__ void legacy_mxfp8_direct_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    const int64_t n = blockIdx.x;
    if (n >= n_rows) {
        return;
    }
    const uint8_t * row = src0 + (size_t) n * row_stride;
    float acc = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const uint8_t * blk = row + (k >> 5) * 33;
        const int i = (int) (k & 31);
        const uint8_t sc = blk[32];
        const float scale = mxfp8_e8m0_scale(sc);
        acc += mxfp8_e4m3_bits(blk[i]) * scale * load_act_value<BF16>(src1, k);
    }
    __shared__ float smem[32];
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (int) (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (threadIdx.x == 0) {
            dst[n] = v;
        }
    }
}

// ============================================================================
// Optimized MXFP8 GEMV kernels: one warp per output row (or 2 rows/warp),
// x reused across rows in registers, coalesced 32-byte code loads per warp.
// ============================================================================

template <bool USE_LUT>
static __device__ __forceinline__ float decode_code(uint8_t code, const float * __restrict__ lut) {
    if constexpr (USE_LUT) {
        return lut[code];
    } else {
        return mxfp8_e4m3_bits(code);
    }
}

template <bool BF16, int ROWS, bool USE_LUT>
static __global__ void __launch_bounds__(256) mxfp8_warp_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    if constexpr (USE_LUT) {
        lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
        __syncthreads();
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t row0 = (int64_t) blockIdx.x * warps_per_block * ROWS + (int64_t) warp * ROWS;
    if (row0 >= n_rows) {
        return;
    }
    const bool valid1 = (ROWS == 2) && (row0 + 1 < n_rows);
    const uint8_t * row_ptr0 = src0 + (size_t) row0 * row_stride;
    const uint8_t * row_ptr1 = valid1 ? (src0 + (size_t) (row0 + 1) * row_stride) : row_ptr0;
    const int nb = (int) (K >> 5);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint8_t * blk0 = row_ptr0;
    const uint8_t * blk1 = row_ptr1;
    #pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const uint8_t code0 = blk0[lane];
        const uint8_t sc0 = blk0[32];
        const float w0 = decode_code<USE_LUT>(code0, lut) * mxfp8_e8m0_scale(sc0);
        acc0 += w0 * x;
        if constexpr (ROWS == 2) {
            if (valid1) {
                const uint8_t code1 = blk1[lane];
                const uint8_t sc1 = blk1[32];
                const float w1 = decode_code<USE_LUT>(code1, lut) * mxfp8_e8m0_scale(sc1);
                acc1 += w1 * x;
            }
        }
        blk0 += 33;
        if constexpr (ROWS == 2) {
            if (valid1) {
                blk1 += 33;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        if constexpr (ROWS == 2) {
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
        }
    }
    if (lane == 0) {
        dst[row0] = acc0;
        if constexpr (ROWS == 2) {
            if (valid1) {
                dst[row0 + 1] = acc1;
            }
        }
    }
}

// Eight warps cooperate on two rows (same mapping as the tuned MXFP8 decode path).
template <bool BF16>
static __global__ void __launch_bounds__(256) mxint8_tile2_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float parts[2][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    if (rowbase >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p0 = src0 + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * p1 = p0 + row_stride;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float w0 = mxint8_code_f32(p0[lane]) * mxint8_scale_f32(p0[32]);
        const float w1 = mxint8_code_f32(p1[lane]) * mxint8_scale_f32(p1[32]);
        a0 += w0 * x;
        a1 += w1 * x;
        p0 += 33 * 8; p1 += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) { parts[0][warp] = a0; parts[1][warp] = a1; }
    __syncthreads();
    if (warp < 2) {
        float v = (lane < 8) ? parts[warp][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[rowbase + warp] = v;
    }
}

// Eight warps cooperate on one row for small-N matrices.
template <bool BF16>
static __global__ void __launch_bounds__(256) mxint8_split8_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float parts[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p = src0 + (size_t) row * row_stride + (size_t) warp * 33;
    float acc = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float w = mxint8_code_f32(p[lane]) * mxint8_scale_f32(p[32]);
        acc += w * x;
        p += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) parts[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? parts[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[row] = v;
    }
}

template <bool BF16, int ROWS>
static __global__ void __launch_bounds__(256) mxint8_warp_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t row0 = (int64_t) blockIdx.x * warps_per_block * ROWS + (int64_t) warp * ROWS;
    if (row0 >= n_rows) {
        return;
    }
    const bool valid1 = (ROWS == 2) && (row0 + 1 < n_rows);
    const uint8_t * row_ptr0 = src0 + (size_t) row0 * row_stride;
    const uint8_t * row_ptr1 = valid1 ? (row_ptr0 + row_stride) : row_ptr0;
    const int nb = (int) (K >> 5);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint8_t * blk0 = row_ptr0;
    const uint8_t * blk1 = row_ptr1;
    #pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float w0 = mxint8_code_f32(blk0[lane]) * mxint8_scale_f32(blk0[32]);
        acc0 += w0 * x;
        if constexpr (ROWS == 2) {
            if (valid1) {
                const float w1 = mxint8_code_f32(blk1[lane]) * mxint8_scale_f32(blk1[32]);
                acc1 += w1 * x;
            }
        }
        blk0 += 33;
        if constexpr (ROWS == 2) {
            if (valid1) {
                blk1 += 33;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        if constexpr (ROWS == 2) {
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
        }
    }
    if (lane == 0) {
        dst[row0] = acc0;
        if constexpr (ROWS == 2) {
            if (valid1) {
                dst[row0 + 1] = acc1;
            }
        }
    }
}

// Hardware FP8-pair conversion variants (sm_89 cvt.rn.f16x2.e4m3x2).
template <bool BF16>
static __global__ void __launch_bounds__(256) mxfp8_tile2_hw_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float parts[2][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    if (rowbase >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p0 = src0 + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * p1 = p0 + row_stride;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float2 w = mxfp8_hw_decode2(p0[lane], p1[lane]);
        a0 += (w.x * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (w.y * mxfp8_e8m0_scale(p1[32])) * x;
        p0 += 33 * 8; p1 += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) { parts[0][warp] = a0; parts[1][warp] = a1; }
    __syncthreads();
    if (warp < 2) {
        float v = (lane < 8) ? parts[warp][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[rowbase + warp] = v;
    }
}

template <bool BF16, bool ADD_RESIDUAL>
static __global__ void __launch_bounds__(256) mxfp8_split8_hw_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1,
        const float * __restrict__ residual, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float parts[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p = src0 + (size_t) row * row_stride + (size_t) warp * 33;
    float acc = 0.0f;
    int b = warp;
    #pragma unroll 2
    for (; b + 8 < nb; b += 16, p += 33 * 16) {
        const float x0 = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float x1 = load_act_value<BF16>(src1, (int64_t) (b + 8) * 32 + lane);
        const float2 w = mxfp8_hw_decode2(p[lane], p[33 * 8 + lane]);
        acc += (w.x * mxfp8_e8m0_scale(p[32])) * x0;
        acc += (w.y * mxfp8_e8m0_scale(p[33 * 8 + 32])) * x1;
    }
    if (b < nb) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        acc += (mxfp8_hw_decode1(p[lane]) * mxfp8_e8m0_scale(p[32])) * x;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) parts[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? parts[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[row] = ADD_RESIDUAL ? (v + residual[row]) : v;
    }
}

template <bool BF16, bool ADD_RESIDUAL>
static __global__ void __launch_bounds__(512) mxfp8_tile2_512_hw_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1,
        const float * __restrict__ residual, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float parts[2][16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    if (rowbase >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p0 = src0 + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * p1 = p0 + row_stride;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 16) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float2 w = mxfp8_hw_decode2(p0[lane], p1[lane]);
        a0 += (w.x * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (w.y * mxfp8_e8m0_scale(p1[32])) * x;
        p0 += 33 * 16; p1 += 33 * 16;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) { parts[0][warp] = a0; parts[1][warp] = a1; }
    __syncthreads();
    if (warp < 2) {
        float v = (lane < 16) ? parts[warp][lane] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            const int64_t r = rowbase + warp;
            dst[r] = ADD_RESIDUAL ? (v + residual[r]) : v;
        }
    }
}

template <bool BF16>
static __global__ void __launch_bounds__(256) mxfp8_tile2_hw_add_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1,
        const float * __restrict__ residual, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float parts[2][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    if (rowbase >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p0 = src0 + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * p1 = p0 + row_stride;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float2 w = mxfp8_hw_decode2(p0[lane], p1[lane]);
        a0 += (w.x * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (w.y * mxfp8_e8m0_scale(p1[32])) * x;
        p0 += 33 * 8; p1 += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) { parts[0][warp] = a0; parts[1][warp] = a1; }
    __syncthreads();
    if (warp < 2) {
        float v = (lane < 8) ? parts[warp][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            const int64_t r = rowbase + warp;
            dst[r] = v + residual[r];
        }
    }
}

template <bool BF16>
static __global__ void __launch_bounds__(256) mxfp8_gate_up_glu_hw_kernel(
        const uint8_t * __restrict__ up_w, const uint8_t * __restrict__ gate_w,
        const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride,
        ggml_glu_op glu_op, float glu_limit) {
    __shared__ float parts[4][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    const int nb = (int) (K >> 5);
    const uint8_t * pu0 = up_w   + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * pu1 = pu0 + row_stride;
    const uint8_t * pg0 = gate_w + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * pg1 = pg0 + row_stride;
    float u0 = 0.0f, u1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float2 ug0 = mxfp8_hw_decode2(pu0[lane], pg0[lane]);
        const float2 ug1 = mxfp8_hw_decode2(pu1[lane], pg1[lane]);
        u0 += (ug0.x * mxfp8_e8m0_scale(pu0[32])) * x;
        g0 += (ug0.y * mxfp8_e8m0_scale(pg0[32])) * x;
        u1 += (ug1.x * mxfp8_e8m0_scale(pu1[32])) * x;
        g1 += (ug1.y * mxfp8_e8m0_scale(pg1[32])) * x;
        pu0 += 33 * 8; pu1 += 33 * 8; pg0 += 33 * 8; pg1 += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) {
        u0 += __shfl_down_sync(0xffffffffu, u0, off);
        u1 += __shfl_down_sync(0xffffffffu, u1, off);
        g0 += __shfl_down_sync(0xffffffffu, g0, off);
        g1 += __shfl_down_sync(0xffffffffu, g1, off);
    }
    if (lane == 0) {
        parts[0][warp] = u0; parts[1][warp] = u1;
        parts[2][warp] = g0; parts[3][warp] = g1;
    }
    __syncthreads();
    if (warp < 2) {
        float u = (lane < 8) ? parts[warp][lane] : 0.0f;
        float g = (lane < 8) ? parts[2 + warp][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            u += __shfl_down_sync(0xffffffffu, u, off);
            g += __shfl_down_sync(0xffffffffu, g, off);
        }
        if (lane == 0) dst[rowbase + warp] = ggml_cuda_op_glu_single(glu_op, g, u, glu_limit);
    }
}

// Warp-per-row with four independent accumulators (manual ILP-4).
template <bool BF16, bool USE_LUT>
static __global__ void __launch_bounds__(256) mxfp8_warp_ilp4_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    if constexpr (USE_LUT) {
        lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = (int64_t) blockIdx.x * 8 + warp;
    if (row >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p = src0 + (size_t) row * row_stride;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int b = 0;
    #pragma unroll 1
    for (; b + 3 < nb; b += 4, p += 33 * 4) {
        const float x0 = load_act_value<BF16>(src1, (int64_t) (b + 0) * 32 + lane);
        const float x1 = load_act_value<BF16>(src1, (int64_t) (b + 1) * 32 + lane);
        const float x2 = load_act_value<BF16>(src1, (int64_t) (b + 2) * 32 + lane);
        const float x3 = load_act_value<BF16>(src1, (int64_t) (b + 3) * 32 + lane);
        const uint8_t c0 = p[0 * 33 + lane], s0 = p[0 * 33 + 32];
        const uint8_t c1 = p[1 * 33 + lane], s1 = p[1 * 33 + 32];
        const uint8_t c2 = p[2 * 33 + lane], s2 = p[2 * 33 + 32];
        const uint8_t c3 = p[3 * 33 + lane], s3 = p[3 * 33 + 32];
        a0 += (decode_code<USE_LUT>(c0, lut) * mxfp8_e8m0_scale(s0)) * x0;
        a1 += (decode_code<USE_LUT>(c1, lut) * mxfp8_e8m0_scale(s1)) * x1;
        a2 += (decode_code<USE_LUT>(c2, lut) * mxfp8_e8m0_scale(s2)) * x2;
        a3 += (decode_code<USE_LUT>(c3, lut) * mxfp8_e8m0_scale(s3)) * x3;
    }
    for (; b < nb; ++b, p += 33) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        a0 += (decode_code<USE_LUT>(p[lane], lut) * mxfp8_e8m0_scale(p[32])) * x;
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) dst[row] = acc;
}

// Two rows per warp (hardware FP8 pair), 16 rows/block; requires N % 16 == 0.
template <bool BF16>
static __global__ void __launch_bounds__(256) mxfp8_warp_r2_hw_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t) blockIdx.x * 16 + (int64_t) warp * 2;
    if (row0 >= n_rows) return;
    const uint8_t * p0 = src0 + (size_t) row0 * row_stride;
    const uint8_t * p1 = p0 + row_stride;
    const int nb = (int) (K >> 5);
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        const float2 w = mxfp8_hw_decode2(p0[lane], p1[lane]);
        a0 += (w.x * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (w.y * mxfp8_e8m0_scale(p1[32])) * x;
        p0 += 33; p1 += 33;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) { dst[row0] = a0; dst[row0 + 1] = a1; }
}

// Warp-per-row with aligned 32-bit global->shared row-chunk staging.
// Global weight loads are fully aligned/coalesced; shared reads handle the 33-byte block layout.
template <bool BF16>
static __global__ void __launch_bounds__(256) mxfp8_warp_staged_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    __shared__ __align__(16) uint8_t sbuf[8][288];
    lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = (int64_t) blockIdx.x * 8 + warp;
    if (row >= n_rows) return;
    const uint8_t * rowptr = src0 + (size_t) row * row_stride;
    const int nb = (int) (K >> 5); // host requires K % 256 == 0
    uint8_t * ws = sbuf[warp];
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const uint8_t * src = rowptr + (size_t) b0 * 33;
        const uintptr_t addr = (uintptr_t) src;
        const uint32_t shift = (uint32_t) (addr & 3u);
        const uint8_t * aligned = (const uint8_t *) (addr - shift);
        const int nwords = (int) ((shift + 8 * 33 + 3u) >> 2);
        uint32_t * ws32 = (uint32_t *) ws;
        for (int wi = lane; wi < nwords; wi += 32) {
            ws32[wi] = *((const uint32_t *) (aligned + (size_t) wi * 4));
        }
        __syncwarp();
        const uint8_t * buf = ws + shift;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int b = b0 + j;
            const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
            const uint8_t * blk = buf + j * 33;
            acc += (lut[blk[lane]] * mxfp8_e8m0_scale(blk[32])) * x;
        }
        __syncwarp();
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) dst[row] = acc;
}

// Two rows per warp, 16 rows/block, requires n_rows % 16 == 0 (no branch in loop).
template <bool BF16, bool USE_LUT>
static __global__ void __launch_bounds__(256) mxfp8_warp_r2_full_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    if constexpr (USE_LUT) {
        lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t) blockIdx.x * 16 + (int64_t) warp * 2;
    if (row0 >= n_rows) return;
    const uint8_t * p0 = src0 + (size_t) row0 * row_stride;
    const uint8_t * p1 = p0 + row_stride;
    const int nb = (int) (K >> 5);
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        a0 += (decode_code<USE_LUT>(p0[lane], lut) * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (decode_code<USE_LUT>(p1[lane], lut) * mxfp8_e8m0_scale(p1[32])) * x;
        p0 += 33;
        p1 += 33;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) {
        dst[row0] = a0;
        dst[row0 + 1] = a1;
    }
}

// Eight warps per row, one row/block, full occupancy for small N.
template <bool BF16, bool USE_LUT>
static __global__ void __launch_bounds__(256) mxfp8_split8_full_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    if constexpr (USE_LUT) {
        lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
        __syncthreads();
    }
    __shared__ float parts[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p = src0 + (size_t) row * row_stride + (size_t) warp * 33;
    float acc = 0.0f;
    for (int b = warp; b < nb; b += 8, p += 33 * 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        acc += (decode_code<USE_LUT>(p[lane], lut) * mxfp8_e8m0_scale(p[32])) * x;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) parts[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? parts[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[row] = v;
    }
}

// Two rows per block, eight warps split K; requires n_rows % 2 == 0.
template <bool BF16, bool USE_LUT>
static __global__ void __launch_bounds__(256) mxfp8_tile2_full_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    if constexpr (USE_LUT) {
        lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
        __syncthreads();
    }
    __shared__ float parts[2][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    if (rowbase >= n_rows) return;
    const int nb = (int) (K >> 5);
    const uint8_t * p0 = src0 + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * p1 = p0 + row_stride;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        a0 += (decode_code<USE_LUT>(p0[lane], lut) * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (decode_code<USE_LUT>(p1[lane], lut) * mxfp8_e8m0_scale(p1[32])) * x;
        p0 += 33 * 8;
        p1 += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
    }
    if (lane == 0) {
        parts[0][warp] = a0;
        parts[1][warp] = a1;
    }
    __syncthreads();
    if (warp < 2) {
        float v = (lane < 8) ? parts[warp][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[rowbase + warp] = v;
    }
}

// 4 rows/block, 16 warps (512 threads) split K; x reused across four rows.
template <bool BF16>
static __global__ void __launch_bounds__(512) mxfp8_tile4_512_kernel(
        const uint8_t * __restrict__ src0, const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride) {
    __shared__ float lut[256];
    if (threadIdx.x < 256) lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
    __syncthreads();
    __shared__ float parts[4][16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 4;
    const int nb = (int) (K >> 5);
    const uint8_t * p0 = src0 + (size_t) (rowbase + 0) * row_stride + (size_t) warp * 33;
    const uint8_t * p1 = src0 + (size_t) (rowbase + 1) * row_stride + (size_t) warp * 33;
    const uint8_t * p2 = src0 + (size_t) (rowbase + 2) * row_stride + (size_t) warp * 33;
    const uint8_t * p3 = src0 + (size_t) (rowbase + 3) * row_stride + (size_t) warp * 33;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 16) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        a0 += (lut[p0[lane]] * mxfp8_e8m0_scale(p0[32])) * x;
        a1 += (lut[p1[lane]] * mxfp8_e8m0_scale(p1[32])) * x;
        a2 += (lut[p2[lane]] * mxfp8_e8m0_scale(p2[32])) * x;
        a3 += (lut[p3[lane]] * mxfp8_e8m0_scale(p3[32])) * x;
        p0 += 33 * 16; p1 += 33 * 16; p2 += 33 * 16; p3 += 33 * 16;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        parts[0][warp] = a0;
        parts[1][warp] = a1;
        parts[2][warp] = a2;
        parts[3][warp] = a3;
    }
    __syncthreads();
    if (warp < 4) {
        float v = (lane < 16) ? parts[warp][lane] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) dst[rowbase + warp] = v;
    }
}

// 4 rows x gate/up fused, 16 warps (512 threads), 8 accumulators/warp.
template <bool BF16>
static __global__ void __launch_bounds__(512) mxfp8_gate_up_glu4_512_kernel(
        const uint8_t * __restrict__ up_w, const uint8_t * __restrict__ gate_w,
        const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride,
        ggml_glu_op glu_op, float glu_limit) {
    __shared__ float lut[256];
    if (threadIdx.x < 256) lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
    __syncthreads();
    __shared__ float parts[8][16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 4;
    const int nb = (int) (K >> 5);
    const uint8_t * pu0 = up_w   + (size_t) (rowbase + 0) * row_stride + (size_t) warp * 33;
    const uint8_t * pu1 = up_w   + (size_t) (rowbase + 1) * row_stride + (size_t) warp * 33;
    const uint8_t * pu2 = up_w   + (size_t) (rowbase + 2) * row_stride + (size_t) warp * 33;
    const uint8_t * pu3 = up_w   + (size_t) (rowbase + 3) * row_stride + (size_t) warp * 33;
    const uint8_t * pg0 = gate_w + (size_t) (rowbase + 0) * row_stride + (size_t) warp * 33;
    const uint8_t * pg1 = gate_w + (size_t) (rowbase + 1) * row_stride + (size_t) warp * 33;
    const uint8_t * pg2 = gate_w + (size_t) (rowbase + 2) * row_stride + (size_t) warp * 33;
    const uint8_t * pg3 = gate_w + (size_t) (rowbase + 3) * row_stride + (size_t) warp * 33;
    float u0 = 0, u1 = 0, u2 = 0, u3 = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0;
    #pragma unroll 2
    for (int b = warp; b < nb; b += 16) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        u0 += (lut[pu0[lane]] * mxfp8_e8m0_scale(pu0[32])) * x;
        u1 += (lut[pu1[lane]] * mxfp8_e8m0_scale(pu1[32])) * x;
        u2 += (lut[pu2[lane]] * mxfp8_e8m0_scale(pu2[32])) * x;
        u3 += (lut[pu3[lane]] * mxfp8_e8m0_scale(pu3[32])) * x;
        g0 += (lut[pg0[lane]] * mxfp8_e8m0_scale(pg0[32])) * x;
        g1 += (lut[pg1[lane]] * mxfp8_e8m0_scale(pg1[32])) * x;
        g2 += (lut[pg2[lane]] * mxfp8_e8m0_scale(pg2[32])) * x;
        g3 += (lut[pg3[lane]] * mxfp8_e8m0_scale(pg3[32])) * x;
        pu0 += 33 * 16; pu1 += 33 * 16; pu2 += 33 * 16; pu3 += 33 * 16;
        pg0 += 33 * 16; pg1 += 33 * 16; pg2 += 33 * 16; pg3 += 33 * 16;
    }
    for (int off = 16; off > 0; off >>= 1) {
        u0 += __shfl_down_sync(0xffffffffu, u0, off); u1 += __shfl_down_sync(0xffffffffu, u1, off);
        u2 += __shfl_down_sync(0xffffffffu, u2, off); u3 += __shfl_down_sync(0xffffffffu, u3, off);
        g0 += __shfl_down_sync(0xffffffffu, g0, off); g1 += __shfl_down_sync(0xffffffffu, g1, off);
        g2 += __shfl_down_sync(0xffffffffu, g2, off); g3 += __shfl_down_sync(0xffffffffu, g3, off);
    }
    if (lane == 0) {
        parts[0][warp] = u0; parts[1][warp] = u1; parts[2][warp] = u2; parts[3][warp] = u3;
        parts[4][warp] = g0; parts[5][warp] = g1; parts[6][warp] = g2; parts[7][warp] = g3;
    }
    __syncthreads();
    if (warp < 4) {
        float u = (lane < 16) ? parts[warp][lane] : 0.0f;
        float g = (lane < 16) ? parts[4 + warp][lane] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) {
            u += __shfl_down_sync(0xffffffffu, u, off);
            g += __shfl_down_sync(0xffffffffu, g, off);
        }
        if (lane == 0) dst[rowbase + warp] = ggml_cuda_op_glu_single(glu_op, g, u, glu_limit);
    }
}

// Fused gate/up/GLU decode: two MXFP8 weight matrices sharing x and one output.
// Block = 8 warps splitting K, 2 output rows/block, 4 dot products per row pair.
template <bool BF16>
static __global__ void __launch_bounds__(256) mxfp8_gate_up_glu_kernel(
        const uint8_t * __restrict__ up_w, const uint8_t * __restrict__ gate_w,
        const void * __restrict__ src1, float * __restrict__ dst,
        int64_t K, int64_t n_rows, size_t row_stride,
        ggml_glu_op glu_op, float glu_limit) {
    __shared__ float lut[256];
    lut[threadIdx.x] = c12_e4m3_to_f32((uint8_t) threadIdx.x);
    __syncthreads();
    __shared__ float parts[4][8]; // up row0, up row1, gate row0, gate row1
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t rowbase = (int64_t) blockIdx.x * 2;
    const int nb = (int) (K >> 5);
    const uint8_t * pu0 = up_w   + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * pu1 = pu0 + row_stride;
    const uint8_t * pg0 = gate_w + (size_t) rowbase * row_stride + (size_t) warp * 33;
    const uint8_t * pg1 = pg0 + row_stride;
    float u0 = 0.0f, u1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
    #pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        const float x = load_act_value<BF16>(src1, (int64_t) b * 32 + lane);
        u0 += (lut[pu0[lane]] * mxfp8_e8m0_scale(pu0[32])) * x;
        u1 += (lut[pu1[lane]] * mxfp8_e8m0_scale(pu1[32])) * x;
        g0 += (lut[pg0[lane]] * mxfp8_e8m0_scale(pg0[32])) * x;
        g1 += (lut[pg1[lane]] * mxfp8_e8m0_scale(pg1[32])) * x;
        pu0 += 33 * 8; pu1 += 33 * 8; pg0 += 33 * 8; pg1 += 33 * 8;
    }
    for (int off = 16; off > 0; off >>= 1) {
        u0 += __shfl_down_sync(0xffffffffu, u0, off);
        u1 += __shfl_down_sync(0xffffffffu, u1, off);
        g0 += __shfl_down_sync(0xffffffffu, g0, off);
        g1 += __shfl_down_sync(0xffffffffu, g1, off);
    }
    if (lane == 0) {
        parts[0][warp] = u0;
        parts[1][warp] = u1;
        parts[2][warp] = g0;
        parts[3][warp] = g1;
    }
    __syncthreads();
    if (warp < 2) {
        const int r = warp;
        float u = (lane < 8) ? parts[r][lane] : 0.0f;
        float g = (lane < 8) ? parts[2 + r][lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            u += __shfl_down_sync(0xffffffffu, u, off);
            g += __shfl_down_sync(0xffffffffu, g, off);
        }
        if (lane == 0) {
            dst[rowbase + r] = ggml_cuda_op_glu_single(glu_op, g, u, glu_limit);
        }
    }
}

// ============================================================================
// Host dispatch helpers
// ============================================================================

static bool dense_direct_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_CUDA_DENSE_DIRECT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return enabled;
}

enum mxfp8_variant {
    MX_VARIANT_LEGACY = 0,
    MX_VARIANT_WARP_LUT = 1,
    MX_VARIANT_WARP_BIT = 2,
    MX_VARIANT_WARP2_LUT = 3,
    MX_VARIANT_WARP2_BIT = 4,
    MX_VARIANT_AUTO = 5,
    MX_VARIANT_WARP_ILP = 6,
    MX_VARIANT_WARP_R2F = 7,
    MX_VARIANT_SPLIT8F = 8,
    MX_VARIANT_TILE2F = 9,
    MX_VARIANT_AUTO2 = 10,
    MX_VARIANT_STAGED = 11,
    MX_VARIANT_TILE4_512 = 12,
    MX_VARIANT_TILE2_HW = 13,
    MX_VARIANT_TILE2_HW512 = 14,
    MX_VARIANT_SPLIT8_HW = 15,
    MX_VARIANT_AUTO_HW = 16,
    MX_VARIANT_WARP_R2_HW = 17,
    MX_VARIANT_AUTO_HW2 = 18,
};

static int mxfp8_variant_mode() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_MXFP8_VARIANT");
        if (e == nullptr || e[0] == '\0') {
            return (int) MX_VARIANT_AUTO_HW;
        }
        if (std::strcmp(e, "legacy") == 0) return (int) MX_VARIANT_LEGACY;
        if (std::strcmp(e, "warp") == 0) return (int) MX_VARIANT_WARP_LUT;
        if (std::strcmp(e, "warp_bit") == 0) return (int) MX_VARIANT_WARP_BIT;
        if (std::strcmp(e, "warp_r2") == 0) return (int) MX_VARIANT_WARP2_LUT;
        if (std::strcmp(e, "warp_r2_bit") == 0) return (int) MX_VARIANT_WARP2_BIT;
        if (std::strcmp(e, "warp_ilp") == 0) return (int) MX_VARIANT_WARP_ILP;
        if (std::strcmp(e, "warp_r2f") == 0) return (int) MX_VARIANT_WARP_R2F;
        if (std::strcmp(e, "split8f") == 0) return (int) MX_VARIANT_SPLIT8F;
        if (std::strcmp(e, "tile2f") == 0) return (int) MX_VARIANT_TILE2F;
        if (std::strcmp(e, "staged") == 0) return (int) MX_VARIANT_STAGED;
        if (std::strcmp(e, "tile4") == 0) return (int) MX_VARIANT_TILE4_512;
        if (std::strcmp(e, "tile2hw") == 0) return (int) MX_VARIANT_TILE2_HW;
        if (std::strcmp(e, "tile2hw512") == 0) return (int) MX_VARIANT_TILE2_HW512;
        if (std::strcmp(e, "split8hw") == 0) return (int) MX_VARIANT_SPLIT8_HW;
        if (std::strcmp(e, "autohw") == 0) return (int) MX_VARIANT_AUTO_HW;
        if (std::strcmp(e, "r2hw") == 0) return (int) MX_VARIANT_WARP_R2_HW;
        if (std::strcmp(e, "autohw2") == 0) return (int) MX_VARIANT_AUTO_HW2;
        if (std::strcmp(e, "auto2") == 0) return (int) MX_VARIANT_AUTO2;
        if (std::strcmp(e, "auto") == 0) return (int) MX_VARIANT_AUTO2;
        return (int) MX_VARIANT_AUTO;
    }();
    return v;
}

static __global__ void __launch_bounds__(256) dequant_mxint8_f16_vec_kernel(const uint8_t * __restrict__ src, __half * __restrict__ dst, int64_t n) {
    const int lane = threadIdx.x & 31;
    const int half_blk = lane >> 4;
    const int l16 = lane & 15;
    const int64_t warp_id = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t bid = warp_id * 2 + half_blk;
    if ((bid + 1) * 32 > n) {
        return;
    }
    const uint8_t * blk = src + bid * 33;
    const float scale = mxint8_scale_f32(blk[32]);
    const float f0 = mxint8_code_f32(blk[2 * l16]) * scale;
    const float f1 = mxint8_code_f32(blk[2 * l16 + 1]) * scale;
    // Keep the fast-path shadow values aligned with the exact BF16 fallback:
    // round the dequantized values to BF16 before widening/storing as FP16.
    const float b0 = __uint_as_float((uint32_t) c12_f32_to_bf16_bits(f0) << 16);
    const float b1 = __uint_as_float((uint32_t) c12_f32_to_bf16_bits(f1) << 16);
    reinterpret_cast<__half2 *>(dst + bid * 32)[l16] = __floats2half2_rn(b0, b1);
}

static __global__ void __launch_bounds__(256) dequant_mxfp8_f16_vec_kernel(const uint8_t * __restrict__ src, __half * __restrict__ dst, int64_t n) {
    const int lane = threadIdx.x & 31;
    const int half_blk = lane >> 4;
    const int l16 = lane & 15;
    const int64_t warp_id = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t bid = warp_id * 2 + half_blk;
    if ((bid + 1) * 32 > n) {
        return;
    }
    const uint8_t * blk = src + bid * 33;
    const float2 fv = mxfp8_hw_decode2(blk[2 * l16], blk[2 * l16 + 1]);
    const float scale = mxfp8_e8m0_scale(blk[32]);
    reinterpret_cast<__half2 *>(dst + bid * 32)[l16] = __floats2half2_rn(fv.x * scale, fv.y * scale);
}

// Q8R uses standard Q8_0 blocks whose rows are stored in the forward
// RQ4-H32 rotated basis.  The FP16-shadow fast path stores the inverse-rotated
// weights in the original basis, so it can reuse the cheap unrotated
// F32/BF16 -> FP16 activation conversion instead of rotating every activation
// once per MUL_MAT node.  Inverse of w_rot = H32 @ diag(signs) @ w is
// w = diag(signs) @ H32 @ w_rot.
static __global__ void __launch_bounds__(256) dequant_q8_0_f16_vec_kernel(
        const uint8_t * __restrict__ src, __half * __restrict__ dst, int64_t n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + warp;
    if (b >= (n >> 5)) {
        return;
    }
    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(src) + b;
    float val = (float) blk->qs[lane] * (float) blk->d;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFF, val, step, 32);
        val = (lane & step) ? (other - val) : (other + val);
    }
    static constexpr float inv_sqrt32 = 0.1767766952966369f;
    val *= ggml_cuda_rq4_signs_dev[lane] * inv_sqrt32;
    dst[(b << 5) + lane] = __float2half_rn(val);
}

void ggml_cuda_dequantize_mxfp8_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, void * dst_f16, cudaStream_t stream_override) {
    const int64_t n = ggml_nelements(src0);
    const int64_t nblocks = n >> 5;
    const int64_t warps = (nblocks + 1) / 2;
    const int blocks = (int) ((warps + 7) / 8);
    const cudaStream_t stream = stream_override != nullptr ? stream_override : ctx.stream();
    dequant_mxfp8_f16_vec_kernel<<<blocks, 256, 0, stream>>>((const uint8_t *) src0->data, (__half *) dst_f16, n);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_dequantize_dense_compressed_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, void * dst_f16, cudaStream_t stream_override) {
    if (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_RQ8) {
        const int64_t n = ggml_nelements(src0);
        GGML_ASSERT(n % 32 == 0);
        ggml_cuda_rq4_init_signs();
        const int64_t nblocks = n >> 5;
        const int blocks = (int) ((nblocks + 7) / 8);
        const cudaStream_t stream = stream_override != nullptr ? stream_override : ctx.stream();
        dequant_q8_0_f16_vec_kernel<<<blocks, 256, 0, stream>>>((const uint8_t *) src0->data, (__half *) dst_f16, n);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (src0->type == GGML_TYPE_MXINT8) {
        const int64_t n = ggml_nelements(src0);
        const int64_t nblocks = n >> 5;
        const int64_t warps = (nblocks + 1) / 2;
        const int blocks = (int) ((warps + 7) / 8);
        const cudaStream_t stream = stream_override != nullptr ? stream_override : ctx.stream();
        dequant_mxint8_f16_vec_kernel<<<blocks, 256, 0, stream>>>((const uint8_t *) src0->data, (__half *) dst_f16, n);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_dequantize_mxfp8_f16(ctx, src0, dst_f16, stream_override);
}

static __global__ void __launch_bounds__(256) convert_f32_to_f16_bf16rounded_kernel(const float * __restrict__ src, __half * __restrict__ dst, int64_t n) {
    const int64_t base = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= n) {
        return;
    }
    if (base + 3 < n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const nv_bfloat16 b = __float2bfloat16(src[base + j]);
            dst[base + j] = __float2half_rn(__bfloat162float(b));
        }
    } else {
        for (int64_t i = base; i < n; ++i) {
            const nv_bfloat16 b = __float2bfloat16(src[i]);
            dst[i] = __float2half_rn(__bfloat162float(b));
        }
    }
}

void ggml_cuda_convert_f32_to_f16_bf16rounded(const void * src_f32, void * dst_f16, int64_t n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    const int64_t blocks = (n + 1023) / 1024;
    convert_f32_to_f16_bf16rounded_kernel<<<(unsigned) blocks, 256, 0, stream>>>((const float *) src_f32, (__half *) dst_f16, n);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_dequantize_dense_compressed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, void * dst_bf16) {
    const int64_t n = ggml_nelements(src0);
    const uint8_t * src = (const uint8_t *) src0->data;
    uint16_t * dst = (uint16_t *) dst_bf16;
    const cudaStream_t stream = ctx.stream();
    const int nthreads = 256;
    const dim3 grid((unsigned) ((n + nthreads - 1) / nthreads));
    static const bool mxfp8_vec_dequant = []() {
        const char * e = std::getenv("GGML_CUDA_MXFP8_DEQUANT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    switch (src0->type) {
        case GGML_TYPE_BF16_C12_G256:
            dequant_bf16_c12_kernel<256, 400><<<grid, nthreads, 0, stream>>>(src, dst, n);
            break;
        case GGML_TYPE_BF16_C12_G320:
            dequant_bf16_c12_kernel<320, 496><<<grid, nthreads, 0, stream>>>(src, dst, n);
            break;
        case GGML_TYPE_MXINT8:
            dequant_mxint8_kernel<<<grid, nthreads, 0, stream>>>(src, dst, n);
            break;
        case GGML_TYPE_MXFP8:
            if (mxfp8_vec_dequant && (n & 31) == 0) {
                const int64_t nblocks = n >> 5;
                const int64_t warps = (nblocks + 1) / 2;
                const int blocks = (int) ((warps + 7) / 8);
                dequant_mxfp8_vec_kernel<<<blocks, nthreads, 0, stream>>>(src, dst, n);
            } else {
                dequant_mxfp8_kernel<<<grid, nthreads, 0, stream>>>(src, dst, n);
            }
            break;
        default:
            GGML_ABORT("unsupported dense compressed type");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mul_mat_mxfp8_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * residual, ggml_tensor * add_dst) {
    static const int fusion_mode = []() {
        const char * e = std::getenv("GGML_CUDA_MXFP8_FUSION");
        return e == nullptr ? 1 : std::atoi(e);
    }();
    if (fusion_mode == 0 || !dense_direct_enabled() || mm == nullptr || residual == nullptr || add_dst == nullptr) {
        return false;
    }
    if (mm->op != GGML_OP_MUL_MAT || add_dst->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (w == nullptr || x == nullptr || w->type != GGML_TYPE_MXFP8) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) || x->ne[1] * x->ne[2] * x->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    if ((K & 31) != 0 || (N & 1) != 0 || N <= 0) {
        return false;
    }
    if (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
        residual->ne[0] != N || residual->ne[1] != 1 || residual->ne[2] != 1 || residual->ne[3] != 1) {
        return false;
    }
    if (add_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_dst) ||
        add_dst->ne[0] != N || add_dst->ne[1] != 1 || add_dst->ne[2] != 1 || add_dst->ne[3] != 1) {
        return false;
    }
    const size_t row_stride = (size_t) (K >> 5) * 33;
    if ((size_t) w->nb[1] != row_stride) {
        return false;
    }
    const bool bf16 = x->type == GGML_TYPE_BF16;
    const dim3 grid((unsigned) (N / 2));
    const cudaStream_t stream = ctx.stream();
    static const bool use512 = []() {
        const char * e = std::getenv("GGML_CUDA_MXFP8_ADD512");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool use_split8 = []() {
        const char * e = std::getenv("GGML_CUDA_MXFP8_ADDSPLIT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (use_split8) {
        const dim3 sgrid((unsigned) N);
        if (bf16) {
            mxfp8_split8_hw_kernel<true, true><<<sgrid, 256, 0, stream>>>(
                (const uint8_t *) w->data, x->data, (const float *) residual->data, (float *) add_dst->data,
                K, N, row_stride);
        } else {
            mxfp8_split8_hw_kernel<false, true><<<sgrid, 256, 0, stream>>>(
                (const uint8_t *) w->data, x->data, (const float *) residual->data, (float *) add_dst->data,
                K, N, row_stride);
        }
    } else if (use512) {
        if (bf16) {
            mxfp8_tile2_512_hw_kernel<true, true><<<grid, 512, 0, stream>>>(
                (const uint8_t *) w->data, x->data, (const float *) residual->data, (float *) add_dst->data,
                K, N, row_stride);
        } else {
            mxfp8_tile2_512_hw_kernel<false, true><<<grid, 512, 0, stream>>>(
                (const uint8_t *) w->data, x->data, (const float *) residual->data, (float *) add_dst->data,
                K, N, row_stride);
        }
    } else if (bf16) {
        mxfp8_tile2_hw_add_kernel<true><<<grid, 256, 0, stream>>>(
            (const uint8_t *) w->data, x->data, (const float *) residual->data, (float *) add_dst->data,
            K, N, row_stride);
    } else {
        mxfp8_tile2_hw_add_kernel<false><<<grid, 256, 0, stream>>>(
            (const uint8_t *) w->data, x->data, (const float *) residual->data, (float *) add_dst->data,
            K, N, row_stride);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mul_mat_mxfp8_gate_up_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    static const int fusion_mode = []() {
        const char * e = std::getenv("GGML_CUDA_MXFP8_FUSION");
        return e == nullptr ? 3 : std::atoi(e);
    }();
    if (fusion_mode == 0) {
        return false;
    }
    if (!dense_direct_enabled() || up == nullptr || gate == nullptr || glu == nullptr) {
        return false;
    }
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * x  = up->src[1];
    if (wu == nullptr || wg == nullptr || x == nullptr || gate->src[1] != x) {
        return false;
    }
    if (wu->type != GGML_TYPE_MXFP8 || wg->type != GGML_TYPE_MXFP8) {
        return false;
    }
    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(gate, 0) != nullptr) {
        return false;
    }
    if (wu->ne[0] != wg->ne[0] || wu->ne[1] != wg->ne[1] || wu->ne[2] != 1 || wu->ne[3] != 1 ||
        wg->ne[2] != 1 || wg->ne[3] != 1) {
        return false;
    }
    const int64_t K = wu->ne[0];
    const int64_t N = wu->ne[1];
    if ((K & 31) != 0 || (N & 1) != 0 || N <= 0) {
        return false;
    }
    if (!ggml_is_contiguous(wu) || !ggml_is_contiguous(wg) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(glu) || x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) {
        return false;
    }
    if (x->ne[1] * x->ne[2] * x->ne[3] != 1 || glu->type != GGML_TYPE_F32 ||
        glu->ne[0] != N || glu->ne[1] != 1 || glu->ne[2] != 1 || glu->ne[3] != 1) {
        return false;
    }
    const size_t row_stride = (size_t) (K >> 5) * 33;
    if ((size_t) wu->nb[1] != row_stride || (size_t) wg->nb[1] != row_stride) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU &&
        glu_op != GGML_GLU_OP_SWIGLU_OAI && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    const float glu_limit = ggml_get_op_params_f32(glu, 3);
    const bool bf16 = x->type == GGML_TYPE_BF16;
    const cudaStream_t stream = ctx.stream();
    if (fusion_mode == 3 && (N % 2) == 0) {
        const dim3 grid((unsigned) (N / 2));
        if (bf16) {
            mxfp8_gate_up_glu_hw_kernel<true><<<grid, 256, 0, stream>>>(
                (const uint8_t *) wu->data, (const uint8_t *) wg->data, x->data, (float *) glu->data,
                K, N, row_stride, glu_op, glu_limit);
        } else {
            mxfp8_gate_up_glu_hw_kernel<false><<<grid, 256, 0, stream>>>(
                (const uint8_t *) wu->data, (const uint8_t *) wg->data, x->data, (float *) glu->data,
                K, N, row_stride, glu_op, glu_limit);
        }
    } else if (fusion_mode == 2 && (N % 4) == 0) {
        const dim3 grid((unsigned) (N / 4));
        if (bf16) {
            mxfp8_gate_up_glu4_512_kernel<true><<<grid, 512, 0, stream>>>(
                (const uint8_t *) wu->data, (const uint8_t *) wg->data, x->data, (float *) glu->data,
                K, N, row_stride, glu_op, glu_limit);
        } else {
            mxfp8_gate_up_glu4_512_kernel<false><<<grid, 512, 0, stream>>>(
                (const uint8_t *) wu->data, (const uint8_t *) wg->data, x->data, (float *) glu->data,
                K, N, row_stride, glu_op, glu_limit);
        }
    } else if (fusion_mode == 2 && (N % 2) != 0) {
        return false;
    } else {
        const dim3 grid((unsigned) (N / 2));
        if (bf16) {
            mxfp8_gate_up_glu_kernel<true><<<grid, 256, 0, stream>>>(
                (const uint8_t *) wu->data, (const uint8_t *) wg->data, x->data, (float *) glu->data,
                K, N, row_stride, glu_op, glu_limit);
        } else {
            mxfp8_gate_up_glu_kernel<false><<<grid, 256, 0, stream>>>(
                (const uint8_t *) wu->data, (const uint8_t *) wg->data, x->data, (float *) glu->data,
                K, N, row_stride, glu_op, glu_limit);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mul_mat_vec_dense_compressed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!dense_direct_enabled()) {
        return false;
    }
    if (src1->ne[1] * src1->ne[2] * src1->ne[3] != 1 || dst->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t n_rows = src0->ne[1];
    const int64_t bs = ggml_blck_size(src0->type);
    const int64_t ts = ggml_type_size(src0->type);
    if (K % bs != 0 || (size_t) src0->nb[1] != (size_t) (K / bs) * ts) {
        return false;
    }
    const uint8_t * src = (const uint8_t *) src0->data;
    const bool bf16 = src1->type == GGML_TYPE_BF16;
    const int64_t row_stride = (K / bs) * ts;
    float * dst_f = (float *) dst->data;
    const cudaStream_t stream = ctx.stream();

    if (src0->type == GGML_TYPE_MXINT8) {
        if (n_rows <= 512 || (n_rows & 1)) {
            const dim3 grid((unsigned) n_rows);
            if (bf16) mxint8_split8_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxint8_split8_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
        } else {
            const dim3 grid((unsigned) (n_rows / 2));
            if (bf16) mxint8_tile2_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxint8_tile2_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (src0->type == GGML_TYPE_MXFP8) {
        const int mode = mxfp8_variant_mode();
        if (mode == (int) MX_VARIANT_LEGACY) {
            const dim3 grid((unsigned) n_rows);
            if (bf16) legacy_mxfp8_direct_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      legacy_mxfp8_direct_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_WARP_R2_HW ||
            ((mode == (int) MX_VARIANT_AUTO_HW2 && n_rows >= 3584) && (n_rows % 16) == 0)) {
            if ((n_rows % 16) != 0) {
                // handled by tile2/fallback below
            } else {
                const dim3 grid((unsigned) (n_rows / 16));
                if (bf16) mxfp8_warp_r2_hw_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
                else      mxfp8_warp_r2_hw_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
        }
        if (mode == (int) MX_VARIANT_SPLIT8_HW ||
            ((mode == (int) MX_VARIANT_AUTO_HW || mode == (int) MX_VARIANT_AUTO_HW2) && n_rows <= 512)) {
            const dim3 grid((unsigned) n_rows);
            if (bf16) mxfp8_split8_hw_kernel<true, false><<<grid, 256, 0, stream>>>(src, src1->data, nullptr, dst_f, K, n_rows, row_stride);
            else      mxfp8_split8_hw_kernel<false, false><<<grid, 256, 0, stream>>>(src, src1->data, nullptr, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if ((mode == (int) MX_VARIANT_TILE2_HW ||
             mode == (int) MX_VARIANT_AUTO_HW ||
             mode == (int) MX_VARIANT_AUTO_HW2) && (n_rows % 2) == 0) {
            const dim3 grid((unsigned) (n_rows / 2));
            if (bf16) mxfp8_tile2_hw_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_tile2_hw_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_TILE2_HW512 && (n_rows % 2) == 0) {
            const dim3 grid((unsigned) (n_rows / 2));
            if (bf16) mxfp8_tile2_512_hw_kernel<true, false><<<grid, 512, 0, stream>>>(src, src1->data, nullptr, dst_f, K, n_rows, row_stride);
            else      mxfp8_tile2_512_hw_kernel<false, false><<<grid, 512, 0, stream>>>(src, src1->data, nullptr, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_TILE2_HW && (n_rows % 2) == 0) {
            const dim3 grid((unsigned) (n_rows / 2));
            if (bf16) mxfp8_tile2_hw_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_tile2_hw_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_TILE4_512 && (n_rows % 4) == 0) {
            const dim3 grid((unsigned) (n_rows / 4));
            if (bf16) mxfp8_tile4_512_kernel<true><<<grid, 512, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_tile4_512_kernel<false><<<grid, 512, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_STAGED && (K % 256) == 0) {
            const dim3 grid((unsigned) ((n_rows + 7) / 8));
            if (bf16) mxfp8_warp_staged_kernel<true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_warp_staged_kernel<false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_SPLIT8F ||
            (mode == (int) MX_VARIANT_AUTO2 && n_rows <= 512)) {
            const dim3 grid((unsigned) n_rows);
            if (bf16) mxfp8_split8_full_kernel<true, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_split8_full_kernel<false, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        const bool r2_ok = (n_rows % 16) == 0;
        if ((mode == (int) MX_VARIANT_WARP_R2F ||
             (mode == (int) MX_VARIANT_AUTO2 && n_rows >= 3584 && r2_ok)) && r2_ok) {
            const dim3 grid((unsigned) (n_rows / 16));
            if (bf16) mxfp8_warp_r2_full_kernel<true, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_warp_r2_full_kernel<false, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if ((mode == (int) MX_VARIANT_TILE2F ||
             (mode == (int) MX_VARIANT_AUTO2 && n_rows == 1024)) && (n_rows % 2) == 0) {
            const dim3 grid((unsigned) (n_rows / 2));
            if (bf16) mxfp8_tile2_full_kernel<true, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_tile2_full_kernel<false, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (mode == (int) MX_VARIANT_WARP_ILP ||
            mode == (int) MX_VARIANT_STAGED ||
            mode == (int) MX_VARIANT_TILE4_512 ||
            mode == (int) MX_VARIANT_TILE2_HW ||
            mode == (int) MX_VARIANT_TILE2_HW512 ||
            mode == (int) MX_VARIANT_SPLIT8_HW ||
            mode == (int) MX_VARIANT_AUTO_HW ||
            mode == (int) MX_VARIANT_WARP_R2_HW ||
            mode == (int) MX_VARIANT_AUTO_HW2 ||
            mode == (int) MX_VARIANT_AUTO2) {
            const dim3 grid((unsigned) ((n_rows + 7) / 8));
            if (bf16) mxfp8_warp_ilp4_kernel<true, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      mxfp8_warp_ilp4_kernel<false, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        bool use_r2 = false;
        bool use_lut = true;
        switch (mode) {
            case MX_VARIANT_WARP_LUT: use_r2 = false; use_lut = true; break;
            case MX_VARIANT_WARP_BIT: use_r2 = false; use_lut = false; break;
            case MX_VARIANT_WARP2_LUT: use_r2 = true; use_lut = true; break;
            case MX_VARIANT_WARP2_BIT: use_r2 = true; use_lut = false; break;
            case MX_VARIANT_AUTO:
                use_r2 = n_rows >= 2048;
                use_lut = true;
                break;
            default: use_r2 = false; use_lut = true; break;
        }
        // Keep enough blocks in flight for small N / small K matrices.
        if (use_r2 && ((n_rows + 15) / 16) < 64) {
            use_r2 = false;
        }
        if (use_r2) {
            const dim3 grid((unsigned) ((n_rows + 15) / 16));
            if (bf16) {
                if (use_lut) mxfp8_warp_kernel<true, 2, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
                else        mxfp8_warp_kernel<true, 2, false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            } else {
                if (use_lut) mxfp8_warp_kernel<false, 2, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
                else        mxfp8_warp_kernel<false, 2, false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            }
        } else {
            const dim3 grid((unsigned) ((n_rows + 7) / 8));
            if (bf16) {
                if (use_lut) mxfp8_warp_kernel<true, 1, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
                else        mxfp8_warp_kernel<true, 1, false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            } else {
                if (use_lut) mxfp8_warp_kernel<false, 1, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
                else        mxfp8_warp_kernel<false, 1, false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Lossless coded BF16: legacy direct kernel for decode; prefill uses dequant fallback.
    const dim3 grid((unsigned) n_rows);
    switch (src0->type) {
        case GGML_TYPE_BF16_C12_G256:
            if (bf16) legacy_c12_direct_kernel<256, 400, true><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      legacy_c12_direct_kernel<256, 400, false><<<grid, 256, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            break;
        case GGML_TYPE_BF16_C12_G320:
            if (bf16) legacy_c12_direct_kernel<320, 496, true><<<grid, 320, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            else      legacy_c12_direct_kernel<320, 496, false><<<grid, 320, 0, stream>>>(src, src1->data, dst_f, K, n_rows, row_stride);
            break;
        default:
            return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

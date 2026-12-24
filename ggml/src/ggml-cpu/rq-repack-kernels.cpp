// CPU repacked-weight kernels for the RQ family (GEMV / GEMM).
//
// Weight layout: tile-major, 8 output rows per tile, k/blockK blocks per tile.
// Activation layout: row-major; act32 (88 B / 32 values, two int8 components)
// for RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ6, and block_q8_0 (34 B / 32 values) for RQ8.

#include "rq-repack.h"
#include "ggml-impl.h"
#include "quants.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs,
                                       const void * vx, size_t bx,
                                       const void * vy, size_t by, int nrc);

namespace rq_repack {
struct block_rq6_act {
    block_q8_K hi;
};
static_assert(sizeof(block_rq6_act) == sizeof(block_q8_K), "RQ6 activation size");
namespace {

enum class rq_kind {
    RQ234,   // RQ2/RQ3/RQ4: block_rq234x8, per-32 sc/mn
    RQ3P16,  // RQ3P16:      block_rq3p16x8, per-16 sc/mn
    RQFP4,   // RQFP4:       block_rqfp4x8, per-32 d/dmin
    RQ6,     // RQ6:         block_rq6x8, expanded Q6_K levels + act32
    RQ8,     // RQ8:         block_rq8x8, Q8_0 activation
};

static inline float rq_half_to_float(uint16_t h) {
    return GGML_FP16_TO_FP32(h);
}

static inline int rq_block_k(rq_kind k) {
    switch (k) {
        case rq_kind::RQ234:  return 256;
        case rq_kind::RQ3P16: return 256;
        case rq_kind::RQFP4:  return 64;
        case rq_kind::RQ6:    return 256;
        case rq_kind::RQ8:    return 32;
    }
    return 0;
}

static inline void rq_nib4(const uint8_t b[2], uint8_t L[4]) {
    L[0] = (uint8_t) (b[0] & 0x0F);
    L[1] = (uint8_t) ((b[0] >> 4) & 0x0F);
    L[2] = (uint8_t) (b[1] & 0x0F);
    L[3] = (uint8_t) ((b[1] >> 4) & 0x0F);
}

// ---------------------------------------------------------------------------
// Scalar fallback (non-AVX2 builds).
// ---------------------------------------------------------------------------

template <rq_kind K, int M>
static void rq_kernel_scalar(int n, float * s, size_t bs, const void * vx,
                             const void * vy, int nc, size_t row_stride) {
    const int block_k = rq_block_k(K);
    const int nb      = n / block_k;

    for (int x = 0; x < nc / 8; ++x) {
        float acc[M][8];
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < 8; ++r) acc[m][r] = 0.0f;
        }

        if constexpr (K == rq_kind::RQ234) {
            const block_rq234x8 * btab = (const block_rq234x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rq234x8 & b = btab[l];
                float d[8], dm[8];
                for (int r = 0; r < 8; ++r) {
                    d[r]  = rq_half_to_float(b.d[r]);
                    dm[r] = rq_half_to_float(b.dmin[r]);
                }
                for (int g = 0; g < 8; ++g) {
                    for (int m = 0; m < M; ++m) {
                        const act32 * a = (const act32 *) ((const uint8_t *) vy + (size_t) m * row_stride) + l * 8 + g;
                        const float dhi = a->d_hi;
                        const float dlo = a->d_lo;
                        const float B   = dhi * (float) (a->sum_hi[0] + a->sum_hi[1])
                                        + dlo * (float) (a->sum_lo[0] + a->sum_lo[1]);
                        for (int r = 0; r < 8; ++r) {
                            int dot_hi = 0, dot_lo = 0;
                            for (int c = 0; c < 8; ++c) {
                                uint8_t L[4];
                                rq_nib4(b.qnib[g * 8 + c][r], L);
                                const int8_t * qh = a->q_hi + 4 * c;
                                const int8_t * ql = a->q_lo + 4 * c;
                                for (int i = 0; i < 4; ++i) {
                                    dot_hi += (int) L[i] * (int) qh[i];
                                    dot_lo += (int) L[i] * (int) ql[i];
                                }
                            }
                            const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                            acc[m][r] += (d[r] * (float) b.sc[g][r]) * A - (dm[r] * (float) b.mn[g][r]) * B;
                        }
                    }
                }
            }
        } else if constexpr (K == rq_kind::RQ3P16) {
            const block_rq3p16x8 * btab = (const block_rq3p16x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rq3p16x8 & b = btab[l];
                float d[8], dm[8];
                for (int r = 0; r < 8; ++r) {
                    d[r]  = rq_half_to_float(b.d[r]);
                    dm[r] = rq_half_to_float(b.dmin[r]);
                }
                for (int g = 0; g < 16; ++g) {
                    const int half = g & 1;
                    for (int m = 0; m < M; ++m) {
                        const act32 * a = (const act32 *) ((const uint8_t *) vy + (size_t) m * row_stride) + l * 8 + (g >> 1);
                        const float dhi = a->d_hi;
                        const float dlo = a->d_lo;
                        const float B   = dhi * (float) a->sum_hi[half] + dlo * (float) a->sum_lo[half];
                        for (int r = 0; r < 8; ++r) {
                            int dot_hi = 0, dot_lo = 0;
                            for (int c = 0; c < 4; ++c) {
                                uint8_t L[4];
                                rq_nib4(b.qnib[g * 4 + c][r], L);
                                const int8_t * qh = a->q_hi + half * 16 + 4 * c;
                                const int8_t * ql = a->q_lo + half * 16 + 4 * c;
                                for (int i = 0; i < 4; ++i) {
                                    dot_hi += (int) L[i] * (int) qh[i];
                                    dot_lo += (int) L[i] * (int) ql[i];
                                }
                            }
                            const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                            acc[m][r] += (d[r] * (float) b.sc[g][r]) * A - (dm[r] * (float) b.mn[g][r]) * B;
                        }
                    }
                }
            }
        } else if constexpr (K == rq_kind::RQFP4) {
            const block_rqfp4x8 * btab = (const block_rqfp4x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rqfp4x8 & b = btab[l];
                for (int h = 0; h < 2; ++h) {
                    float d[8], dm[8];
                    for (int r = 0; r < 8; ++r) {
                        d[r]  = rq_half_to_float(b.d[h][r]);
                        dm[r] = rq_half_to_float(b.dmin[h][r]);
                    }
                    for (int m = 0; m < M; ++m) {
                        const act32 * a = (const act32 *) ((const uint8_t *) vy + (size_t) m * row_stride) + l * 2 + h;
                        const float dhi = a->d_hi;
                        const float dlo = a->d_lo;
                        const float B   = dhi * (float) (a->sum_hi[0] + a->sum_hi[1])
                                        + dlo * (float) (a->sum_lo[0] + a->sum_lo[1]);
                        for (int r = 0; r < 8; ++r) {
                            int dot_hi = 0, dot_lo = 0;
                            for (int c = 0; c < 8; ++c) {
                                uint8_t L[4];
                                rq_nib4(b.qnib[h * 8 + c][r], L);
                                const int8_t * qh = a->q_hi + 4 * c;
                                const int8_t * ql = a->q_lo + 4 * c;
                                for (int i = 0; i < 4; ++i) {
                                    dot_hi += (int) L[i] * (int) qh[i];
                                    dot_lo += (int) L[i] * (int) ql[i];
                                }
                            }
                            const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                            acc[m][r] += d[r] * A - dm[r] * B;
                        }
                    }
                }
            }
        } else if constexpr (K == rq_kind::RQ6) {
            // RQ6 uses the compact Q8_K path dispatched via rq6_gemv_q8K / rq6_gemm_q8K.
            (void) s; (void) bs; (void) vy; (void) row_stride;
        } else { // RQ8
            const block_rq8x8 * btab = (const block_rq8x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rq8x8 & b = btab[l];
                float d[8];
                for (int r = 0; r < 8; ++r) d[r] = rq_half_to_float(b.d[r]);
                for (int m = 0; m < M; ++m) {
                    const uint8_t * abase = (const uint8_t *) vy + (size_t) m * row_stride;
                    const rq8_act_block * a = (const rq8_act_block *) abase + l;
                    const float d_act = rq_half_to_float(a->d);
                    for (int r = 0; r < 8; ++r) {
                        int dot = 0;
                        for (int c = 0; c < 8; ++c) {
                            for (int i = 0; i < 4; ++i) {
                                dot += (int) (int8_t) b.q[c][r][i] * (int) a->qs[4 * c + i];
                            }
                        }
                        acc[m][r] += (float) dot * d[r] * d_act;
                    }
                }
            }
        }

        if constexpr (M == 1) {
            for (int r = 0; r < 8; ++r) s[x * 8 + r] = acc[0][r];
        } else {
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < 8; ++r) s[(size_t) m * bs + x * 8 + r] = acc[m][r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 / AVX-VNNI kernels.
// ---------------------------------------------------------------------------
#if defined(__AVX2__)

static inline __m256 rq_f16x8(const uint16_t * p) {
#if defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p));
#else
    alignas(32) float f[8];
    for (int i = 0; i < 8; ++i) f[i] = rq_half_to_float(p[i]);
    return _mm256_load_ps(f);
#endif
}

static inline __m256 rq_u8_f32x8(const uint8_t * p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) p)));
}

static inline __m256 rq_s8_f32x8(const int8_t * p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) p)));
}

static inline __m256i rq_bcast4(const int8_t * p) {
    int32_t v;
    std::memcpy(&v, p, sizeof(v));
    return _mm256_set1_epi32(v);
}

// Unpack one 4-K nibble chunk (8 rows x 2 bytes) into 8 x 4 levels:
// bytes 4*r .. 4*r+3 = L0,L1,L2,L3 for row r.
static inline __m256i rq_unpack_qnib(const uint8_t * p) {
    // 16 input bytes (8 rows x 2 bytes of nibble pairs) -> 32 output bytes
    // (8 rows x [L0, L1, L2, L3]). Each word becomes [L_even, L_odd].
    const __m256i w  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) p));
    const __m256i lo = _mm256_and_si256(w, _mm256_set1_epi16(0x000F));
    const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(w, _mm256_set1_epi16(0x00F0)), 4);
    return _mm256_or_si256(lo, hi);
}

// u8 levels (<= 15) * s8 activation, accumulated per 4-byte group.
static inline __m256i rq_dpbusd_levels(__m256i acc, __m256i w_u8, __m256i a_s8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, w_u8, a_s8);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, w_u8, a_s8);
#else
    __m256i p16 = _mm256_maddubs_epi16(w_u8, a_s8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
#endif
}

// Full u8 range * s8 activation. maddubs saturates if a pair of products
// exceeds int16, so split the unsigned byte into 0x7F and 0x80 parts.
static inline __m256i rq_dpbusd_bytes(__m256i acc, __m256i w_u8, __m256i a_s8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, w_u8, a_s8);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, w_u8, a_s8);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lo = _mm256_and_si256(w_u8, _mm256_set1_epi8(0x7F));
    const __m256i hi = _mm256_and_si256(w_u8, _mm256_set1_epi8((char) 0x80));
    const __m256i plo = _mm256_maddubs_epi16(lo, a_s8);
    const __m256i phi = _mm256_maddubs_epi16(hi, a_s8);
    const __m256i slo = _mm256_madd_epi16(plo, ones);
    const __m256i shi = _mm256_madd_epi16(phi, ones);
    return _mm256_add_epi32(acc, _mm256_add_epi32(slo, shi));
#endif
}

static inline __m256i rq_dpbusd_signed(__m256i acc, __m256i w_s8, __m256i a_s8) {
    const __m256i ax = _mm256_sign_epi8(w_s8, w_s8);
    const __m256i sy = _mm256_sign_epi8(a_s8, w_s8);
    return rq_dpbusd_bytes(acc, ax, sy);
}

template <rq_kind K, int M>
static void rq_kernel_avx2(int n, float * s, size_t bs, const void * vx,
                           const void * vy, int nc, size_t row_stride) {
    const int block_k = rq_block_k(K);
    const int nb      = n / block_k;

    const uint8_t * yrow[M];
    for (int m = 0; m < M; ++m) {
        yrow[m] = (const uint8_t *) vy + (size_t) m * row_stride;
    }

    for (int x = 0; x < nc / 8; ++x) {
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();

        if constexpr (K == rq_kind::RQ234) {
            const block_rq234x8 * btab = (const block_rq234x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rq234x8 & b = btab[l];
                const __m256 d  = rq_f16x8(b.d);
                const __m256 dm = rq_f16x8(b.dmin);
                for (int g = 0; g < 8; ++g) {
                    __m256i dot_hi[M], dot_lo[M];
                    for (int m = 0; m < M; ++m) {
                        dot_hi[m] = _mm256_setzero_si256();
                        dot_lo[m] = _mm256_setzero_si256();
                    }
                    for (int c = 0; c < 8; ++c) {
                        const __m256i w = rq_unpack_qnib(&b.qnib[g * 8 + c][0][0]);
                        for (int m = 0; m < M; ++m) {
                            const act32 * a = (const act32 *) yrow[m] + l * 8 + g;
                            dot_hi[m] = rq_dpbusd_levels(dot_hi[m], w, rq_bcast4(a->q_hi + 4 * c));
                            dot_lo[m] = rq_dpbusd_levels(dot_lo[m], w, rq_bcast4(a->q_lo + 4 * c));
                        }
                    }
                    const __m256 dsc = _mm256_mul_ps(d, rq_u8_f32x8(b.sc[g]));
                    const __m256 dmn = _mm256_mul_ps(dm, rq_u8_f32x8(b.mn[g]));
                    for (int m = 0; m < M; ++m) {
                        const act32 * a = (const act32 *) yrow[m] + l * 8 + g;
                        const __m256 A = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(a->d_hi), _mm256_cvtepi32_ps(dot_hi[m])),
                            _mm256_mul_ps(_mm256_set1_ps(a->d_lo), _mm256_cvtepi32_ps(dot_lo[m])));
                        const float Bs = a->d_hi * (float) (a->sum_hi[0] + a->sum_hi[1])
                                       + a->d_lo * (float) (a->sum_lo[0] + a->sum_lo[1]);
                        const __m256 B = _mm256_set1_ps(Bs);
                        acc[m] = _mm256_sub_ps(_mm256_add_ps(acc[m], _mm256_mul_ps(dsc, A)),
                                               _mm256_mul_ps(dmn, B));
                    }
                }
            }
        } else if constexpr (K == rq_kind::RQ3P16) {
            const block_rq3p16x8 * btab = (const block_rq3p16x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rq3p16x8 & b = btab[l];
                const __m256 d  = rq_f16x8(b.d);
                const __m256 dm = rq_f16x8(b.dmin);
                for (int g = 0; g < 16; ++g) {
                    const int half = g & 1;
                    __m256i dot_hi[M], dot_lo[M];
                    for (int m = 0; m < M; ++m) {
                        dot_hi[m] = _mm256_setzero_si256();
                        dot_lo[m] = _mm256_setzero_si256();
                    }
                    for (int c = 0; c < 4; ++c) {
                        const __m256i w = rq_unpack_qnib(&b.qnib[g * 4 + c][0][0]);
                        for (int m = 0; m < M; ++m) {
                            const act32 * a = (const act32 *) yrow[m] + l * 8 + (g >> 1);
                            const int off = half * 16 + 4 * c;
                            dot_hi[m] = rq_dpbusd_levels(dot_hi[m], w, rq_bcast4(a->q_hi + off));
                            dot_lo[m] = rq_dpbusd_levels(dot_lo[m], w, rq_bcast4(a->q_lo + off));
                        }
                    }
                    const __m256 dsc = _mm256_mul_ps(d, rq_u8_f32x8(b.sc[g]));
                    const __m256 dmn = _mm256_mul_ps(dm, rq_u8_f32x8(b.mn[g]));
                    for (int m = 0; m < M; ++m) {
                        const act32 * a = (const act32 *) yrow[m] + l * 8 + (g >> 1);
                        const __m256 A = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(a->d_hi), _mm256_cvtepi32_ps(dot_hi[m])),
                            _mm256_mul_ps(_mm256_set1_ps(a->d_lo), _mm256_cvtepi32_ps(dot_lo[m])));
                        const float Bs = a->d_hi * (float) a->sum_hi[half]
                                       + a->d_lo * (float) a->sum_lo[half];
                        const __m256 B = _mm256_set1_ps(Bs);
                        acc[m] = _mm256_sub_ps(_mm256_add_ps(acc[m], _mm256_mul_ps(dsc, A)),
                                               _mm256_mul_ps(dmn, B));
                    }
                }
            }
        } else if constexpr (K == rq_kind::RQFP4) {
            const block_rqfp4x8 * btab = (const block_rqfp4x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rqfp4x8 & b = btab[l];
                for (int h = 0; h < 2; ++h) {
                    const __m256 d  = rq_f16x8(b.d[h]);
                    const __m256 dm = rq_f16x8(b.dmin[h]);
                    __m256i dot_hi[M], dot_lo[M];
                    for (int m = 0; m < M; ++m) {
                        dot_hi[m] = _mm256_setzero_si256();
                        dot_lo[m] = _mm256_setzero_si256();
                    }
                    for (int c = 0; c < 8; ++c) {
                        const __m256i w = rq_unpack_qnib(&b.qnib[h * 8 + c][0][0]);
                        for (int m = 0; m < M; ++m) {
                            const act32 * a = (const act32 *) yrow[m] + l * 2 + h;
                            dot_hi[m] = rq_dpbusd_levels(dot_hi[m], w, rq_bcast4(a->q_hi + 4 * c));
                            dot_lo[m] = rq_dpbusd_levels(dot_lo[m], w, rq_bcast4(a->q_lo + 4 * c));
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        const act32 * a = (const act32 *) yrow[m] + l * 2 + h;
                        const __m256 A = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_set1_ps(a->d_hi), _mm256_cvtepi32_ps(dot_hi[m])),
                            _mm256_mul_ps(_mm256_set1_ps(a->d_lo), _mm256_cvtepi32_ps(dot_lo[m])));
                        const float Bs = a->d_hi * (float) (a->sum_hi[0] + a->sum_hi[1])
                                       + a->d_lo * (float) (a->sum_lo[0] + a->sum_lo[1]);
                        const __m256 B = _mm256_set1_ps(Bs);
                        acc[m] = _mm256_sub_ps(_mm256_add_ps(acc[m], _mm256_mul_ps(d, A)),
                                               _mm256_mul_ps(dm, B));
                    }
                }
            }
        } else if constexpr (K == rq_kind::RQ6) {
            // RQ6 uses the compact Q8_K path dispatched via rq6_gemv_q8K / rq6_gemm_q8K.
            (void) s; (void) bs; (void) vy; (void) row_stride;
        } else { // RQ8
            const block_rq8x8 * btab = (const block_rq8x8 *) vx + (size_t) x * nb;
            for (int l = 0; l < nb; ++l) {
                const block_rq8x8 & b = btab[l];
                const __m256 d = rq_f16x8(b.d);
                if constexpr (M == 1) {
                    const rq8_act_block * a = (const rq8_act_block *) yrow[0] + l;
                    __m256i dot0 = _mm256_setzero_si256();
                    __m256i dot1 = _mm256_setzero_si256();
                    __m256i dot2 = _mm256_setzero_si256();
                    __m256i dot3 = _mm256_setzero_si256();
                    for (int c = 0; c < 8; c += 4) {
                        const __m256i w0 = _mm256_loadu_si256((const __m256i *) &b.q[c + 0][0][0]);
                        const __m256i w1 = _mm256_loadu_si256((const __m256i *) &b.q[c + 1][0][0]);
                        const __m256i w2 = _mm256_loadu_si256((const __m256i *) &b.q[c + 2][0][0]);
                        const __m256i w3 = _mm256_loadu_si256((const __m256i *) &b.q[c + 3][0][0]);
                        dot0 = rq_dpbusd_signed(dot0, w0, rq_bcast4(a->qs + 4 * (c + 0)));
                        dot1 = rq_dpbusd_signed(dot1, w1, rq_bcast4(a->qs + 4 * (c + 1)));
                        dot2 = rq_dpbusd_signed(dot2, w2, rq_bcast4(a->qs + 4 * (c + 2)));
                        dot3 = rq_dpbusd_signed(dot3, w3, rq_bcast4(a->qs + 4 * (c + 3)));
                    }
                    const __m256i dot = _mm256_add_epi32(_mm256_add_epi32(dot0, dot1), _mm256_add_epi32(dot2, dot3));
                    const __m256 dotf = _mm256_cvtepi32_ps(dot);
                    const __m256 ds = _mm256_mul_ps(d, _mm256_set1_ps(rq_half_to_float(a->d)));
                    acc[0] = _mm256_fmadd_ps(dotf, ds, acc[0]);
                } else {
                    __m256i dots[M];
                    for (int m = 0; m < M; ++m) dots[m] = _mm256_setzero_si256();
                    for (int c = 0; c < 8; ++c) {
                        const __m256i w = _mm256_loadu_si256((const __m256i *) &b.q[c][0][0]);
                        const __m256i ax = _mm256_sign_epi8(w, w);
                        for (int m = 0; m < M; ++m) {
                            const rq8_act_block * a = (const rq8_act_block *) yrow[m] + l;
                            const __m256i av = rq_bcast4(a->qs + 4 * c);
                            const __m256i sy = _mm256_sign_epi8(av, w);
                            dots[m] = rq_dpbusd_bytes(dots[m], ax, sy);
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        const rq8_act_block * a = (const rq8_act_block *) yrow[m] + l;
                        const __m256 dotf = _mm256_cvtepi32_ps(dots[m]);
                        const __m256 ds = _mm256_mul_ps(d, _mm256_set1_ps(rq_half_to_float(a->d)));
                        acc[m] = _mm256_fmadd_ps(dotf, ds, acc[m]);
                    }
                }
            }
        }

        if constexpr (M == 1) {
            _mm256_storeu_ps(s + (size_t) x * 8, acc[0]);
        } else {
            for (int m = 0; m < M; ++m) {
                _mm256_storeu_ps(s + (size_t) m * bs + (size_t) x * 8, acc[m]);
            }
        }
    }
}

#endif // __AVX2__

static void rq8_gemv_rowmajor(int n, float * s, size_t bs, const void * vx,
                              const void * vy, int nr, int nc) {
    (void) bs;
    assert(nr == 1);
    assert(n % 32 == 0);
    const size_t row_bytes = (size_t) (n / 32) * sizeof(rq8_act_block);
    for (int x = 0; x < nc; ++x) {
        ggml_vec_dot_q8_0_q8_0(n, s + x, 0,
                               (const uint8_t *) vx + (size_t) x * row_bytes, 0,
                               vy, 0, 1);
    }
}

static void rq8_gemm_rowmajor(int n, float * s, size_t bs, const void * vx,
                              const void * vy, int nr, int nc) {
    assert(nr >= 1);
    assert(n % 32 == 0);
    const int nb = n / 32;
    const size_t row_bytes = (size_t) nb * sizeof(rq8_act_block);
#if defined(__AVX2__)
    for (int y = 0; y < nr; y += 4) {
        const int m_eff = nr - y < 4 ? nr - y : 4;
        const uint8_t * arow[4];
        for (int m = 0; m < 4; ++m) {
            arow[m] = (const uint8_t *) vy + (size_t) (y + (m < m_eff ? m : 0)) * row_bytes;
        }
        for (int x = 0; x < nc; ++x) {
            const rq8_act_block * w = (const rq8_act_block *) ((const uint8_t *) vx + (size_t) x * row_bytes);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            __m256 * acc[4] = { &acc0, &acc1, &acc2, &acc3 };
            for (int l = 0; l < nb; ++l) {
                const __m256i wq = _mm256_loadu_si256((const __m256i *) w[l].qs);
                const __m256i ax = _mm256_sign_epi8(wq, wq);
                const float dw = rq_half_to_float(w[l].d);
                for (int m = 0; m < m_eff; ++m) {
                    const rq8_act_block * a = (const rq8_act_block *) arow[m];
                    const __m256i yq = _mm256_loadu_si256((const __m256i *) a[l].qs);
                    const __m256i sy = _mm256_sign_epi8(yq, wq);
                    const __m256i dot = rq_dpbusd_bytes(_mm256_setzero_si256(), ax, sy);
                    const __m256 ds = _mm256_set1_ps(dw * rq_half_to_float(a[l].d));
                    *acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), ds, *acc[m]);
                }
            }
            for (int m = 0; m < m_eff; ++m) {
                __m128 lo = _mm256_castps256_ps128(*acc[m]);
                __m128 hi = _mm256_extractf128_ps(*acc[m], 1);
                __m128 sum = _mm_add_ps(lo, hi);
                sum = _mm_hadd_ps(sum, sum);
                sum = _mm_hadd_ps(sum, sum);
                s[(size_t) (y + m) * bs + x] = _mm_cvtss_f32(sum);
            }
        }
    }
#else
    for (int y = 0; y < nr; ++y) {
        const uint8_t * arow = (const uint8_t *) vy + (size_t) y * row_bytes;
        for (int x = 0; x < nc; ++x) {
            const uint8_t * wrow = (const uint8_t *) vx + (size_t) x * row_bytes;
            ggml_vec_dot_q8_0_q8_0(n, s + (size_t) y * bs + x, 0, wrow, 0, arow, 0, 1);
        }
    }
#endif
}

template <rq_kind K>
static void rq_gemv_dispatch(int n, float * s, size_t bs, const void * vx,
                             const void * vy, int nr, int nc) {
    assert(nr == 1);
    const size_t row_stride = 0;
#if defined(__AVX2__)
    rq_kernel_avx2<K, 1>(n, s, bs, vx, vy, nc, row_stride);
#else
    rq_kernel_scalar<K, 1>(n, s, bs, vx, vy, nc, row_stride);
#endif
}

template <rq_kind K>
static void rq_gemm_dispatch(int n, float * s, size_t bs, const void * vx,
                             const void * vy, int nr, int nc) {
    assert(nr >= 1);
    const size_t row_stride = K == rq_kind::RQ8
        ? rq8_act_row_size(n)
        : (size_t) (n / 32) * sizeof(act32);
    int y = 0;
    for (; y + 4 <= nr; y += 4) {
        const uint8_t * yptr = (const uint8_t *) vy + (size_t) y * row_stride;
        float * sptr = s + (size_t) y * bs;
#if defined(__AVX2__)
        rq_kernel_avx2<K, 4>(n, sptr, bs, vx, yptr, nc, row_stride);
#else
        rq_kernel_scalar<K, 4>(n, sptr, bs, vx, yptr, nc, row_stride);
#endif
    }
    const int rem = nr - y;
    if (rem > 0) {
        const uint8_t * yptr = (const uint8_t *) vy + (size_t) y * row_stride;
        float * sptr = s + (size_t) y * bs;
        if (rem == 3) {
#if defined(__AVX2__)
            rq_kernel_avx2<K, 3>(n, sptr, bs, vx, yptr, nc, row_stride);
#else
            rq_kernel_scalar<K, 3>(n, sptr, bs, vx, yptr, nc, row_stride);
#endif
        } else if (rem == 2) {
#if defined(__AVX2__)
            rq_kernel_avx2<K, 2>(n, sptr, bs, vx, yptr, nc, row_stride);
#else
            rq_kernel_scalar<K, 2>(n, sptr, bs, vx, yptr, nc, row_stride);
#endif
        } else {
#if defined(__AVX2__)
            rq_kernel_avx2<K, 1>(n, sptr, bs, vx, yptr, nc, row_stride);
#else
            rq_kernel_scalar<K, 1>(n, sptr, bs, vx, yptr, nc, row_stride);
#endif
        }
    }
}

#if defined(__AVX2__)
static inline __m128i rq6_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10,11, 11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12,13, 13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14,15, 15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i *) k_shuffle + i);
}

static inline float rq6_hsum_float8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m256i rq6_unpack_chunk(const block_q6_K & x, int j, int chunk) {
    const uint8_t * q4p = x.ql + j * 64;
    const uint8_t * qhp = x.qh + j * 32;
    const __m256i q4bits1 = _mm256_loadu_si256((const __m256i *) q4p);
    const __m256i q4bits2 = _mm256_loadu_si256((const __m256i *) (q4p + 32));
    const __m256i q4bitsH = _mm256_loadu_si256((const __m256i *) qhp);
    switch (chunk) {
        case 0: return _mm256_or_si256(_mm256_and_si256(q4bits1, _mm256_set1_epi8(15)),
                    _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(3)), 4));
        case 1: return _mm256_or_si256(_mm256_and_si256(q4bits2, _mm256_set1_epi8(15)),
                    _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2));
        case 2: return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), _mm256_set1_epi8(15)),
                    _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48)));
        default: return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), _mm256_set1_epi8(15)),
                    _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2));
    }
}

static __attribute__((noinline, optimize("no-unroll-loops,no-peel-loops"))) void rq6_tile_row_dot_m1_full_avx2(
        const block_rq6x8 * tx, int nb, int r, const block_rq6_act * y, __m256 & acc) {
    for (int l = 0; l < nb; ++l) {
        const block_q6_K & x = *(const block_q6_K *) tx[l].b[r];
        const __m128i scales = _mm_loadu_si128((const __m128i *) x.scales);
        __m256i sumi = _mm256_setzero_si256();
#pragma GCC unroll 1
        for (int j = 0; j < QK_K / 128; ++j) {
            for (int c = 0; c < 4; ++c) {
                const int off = (4 * j + c) * 32;
                const __m256i w = rq6_unpack_chunk(x, j, c);
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, rq6_scale_shuffle(4 * j + c)));
                const __m256i qh = _mm256_loadu_si256((const __m256i *) (y[l].hi.qs + off));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(sc, _mm256_maddubs_epi16(w, qh)));
            }
        }
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i bias = _mm256_slli_epi32(_mm256_madd_epi16(
                _mm256_loadu_si256((const __m256i *) y[l].hi.bsums), scales_16), 5);
        const float xd = rq_half_to_float(x.d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(y[l].hi.d * xd),
                              _mm256_cvtepi32_ps(_mm256_sub_epi32(sumi, bias)), acc);
    }
}

static __attribute__((noinline, optimize("no-unroll-loops,no-peel-loops"))) void rq6_tile_row_dot_m4_full_avx2(
        const block_rq6x8 * tx, int nb, int r,
        const block_rq6_act * y0, const block_rq6_act * y1,
        const block_rq6_act * y2, const block_rq6_act * y3, float out[4]) {
    volatile float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m64 = _mm256_set1_epi8(-64);
#define RQ6_APPLY4(W, SC, OFF) do { \
        __m256i q; \
        q = _mm256_loadu_si256((const __m256i *) (y0[l].hi.qs + (OFF))); \
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16((SC), _mm256_maddubs_epi16((W), q))); \
        q = _mm256_loadu_si256((const __m256i *) (y1[l].hi.qs + (OFF))); \
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16((SC), _mm256_maddubs_epi16((W), q))); \
        q = _mm256_loadu_si256((const __m256i *) (y2[l].hi.qs + (OFF))); \
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16((SC), _mm256_maddubs_epi16((W), q))); \
        q = _mm256_loadu_si256((const __m256i *) (y3[l].hi.qs + (OFF))); \
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16((SC), _mm256_maddubs_epi16((W), q))); \
    } while (0)
    for (int l = 0; l < nb; ++l) {
        const block_q6_K & x = *(const block_q6_K *) tx[l].b[r];
        const __m128i scales = _mm_loadu_si128((const __m128i *) x.scales);
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i b1 = _mm256_loadu_si256((const __m256i *) (x.ql + j * 64));
            const __m256i b2 = _mm256_loadu_si256((const __m256i *) (x.ql + j * 64 + 32));
            const __m256i bH = _mm256_loadu_si256((const __m256i *) (x.qh + j * 32));
            {
                __m256i w = _mm256_or_si256(_mm256_and_si256(b1, m15),
                            _mm256_slli_epi16(_mm256_and_si256(bH, m3), 4));
                __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, rq6_scale_shuffle(4 * j + 0)));
                RQ6_APPLY4(w, sc, (4 * j + 0) * 32);
                asm volatile("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3));
            }
            {
                __m256i w = _mm256_or_si256(_mm256_and_si256(b2, m15),
                            _mm256_slli_epi16(_mm256_and_si256(bH, m12), 2));
                __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, rq6_scale_shuffle(4 * j + 1)));
                RQ6_APPLY4(w, sc, (4 * j + 1) * 32);
                asm volatile("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3));
            }
            {
                __m256i w = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15),
                            _mm256_and_si256(bH, m48));
                __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, rq6_scale_shuffle(4 * j + 2)));
                RQ6_APPLY4(w, sc, (4 * j + 2) * 32);
                asm volatile("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3));
            }
            {
                __m256i w = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15),
                            _mm256_srli_epi16(_mm256_and_si256(bH, m64), 2));
                __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, rq6_scale_shuffle(4 * j + 3)));
                RQ6_APPLY4(w, sc, (4 * j + 3) * 32);
                asm volatile("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3));
            }
        }
#undef RQ6_APPLY4
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i b0 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y0[l].hi.bsums), scales_16), 5);
        const __m256i b1 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y1[l].hi.bsums), scales_16), 5);
        const __m256i b2 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y2[l].hi.bsums), scales_16), 5);
        const __m256i b3 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y3[l].hi.bsums), scales_16), 5);
        const float xd = rq_half_to_float(x.d);
        o0 += rq6_hsum_float8(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, b0))) * (y0[l].hi.d * xd);
        o1 += rq6_hsum_float8(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, b1))) * (y1[l].hi.d * xd);
        o2 += rq6_hsum_float8(_mm256_cvtepi32_ps(_mm256_sub_epi32(s2, b2))) * (y2[l].hi.d * xd);
        o3 += rq6_hsum_float8(_mm256_cvtepi32_ps(_mm256_sub_epi32(s3, b3))) * (y3[l].hi.d * xd);
    }
    out[0] = o0; out[1] = o1; out[2] = o2; out[3] = o3;
}
#endif

static void rq6_gemv_q8K(int n, float * s, size_t bs, const void * vx,
                         const void * vy, int nr, int nc) {
    assert(nr == 1);
    assert(n % QK_RQ6 == 0);
    (void) bs;
    const int nb = n / QK_RQ6;
    const block_q6_K * w = (const block_q6_K *) vx;
    const block_q8_K * a = (const block_q8_K *) vy;
    for (int r = 0; r < nc; ++r) {
        float v = 0.0f;
        ggml_vec_dot_q6_K_q8_K(n, &v, 0, w + (size_t) r * nb, 0, a, 0, 1);
        s[r] = v;
    }
}

struct Rq6GemmTimer {
    std::atomic<long long> ns{0};
    std::atomic<long long> calls{0};
    ~Rq6GemmTimer() {
        if (std::getenv("RQ6_TIMING")) {
            std::fprintf(stderr, "[RQ6_TIMING] gemm calls=%lld ns=%lld\n",
                         calls.load(), ns.load());
        }
    }
};
static Rq6GemmTimer g_rq6_gemm_timer;

static void rq6_gemm_q8K(int n, float * s, size_t bs, const void * vx,
                         const void * vy, int nr, int nc, size_t row_stride) {
    auto t0 = std::chrono::steady_clock::now();
    struct Scope {
        std::chrono::steady_clock::time_point t0;
        ~Scope() {
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            g_rq6_gemm_timer.ns.fetch_add(ns, std::memory_order_relaxed);
            g_rq6_gemm_timer.calls.fetch_add(1, std::memory_order_relaxed);
        }
    } sc{t0};
    (void) sc;
    assert(n % QK_RQ6 == 0);
    const int nb = n / QK_RQ6;
    const block_q6_K * w = (const block_q6_K *) vx;
    const uint8_t * ybase = (const uint8_t *) vy;
    for (int m0 = 0; m0 < nr; m0 += 16) {
        const int m1 = (m0 + 16 < nr) ? m0 + 16 : nr;
        for (int r0 = 0; r0 < nc; r0 += 16) {
            const int r1 = (r0 + 16 < nc) ? r0 + 16 : nc;
            for (int m = m0; m < m1; ++m) {
                const block_q8_K * y = (const block_q8_K *) (ybase + (size_t) m * row_stride);
                float * out = s + (size_t) m * bs;
                for (int r = r0; r < r1; ++r) {
                    float v = 0.0f;
                    ggml_vec_dot_q6_K_q8_K(n, &v, 0, w + (size_t) r * nb, 0, y, 0, 1);
                    out[r] = v;
                }
            }
        }
    }
}

} // namespace

void gemv(enum ggml_type type, int n, float * s, size_t bs, const void * vx,
          const void * vy, int nr, int nc) {
    assert(nc % 8 == 0);
    switch (type) {
        case GGML_TYPE_RQ2:
        case GGML_TYPE_RQ3:
        case GGML_TYPE_RQ4:
            assert(n % 256 == 0);
            rq_gemv_dispatch<rq_kind::RQ234>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ3P16:
            assert(n % 256 == 0);
            rq_gemv_dispatch<rq_kind::RQ3P16>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQFP4:
            assert(n % 64 == 0);
            rq_gemv_dispatch<rq_kind::RQFP4>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ6:
            assert(n % 256 == 0);
            rq6_gemv_q8K(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ8:
            assert(n % 32 == 0);
            rq8_gemv_rowmajor(n, s, bs, vx, vy, nr, nc);
            break;
        default:
            assert(false && "unsupported RQ type for gemv");
            break;
    }
}

void gemm(enum ggml_type type, int n, float * s, size_t bs, const void * vx,
          const void * vy, int nr, int nc) {
    assert(nc % 8 == 0);
    switch (type) {
        case GGML_TYPE_RQ2:
        case GGML_TYPE_RQ3:
        case GGML_TYPE_RQ4:
            assert(n % 256 == 0);
            rq_gemm_dispatch<rq_kind::RQ234>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ3P16:
            assert(n % 256 == 0);
            rq_gemm_dispatch<rq_kind::RQ3P16>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQFP4:
            assert(n % 64 == 0);
            rq_gemm_dispatch<rq_kind::RQFP4>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ6:
            assert(n % 256 == 0);
            rq6_gemm_q8K(n, s, bs, vx, vy, nr, nc, (size_t) (n / QK_RQ6) * sizeof(block_rq6_act));
            break;
        case GGML_TYPE_RQ8:
            assert(n % 32 == 0);
            rq8_gemm_rowmajor(n, s, bs, vx, vy, nr, nc);
            break;
        default:
            assert(false && "unsupported RQ type for gemm");
            break;
    }
}

} // namespace rq_repack

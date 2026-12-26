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
    RQ2,     // RQ2:    block_rq2x8 (672 B), 2-bit kompakt 4-dilim/paket, 32'li sc/mn
    RQ3,     // RQ3:    block_rq3x8 (928 B), 3-bit bit-dilimli qlo+qhi, 32'li sc/mn
    RQ4,     // RQ4:    block_rq4x8 (1184 B), 4-bit 32B çift-dilimli qnib32, 32'li sc/mn
    RQ3P16,  // RQ3P16: block_rq3p16x8 (1056 B), 3-bit bit-dilimli qlo+qhi, 16'lı sc/mn
    RQFP4,   // RQFP4:  block_rqfp4x8 (320 B), 4-bit 32B çift-dilimli qnib32, 32'li d/dmin
    RQ6,     // RQ6:    block_rq6x8 (1680 B), Q8_K yolu
    RQ8,     // RQ8:    block_rq8x8 (272 B), Q8_0 aktivasyon
};

static inline float rq_half_to_float(uint16_t h) {
    return GGML_FP16_TO_FP32(h);
}

static inline int rq_block_k(rq_kind k) {
    switch (k) {
        case rq_kind::RQ2:    return 256;
        case rq_kind::RQ3:    return 256;
        case rq_kind::RQ4:    return 256;
        case rq_kind::RQ3P16: return 256;
        case rq_kind::RQFP4:  return 64;
        case rq_kind::RQ6:    return 256;
        case rq_kind::RQ8:    return 32;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Skaler yedek çekirdek (AVX2 olmayan derlemeler için; tüm kompakt düzenleri destekler).
// ---------------------------------------------------------------------------

template <rq_kind K, int M>
static void rq_kernel_scalar_tile(int nb, float * const s_ptrs[M], int tile_x,
                                  const void * vx, const uint8_t * const yrow[M]) {
    float acc[M][8];
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < 8; ++r) acc[m][r] = 0.0f;
    }

    if constexpr (K == rq_kind::RQ2) {
        const block_rq2x8 * btab = (const block_rq2x8 *) vx + (size_t) tile_x * nb;
        for (int l = 0; l < nb; ++l) {
            const block_rq2x8 & b = btab[l];
            float d[8], dm[8];
            for (int r = 0; r < 8; ++r) {
                d[r]  = rq_half_to_float(b.d[r]);
                dm[r] = rq_half_to_float(b.dmin[r]);
            }
            for (int g = 0; g < 8; ++g) {
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + l * 8 + g;
                    const float dhi = a->d_hi;
                    const float dlo = a->d_lo;
                    const float B   = a->bsum_full;
                    for (int r = 0; r < 8; ++r) {
                        int dot_hi = 0, dot_lo = 0;
                        for (int c = 0; c < 8; ++c) {
                            const int p = c >> 2;
                            const int sh = 2 * (c & 3);
                            const int8_t * qh = a->q_hi + 4 * c;
                            const int8_t * ql = a->q_lo + 4 * c;
                            for (int i = 0; i < 4; ++i) {
                                const int L = (b.q2[g * 2 + p][r][i] >> sh) & 3;
                                dot_hi += L * (int) qh[i];
                                dot_lo += L * (int) ql[i];
                            }
                        }
                        const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                        acc[m][r] += (d[r] * (float) b.sc[g][r]) * A - (dm[r] * (float) b.mn[g][r]) * B;
                    }
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ3) {
        const block_rq3x8 * btab = (const block_rq3x8 *) vx + (size_t) tile_x * nb;
        for (int l = 0; l < nb; ++l) {
            const block_rq3x8 & b = btab[l];
            float d[8], dm[8];
            for (int r = 0; r < 8; ++r) {
                d[r]  = rq_half_to_float(b.d[r]);
                dm[r] = rq_half_to_float(b.dmin[r]);
            }
            for (int g = 0; g < 8; ++g) {
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + l * 8 + g;
                    const float dhi = a->d_hi;
                    const float dlo = a->d_lo;
                    const float B   = a->bsum_full;
                    for (int r = 0; r < 8; ++r) {
                        int dot_hi = 0, dot_lo = 0;
                        for (int c = 0; c < 8; ++c) {
                            const int p  = c >> 2;
                            const int sh = 2 * (c & 3);
                            const int8_t * qh = a->q_hi + 4 * c;
                            const int8_t * ql = a->q_lo + 4 * c;
                            for (int i = 0; i < 4; ++i) {
                                const int lo = (b.qlo[g][p][r][i] >> sh) & 3;
                                const int hi = (b.qhi[g][r][i] >> c) & 1;
                                const int L  = lo | (hi << 2);
                                dot_hi += L * (int) qh[i];
                                dot_lo += L * (int) ql[i];
                            }
                        }
                        const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                        acc[m][r] += (d[r] * (float) b.sc[g][r]) * A - (dm[r] * (float) b.mn[g][r]) * B;
                    }
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ4) {
        const block_rq4x8 * btab = (const block_rq4x8 *) vx + (size_t) tile_x * nb;
        for (int l = 0; l < nb; ++l) {
            const block_rq4x8 & b = btab[l];
            float d[8], dm[8];
            for (int r = 0; r < 8; ++r) {
                d[r]  = rq_half_to_float(b.d[r]);
                dm[r] = rq_half_to_float(b.dmin[r]);
            }
            for (int g = 0; g < 8; ++g) {
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + l * 8 + g;
                    const float dhi = a->d_hi;
                    const float dlo = a->d_lo;
                    const float B   = a->bsum_full;
                    for (int r = 0; r < 8; ++r) {
                        int dot_hi = 0, dot_lo = 0;
                        for (int c = 0; c < 8; ++c) {
                            const int p = c >> 1;
                            const int hi_nib = c & 1;
                            const int8_t * qh = a->q_hi + 4 * c;
                            const int8_t * ql = a->q_lo + 4 * c;
                            for (int i = 0; i < 4; ++i) {
                                const uint8_t byte = b.qnib32[g * 4 + p][r][i];
                                const int L = hi_nib ? (byte >> 4) : (byte & 0x0F);
                                dot_hi += L * (int) qh[i];
                                dot_lo += L * (int) ql[i];
                            }
                        }
                        const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                        acc[m][r] += (d[r] * (float) b.sc[g][r]) * A - (dm[r] * (float) b.mn[g][r]) * B;
                    }
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ3P16) {
        const block_rq3p16x8 * btab = (const block_rq3p16x8 *) vx + (size_t) tile_x * nb;
        for (int l = 0; l < nb; ++l) {
            const block_rq3p16x8 & b = btab[l];
            float d[8], dm[8];
            for (int r = 0; r < 8; ++r) {
                d[r]  = rq_half_to_float(b.d[r]);
                dm[r] = rq_half_to_float(b.dmin[r]);
            }
            for (int g = 0; g < 16; ++g) {
                const int g32  = g >> 1;
                const int half = g & 1;
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + l * 8 + g32;
                    const float dhi = a->d_hi;
                    const float dlo = a->d_lo;
                    const float B   = a->bsum_half[half];
                    for (int r = 0; r < 8; ++r) {
                        int dot_hi = 0, dot_lo = 0;
                        for (int c = 0; c < 4; ++c) {
                            const int sh = 2 * c;
                            const int bit = half * 4 + c;
                            const int8_t * qh = a->q_hi + half * 16 + 4 * c;
                            const int8_t * ql = a->q_lo + half * 16 + 4 * c;
                            for (int i = 0; i < 4; ++i) {
                                const int lo = (b.qlo[g32][half][r][i] >> sh) & 3;
                                const int hi = (b.qhi[g32][r][i] >> bit) & 1;
                                const int L  = lo | (hi << 2);
                                dot_hi += L * (int) qh[i];
                                dot_lo += L * (int) ql[i];
                            }
                        }
                        const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                        acc[m][r] += (d[r] * (float) b.sc[g][r]) * A - (dm[r] * (float) b.mn[g][r]) * B;
                    }
                }
            }
        }
    } else if constexpr (K == rq_kind::RQFP4) {
        const block_rqfp4x8 * btab = (const block_rqfp4x8 *) vx + (size_t) tile_x * nb;
        for (int l = 0; l < nb; ++l) {
            const block_rqfp4x8 & b = btab[l];
            for (int h = 0; h < 2; ++h) {
                float d[8], dm[8];
                for (int r = 0; r < 8; ++r) {
                    d[r]  = rq_half_to_float(b.d[h][r]);
                    dm[r] = rq_half_to_float(b.dmin[h][r]);
                }
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + l * 2 + h;
                    const float dhi = a->d_hi;
                    const float dlo = a->d_lo;
                    const float B   = a->bsum_full;
                    for (int r = 0; r < 8; ++r) {
                        int dot_hi = 0, dot_lo = 0;
                        for (int c = 0; c < 8; ++c) {
                            const int p = c >> 1;
                            const int hi_nib = c & 1;
                            const int8_t * qh = a->q_hi + 4 * c;
                            const int8_t * ql = a->q_lo + 4 * c;
                            for (int i = 0; i < 4; ++i) {
                                const uint8_t byte = b.qnib32[h * 4 + p][r][i];
                                const int L = hi_nib ? (byte >> 4) : (byte & 0x0F);
                                dot_hi += L * (int) qh[i];
                                dot_lo += L * (int) ql[i];
                            }
                        }
                        const float A = dhi * (float) dot_hi + dlo * (float) dot_lo;
                        acc[m][r] += d[r] * A - dm[r] * B;
                    }
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ6) {
        (void) s_ptrs; (void) tile_x; (void) vx; (void) yrow;
    } else { // RQ8
        const block_rq8x8 * btab = (const block_rq8x8 *) vx + (size_t) tile_x * nb;
        for (int l = 0; l < nb; ++l) {
            const block_rq8x8 & b = btab[l];
            float d[8];
            for (int r = 0; r < 8; ++r) d[r] = rq_half_to_float(b.d[r]);
            for (int m = 0; m < M; ++m) {
                const rq8_act_block * a = (const rq8_act_block *) yrow[m] + l;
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

    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < 8; ++r) {
            s_ptrs[m][(size_t) tile_x * 8 + r] = acc[m][r];
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 / AVX-VNNI sıfır-spill çekirdekler + 2-karo M=1 decode çekirdeği.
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

static inline __m256i rq_bcast4(const int8_t * p) {
    int32_t v;
    std::memcpy(&v, p, sizeof(v));
    return _mm256_set1_epi32(v);
}

// u8 seviyeler (<= 15) * s8 aktivasyon, 4 baytlık gruplarda biriktirme.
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

// Tam u8 aralığı * s8 aktivasyon (RQ8).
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

// 32B ağırlık dilimini M aktivasyon satırına uygular (hi + lo AVX-VNNI biriktirme).
template <int M>
static inline void rq_accum_chunk_m(__m256i dot_hi[M], __m256i dot_lo[M],
                                    __m256i w, const uint8_t * const yrow[M],
                                    int act_blk, int off) {
    for (int m = 0; m < M; ++m) {
        const act32 * a = (const act32 *) yrow[m] + act_blk;
        dot_hi[m] = rq_dpbusd_levels(dot_hi[m], w, rq_bcast4(a->q_hi + off));
        dot_lo[m] = rq_dpbusd_levels(dot_lo[m], w, rq_bcast4(a->q_lo + off));
    }
}

// Epilog: önceden hesaplanan a->bsum_* kullanarak tek broadcast ile acc[m] günceller.
// Orijinal CPU_REPACK aritmetik sırasını (add/mul/sub) koruyarak 0-ULP bit-eşitlik sağlar.
static inline __m256 rq_epilogue_f32(__m256 acc, __m256 dsc, __m256 dmn,
                                     __m256i dot_hi, __m256i dot_lo,
                                     float d_hi, float d_lo, float bsum) {
    const __m256 A = _mm256_add_ps(
        _mm256_mul_ps(_mm256_set1_ps(d_hi), _mm256_cvtepi32_ps(dot_hi)),
        _mm256_mul_ps(_mm256_set1_ps(d_lo), _mm256_cvtepi32_ps(dot_lo)));
    return _mm256_sub_ps(_mm256_add_ps(acc, _mm256_mul_ps(dsc, A)),
                         _mm256_mul_ps(dmn, _mm256_set1_ps(bsum)));
}

// 3-bit bit-dilimli qhi yardımcısı: c (0..7) diliminin 3. bitini bit 2 (0x04) konumuna hizalar.
template <int C>
static inline __m256i rq3_hi_bit(__m256i hi, __m256i m04) {
    if constexpr (C == 0) return _mm256_and_si256(_mm256_slli_epi16(hi, 2), m04);
    if constexpr (C == 1) return _mm256_and_si256(_mm256_slli_epi16(hi, 1), m04);
    if constexpr (C == 2) return _mm256_and_si256(hi, m04);
    if constexpr (C == 3) return _mm256_and_si256(_mm256_srli_epi16(hi, 1), m04);
    if constexpr (C == 4) return _mm256_and_si256(_mm256_srli_epi16(hi, 2), m04);
    if constexpr (C == 5) return _mm256_and_si256(_mm256_srli_epi16(hi, 3), m04);
    if constexpr (C == 6) return _mm256_and_si256(_mm256_srli_epi16(hi, 4), m04);
    return _mm256_and_si256(_mm256_srli_epi16(hi, 5), m04);
}

// Tek 8-satırlık ağırlık karosu üzerinde M aktivasyon satırını sıfır yığın taşmasıyla hesaplar.
// d/dmin yalnızca g epilogunda yüklenerek M=4 iç döngüsünde canlı YMM sayısı <= 16 tutulur.
template <rq_kind K, int M>
static void rq_kernel_avx2_tile(int nb, float * const s_ptrs[M], int tile_x,
                                const void * vx, const uint8_t * const yrow[M]) {
    __m256 acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();

    if constexpr (K == rq_kind::RQ2) {
        const block_rq2x8 * btab = (const block_rq2x8 *) vx + (size_t) tile_x * nb;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                const char * pf = (const char *) (btab + l + 2);
                _mm_prefetch(pf +   0, _MM_HINT_T0);
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 512, _MM_HINT_T0);
            }
            const block_rq2x8 & b = btab[l];
            for (int g = 0; g < 8; ++g) {
                const int act_blk = l * 8 + g;
                __m256i dot_hi[M], dot_lo[M];
                for (int m = 0; m < M; ++m) {
                    dot_hi[m] = _mm256_setzero_si256();
                    dot_lo[m] = _mm256_setzero_si256();
                }
                for (int p = 0; p < 2; ++p) {
                    const __m256i raw = _mm256_loadu_si256((const __m256i *) &b.q2[g * 2 + p][0][0]);
                    const int base = p * 16;
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(raw, m03),                             yrow, act_blk, base +  0);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(_mm256_srli_epi16(raw, 2), m03),       yrow, act_blk, base +  4);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m03),       yrow, act_blk, base +  8);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(_mm256_srli_epi16(raw, 6), m03),       yrow, act_blk, base + 12);
                }
                const __m256 dsc = _mm256_mul_ps(rq_f16x8(b.d),    rq_u8_f32x8(b.sc[g]));
                const __m256 dmn = _mm256_mul_ps(rq_f16x8(b.dmin), rq_u8_f32x8(b.mn[g]));
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + act_blk;
                    acc[m] = rq_epilogue_f32(acc[m], dsc, dmn, dot_hi[m], dot_lo[m], a->d_hi, a->d_lo, a->bsum_full);
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ3) {
        const block_rq3x8 * btab = (const block_rq3x8 *) vx + (size_t) tile_x * nb;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const __m256i m04 = _mm256_set1_epi8(0x04);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                const char * pf = (const char *) (btab + l + 2);
                _mm_prefetch(pf +   0, _MM_HINT_T0);
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 512, _MM_HINT_T0);
                _mm_prefetch(pf + 768, _MM_HINT_T0);
            }
            const block_rq3x8 & b = btab[l];
            for (int g = 0; g < 8; ++g) {
                const int act_blk = l * 8 + g;
                __m256i dot_hi[M], dot_lo[M];
                for (int m = 0; m < M; ++m) {
                    dot_hi[m] = _mm256_setzero_si256();
                    dot_lo[m] = _mm256_setzero_si256();
                }
                const __m256i * hi_ptr = (const __m256i *) &b.qhi[g][0][0];
                // İlk 4 dilim (p=0, c=0..3)
                {
                    const __m256i lo = _mm256_loadu_si256((const __m256i *) &b.qlo[g][0][0][0]);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(lo, m03),                       rq3_hi_bit<0>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk,  0);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), m03), rq3_hi_bit<1>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk,  4);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), m03), rq3_hi_bit<2>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk,  8);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), m03), rq3_hi_bit<3>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk, 12);
                }
                // Sonraki 4 dilim (p=1, c=4..7)
                {
                    const __m256i lo = _mm256_loadu_si256((const __m256i *) &b.qlo[g][1][0][0]);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(lo, m03),                       rq3_hi_bit<4>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk, 16);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), m03), rq3_hi_bit<5>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk, 20);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), m03), rq3_hi_bit<6>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk, 24);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), m03), rq3_hi_bit<7>(_mm256_loadu_si256(hi_ptr), m04)), yrow, act_blk, 28);
                }
                const __m256 dsc = _mm256_mul_ps(rq_f16x8(b.d),    rq_u8_f32x8(b.sc[g]));
                const __m256 dmn = _mm256_mul_ps(rq_f16x8(b.dmin), rq_u8_f32x8(b.mn[g]));
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + act_blk;
                    acc[m] = rq_epilogue_f32(acc[m], dsc, dmn, dot_hi[m], dot_lo[m], a->d_hi, a->d_lo, a->bsum_full);
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ4) {
        const block_rq4x8 * btab = (const block_rq4x8 *) vx + (size_t) tile_x * nb;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                const char * pf = (const char *) (btab + l + 2);
                _mm_prefetch(pf +   0, _MM_HINT_T0);
                _mm_prefetch(pf + 384, _MM_HINT_T0);
                _mm_prefetch(pf + 768, _MM_HINT_T0);
            }
            const block_rq4x8 & b = btab[l];
            for (int g = 0; g < 8; ++g) {
                const int act_blk = l * 8 + g;
                __m256i dot_hi[M], dot_lo[M];
                for (int m = 0; m < M; ++m) {
                    dot_hi[m] = _mm256_setzero_si256();
                    dot_lo[m] = _mm256_setzero_si256();
                }
                for (int p = 0; p < 4; ++p) {
                    const __m256i raw = _mm256_loadu_si256((const __m256i *) &b.qnib32[g * 4 + p][0][0]);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(raw, m0f),                       yrow, act_blk, p * 8 + 0);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), yrow, act_blk, p * 8 + 4);
                }
                const __m256 dsc = _mm256_mul_ps(rq_f16x8(b.d),    rq_u8_f32x8(b.sc[g]));
                const __m256 dmn = _mm256_mul_ps(rq_f16x8(b.dmin), rq_u8_f32x8(b.mn[g]));
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + act_blk;
                    acc[m] = rq_epilogue_f32(acc[m], dsc, dmn, dot_hi[m], dot_lo[m], a->d_hi, a->d_lo, a->bsum_full);
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ3P16) {
        const block_rq3p16x8 * btab = (const block_rq3p16x8 *) vx + (size_t) tile_x * nb;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const __m256i m04 = _mm256_set1_epi8(0x04);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                const char * pf = (const char *) (btab + l + 2);
                _mm_prefetch(pf +   0, _MM_HINT_T0);
                _mm_prefetch(pf + 320, _MM_HINT_T0);
                _mm_prefetch(pf + 640, _MM_HINT_T0);
                _mm_prefetch(pf + 960, _MM_HINT_T0);
            }
            const block_rq3p16x8 & b = btab[l];
            for (int g = 0; g < 16; ++g) {
                const int g32  = g >> 1;
                const int half = g & 1;
                const int act_blk = l * 8 + g32;
                const int off_base = half * 16;
                __m256i dot_hi[M], dot_lo[M];
                for (int m = 0; m < M; ++m) {
                    dot_hi[m] = _mm256_setzero_si256();
                    dot_lo[m] = _mm256_setzero_si256();
                }
                const __m256i lo = _mm256_loadu_si256((const __m256i *) &b.qlo[g32][half][0][0]);
                const __m256i hi_raw = _mm256_loadu_si256((const __m256i *) &b.qhi[g32][0][0]);
                const __m256i hi = half ? _mm256_srli_epi16(hi_raw, 4) : hi_raw;
                rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(lo, m03),                       rq3_hi_bit<0>(hi, m04)), yrow, act_blk, off_base +  0);
                rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), m03), rq3_hi_bit<1>(hi, m04)), yrow, act_blk, off_base +  4);
                rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), m03), rq3_hi_bit<2>(hi, m04)), yrow, act_blk, off_base +  8);
                rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), m03), rq3_hi_bit<3>(hi, m04)), yrow, act_blk, off_base + 12);
                const __m256 dsc = _mm256_mul_ps(rq_f16x8(b.d),    rq_u8_f32x8(b.sc[g]));
                const __m256 dmn = _mm256_mul_ps(rq_f16x8(b.dmin), rq_u8_f32x8(b.mn[g]));
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + act_blk;
                    acc[m] = rq_epilogue_f32(acc[m], dsc, dmn, dot_hi[m], dot_lo[m], a->d_hi, a->d_lo, a->bsum_half[half]);
                }
            }
        }
    } else if constexpr (K == rq_kind::RQFP4) {
        const block_rqfp4x8 * btab = (const block_rqfp4x8 *) vx + (size_t) tile_x * nb;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (int l = 0; l < nb; ++l) {
            if (l + 3 < nb) {
                const char * pf = (const char *) (btab + l + 3);
                _mm_prefetch(pf +   0, _MM_HINT_T0);
                _mm_prefetch(pf + 192, _MM_HINT_T0);
            }
            const block_rqfp4x8 & b = btab[l];
            for (int h = 0; h < 2; ++h) {
                const int act_blk = l * 2 + h;
                __m256i dot_hi[M], dot_lo[M];
                for (int m = 0; m < M; ++m) {
                    dot_hi[m] = _mm256_setzero_si256();
                    dot_lo[m] = _mm256_setzero_si256();
                }
                for (int p = 0; p < 4; ++p) {
                    const __m256i raw = _mm256_loadu_si256((const __m256i *) &b.qnib32[h * 4 + p][0][0]);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(raw, m0f),                       yrow, act_blk, p * 8 + 0);
                    rq_accum_chunk_m<M>(dot_hi, dot_lo, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), yrow, act_blk, p * 8 + 4);
                }
                const __m256 d  = rq_f16x8(b.d[h]);
                const __m256 dm = rq_f16x8(b.dmin[h]);
                for (int m = 0; m < M; ++m) {
                    const act32 * a = (const act32 *) yrow[m] + act_blk;
                    acc[m] = rq_epilogue_f32(acc[m], d, dm, dot_hi[m], dot_lo[m], a->d_hi, a->d_lo, a->bsum_full);
                }
            }
        }
    } else if constexpr (K == rq_kind::RQ6) {
        (void) s_ptrs; (void) tile_x; (void) vx; (void) yrow;
    } else { // RQ8
        const block_rq8x8 * btab = (const block_rq8x8 *) vx + (size_t) tile_x * nb;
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

    for (int m = 0; m < M; ++m) {
        _mm256_storeu_ps(s_ptrs[m] + (size_t) tile_x * 8, acc[m]);
    }
}

// Çift-karo M=1 decode çekirdeği: iki bağımsız 8-satırlık ağırlık karosunu (btab0, btab1)
// aynı act32 aktivasyonuyla tek geçişte 0-spill hesaplar (hem normal 2-karo decode hem
// füzyonlu gate+up decode için ortak kullanılır).
template <rq_kind K>
static void rq_kernel_avx2_m1_pair(int nb, float * s0, float * s1,
                                   const void * btab0_v, const void * btab1_v,
                                   const act32 * ay) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    auto accum2 = [](__m256i & dh0, __m256i & dl0, __m256i & dh1, __m256i & dl1,
                     __m256i w0, __m256i w1, const act32 * a, int off) {
        const __m256i ah = rq_bcast4(a->q_hi + off);
        const __m256i al = rq_bcast4(a->q_lo + off);
        dh0 = rq_dpbusd_levels(dh0, w0, ah);
        dl0 = rq_dpbusd_levels(dl0, w0, al);
        dh1 = rq_dpbusd_levels(dh1, w1, ah);
        dl1 = rq_dpbusd_levels(dl1, w1, al);
    };

    if constexpr (K == rq_kind::RQ2) {
        const block_rq2x8 * btab0 = (const block_rq2x8 *) btab0_v;
        const block_rq2x8 * btab1 = (const block_rq2x8 *) btab1_v;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                _mm_prefetch((const char *) (btab0 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab0 + l + 2) + 320, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) + 320, _MM_HINT_T0);
            }
            const block_rq2x8 & b0 = btab0[l];
            const block_rq2x8 & b1 = btab1[l];
            for (int g = 0; g < 8; ++g) {
                const act32 * a = ay + l * 8 + g;
                __m256i dh0 = _mm256_setzero_si256(), dl0 = _mm256_setzero_si256();
                __m256i dh1 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                for (int p = 0; p < 2; ++p) {
                    const __m256i r0 = _mm256_loadu_si256((const __m256i *) &b0.q2[g * 2 + p][0][0]);
                    const __m256i r1 = _mm256_loadu_si256((const __m256i *) &b1.q2[g * 2 + p][0][0]);
                    const int base = p * 16;
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(r0, m03),                       _mm256_and_si256(r1, m03),                       a, base +  0);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(_mm256_srli_epi16(r0, 2), m03), _mm256_and_si256(_mm256_srli_epi16(r1, 2), m03), a, base +  4);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m03), _mm256_and_si256(_mm256_srli_epi16(r1, 4), m03), a, base +  8);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(_mm256_srli_epi16(r0, 6), m03), _mm256_and_si256(_mm256_srli_epi16(r1, 6), m03), a, base + 12);
                }
                acc0 = rq_epilogue_f32(acc0, _mm256_mul_ps(rq_f16x8(b0.d), rq_u8_f32x8(b0.sc[g])),
                                             _mm256_mul_ps(rq_f16x8(b0.dmin), rq_u8_f32x8(b0.mn[g])),
                                       dh0, dl0, a->d_hi, a->d_lo, a->bsum_full);
                acc1 = rq_epilogue_f32(acc1, _mm256_mul_ps(rq_f16x8(b1.d), rq_u8_f32x8(b1.sc[g])),
                                             _mm256_mul_ps(rq_f16x8(b1.dmin), rq_u8_f32x8(b1.mn[g])),
                                       dh1, dl1, a->d_hi, a->d_lo, a->bsum_full);
            }
        }
    } else if constexpr (K == rq_kind::RQ3) {
        const block_rq3x8 * btab0 = (const block_rq3x8 *) btab0_v;
        const block_rq3x8 * btab1 = (const block_rq3x8 *) btab1_v;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const __m256i m04 = _mm256_set1_epi8(0x04);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                _mm_prefetch((const char *) (btab0 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab0 + l + 2) + 448, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) + 448, _MM_HINT_T0);
            }
            const block_rq3x8 & b0 = btab0[l];
            const block_rq3x8 & b1 = btab1[l];
            for (int g = 0; g < 8; ++g) {
                const act32 * a = ay + l * 8 + g;
                __m256i dh0 = _mm256_setzero_si256(), dl0 = _mm256_setzero_si256();
                __m256i dh1 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                const __m256i h0 = _mm256_loadu_si256((const __m256i *) &b0.qhi[g][0][0]);
                const __m256i h1 = _mm256_loadu_si256((const __m256i *) &b1.qhi[g][0][0]);
                {
                    const __m256i l0 = _mm256_loadu_si256((const __m256i *) &b0.qlo[g][0][0][0]);
                    const __m256i l1 = _mm256_loadu_si256((const __m256i *) &b1.qlo[g][0][0][0]);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(l0, m03), rq3_hi_bit<0>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(l1, m03), rq3_hi_bit<0>(h1, m04)), a,  0);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 2), m03), rq3_hi_bit<1>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 2), m03), rq3_hi_bit<1>(h1, m04)), a,  4);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m03), rq3_hi_bit<2>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m03), rq3_hi_bit<2>(h1, m04)), a,  8);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 6), m03), rq3_hi_bit<3>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 6), m03), rq3_hi_bit<3>(h1, m04)), a, 12);
                }
                {
                    const __m256i l0 = _mm256_loadu_si256((const __m256i *) &b0.qlo[g][1][0][0]);
                    const __m256i l1 = _mm256_loadu_si256((const __m256i *) &b1.qlo[g][1][0][0]);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(l0, m03), rq3_hi_bit<4>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(l1, m03), rq3_hi_bit<4>(h1, m04)), a, 16);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 2), m03), rq3_hi_bit<5>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 2), m03), rq3_hi_bit<5>(h1, m04)), a, 20);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m03), rq3_hi_bit<6>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m03), rq3_hi_bit<6>(h1, m04)), a, 24);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 6), m03), rq3_hi_bit<7>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 6), m03), rq3_hi_bit<7>(h1, m04)), a, 28);
                }
                acc0 = rq_epilogue_f32(acc0, _mm256_mul_ps(rq_f16x8(b0.d), rq_u8_f32x8(b0.sc[g])),
                                             _mm256_mul_ps(rq_f16x8(b0.dmin), rq_u8_f32x8(b0.mn[g])),
                                       dh0, dl0, a->d_hi, a->d_lo, a->bsum_full);
                acc1 = rq_epilogue_f32(acc1, _mm256_mul_ps(rq_f16x8(b1.d), rq_u8_f32x8(b1.sc[g])),
                                             _mm256_mul_ps(rq_f16x8(b1.dmin), rq_u8_f32x8(b1.mn[g])),
                                       dh1, dl1, a->d_hi, a->d_lo, a->bsum_full);
            }
        }
    } else if constexpr (K == rq_kind::RQ4) {
        const block_rq4x8 * btab0 = (const block_rq4x8 *) btab0_v;
        const block_rq4x8 * btab1 = (const block_rq4x8 *) btab1_v;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                _mm_prefetch((const char *) (btab0 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab0 + l + 2) + 512, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) + 512, _MM_HINT_T0);
            }
            const block_rq4x8 & b0 = btab0[l];
            const block_rq4x8 & b1 = btab1[l];
            for (int g = 0; g < 8; ++g) {
                const act32 * a = ay + l * 8 + g;
                __m256i dh0 = _mm256_setzero_si256(), dl0 = _mm256_setzero_si256();
                __m256i dh1 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                for (int p = 0; p < 4; ++p) {
                    const __m256i r0 = _mm256_loadu_si256((const __m256i *) &b0.qnib32[g * 4 + p][0][0]);
                    const __m256i r1 = _mm256_loadu_si256((const __m256i *) &b1.qnib32[g * 4 + p][0][0]);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(r0, m0f),                       _mm256_and_si256(r1, m0f),                       a, p * 8 + 0);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(r1, 4), m0f), a, p * 8 + 4);
                }
                acc0 = rq_epilogue_f32(acc0, _mm256_mul_ps(rq_f16x8(b0.d), rq_u8_f32x8(b0.sc[g])),
                                             _mm256_mul_ps(rq_f16x8(b0.dmin), rq_u8_f32x8(b0.mn[g])),
                                       dh0, dl0, a->d_hi, a->d_lo, a->bsum_full);
                acc1 = rq_epilogue_f32(acc1, _mm256_mul_ps(rq_f16x8(b1.d), rq_u8_f32x8(b1.sc[g])),
                                             _mm256_mul_ps(rq_f16x8(b1.dmin), rq_u8_f32x8(b1.mn[g])),
                                       dh1, dl1, a->d_hi, a->d_lo, a->bsum_full);
            }
        }
    } else if constexpr (K == rq_kind::RQ3P16) {
        const block_rq3p16x8 * btab0 = (const block_rq3p16x8 *) btab0_v;
        const block_rq3p16x8 * btab1 = (const block_rq3p16x8 *) btab1_v;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const __m256i m04 = _mm256_set1_epi8(0x04);
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                _mm_prefetch((const char *) (btab0 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab0 + l + 2) + 512, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 2) + 512, _MM_HINT_T0);
            }
            const block_rq3p16x8 & b0 = btab0[l];
            const block_rq3p16x8 & b1 = btab1[l];
            for (int g32 = 0; g32 < 8; ++g32) {
                const act32 * a = ay + l * 8 + g32;
                const __m256i h0 = _mm256_loadu_si256((const __m256i *) &b0.qhi[g32][0][0]);
                const __m256i h1 = _mm256_loadu_si256((const __m256i *) &b1.qhi[g32][0][0]);
                {
                    __m256i dh0 = _mm256_setzero_si256(), dl0 = _mm256_setzero_si256();
                    __m256i dh1 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                    const __m256i l0 = _mm256_loadu_si256((const __m256i *) &b0.qlo[g32][0][0][0]);
                    const __m256i l1 = _mm256_loadu_si256((const __m256i *) &b1.qlo[g32][0][0][0]);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(l0, m03), rq3_hi_bit<0>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(l1, m03), rq3_hi_bit<0>(h1, m04)), a,  0);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 2), m03), rq3_hi_bit<1>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 2), m03), rq3_hi_bit<1>(h1, m04)), a,  4);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m03), rq3_hi_bit<2>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m03), rq3_hi_bit<2>(h1, m04)), a,  8);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 6), m03), rq3_hi_bit<3>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 6), m03), rq3_hi_bit<3>(h1, m04)), a, 12);
                    acc0 = rq_epilogue_f32(acc0, _mm256_mul_ps(rq_f16x8(b0.d), rq_u8_f32x8(b0.sc[g32 * 2 + 0])),
                                                 _mm256_mul_ps(rq_f16x8(b0.dmin), rq_u8_f32x8(b0.mn[g32 * 2 + 0])),
                                           dh0, dl0, a->d_hi, a->d_lo, a->bsum_half[0]);
                    acc1 = rq_epilogue_f32(acc1, _mm256_mul_ps(rq_f16x8(b1.d), rq_u8_f32x8(b1.sc[g32 * 2 + 0])),
                                                 _mm256_mul_ps(rq_f16x8(b1.dmin), rq_u8_f32x8(b1.mn[g32 * 2 + 0])),
                                           dh1, dl1, a->d_hi, a->d_lo, a->bsum_half[0]);
                }
                {
                    __m256i dh0 = _mm256_setzero_si256(), dl0 = _mm256_setzero_si256();
                    __m256i dh1 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                    const __m256i l0 = _mm256_loadu_si256((const __m256i *) &b0.qlo[g32][1][0][0]);
                    const __m256i l1 = _mm256_loadu_si256((const __m256i *) &b1.qlo[g32][1][0][0]);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(l0, m03), rq3_hi_bit<4>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(l1, m03), rq3_hi_bit<4>(h1, m04)), a, 16);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 2), m03), rq3_hi_bit<5>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 2), m03), rq3_hi_bit<5>(h1, m04)), a, 20);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m03), rq3_hi_bit<6>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m03), rq3_hi_bit<6>(h1, m04)), a, 24);
                    accum2(dh0, dl0, dh1, dl1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 6), m03), rq3_hi_bit<7>(h0, m04)),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 6), m03), rq3_hi_bit<7>(h1, m04)), a, 28);
                    acc0 = rq_epilogue_f32(acc0, _mm256_mul_ps(rq_f16x8(b0.d), rq_u8_f32x8(b0.sc[g32 * 2 + 1])),
                                                 _mm256_mul_ps(rq_f16x8(b0.dmin), rq_u8_f32x8(b0.mn[g32 * 2 + 1])),
                                           dh0, dl0, a->d_hi, a->d_lo, a->bsum_half[1]);
                    acc1 = rq_epilogue_f32(acc1, _mm256_mul_ps(rq_f16x8(b1.d), rq_u8_f32x8(b1.sc[g32 * 2 + 1])),
                                                 _mm256_mul_ps(rq_f16x8(b1.dmin), rq_u8_f32x8(b1.mn[g32 * 2 + 1])),
                                           dh1, dl1, a->d_hi, a->d_lo, a->bsum_half[1]);
                }
            }
        }
    } else if constexpr (K == rq_kind::RQFP4) {
        const block_rqfp4x8 * btab0 = (const block_rqfp4x8 *) btab0_v;
        const block_rqfp4x8 * btab1 = (const block_rqfp4x8 *) btab1_v;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (int l = 0; l < nb; ++l) {
            if (l + 3 < nb) {
                _mm_prefetch((const char *) (btab0 + l + 3) +   0, _MM_HINT_T0);
                _mm_prefetch((const char *) (btab1 + l + 3) +   0, _MM_HINT_T0);
            }
            const block_rqfp4x8 & b0 = btab0[l];
            const block_rqfp4x8 & b1 = btab1[l];
            for (int h = 0; h < 2; ++h) {
                const act32 * a = ay + l * 2 + h;
                __m256i dh0 = _mm256_setzero_si256(), dl0 = _mm256_setzero_si256();
                __m256i dh1 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                for (int p = 0; p < 4; ++p) {
                    const __m256i r0 = _mm256_loadu_si256((const __m256i *) &b0.qnib32[h * 4 + p][0][0]);
                    const __m256i r1 = _mm256_loadu_si256((const __m256i *) &b1.qnib32[h * 4 + p][0][0]);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(r0, m0f),                       _mm256_and_si256(r1, m0f),                       a, p * 8 + 0);
                    accum2(dh0, dl0, dh1, dl1, _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(r1, 4), m0f), a, p * 8 + 4);
                }
                acc0 = rq_epilogue_f32(acc0, rq_f16x8(b0.d[h]), rq_f16x8(b0.dmin[h]), dh0, dl0, a->d_hi, a->d_lo, a->bsum_full);
                acc1 = rq_epilogue_f32(acc1, rq_f16x8(b1.d[h]), rq_f16x8(b1.dmin[h]), dh1, dl1, a->d_hi, a->d_lo, a->bsum_full);
            }
        }
    }

    _mm256_storeu_ps(s0, acc0);
    _mm256_storeu_ps(s1, acc1);
}

template <rq_kind K>
static inline void rq_kernel_avx2_m1_x2(int nb, float * s, int tile_x,
                                        const void * vx, const act32 * ay) {
    const size_t tile_bytes =
        (K == rq_kind::RQ2)    ? (size_t) nb * sizeof(block_rq2x8) :
        (K == rq_kind::RQ3)    ? (size_t) nb * sizeof(block_rq3x8) :
        (K == rq_kind::RQ4)    ? (size_t) nb * sizeof(block_rq4x8) :
        (K == rq_kind::RQ3P16) ? (size_t) nb * sizeof(block_rq3p16x8) :
                                 (size_t) nb * sizeof(block_rqfp4x8);
    const uint8_t * base = (const uint8_t *) vx;
    rq_kernel_avx2_m1_pair<K>(nb,
                              s + (size_t) (tile_x + 0) * 8,
                              s + (size_t) (tile_x + 1) * 8,
                              base + (size_t) (tile_x + 0) * tile_bytes,
                              base + (size_t) (tile_x + 1) * tile_bytes,
                              ay);
}

#endif // __AVX2__

static void rq8_gemv_rowmajor(int n, float * s, size_t bs, const void * vx,
                              const void * vy, int nr, int nc) {
    (void) bs;
    (void) nr;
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

// RQ8 satır-büyük gösterici dizisi GEMM (MUL_MAT_ID sıfır-kopya yolu).
static void rq8_gemm_ptrs_rowmajor(int n, float * const * s_ptrs, const void * vx,
                                   const void * const * vy_ptrs, int m_eff, int nc) {
    assert(m_eff >= 1 && m_eff <= 4);
    assert(n % 32 == 0);
    const int nb = n / 32;
    const size_t row_bytes = (size_t) nb * sizeof(rq8_act_block);
#if defined(__AVX2__)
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
                const rq8_act_block * a = (const rq8_act_block *) vy_ptrs[m];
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
            s_ptrs[m][x] = _mm_cvtss_f32(sum);
        }
    }
#else
    for (int m = 0; m < m_eff; ++m) {
        for (int x = 0; x < nc; ++x) {
            const uint8_t * wrow = (const uint8_t *) vx + (size_t) x * row_bytes;
            ggml_vec_dot_q8_0_q8_0(n, s_ptrs[m] + x, 0, wrow, 0, vy_ptrs[m], 0, 1);
        }
    }
#endif
}

template <rq_kind K, int M>
static inline void rq_run_tile(int nb, float * const s_ptrs[M], int tile_x,
                               const void * vx, const uint8_t * const yrow[M]) {
#if defined(__AVX2__)
    rq_kernel_avx2_tile<K, M>(nb, s_ptrs, tile_x, vx, yrow);
#else
    rq_kernel_scalar_tile<K, M>(nb, s_ptrs, tile_x, vx, yrow);
#endif
}

template <rq_kind K>
static void rq_gemv_dispatch(int n, float * s, size_t bs, const void * vx,
                             const void * vy, int nr, int nc) {
    assert(nr == 1);
    (void) nr;
    (void) bs;
    const int nb     = n / rq_block_k(K);
    const int ntiles = nc / 8;
    int x = 0;
#if defined(__AVX2__)
    if constexpr (K == rq_kind::RQ2 || K == rq_kind::RQ3 || K == rq_kind::RQ4 ||
                  K == rq_kind::RQ3P16 || K == rq_kind::RQFP4) {
        const act32 * ay = (const act32 *) vy;
        for (; x + 1 < ntiles; x += 2) {
            rq_kernel_avx2_m1_x2<K>(nb, s, x, vx, ay);
        }
    }
#endif
    float * const s_ptrs[1]        = { s };
    const uint8_t * const yrow[1]  = { (const uint8_t *) vy };
    for (; x < ntiles; ++x) {
        rq_run_tile<K, 1>(nb, s_ptrs, x, vx, yrow);
    }
}

template <rq_kind K>
static void rq_gemv_pair_dispatch(int n, float * s0, float * s1,
                                  const void * vx0, const void * vx1,
                                  const void * vy, int nc) {
    const int nb     = n / rq_block_k(K);
    const int ntiles = nc / 8;
#if defined(__AVX2__)
    if constexpr (K == rq_kind::RQ2 || K == rq_kind::RQ3 || K == rq_kind::RQ4 ||
                  K == rq_kind::RQ3P16 || K == rq_kind::RQFP4) {
        const size_t tile_bytes =
            (K == rq_kind::RQ2)    ? (size_t) nb * sizeof(block_rq2x8) :
            (K == rq_kind::RQ3)    ? (size_t) nb * sizeof(block_rq3x8) :
            (K == rq_kind::RQ4)    ? (size_t) nb * sizeof(block_rq4x8) :
            (K == rq_kind::RQ3P16) ? (size_t) nb * sizeof(block_rq3p16x8) :
                                     (size_t) nb * sizeof(block_rqfp4x8);
        const uint8_t * b0 = (const uint8_t *) vx0;
        const uint8_t * b1 = (const uint8_t *) vx1;
        const act32 *   ay = (const act32 *) vy;
        for (int x = 0; x < ntiles; ++x) {
            rq_kernel_avx2_m1_pair<K>(nb,
                                      s0 + (size_t) x * 8,
                                      s1 + (size_t) x * 8,
                                      b0 + (size_t) x * tile_bytes,
                                      b1 + (size_t) x * tile_bytes,
                                      ay);
        }
        return;
    }
#endif
    rq_gemv_dispatch<K>(n, s0, (size_t) nc, vx0, vy, 1, nc);
    rq_gemv_dispatch<K>(n, s1, (size_t) nc, vx1, vy, 1, nc);
}

// L2/L1 öbekli GEMM dağıtıcısı:
// Dışta 64-token aktivasyon şeridi (L2'de sıcak), ortada 1 ağırlık karosu (L1d'de sıcak),
// içte 4'lü token grupları (sıfır yığın taşmalı M=4 AVX-VNNI çekirdeği).
template <rq_kind K>
static void rq_gemm_dispatch(int n, float * s, size_t bs, const void * vx,
                             const void * vy, int nr, int nc) {
    assert(nr >= 1);
    if (nr == 1) {
        rq_gemv_dispatch<K>(n, s, bs, vx, vy, 1, nc);
        return;
    }
    const int nb     = n / rq_block_k(K);
    const int ntiles = nc / 8;
    const size_t row_stride = K == rq_kind::RQ8
        ? rq8_act_row_size(n)
        : (size_t) (n / 32) * sizeof(act32);

    constexpr int Y_BLOCK = 64;
    for (int y0 = 0; y0 < nr; y0 += Y_BLOCK) {
        const int y1 = (y0 + Y_BLOCK < nr) ? (y0 + Y_BLOCK) : nr;
        for (int x = 0; x < ntiles; ++x) {
            int y = y0;
            for (; y + 4 <= y1; y += 4) {
                float * const sp[4] = {
                    s + (size_t) (y + 0) * bs, s + (size_t) (y + 1) * bs,
                    s + (size_t) (y + 2) * bs, s + (size_t) (y + 3) * bs,
                };
                const uint8_t * const yp[4] = {
                    (const uint8_t *) vy + (size_t) (y + 0) * row_stride,
                    (const uint8_t *) vy + (size_t) (y + 1) * row_stride,
                    (const uint8_t *) vy + (size_t) (y + 2) * row_stride,
                    (const uint8_t *) vy + (size_t) (y + 3) * row_stride,
                };
                rq_run_tile<K, 4>(nb, sp, x, vx, yp);
            }
            const int rem = y1 - y;
            if (rem == 3) {
                float * const sp[3] = {
                    s + (size_t) (y + 0) * bs, s + (size_t) (y + 1) * bs, s + (size_t) (y + 2) * bs,
                };
                const uint8_t * const yp[3] = {
                    (const uint8_t *) vy + (size_t) (y + 0) * row_stride,
                    (const uint8_t *) vy + (size_t) (y + 1) * row_stride,
                    (const uint8_t *) vy + (size_t) (y + 2) * row_stride,
                };
                rq_run_tile<K, 3>(nb, sp, x, vx, yp);
            } else if (rem == 2) {
                float * const sp[2] = {
                    s + (size_t) (y + 0) * bs, s + (size_t) (y + 1) * bs,
                };
                const uint8_t * const yp[2] = {
                    (const uint8_t *) vy + (size_t) (y + 0) * row_stride,
                    (const uint8_t *) vy + (size_t) (y + 1) * row_stride,
                };
                rq_run_tile<K, 2>(nb, sp, x, vx, yp);
            } else if (rem == 1) {
                float * const sp[1] = { s + (size_t) y * bs };
                const uint8_t * const yp[1] = { (const uint8_t *) vy + (size_t) y * row_stride };
                rq_run_tile<K, 1>(nb, sp, x, vx, yp);
            }
        }
    }
}

// Gösterici dizisi GEMM dağıtıcısı (MUL_MAT_ID'de act4/out4 memcpy kopyasını tamamen kaldırır).
template <rq_kind K>
static void rq_gemm_ptrs_dispatch(int n, float * const * s_ptrs, const void * vx,
                                  const void * const * vy_ptrs, int m_eff, int nc) {
    assert(m_eff >= 1);
    if (m_eff == 1) {
        rq_gemv_dispatch<K>(n, s_ptrs[0], 0, vx, vy_ptrs[0], 1, nc);
        return;
    }
    const int nb     = n / rq_block_k(K);
    const int ntiles = nc / 8;
    for (int x = 0; x < ntiles; ++x) {
        int m = 0;
        for (; m + 4 <= m_eff; m += 4) {
            float * const sp[4]         = { s_ptrs[m + 0], s_ptrs[m + 1], s_ptrs[m + 2], s_ptrs[m + 3] };
            const uint8_t * const yp[4] = {
                (const uint8_t *) vy_ptrs[m + 0], (const uint8_t *) vy_ptrs[m + 1],
                (const uint8_t *) vy_ptrs[m + 2], (const uint8_t *) vy_ptrs[m + 3],
            };
            rq_run_tile<K, 4>(nb, sp, x, vx, yp);
        }
        const int rem = m_eff - m;
        if (rem == 3) {
            float * const sp[3]         = { s_ptrs[m + 0], s_ptrs[m + 1], s_ptrs[m + 2] };
            const uint8_t * const yp[3] = {
                (const uint8_t *) vy_ptrs[m + 0], (const uint8_t *) vy_ptrs[m + 1], (const uint8_t *) vy_ptrs[m + 2],
            };
            rq_run_tile<K, 3>(nb, sp, x, vx, yp);
        } else if (rem == 2) {
            float * const sp[2]         = { s_ptrs[m + 0], s_ptrs[m + 1] };
            const uint8_t * const yp[2] = { (const uint8_t *) vy_ptrs[m + 0], (const uint8_t *) vy_ptrs[m + 1] };
            rq_run_tile<K, 2>(nb, sp, x, vx, yp);
        } else if (rem == 1) {
            float * const sp[1]         = { s_ptrs[m] };
            const uint8_t * const yp[1] = { (const uint8_t *) vy_ptrs[m] };
            rq_run_tile<K, 1>(nb, sp, x, vx, yp);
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
    (void) nr;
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
            assert(n % 256 == 0);
            rq_gemv_dispatch<rq_kind::RQ2>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ3:
            assert(n % 256 == 0);
            rq_gemv_dispatch<rq_kind::RQ3>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ4:
            assert(n % 256 == 0);
            rq_gemv_dispatch<rq_kind::RQ4>(n, s, bs, vx, vy, nr, nc);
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
            assert(false && "desteklenmeyen RQ gemv tipi");
            break;
    }
}

void gemv_pair(enum ggml_type type, int n, float * s0, float * s1,
               const void * vx0, const void * vx1, const void * vy, int nc) {
    assert(nc % 8 == 0);
    switch (type) {
        case GGML_TYPE_RQ2:
            assert(n % 256 == 0);
            rq_gemv_pair_dispatch<rq_kind::RQ2>(n, s0, s1, vx0, vx1, vy, nc);
            break;
        case GGML_TYPE_RQ3:
            assert(n % 256 == 0);
            rq_gemv_pair_dispatch<rq_kind::RQ3>(n, s0, s1, vx0, vx1, vy, nc);
            break;
        case GGML_TYPE_RQ4:
            assert(n % 256 == 0);
            rq_gemv_pair_dispatch<rq_kind::RQ4>(n, s0, s1, vx0, vx1, vy, nc);
            break;
        case GGML_TYPE_RQ3P16:
            assert(n % 256 == 0);
            rq_gemv_pair_dispatch<rq_kind::RQ3P16>(n, s0, s1, vx0, vx1, vy, nc);
            break;
        case GGML_TYPE_RQFP4:
            assert(n % 64 == 0);
            rq_gemv_pair_dispatch<rq_kind::RQFP4>(n, s0, s1, vx0, vx1, vy, nc);
            break;
        default:
            gemv(type, n, s0, (size_t) nc, vx0, vy, 1, nc);
            gemv(type, n, s1, (size_t) nc, vx1, vy, 1, nc);
            break;
    }
}

void gemm(enum ggml_type type, int n, float * s, size_t bs, const void * vx,
          const void * vy, int nr, int nc) {
    assert(nc % 8 == 0);
    switch (type) {
        case GGML_TYPE_RQ2:
            assert(n % 256 == 0);
            rq_gemm_dispatch<rq_kind::RQ2>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ3:
            assert(n % 256 == 0);
            rq_gemm_dispatch<rq_kind::RQ3>(n, s, bs, vx, vy, nr, nc);
            break;
        case GGML_TYPE_RQ4:
            assert(n % 256 == 0);
            rq_gemm_dispatch<rq_kind::RQ4>(n, s, bs, vx, vy, nr, nc);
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
            assert(false && "desteklenmeyen RQ gemm tipi");
            break;
    }
}

void gemm_ptrs(enum ggml_type type, int n, float * const * s_ptrs, const void * vx,
               const void * const * vy_ptrs, int m_eff, int nc) {
    assert(nc % 8 == 0);
    switch (type) {
        case GGML_TYPE_RQ2:
            assert(n % 256 == 0);
            rq_gemm_ptrs_dispatch<rq_kind::RQ2>(n, s_ptrs, vx, vy_ptrs, m_eff, nc);
            break;
        case GGML_TYPE_RQ3:
            assert(n % 256 == 0);
            rq_gemm_ptrs_dispatch<rq_kind::RQ3>(n, s_ptrs, vx, vy_ptrs, m_eff, nc);
            break;
        case GGML_TYPE_RQ4:
            assert(n % 256 == 0);
            rq_gemm_ptrs_dispatch<rq_kind::RQ4>(n, s_ptrs, vx, vy_ptrs, m_eff, nc);
            break;
        case GGML_TYPE_RQ3P16:
            assert(n % 256 == 0);
            rq_gemm_ptrs_dispatch<rq_kind::RQ3P16>(n, s_ptrs, vx, vy_ptrs, m_eff, nc);
            break;
        case GGML_TYPE_RQFP4:
            assert(n % 64 == 0);
            rq_gemm_ptrs_dispatch<rq_kind::RQFP4>(n, s_ptrs, vx, vy_ptrs, m_eff, nc);
            break;
        case GGML_TYPE_RQ6: {
            assert(n % 256 == 0);
            const int nb = n / QK_RQ6;
            const block_q6_K * w = (const block_q6_K *) vx;
            for (int m = 0; m < m_eff; ++m) {
                const block_q8_K * a = (const block_q8_K *) vy_ptrs[m];
                for (int r = 0; r < nc; ++r) {
                    float v = 0.0f;
                    ggml_vec_dot_q6_K_q8_K(n, &v, 0, w + (size_t) r * nb, 0, a, 0, 1);
                    s_ptrs[m][r] = v;
                }
            }
            break;
        }
        case GGML_TYPE_RQ8:
            assert(n % 32 == 0);
            rq8_gemm_ptrs_rowmajor(n, s_ptrs, vx, vy_ptrs, m_eff, nc);
            break;
        default:
            assert(false && "desteklenmeyen RQ gemm_ptrs tipi");
            break;
    }
}

} // namespace rq_repack

// Non-repack ham block_rq4 (144 B/256) için saf FP32 döndürülmüş aktivasyonlu AVX2+FMA iç çarpım:
// llama_moe_cache host miss ve --no-repack yollarını skaler ters-WHT'den (ggml_vec_dot_rq4_f32)
// kurtararak ~15-30x hızlandırır ve saf FP32 hassasiyetle (nmse ~1e-13, max_abs ~1e-5) tüm
// doğruluk kapılarından sıfır sapmayla geçer.
static inline void rq4_rot_unpack_scale_min(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

#if defined(__AVX2__)
static inline float rq4_rot_hsum_f32(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
#endif

extern "C" void ggml_vec_dot_rq4_rot_f32(
        int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx,
        const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    assert(n % QK_RQ4 == 0);
    (void) nrc; (void) bs; (void) bx; (void) by;

    const block_rq4 * GGML_RESTRICT x  = (const block_rq4 *) vx;
    const float *     GGML_RESTRICT ay = (const float *) vy;
    const int nb = n / QK_RQ4;

#if defined(__AVX2__)
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d    = rq_repack::rq_half_to_float(x[i].d);
        const float dmin = rq_repack::rq_half_to_float(x[i].dmin);
        const float * yblk = ay + i * QK_RQ4;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            rq4_rot_unpack_scale_min(2 * j + 0, x[i].scales, &sc0, &m0);
            rq4_rot_unpack_scale_min(2 * j + 1, x[i].scales, &sc1, &m1);

            const __m256 vd0 = _mm256_set1_ps(d    * (float) sc0);
            const __m256 vm0 = _mm256_set1_ps(dmin * (float) m0);
            const __m256 vd1 = _mm256_set1_ps(d    * (float) sc1);
            const __m256 vm1 = _mm256_set1_ps(dmin * (float) m1);

            const uint8_t * qp = x[i].qs + j * 32;
            const float *   y0 = yblk + (2 * j + 0) * 32;
            const float *   y1 = yblk + (2 * j + 1) * 32;

            __m256 s0 = _mm256_setzero_ps(), bs0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps(), bs1 = _mm256_setzero_ps();
            for (int k = 0; k < 4; ++k) {
                const __m128i q8 = _mm_loadl_epi64((const __m128i *) (qp + k * 8));
                const __m256  w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(q8, m0f128)));
                const __m256  w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q8, 4), m0f128)));
                const __m256  a0 = _mm256_loadu_ps(y0 + k * 8);
                const __m256  a1 = _mm256_loadu_ps(y1 + k * 8);
                bs0 = _mm256_add_ps(bs0, a0);
                bs1 = _mm256_add_ps(bs1, a1);
#if defined(__FMA__)
                s0  = _mm256_fmadd_ps(w0, a0, s0);
                s1  = _mm256_fmadd_ps(w1, a1, s1);
#else
                s0  = _mm256_add_ps(s0, _mm256_mul_ps(w0, a0));
                s1  = _mm256_add_ps(s1, _mm256_mul_ps(w1, a1));
#endif
            }
#if defined(__FMA__)
            acc = _mm256_fmadd_ps(vd0, s0, _mm256_fnmadd_ps(vm0, bs0, acc));
            acc = _mm256_fmadd_ps(vd1, s1, _mm256_fnmadd_ps(vm1, bs1, acc));
#else
            acc = _mm256_add_ps(acc, _mm256_sub_ps(_mm256_mul_ps(vd0, s0), _mm256_mul_ps(vm0, bs0)));
            acc = _mm256_add_ps(acc, _mm256_sub_ps(_mm256_mul_ps(vd1, s1), _mm256_mul_ps(vm1, bs1)));
#endif
        }
    }
    *s = rq4_rot_hsum_f32(acc);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d    = rq_repack::rq_half_to_float(x[i].d);
        const float dmin = rq_repack::rq_half_to_float(x[i].dmin);
        const float * yblk = ay + i * QK_RQ4;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            rq4_rot_unpack_scale_min(2 * j + 0, x[i].scales, &sc0, &m0);
            rq4_rot_unpack_scale_min(2 * j + 1, x[i].scales, &sc1, &m1);
            const uint8_t * qp = x[i].qs + j * 32;
            const float *   y0 = yblk + (2 * j + 0) * 32;
            const float *   y1 = yblk + (2 * j + 1) * 32;
            float s0 = 0.0f, bs0 = 0.0f, s1 = 0.0f, bs1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                s0  += (float) (qp[l] & 0xF) * y0[l];
                bs0 += y0[l];
                s1  += (float) (qp[l] >> 4)  * y1[l];
                bs1 += y1[l];
            }
            sumf += (d * (float) sc0) * s0 - (dmin * (float) m0) * bs0;
            sumf += (d * (float) sc1) * s1 - (dmin * (float) m1) * bs1;
        }
    }
    *s = sumf;
#endif
}

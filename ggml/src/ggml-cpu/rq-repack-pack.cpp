// CPU repack + activation quantization for the RQ family.
// Implements the packing and activation codecs declared in rq-repack.h.

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "rq-repack.h"
#include "../ggml-quants.h"
#include "quants.h"

#include <cmath>
#include <cstring>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

extern "C" void quantize_row_q8_0_rot(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);

namespace rq_repack {
struct block_rq6_act {
    block_q8_K hi;
};
static_assert(sizeof(block_rq6_act) == sizeof(block_q8_K), "RQ6 activation size");

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static inline uint8_t rq3p16_get6(const uint8_t * s, int idx) {
    const int bit = idx * 6;
    const int byte = bit >> 3;
    const int off = bit & 7;
    uint32_t v = s[byte];
    if (byte + 1 < 24) v |= (uint32_t) s[byte + 1] << 8;
    if (byte + 2 < 24) v |= (uint32_t) s[byte + 2] << 16;
    if (byte + 3 < 24) v |= (uint32_t) s[byte + 3] << 24;
    return (uint8_t) ((v >> off) & 63);
}

// First two half values of a block: d then dmin, raw bits preserved.
static inline void read_d_dmin(const void * blk, uint16_t * d, uint16_t * dmin) {
    memcpy(d, blk, sizeof(uint16_t));
    memcpy(dmin, (const uint8_t *) blk + sizeof(uint16_t), sizeof(uint16_t));
}

static inline void read_d(const void * blk, uint16_t * d) {
    memcpy(d, blk, sizeof(uint16_t));
}

// Per-type level extraction (exact inverse of each block's quantizer packing).
struct level_rq2 {
    static inline uint8_t get(const block_rq2 & b, int i) {
        return (uint8_t) ((b.qs[i >> 2] >> (2 * (i & 3))) & 3);
    }
};

struct level_rq3 {
    static inline uint8_t get(const block_rq3 & b, int i) {
        const uint8_t lo = (b.qs[i >> 2] >> (2 * (i & 3))) & 3;
        const uint8_t hi = (b.hmask[i >> 3] >> (i & 7)) & 1;
        return (uint8_t) (lo | (hi << 2));
    }
};

struct level_rq3p16 {
    static inline uint8_t get(const block_rq3p16 & b, int i) {
        const uint8_t lo = (b.qs[i >> 2] >> (2 * (i & 3))) & 3;
        const uint8_t hi = (b.hmask[i >> 3] >> (i & 7)) & 1;
        return (uint8_t) (lo | (hi << 2));
    }
};

struct level_rq4 {
    static inline uint8_t get(const block_rq4 & b, int i) {
        const int g = i >> 6;           // 64-value group
        const int off = i & 63;
        const uint8_t byte = b.qs[g * 32 + (off & 31)];
        return (uint8_t) ((off & 32) ? (byte >> 4) : (byte & 0xF));
    }
};

// Q6_K extraction in natural K order (same mapping as dequantize_row_q6_K).
static inline uint8_t rq6_get_q(const block_rq6 & b, int i) {
    const int half = i >> 7;
    const int rem  = i & 127;
    const uint8_t * ql = b.ql + half * 64;
    const uint8_t * qh = b.qh + half * 32;
    if (rem < 32) {
        const int l = rem;
        return (uint8_t) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4));
    }
    if (rem < 64) {
        const int l = rem - 32;
        return (uint8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4));
    }
    if (rem < 96) {
        const int l = rem - 64;
        return (uint8_t) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
    }
    const int l = rem - 96;
    return (uint8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
}

// ---------------------------------------------------------------------------
// Activation codecs
// ---------------------------------------------------------------------------

static inline void get_signs(enum ggml_type type, float signs[32]) {
    if (!ggml_rq_get_signs(type, signs)) {
        for (int i = 0; i < 32; ++i) {
            signs[i] = 1.0f;
        }
    }
}

// Forward randomized Hadamard transform, identical arithmetic order to the
// reference rq*_rht_forward implementations.
static inline void rht_forward(const float * in, float * out, const float signs[32]) {
    for (int i = 0; i < 32; ++i) {
        out[i] = in[i] * signs[i];
    }
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step << 1) {
            for (int j = i; j < i + step; ++j) {
                const float a = out[j];
                const float b = out[j + step];
                out[j]        = a + b;
                out[j + step] = a - b;
            }
        }
    }
    const float norm = 1.0f / sqrtf(32.0f);
    for (int i = 0; i < 32; ++i) {
        out[i] *= norm;
    }
}

static inline int quantize_q8_value(float v, float id) {
    int q = (int) roundf(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

#if defined(__AVX2__)
static inline __m256 rq_round_away(__m256 v) {
    // Match scalar roundf() exactly: round to nearest integer, ties away from
    // zero.  floor(|v| + 0.5) is not exact: adding 0.5 in FP32 can round a
    // value just below a half-integer up to the next integer before floor().
    const __m256 t     = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 frac  = _mm256_sub_ps(v, t);
    const __m256 pos   = _mm256_cmp_ps(frac, _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    const __m256 neg   = _mm256_cmp_ps(frac, _mm256_set1_ps(-0.5f), _CMP_LE_OQ);
    const __m256 adj   = _mm256_add_ps(
        _mm256_and_ps(pos,  _mm256_set1_ps(1.0f)),
        _mm256_and_ps(neg,  _mm256_set1_ps(-1.0f)));
    return _mm256_add_ps(t, adj);
}

static inline float rq_max_abs32(const float * p) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(p +  0), absmask);
    __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(p +  8), absmask);
    __m256 m2 = _mm256_and_ps(_mm256_loadu_ps(p + 16), absmask);
    __m256 m3 = _mm256_and_ps(_mm256_loadu_ps(p + 24), absmask);
    m0 = _mm256_max_ps(m0, m1);
    m2 = _mm256_max_ps(m2, m3);
    m0 = _mm256_max_ps(m0, m2);
    __m128 lo = _mm256_castps256_ps128(m0);
    __m128 hi = _mm256_extractf128_ps(m0, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    __m128 sh = _mm_shuffle_ps(lo, lo, 1);
    lo = _mm_max_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

static inline int32_t rq_hsum_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline __m256i rq_quant8_avx2(const float * src, float id, float d, int8_t * qdst, float * residual) {
    const __m256 v = _mm256_loadu_ps(src);
    const __m256 s = _mm256_mul_ps(v, _mm256_set1_ps(id));
    const __m256 r = rq_round_away(s);
    __m256i q = _mm256_cvttps_epi32(r);
    q = _mm256_min_epi32(q, _mm256_set1_epi32(127));
    q = _mm256_max_epi32(q, _mm256_set1_epi32(-127));

    const __m128i lo = _mm256_castsi256_si128(q);
    const __m128i hi = _mm256_extracti128_si256(q, 1);
    const __m128i p16 = _mm_packs_epi32(lo, hi);
    const __m128i p8  = _mm_packs_epi16(p16, p16);
    _mm_storel_epi64((__m128i *) qdst, p8);

    if (residual != nullptr) {
        const __m256 fq = _mm256_cvtepi32_ps(q);
#if defined(__FMA__)
        const __m256 res = _mm256_fnmadd_ps(_mm256_set1_ps(d), fq, v);
#else
        const __m256 res = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_set1_ps(d), fq));
#endif
        _mm256_storeu_ps(residual, res);
    }
    return q;
}

static inline void quantize_act32_block_avx2(const float * x, act32 * out) {
    const float amax_hi = rq_max_abs32(x);
    const float d_hi = amax_hi / 127.0f;
    const float id_hi = d_hi != 0.0f ? 1.0f / d_hi : 0.0f;

    float res[32];
    __m256i sh0 = _mm256_setzero_si256();
    __m256i sh1 = _mm256_setzero_si256();

    for (int j = 0; j < 32; j += 8) {
        const __m256i q = rq_quant8_avx2(x + j, id_hi, d_hi, out->q_hi + j, res + j);
        if (j < 16) sh0 = _mm256_add_epi32(sh0, q);
        else        sh1 = _mm256_add_epi32(sh1, q);
    }

    const float amax_lo = rq_max_abs32(res);
    const float d_lo = amax_lo / 127.0f;
    const float id_lo = d_lo != 0.0f ? 1.0f / d_lo : 0.0f;

    __m256i sl0 = _mm256_setzero_si256();
    __m256i sl1 = _mm256_setzero_si256();
    for (int j = 0; j < 32; j += 8) {
        const __m256i q = rq_quant8_avx2(res + j, id_lo, d_lo, out->q_lo + j, nullptr);
        if (j < 16) sl0 = _mm256_add_epi32(sl0, q);
        else        sl1 = _mm256_add_epi32(sl1, q);
    }
    out->d_hi = d_hi;
    out->d_lo = d_lo;
    out->sum_hi[0] = rq_hsum_i32(sh0);
    out->sum_hi[1] = rq_hsum_i32(sh1);
    out->sum_lo[0] = rq_hsum_i32(sl0);
    out->sum_lo[1] = rq_hsum_i32(sl1);
}
#endif

static inline void quantize_act32_block(const float * x, act32 * out) {
#if defined(__AVX2__)
    quantize_act32_block_avx2(x, out);
    return;
#endif
    float amax_hi = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(x[j]);
        if (a > amax_hi) amax_hi = a;
    }
    const float d_hi = amax_hi / 127.0f;
    const float id_hi = d_hi != 0.0f ? 1.0f / d_hi : 0.0f;

    float res[32];
    int32_t sum_hi[2] = { 0, 0 };
    for (int j = 0; j < 32; ++j) {
        const int q = quantize_q8_value(x[j], id_hi);
        out->q_hi[j] = (int8_t) q;
        sum_hi[j >> 4] += q;
#if defined(__FMA__)
        res[j] = std::fmaf(-d_hi, (float) q, x[j]);
#else
        res[j] = x[j] - d_hi * (float) q;
#endif
    }

    float amax_lo = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(res[j]);
        if (a > amax_lo) amax_lo = a;
    }
    const float d_lo = amax_lo / 127.0f;
    const float id_lo = d_lo != 0.0f ? 1.0f / d_lo : 0.0f;

    int32_t sum_lo[2] = { 0, 0 };
    for (int j = 0; j < 32; ++j) {
        const int q = quantize_q8_value(res[j], id_lo);
        out->q_lo[j] = (int8_t) q;
        sum_lo[j >> 4] += q;
    }

    out->d_hi = d_hi;
    out->d_lo = d_lo;
    out->sum_hi[0] = sum_hi[0];
    out->sum_hi[1] = sum_hi[1];
    out->sum_lo[0] = sum_lo[0];
    out->sum_lo[1] = sum_lo[1];
}

static void quantize_act32_row_signs(const float * src, void * dst, int64_t k, const float signs[32]) {
    act32 * out = (act32 *) dst;
    const int64_t nb = k / 32;
    for (int64_t ib = 0; ib < nb; ++ib) {
        float rot[32];
        rht_forward(src + ib * 32, rot, signs);
        quantize_act32_block(rot, out + ib);
    }
}

size_t act32_row_size(int64_t k) {
    if (k <= 0 || k % 32 != 0) {
        return 0;
    }
    return (size_t) (k / 32) * sizeof(act32);
}

void quantize_act32_row(enum ggml_type type, const float * src, void * dst, int64_t k) {
    if (!src || !dst || act32_row_size(k) == 0) {
        return;
    }
    float signs[32];
    get_signs(type, signs);
    quantize_act32_row_signs(src, dst, k, signs);
}

void quantize_act32_mat4(enum ggml_type type, const float * src, void * dst, int64_t k) {
    const size_t rs = act32_row_size(k);
    if (!src || !dst || rs == 0) {
        return;
    }
    float signs[32];
    get_signs(type, signs);
    for (int r = 0; r < 4; ++r) {
        quantize_act32_row_signs(src + (int64_t) r * k, (char *) dst + (size_t) r * rs, k, signs);
    }
}

size_t act_q8k_rq6_row_size(int64_t k) {
    if (k <= 0 || k % QK_K != 0) {
        return 0;
    }
    return (size_t) (k / QK_K) * sizeof(block_rq6_act);
}

struct Rq6ActTimer {
    std::atomic<long long> ns{0};
    std::atomic<long long> calls{0};
    ~Rq6ActTimer() {
        if (std::getenv("RQ6_TIMING")) {
            std::fprintf(stderr, "[RQ6_TIMING] act calls=%lld ns=%lld\n",
                         calls.load(), ns.load());
        }
    }
};
static Rq6ActTimer g_rq6_act_timer;

static void quantize_act_q8k_rq6_row_signs(const float * src, void * dst, int64_t k, const float signs[32]) {
    auto t0 = std::chrono::steady_clock::now();
    block_rq6_act * out = (block_rq6_act *) dst;
    const int64_t nb = k / QK_K;
    for (int64_t ib = 0; ib < nb; ++ib) {
        float rot[QK_K];
        for (int j = 0; j < QK_K; j += 32) {
            rht_forward(src + ib * QK_K + j, rot + j, signs);
        }
        quantize_row_q8_K(rot, &out[ib].hi, QK_K);
    }
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
    g_rq6_act_timer.ns.fetch_add(ns, std::memory_order_relaxed);
    g_rq6_act_timer.calls.fetch_add(1, std::memory_order_relaxed);
}

void quantize_act_q8k_rq6_row(const float * src, void * dst, int64_t k) {
    if (!src || !dst || act_q8k_rq6_row_size(k) == 0) {
        return;
    }
    float signs[32];
    get_signs(GGML_TYPE_RQ6, signs);
    quantize_act_q8k_rq6_row_signs(src, dst, k, signs);
}

void quantize_act_q8k_rq6_mat4(const float * src, void * dst, int64_t k) {
    const size_t rs = act_q8k_rq6_row_size(k);
    if (!src || !dst || rs == 0) {
        return;
    }
    float signs[32];
    get_signs(GGML_TYPE_RQ6, signs);
    for (int r = 0; r < 4; ++r) {
        quantize_act_q8k_rq6_row_signs(src + (int64_t) r * k, (char *) dst + (size_t) r * rs, k, signs);
    }
}

size_t act_q8rot_row_size(int64_t k) {
    if (k <= 0 || k % QK8_0 != 0) {
        return 0;
    }
    return rq8_act_row_size(k);
}

// Rotate each 32-value block with the RQ4/RQ8 signs, then apply the exact
// CPU Q8_0 from_float quantizer to the rotated block.
static void quantize_q8rot_row_signs(const float * src, void * dst, int64_t k, const float signs[32]) {
    (void) signs;
    quantize_row_q8_0_rot(src, dst, k);
}

void quantize_q8rot_row(const float * src, void * dst, int64_t k) {
    if (!src || !dst || act_q8rot_row_size(k) == 0) {
        return;
    }
    float signs[32];
    get_signs(GGML_TYPE_RQ4, signs);
    quantize_q8rot_row_signs(src, dst, k, signs);
}

void quantize_q8rot_mat4(const float * src, void * dst, int64_t k) {
    const size_t rs = act_q8rot_row_size(k);
    if (!src || !dst || rs == 0) {
        return;
    }
    float signs[32];
    get_signs(GGML_TYPE_RQ4, signs);
    for (int r = 0; r < 4; ++r) {
        quantize_q8rot_row_signs(src + (int64_t) r * k, (char *) dst + (size_t) r * rs, k, signs);
    }
}

// ---------------------------------------------------------------------------
// Weight repack
// ---------------------------------------------------------------------------

template <typename Tile, typename Block, typename Level>
static void repack_rq234x8_tile(Tile & out, const Block * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const Block & b = src[r * nblocks];
        read_d_dmin(&b, &out.d[r], &out.dmin[r]);

        for (int g = 0; g < 8; ++g) {
            uint8_t sc, mn;
            get_scale_min_k4(g, b.scales, &sc, &mn);
            out.sc[g][r] = sc;
            out.mn[g][r] = mn;
        }

        for (int c = 0; c < 64; ++c) {
            const int i = 4 * c;
            const uint8_t l0 = Level::get(b, i + 0);
            const uint8_t l1 = Level::get(b, i + 1);
            const uint8_t l2 = Level::get(b, i + 2);
            const uint8_t l3 = Level::get(b, i + 3);
            out.qnib[c][r][0] = (uint8_t) (l0 | (l1 << 4));
            out.qnib[c][r][1] = (uint8_t) (l2 | (l3 << 4));
        }
    }
}

static void repack_rq3p16x8_tile(block_rq3p16x8 & out, const block_rq3p16 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rq3p16 & b = src[r * nblocks];
        read_d_dmin(&b, &out.d[r], &out.dmin[r]);

        for (int g = 0; g < 16; ++g) {
            out.sc[g][r] = rq3p16_get6(b.scales, g);
            out.mn[g][r] = rq3p16_get6(b.scales, 16 + g);
        }

        for (int c = 0; c < 64; ++c) {
            const int i = 4 * c;
            const uint8_t l0 = level_rq3p16::get(b, i + 0);
            const uint8_t l1 = level_rq3p16::get(b, i + 1);
            const uint8_t l2 = level_rq3p16::get(b, i + 2);
            const uint8_t l3 = level_rq3p16::get(b, i + 3);
            out.qnib[c][r][0] = (uint8_t) (l0 | (l1 << 4));
            out.qnib[c][r][1] = (uint8_t) (l2 | (l3 << 4));
        }
    }
}

static void repack_rqfp4x8_tile(block_rqfp4x8 & out, const block_rqfp4 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rqfp4 & b = src[r * nblocks];
        for (int h = 0; h < 2; ++h) {
            memcpy(&out.d[h][r], &b.d[h], sizeof(uint16_t));
            memcpy(&out.dmin[h][r], &b.dmin[h], sizeof(uint16_t));
        }

        for (int c = 0; c < 16; ++c) {
            const int i = 4 * c;
            const uint8_t l0 = (uint8_t) ((b.qs[(i + 0) >> 1] >> (((i + 0) & 1) * 4)) & 0xF);
            const uint8_t l1 = (uint8_t) ((b.qs[(i + 1) >> 1] >> (((i + 1) & 1) * 4)) & 0xF);
            const uint8_t l2 = (uint8_t) ((b.qs[(i + 2) >> 1] >> (((i + 2) & 1) * 4)) & 0xF);
            const uint8_t l3 = (uint8_t) ((b.qs[(i + 3) >> 1] >> (((i + 3) & 1) * 4)) & 0xF);
            out.qnib[c][r][0] = (uint8_t) (l0 | (l1 << 4));
            out.qnib[c][r][1] = (uint8_t) (l2 | (l3 << 4));
        }
    }
}

// RQ6 compact tile: lossless copy of 8 native block_q6_K blocks (1680 B).
static void repack_rq6x8_tile(block_rq6x8 & out, const block_rq6 * src, int64_t nblocks) {
    static_assert(sizeof(block_rq6) == RQ6_BLOCK_BYTES, "RQ6 block size");
    for (int r = 0; r < 8; ++r) {
        memcpy(out.b[r], src + (size_t) r * nblocks, sizeof(block_rq6));
    }
}

size_t alloc_size(const struct ggml_tensor * t) {
    if (!t) {
        return 0;
    }
    if (t->type == GGML_TYPE_RQ8 || t->type == GGML_TYPE_RQ6) {
        return ggml_nbytes(t);
    }
    const int64_t k = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    if (k <= 0 || nrows <= 0 || nrows % 8 != 0) {
        return ggml_nbytes(t);
    }

    int64_t block_k = 0;
    size_t  tile_bytes = 0;
    switch (t->type) {
        case GGML_TYPE_RQ2:
        case GGML_TYPE_RQ3:
        case GGML_TYPE_RQ4:
            block_k = QK_K;
            tile_bytes = sizeof(block_rq234x8);
            break;
        case GGML_TYPE_RQ3P16:
            block_k = QK_RQP16;
            tile_bytes = sizeof(block_rq3p16x8);
            break;
        case GGML_TYPE_RQFP4:
            block_k = QK_RQFP4;
            tile_bytes = sizeof(block_rqfp4x8);
            break;
        case GGML_TYPE_RQ8:
            block_k = QK_RQ8;
            tile_bytes = sizeof(block_rq8x8);
            break;
        case GGML_TYPE_RQ6:
            block_k = QK_RQ6;
            tile_bytes = sizeof(block_rq6x8);
            break;
        default:
            return ggml_nbytes(t);
    }

    if (k % block_k != 0) {
        return ggml_nbytes(t);
    }
    return (size_t) (nrows / 8) * (size_t) (k / block_k) * tile_bytes;
}

int repack_tensor(enum ggml_type type, void * dst, const void * src, int64_t nrows, int64_t k) {
    if (!dst || !src || nrows <= 0 || k <= 0 || nrows % 8 != 0) {
        return 1;
    }
    const int64_t rowtiles = nrows / 8;

    switch (type) {
        case GGML_TYPE_RQ2: {
            if (k % QK_RQ2 != 0) return 1;
            const int64_t nb = k / QK_RQ2;
            const block_rq2 * s = (const block_rq2 *) src;
            block_rq234x8 * d = (block_rq234x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq234x8_tile<block_rq234x8, block_rq2, level_rq2>(
                        d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQ3: {
            if (k % QK_RQ3 != 0) return 1;
            const int64_t nb = k / QK_RQ3;
            const block_rq3 * s = (const block_rq3 *) src;
            block_rq234x8 * d = (block_rq234x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq234x8_tile<block_rq234x8, block_rq3, level_rq3>(
                        d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQ4: {
            if (k % QK_RQ4 != 0) return 1;
            const int64_t nb = k / QK_RQ4;
            const block_rq4 * s = (const block_rq4 *) src;
            block_rq234x8 * d = (block_rq234x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq234x8_tile<block_rq234x8, block_rq4, level_rq4>(
                        d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQ3P16: {
            if (k % QK_RQP16 != 0) return 1;
            const int64_t nb = k / QK_RQP16;
            const block_rq3p16 * s = (const block_rq3p16 *) src;
            block_rq3p16x8 * d = (block_rq3p16x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq3p16x8_tile(d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQFP4: {
            if (k % QK_RQFP4 != 0) return 1;
            const int64_t nb = k / QK_RQFP4;
            const block_rqfp4 * s = (const block_rqfp4 *) src;
            block_rqfp4x8 * d = (block_rqfp4x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rqfp4x8_tile(d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQ8: {
            if (k % QK_RQ8 != 0) return 1;
            memcpy(dst, src, (size_t) nrows * (size_t) (k / QK_RQ8) * sizeof(block_q8_0));
            return 0;
        }

        case GGML_TYPE_RQ6: {
            if (k % QK_RQ6 != 0) return 1;
            const int64_t nb = k / QK_RQ6;
            memcpy(dst, src, (size_t) nrows * (size_t) nb * sizeof(block_q6_K));
            return 0;
        }
        default:
            return 1;
    }
}

} // namespace rq_repack

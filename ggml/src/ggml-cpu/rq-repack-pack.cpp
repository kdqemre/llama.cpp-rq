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

// Aktivasyon işaret yardımcıları (önbellek anahtarı ve kodlayıcılar için ortak).
int rq_sign_slot(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_RQ2:    return 0;
        case GGML_TYPE_RQ3:
        case GGML_TYPE_RQ3P16: return 1;
        case GGML_TYPE_RQ4:
        case GGML_TYPE_RQFP4:
        case GGML_TYPE_RQ8:    return 2;
        case GGML_TYPE_RQ6:    return 3;
        default:               return -1;
    }
}

void get_effective_signs(enum ggml_type type, float signs[32]) {
    if (!ggml_rq_get_signs(type, signs)) {
        for (int i = 0; i < 32; ++i) {
            signs[i] = 1.0f;
        }
    }
}

static inline void get_signs(enum ggml_type type, float signs[32]) {
    get_effective_signs(type, signs);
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
// 8 elemanlık WHT kelebeği (step=1, 2, 4): add/sub/blend ile skaler rht_forward'a bit-eşit.
static inline __m256 rq_wht8_avx2(__m256 v) {
    __m256 s = _mm256_permute_ps(v, 0xB1);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
    s = _mm256_permute_ps(v, 0x4E);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
    s = _mm256_permute2f128_ps(v, v, 0x01);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
    return v;
}

static inline __m256 rq_round_away(__m256 v) {
    // Skaler roundf() ile birebir aynı: en yakın tamsayıya, yarımları sıfırdan uzağa yuvarlar.
    const __m256 t    = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 frac = _mm256_sub_ps(v, t);
    const __m256 pos  = _mm256_cmp_ps(frac, _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    const __m256 neg  = _mm256_cmp_ps(frac, _mm256_set1_ps(-0.5f), _CMP_LE_OQ);
    const __m256 adj  = _mm256_add_ps(
        _mm256_and_ps(pos, _mm256_set1_ps(1.0f)),
        _mm256_and_ps(neg, _mm256_set1_ps(-1.0f)));
    return _mm256_add_ps(t, adj);
}

static inline float rq_max_abs_4x8(__m256 r0, __m256 r1, __m256 r2, __m256 r3) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 m0 = _mm256_max_ps(_mm256_and_ps(r0, absmask), _mm256_and_ps(r1, absmask));
    __m256 m2 = _mm256_max_ps(_mm256_and_ps(r2, absmask), _mm256_and_ps(r3, absmask));
    m0 = _mm256_max_ps(m0, m2);
    __m128 lo = _mm256_castps256_ps128(m0);
    __m128 hi = _mm256_extractf128_ps(m0, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static inline int32_t rq_hsum_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline __m256i rq_quant8_vec_avx2(__m256 v, __m256 vid, __m256i c127, __m256i cm127) {
    const __m256 r = rq_round_away(_mm256_mul_ps(v, vid));
    __m256i q = _mm256_cvttps_epi32(r);
    q = _mm256_min_epi32(q, c127);
    return _mm256_max_epi32(q, cm127);
}

static inline __m256i rq_pack_4xi32_to_i8(__m256i q0, __m256i q1, __m256i q2, __m256i q3) {
    const __m256i p01  = _mm256_packs_epi32(q0, q1);
    const __m256i p23  = _mm256_packs_epi32(q2, q3);
    const __m256i p8   = _mm256_packs_epi16(p01, p23);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    return _mm256_permutevar8x32_epi32(p8, perm);
}

// Kaynaştırılmış AVX2 WHT-32 + iki bileşenli act32 nicemleyici (sıfır yığın geçişi).
// Normalizasyon (1/sqrt(32)) kelebeklerden SONRA uygulanarak skaler referansla 0-ULP eşitlik korunur.
static inline void quantize_act32_block_fused_avx2(
        const float * GGML_RESTRICT src,
        __m256 s0, __m256 s1, __m256 s2, __m256 s3,
        __m256 vnorm,
        act32 * GGML_RESTRICT out) {
    __m256 v0 = rq_wht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(src +  0), s0));
    __m256 v1 = rq_wht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(src +  8), s1));
    __m256 v2 = rq_wht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(src + 16), s2));
    __m256 v3 = rq_wht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(src + 24), s3));

    const __m256 w0 = _mm256_add_ps(v0, v1);
    const __m256 w1 = _mm256_sub_ps(v0, v1);
    const __m256 w2 = _mm256_add_ps(v2, v3);
    const __m256 w3 = _mm256_sub_ps(v2, v3);

    __m256 r0 = _mm256_mul_ps(_mm256_add_ps(w0, w2), vnorm);
    __m256 r1 = _mm256_mul_ps(_mm256_add_ps(w1, w3), vnorm);
    __m256 r2 = _mm256_mul_ps(_mm256_sub_ps(w0, w2), vnorm);
    __m256 r3 = _mm256_mul_ps(_mm256_sub_ps(w1, w3), vnorm);

    const float amax_hi = rq_max_abs_4x8(r0, r1, r2, r3);
    const float d_hi    = amax_hi / 127.0f;
    const float id_hi   = d_hi != 0.0f ? 1.0f / d_hi : 0.0f;
    const __m256 vid_hi = _mm256_set1_ps(id_hi);
    const __m256 vd_hi  = _mm256_set1_ps(d_hi);
    const __m256i c127  = _mm256_set1_epi32(127);
    const __m256i cm127 = _mm256_set1_epi32(-127);

    const __m256i qh0 = rq_quant8_vec_avx2(r0, vid_hi, c127, cm127);
    const __m256i qh1 = rq_quant8_vec_avx2(r1, vid_hi, c127, cm127);
    const __m256i qh2 = rq_quant8_vec_avx2(r2, vid_hi, c127, cm127);
    const __m256i qh3 = rq_quant8_vec_avx2(r3, vid_hi, c127, cm127);
    _mm256_storeu_si256((__m256i *) out->q_hi, rq_pack_4xi32_to_i8(qh0, qh1, qh2, qh3));

    const int32_t sum_hi0 = rq_hsum_i32(_mm256_add_epi32(qh0, qh1));
    const int32_t sum_hi1 = rq_hsum_i32(_mm256_add_epi32(qh2, qh3));

#if defined(__FMA__)
    r0 = _mm256_fnmadd_ps(vd_hi, _mm256_cvtepi32_ps(qh0), r0);
    r1 = _mm256_fnmadd_ps(vd_hi, _mm256_cvtepi32_ps(qh1), r1);
    r2 = _mm256_fnmadd_ps(vd_hi, _mm256_cvtepi32_ps(qh2), r2);
    r3 = _mm256_fnmadd_ps(vd_hi, _mm256_cvtepi32_ps(qh3), r3);
#else
    r0 = _mm256_sub_ps(r0, _mm256_mul_ps(vd_hi, _mm256_cvtepi32_ps(qh0)));
    r1 = _mm256_sub_ps(r1, _mm256_mul_ps(vd_hi, _mm256_cvtepi32_ps(qh1)));
    r2 = _mm256_sub_ps(r2, _mm256_mul_ps(vd_hi, _mm256_cvtepi32_ps(qh2)));
    r3 = _mm256_sub_ps(r3, _mm256_mul_ps(vd_hi, _mm256_cvtepi32_ps(qh3)));
#endif

    const float amax_lo = rq_max_abs_4x8(r0, r1, r2, r3);
    const float d_lo    = amax_lo / 127.0f;
    const float id_lo   = d_lo != 0.0f ? 1.0f / d_lo : 0.0f;
    const __m256 vid_lo = _mm256_set1_ps(id_lo);

    const __m256i ql0 = rq_quant8_vec_avx2(r0, vid_lo, c127, cm127);
    const __m256i ql1 = rq_quant8_vec_avx2(r1, vid_lo, c127, cm127);
    const __m256i ql2 = rq_quant8_vec_avx2(r2, vid_lo, c127, cm127);
    const __m256i ql3 = rq_quant8_vec_avx2(r3, vid_lo, c127, cm127);
    _mm256_storeu_si256((__m256i *) out->q_lo, rq_pack_4xi32_to_i8(ql0, ql1, ql2, ql3));

    const int32_t sum_lo0 = rq_hsum_i32(_mm256_add_epi32(ql0, ql1));
    const int32_t sum_lo1 = rq_hsum_i32(_mm256_add_epi32(ql2, ql3));

    out->d_hi         = d_hi;
    out->d_lo         = d_lo;
    out->bsum_half[0] = d_hi * (float) sum_hi0 + d_lo * (float) sum_lo0;
    out->bsum_half[1] = d_hi * (float) sum_hi1 + d_lo * (float) sum_lo1;
    out->bsum_full    = d_hi * (float) (sum_hi0 + sum_hi1) + d_lo * (float) (sum_lo0 + sum_lo1);
    out->_pad         = 0.0f;
}
#endif

static inline void quantize_act32_block(const float * x, act32 * out) {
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

    out->d_hi         = d_hi;
    out->d_lo         = d_lo;
    out->bsum_half[0] = d_hi * (float) sum_hi[0] + d_lo * (float) sum_lo[0];
    out->bsum_half[1] = d_hi * (float) sum_hi[1] + d_lo * (float) sum_lo[1];
    out->bsum_full    = d_hi * (float) (sum_hi[0] + sum_hi[1]) + d_lo * (float) (sum_lo[0] + sum_lo[1]);
    out->_pad         = 0.0f;
}

static void quantize_act32_blocks_signs(const float * src, act32 * out, int64_t ib_start, int64_t ib_end, const float signs[32]) {
#if defined(__AVX2__)
    const __m256 s0    = _mm256_loadu_ps(signs +  0);
    const __m256 s1    = _mm256_loadu_ps(signs +  8);
    const __m256 s2    = _mm256_loadu_ps(signs + 16);
    const __m256 s3    = _mm256_loadu_ps(signs + 24);
    const __m256 vnorm = _mm256_set1_ps(1.0f / sqrtf(32.0f));
    for (int64_t ib = ib_start; ib < ib_end; ++ib) {
        quantize_act32_block_fused_avx2(src + ib * 32, s0, s1, s2, s3, vnorm, out + ib);
    }
#else
    for (int64_t ib = ib_start; ib < ib_end; ++ib) {
        float rot[32];
        rht_forward(src + ib * 32, rot, signs);
        quantize_act32_block(rot, out + ib);
    }
#endif
}

static void quantize_act32_row_signs(const float * src, void * dst, int64_t k, const float signs[32]) {
    quantize_act32_blocks_signs(src, (act32 *) dst, 0, k / 32, signs);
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

void quantize_act32_blocks(enum ggml_type type, const float * src, void * dst, int64_t ib_start, int64_t ib_end) {
    if (!src || !dst || ib_start >= ib_end) {
        return;
    }
    float signs[32];
    get_signs(type, signs);
    quantize_act32_blocks_signs(src, (act32 *) dst, ib_start, ib_end, signs);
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

void quantize_q8rot_blocks(const float * src, void * dst, int64_t ib_start, int64_t ib_end) {
    if (!src || !dst || ib_start >= ib_end) {
        return;
    }
    quantize_row_q8_0_rot(src + ib_start * QK8_0,
                          (char *) dst + (size_t) ib_start * sizeof(rq8_act_block),
                          (ib_end - ib_start) * QK8_0);
}

// ---------------------------------------------------------------------------
// Kompakt ağırlık yeniden paketleyicileri (kayıpsız düzen dönüşümü)
// ---------------------------------------------------------------------------

// RQ2 kompakt karosu (672 B): her 32-K alt-grup 2x32B pakette (4 ardışık 4-K dilimi / bayt).
static void repack_rq2x8_tile(block_rq2x8 & out, const block_rq2 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rq2 & b = src[r * nblocks];
        read_d_dmin(&b, &out.d[r], &out.dmin[r]);

        for (int g = 0; g < 8; ++g) {
            uint8_t sc, mn;
            get_scale_min_k4(g, b.scales, &sc, &mn);
            out.sc[g][r] = sc;
            out.mn[g][r] = mn;

            for (int p = 0; p < 2; ++p) {
                const int base = g * 32 + p * 16;
                for (int i = 0; i < 4; ++i) {
                    const uint8_t l0 = level_rq2::get(b, base +  0 + i);
                    const uint8_t l1 = level_rq2::get(b, base +  4 + i);
                    const uint8_t l2 = level_rq2::get(b, base +  8 + i);
                    const uint8_t l3 = level_rq2::get(b, base + 12 + i);
                    out.q2[g * 2 + p][r][i] = (uint8_t) (l0 | (l1 << 2) | (l2 << 4) | (l3 << 6));
                }
            }
        }
    }
}

// RQ3 kompakt bit-dilimli karo (928 B): qlo (düşük 2 bit) + qhi (dilim c -> bit c).
static void repack_rq3x8_tile(block_rq3x8 & out, const block_rq3 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rq3 & b = src[r * nblocks];
        read_d_dmin(&b, &out.d[r], &out.dmin[r]);

        for (int g = 0; g < 8; ++g) {
            uint8_t sc, mn;
            get_scale_min_k4(g, b.scales, &sc, &mn);
            out.sc[g][r] = sc;
            out.mn[g][r] = mn;

            for (int i = 0; i < 4; ++i) {
                uint8_t hmask = 0;
                for (int p = 0; p < 2; ++p) {
                    const int base = g * 32 + p * 16;
                    const uint8_t v0 = level_rq3::get(b, base +  0 + i);
                    const uint8_t v1 = level_rq3::get(b, base +  4 + i);
                    const uint8_t v2 = level_rq3::get(b, base +  8 + i);
                    const uint8_t v3 = level_rq3::get(b, base + 12 + i);
                    out.qlo[g][p][r][i] = (uint8_t) ((v0 & 3) | ((v1 & 3) << 2) | ((v2 & 3) << 4) | ((v3 & 3) << 6));
                    hmask |= (uint8_t) (((v0 >> 2) & 1) << (p * 4 + 0));
                    hmask |= (uint8_t) (((v1 >> 2) & 1) << (p * 4 + 1));
                    hmask |= (uint8_t) (((v2 >> 2) & 1) << (p * 4 + 2));
                    hmask |= (uint8_t) (((v3 >> 2) & 1) << (p * 4 + 3));
                }
                out.qhi[g][r][i] = hmask;
            }
        }
    }
}

// RQ4 32B çift-dilimli karo (1184 B): qnib32[p] düşük nibble = dilim 2p, yüksek nibble = dilim 2p+1.
static void repack_rq4x8_tile(block_rq4x8 & out, const block_rq4 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rq4 & b = src[r * nblocks];
        read_d_dmin(&b, &out.d[r], &out.dmin[r]);

        for (int g = 0; g < 8; ++g) {
            uint8_t sc, mn;
            get_scale_min_k4(g, b.scales, &sc, &mn);
            out.sc[g][r] = sc;
            out.mn[g][r] = mn;
        }

        for (int p = 0; p < 32; ++p) {
            const int i0 = 8 * p;
            for (int i = 0; i < 4; ++i) {
                const uint8_t lo = level_rq4::get(b, i0 + i);
                const uint8_t hi = level_rq4::get(b, i0 + 4 + i);
                out.qnib32[p][r][i] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
}

// RQ3P16 kompakt bit-dilimli karo (1056 B): 16 ölçek/taban + 32-K alt-grup başına qlo/qhi.
static void repack_rq3p16x8_tile(block_rq3p16x8 & out, const block_rq3p16 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rq3p16 & b = src[r * nblocks];
        read_d_dmin(&b, &out.d[r], &out.dmin[r]);

        for (int g = 0; g < 16; ++g) {
            out.sc[g][r] = rq3p16_get6(b.scales, g);
            out.mn[g][r] = rq3p16_get6(b.scales, 16 + g);
        }

        for (int g = 0; g < 8; ++g) {
            for (int i = 0; i < 4; ++i) {
                uint8_t hmask = 0;
                for (int p = 0; p < 2; ++p) {
                    const int base = g * 32 + p * 16;
                    const uint8_t v0 = level_rq3p16::get(b, base +  0 + i);
                    const uint8_t v1 = level_rq3p16::get(b, base +  4 + i);
                    const uint8_t v2 = level_rq3p16::get(b, base +  8 + i);
                    const uint8_t v3 = level_rq3p16::get(b, base + 12 + i);
                    out.qlo[g][p][r][i] = (uint8_t) ((v0 & 3) | ((v1 & 3) << 2) | ((v2 & 3) << 4) | ((v3 & 3) << 6));
                    hmask |= (uint8_t) (((v0 >> 2) & 1) << (p * 4 + 0));
                    hmask |= (uint8_t) (((v1 >> 2) & 1) << (p * 4 + 1));
                    hmask |= (uint8_t) (((v2 >> 2) & 1) << (p * 4 + 2));
                    hmask |= (uint8_t) (((v3 >> 2) & 1) << (p * 4 + 3));
                }
                out.qhi[g][r][i] = hmask;
            }
        }
    }
}

// RQFP4 32B çift-dilimli karo (320 B): qnib32[p] düşük nibble = dilim 2p, yüksek nibble = dilim 2p+1.
static void repack_rqfp4x8_tile(block_rqfp4x8 & out, const block_rqfp4 * src, int64_t nblocks) {
    for (int r = 0; r < 8; ++r) {
        const block_rqfp4 & b = src[r * nblocks];
        for (int h = 0; h < 2; ++h) {
            memcpy(&out.d[h][r], &b.d[h], sizeof(uint16_t));
            memcpy(&out.dmin[h][r], &b.dmin[h], sizeof(uint16_t));
        }

        for (int p = 0; p < 8; ++p) {
            const int i0 = 8 * p;
            for (int i = 0; i < 4; ++i) {
                const int idx0 = i0 + i;
                const int idx1 = i0 + 4 + i;
                const uint8_t lo = (uint8_t) ((b.qs[idx0 >> 1] >> ((idx0 & 1) * 4)) & 0xF);
                const uint8_t hi = (uint8_t) ((b.qs[idx1 >> 1] >> ((idx1 & 1) * 4)) & 0xF);
                out.qnib32[p][r][i] = (uint8_t) (lo | (hi << 4));
            }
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
            block_k = QK_K;
            tile_bytes = sizeof(block_rq2x8);
            break;
        case GGML_TYPE_RQ3:
            block_k = QK_K;
            tile_bytes = sizeof(block_rq3x8);
            break;
        case GGML_TYPE_RQ4:
            block_k = QK_K;
            tile_bytes = sizeof(block_rq4x8);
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
            block_rq2x8 * d = (block_rq2x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq2x8_tile(d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQ3: {
            if (k % QK_RQ3 != 0) return 1;
            const int64_t nb = k / QK_RQ3;
            const block_rq3 * s = (const block_rq3 *) src;
            block_rq3x8 * d = (block_rq3x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq3x8_tile(d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
                }
            }
            return 0;
        }
        case GGML_TYPE_RQ4: {
            if (k % QK_RQ4 != 0) return 1;
            const int64_t nb = k / QK_RQ4;
            const block_rq4 * s = (const block_rq4 *) src;
            block_rq4x8 * d = (block_rq4x8 *) dst;
#pragma omp parallel for schedule(static)
            for (int64_t rt = 0; rt < rowtiles; ++rt) {
                for (int64_t kb = 0; kb < nb; ++kb) {
                    repack_rq4x8_tile(d[rt * nb + kb], s + rt * 8 * nb + kb, nb);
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

// C köprüsü: non-repack RQ4 CPU yolu (llama_moe_cache host miss / --no-repack / mmap) için
// saf FP32 AVX2 WHT-32 aktivasyon döndürmesi (0 nicemleme hatası, 0 yığın geçişi).
extern "C" void ggml_rq4_rotate_f32_row(const float * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % 32 == 0);
    float signs[32];
    rq_repack::get_effective_signs(GGML_TYPE_RQ4, signs);
    const int64_t nb = k / 32;
#if defined(__AVX2__)
    const __m256 s0    = _mm256_loadu_ps(signs +  0);
    const __m256 s1    = _mm256_loadu_ps(signs +  8);
    const __m256 s2    = _mm256_loadu_ps(signs + 16);
    const __m256 s3    = _mm256_loadu_ps(signs + 24);
    const __m256 vnorm = _mm256_set1_ps(1.0f / sqrtf(32.0f));
    auto wht8 = [](__m256 v) -> __m256 {
        __m256 s = _mm256_permute_ps(v, 0xB1);
        v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
        s = _mm256_permute_ps(v, 0x4E);
        v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
        s = _mm256_permute2f128_ps(v, v, 0x01);
        v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
        return v;
    };
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        float *       yb = y + ib * 32;
        __m256 v0 = wht8(_mm256_mul_ps(_mm256_loadu_ps(xb +  0), s0));
        __m256 v1 = wht8(_mm256_mul_ps(_mm256_loadu_ps(xb +  8), s1));
        __m256 v2 = wht8(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), s2));
        __m256 v3 = wht8(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), s3));
        const __m256 w0 = _mm256_add_ps(v0, v1);
        const __m256 w1 = _mm256_sub_ps(v0, v1);
        const __m256 w2 = _mm256_add_ps(v2, v3);
        const __m256 w3 = _mm256_sub_ps(v2, v3);
        _mm256_storeu_ps(yb +  0, _mm256_mul_ps(_mm256_add_ps(w0, w2), vnorm));
        _mm256_storeu_ps(yb +  8, _mm256_mul_ps(_mm256_add_ps(w1, w3), vnorm));
        _mm256_storeu_ps(yb + 16, _mm256_mul_ps(_mm256_sub_ps(w0, w2), vnorm));
        _mm256_storeu_ps(yb + 24, _mm256_mul_ps(_mm256_sub_ps(w1, w3), vnorm));
    }
#else
    const float nrm = 1.0f / sqrtf(32.0f);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        float *       yb = y + ib * 32;
        for (int i = 0; i < 32; ++i) yb[i] = xb[i] * signs[i];
        for (int step = 1; step < 32; step <<= 1) {
            for (int i = 0; i < 32; i += step << 1) {
                for (int j = 0; j < step; ++j) {
                    const float a = yb[i + j], b = yb[i + j + step];
                    yb[i + j] = a + b; yb[i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < 32; ++i) yb[i] *= nrm;
    }
#endif
}

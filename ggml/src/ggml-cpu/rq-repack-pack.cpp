// CPU repack + activation quantization for the RQ family.
// Implements the packing and activation codecs declared in rq-repack.h.

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "rq-repack.h"

#include <cmath>
#include <cstring>

extern "C" void quantize_row_q8_0_rot(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);

namespace rq_repack {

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
        res[j] = x[j] - d_hi * (float) q;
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

size_t alloc_size(const struct ggml_tensor * t) {
    if (!t) {
        return 0;
    }
    if (t->type == GGML_TYPE_RQ8) {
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
        default:
            return 1;
    }
}

} // namespace rq_repack

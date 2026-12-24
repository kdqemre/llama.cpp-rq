#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

// CPU repack + AVX-VNNI support for the RQ family.
// Weight layouts are lossless re-orderings of RQ blocks; activation is a
// two-component rotated Q8 representation for RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ6 and
// the original rotated Q8_0 representation for RQ8.

namespace rq_repack {

// Per 32-value rotated activation block: hi/lo int8 components + per-16 sums.
struct alignas(8) act32 {
    float   d_hi;
    float   d_lo;
    int8_t  q_hi[32];
    int8_t  q_lo[32];
    int32_t sum_hi[2];
    int32_t sum_lo[2];
};
static_assert(sizeof(act32) == 88, "act32 must be 88 bytes");

// Shared 8-row x 256-weight nibble-packed layout for RQ2/RQ3/RQ4.
struct block_rq234x8 {
    uint8_t  qnib[64][8][2]; // 4-K nibble chunks: byte0=(L0,L1), byte1=(L2,L3)
    uint8_t  sc[8][8];       // per-32 group, per-row 6-bit scale expanded to byte
    uint8_t  mn[8][8];       // per-32 group, per-row 6-bit min expanded to byte
    uint16_t d[8];           // raw FP16
    uint16_t dmin[8];        // raw FP16
};
static_assert(sizeof(block_rq234x8) == 1184, "block_rq234x8 size");

// 8-row x 256-weight layout for RQ3P16 (16 per-16 scale/min groups).
struct block_rq3p16x8 {
    uint8_t  qnib[64][8][2];
    uint8_t  sc[16][8];
    uint8_t  mn[16][8];
    uint16_t d[8];
    uint16_t dmin[8];
};
static_assert(sizeof(block_rq3p16x8) == 1312, "block_rq3p16x8 size");

// 8-row x 64-weight layout for RQFP4 (two 32-groups per block).
struct block_rqfp4x8 {
    uint8_t  qnib[16][8][2];
    uint16_t d[2][8];
    uint16_t dmin[2][8];
};
static_assert(sizeof(block_rqfp4x8) == 320, "block_rqfp4x8 size");

// RQ6 stays in the native compact block_q6_K layout (8 x 210 B = 1680 B per
// 8-row x 256-weight tile), matching Q6_K's storage footprint. The bytes are
// copied losslessly; activation rotation/quantization is handled separately.
static constexpr size_t RQ6_BLOCK_BYTES = 210;
struct alignas(16) block_rq6x8 {
    uint8_t b[8][RQ6_BLOCK_BYTES];
};
static_assert(sizeof(block_rq6x8) == 1680, "block_rq6x8 size");

// 8-row x 32-weight layout for RQ8 (Q8_0 weights with +128 biased bytes).
struct block_rq8x8 {
    uint16_t d[8];
    uint8_t  q[8][8][4]; // 8 chunks of 4 K, 8 rows, 4 bytes (unsigned q_w + 128)
};
static_assert(sizeof(block_rq8x8) == 272, "block_rq8x8 size");

// RQ8 activation block mirrors block_q8_0 (34 B); weights and activations
// are both signed int8 and use the AVX2/VNNI signed-dot sign trick.
struct rq8_act_block {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(rq8_act_block) == 34, "rq8_act_block size");

inline size_t rq8_act_row_size(int64_t k) {
    return (size_t) (k / 32) * sizeof(rq8_act_block);
}

// Distinct tags for the repack template specializations.
struct rq2x8_tag {};
struct rq3x8_tag {};
struct rq4x8_tag {};
struct rq3p16x8_tag {};
struct rqfp4x8_tag {};
struct rq8x8_tag {};
struct rq6x8_tag {};

// Activation codecs.
size_t act32_row_size(int64_t k);
void quantize_act32_row(enum ggml_type type, const float * src, void * dst, int64_t k);
void quantize_act32_mat4(enum ggml_type type, const float * src, void * dst, int64_t k);

size_t act_q8rot_row_size(int64_t k);
void quantize_q8rot_row(const float * src, void * dst, int64_t k);
void quantize_q8rot_mat4(const float * src, void * dst, int64_t k);

// Weight repack / allocation.
inline size_t packed_tile_bytes(enum ggml_type type, int64_t k) {
    switch (type) {
        case GGML_TYPE_RQ2:
        case GGML_TYPE_RQ3:
        case GGML_TYPE_RQ4:  return (size_t) (k / 256) * sizeof(block_rq234x8);
        case GGML_TYPE_RQ3P16:return (size_t) (k / 256) * sizeof(block_rq3p16x8);
        case GGML_TYPE_RQFP4: return (size_t) (k / 64)  * sizeof(block_rqfp4x8);
        case GGML_TYPE_RQ8:   return (size_t) (k / 32)  * sizeof(block_rq8x8);
        case GGML_TYPE_RQ6:   return (size_t) (k / 256) * sizeof(block_rq6x8);
        default:              return 0;
    }
}

// RQ6 activation codec: rotated two-component Q8_K (hi + residual).
size_t act_q8k_rq6_row_size(int64_t k);
void quantize_act_q8k_rq6_row(const float * src, void * dst, int64_t k);
void quantize_act_q8k_rq6_mat4(const float * src, void * dst, int64_t k);

struct act_q8k_rq6_policy {
    static constexpr int max_chunk_rows = 0;
    static size_t row_size(int64_t k) { return act_q8k_rq6_row_size(k); }
    static void from_float(const float * x, void * y, int64_t k) {
        quantize_act_q8k_rq6_row(x, y, k);
    }
    static void quantize_mat4(const float * x, void * y, int64_t k) {
        quantize_act_q8k_rq6_mat4(x, y, k);
    }
    static size_t row_offset(int64_t k, int64_t, int64_t row_start) {
        return (size_t) (row_start / 8) * packed_tile_bytes(GGML_TYPE_RQ6, k);
    }
    static size_t batch_offset(int64_t k, int64_t slice_rows, int64_t, int64_t slice_index) {
        return (size_t) (((int64_t) slice_index * slice_rows) / 8) * packed_tile_bytes(GGML_TYPE_RQ6, k);
    }
};
size_t alloc_size(const struct ggml_tensor * t);
int repack_tensor(enum ggml_type type, void * dst, const void * src, int64_t nrows, int64_t k);

// GEMV/GEMM dispatchers. vx is tile-major packed weights, vy is row-major
// activation (act32 for RQ2/3/3P16/4/RQFP4; rq8_act_block for RQ8).
// gemv: s[x*8+j]; gemm: s[(row)*bs + x*8+j].
void gemv(enum ggml_type type, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void gemm(enum ggml_type type, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

template <enum ggml_type TYPE>
struct act32_policy {
    static constexpr int max_chunk_rows = 0;
    static size_t row_size(int64_t k) { return act32_row_size(k); }
    static void from_float(const float * x, void * y, int64_t k) { quantize_act32_row(TYPE, x, y, k); }
    static void quantize_mat4(const float * x, void * y, int64_t k) { quantize_act32_mat4(TYPE, x, y, k); }
    static size_t row_offset(int64_t k, int64_t, int64_t row_start) {
        return (size_t) (row_start / 8) * packed_tile_bytes(TYPE, k);
    }
    static size_t batch_offset(int64_t k, int64_t slice_rows, int64_t, int64_t slice_index) {
        return (size_t) (((int64_t) slice_index * slice_rows) / 8) * packed_tile_bytes(TYPE, k);
    }
};

struct act_rq8_policy {
    static constexpr int max_chunk_rows = 64;
    static size_t row_size(int64_t k) { return act_q8rot_row_size(k); }
    static void from_float(const float * x, void * y, int64_t k) { quantize_q8rot_row(x, y, k); }
    static void quantize_mat4(const float * x, void * y, int64_t k) { quantize_q8rot_mat4(x, y, k); }
    static size_t row_offset(int64_t, int64_t nb, int64_t row_start) {
        return (size_t) row_start * nb;
    }
    static size_t batch_offset(int64_t, int64_t, int64_t nb02, int64_t slice_index) {
        return (size_t) slice_index * nb02;
    }
};

} // namespace rq_repack

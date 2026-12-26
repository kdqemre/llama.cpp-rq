#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

// CPU repack + AVX-VNNI support for the RQ family.
// Weight layouts are lossless re-orderings of RQ blocks; activation is a
// two-component rotated Q8 representation for RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ6 and
// the original rotated Q8_0 representation for RQ8.

namespace rq_repack {

// 32 elemanlık döndürülmüş aktivasyon bloğu: hi/lo int8 bileşenleri ve
// nicemleme sırasında bir kez hesaplanan bsum değerleri (iç döngüde tekrar hesaplanmaz).
struct alignas(8) act32 {
    float  d_hi;
    float  d_lo;
    int8_t q_hi[32];
    int8_t q_lo[32];
    float  bsum_half[2]; // 16'lı yarı-bloklar için: d_hi*sum_hi[h] + d_lo*sum_lo[h] (RQ3P16)
    float  bsum_full;    // 32'li tam blok için: d_hi*(sum_hi[0]+sum_hi[1]) + d_lo*(sum_lo[0]+sum_lo[1])
    float  _pad;
};
static_assert(sizeof(act32) == 88, "act32 88 bayt olmalidir");

// RQ2 için kompakt 8-satır x 256-ağırlık karosu (672 B; eski 1184 B'ye göre -%43.2 RAM/DDR5).
// Her 32-K alt-grubunda 2 paket (p=0,1); her 32B paket 4 ardışık 4-K dilimini 2-bit şeritlerde tutar.
struct block_rq2x8 {
    uint8_t  q2[16][8][4];   // [g*2 + p][r][i]: l0 | (l1<<2) | (l2<<4) | (l3<<6)
    uint8_t  sc[8][8];       // 32'li alt-grup, satır başına 6-bit ölçek
    uint8_t  mn[8][8];       // 32'li alt-grup, satır başına 6-bit taban (min)
    uint16_t d[8];           // ham FP16
    uint16_t dmin[8];        // ham FP16
};
static_assert(sizeof(block_rq2x8) == 672, "block_rq2x8 boyutu");

// RQ3 için kompakt 8-satır x 256-ağırlık bit-dilimli karo (928 B; eski 1184 B'ye göre -%21.6 RAM/DDR5).
// qlo: her 32-K alt-grup için 2x32B düşük 2 bit; qhi: 1x32B üst 1 bit (c=0..7 dilim biti).
struct block_rq3x8 {
    uint8_t  qlo[8][2][8][4]; // [g][p][r][i]: 4 ardışık dilimin düşük 2 biti
    uint8_t  qhi[8][8][4];    // [g][r][i]: bit c = (g alt-grubundaki c diliminin 3. biti)
    uint8_t  sc[8][8];
    uint8_t  mn[8][8];
    uint16_t d[8];
    uint16_t dmin[8];
};
static_assert(sizeof(block_rq3x8) == 928, "block_rq3x8 boyutu");

// RQ4 için 32B çift-dilimli 8-satır x 256-ağırlık karosu (1184 B; 1 load -> 2 dilim, 1.5 op/dilim).
// qnib32[p][r][i]: düşük nibble = dilim 2*p, yüksek nibble = dilim 2*p + 1.
struct block_rq4x8 {
    uint8_t  qnib32[32][8][4];
    uint8_t  sc[8][8];
    uint8_t  mn[8][8];
    uint16_t d[8];
    uint16_t dmin[8];
};
static_assert(sizeof(block_rq4x8) == 1184, "block_rq4x8 boyutu");

// RQ3P16 için kompakt 8-satır x 256-ağırlık bit-dilimli karo (1056 B; eski 1312 B'ye göre -%19.5 RAM/DDR5).
// 16 adet 16-elemanlı ölçek/taban grubu; her 32-K alt-grubunun half=0 -> qlo[g32][0] + qhi bit 0..3,
// half=1 -> qlo[g32][1] + qhi bit 4..7.
struct block_rq3p16x8 {
    uint8_t  qlo[8][2][8][4];
    uint8_t  qhi[8][8][4];
    uint8_t  sc[16][8];
    uint8_t  mn[16][8];
    uint16_t d[8];
    uint16_t dmin[8];
};
static_assert(sizeof(block_rq3p16x8) == 1056, "block_rq3p16x8 boyutu");

// RQFP4 için 32B çift-dilimli 8-satır x 64-ağırlık karosu (320 B, 0 şişme).
struct block_rqfp4x8 {
    uint8_t  qnib32[8][8][4]; // [h*4 + p][r][i]: düşük nibble = dilim 2*p, yüksek = 2*p + 1
    uint16_t d[2][8];
    uint16_t dmin[2][8];
};
static_assert(sizeof(block_rqfp4x8) == 320, "block_rqfp4x8 boyutu");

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

// Aktivasyon kodlayıcıları ve işaret yuvası yardımcıları.
int  rq_sign_slot(enum ggml_type type);
void get_effective_signs(enum ggml_type type, float signs[32]);

size_t act32_row_size(int64_t k);
void quantize_act32_row(enum ggml_type type, const float * src, void * dst, int64_t k);
void quantize_act32_mat4(enum ggml_type type, const float * src, void * dst, int64_t k);
// Paralel decode aktivasyon nicemlemesi için [ib_start, ib_end) 32'lik blok aralığını işler.
void quantize_act32_blocks(enum ggml_type type, const float * src, void * dst, int64_t ib_start, int64_t ib_end);

size_t act_q8rot_row_size(int64_t k);
void quantize_q8rot_row(const float * src, void * dst, int64_t k);
void quantize_q8rot_mat4(const float * src, void * dst, int64_t k);
void quantize_q8rot_blocks(const float * src, void * dst, int64_t ib_start, int64_t ib_end);

// Ağırlık yeniden paketleme / bellek ayırma boyutları.
inline size_t packed_tile_bytes(enum ggml_type type, int64_t k) {
    switch (type) {
        case GGML_TYPE_RQ2:    return (size_t) (k / 256) * sizeof(block_rq2x8);
        case GGML_TYPE_RQ3:    return (size_t) (k / 256) * sizeof(block_rq3x8);
        case GGML_TYPE_RQ4:    return (size_t) (k / 256) * sizeof(block_rq4x8);
        case GGML_TYPE_RQ3P16: return (size_t) (k / 256) * sizeof(block_rq3p16x8);
        case GGML_TYPE_RQFP4:  return (size_t) (k / 64)  * sizeof(block_rqfp4x8);
        case GGML_TYPE_RQ8:    return (size_t) (k / 32)  * sizeof(block_rq8x8);
        case GGML_TYPE_RQ6:    return (size_t) (k / 256) * sizeof(block_rq6x8);
        default:               return 0;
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

// GEMV/GEMM dağıtıcıları. vx karo-büyük paketlenmiş ağırlıklar, vy satır-büyük aktivasyonlardır.
// gemv: s[x*8+j]; gemm: s[(row)*bs + x*8+j];
// gemv_pair: aynı vy (act32) ile iki bağımsız ağırlık matrisini (ör. gate + up) tek geçişte hesaplar.
// gemm_ptrs: MUL_MAT_ID için sıfır-kopya (act4/out4 memcpy'siz) gösterici dizisi GEMM'i.
void gemv(enum ggml_type type, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void gemv_pair(enum ggml_type type, int n, float * s0, float * s1, const void * vx0, const void * vx1, const void * vy, int nc);
void gemm(enum ggml_type type, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void gemm_ptrs(enum ggml_type type, int n, float * const * s_ptrs, const void * vx, const void * const * vy_ptrs, int m_eff, int nc);

template <enum ggml_type TYPE>
struct act32_policy {
    static constexpr int  max_chunk_rows    = 0;
    static constexpr bool is_act32          = true;
    static constexpr int64_t block_k        = 32;
    static constexpr size_t  block_bytes    = sizeof(act32);
    static size_t row_size(int64_t k) { return act32_row_size(k); }
    static void from_float(const float * x, void * y, int64_t k) { quantize_act32_row(TYPE, x, y, k); }
    static void quantize_mat4(const float * x, void * y, int64_t k) { quantize_act32_mat4(TYPE, x, y, k); }
    static void quantize_blocks(const float * x, void * y, int64_t ib0, int64_t ib1) {
        quantize_act32_blocks(TYPE, x, y, ib0, ib1);
    }
    static size_t row_offset(int64_t k, int64_t, int64_t row_start) {
        return (size_t) (row_start / 8) * packed_tile_bytes(TYPE, k);
    }
    static size_t batch_offset(int64_t k, int64_t slice_rows, int64_t, int64_t slice_index) {
        return (size_t) (((int64_t) slice_index * slice_rows) / 8) * packed_tile_bytes(TYPE, k);
    }
};

struct act_rq8_policy {
    static constexpr int  max_chunk_rows    = 64;
    static constexpr bool is_act32          = false;
    static constexpr int64_t block_k        = 32;
    static constexpr size_t  block_bytes    = sizeof(rq8_act_block);
    static size_t row_size(int64_t k) { return act_q8rot_row_size(k); }
    static void from_float(const float * x, void * y, int64_t k) { quantize_q8rot_row(x, y, k); }
    static void quantize_mat4(const float * x, void * y, int64_t k) { quantize_q8rot_mat4(x, y, k); }
    static void quantize_blocks(const float * x, void * y, int64_t ib0, int64_t ib1) {
        quantize_q8rot_blocks(x, y, ib0, ib1);
    }
    static size_t row_offset(int64_t, int64_t nb, int64_t row_start) {
        return (size_t) row_start * nb;
    }
    static size_t batch_offset(int64_t, int64_t, int64_t nb02, int64_t slice_index) {
        return (size_t) slice_index * nb02;
    }
};

} // namespace rq_repack

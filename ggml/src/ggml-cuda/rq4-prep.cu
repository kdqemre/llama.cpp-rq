// RQ4 fused activation prep (Kernel A) + batched activation rotation.
// See rq4-prep.cuh for the design rationale. Extracted verbatim (minus the
// unrelated tq3_0 code) from tq3-native.cu in the source repo so the live
// 11-arg prep API + FP32 Sa sidecar matches what the RQ4 MMVQ/MMQ dispatch calls.

#include "common.cuh"
#include "rq4-prep.cuh"
#include "rq4-signs.cuh"
#include "rq6-prep.cuh"

// ---------------------------------------------------------------------------
// RQ4 MMQ activation rotation. Fused copy + forward randomized Hadamard
// transform per 32-element sub-block (src -> dst), so the standard q8_1
// quantizer then produces ROTATED q8_1. Identity: <RHT_inverse(w_rot), a> =
// <w_rot, RHT_forward(a)> -> the WHT moves off the weights (load_tiles becomes a
// plain Q4_K nibble-unpack, zero runtime weight-side WHT) onto the activation,
// amortized once/token across all weight rows.
// ---------------------------------------------------------------------------
static __global__ void rq4_copy_rotate_act_kernel(
        float * __restrict__ dst, const float * __restrict__ src, int64_t n) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int64_t base = ((int64_t)blockIdx.x * (blockDim.x >> 5) + warp_id) * 32;
    if (base >= n) return;
    float val = src[base + lane] * ggml_cuda_rq4_signs_dev[lane];
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFF, val, step, 32);
        val = (lane & step) ? (other - val) : (other + val);
    }
    static constexpr float inv_sqrt32 = 0.1767766952966369f; // 1/sqrt(32)
    dst[base + lane] = val * inv_sqrt32;
}

void ggml_cuda_rq4_rotate_act(
        float * dst, const float * src, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    ggml_cuda_rq4_init_signs();
    constexpr int n_warps = 8;  // 256 threads/block
    const int64_t n_blocks = (n / 32 + n_warps - 1) / n_warps;
    rq4_copy_rotate_act_kernel<<<n_blocks, 32*n_warps, 0, stream>>>(dst, src, n);
}

// Birleşik aktivasyon hazırlama çekirdeğine yönlendir (inv_sqrt32 ölçeğe katlı + tek bölme + SM80+ indirgeme).
void ggml_cuda_rq4_prep_act(
        const float * x, block_q8_1 * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    ggml_cuda_rq_prep_act_typed(x, vy, GGML_TYPE_RQ4, true, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
}

void ggml_cuda_rq4_prep_act_q8(
        const float * x, block_q8_1 * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    ggml_cuda_rq_prep_act_typed(x, vy, GGML_TYPE_RQ8, false, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
}

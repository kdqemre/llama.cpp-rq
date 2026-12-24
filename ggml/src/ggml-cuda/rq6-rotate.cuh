// RQ6 forward/inverse randomized Hadamard transform helpers for CUDA.
#pragma once

#include "common.cuh"
#include "rq6-signs.cuh"

// Inverse WHT-32 of a contiguous array of `n` elements (n % 32 == 0).
// Each warp transforms one 32-element group.
template <typename dst_t>
static __global__ void rq6_inv_wht_flat(dst_t * __restrict__ y, int64_t n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t group = (int64_t) blockIdx.x * (blockDim.x >> 5) + warp;
    const int64_t idx = group * 32 + lane;
    if (idx >= n) {
        return;
    }
    float val = (float) y[idx];
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, val, step, 32);
        val = (lane & step) ? (other - val) : (other + val);
    }
    val *= ggml_cuda_rq6_signs_dev[lane] * 0.1767766952966369f;
    y[idx] = ggml_cuda_cast<dst_t>(val);
}

// Inverse WHT-32 for GET_ROWS output rows with arbitrary row strides.
template <typename dst_t>
static __global__ void rq6_inv_wht_rows(
        dst_t * __restrict__ dst, const int64_t ne00,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const size_t s1, const size_t s2, const size_t s3) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t chunk = (int64_t) blockIdx.x * (blockDim.x >> 5) + warp;
    if (chunk * 32 >= ne00) {
        return;
    }
    const int64_t i10 = blockIdx.y;
    for (int64_t z = blockIdx.z; z < ne11 * ne12; z += gridDim.z) {
        const int64_t i11 = z / ne12;
        const int64_t i12 = z % ne12;
        dst_t * ptr = dst + i10 * s1 + i11 * s2 + i12 * s3 + chunk * 32;
        float val = (float) ptr[lane];
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, val, step, 32);
            val = (lane & step) ? (other - val) : (other + val);
        }
        val *= ggml_cuda_rq6_signs_dev[lane] * 0.1767766952966369f;
        ptr[lane] = ggml_cuda_cast<dst_t>(val);
    }
}

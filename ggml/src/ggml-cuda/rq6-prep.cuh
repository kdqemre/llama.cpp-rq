#pragma once

// RQ6 fused activation preparation: forward WHT-32 with the RQ6 sign mask + q8_1
// quantization. The Q6_K weight dot kernel consumes the rotated activation.
#include "common.cuh"

struct ggml_backend_cuda_context;

void ggml_cuda_rq6_rotate_act(float * dst, const float * src, int64_t n, cudaStream_t stream);

void ggml_cuda_rq6_prep_act_q8(
        const float * x, block_q8_1 * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// Returns a cached rotated q8_1 buffer for `x` within the current graph compute,
// launching the prep kernel only on a cache miss. Returns nullptr if the buffer
// would need a new allocation while `stream` is capturing a CUDA graph.
block_q8_1 * ggml_cuda_rq6_prep_act_q8_cached(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const float * x,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

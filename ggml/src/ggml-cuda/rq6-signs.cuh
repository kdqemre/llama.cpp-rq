// RQ6 sign-pattern parameterization (independent sign slot).
// Resolution order: GGUF/API override > env RQ6_SIGNS > compiled golden mask.
#pragma once

#include "ggml.h"

#define GGML_CUDA_RQ6_SIGNS_GOLDEN                                    \
    +1.0f, +1.0f, +1.0f, -1.0f, -1.0f, +1.0f, +1.0f, -1.0f,           \
    -1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, +1.0f,           \
    +1.0f, -1.0f, +1.0f, +1.0f, +1.0f, +1.0f, -1.0f, +1.0f,           \
    -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f

static constexpr float ggml_cuda_rq6_signs_golden[32] = {
    GGML_CUDA_RQ6_SIGNS_GOLDEN,
};

static __constant__ float ggml_cuda_rq6_signs_dev[32] = {
    GGML_CUDA_RQ6_SIGNS_GOLDEN,
};

#undef GGML_CUDA_RQ6_SIGNS_GOLDEN

static inline void ggml_cuda_rq6_init_signs() {
    static bool inited = false;
    if (inited) {
        return;
    }
    float h[32];
    ggml_rq_get_signs(GGML_TYPE_RQ6, h);
    bool differs = false;
    for (int i = 0; i < 32; ++i) {
        if (h[i] != ggml_cuda_rq6_signs_golden[i]) {
            differs = true;
            break;
        }
    }
    if (differs) {
        cudaMemcpyToSymbol(ggml_cuda_rq6_signs_dev, h, sizeof(h));
    }
    inited = true;
}

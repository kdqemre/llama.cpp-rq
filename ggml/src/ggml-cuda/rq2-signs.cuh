// RQ2 sign-pattern parameterization (research sweep).
//
// The RQ2 format applies a per-32-element-subblock randomized Hadamard
// transform whose diagonal sign pattern defaults to the rand2 golden literal
// (byte-identical to RQ2_SIGNS[] in ggml-quants.c). For the sign-pattern sweep
// the pattern is a RUNTIME parameter:
//
//   RQ2_SIGNS = exactly 32 chars of '+'/'-'  (lane-wise +/-1 diagonal)
//
// Default (env unset OR malformed): the golden literal, byte-identical to
// the CPU RQ2_SIGNS[] => bit-identical inference when the env var is unset.
//
// IMPORTANT: the quantizer (llama-quantize) and the inference engine
// (llama-server / llama-cli) are SEPARATE processes. Both must be launched with
// the SAME RQ2_SIGNS so the GGUF's baked rotation matches the runtime activation
// rotation; otherwise the result is garbage.
//
// Mechanism: every CUDA TU that consumes the RQ2 rotation includes this header,
// which defines a TU-local `static __constant__` device symbol initialized to
// the golden literal. Each TU's host entry point calls ggml_cuda_rq2_init_signs()
// once before its first kernel launch.

#pragma once

#include "ggml.h"

// Golden-ratio literal, identical byte-for-byte to RQ2_SIGNS[] in ggml-quants.c
// (the RQ2 sign-search WINNER, == the CPU RQ2_SIGNS[] default). Used as the device symbol initializer and
// the env-parse fallback.
#define GGML_CUDA_RQ2_SIGNS_GOLDEN                                    \
    -1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f, +1.0f,                \
    -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f,                \
    +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f, +1.0f,                \
    +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, +1.0f, +1.0f, -1.0f

static constexpr float ggml_cuda_rq2_signs_golden[32] = {
    GGML_CUDA_RQ2_SIGNS_GOLDEN,
};

// TU-local device symbol. `static` => one copy per translation unit.
static __constant__ float ggml_cuda_rq2_signs_dev[32] = {
    GGML_CUDA_RQ2_SIGNS_GOLDEN,
};

#undef GGML_CUDA_RQ2_SIGNS_GOLDEN

// Tek seferlik host başlatma: etkin RQ2 maskesi golden ile aynıysa gereksiz cudaMemcpyToSymbol atlanır.
static inline void ggml_cuda_rq2_init_signs() {
    static const bool inited = []() {
        float h[32];
        ggml_rq_get_signs(GGML_TYPE_RQ2, h);
        bool differs = false;
        for (int i = 0; i < 32; ++i) {
            if (h[i] != ggml_cuda_rq2_signs_golden[i]) {
                differs = true;
                break;
            }
        }
        if (differs) {
            cudaMemcpyToSymbol(ggml_cuda_rq2_signs_dev, h, sizeof(h));
        }
        return true;
    }();
    (void) inited;
}

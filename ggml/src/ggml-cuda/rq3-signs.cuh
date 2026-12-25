// RQ3 sign-pattern parameterization (research sweep).
//
// The RQ3 format applies a per-32-element-subblock randomized Hadamard
// transform whose diagonal sign pattern is a RUNTIME parameter, independent of
// RQ4's, so the RQ3 sign search can be swept without disturbing RQ4:
//
//   RQ3_SIGNS = exactly 32 chars of '+'/'-'  (lane-wise ±1 diagonal)
//
// Default (env unset OR malformed): the rand2 literal (byte-identical to
// RQ3_SIGNS[] in ggml-quants.c), a strong prior — WHT decorrelation is
// format-agnostic. Until the Phase-6 sign search bakes the winner, this
// rand2 default is the self-consistent quantize+inference rotation.
//
// IMPORTANT: the quantizer (llama-quantize) and the inference engine (llama-cli
// / llama-perplexity) are SEPARATE processes. Both must be launched with the
// SAME RQ3_SIGNS so the GGUF's baked rotation matches the runtime activation
// rotation; otherwise dequant of the weights uses a different diagonal than the
// one used at bake time and the result is garbage.
//
// Mechanism: every CUDA TU that consumes the RQ3 rotation includes this
// header, which defines a TU-local `static __constant__` device symbol
// initialized to the rand2 literal (byte-identical default even if the init
// function is never called). Each TU's RQ3 host entry point calls
// `ggml_cuda_rq3_init_signs()` once before its first kernel launch; the
// function resolves the effective mask through `ggml_rq_get_signs()`, uploads
// it to that TU's device constant, and becomes a no-op on subsequent calls.

#pragma once

#include "ggml.h"

// Phase-6 global coord-ascent winner (0.8B wikitext-2, 64-chunk proxy). Beats
// the rand2 prior by 3.40 PPL (21.67 -> 18.27) and Q3_K (19.80). Identical
// byte-for-byte to RQ3_SIGNS[] in ggml-quants.c. Used both as the device
// symbol's initializer (byte-identical default) and the env-parse fallback.
#define GGML_CUDA_RQ3_SIGNS_GOLDEN                                    \
    -1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, +1.0f,                \
    -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f,                \
    +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f, +1.0f,                \
    +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, +1.0f, +1.0f, -1.0f

static constexpr float ggml_cuda_rq3_signs_golden[32] = {
    GGML_CUDA_RQ3_SIGNS_GOLDEN,
};

// TU-local device symbol. `static` => one copy per translation unit. Each TU
// that includes this header gets its own, initialized to the winner literal.
static __constant__ float ggml_cuda_rq3_signs_dev[32] = {
    GGML_CUDA_RQ3_SIGNS_GOLDEN,
};

#undef GGML_CUDA_RQ3_SIGNS_GOLDEN

// Tek seferlik host başlatma: etkin RQ3 maskesi golden ile aynıysa gereksiz cudaMemcpyToSymbol atlanır.
static inline void ggml_cuda_rq3_init_signs() {
    static const bool inited = []() {
        float h[32];
        ggml_rq_get_signs(GGML_TYPE_RQ3, h);
        bool differs = false;
        for (int i = 0; i < 32; ++i) {
            if (h[i] != ggml_cuda_rq3_signs_golden[i]) {
                differs = true;
                break;
            }
        }
        if (differs) {
            cudaMemcpyToSymbol(ggml_cuda_rq3_signs_dev, h, sizeof(h));
        }
        return true;
    }();
    (void) inited;
}

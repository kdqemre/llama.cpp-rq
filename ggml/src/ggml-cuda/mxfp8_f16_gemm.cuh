#pragma once
#include "common.cuh"
#include "common-context.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_mx_bf16_mode(const ggml_tensor * src0);
bool ggml_cuda_mxfp8_f16_eligible(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
__half * ggml_cuda_mxfp8_f16_get_cached(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, bool * newly_filled = nullptr);
#endif
bool ggml_cuda_mxfp8_f16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_f16, const void * weights_f16,
        void * dst_f32, int64_t M, int64_t N, int64_t K);
bool ggml_cuda_mxbf16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_bf16, const void * weights_bf16,
        void * dst_f32, int64_t M, int64_t N, int64_t K);
bool ggml_cuda_mxfp8_f16_available();

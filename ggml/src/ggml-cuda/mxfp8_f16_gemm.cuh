#pragma once
#include "common.cuh"
bool ggml_cuda_mxfp8_f16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_f16, const void * weights_f16,
        void * dst_f32, int64_t M, int64_t N, int64_t K);
bool ggml_cuda_mxbf16_gemm(
        ggml_backend_cuda_context & ctx, const void * act_bf16, const void * weights_bf16,
        void * dst_f32, int64_t M, int64_t N, int64_t K);
bool ggml_cuda_mxfp8_f16_available();

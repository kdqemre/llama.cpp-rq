#pragma once

#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_dequantize_mxfp8_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, void * dst_f16, cudaStream_t stream_override = nullptr);
void ggml_cuda_dequantize_dense_compressed_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, void * dst_f16, cudaStream_t stream_override = nullptr);
void ggml_cuda_convert_f32_to_f16_bf16rounded(const void * src_f32, void * dst_f16, int64_t n, cudaStream_t stream);
void ggml_cuda_dequantize_dense_compressed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, void * dst_bf16);
bool ggml_cuda_mul_mat_vec_dense_compressed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_mul_mat_mxfp8_gate_up_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
bool ggml_cuda_mul_mat_mxfp8_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * residual, ggml_tensor * add_dst);

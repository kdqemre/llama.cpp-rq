#pragma once

// Tüm RQ tipleri (RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ6/RQ8) için birleşik aktivasyon hazırlama
// (ileri WHT-32 + q8_1 kuantizasyon) ve tek graph_compute içi generation-keyed önbellek.
#include "common.cuh"

struct ggml_backend_cuda_context;
struct ggml_cuda_rq_mmq_key;

// İstenen RQ tipi için 32-bit tekdüze işaret maskesini tembel (slot bazlı) olarak döndürür.
uint32_t ggml_cuda_rq_get_sign_mask(enum ggml_type type);

// Tüm RQ tipleri için ortak MMQ / MoE MMQ / mmq-few aktivasyon önbelleği tahsis ve eşleşme kontrolü.
// Önbellek isabetinde hit=true döner; capture sırasında yeniden tahsis gerekiyorsa nullptr döner.
char * ggml_cuda_rq_mmq_cache_acquire(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const ggml_cuda_rq_mmq_key & key, size_t nbytes, bool & hit);

void ggml_cuda_rq6_rotate_act(float * dst, const float * src, int64_t n, cudaStream_t stream);

void ggml_cuda_rq6_prep_act_q8(
        const float * x, block_q8_1 * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// Herhangi bir RQ tipi için döndürülmüş q8_1 aktivasyonu üretir (need_sum=true -> ds.y = qsum).
void ggml_cuda_rq_prep_act_typed(
        const float * x, block_q8_1 * vy, enum ggml_type wtype, bool need_sum,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// Tüm RQ tipleri için generation-keyed MMVQ aktivasyon önbelleği (src_tensor + src_data korumalı).
// Yeni tahsis gerekiyorsa ve CUDA graph yakalaması aktifse nullptr döner.
block_q8_1 * ggml_cuda_rq_prep_act_cached(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const void * src_tensor, const float * x, enum ggml_type wtype, bool need_sum,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

// Geriye uyumluluk sarmalayıcısı (RQ6).
block_q8_1 * ggml_cuda_rq6_prep_act_q8_cached(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const float * x,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

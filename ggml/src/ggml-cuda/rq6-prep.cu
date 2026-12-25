// RQ6 fused activation prep: forward randomized Hadamard transform (32-point)
// with the independent RQ6 sign mask, fused with q8_1 quantization for MMVQ.
// The weight-side Q6_K dot kernel only reads q8_1.ds.x, so ds.y is zero.

#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "rq6-prep.cuh"
#include "rq6-signs.cuh"

static __global__ void rq6_copy_rotate_act_kernel(
        float * __restrict__ dst, const float * __restrict__ src, int64_t n) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int64_t base = ((int64_t) blockIdx.x * (blockDim.x >> 5) + warp_id) * 32;
    if (base >= n) return;
    float val = src[base + lane] * ggml_cuda_rq6_signs_dev[lane];
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFF, val, step, 32);
        val = (lane & step) ? (other - val) : (other + val);
    }
    static constexpr float inv_sqrt32 = 0.1767766952966369f;
    dst[base + lane] = val * inv_sqrt32;
}

void ggml_cuda_rq6_rotate_act(
        float * dst, const float * src, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    ggml_cuda_rq6_init_signs();
    constexpr int n_warps = 8;
    const int64_t n_blocks = (n / 32 + n_warps - 1) / n_warps;
    rq6_copy_rotate_act_kernel<<<n_blocks, 32*n_warps, 0, stream>>>(dst, src, n);
}

// Tüm RQ tipleri için ortak aktivasyon hazırlama çekirdeği (WHT-32 + q8_1):
// inv_sqrt32 blok ölçeği d_out'a katlanır, tek bölme (inv_d = 127.0f / amax) kullanılır.
template <bool NEED_SUM>
static __global__ void rq_prep_act_kernel(
        const float * __restrict__ x_ptr, block_q8_1 * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2, const uint32_t sign_mask) {

    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT x = x_ptr;
    block_q8_1  * GGML_CUDA_RESTRICT y = vy;
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3 * ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t i_cont = ((i3 * ne2.z + i2) * ne1 + i1) * ne0 + i0;
    const int64_t ib  = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;
    const int lane = (int) iqs;

    ggml_cuda_pdl_sync();
    const float av = i0 < ne00 ? x[i3 * s03 + i2 * s02 + i1 * s01 + i0] : 0.0f;

    const uint32_t av_bits = __float_as_uint(av) ^ (((sign_mask >> lane) & 1u) ? 0u : 0x80000000u);
    float val = __uint_as_float(av_bits);
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFF, val, step, 32);
        val = (lane & step) ? (other - val) : (other + val);
    }
    static constexpr float inv_sqrt32 = 0.1767766952966369f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(val))));
#else
    const float amax = warp_reduce_max<QK8_1>(fabsf(val));
#endif
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const int8_t q = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(val * inv_d);

    y[ib].qs[lane] = q;
    float qsum = 0.0f;
    if constexpr (NEED_SUM) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        qsum = (float) (int) __reduce_add_sync(0xFFFFFFFFu, (unsigned) (int) q);
#else
        qsum = warp_reduce_sum<QK8_1>((float) q);
#endif
    }
    if (lane == 0) {
        y[ib].ds = make_half2(amax * (inv_sqrt32 / 127.0f), qsum);
    }
}

static uint32_t rq_load_sign_mask_once(enum ggml_type type) {
    uint32_t m = 0;
    float h[32];
    if (ggml_rq_get_signs(type, h)) {
        for (int i = 0; i < 32; ++i) {
            if (h[i] >= 0.0f) {
                m |= (1u << i);
            }
        }
    }
    return m;
}

uint32_t ggml_cuda_rq_get_sign_mask(enum ggml_type type) {
    if (type == GGML_TYPE_RQ6) {
        static const uint32_t mask6 = rq_load_sign_mask_once(GGML_TYPE_RQ6);
        return mask6;
    }
    if (type == GGML_TYPE_RQ3 || type == GGML_TYPE_RQ3P16) {
        static const uint32_t mask3 = rq_load_sign_mask_once(GGML_TYPE_RQ3);
        return mask3;
    }
    if (type == GGML_TYPE_RQ2) {
        static const uint32_t mask2 = rq_load_sign_mask_once(GGML_TYPE_RQ2);
        return mask2;
    }
    // RQ4, RQFP4, RQ8 (ve legacy Q8_0 rot) ortak RQ4 işaret maskesini kullanır.
    static const uint32_t mask4 = rq_load_sign_mask_once(GGML_TYPE_RQ4);
    return mask4;
}

void ggml_cuda_rq_prep_act_typed(
        const float * x, block_q8_1 * vy, enum ggml_type wtype, bool need_sum,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne0 % QK8_1 == 0);
    const uint32_t sign_mask = ggml_cuda_rq_get_sign_mask(wtype);
    constexpr int prep_block_size = 256;
    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);
    const int64_t block_num_x = (ne0 + prep_block_size - 1) / prep_block_size;
    const dim3 num_blocks(block_num_x, ne1, ne2 * ne3);
    const dim3 block_size(prep_block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(num_blocks, block_size, 0, stream);
    if (need_sum) {
        ggml_cuda_kernel_launch(rq_prep_act_kernel<true>, launch_params,
                                x, vy, ne00, s01, s02, s03, ne0, (uint32_t) ne1, ne2_fastdiv, sign_mask);
    } else {
        ggml_cuda_kernel_launch(rq_prep_act_kernel<false>, launch_params,
                                x, vy, ne00, s01, s02, s03, ne0, (uint32_t) ne1, ne2_fastdiv, sign_mask);
    }
}

void ggml_cuda_rq6_prep_act_q8(
        const float * x, block_q8_1 * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    ggml_cuda_rq_prep_act_typed(x, vy, GGML_TYPE_RQ6, false, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
}

block_q8_1 * ggml_cuda_rq_prep_act_cached(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const void * src_tensor, const float * x, enum ggml_type wtype, bool need_sum,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    // Eşzamanlı akışlarda tekil önbellek tamponuna yarış (race) oluşmaması için yalnızca ana akışta kullan.
    if (ctx.curr_stream_no != 0) {
        return nullptr;
    }
    const uint32_t sign_mask = ggml_cuda_rq_get_sign_mask(wtype);
    const ggml_cuda_rq_prep_key req_key = {
        ctx.rq_act_generation, stream, src_tensor, (const void *) x,
        ne00, s01, s02, s03, ne0, ne1, ne2, ne3, sign_mask, need_sum,
    };
    if (ctx.rq_prep_cache_data != nullptr && ctx.rq_prep_key.matches(req_key)) {
        return (block_q8_1 *) ctx.rq_prep_cache_data;
    }

    const size_t nbytes = (size_t) ne3 * ne2 * ne1 * ne0 * sizeof(block_q8_1) / QK8_1;
    if (nbytes == 0) {
        return nullptr;
    }
    if (ctx.rq_prep_cache_size < nbytes) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        if (ctx.rq_prep_cache_data != nullptr) {
            CUDA_CHECK(cudaFree(ctx.rq_prep_cache_data));
            ctx.rq_prep_cache_data = nullptr;
            ctx.rq_prep_cache_size = 0;
        }
        // İlk RQ kullanımında en az 8 MiB ayırarak sonraki adımlarda yeniden tahsis maliyeti ödenmesini önle.
        const size_t alloc_bytes = nbytes < (8u << 20) ? (size_t) (8u << 20) : nbytes;
        CUDA_CHECK(cudaMalloc(&ctx.rq_prep_cache_data, alloc_bytes));
        ctx.rq_prep_cache_size = alloc_bytes;
    }

    ggml_cuda_rq_prep_act_typed(x, (block_q8_1 *) ctx.rq_prep_cache_data, wtype, need_sum,
                                ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    ctx.rq_prep_key = req_key;
    return (block_q8_1 *) ctx.rq_prep_cache_data;
}

block_q8_1 * ggml_cuda_rq6_prep_act_q8_cached(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const float * x,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return ggml_cuda_rq_prep_act_cached(ctx, stream, (const void *) x, x, GGML_TYPE_RQ6, false,
                                        ne00, s01, s02, s03, ne0, ne1, ne2, ne3);
}

char * ggml_cuda_rq_mmq_cache_acquire(
        ggml_backend_cuda_context & ctx, cudaStream_t stream,
        const ggml_cuda_rq_mmq_key & key, const size_t nbytes, bool & hit) {
    hit = false;
    static const bool cache_enabled = []() {
        if (const char * e = getenv("GGML_CUDA_RQ_MMQ_CACHE")) {
            return strcmp(e, "0") != 0;
        }
        if (const char * e = getenv("GGML_CUDA_RQ6_MMQ_CACHE")) {
            return strcmp(e, "0") != 0;
        }
        return true;
    }();
    // Eşzamanlı akış yarışını önlemek için önbelleği yalnızca ana akışta (curr_stream_no == 0) kullan.
    if (!cache_enabled || ctx.curr_stream_no != 0 || nbytes == 0) {
        return nullptr;
    }
    if (ctx.rq_mmq_cache_valid && ctx.rq_mmq_key == key && ctx.rq_mmq_cache_size >= nbytes) {
        hit = true;
        return (char *) ctx.rq_mmq_cache_data;
    }
    bool can_cache = ctx.rq_mmq_cache_size >= nbytes;
    if (!can_cache) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            if (ctx.rq_mmq_cache_data != nullptr) {
                CUDA_CHECK(cudaFree(ctx.rq_mmq_cache_data));
                ctx.rq_mmq_cache_data = nullptr;
                ctx.rq_mmq_cache_size = 0;
            }
            // İlk RQ MMQ/mmq-few kullanımında en az 16 MiB ayırarak tekrarlı tahsis maliyetini önle.
            const size_t alloc_bytes = nbytes < (16u << 20) ? (size_t) (16u << 20) : nbytes;
            CUDA_CHECK(cudaMalloc(&ctx.rq_mmq_cache_data, alloc_bytes));
            ctx.rq_mmq_cache_size = alloc_bytes;
            can_cache = true;
        }
    }
    if (!can_cache) {
        return nullptr;
    }
    ctx.rq_mmq_key = key;
    ctx.rq_mmq_cache_valid = true;
    return (char *) ctx.rq_mmq_cache_data;
}

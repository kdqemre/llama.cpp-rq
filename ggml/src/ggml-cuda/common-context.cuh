#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS    = 0, // Bu graph_compute çağrısında yazılan satır sayısı, 0: yok
    GGML_CUDA_CONVERT_PARAM_TYPE     = 1, // Yazılan satırların ggml_type'ı
    GGML_CUDA_CONVERT_PARAM_ROT_MODE = 2, // Döndürme modu (ggml_cuda_convert_rot_mode)
    GGML_CUDA_CONVERT_PARAM_SKIP_DST = 3, // F32/BF16 hedef yazımını atla bayrağı
};

// Scratch üreticisinin (RMS_NORM->MUL veya FLASH_ATTN_EXT) yazdığı q8_1 biçimi:
// RQ4/RQFP4/RQ3/RQ2 ds.y'de tamsayı toplam (qsum) bekler; RQ6/RQ8/RQ3P16 ds.y okumaz.
enum ggml_cuda_convert_rot_mode {
    GGML_CUDA_CONVERT_ROT_NONE      = 0, // Standart (non-RQ): ds.y = d * sum
    GGML_CUDA_CONVERT_ROT_RQ6       = 1, // RQ6 işaretleri, ds.y = 0
    GGML_CUDA_CONVERT_ROT_RQ4_SUM   = 2, // RQ4/RQFP4 (+RQ8 uyumlu): RQ4 işaretleri, ds.y = qsum
    GGML_CUDA_CONVERT_ROT_RQ8_NOSUM = 3, // Yalnızca RQ8: RQ4 işaretleri, ds.y = 0
    GGML_CUDA_CONVERT_ROT_RQ3_SUM   = 4, // RQ3/RQ3P16: RQ3 işaretleri, ds.y = qsum
    GGML_CUDA_CONVERT_ROT_RQ2_SUM   = 5, // RQ2: RQ2 işaretleri, ds.y = qsum
};

// Üretici düğümün (RMS_NORM->MUL veya FLASH_ATTN_EXT) convert scratch tensörünü döndürür.
// Hem MUL hem FLASH_ATTN_EXT tanınarak CUDA Graph özellik değişim takibi de korunur.
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if ((producer->op != GGML_OP_MUL && producer->op != GGML_OP_FLASH_ATTN_EXT) || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    if (producer->op == GGML_OP_MUL) {
        GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
        return scratch;
    }
    if (scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer) {
        return scratch;
    }
    return nullptr;
}

// Genelleştirilmiş MMVQ RQ aktivasyon önbelleği anahtarı (tek graph_compute çağrısı içinde geçerli).
// src_tensor + src_data birlikte tutulur: ggml-alloc adres yeniden kullanımında stale hit imkânsızdır.
struct ggml_cuda_rq_prep_key {
    uint64_t generation = 0;
    cudaStream_t stream = nullptr;
    const void * src_tensor = nullptr;
    const void * src_data = nullptr;
    int64_t ne00 = 0, s01 = 0, s02 = 0, s03 = 0;
    int64_t ne0 = 0, ne1 = 0, ne2 = 0, ne3 = 0;
    uint32_t sign_mask = 0;
    bool has_sum = false;

    bool matches(const ggml_cuda_rq_prep_key & req) const {
        return generation == req.generation && stream == req.stream &&
               src_tensor == req.src_tensor && src_data == req.src_data &&
               ne00 == req.ne00 && s01 == req.s01 && s02 == req.s02 && s03 == req.s03 &&
               ne0 == req.ne0 && ne1 == req.ne1 && ne2 == req.ne2 && ne3 == req.ne3 &&
               sign_mask == req.sign_mask && (!req.has_sum || has_sum);
    }
};

// Genelleştirilmiş MMQ / MoE MMQ / mmq-few aktivasyon önbelleği anahtarı (tek graph_compute içinde geçerli).
struct ggml_cuda_rq_mmq_key {
    uint64_t generation = 0;
    cudaStream_t stream = nullptr;
    const void * src_tensor = nullptr;
    const void * src_data = nullptr;
    int64_t s01 = 0, s02 = 0, s03 = 0;
    int64_t ne00 = 0, ne0 = 0;
    int64_t ne1 = 0, ne2 = 0, ne3 = 0;
    int src1_type = 0;
    uint32_t sign_mask = 0;
    int ds_layout = 0;
    int kind = 0; // 0 = mmq dense, 1 = mmq MoE (MUL_MAT_ID), 2 = mmq-few dense
    int aux = 0;  // mmq-few için ncg, MoE için J_best (ids_src1 dizilimi J_best'e bağlıdır)
    const void * ids_tensor = nullptr;
    const void * ids_data = nullptr;
    int64_t ne02 = 0;
    int64_t n_expert_used = 0;
    int si1 = 0;
    int sis1 = 0;
    bool dedup_bcast = false;

    bool operator==(const ggml_cuda_rq_mmq_key & o) const {
        return generation == o.generation && stream == o.stream &&
               src_tensor == o.src_tensor && src_data == o.src_data &&
               s01 == o.s01 && s02 == o.s02 && s03 == o.s03 &&
               ne00 == o.ne00 && ne0 == o.ne0 &&
               ne1 == o.ne1 && ne2 == o.ne2 && ne3 == o.ne3 &&
               src1_type == o.src1_type && sign_mask == o.sign_mask &&
               ds_layout == o.ds_layout && kind == o.kind && aux == o.aux &&
               ids_tensor == o.ids_tensor && ids_data == o.ids_data &&
               ne02 == o.ne02 && n_expert_used == o.n_expert_used &&
               si1 == o.si1 && sis1 == o.sis1 && dedup_bcast == o.dedup_bcast;
    }
};

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // Tüm RQ tipleri için generation-keyed MMVQ ve MMQ/mmq-few aktivasyon önbellekleri (lazy alloc).
    uint64_t rq_act_generation = 0;
    ggml_cuda_rq_prep_key rq_prep_key;
    void * rq_prep_cache_data = nullptr;
    size_t rq_prep_cache_size = 0;

    ggml_cuda_rq_mmq_key rq_mmq_key;
    void * rq_mmq_cache_data = nullptr;
    size_t rq_mmq_cache_size = 0;
    bool rq_mmq_cache_valid = false;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, 0);
            ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE, 0);
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};

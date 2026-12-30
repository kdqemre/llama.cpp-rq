#pragma once

// Tam-K (K x K) Hessian toplama yardımcısı.
// Yalnızca --rq-fullk-out (veya RQ_FULLK_OUT) verildiğinde etkinleşir;
// aksi halde tüm çağrılar sıfır maliyetli no-op'tur.
// H = X^T X, FP32 olarak <out>/<sanitize(name)>.f32 dosyasına yazılır.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <vector>
#include <fstream>
#include <sys/stat.h>

#include "ggml.h"

#ifdef RQ_FULLK_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

namespace rq_fullk {

struct Entry {
    int K = 0;
    uint64_t count = 0;
#ifdef RQ_FULLK_ENABLE_CUDA
    float * dH = nullptr;
#endif
};

struct State {
    std::string configured_out;
    std::string configured_targets;
    std::string out_dir;
    bool init_done = false;
    bool enabled = false;
    bool collect_all = false;
    bool finalized = false;
    std::unordered_set<std::string> targets;
    std::unordered_map<std::string, Entry> entries;
    std::mutex mutex;
#ifdef RQ_FULLK_ENABLE_CUDA
    cublasHandle_t cublas_h = nullptr;
    cudaStream_t stream_h = nullptr;
    float * dX = nullptr;
    size_t dX_cap = 0;
    std::vector<float> hbuf;
#endif
};

inline State & state() {
    static State s;
    return s;
}

// CLI değerleri: boş bırakılan alanlar için ortam değişkenleri yedek olarak kullanılır.
inline void configure(const std::string & out_dir, const std::string & targets_file) {
    State & s = state();
    s.configured_out = out_dir;
    s.configured_targets = targets_file;
}

inline std::string sanitize_name(const std::string & n) {
    std::string s = n;
    for (char & c : s) {
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) {
            c = '_';
        }
    }
    return s;
}

inline void ensure_init() {
    State & s = state();
    if (s.init_done) return;
    s.init_done = true;

    s.out_dir = s.configured_out;
    std::string targets_path = s.configured_targets;
    if (s.out_dir.empty()) {
        const char * e = getenv("RQ_FULLK_OUT");
        if (e) s.out_dir = e;
    }
    if (targets_path.empty()) {
        const char * e = getenv("RQ_FULLK_TARGETS");
        if (e) targets_path = e;
    }
    if (s.out_dir.empty()) {
        s.enabled = false;
        return;
    }

    if (mkdir(s.out_dir.c_str(), 0777) != 0) {
        struct stat st;
        if (stat(s.out_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            fprintf(stderr, "RQ_FULLK: cannot create output directory %s\n", s.out_dir.c_str());
            s.enabled = false;
            return;
        }
    }

    if (!targets_path.empty()) {
        std::ifstream f(targets_path);
        if (!f) {
            fprintf(stderr, "RQ_FULLK: cannot open targets file %s\n", targets_path.c_str());
            s.enabled = false;
            return;
        }
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
            if (!line.empty() && line[0] != '#') {
                s.targets.insert(line);
            }
        }
        s.collect_all = false;
    } else {
        // Hedef listesi verilmediyse uygun tüm MUL_MAT matrislerini topla.
        s.collect_all = true;
    }

#ifdef RQ_FULLK_ENABLE_CUDA
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "RQ_FULLK: cudaSetDevice failed: %s\n", cudaGetErrorString(err));
        s.enabled = false;
        return;
    }
    if (cudaStreamCreate(&s.stream_h) != cudaSuccess) {
        fprintf(stderr, "RQ_FULLK: CUDA stream init failed\n");
        s.enabled = false;
        return;
    }
    if (cublasCreate(&s.cublas_h) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "RQ_FULLK: cuBLAS init failed\n");
        cudaStreamDestroy(s.stream_h);
        s.stream_h = nullptr;
        s.enabled = false;
        return;
    }
    cublasSetStream(s.cublas_h, s.stream_h);
#endif
    s.enabled = true;
    fprintf(stderr, "RQ_FULLK: initialized targets=%zu collect_all=%d out=%s\n",
            s.targets.size(), (int) s.collect_all, s.out_dir.c_str());
}

inline bool wants(const std::string & wname) {
    State & s = state();
    ensure_init();
    if (!s.enabled) return false;
    return s.collect_all || s.targets.count(wname) != 0;
}

// collect_imatrix callback'inden çağrılır; data src1 (X) F32 tamponudur.
inline void observe(const ggml_tensor * t, const std::string & wname, const char * data) {
#ifdef RQ_FULLK_ENABLE_CUDA
    State & s = state();
    if (!t || !data) return;
    const ggml_tensor * src1 = t->src[1];
    if (!src1 || src1->type != GGML_TYPE_F32) return;
    if (src1->ne[2] != 1 || src1->ne[3] != 1) return;
    const int64_t K64 = src1->ne[0];
    const int64_t nt64 = src1->ne[1];
    if (K64 <= 0 || nt64 <= 0 || (K64 % 32) != 0 || K64 > 16384) return;
    const int K = (int) K64;
    const int nt = (int) nt64;
    const size_t nb1 = (size_t) src1->nb[1];

    std::lock_guard<std::mutex> lk(s.mutex);
    auto it = s.entries.find(wname);
    if (it == s.entries.end()) {
        Entry e;
        e.K = K;
        size_t bytes = (size_t) K * (size_t) K * sizeof(float);
        cudaError_t err = cudaMalloc((void **) &e.dH, bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "RQ_FULLK: cudaMalloc %zu failed: %s\n", bytes, cudaGetErrorString(err));
            return;
        }
        cudaMemsetAsync(e.dH, 0, bytes, s.stream_h);
        cudaStreamSynchronize(s.stream_h);
        it = s.entries.emplace(wname, e).first;
        fprintf(stderr, "RQ_FULLK: alloc %s K=%d H=%.1f MiB\n", wname.c_str(), K, bytes / 1048576.0);
    }
    Entry & e = it->second;
    if (e.K != K) {
        fprintf(stderr, "RQ_FULLK: K mismatch %s: %d != %d\n", wname.c_str(), e.K, K);
        return;
    }

    s.hbuf.resize((size_t) nt * (size_t) K);
    if (nb1 == (size_t) K * sizeof(float)) {
        memcpy(s.hbuf.data(), data, (size_t) nt * (size_t) K * sizeof(float));
    } else {
        for (int r = 0; r < nt; ++r) {
            memcpy(s.hbuf.data() + (size_t) r * K, data + (size_t) r * nb1, (size_t) K * sizeof(float));
        }
    }
    size_t need = (size_t) nt * (size_t) K * sizeof(float);
    if (need > s.dX_cap) {
        if (s.dX) cudaFree(s.dX);
        cudaError_t err = cudaMalloc((void **) &s.dX, need);
        if (err != cudaSuccess) {
            fprintf(stderr, "RQ_FULLK: dX malloc failed: %s\n", cudaGetErrorString(err));
            s.dX = nullptr;
            s.dX_cap = 0;
            return;
        }
        s.dX_cap = need;
    }
    cudaMemcpyAsync(s.dX, s.hbuf.data(), need, cudaMemcpyHostToDevice, s.stream_h);
    const float one = 1.0f;
    // hbuf satır-majör [nt, K]; sütun-majör [K, nt] olarak yorumlanır: H = X^T X.
    cublasStatus_t st = cublasSgemm(s.cublas_h, CUBLAS_OP_N, CUBLAS_OP_T, K, K, nt,
                                   &one, s.dX, K, s.dX, K, &one, e.dH, K);
    cudaStreamSynchronize(s.stream_h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "RQ_FULLK: cublasSgemm failed %d for %s\n", (int) st, wname.c_str());
        return;
    }
    e.count += (uint64_t) nt;
#else
    (void) t; (void) wname; (void) data;
#endif
}

inline void finalize() {
    State & s = state();
    if (s.finalized) return;
    s.finalized = true;
    if (!s.enabled) return;

    std::ofstream meta(s.out_dir + "/metadata.tsv");
    size_t saved = 0;
#ifdef RQ_FULLK_ENABLE_CUDA
    std::lock_guard<std::mutex> lk(s.mutex);
    for (auto & kv : s.entries) {
        Entry & e = kv.second;
        if (!e.dH || e.K <= 0) continue;
        size_t n = (size_t) e.K * (size_t) e.K;
        std::vector<float> h(n);
        cudaMemcpy(h.data(), e.dH, n * sizeof(float), cudaMemcpyDeviceToHost);
        bool finite = true;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(h[i])) {
                finite = false;
                break;
            }
        }
        if (!finite) {
            fprintf(stderr, "RQ_FULLK: non-finite H for %s\n", kv.first.c_str());
            cudaFree(e.dH);
            e.dH = nullptr;
            continue;
        }
        for (int i = 0; i < e.K; ++i) {
            for (int j = i + 1; j < e.K; ++j) {
                float v = 0.5f * (h[(size_t) i * e.K + j] + h[(size_t) j * e.K + i]);
                h[(size_t) i * e.K + j] = v;
                h[(size_t) j * e.K + i] = v;
            }
        }
        std::string fn = sanitize_name(kv.first) + ".f32";
        std::ofstream of(s.out_dir + "/" + fn, std::ios::binary);
        of.write((const char *) h.data(), (std::streamsize) (n * sizeof(float)));
        of.close();
        meta << kv.first << "\t" << e.K << "\t" << e.count << "\t" << fn << "\n";
        cudaFree(e.dH);
        e.dH = nullptr;
        saved++;
        fprintf(stderr, "RQ_FULLK: saved %s K=%d count=%llu\n",
                kv.first.c_str(), e.K, (unsigned long long) e.count);
    }
    meta.close();
    if (s.dX) {
        cudaFree(s.dX);
        s.dX = nullptr;
    }
    if (s.cublas_h) {
        cublasDestroy(s.cublas_h);
        s.cublas_h = nullptr;
    }
    if (s.stream_h) {
        cudaStreamDestroy(s.stream_h);
        s.stream_h = nullptr;
    }
#endif
    fprintf(stderr, "RQ_FULLK: finalize saved=%zu / targets=%zu\n", saved, s.targets.size());
}

} // namespace rq_fullk

static inline bool rq_fullk_wants(const std::string & wname) {
    return rq_fullk::wants(wname);
}

static inline void rq_fullk_observe(const ggml_tensor * t, const std::string & wname, const char * data) {
    rq_fullk::observe(t, wname, data);
}

static inline void rq_fullk_finalize() {
    rq_fullk::finalize();
}

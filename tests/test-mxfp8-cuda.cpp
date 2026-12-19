// tests/test-mxfp8-cuda.cpp
//
// Production regression test for GGML_TYPE_MXFP8 CUDA MUL_MAT:
//   - promoted FP16->FP32 prefill path (M > 1, N >= 128)
//   - exact BF16 fallback path (N < 128)
//   - direct decode path (M == 1)
//   - repeated compute/cache reuse
//   - weight mutation invalidates the FP16 shadow cache
//   - buffer teardown leaves no dangling cache state
//
// Weights are constructed directly in MXFP8 E4M3+E8M0 form using exact
// power-of-two codes and integer activations, so every 16-term tensor-core
// dot and the final FP32 sum are mathematically exact integers.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int64_t MX_BLOCK = 32;
static constexpr int MX_BLOCK_BYTES = 33;

static ggml_backend_t pick_backend_by_reg(const char * reg_name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (std::strcmp(ggml_backend_reg_name(reg), reg_name) == 0) {
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

static uint8_t e4m3_code(int v) {
    switch (v) {
        case 1:  return 0x38; // 1.0
        case 2:  return 0x40; // 2.0
        case -1: return 0xB8; // -1.0
        case -2: return 0xC0; // -2.0
        default: return 0x30; // 0.5
    }
}

static float e4m3_value(int v) {
    switch (v) {
        case 1:  return 1.0f;
        case 2:  return 2.0f;
        case -1: return -1.0f;
        case -2: return -2.0f;
        default: return 0.5f;
    }
}

static void fill_mxfp8_rows(std::vector<uint8_t> & raw, int64_t N, int64_t K,
                            const std::vector<int> & row_values,
                            bool constant = false, int constant_value = 1) {
    const int64_t nblk = K / MX_BLOCK;
    raw.assign((size_t) N * nblk * MX_BLOCK_BYTES, 0);
    for (int64_t n = 0; n < N; ++n) {
        const uint8_t code = e4m3_code(constant ? constant_value : row_values[(size_t) n]);
        for (int64_t b = 0; b < nblk; ++b) {
            uint8_t * blk = raw.data() + ((size_t) n * nblk + b) * MX_BLOCK_BYTES;
            std::memset(blk, code, (size_t) MX_BLOCK);
            blk[MX_BLOCK] = 0x7F; // E8M0 scale 2^(127-127) = 1.0
        }
    }
}

struct graph_runner {
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * out = nullptr;

    graph_runner(ggml_backend_t be, int64_t K, int64_t N, int64_t M) : backend(be) {
        ggml_init_params ip = {
            ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
            nullptr,
            true,
        };
        ctx = ggml_init(ip);
        GGML_ASSERT(ctx);
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP8, K, N);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(out, "out");
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
    }

    ~graph_runner() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }

    void set_weights(const std::vector<uint8_t> & raw) {
        GGML_ASSERT(raw.size() == ggml_nbytes(a));
        ggml_backend_tensor_set(a, raw.data(), 0, raw.size());
    }

    void set_activations(const std::vector<float> & act) {
        GGML_ASSERT(act.size() * sizeof(float) == ggml_nbytes(b));
        ggml_backend_tensor_set(b, act.data(), 0, act.size() * sizeof(float));
    }

    void compute() {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }

    std::vector<float> output() const {
        std::vector<float> v((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, v.data(), 0, v.size() * sizeof(float));
        return v;
    }
};

static bool compare_reference(const std::vector<float> & got,
                              const std::vector<float> & act,
                              const std::vector<float> & row_weight,
                              int64_t K, int64_t N, int64_t M,
                              const char * label, double tol_abs) {
    double max_abs = 0.0;
    double num = 0.0, den = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                ref += (double) act[(size_t) m * K + k] * (double) row_weight[(size_t) n];
            }
            const double d = (double) got[(size_t) m * N + n] - ref;
            const double ad = std::fabs(d);
            if (ad > max_abs) max_abs = ad;
            num += d * d;
            den += ref * ref;
        }
    }
    const double nmse = den > 0.0 ? num / den : num;
    const bool ok = std::isfinite(max_abs) && max_abs <= tol_abs && nmse <= 1e-6;
    std::printf("[%-30s] K=%-5lld N=%-5lld M=%-3lld max_abs=%.3e nmse=%.3e -> %s\n",
                label, (long long) K, (long long) N, (long long) M,
                max_abs, nmse, ok ? "PASS" : "FAIL");
    return ok;
}

static std::vector<float> make_integer_activations(int64_t K, int64_t M) {
    std::vector<float> act((size_t) K * M);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            act[(size_t) m * K + k] = (float) (((k + 3 * m) % 7) - 3);
        }
    }
    return act;
}

static bool run_shape(ggml_backend_t be, int64_t K, int64_t N, int64_t M,
                      const char * label, double tol_abs) {
    graph_runner g(be, K, N, M);
    std::vector<int> row_vals((size_t) N);
    for (int64_t n = 0; n < N; ++n) {
        const int pat[4] = {1, 2, -1, -2};
        row_vals[(size_t) n] = pat[(size_t) (n & 3)];
    }
    std::vector<uint8_t> raw;
    fill_mxfp8_rows(raw, N, K, row_vals);
    std::vector<float> act = make_integer_activations(K, M);
    std::vector<float> row_weight((size_t) N);
    for (int64_t n = 0; n < N; ++n) row_weight[(size_t) n] = e4m3_value(row_vals[(size_t) n]);
    g.set_weights(raw);
    g.set_activations(act);
    g.compute();
    auto out1 = g.output();
    bool ok = compare_reference(out1, act, row_weight, K, N, M, label, tol_abs);

    // Repeated compute must hit the cached shadow and be deterministic.
    g.compute();
    auto out2 = g.output();
    double rep_diff = 0.0;
    for (size_t i = 0; i < out1.size(); ++i) {
        rep_diff = std::max(rep_diff, (double) std::fabs(out1[i] - out2[i]));
    }
    const bool rep_ok = rep_diff == 0.0;
    std::printf("[%-30s] repeat-cache max_diff=%.3e -> %s\n",
                label, rep_diff, rep_ok ? "PASS" : "FAIL");
    return ok && rep_ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t be = pick_backend_by_reg("CUDA");
    if (!be) {
        std::puts("CUDA backend not found; skipping MXFP8 CUDA validation");
        return 0;
    }

    bool ok = true;

    // Promoted FP16->FP32 prefill fast path (N >= 128, M > 1).
    ok = run_shape(be, 256, 128, 32, "fast path N128 K256", 1e-3) && ok;
    ok = run_shape(be, 1024, 512, 8, "fast path N512 K1024", 1e-3) && ok;

    // N < 128 must use the exact BF16 dequant + cuBLAS fallback.
    ok = run_shape(be, 256, 16, 32, "fallback N16 K256", 1e-3) && ok;

    // M == 1 must use the direct MXFP8 decode kernel, not the prefill path.
    ok = run_shape(be, 1024, 256, 1, "decode M1 N256 K1024", 1e-2) && ok;

    // Weight mutation through the public buffer API must invalidate the
    // cached FP16 shadow; otherwise the second output would be stale.
    {
        const int64_t K = 256, N = 128, M = 16;
        graph_runner g(be, K, N, M);
        std::vector<int> ones((size_t) N, 1);
        std::vector<uint8_t> raw;
        fill_mxfp8_rows(raw, N, K, ones, true, 1);
        std::vector<float> act = make_integer_activations(K, M);
        std::vector<float> w1((size_t) N, 1.0f);
        g.set_weights(raw);
        g.set_activations(act);
        g.compute();
        auto out1 = g.output();
        bool local_ok = compare_reference(out1, act, w1, K, N, M, "cache invalidate before", 1e-3);

        fill_mxfp8_rows(raw, N, K, ones, true, 2);
        std::vector<float> w2((size_t) N, 2.0f);
        g.set_weights(raw);
        g.compute();
        auto out2 = g.output();
        local_ok = compare_reference(out2, act, w2, K, N, M, "cache invalidate after", 1e-3) && local_ok;
        double changed = 0.0;
        for (size_t i = 0; i < out1.size(); ++i) {
            changed = std::max(changed, (double) std::fabs(out2[i] - out1[i]));
        }
        const bool changed_ok = changed > 1.0;
        std::printf("[%-30s] output_changed=%.3e -> %s\n",
                    "cache invalidation delta", changed, changed_ok ? "PASS" : "FAIL");
        ok = local_ok && changed_ok && ok;
    }

    // Repeated buffer teardown / recreation exercises shadow-cache cleanup.
    for (int i = 0; i < 2; ++i) {
        graph_runner g(be, 256, 128, 8);
        std::vector<int> ones((size_t) 128, 1);
        std::vector<uint8_t> raw;
        fill_mxfp8_rows(raw, 128, 256, ones, true, 1);
        std::vector<float> act = make_integer_activations(256, 8);
        std::vector<float> w((size_t) 128, 1.0f);
        g.set_weights(raw);
        g.set_activations(act);
        g.compute();
        ok = compare_reference(g.output(), act, w, 256, 128, 8, "cache teardown cycle", 1e-3) && ok;
    }

    ggml_backend_free(be);
    std::printf("\nMXFP8 CUDA validation: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

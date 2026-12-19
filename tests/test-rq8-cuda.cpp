// tests/test-rq8-cuda.cpp
//
// Regression coverage for the native RQ8 tensor type (GGML_TYPE_RQ8):
//   * Q8_0-sized blocks stored in the RQ4-H32/sign rotated basis.
//   * MUL_MAT rotates activations per RQ8 tensor without any model-level flag.
//   * Mixed Q8_0 + RQ8 tensors in one graph keep independent semantics.
//   * GET_ROWS applies the inverse rotation and returns the original basis.
//   * CPU and CUDA backends agree with a reference implementation.
#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int QK = 32;
static constexpr int BLOCK_BYTES = 34;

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

static void butterfly32(float * v) {
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step << 1) {
            for (int j = i; j < i + step; ++j) {
                const float a = v[j];
                const float b = v[j + step];
                v[j] = a + b;
                v[j + step] = a - b;
            }
        }
    }
}

static void rht_forward32(const float * in, float * out, const float * signs) {
    for (int i = 0; i < 32; ++i) out[i] = in[i] * signs[i];
    butterfly32(out);
    constexpr float inv_sqrt32 = 0.1767766952966369f;
    for (int i = 0; i < 32; ++i) out[i] *= inv_sqrt32;
}

static void rht_inverse32(const float * in, float * out, const float * signs) {
    for (int i = 0; i < 32; ++i) out[i] = in[i];
    butterfly32(out);
    constexpr float inv_sqrt32 = 0.1767766952966369f;
    for (int i = 0; i < 32; ++i) out[i] *= signs[i] * inv_sqrt32;
}

// Build arbitrary valid Q8_0-layout blocks with an exact fp16 scale 1/64.
static double make_q8_rows(std::vector<uint8_t> & raw, int64_t N, int64_t K) {
    const int64_t nb = K / QK;
    raw.assign((size_t) N * nb * BLOCK_BYTES, 0);
    const ggml_fp16_t d16 = ggml_fp32_to_fp16(1.0f / 64.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t * blk = raw.data() + ((size_t) n * nb + b) * BLOCK_BYTES;
            std::memcpy(blk, &d16, sizeof(d16));
            for (int i = 0; i < QK; ++i) {
                const int code = (int) (((n * 13 + b * 7 + i * 5) % 15) - 7);
                blk[2 + i] = (uint8_t) (int8_t) code;
            }
        }
    }
    return 1.0 / 64.0;
}

static std::vector<float> dequant_stored_rows(const std::vector<uint8_t> & raw,
                                               int64_t N, int64_t K, double d) {
    const int64_t nb = K / QK;
    std::vector<float> w((size_t) N * K);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * blk = raw.data() + ((size_t) n * nb + b) * BLOCK_BYTES;
            for (int i = 0; i < QK; ++i) {
                const int8_t q = (int8_t) blk[2 + i];
                w[(size_t) n * K + b * QK + i] = (float) (d * (double) q);
            }
        }
    }
    return w;
}

static std::vector<float> inverse_rht_rows(const std::vector<float> & rotated,
                                           int64_t N, int64_t K, const float * signs) {
    std::vector<float> out((size_t) N * K);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t b = 0; b < K / QK; ++b) {
            rht_inverse32(&rotated[(size_t) n * K + b * QK],
                          &out[(size_t) n * K + b * QK], signs);
        }
    }
    return out;
}

static double rel_rmse(const std::vector<float> & got,
                       const std::vector<float> & ref,
                       int64_t M, int64_t N) {
    double err2 = 0.0, ref2 = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const double refv = ref[(size_t) m * N + n];
            const double diff = (double) got[(size_t) m * N + n] - refv;
            err2 += diff * diff;
            ref2 += refv * refv;
        }
    }
    return std::sqrt(err2 / std::max(ref2, 1e-30));
}

struct mm_runner {
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * out = nullptr;

    mm_runner(ggml_backend_t be, int64_t K, int64_t N, int64_t M, ggml_type a_type) : backend(be) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        GGML_ASSERT(ctx);
        a = ggml_new_tensor_2d(ctx, a_type, K, N);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        out = ggml_mul_mat(ctx, a, b);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
    }
    ~mm_runner() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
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

static bool run_rq8_mm(ggml_backend_t be, int64_t K, int64_t N, int64_t M, const char * label) {
    mm_runner g(be, K, N, M, GGML_TYPE_RQ8);
    std::vector<uint8_t> raw;
    const double d = make_q8_rows(raw, N, K);
    ggml_backend_tensor_set(g.a, raw.data(), 0, raw.size());
    std::vector<float> act((size_t) K * M);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            act[(size_t) m * K + k] = (float) (((k * 17 + m * 29) % 41) - 20) * 0.05f;
        }
    }
    ggml_backend_tensor_set(g.b, act.data(), 0, act.size() * sizeof(float));
    float signs[32];
    GGML_ASSERT(ggml_rq_get_signs(GGML_TYPE_RQ4, signs));
    ggml_rq_set_q8_rot(false);
    g.compute();
    const std::vector<float> got = g.output();

    const std::vector<float> wrot = dequant_stored_rows(raw, N, K, d);
    const std::vector<float> w = inverse_rht_rows(wrot, N, K, signs);
    std::vector<float> ref((size_t) N * M);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += (double) w[(size_t) n * K + k] * (double) act[(size_t) m * K + k];
            }
            ref[(size_t) m * N + n] = (float) sum;
        }
    }
    const double err = rel_rmse(got, ref, M, N);
    const bool ok = std::isfinite(err) && err < 0.015;
    std::printf("[%-24s] K=%-4lld N=%-4lld M=%-2lld rel_rmse=%.3e -> %s\n",
                label, (long long) K, (long long) N, (long long) M, err, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_rq8_mixed(ggml_backend_t be) {
    const int64_t K = 256, N = 64, M = 4;
    ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_tensor * a_q8  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, N);
    ggml_tensor * a_rq8 = ggml_new_tensor_2d(ctx, GGML_TYPE_RQ8, K, N);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * out_q8  = ggml_mul_mat(ctx, a_q8,  b);
    ggml_tensor * out_rq8 = ggml_mul_mat(ctx, a_rq8, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_q8);
    ggml_build_forward_expand(gf, out_rq8);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return false; }

    std::vector<uint8_t> raw_q8, raw_rq8;
    const double d = make_q8_rows(raw_q8, N, K);
    make_q8_rows(raw_rq8, N, K);
    ggml_backend_tensor_set(a_q8,  raw_q8.data(),  0, raw_q8.size());
    ggml_backend_tensor_set(a_rq8, raw_rq8.data(), 0, raw_rq8.size());
    std::vector<float> act((size_t) K * M);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            act[(size_t) m * K + k] = (float) (((k * 19 + m * 31) % 43) - 21) * 0.04f;
        }
    }
    ggml_backend_tensor_set(b, act.data(), 0, act.size() * sizeof(float));
    float signs[32];
    GGML_ASSERT(ggml_rq_get_signs(GGML_TYPE_RQ4, signs));
    ggml_rq_set_q8_rot(false);
    const bool compute_ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> got_q8((size_t) M * N), got_rq8((size_t) M * N);
    ggml_backend_tensor_get(out_q8,  got_q8.data(),  0, got_q8.size() * sizeof(float));
    ggml_backend_tensor_get(out_rq8, got_rq8.data(), 0, got_rq8.size() * sizeof(float));

    const std::vector<float> w_q8  = dequant_stored_rows(raw_q8, N, K, d);
    const std::vector<float> w_rq8 = inverse_rht_rows(dequant_stored_rows(raw_rq8, N, K, d), N, K, signs);
    std::vector<float> ref_q8((size_t) M * N), ref_rq8((size_t) M * N);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double s1 = 0.0, s2 = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double x = act[(size_t) m * K + k];
                s1 += (double) w_q8[(size_t) n * K + k] * x;
                s2 += (double) w_rq8[(size_t) n * K + k] * x;
            }
            ref_q8[(size_t) m * N + n] = (float) s1;
            ref_rq8[(size_t) m * N + n] = (float) s2;
        }
    }
    const double e_q8 = rel_rmse(got_q8, ref_q8, M, N);
    const double e_rq8 = rel_rmse(got_rq8, ref_rq8, M, N);
    const bool ok = compute_ok && std::isfinite(e_q8) && std::isfinite(e_rq8) &&
                    e_q8 < 0.015 && e_rq8 < 0.015;
    std::printf("[%-24s] K=%-4lld N=%-4lld M=%-2lld q8_err=%.3e rq8_err=%.3e -> %s\n",
                "mixed Q8_0+RQ8", (long long) K, (long long) N, (long long) M,
                e_q8, e_rq8, ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_rq8_get_rows(ggml_backend_t be) {
    const int64_t K = 256, N = 64, NR = 3;
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_RQ8, K, N);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NR);
    ggml_tensor * out = ggml_get_rows(ctx, a, idx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return false; }

    std::vector<uint8_t> raw;
    const double d = make_q8_rows(raw, N, K);
    ggml_backend_tensor_set(a, raw.data(), 0, raw.size());
    const int32_t rows[NR] = { 0, 7, 63 };
    ggml_backend_tensor_set(idx, rows, 0, sizeof(rows));
    ggml_rq_set_q8_rot(false);
    const bool compute_ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> got((size_t) K * NR);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    float signs[32];
    GGML_ASSERT(ggml_rq_get_signs(GGML_TYPE_RQ4, signs));
    const std::vector<float> wrot = dequant_stored_rows(raw, N, K, d);
    const std::vector<float> w = inverse_rht_rows(wrot, N, K, signs);
    double max_abs = 0.0;
    for (int64_t r = 0; r < NR; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            max_abs = std::max(max_abs, (double) std::fabs(got[(size_t) r * K + k] -
                                                           w[(size_t) rows[r] * K + k]));
        }
    }
    const bool ok = compute_ok && std::isfinite(max_abs) && max_abs < 1e-4;
    std::printf("[%-24s] K=%-4lld N=%-4lld rows=%lld max_abs=%.3e -> %s\n",
                "get_rows RQ8", (long long) K, (long long) N, (long long) NR,
                max_abs, ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_rq8_type_roundtrip() {
    const int64_t K = 64;
    const bool meta_ok = std::strcmp(ggml_type_name((ggml_type) GGML_TYPE_RQ8), "rq8") == 0 &&
                         ggml_blck_size((ggml_type) GGML_TYPE_RQ8) == QK &&
                         ggml_type_size((ggml_type) GGML_TYPE_RQ8) == BLOCK_BYTES;
    std::vector<float> x(K);
    for (int64_t i = 0; i < K; ++i) x[i] = std::sin((float) i * 0.37f) + 0.25f * std::cos((float) i * 0.11f);
    std::vector<uint8_t> buf(K / QK * BLOCK_BYTES);
    const size_t n = ggml_quantize_chunk((ggml_type) GGML_TYPE_RQ8, x.data(), buf.data(), 0, 1, K, nullptr);
    std::vector<float> y(K);
    const auto * traits = ggml_get_type_traits((ggml_type) GGML_TYPE_RQ8);
    const bool has_to_float = traits != nullptr && traits->to_float != nullptr;
    if (has_to_float) {
        traits->to_float(buf.data(), y.data(), K);
    }
    double err2 = 0.0, ref2 = 0.0;
    for (int64_t i = 0; i < K; ++i) {
        const double d = (double) y[i] - (double) x[i];
        err2 += d * d;
        ref2 += (double) x[i] * (double) x[i];
    }
    const double rms = std::sqrt(err2 / std::max(ref2, 1e-30));
    const bool ok = meta_ok && n == buf.size() && has_to_float && std::isfinite(rms) && rms < 0.05;
    std::printf("[%-24s] type=%s blck=%lld bytes=%zu n=%zu rms=%.3e -> %s\n",
                "RQ8 type roundtrip", ggml_type_name((ggml_type) GGML_TYPE_RQ8),
                (long long) ggml_blck_size((ggml_type) GGML_TYPE_RQ8), buf.size(), n, rms,
                ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_backend(ggml_backend_t be, const char * name, bool prefill_large) {
    bool ok = true;
    ok = run_rq8_mm(be, 256, 64, 4, name) && ok;
    ok = run_rq8_mm(be, 1024, 256, 1, "RQ8 decode") && ok;
    if (prefill_large) {
        ok = run_rq8_mm(be, 1024, 512, 16, "RQ8 shadow") && ok;
        ok = run_rq8_mm(be, 2048, 2048, 8, "RQ8 int8-large") && ok;
        ok = run_rq8_mm(be, 2048, 512, 8, "RQ8 int8-narrow") && ok;
    }
    ok = run_rq8_mixed(be) && ok;
    ok = run_rq8_get_rows(be) && ok;
    return ok;
}

int main() {
    ggml_backend_load_all();
    bool ok = run_rq8_type_roundtrip();
    int tested = 0;

    ggml_backend_t cuda = pick_backend_by_reg("CUDA");
    if (cuda) {
        ok = run_backend(cuda, "CUDA RQ8", true) && ok;
        ggml_backend_free(cuda);
        tested++;
    }
    ggml_backend_t cpu = pick_backend_by_reg("CPU");
    if (cpu) {
        ok = run_backend(cpu, "CPU RQ8", false) && ok;
        ggml_backend_free(cpu);
        tested++;
    }
    ggml_rq_set_q8_rot(false);
    if (!tested) {
        std::puts("No backend found; skipping RQ8 validation");
        return 0;
    }
    std::printf("\nRQ8 validation: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

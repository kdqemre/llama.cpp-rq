// tests/test-q8rot-cuda.cpp
//
// Regression coverage for the rotated-Q8 profile (rq.q8_rot):
//   * Q8_0 weight tensors stored in the RQ4 H32/sign rotated basis are
//     multiplied by forward-rotated activations in MUL_MAT (decode and prefill
//     on CUDA, plus CPU fallback).
//   * GET_ROWS applies the inverse rotation and returns the original basis.
//   * With the model flag disabled, MUL_MAT must not rotate activations.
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

// Exact fp16 scale 1/64 and small integer codes -> dequant is exact in float.
static double make_q8rot_rows(std::vector<uint8_t> & raw, int64_t N, int64_t K) {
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

static std::vector<float> dequant_rot_rows(const std::vector<uint8_t> & raw,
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

struct mm_runner {
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * out = nullptr;

    mm_runner(ggml_backend_t be, int64_t K, int64_t N, int64_t M) : backend(be) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        GGML_ASSERT(ctx);
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, N);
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

static bool run_mm(ggml_backend_t be, int64_t K, int64_t N, int64_t M, bool rotate, const char * label) {
    mm_runner g(be, K, N, M);
    std::vector<uint8_t> raw;
    const double d = make_q8rot_rows(raw, N, K);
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
    ggml_rq_set_q8_rot(rotate);
    g.compute();
    const std::vector<float> got = g.output();

    const std::vector<float> w = dequant_rot_rows(raw, N, K, d);
    std::vector<float> xf((size_t) K * M);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t b = 0; b < K / QK; ++b) {
            float tmp[32];
            if (rotate) {
                rht_forward32(&act[(size_t) m * K + b * QK], tmp, signs);
            } else {
                std::memcpy(tmp, &act[(size_t) m * K + b * QK], sizeof(tmp));
            }
            std::memcpy(&xf[(size_t) m * K + b * QK], tmp, sizeof(tmp));
        }
    }

    double err2 = 0.0, ref2 = 0.0;
    double unrot_err2 = 0.0;
    double max_abs = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0.0, ref_unrot = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double wv = w[(size_t) n * K + k];
                ref += wv * xf[(size_t) m * K + k];
                if (rotate) {
                    ref_unrot += wv * act[(size_t) m * K + k];
                }
            }
            const double gotv = got[(size_t) m * N + n];
            const double diff = gotv - ref;
            err2 += diff * diff;
            ref2 += ref * ref;
            max_abs = std::max(max_abs, std::fabs(diff));
            if (rotate) {
                const double du = gotv - ref_unrot;
                unrot_err2 += du * du;
            }
        }
    }
    const double rel_rmse = std::sqrt(err2 / std::max(ref2, 1e-30));
    const bool distinguishes = !rotate || std::sqrt(unrot_err2 / std::max(ref2, 1e-30)) > 0.05;
    const bool ok = std::isfinite(rel_rmse) && rel_rmse < 0.015 && distinguishes;
    std::printf("[%-28s] rotate=%d K=%-4lld N=%-4lld M=%-2lld rel_rmse=%.3e max_abs=%.3e -> %s\n",
                label, (int) rotate, (long long) K, (long long) N, (long long) M,
                rel_rmse, max_abs, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_get_rows(ggml_backend_t be) {
    const int64_t K = 256, N = 64, NR = 3;
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, N);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NR);
    ggml_tensor * out = ggml_get_rows(ctx, a, idx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return false; }

    std::vector<uint8_t> raw;
    const double d = make_q8rot_rows(raw, N, K);
    ggml_backend_tensor_set(a, raw.data(), 0, raw.size());
    const int32_t rows[NR] = { 0, 7, 63 };
    ggml_backend_tensor_set(idx, rows, 0, sizeof(rows));
    ggml_rq_set_q8_rot(true);
    const bool compute_ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> got((size_t) K * NR);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    float signs[32];
    GGML_ASSERT(ggml_rq_get_signs(GGML_TYPE_RQ4, signs));
    const std::vector<float> wrot = dequant_rot_rows(raw, N, K, d);
    double max_abs = 0.0;
    for (int64_t r = 0; r < NR; ++r) {
        for (int64_t b = 0; b < K / QK; ++b) {
            float exp[32];
            rht_inverse32(&wrot[(size_t) rows[r] * K + b * QK], exp, signs);
            for (int i = 0; i < 32; ++i) {
                max_abs = std::max(max_abs, (double) std::fabs(got[(size_t) r * K + b * QK + i] - exp[i]));
            }
        }
    }
    const bool ok = compute_ok && std::isfinite(max_abs) && max_abs < 1e-4;
    std::printf("[%-28s] K=%-4lld N=%-4lld rows=%lld max_abs=%.3e -> %s\n",
                "get_rows Q8R", (long long) K, (long long) N, (long long) NR,
                max_abs, ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_backend(ggml_backend_t be, const char * name, bool prefill_large) {
    bool ok = true;
    ok = run_mm(be, 256, 64, 4, true, name) && ok;
    ok = run_mm(be, 256, 64, 4, false, name) && ok;
    ok = run_mm(be, 1024, 256, 1, true, name) && ok;
    if (prefill_large) {
        // Small/medium shape: exercises the shape-adaptive Q8R FP16-shadow path.
        ok = run_mm(be, 1024, 512, 16, true, "CUDA Q8R shadow") && ok;
        // Large-both and narrow-large shapes: exercise the int8 MMQ path.
        ok = run_mm(be, 2048, 2048, 8, true, "CUDA Q8R int8-large") && ok;
        ok = run_mm(be, 2048, 512, 8, true, "CUDA Q8R int8-narrow") && ok;
    }
    ok = run_get_rows(be) && ok;
    return ok;
}

int main() {
    ggml_backend_load_all();
    bool ok = true;
    int tested = 0;

    ggml_backend_t cuda = pick_backend_by_reg("CUDA");
    if (cuda) {
        ok = run_backend(cuda, "CUDA Q8R", true) && ok;
        ggml_backend_free(cuda);
        tested++;
    }
    ggml_backend_t cpu = pick_backend_by_reg("CPU");
    if (cpu) {
        ok = run_backend(cpu, "CPU Q8R", false) && ok;
        ggml_backend_free(cpu);
        tested++;
    }
    ggml_rq_set_q8_rot(false);
    if (!tested) {
        std::puts("No backend found; skipping Q8R validation");
        return 0;
    }
    std::printf("\nQ8R validation: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

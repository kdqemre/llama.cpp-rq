// tests/test-rq-repack-cpu.cpp
//
// Phase 53 gate for the RQ CPU repack + AVX-VNNI path.
// Compares tensors allocated in the CPU_REPACK buffer against the same
// quantized bytes evaluated through the normal CPU buffer for all RQ types
// (RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ8/RQ6), MUL_MAT decode/prefill shapes,
// MUL_MAT_ID 3D expert tensors, degenerate/zero blocks and sign/rotation
// sensitive activations. Also checks that CPU_REPACK get_alloc_size covers the
// larger packed RQ2/RQ3/RQ3P16/RQ4 layouts.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu/rq-repack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;

static void fail(const std::string & msg) {
    std::printf("FAIL: %s\n", msg.c_str());
    ++g_failures;
}

static void enable_rq_repack_env() {
#ifdef _WIN32
    _putenv_s("GGML_RQ_REPACK", "1");
    _putenv_s("GGML_RQ_REPACK_RQ8", "1");
#else
    setenv("GGML_RQ_REPACK", "1", 1);
    setenv("GGML_RQ_REPACK_RQ8", "1", 1);
#endif
}

struct Rng {
    uint32_t state;
    explicit Rng(uint32_t seed) : state(seed ? seed : 0xC0FFEE01u) {}
    uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    float u() {
        return (next_u32() >> 8) * (1.0f / 16777216.0f);
    }
    float normalish() {
        // Sum of 6 uniforms -> near Gaussian, bounded, no extreme tails.
        return (u() + u() + u() + u() + u() + u() - 3.0f) * 0.7f;
    }
};

static std::vector<float> random_vec(size_t n, uint32_t seed) {
    Rng rng(seed);
    std::vector<float> v(n);
    for (float & x : v) x = rng.normalish();
    return v;
}

static std::string make_sign_pattern(int slot) {
    std::string s(32, '+');
    for (int i = 0; i < 32; ++i) {
        const uint32_t h = (uint32_t) i * 0x9E3779B1u + (uint32_t) (slot + 1) * 0x85EBCA6Bu;
        if (((h >> 16) & 3u) == 0u) {
            s[i] = '-';
        }
    }
    return s;
}

static bool set_rq_test_signs() {
    const std::string p2 = make_sign_pattern(0);
    const std::string p3 = make_sign_pattern(1);
    const std::string p4 = make_sign_pattern(2);
    const std::string p6 = make_sign_pattern(5);

    bool ok = true;
    ok &= ggml_rq_set_signs(GGML_TYPE_RQ2, p2.c_str());
    ok &= ggml_rq_set_signs(GGML_TYPE_RQ3, p3.c_str());
    ok &= ggml_rq_set_signs(GGML_TYPE_RQ4, p4.c_str());
    ok &= ggml_rq_set_signs(GGML_TYPE_RQ6, p6.c_str());

    const struct {
        enum ggml_type type;
        const std::string * pat;
    } checks[] = {
        { GGML_TYPE_RQ2,    &p2 },
        { GGML_TYPE_RQ3,    &p3 },
        { GGML_TYPE_RQ3P16, &p3 },
        { GGML_TYPE_RQ4,    &p4 },
        { GGML_TYPE_RQFP4,  &p4 },
        { GGML_TYPE_RQ8,    &p4 },
        { GGML_TYPE_RQ6,    &p6 },
    };
    for (const auto & c : checks) {
        float signs[32];
        if (!ggml_rq_get_signs(c.type, signs)) {
            ok = false;
            continue;
        }
        for (int i = 0; i < 32; ++i) {
            const float want = (*c.pat)[i] == '+' ? 1.0f : -1.0f;
            if (signs[i] != want) {
                ok = false;
            }
        }
    }
    if (!ok) {
        fail("RQ sign patterns: set/get or shared-slot mapping mismatch");
    }
    return ok;
}

static void ref_rht_forward(const float * in, float * out, const float signs[32]) {
    for (int i = 0; i < 32; ++i) {
        out[i] = in[i] * signs[i];
    }
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step << 1) {
            for (int j = i; j < i + step; ++j) {
                const float a = out[j];
                const float b = out[j + step];
                out[j]        = a + b;
                out[j + step] = a - b;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(32.0f);
    for (int i = 0; i < 32; ++i) {
        out[i] *= norm;
    }
}

static void ref_inv_rht(const float * in, float * out, const float signs[32]) {
    float t[32];
    std::memcpy(t, in, sizeof(t));
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step << 1) {
            for (int j = i; j < i + step; ++j) {
                const float a = t[j];
                const float b = t[j + step];
                t[j]        = a + b;
                t[j + step] = a - b;
            }
        }
    }
    const float norm = 1.0f / std::sqrt(32.0f);
    for (int i = 0; i < 32; ++i) {
        out[i] = t[i] * norm * signs[i];
    }
}

static void ref_quantize_act32_block(const float * x, rq_repack::act32 * out, bool fused_residual) {
    float res[32];
    int32_t sum_hi[2] = { 0, 0 };
    int32_t sum_lo[2] = { 0, 0 };
    float amax_hi = 0.0f;
    for (int j = 0; j < 32; ++j) amax_hi = std::max(amax_hi, std::fabs(x[j]));
    const float d_hi = amax_hi / 127.0f;
    const float id_hi = d_hi != 0.0f ? 1.0f / d_hi : 0.0f;
    for (int j = 0; j < 32; ++j) {
        int q = (int) std::roundf(x[j] * id_hi);
        q = std::max(-127, std::min(127, q));
        out->q_hi[j] = (int8_t) q;
        sum_hi[j >> 4] += q;
        res[j] = fused_residual ? std::fmaf(-d_hi, (float) q, x[j]) : (x[j] - d_hi * (float) q);
    }
    float amax_lo = 0.0f;
    for (int j = 0; j < 32; ++j) amax_lo = std::max(amax_lo, std::fabs(res[j]));
    const float d_lo = amax_lo / 127.0f;
    const float id_lo = d_lo != 0.0f ? 1.0f / d_lo : 0.0f;
    for (int j = 0; j < 32; ++j) {
        int q = (int) std::roundf(res[j] * id_lo);
        q = std::max(-127, std::min(127, q));
        out->q_lo[j] = (int8_t) q;
        sum_lo[j >> 4] += q;
    }
    out->d_hi         = d_hi;
    out->d_lo         = d_lo;
    out->bsum_half[0] = fused_residual
        ? std::fmaf(d_hi, (float) sum_hi[0], d_lo * (float) sum_lo[0])
        : (d_hi * (float) sum_hi[0] + d_lo * (float) sum_lo[0]);
    out->bsum_half[1] = fused_residual
        ? std::fmaf(d_hi, (float) sum_hi[1], d_lo * (float) sum_lo[1])
        : (d_hi * (float) sum_hi[1] + d_lo * (float) sum_lo[1]);
    out->bsum_full    = fused_residual
        ? std::fmaf(d_hi, (float) (sum_hi[0] + sum_hi[1]), d_lo * (float) (sum_lo[0] + sum_lo[1]))
        : (d_hi * (float) (sum_hi[0] + sum_hi[1]) + d_lo * (float) (sum_lo[0] + sum_lo[1]));
    out->_pad         = 0.0f;
}

static bool act32_equal(const rq_repack::act32 & a, const rq_repack::act32 & b) {
    return a.d_hi == b.d_hi &&
           a.d_lo == b.d_lo &&
           std::memcmp(a.q_hi, b.q_hi, sizeof(a.q_hi)) == 0 &&
           std::memcmp(a.q_lo, b.q_lo, sizeof(a.q_lo)) == 0 &&
           a.bsum_half[0] == b.bsum_half[0] &&
           a.bsum_half[1] == b.bsum_half[1] &&
           a.bsum_full    == b.bsum_full;
}

static void test_act32_quantizer_parity() {
    const enum ggml_type types[] = { GGML_TYPE_RQ2, GGML_TYPE_RQ3, GGML_TYPE_RQ4, GGML_TYPE_RQ3P16, GGML_TYPE_RQFP4 };
    for (enum ggml_type type : types) {
        float signs[32];
        if (!ggml_rq_get_signs(type, signs)) {
            fail("act32 parity: missing signs");
            continue;
        }

        std::vector<std::vector<float>> inputs;
        for (uint32_t seed = 0x51A00000u; seed < 0x51A00004u; ++seed) {
            inputs.push_back(random_vec(32, seed));
        }
        {
            std::vector<float> v(32, 0.0f); v[0] = 1.0f; inputs.push_back(v);
        }
        {
            std::vector<float> v(32, 0.0f); v[31] = -2.5f; inputs.push_back(v);
        }
        {
            std::vector<float> v(32);
            for (int i = 0; i < 32; ++i) v[i] = (i & 1) ? -1.0f : 1.0f;
            inputs.push_back(v);
        }
        // Inverse-RHT rows whose rotated coordinates straddle half-integer
        // quantization boundaries; verifies exact round-away-from-zero parity.
        for (int k = 0; k < 4; ++k) {
            float rot[32] = { 0 };
            rot[0] = 1.0f;
            rot[1] = std::nextafter((k + 0.5f) / 127.0f, 0.0f);
            std::vector<float> x(32);
            ref_inv_rht(rot, x.data(), signs);
            inputs.push_back(x);
        }

        for (size_t idx = 0; idx < inputs.size(); ++idx) {
            const float * x = inputs[idx].data();
            float rot[32];
            ref_rht_forward(x, rot, signs);
            rq_repack::act32 expected_fma;
            rq_repack::act32 expected_sep;
            std::memset(&expected_fma, 0, sizeof(expected_fma));
            std::memset(&expected_sep, 0, sizeof(expected_sep));
            ref_quantize_act32_block(rot, &expected_fma, true);
            ref_quantize_act32_block(rot, &expected_sep, false);

            rq_repack::act32 actual;
            std::memset(&actual, 0, sizeof(actual));
            rq_repack::quantize_act32_row(type, x, &actual, 32);

            if (!act32_equal(actual, expected_fma) && !act32_equal(actual, expected_sep)) {
                fail("act32 quantizer scalar/AVX2 parity mismatch type=" +
                     std::string(ggml_type_name(type)) + " row=" + std::to_string(idx) +
                     " d_hi=" + std::to_string(actual.d_hi) + "/" + std::to_string(expected_sep.d_hi) +
                     " d_lo=" + std::to_string(actual.d_lo) + "/" + std::to_string(expected_sep.d_lo));
            }
        }
    }
}

static size_t expected_packed_bytes(enum ggml_type type, int64_t rows, int64_t k) {
    const size_t row_tiles = (size_t) ((rows + 7) / 8);
    switch (type) {
        case GGML_TYPE_RQ2:
            return row_tiles * (size_t) (k / 256) * sizeof(rq_repack::block_rq2x8);
        case GGML_TYPE_RQ3:
            return row_tiles * (size_t) (k / 256) * sizeof(rq_repack::block_rq3x8);
        case GGML_TYPE_RQ4:
            return row_tiles * (size_t) (k / 256) * sizeof(rq_repack::block_rq4x8);
        case GGML_TYPE_RQ3P16:
            return row_tiles * (size_t) (k / 256) * sizeof(rq_repack::block_rq3p16x8);
        case GGML_TYPE_RQFP4:
            return row_tiles * (size_t) (k / 64) * sizeof(rq_repack::block_rqfp4x8);
        case GGML_TYPE_RQ8:
            return row_tiles * (size_t) (k / 32) * sizeof(rq_repack::block_rq8x8);
        case GGML_TYPE_RQ6:
            return row_tiles * (size_t) (k / 256) * sizeof(rq_repack::block_rq6x8);
        default:
            return 0;
    }
}

static ggml_backend_buffer_type_t get_cpu_repack_buft(void) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    ggml_backend_dev_get_extra_bufts_t get_extra =
        (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * bufts = get_extra(dev);
    if (!bufts) {
        return nullptr;
    }
    for (int i = 0; bufts[i] != nullptr; ++i) {
        if (std::strcmp(ggml_backend_buft_name(bufts[i]), "CPU_REPACK") == 0) {
            return bufts[i];
        }
    }
    return bufts[0];
}

static bool quantize_matrix(enum ggml_type type, const std::vector<float> & src,
                            int64_t nrows, int64_t k, std::vector<uint8_t> & q) {
    const size_t row_size = ggml_row_size(type, k);
    const size_t want = row_size * (size_t) nrows;
    q.resize(want);
    const size_t got = ggml_quantize_chunk(type, src.data(), q.data(), 0, nrows, k, nullptr);
    if (got != want) {
        fail(std::string("ggml_quantize_chunk returned ") + std::to_string(got) + ", expected " + std::to_string(want));
        return false;
    }
    return true;
}

struct Side {
    ggml_context *       ctx  = nullptr;
    ggml_tensor *        w    = nullptr;
    ggml_tensor *        x    = nullptr;
    ggml_tensor *        ids  = nullptr;
    ggml_tensor *        y    = nullptr;
    ggml_cgraph *        gf   = nullptr;
    ggml_backend_buffer_t buf_w    = nullptr;
    ggml_backend_buffer_t buf_rest = nullptr;
};

static void cleanup_side(Side & s) {
    if (s.buf_rest) {
        ggml_backend_buffer_free(s.buf_rest);
        s.buf_rest = nullptr;
    }
    if (s.buf_w) {
        ggml_backend_buffer_free(s.buf_w);
        s.buf_w = nullptr;
    }
    if (s.ctx) {
        ggml_free(s.ctx);
        s.ctx = nullptr;
    }
}

// Runs the same graph twice: once with w in the normal CPU buffer and once
// with w in the CPU_REPACK buffer. n_experts > 0 selects MUL_MAT_ID.
static bool compute_pair(ggml_backend_t be,
                         ggml_backend_buffer_type_t repack_buft,
                         enum ggml_type type,
                         int64_t k, int64_t rows, int64_t tokens,
                         int64_t n_used, int64_t n_experts,
                         const std::vector<uint8_t> & qweights,
                         const std::vector<float> & act,
                         const std::vector<int32_t> & ids,
                         std::vector<float> & out_ref,
                         std::vector<float> & out_rep,
                         std::string & err) {
    constexpr size_t META_MEM = 8 * 1024 * 1024;
    Side sides[2];

    for (int s = 0; s < 2; ++s) {
        struct ggml_init_params ip = { META_MEM, nullptr, true };
        sides[s].ctx = ggml_init(ip);
        if (!sides[s].ctx) {
            err = "ggml_init failed";
            cleanup_side(sides[0]);
            cleanup_side(sides[1]);
            return false;
        }

        ggml_context * ctx = sides[s].ctx;
        if (n_experts == 0) {
            sides[s].w = ggml_new_tensor_2d(ctx, type, k, rows);
            sides[s].x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
            sides[s].y = ggml_mul_mat(ctx, sides[s].w, sides[s].x);
        } else {
            sides[s].w   = ggml_new_tensor_3d(ctx, type, k, rows, n_experts);
            sides[s].x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, tokens);
            sides[s].ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, tokens);
            sides[s].y   = ggml_mul_mat_id(ctx, sides[s].w, sides[s].x, sides[s].ids);
        }
        sides[s].gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(sides[s].gf, sides[s].y);

        if (s == 1) {
            const size_t alloc_sz = ggml_backend_buft_get_alloc_size(repack_buft, sides[s].w);
            const size_t expect = expected_packed_bytes(type, rows, k) *
                                  (size_t) (n_experts == 0 ? 1 : n_experts);
            if (alloc_sz < expect) {
                err = "CPU_REPACK alloc_size too small: got " + std::to_string(alloc_sz) +
                      ", packed layout needs " + std::to_string(expect);
                cleanup_side(sides[0]);
                cleanup_side(sides[1]);
                return false;
            }
            sides[s].buf_w = ggml_backend_buft_alloc_buffer(repack_buft, alloc_sz);
            if (!sides[s].buf_w) {
                err = "CPU_REPACK buffer allocation failed";
                cleanup_side(sides[0]);
                cleanup_side(sides[1]);
                return false;
            }
            sides[s].w->buffer = sides[s].buf_w;
            sides[s].w->data   = ggml_backend_buffer_get_base(sides[s].buf_w);
            if (!sides[s].w->data ||
                ggml_backend_buffer_init_tensor(sides[s].buf_w, sides[s].w) != GGML_STATUS_SUCCESS) {
                err = "CPU_REPACK init_tensor failed";
                cleanup_side(sides[0]);
                cleanup_side(sides[1]);
                return false;
            }
            // RQ6 is intentionally served by the generic rotated-Q6_K path
            // (including the tiled prefill driver); a null extra is the expected
            // CPU_REPACK fallback and must still match the raw CPU path.
            const bool expect_repack = ggml_cpu_has_avx2() != 0 && type != GGML_TYPE_RQ6;
            const bool has_repack    = sides[s].w->extra != nullptr;
            if (has_repack != expect_repack) {
                err = expect_repack
                    ? "CPU_REPACK did not select an RQ repack kernel (extra == null)"
                    : "CPU_REPACK unexpectedly selected an RQ repack kernel without AVX2";
                cleanup_side(sides[0]);
                cleanup_side(sides[1]);
                return false;
            }
        }

        sides[s].buf_rest = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!sides[s].buf_rest) {
            err = "ggml_backend_alloc_ctx_tensors failed";
            cleanup_side(sides[0]);
            cleanup_side(sides[1]);
            return false;
        }
    }

    for (int s = 0; s < 2; ++s) {
        ggml_backend_tensor_set(sides[s].w, qweights.data(), 0, qweights.size());
        ggml_backend_tensor_set(sides[s].x, act.data(), 0, act.size() * sizeof(float));
        if (n_experts > 0) {
            ggml_backend_tensor_set(sides[s].ids, ids.data(), 0, ids.size() * sizeof(int32_t));
        }
    }

    for (int s = 0; s < 2; ++s) {
        if (ggml_backend_graph_compute(be, sides[s].gf) != GGML_STATUS_SUCCESS) {
            err = "ggml_backend_graph_compute failed";
            cleanup_side(sides[0]);
            cleanup_side(sides[1]);
            return false;
        }
    }

    const size_t out_n = (size_t) ggml_nelements(sides[0].y);
    out_ref.resize(out_n);
    out_rep.resize(out_n);
    ggml_backend_tensor_get(sides[0].y, out_ref.data(), 0, ggml_nbytes(sides[0].y));
    ggml_backend_tensor_get(sides[1].y, out_rep.data(), 0, ggml_nbytes(sides[1].y));

    cleanup_side(sides[0]);
    cleanup_side(sides[1]);
    return true;
}

static int report_compare(const std::string & label,
                          const std::vector<float> & ref,
                          const std::vector<float> & rep,
                          double nmse_tol, double max_rel_tol) {
    if (ref.size() != rep.size()) {
        fail(label + ": output size mismatch");
        return 1;
    }
    double num = 0.0, den = 0.0, max_abs = 0.0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(rep[i])) {
            finite = false;
        }
        const double d = (double) rep[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
        const double ad = std::fabs(d);
        if (ad > max_abs) max_abs = ad;
    }
    const double n = (double) ref.size();
    const double nmse = den > 1e-30 ? num / den : num;
    const double rms = std::sqrt(den / n);
    const bool ok = finite &&
                    num <= nmse_tol * den + 1e-12 * n &&
                    max_abs <= max_rel_tol * rms + 1e-4;
    std::printf("  %-62s nmse=%9.3e max=%9.3e rms=%9.3e %s\n",
                label.c_str(), nmse, max_abs, rms, ok ? "PASS" : "FAIL");
    if (!ok) {
        ++g_failures;
    }
    return ok ? 0 : 1;
}

static double nmse_tol_for(enum ggml_type type) {
    return type == GGML_TYPE_RQ8 ? 1e-3 : 1e-5;
}

static double max_rel_tol_for(enum ggml_type type) {
    return type == GGML_TYPE_RQ8 ? 0.10 : 0.02;
}

static void test_alloc_sizes(ggml_backend_buffer_type_t repack_buft) {
    const struct {
        enum ggml_type type;
        const char * name;
        bool expect_larger_than_raw;
    } types[] = {
        { GGML_TYPE_RQ2,    "rq2",    true  },
        { GGML_TYPE_RQ3,    "rq3",    true  },
        { GGML_TYPE_RQ3P16, "rq3p16", true  },
        { GGML_TYPE_RQ4,    "rq4",    true  },
        { GGML_TYPE_RQFP4,  "rqfp4",  false },
        { GGML_TYPE_RQ8,    "rq8",    false },
        { GGML_TYPE_RQ6,    "rq6",    false },
    };
    const struct {
        int64_t rows;
        int64_t k;
    } shapes[] = {
        {  8,  256 },
        { 16,  512 },
        { 16, 2048 },
    };
    const struct {
        int64_t rows;
        int64_t k;
    } fp4_shapes[] = {
        {  8,   64 },
        { 16,  128 },
        {  8,  192 },
    };

    for (const auto & t : types) {
        std::vector<std::pair<int64_t, int64_t>> cases;
        for (const auto & s : shapes) cases.push_back({ s.rows, s.k });
        if (t.type == GGML_TYPE_RQFP4) {
            for (const auto & s : fp4_shapes) cases.push_back({ s.rows, s.k });
        }

        for (const auto & sc : cases) {
            const int64_t rows = sc.first;
            const int64_t k    = sc.second;
            struct ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                fail("alloc_size test: ggml_init failed");
                return;
            }
            ggml_tensor * t2d = ggml_new_tensor_2d(ctx, t.type, k, rows);
            const size_t alloc = ggml_backend_buft_get_alloc_size(repack_buft, t2d);
            const size_t raw   = ggml_nbytes(t2d);
            const size_t want  = expected_packed_bytes(t.type, rows, k);
            bool ok = alloc >= want && alloc >= raw;
            if (t.expect_larger_than_raw) {
                ok = ok && alloc > raw;
            }
            if (!ok) {
                ++g_failures;
                std::printf("  alloc_size %-6s rows=%-2lld K=%-4lld raw=%zu alloc=%zu expected>=%zu FAIL%s\n",
                            t.name, (long long) rows, (long long) k, raw, alloc, want,
                            t.expect_larger_than_raw && alloc <= raw ? " (must exceed raw layout)" : "");
            } else if (t.expect_larger_than_raw && rows == 8 && k == 256) {
                std::printf("  alloc_size %-6s rows=%-2lld K=%-4lld raw=%zu alloc=%zu expected>=%zu PASS\n",
                            t.name, (long long) rows, (long long) k, raw, alloc, want);
            }
            ggml_free(ctx);
        }

        // 3D expert tensor allocation must scale with the number of experts.
        {
            const int64_t rows = 16, k = 512, n_experts = 3;
            struct ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                fail("alloc_size 3D test: ggml_init failed");
                return;
            }
            ggml_tensor * t3d = ggml_new_tensor_3d(ctx, t.type, k, rows, n_experts);
            const size_t alloc = ggml_backend_buft_get_alloc_size(repack_buft, t3d);
            const size_t want  = expected_packed_bytes(t.type, rows, k) * (size_t) n_experts;
            if (alloc < want) {
                ++g_failures;
                std::printf("  alloc_size %-6s 3D rows=%lld K=%lld experts=%lld alloc=%zu expected>=%zu FAIL\n",
                            t.name, (long long) rows, (long long) k, (long long) n_experts, alloc, want);
            }
            ggml_free(ctx);
        }
    }
}

static void test_mul_mat(ggml_backend_t be, ggml_backend_buffer_type_t repack_buft,
                         enum ggml_type type, int type_idx) {
    struct Shape { int64_t rows, tokens, k; };
    static const Shape shapes[] = {
        {  8, 1,  256 },
        { 16, 1,  512 },
        {  8, 4,  512 },
        { 16, 9, 2048 },
    };
    static const Shape rq8_shapes[] = {
        { 1024, 1,  256 },
        { 1024, 4,  512 },
        { 1024, 4, 1024 },
    };
    static const Shape fp4_shapes[] = {
        {  8, 1,   64 },
        { 16, 4,  128 },
        {  8, 9,  192 },
    };

    int case_idx = 0;
    auto run_shape = [&](const Shape & sh, uint32_t seed) {
        char dims[128];
        std::snprintf(dims, sizeof(dims), "%s MUL_MAT rows=%lld tokens=%lld K=%lld",
                      ggml_type_name(type), (long long) sh.rows, (long long) sh.tokens, (long long) sh.k);
        std::vector<float> w  = random_vec((size_t) (sh.rows * sh.k), seed);
        std::vector<float> x  = random_vec((size_t) (sh.k * sh.tokens), seed ^ 0x9E3779B9u);
        std::vector<uint8_t> q;
        if (!quantize_matrix(type, w, sh.rows, sh.k, q)) return;

        std::vector<float> out_ref, out_rep;
        std::vector<int32_t> no_ids;
        std::string err;
        if (!compute_pair(be, repack_buft, type, sh.k, sh.rows, sh.tokens, 1, 0, q, x, no_ids,
                          out_ref, out_rep, err)) {
            fail(std::string(dims) + ": " + err);
            return;
        }
        report_compare(dims, out_ref, out_rep, nmse_tol_for(type), max_rel_tol_for(type));
    };

    for (const auto & sh : shapes) {
        run_shape(sh, 0x10000000u + (uint32_t) type_idx * 0x1000u + (uint32_t) case_idx);
        ++case_idx;
    }
    if (type == GGML_TYPE_RQ8) {
        for (const auto & sh : rq8_shapes) {
            run_shape(sh, 0x10000000u + (uint32_t) type_idx * 0x1000u + (uint32_t) case_idx);
            ++case_idx;
        }
    }
    if (type == GGML_TYPE_RQFP4) {
        for (const auto & sh : fp4_shapes) {
            run_shape(sh, 0x10000000u + (uint32_t) type_idx * 0x1000u + (uint32_t) case_idx);
            ++case_idx;
        }
    }
}

static void test_mul_mat_id(ggml_backend_t be, ggml_backend_buffer_type_t repack_buft,
                            enum ggml_type type, int type_idx) {
    struct Shape { int64_t rows, k, n_experts, n_used, tokens; bool negative_id; };
    static const Shape shapes[] = {
        {  8,  256, 2, 1, 1, false },
        { 16,  512, 3, 2, 4, false },
        {  8, 2048, 4, 2, 1, true  },
        {  8,  256, 3, 2, 16, false },
    };
    static const Shape rq8_shapes[] = {
        { 512,  256, 2, 1, 1, false },
        { 512,  512, 2, 2, 4, false },
        { 512, 2048, 2, 2, 1, true  },
        { 512,  256, 2, 2, 16, false },
    };
    static const Shape fp4_shape = { 8, 128, 2, 1, 4, false };

    int case_idx = 0;
    auto run_shape = [&](const Shape & sh, uint32_t seed) {
        char dims[160];
        std::snprintf(dims, sizeof(dims), "%s MUL_MAT_ID rows=%lld K=%lld exp=%lld used=%lld tok=%lld",
                      ggml_type_name(type), (long long) sh.rows, (long long) sh.k,
                      (long long) sh.n_experts, (long long) sh.n_used, (long long) sh.tokens);

        const int64_t w_rows = sh.rows * sh.n_experts;
        std::vector<float> w = random_vec((size_t) (w_rows * sh.k), seed);
        std::vector<float> x = random_vec((size_t) (sh.k * sh.n_used * sh.tokens), seed ^ 0xA5A5A5A5u);
        std::vector<int32_t> ids((size_t) (sh.n_used * sh.tokens));
        for (int64_t tok = 0; tok < sh.tokens; ++tok) {
            for (int64_t e = 0; e < sh.n_used; ++e) {
                int32_t id = (int32_t) ((tok * 2 + e * 3 + 1) % sh.n_experts);
                if (sh.negative_id && tok == 0 && e == 0) {
                    id = -1;
                }
                ids[(size_t) (tok * sh.n_used + e)] = id;
            }
        }

        std::vector<uint8_t> q;
        if (!quantize_matrix(type, w, w_rows, sh.k, q)) return;

        std::vector<float> out_ref, out_rep;
        std::string err;
        if (!compute_pair(be, repack_buft, type, sh.k, sh.rows, sh.tokens, sh.n_used, sh.n_experts,
                          q, x, ids, out_ref, out_rep, err)) {
            fail(std::string(dims) + ": " + err);
            return;
        }
        report_compare(dims, out_ref, out_rep, nmse_tol_for(type), max_rel_tol_for(type));

        if (sh.negative_id) {
            // ids[0] == -1 must leave slot 0 of token 0 exactly zero.
            double max_zero = 0.0;
            for (int64_t r = 0; r < sh.rows; ++r) {
                const size_t idx = (size_t) r; // [r, slot=0, token=0]
                max_zero = std::max(max_zero, (double) std::fabs(out_rep[idx]));
            }
            if (!(max_zero <= 1e-6)) {
                ++g_failures;
                std::printf("  %s negative-id zero slot max=%.3e FAIL\n", dims, max_zero);
            }
        }
    };

    if (type == GGML_TYPE_RQ8) {
        for (const auto & sh : rq8_shapes) {
            run_shape(sh, 0x20000000u + (uint32_t) type_idx * 0x1000u + (uint32_t) case_idx);
            ++case_idx;
        }
    } else {
        for (const auto & sh : shapes) {
            run_shape(sh, 0x20000000u + (uint32_t) type_idx * 0x1000u + (uint32_t) case_idx);
            ++case_idx;
        }
    }
    if (type == GGML_TYPE_RQFP4) {
        run_shape(fp4_shape, 0x20000000u + (uint32_t) type_idx * 0x1000u + (uint32_t) case_idx);
    }
}

static void test_degenerate(ggml_backend_t be, ggml_backend_buffer_type_t repack_buft,
                            enum ggml_type type, int type_idx) {
    const int64_t rows = type == GGML_TYPE_RQ8 ? 1024 : 16;
    const int64_t tokens = 4;
    const int64_t k = (type == GGML_TYPE_RQFP4) ? 192 : 256;
    Rng rng(0x30000000u + (uint32_t) type_idx * 0x1000u);

    std::vector<float> w((size_t) (rows * k));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < k; ++i) {
            float v;
            switch (r) {
                case 0:  v = 0.0f; break;                                    // zero block
                case 1:  v = 1.0f; break;                                    // constant
                case 2:  v = (i & 1) ? -1.0f : 1.0f; break;                  // alternating
                case 3:  v = 1e-6f; break;                                   // tiny
                case 4:  v = (i == k / 2) ? 100.0f : 0.0f; break;            // impulse
                case 5:  v = -3.0f; break;                                   // negative constant
                case 6:  v = 0.0f; break;                                    // zero block in middle
                case 7:  v = ((i / 32) & 1) ? 10.0f : -10.0f; break;         // block sign flip
                default: v = rng.normalish(); break;
            }
            w[(size_t) (r * k + i)] = v;
        }
    }
    std::vector<float> x = random_vec((size_t) (k * tokens), 0x3000ABCDu + (uint32_t) type_idx);

    std::vector<uint8_t> q;
    if (!quantize_matrix(type, w, rows, k, q)) return;

    std::vector<float> out_ref, out_rep;
    std::vector<int32_t> no_ids;
    std::string err;
    std::string label = std::string(ggml_type_name(type)) + " degenerate blocks rows=" + std::to_string(rows) +
                        " tokens=4 K=" + std::to_string(k);
    if (!compute_pair(be, repack_buft, type, k, rows, tokens, 1, 0, q, x, no_ids,
                      out_ref, out_rep, err)) {
        fail(label + ": " + err);
        return;
    }
    report_compare(label, out_ref, out_rep, nmse_tol_for(type), max_rel_tol_for(type));

    // Rows 0 and 6 are all-zero: the repacked result must be exactly zero.
    double max_zero = 0.0;
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t r : { (int64_t) 0, (int64_t) 6 }) {
            max_zero = std::max(max_zero, (double) std::fabs(out_rep[(size_t) (r + t * rows)]));
        }
    }
    if (!(max_zero <= 1e-6)) {
        ++g_failures;
        std::printf("  %s zero-row check max=%.3e FAIL\n", label.c_str(), max_zero);
    }

    // Zero activations must also yield exact zero (and no NaN/Inf).
    std::vector<float> x_zero((size_t) (k * tokens), 0.0f);
    if (!compute_pair(be, repack_buft, type, k, rows, tokens, 1, 0, q, x_zero, no_ids,
                      out_ref, out_rep, err)) {
        fail(label + " zero-act: " + err);
        return;
    }
    std::vector<float> zeros(out_rep.size(), 0.0f);
    report_compare(label + " zero-act", zeros, out_rep, nmse_tol_for(type), max_rel_tol_for(type));
}

static void test_sign_rotation(ggml_backend_t be, ggml_backend_buffer_type_t repack_buft,
                               enum ggml_type type, int type_idx) {
    const int64_t rows = type == GGML_TYPE_RQ8 ? 1024 : 8;
    const int64_t tokens = 4;
    const int64_t k = (type == GGML_TYPE_RQFP4) ? 128 : 256;
    std::vector<float> w = random_vec((size_t) (rows * k), 0x40000000u + (uint32_t) type_idx * 0x1000u);
    std::vector<float> x((size_t) (k * tokens));
    for (int64_t i = 0; i < k; ++i) {
        x[(size_t) (0 * k + i)] = 1.0f;                       // all-ones
        x[(size_t) (1 * k + i)] = (i & 1) ? -1.0f : 1.0f;     // alternating signs
        x[(size_t) (2 * k + i)] = (i == 0) ? 1.0f : 0.0f;     // impulse at start
        x[(size_t) (3 * k + i)] = (i == k - 1) ? -1.0f : 0.0f; // impulse at end
    }

    std::vector<uint8_t> q;
    if (!quantize_matrix(type, w, rows, k, q)) return;

    std::vector<float> out_ref, out_rep;
    std::vector<int32_t> no_ids;
    std::string err;
    std::string label = std::string(ggml_type_name(type)) + " sign/rotation activations rows=" + std::to_string(rows) +
                        " tokens=4 K=" + std::to_string(k);
    if (!compute_pair(be, repack_buft, type, k, rows, tokens, 1, 0, q, x, no_ids,
                      out_ref, out_rep, err)) {
        fail(label + ": " + err);
        return;
    }
    report_compare(label, out_ref, out_rep, nmse_tol_for(type), max_rel_tol_for(type));
}

// RQ6 CPU AVX2 aktivasyon yolunu (quantize_row_q8_K_rq6_rot) ve tiled.cpp
// paylaşımlı aktivasyon önbelleğini doğrudan F32 ters-WHT referansıyla doğrular.
static void test_rq6_cpu_f32_ref_parity(ggml_backend_t be) {
    const int64_t k = 512;
    const int64_t m = 32;
    const int64_t tokens_list[] = { 1, 8, 16 };
    const struct ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_RQ6);
    GGML_ASSERT(tr && tr->to_float);

    for (int64_t n : tokens_list) {
        std::vector<float> w1 = random_vec((size_t) (m * k), 0x61000000u + (uint32_t) n);
        std::vector<float> w2 = random_vec((size_t) (m * k), 0x62000000u + (uint32_t) n);
        std::vector<float> x  = random_vec((size_t) (k * n), 0x63000000u + (uint32_t) n);
        std::vector<uint8_t> q1, q2;
        if (!quantize_matrix(GGML_TYPE_RQ6, w1, m, k, q1)) return;
        if (!quantize_matrix(GGML_TYPE_RQ6, w2, m, k, q2)) return;

        // Referans: ağırlıkları dequantize_row_rq6 ile F32'ye açıp tam F32 matmul hesapla.
        std::vector<float> dq1((size_t) (m * k)), dq2((size_t) (m * k));
        tr->to_float(q1.data(), dq1.data(), m * k);
        tr->to_float(q2.data(), dq2.data(), m * k);
        std::vector<float> ref((size_t) (m * n), 0.0f);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t r = 0; r < m; ++r) {
                double acc = 0.0;
                for (int64_t c = 0; c < k; ++c) {
                    acc += ((double) dq1[(size_t) (r * k + c)] + (double) dq2[(size_t) (r * k + c)]) *
                           (double) x[(size_t) (t * k + c)];
                }
                ref[(size_t) (t * m + r)] = (float) acc;
            }
        }

        // Aynı x aktivasyonuyla ardışık 2 RQ6 MUL_MAT (g_rq6_act_cache isabet testi).
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tw1 = ggml_new_tensor_2d(ctx, GGML_TYPE_RQ6, k, m);
        ggml_tensor * tw2 = ggml_new_tensor_2d(ctx, GGML_TYPE_RQ6, k, m);
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * y1  = ggml_mul_mat(ctx, tw1, tx);
        ggml_tensor * y2  = ggml_mul_mat(ctx, tw2, tx);
        ggml_tensor * out = ggml_add(ctx, y1, y2);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        GGML_ASSERT(buf);
        ggml_backend_tensor_set(tw1, q1.data(), 0, q1.size());
        ggml_backend_tensor_set(tw2, q2.data(), 0, q2.size());
        ggml_backend_tensor_set(tx,  x.data(),  0, x.size() * sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> got((size_t) (m * n));
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        report_compare("rq6 CPU AVX2+cache vs F32-ref n=" + std::to_string(n), ref, got, 1e-4, 5e-2);
    }
}

// Adım 6: act32 önbellek isabeti (aynı grafik içinde 2 ardışık MUL_MAT),
// aynı tamponda farklı veriyle 2. graph_compute çağrısında stale-hit koruması,
// ve 16-iş-parçacıklı MoE decode 2D dinamik iş bölümü + gemm_ptrs doğrulaması.
static void test_step6_cache_and_2d_dynamic(ggml_backend_t be, ggml_backend_buffer_type_t repack_buft) {
    // 1) act32 önbelleği + 2-geçişli stale-hit koruması (RQ4 ve RQ2 üzerinde)
    const enum ggml_type cache_types[] = { GGML_TYPE_RQ4, GGML_TYPE_RQ2, GGML_TYPE_RQ3, GGML_TYPE_RQ3P16, GGML_TYPE_RQFP4 };
    for (enum ggml_type type : cache_types) {
        const int64_t k = 512, rows = 64;
        for (int64_t tokens : { (int64_t) 1, (int64_t) 6 }) {
            std::vector<float> w1 = random_vec((size_t) (rows * k), 0x71000000u + (uint32_t) type * 13u + (uint32_t) tokens);
            std::vector<float> w2 = random_vec((size_t) (rows * k), 0x72000000u + (uint32_t) type * 13u + (uint32_t) tokens);
            std::vector<float> x1 = random_vec((size_t) (k * tokens), 0x73000000u + (uint32_t) tokens);
            std::vector<float> x2 = random_vec((size_t) (k * tokens), 0x74000000u + (uint32_t) tokens);
            std::vector<uint8_t> q1, q2;
            if (!quantize_matrix(type, w1, rows, k, q1)) return;
            if (!quantize_matrix(type, w2, rows, k, q2)) return;

            auto run_two_pass = [&](bool use_repack, std::vector<float> & pass1, std::vector<float> & pass2) -> bool {
                struct ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * tw1 = ggml_new_tensor_2d(ctx, type, k, rows);
                ggml_tensor * tw2 = ggml_new_tensor_2d(ctx, type, k, rows);
                ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
                ggml_tensor * y1  = ggml_mul_mat(ctx, tw1, tx);
                ggml_tensor * y2  = ggml_mul_mat(ctx, tw2, tx);
                ggml_tensor * out = ggml_add(ctx, y1, y2);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);

                ggml_backend_buffer_t bw1 = nullptr, bw2 = nullptr;
                if (use_repack) {
                    const size_t sz1 = ggml_backend_buft_get_alloc_size(repack_buft, tw1);
                    const size_t sz2 = ggml_backend_buft_get_alloc_size(repack_buft, tw2);
                    bw1 = ggml_backend_buft_alloc_buffer(repack_buft, sz1);
                    bw2 = ggml_backend_buft_alloc_buffer(repack_buft, sz2);
                    tw1->buffer = bw1; tw1->data = ggml_backend_buffer_get_base(bw1);
                    tw2->buffer = bw2; tw2->data = ggml_backend_buffer_get_base(bw2);
                    ggml_backend_buffer_init_tensor(bw1, tw1);
                    ggml_backend_buffer_init_tensor(bw2, tw2);
                }
                ggml_backend_buffer_t brest = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(tw1, q1.data(), 0, q1.size());
                ggml_backend_tensor_set(tw2, q2.data(), 0, q2.size());

                // 1. geçiş (x1 ile -> y1 miss, y2 hit)
                ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
                bool ok = (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                pass1.resize((size_t) (rows * tokens));
                ggml_backend_tensor_get(out, pass1.data(), 0, pass1.size() * sizeof(float));

                // 2. geçiş: AYNI tx tamponuna FARKLI x2 verisi yazılır -> yeni jenerasyon stale-hit engellemeli!
                ggml_backend_tensor_set(tx, x2.data(), 0, x2.size() * sizeof(float));
                ok = ok && (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                pass2.resize((size_t) (rows * tokens));
                ggml_backend_tensor_get(out, pass2.data(), 0, pass2.size() * sizeof(float));

                ggml_backend_buffer_free(brest);
                if (bw1) ggml_backend_buffer_free(bw1);
                if (bw2) ggml_backend_buffer_free(bw2);
                ggml_free(ctx);
                return ok;
            };

            std::vector<float> ref1, ref2, rep1, rep2;
            if (!run_two_pass(false, ref1, ref2) || !run_two_pass(true, rep1, rep2)) {
                fail("step6 cache 2-pass compute failed");
                continue;
            }
            const std::string base = std::string(ggml_type_name(type)) + " act32-cache tok=" + std::to_string(tokens);
            report_compare(base + " pass1", ref1, rep1, nmse_tol_for(type), max_rel_tol_for(type));
            report_compare(base + " pass2(stale-guard)", ref2, rep2, nmse_tol_for(type), max_rel_tol_for(type));
        }
    }

    // 2) 16-iş-parçacıklı MoE decode 2D dinamik iş bölümü + gemm_ptrs (m_eff=1,2,3,4) + id=-1
    ggml_backend_cpu_set_n_threads(be, 16);
    const enum ggml_type moe_types[] = { GGML_TYPE_RQ4, GGML_TYPE_RQ2, GGML_TYPE_RQ3, GGML_TYPE_RQ3P16, GGML_TYPE_RQFP4, GGML_TYPE_RQ8 };
    for (enum ggml_type type : moe_types) {
        const int64_t k = 512, rows = 256, n_experts = 16, n_used = 8;
        for (int64_t tokens : { (int64_t) 1, (int64_t) 7 }) {
            const int64_t w_rows = rows * n_experts;
            std::vector<float> w = random_vec((size_t) (w_rows * k), 0x81000000u + (uint32_t) type * 17u + (uint32_t) tokens);
            std::vector<float> x = random_vec((size_t) (k * n_used * tokens), 0x82000000u + (uint32_t) tokens);
            std::vector<int32_t> ids((size_t) (n_used * tokens));
            for (int64_t tok = 0; tok < tokens; ++tok) {
                for (int64_t e = 0; e < n_used; ++e) {
                    int32_t id = (int32_t) ((tok * 3 + e * 2) % n_experts);
                    if (tok == 0 && e == 0) id = -1; // -1 yuva sıfırlama kontrolü
                    ids[(size_t) (tok * n_used + e)] = id;
                }
            }
            std::vector<uint8_t> q;
            if (!quantize_matrix(type, w, w_rows, k, q)) continue;
            std::vector<float> out_ref, out_rep;
            std::string err;
            const std::string label = std::string(ggml_type_name(type)) + " 2D-dyn-MoE nth=16 tok=" + std::to_string(tokens);
            if (!compute_pair(be, repack_buft, type, k, rows, tokens, n_used, n_experts, q, x, ids, out_ref, out_rep, err)) {
                fail(label + ": " + err);
                continue;
            }
            report_compare(label, out_ref, out_rep, nmse_tol_for(type), max_rel_tol_for(type));
        }
    }
    ggml_backend_cpu_set_n_threads(be, 4);
}

// Adım 7 testi: (1) CPU_REPACK MUL_MAT_ID(up)+MUL_MAT_ID(gate)+SWIGLU_SPLIT füzyonu 0-ULP paritesi,
// (2) CPU MOE_WEIGHTED_SUM (MUL + n_exp*VIEW + (n_exp-1)*ADD) füzyonu 0-ULP paritesi.
static void test_step7_fusion_parity(ggml_backend_t be, ggml_backend_buffer_type_t repack_buft) {
    std::printf("\n[step7: mmid_swiglu + moe_weighted_sum CPU fusion 0-ULP parity]\n");
    ggml_backend_cpu_set_n_threads(be, 16);

    // 1) MUL_MAT_ID(up) + MUL_MAT_ID(gate) + SWIGLU_SPLIT (füzyonlu vs output-flag ile füzyon-dışı)
    const enum ggml_type act32_types[] = {
        GGML_TYPE_RQ4, GGML_TYPE_RQ2, GGML_TYPE_RQ3, GGML_TYPE_RQ3P16, GGML_TYPE_RQFP4
    };
    for (enum ggml_type type : act32_types) {
        const int64_t k = 512, rows = 256, n_experts = 16, n_used = 8;
        for (int64_t tokens : { (int64_t) 1, (int64_t) 7 }) {
            const int64_t w_rows = rows * n_experts;
            std::vector<float> wg = random_vec((size_t) (w_rows * k), 0x91000000u + (uint32_t) type * 19u + (uint32_t) tokens);
            std::vector<float> wu = random_vec((size_t) (w_rows * k), 0x92000000u + (uint32_t) type * 23u + (uint32_t) tokens);
            std::vector<float> x  = random_vec((size_t) (k * tokens), 0x93000000u + (uint32_t) tokens);
            std::vector<int32_t> ids((size_t) (n_used * tokens));
            for (int64_t tok = 0; tok < tokens; ++tok) {
                for (int64_t e = 0; e < n_used; ++e) {
                    int32_t id = (int32_t) ((tok * 5 + e * 3 + 1) % n_experts);
                    if (tok == 0 && e == 0) id = -1;
                    ids[(size_t) (tok * n_used + e)] = id;
                }
            }
            std::vector<uint8_t> qg, qu;
            if (!quantize_matrix(type, wg, w_rows, k, qg) || !quantize_matrix(type, wu, w_rows, k, qu)) continue;

            auto run_mmid_glu = [&](bool allow_fusion, std::vector<float> & out) -> bool {
                struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * twg  = ggml_new_tensor_3d(ctx, type, k, rows, n_experts);
                ggml_tensor * twu  = ggml_new_tensor_3d(ctx, type, k, rows, n_experts);
                ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, tokens);
                ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, tokens);
                ggml_tensor * up   = ggml_mul_mat_id(ctx, twu, tx, tids);
                ggml_tensor * gate = ggml_mul_mat_id(ctx, twg, tx, tids);
                if (!allow_fusion) {
                    // Çıkış bayrağı eklemek ggml_can_fuse_subgraph'ı kapatır -> füzyonsuz referans!
                    ggml_set_output(up);
                    ggml_set_output(gate);
                }
                ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, glu);

                const size_t szg = ggml_backend_buft_get_alloc_size(repack_buft, twg);
                const size_t szu = ggml_backend_buft_get_alloc_size(repack_buft, twu);
                ggml_backend_buffer_t bwg = ggml_backend_buft_alloc_buffer(repack_buft, szg);
                ggml_backend_buffer_t bwu = ggml_backend_buft_alloc_buffer(repack_buft, szu);
                twg->buffer = bwg; twg->data = ggml_backend_buffer_get_base(bwg);
                twu->buffer = bwu; twu->data = ggml_backend_buffer_get_base(bwu);
                ggml_backend_buffer_init_tensor(bwg, twg);
                ggml_backend_buffer_init_tensor(bwu, twu);

                ggml_backend_buffer_t brest = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(twg,  qg.data(),  0, qg.size());
                ggml_backend_tensor_set(twu,  qu.data(),  0, qu.size());
                ggml_backend_tensor_set(tx,   x.data(),   0, x.size() * sizeof(float));
                ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));

                bool ok = (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
                out.resize((size_t) (rows * n_used * tokens));
                ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));

                ggml_backend_buffer_free(brest);
                ggml_backend_buffer_free(bwg);
                ggml_backend_buffer_free(bwu);
                ggml_free(ctx);
                return ok;
            };

            std::vector<float> out_unfused, out_fused;
            if (!run_mmid_glu(false, out_unfused) || !run_mmid_glu(true, out_fused)) {
                fail("step7 mmid_swiglu compute failed");
                continue;
            }
            const std::string label = std::string(ggml_type_name(type)) + " fused-mmid-swiglu tok=" + std::to_string(tokens);
            bool exact = (out_unfused.size() == out_fused.size()) &&
                         (std::memcmp(out_unfused.data(), out_fused.data(), out_fused.size() * sizeof(float)) == 0);
            if (!exact) {
                ++g_failures;
                std::printf("  %-52s FAIL (not 0-ULP bit-exact!)\n", label.c_str());
                report_compare(label, out_unfused, out_fused, 1e-12, 1e-12);
            } else {
                std::printf("  %-52s 0-ULP BIT-EXACT PASS\n", label.c_str());
            }
        }
    }

    // 2) MOE_WEIGHTED_SUM füzyonu (MUL + 8*VIEW + 7*ADD): füzyonlu vs çıkış-bayraklı füzyonsuz 0-ULP
    for (int64_t tokens : { (int64_t) 1, (int64_t) 16 }) {
        const int64_t n_embd = 2048, n_exp = 8;
        std::vector<float> exp_in = random_vec((size_t) (n_embd * n_exp * tokens), 0x94000000u + (uint32_t) tokens);
        std::vector<float> w_in   = random_vec((size_t) (n_exp * tokens),          0x95000000u + (uint32_t) tokens);

        auto run_wsum = [&](bool allow_fusion, std::vector<float> & out) -> bool {
            struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * texp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_exp, tokens);
            ggml_tensor * tw   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_exp, tokens);
            ggml_tensor * prod = ggml_mul(ctx, texp, tw);
            if (!allow_fusion) {
                ggml_set_output(prod);
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, prod);
            ggml_tensor * views[8];
            for (int e = 0; e < n_exp; ++e) {
                views[e] = ggml_view_2d(ctx, prod, n_embd, tokens, prod->nb[2], (size_t) e * prod->nb[1]);
                ggml_build_forward_expand(gf, views[e]);
            }
            ggml_tensor * acc = views[0];
            for (int e = 1; e < n_exp; ++e) {
                acc = ggml_add(ctx, acc, views[e]);
                ggml_build_forward_expand(gf, acc);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(texp, exp_in.data(), 0, exp_in.size() * sizeof(float));
            ggml_backend_tensor_set(tw,   w_in.data(),   0, w_in.size() * sizeof(float));

            bool ok = (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            out.resize((size_t) (n_embd * tokens));
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return ok;
        };

        std::vector<float> out_unfused, out_fused;
        if (!run_wsum(false, out_unfused) || !run_wsum(true, out_fused)) {
            fail("step7 moe_weighted_sum compute failed");
            continue;
        }
        // GPU moe-weighted-reduction.cu (FMA) referansı ile 0-ULP + unfused MUL+ADD ile NMSE<1e-13
        std::vector<float> ref_fma((size_t) (n_embd * tokens));
        for (int64_t tok = 0; tok < tokens; ++tok) {
            for (int64_t i = 0; i < n_embd; ++i) {
                float acc = exp_in[(size_t) ((tok * n_exp + 0) * n_embd + i)] * w_in[(size_t) (tok * n_exp + 0)];
                for (int e = 1; e < n_exp; ++e) {
                    acc = std::fmaf(exp_in[(size_t) ((tok * n_exp + e) * n_embd + i)], w_in[(size_t) (tok * n_exp + e)], acc);
                }
                ref_fma[(size_t) (tok * n_embd + i)] = acc;
            }
        }
        const std::string label = "moe_weighted_sum n_exp=8 tok=" + std::to_string(tokens);
        bool exact_fma = (ref_fma.size() == out_fused.size()) &&
                         (std::memcmp(ref_fma.data(), out_fused.data(), out_fused.size() * sizeof(float)) == 0);
        if (!exact_fma) {
            ++g_failures;
            std::printf("  %-52s FAIL (not 0-ULP FMA exact!)\n", label.c_str());
            report_compare(label, ref_fma, out_fused, 1e-12, 1e-12);
        } else {
            report_compare(label + " vs unfused", out_unfused, out_fused, 1e-12, 1e-5);
        }
    }

    ggml_backend_cpu_set_n_threads(be, 4);
}

int main(void) {
    enable_rq_repack_env();
    const bool signs_ok = set_rq_test_signs();

    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) {
        fail("CPU backend initialization failed");
        return 1;
    }
    ggml_backend_cpu_set_n_threads(be, 4);
    ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft();
    if (!repack_buft) {
        fail("CPU_REPACK buffer type not available");
        ggml_backend_free(be);
        return 1;
    }
    std::printf("CPU_REPACK buft: %s\n", ggml_backend_buft_name(repack_buft));
    std::printf("CPU runtime: %s (expect RQ repack kernel: %s)\n",
                ggml_cpu_has_avx2() ? "AVX2" : "scalar/no-AVX2",
                ggml_cpu_has_avx2() ? "yes" : "no; raw CPU fallback");

    test_alloc_sizes(repack_buft);

    test_act32_quantizer_parity();
    test_rq6_cpu_f32_ref_parity(be);
    test_step6_cache_and_2d_dynamic(be, repack_buft);
    test_step7_fusion_parity(be, repack_buft);

    const struct {
        enum ggml_type type;
        const char * name;
    } types[] = {
        { GGML_TYPE_RQ2,    "rq2"    },
        { GGML_TYPE_RQ3,    "rq3"    },
        { GGML_TYPE_RQ3P16, "rq3p16" },
        { GGML_TYPE_RQ4,    "rq4"    },
        { GGML_TYPE_RQFP4,  "rqfp4"  },
        { GGML_TYPE_RQ8,    "rq8"    },
        { GGML_TYPE_RQ6,    "rq6"    },
    };

    for (int ti = 0; ti < (int) (sizeof(types) / sizeof(types[0])); ++ti) {
        const enum ggml_type type = types[ti].type;
        std::printf("\n[%s]\n", types[ti].name);
        test_mul_mat(be, repack_buft, type, ti);
        test_mul_mat_id(be, repack_buft, type, ti);
        test_degenerate(be, repack_buft, type, ti);
        test_sign_rotation(be, repack_buft, type, ti);
    }

    ggml_backend_free(be);
    std::printf("\nRQ repack CPU validation: %s (%d failure%s)\n",
                (g_failures == 0 && signs_ok) ? "PASS" : "FAIL",
                g_failures, g_failures == 1 ? "" : "s");
    return (g_failures == 0 && signs_ok) ? 0 : 1;
}

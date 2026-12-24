// Native RQ6 validation: CPU vs CUDA dequant/get_rows and MUL_MAT parity.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int64_t QK = 256;

static ggml_backend_t pick_backend(const char * name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), name) == 0) {
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

struct input { const char * name; const void * data; size_t nbytes; };

static std::vector<float> run(ggml_backend_t be, ggml_tensor * (*build)(ggml_context *),
                              const std::vector<input> & in, const char * out_name) {
    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * out = build(ctx);
    ggml_set_name(out, out_name);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);
    for (const auto & x : in) {
        ggml_tensor * t = ggml_get_tensor(ctx, x.name);
        GGML_ASSERT(t);
        ggml_backend_tensor_set(t, x.data, 0, x.nbytes);
    }
    GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
    ggml_tensor * dst = ggml_get_tensor(ctx, out_name);
    std::vector<float> r(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, r.data(), 0, r.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

static bool check(const std::vector<float> & a, const std::vector<float> & b, const char * label,
                  double tol_abs, double tol_nmse) {
    double max_abs = 0, num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)b[i] - (double)a[i];
        max_abs = std::max(max_abs, std::fabs(d));
        num += d*d; den += (double)a[i]*(double)a[i];
    }
    double nmse = den > 0 ? num/den : (num > 0 ? INFINITY : 0);
    bool ok = max_abs <= tol_abs && std::isfinite(nmse) && nmse <= tol_nmse;
    std::printf("[%-34s] N=%-7zu max_abs=%.3e nmse=%.3e -> %s\n", label, a.size(), max_abs, nmse, ok?"PASS":"FAIL");
    return ok;
}

static float frand(uint32_t & s) {
    s = s*1664525u + 1013904223u;
    return ((s >> 8) & 0xFFFFFFu) * (1.0f/0x1000000) * 2.0f - 1.0f;
}

static std::vector<uint8_t> pack_rq6(int64_t rows, int64_t cols, uint32_t seed, std::vector<float> & f32) {
    f32.resize(rows*cols);
    uint32_t s = seed;
    for (auto & v : f32) v = frand(s);
    std::vector<uint8_t> q(rows * (cols/QK) * ggml_type_size(GGML_TYPE_RQ6));
    size_t n = ggml_quantize_chunk(GGML_TYPE_RQ6, f32.data(), q.data(), 0, rows, cols, nullptr);
    GGML_ASSERT(n == q.size());
    return q;
}

struct mm { int64_t m, n, k; };
static mm g_mm;
static ggml_tensor * build_mm(ggml_context * ctx) {
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_RQ6, g_mm.k, g_mm.m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g_mm.k, g_mm.n);
    ggml_set_name(a, "a"); ggml_set_name(b, "b");
    return ggml_mul_mat(ctx, a, b);
}

struct gr { int64_t ncol, nrow; };
static gr g_gr;
static ggml_tensor * build_gr(ggml_context * ctx) {
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_RQ6, g_gr.ncol, g_gr.nrow);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, g_gr.nrow);
    ggml_set_name(a, "a"); ggml_set_name(idx, "idx");
    return ggml_get_rows(ctx, a, idx);
}

struct moe_cfg { int64_t k, m, n_expert, n_used, n_tokens; };
static moe_cfg g_moe;
static ggml_tensor * build_moe(ggml_context * ctx) {
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_RQ6, g_moe.k, g_moe.m, g_moe.n_expert);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, g_moe.k, 1, g_moe.n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, g_moe.n_used, g_moe.n_tokens);
    ggml_set_name(as, "as"); ggml_set_name(b, "b"); ggml_set_name(ids, "ids");
    return ggml_mul_mat_id(ctx, as, b, ids);
}

int main() {
    ggml_backend_load_all();
    char alt[33];
    for (int i = 0; i < 32; ++i) alt[i] = (i % 3 == 0) ? '+' : '-';
    alt[32] = '\0';
    if (!ggml_rq_set_signs(GGML_TYPE_RQ6, alt)) { std::puts("set_signs failed"); return 1; }

    ggml_backend_t cuda = pick_backend("CUDA");
    ggml_backend_t cpu = pick_backend("CPU");
    if (!cuda) { std::puts("CUDA backend not found; skipping RQ6"); return 0; }
    GGML_ASSERT(cpu);
    bool ok = true;

    for (int64_t n : {1, 64}) {
        g_mm = {32, n, 8*QK};
        std::vector<float> f32a, f32b(g_mm.k*g_mm.n);
        auto q = pack_rq6(g_mm.m, g_mm.k, 0x1234u + (uint32_t) n, f32a);
        uint32_t s = 0x5678u;
        for (auto & v : f32b) v = frand(s);
        std::vector<input> in = {{"a", q.data(), q.size()}, {"b", f32b.data(), f32b.size()*sizeof(float)}};
        auto a = run(cpu, build_mm, in, "out");
        auto b = run(cuda, build_mm, in, "out");
        char label[80]; std::snprintf(label, sizeof(label), "MUL_MAT n=%lld", (long long) n);
        ok = check(a, b, label, 1.0, n == 1 ? 2e-3 : 1e-4) && ok;
    }

    for (int64_t n_tokens : {1, 64}) {
        g_moe = {512, 32, 4, 2, n_tokens};
        const int64_t nrows = g_moe.m * g_moe.n_expert;
        std::vector<float> f32a;
        auto q = pack_rq6(nrows, g_moe.k, 0xbeefu + (uint32_t) n_tokens, f32a);
        std::vector<float> f32b((size_t) g_moe.k * g_moe.n_tokens);
        uint32_t s = 0xfaceu;
        for (auto & v : f32b) v = frand(s);
        std::vector<int32_t> ids((size_t) g_moe.n_used * g_moe.n_tokens);
        for (int64_t t = 0; t < g_moe.n_tokens; ++t) {
            for (int64_t e = 0; e < g_moe.n_used; ++e) {
                ids[t * g_moe.n_used + e] = (int32_t) ((e + 2*t) % g_moe.n_expert);
            }
        }
        std::vector<input> in = {
            {"as", q.data(), q.size()},
            {"b", f32b.data(), f32b.size()*sizeof(float)},
            {"ids", ids.data(), ids.size()*sizeof(int32_t)},
        };
        auto a = run(cpu, build_moe, in, "out");
        auto b = run(cuda, build_moe, in, "out");
        char label[80]; std::snprintf(label, sizeof(label), "MUL_MAT_ID n_tokens=%lld", (long long) n_tokens);
        ok = check(a, b, label, 1.0, 2e-3) && ok;
    }

    g_gr = {64*QK, 8};
    std::vector<float> f32a;
    auto q = pack_rq6(g_gr.nrow, g_gr.ncol, 0x9abcu, f32a);
    std::vector<int32_t> idx(g_gr.nrow);
    for (int32_t i = 0; i < g_gr.nrow; ++i) idx[i] = i;
    std::vector<input> in = {{"a", q.data(), q.size()}, {"idx", idx.data(), idx.size()*sizeof(int32_t)}};
    auto a = run(cpu, build_gr, in, "out");
    auto b = run(cuda, build_gr, in, "out");
    ok = check(a, b, "GET_ROWS dequant", 2e-3, 1e-6) && ok;

    double num = 0, den = 0;
    for (size_t i = 0; i < f32a.size(); ++i) { double d = b[i]-f32a[i]; num += d*d; den += (double)f32a[i]*f32a[i]; }
    std::printf("[GET_ROWS round-trip             ] nmse=%.4e\n", den>0 ? num/den : 0);

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    std::printf("\nRQ6 validation: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

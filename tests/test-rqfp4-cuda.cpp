// tests/test-rqfp4-cuda.cpp
//
// Validates the GGML_TYPE_RQFP4 CUDA kernels against the CPU reference backend by
// building the SAME ggml graph on both backends and diffing the float outputs.
// The CPU backend's mul_mat dispatches to ggml_vec_dot_rqfp4_f32 (F32 dequant dot,
// the reference), so a two-backend graph compare is exactly the desired
// CUDA-vs-CPU equivalence.
//
// Gates (each vs CPU):
//   (a) VEC_DOT generic MMVQ:  n=1, K=8 blocks  -> vec_dot_nvfp4_q8_1<true> (vecdotq.cuh)
//   (b) VEC_DOT generic MMVQ:  n=1, K=64 blocks (long K; RQFP4 has no ncols1
//       specialization -> generic path serves all n <= 8)
//   (c) PREFILL MMQ DP4A:      n=64            -> load_tiles_nvfp4 +
//       vec_dot_rqfp4_q8_1_dp4a (mmq-vec-dot.cuh) with DS4 y-sidecar min-term
//   (d) DEQUANT via get_rows   -> dequantize_rqfp4 vs CPU (exact dequant, tight bar)
//   (e) single-block dot print: n=1, m=1, K=64 -> standalone dot value analog of
//       the project_memory 50.12 hand-verified dot check (on synthetic data)
//
// Modeled on tests/test-rq3-k-l-cuda.cpp. Public GGML API only.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int64_t QK = 64; // == QK_RQFP4

static ggml_backend_t pick_backend_by_reg(const char * reg_name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t  reg = ggml_backend_dev_backend_reg(dev);
        if (std::strcmp(ggml_backend_reg_name(reg), reg_name) == 0) {
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

struct tensor_input { const char * name; const void * data; size_t nbytes; };

static std::vector<float> run_graph_float(ggml_backend_t backend,
                                          ggml_tensor * (*build_fn)(ggml_context *),
                                          const std::vector<tensor_input> & inputs,
                                          const char * dst_name)
{
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx);
    ggml_tensor * dst = build_fn(ctx);
    GGML_ASSERT(dst);
    ggml_set_name(dst, dst_name);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    for (const auto & in : inputs) {
        ggml_tensor * t = ggml_get_tensor(ctx, in.name);
        GGML_ASSERT(t);
        ggml_backend_tensor_set(t, in.data, 0, in.nbytes);
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_tensor * out = ggml_get_tensor(ctx, dst_name);
    GGML_ASSERT(out && out->type == GGML_TYPE_F32);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// Query a backend's supports_op for the graph built by build_fn (meta context, no data).
static bool backend_supports(ggml_backend_t backend, ggml_tensor * (*build_fn)(ggml_context *)) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx);
    ggml_tensor * dst = build_fn(ctx);
    const bool ok = ggml_backend_supports_op(backend, dst);
    ggml_free(ctx);
    return ok;
}

static bool diff(const std::vector<float> & cpu,
                 const std::vector<float> & cuda,
                 const char * label, double tol_abs, double tol_nmse)
{
    GGML_ASSERT(cpu.size() == cuda.size());
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        double d  = (double) cuda[i] - (double) cpu[i];
        double ad = std::fabs(d);
        if (ad > max_abs) max_abs = ad;
        num += d * d;
        den += (double) cpu[i] * (double) cpu[i];
    }
    double nmse = den > 0.0 ? num / den : (num > 0.0 ? INFINITY : 0.0);
    bool ok = (max_abs <= tol_abs) && std::isfinite(nmse) && (nmse <= tol_nmse);
    std::printf("[%-38s] N=%-6zu max_abs=%.3e (tol %.0e)  nmse=%.3e (tol %.0e) -> %s\n",
                label, cpu.size(), max_abs, tol_abs, nmse, tol_nmse, ok ? "PASS" : "FAIL");
    if (!ok) {
        for (size_t i = 0, shown = 0; i < cpu.size() && shown < 8; ++i) {
            if (std::fabs((double)cuda[i] - (double)cpu[i]) > tol_abs) {
                std::printf("    [%zu] cpu=%+.6f  cuda=%+.6f  d=%+.3e\n", i, cpu[i], cuda[i], cuda[i]-cpu[i]);
                ++shown;
            }
        }
    }
    return ok;
}

static float frand(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return ((state >> 8) & 0xFFFFFFu) * (float)(1.0 / 0x1000000) * 2.0f - 1.0f;
}

// Pack a [ncol, nrow] RQFP4 tensor on host via the public quantize API.
static std::vector<uint8_t> make_rqfp4(int64_t nrow, int64_t ncol, uint32_t seed,
                                       std::vector<float> & f32_out)
{
    GGML_ASSERT(ncol % QK == 0);
    f32_out.resize((size_t) nrow * ncol);
    uint32_t s = seed;
    for (auto & v : f32_out) v = frand(s);
    size_t row_bytes = (ncol / QK) * ggml_type_size(GGML_TYPE_RQFP4);
    std::vector<uint8_t> packed((size_t) nrow * row_bytes);
    size_t w = ggml_quantize_chunk(GGML_TYPE_RQFP4, f32_out.data(), packed.data(),
                                   0, nrow, ncol, nullptr);
    GGML_ASSERT(w == (size_t) nrow * row_bytes);
    return packed;
}

// (a/b/c/e) mul_mat: src0 = rqfp4 [k, m], src1 = F32 [k, n], dst = [m, n].
struct cfg_mulmat { int64_t m; int64_t n; int64_t k; };
static cfg_mulmat g_cur_mm = { 16, 1, 8 * QK };

static ggml_tensor * build_mul_mat(ggml_context * ctx) {
    const cfg_mulmat & c = g_cur_mm;
    ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_RQFP4, c.k, c.m);
    ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   c.k, c.n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_set_name(a, "a");
    ggml_set_name(b, "b");
    return out;
}

// (d) DEQUANT via get_rows: src0 = rqfp4 [ncol, nrow], idx = 0..nrow-1
struct cfg_getrows { int64_t ncol; int64_t nrow; };
static cfg_getrows g_gr = { 8 * QK, 4 };

static ggml_tensor * build_get_rows(ggml_context * ctx) {
    ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_RQFP4, g_gr.ncol, g_gr.nrow);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,    g_gr.nrow);
    ggml_tensor * out = ggml_get_rows(ctx, a, idx);
    ggml_set_name(a,   "a");
    ggml_set_name(idx, "idx");
    return out;
}

// (f) MUL_MAT_ID prefill: src0 = rqfp4 [k, m, n_mats] (experts stacked), src1 =
// F32 [k, 1, n_tokens], ids = I32 [1, n_tokens]. n_tokens > 8 (MMVQ MUL_MAT_ID cap
// on turing_plus) forces the MMQ id branch where the activation rotation applies.
struct cfg_mulmat_id { int64_t m; int64_t n_tokens; int64_t k; int64_t n_mats; };
static cfg_mulmat_id g_mmid = { 64, 64, 256, 2 };

static ggml_tensor * build_mul_mat_id(ggml_context * ctx) {
    const cfg_mulmat_id & c = g_mmid;
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_RQFP4, c.k, c.m, c.n_mats);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   c.k, 1, c.n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   1, c.n_tokens);
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_set_name(as,  "as");
    ggml_set_name(b,   "b");
    ggml_set_name(ids, "ids");
    return out;
}

int main(void)
{
    ggml_backend_load_all();
    ggml_backend_t be_cuda = pick_backend_by_reg("CUDA");
    if (!be_cuda) { std::puts("CUDA backend not found; skipping RQFP4 CUDA validation"); return 0; }
    ggml_backend_t be_cpu = pick_backend_by_reg("CPU");
    if (!be_cpu) be_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(be_cpu);

    bool ok = true;

    // (e) single-block dot: n=1, m=1, K=64 -> dst[0] is one standalone vec_dot
    {
        g_cur_mm = { 1, 1, QK };
        std::vector<float> f32_a, f32_b((size_t) g_cur_mm.k * g_cur_mm.n);
        auto packed = make_rqfp4(g_cur_mm.m, g_cur_mm.k, 0xBEEFu, f32_a);
        uint32_t s = 0xF00Du;
        for (auto & v : f32_b) v = frand(s);
        std::vector<tensor_input> in = {
            { "a", packed.data(), packed.size() },
            { "b", f32_b.data(),  f32_b.size() * sizeof(float) },
        };
        auto cpu  = run_graph_float(be_cpu,  build_mul_mat, in, "out");
        auto cuda = run_graph_float(be_cuda, build_mul_mat, in, "out");
        const double cpu0 = cpu[0], cuda0 = cuda[0];
        // CUDA MMVQ quantizes activations to q8 while CPU dot uses F32 src1:
        // single-64-block q8 noise stays ~1% of |dot|; gate 3% (deterministic seeds).
        const double tol = std::fmax(0.03 * std::fabs(cpu0), 0.05);
        const bool ok_e = std::fabs(cuda0 - cpu0) <= tol;
        std::printf("[%-38s] cpu=%+.6f cuda=%+.6f |d|=%.3e (tol %.3e) -> %s\n",
                "VECDOT single 64-block dot", cpu0, cuda0, std::fabs(cuda0-cpu0), tol, ok_e ? "PASS" : "FAIL");
        ok = ok_e && ok;
    }

    // (a) generic MMVQ: n=1, small K (8 blocks) -> vec_dot_nvfp4_q8_1<true>
    {
        g_cur_mm = { 16, 1, 8 * QK };
        std::vector<float> f32_a, f32_b((size_t) g_cur_mm.k * g_cur_mm.n);
        auto packed = make_rqfp4(g_cur_mm.m, g_cur_mm.k, 0xC0FFEEu, f32_a);
        uint32_t s = 0xA11CEu;
        for (auto & v : f32_b) v = frand(s);
        std::vector<tensor_input> in = {
            { "a", packed.data(), packed.size() },
            { "b", f32_b.data(),  f32_b.size() * sizeof(float) },
        };
        auto cpu  = run_graph_float(be_cpu,  build_mul_mat, in, "out");
        auto cuda = run_graph_float(be_cuda, build_mul_mat, in, "out");
        ok = diff(cpu, cuda, "VECDOT mul_mat n=1 smallK (generic MMVQ)", 1.0, 1e-3) && ok;
    }

    // (b) generic MMVQ long K: n=1, K=64 blocks (no ncols1 specialization for RQFP4)
    {
        g_cur_mm = { 16, 1, 64 * QK };
        std::vector<float> f32_a, f32_b((size_t) g_cur_mm.k * g_cur_mm.n);
        auto packed = make_rqfp4(g_cur_mm.m, g_cur_mm.k, 0x1234u, f32_a);
        uint32_t s = 0x5678u;
        for (auto & v : f32_b) v = frand(s);
        std::vector<tensor_input> in = {
            { "a", packed.data(), packed.size() },
            { "b", f32_b.data(),  f32_b.size() * sizeof(float) },
        };
        auto cpu  = run_graph_float(be_cpu,  build_mul_mat, in, "out");
        auto cuda = run_graph_float(be_cuda, build_mul_mat, in, "out");
        ok = diff(cpu, cuda, "VECDOT mul_mat n=1 largeK (generic MMVQ)", 1.0, 1e-3) && ok;
    }

    // (c) prefill: n=64 -> MMQ DP4A (load_tiles_nvfp4 + vec_dot_rqfp4_q8_1_dp4a)
    {
        g_cur_mm = { 32, 64, 8 * QK };
        std::vector<float> f32_a, f32_b((size_t) g_cur_mm.k * g_cur_mm.n);
        auto packed = make_rqfp4(g_cur_mm.m, g_cur_mm.k, 0x9ABCu, f32_a);
        uint32_t s = 0xDEF0u;
        for (auto & v : f32_b) v = frand(s);
        std::vector<tensor_input> in = {
            { "a", packed.data(), packed.size() },
            { "b", f32_b.data(),  f32_b.size() * sizeof(float) },
        };
        auto cpu  = run_graph_float(be_cpu,  build_mul_mat, in, "out");
        auto cuda = run_graph_float(be_cuda, build_mul_mat, in, "out");
        ok = diff(cpu, cuda, "VECDOT mul_mat n=64 (prefill MMQ MMA)", 1.0, 5e-3) && ok;
    }

    // (f) MUL_MAT_ID prefill: MMQ id branch (n_tokens=64 > turing MMVQ cap 8)
    {
        g_mmid = { 64, 64, 256, 2 };
        const cfg_mulmat_id & c = g_mmid;
        std::vector<float> f32_a;
        auto packed = make_rqfp4(c.m * c.n_mats, c.k, 0x77AAu, f32_a);
        std::vector<float> f32_b((size_t) c.k * c.n_tokens);
        uint32_t s = 0x33CCu;
        for (auto & v : f32_b) v = frand(s);
        std::vector<int32_t> ids(c.n_tokens);
        for (int64_t i = 0; i < c.n_tokens; ++i) ids[i] = (int32_t) (i % c.n_mats);
        std::vector<tensor_input> in = {
            { "as",  packed.data(), packed.size() },
            { "b",   f32_b.data(),  f32_b.size() * sizeof(float) },
            { "ids", ids.data(),    ids.size() * sizeof(int32_t) },
        };
        auto cpu  = run_graph_float(be_cpu,  build_mul_mat_id, in, "out");
        auto cuda = run_graph_float(be_cuda, build_mul_mat_id, in, "out");
        ok = diff(cpu, cuda, "MUL_MAT_ID n=64 prefill (MMQ id)", 2.0, 1e-2) && ok;
    }

    // (d) DEQUANT via get_rows: CUDA dequantize_rqfp4 vs CPU dequantize_row_rqfp4
    {
        g_gr = { 64 * QK, 8 };
        if (!backend_supports(be_cuda, build_get_rows)) {
            std::printf("[%-38s] CUDA backend rejects GET_ROWS -> FAIL\n",
                        "DEQUANT get_rows vs CPU (exact)");
            ok = false;
        } else {
            std::vector<float> f32_a;
            auto packed = make_rqfp4(g_gr.nrow, g_gr.ncol, 0x5A5Au, f32_a);
            std::vector<int32_t> idx(g_gr.nrow);
            for (int64_t i = 0; i < g_gr.nrow; ++i) idx[i] = (int32_t) i;
            std::vector<tensor_input> in = {
                { "a",   packed.data(), packed.size() },
                { "idx", idx.data(),    idx.size() * sizeof(int32_t) },
            };
            auto cpu  = run_graph_float(be_cpu,  build_get_rows, in, "out");
            auto cuda = run_graph_float(be_cuda, build_get_rows, in, "out");
            // get_rows dequant is an exact transform (no q8 re-quant): bit-tight bar.
            ok = diff(cpu, cuda, "DEQUANT get_rows vs CPU (exact)", 2e-3, 1e-6) && ok;
    
            // round-trip NMSE vs original FP32. Reference: 2.4e-3 on real 0.8B weights
            // (project_memory 50.8). Synthetic U(-1,1) data is a worst case for the
            // quant lattice (max-entropy vs bell-shaped weights): observed ~4.9e-3.
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < f32_a.size(); ++i) {
                double d = (double) cuda[i] - (double) f32_a[i];
                num += d * d; den += (double) f32_a[i] * (double) f32_a[i];
            }
            double nmse = den > 0.0 ? num / den : 0.0;
            bool rt_ok = nmse <= 1e-2;
            std::printf("[%-38s] N=%-7zu nmse=%.4e (tol %.0e) -> %s\n", "DEQUANT round-trip NMSE",
                        f32_a.size(), nmse, 1e-2, rt_ok ? "PASS" : "FAIL");
            ok = rt_ok && ok;
        }
    }

    ggml_backend_free(be_cuda);
    ggml_backend_free(be_cpu);
    std::printf("\nRQFP4 CUDA validation: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

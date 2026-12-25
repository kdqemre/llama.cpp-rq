// Tüm 7 RQ tipi (RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ6/RQ8) için CPU vs CUDA sayısal eşitlik testi:
//  1) Füzyonlu MMQ Gate+Up+SwiGLU (m=128, n=64), mmq-few (n=4, 16) ve MMVQ (n=1),
//  2) Hafif MUL_MAT+ADD (MMVQ_FUSION_BIAS, n=1) epilog eşitliği,
//  3) RMSNorm->MUL + paylaşımlı aktivasyon (3x MUL_MAT, Q/K/V deseni) scratch/önbellek eşitliği (n=1, 16, 64),
//  4) İki ardışık farklı aktivasyon ile önbellek bayatlama (stale-hit) koruması,
//  5) MoE MUL_MAT_ID Gate+Up+SwiGLU (16 uzman, top-4, n_tokens=1, 8, 16, 64) CPU vs CUDA eşitliği,
//  6) Tekil MoE MUL_MAT_ID mmq-few (ffn_down_exps: k=512 ksplit=false ve k=2048 ksplit=true, n=9/16/24,
//     id=-1 atlanan yuva sıfırlama + nentries>1024 hash-dışı bitmask çekirdeği) CPU vs CUDA eşitliği.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_t pick(const char * name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), name) == 0) {
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

struct cfg { ggml_type type; int64_t m; int64_t n; int64_t k; };
static cfg g_cfg;

static ggml_tensor * build_glu(ggml_context * ctx) {
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, g_cfg.type, g_cfg.k, g_cfg.m);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, g_cfg.type, g_cfg.k, g_cfg.m);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g_cfg.k, g_cfg.n);
    ggml_tensor * gate = ggml_mul_mat(ctx, wg, x);
    ggml_tensor * up   = ggml_mul_mat(ctx, wu, x);
    ggml_tensor * out  = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    ggml_set_name(wg, "wg"); ggml_set_name(wu, "wu"); ggml_set_name(x, "x");
    return out;
}

static std::vector<float> run(ggml_backend_t be, const std::vector<uint8_t> & wg,
                              const std::vector<uint8_t> & wu, const std::vector<float> & x) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * out = build_glu(ctx);
    ggml_set_name(out, "out");
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(ggml_get_tensor(ctx, "wg"), wg.data(), 0, wg.size());
    ggml_backend_tensor_set(ggml_get_tensor(ctx, "wu"), wu.data(), 0, wu.size());
    ggml_backend_tensor_set(ggml_get_tensor(ctx, "x"), x.data(), 0, x.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
    ggml_tensor * o = ggml_get_tensor(ctx, "out");
    std::vector<float> res(ggml_nelements(o));
    ggml_backend_tensor_get(o, res.data(), 0, res.size()*sizeof(float));
    ggml_backend_buffer_free(buf); ggml_free(ctx);
    return res;
}

// RMSNorm -> MUL + 3x MUL_MAT (Q/K/V) + ADD grafiği: hem RMSNorm scratch (graph_optimize),
// hem MMVQ/MMQ/mmq-few önbelleği, hem de n=1'de MMVQ_FUSION_BIAS (MUL_MAT + ADD) epilogunu
// iki ardışık farklı girdiyle (x1, x2 -> stale-hit koruması) tek grafikte doğrular.
static std::vector<float> run_norm_qkv_bias(
        ggml_backend_t be, ggml_backend_t cpu_fallback, ggml_type t, int64_t m, int64_t n, int64_t k,
        const std::vector<uint8_t> & wq, const std::vector<uint8_t> & wk, const std::vector<uint8_t> & wv,
        const std::vector<float> & nw, const std::vector<float> & x1, const std::vector<float> & x2,
        const std::vector<float> & bias) {
    ggml_init_params ip_w = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx_w = ggml_init(ip_w);
    ggml_tensor * t_wq = ggml_new_tensor_2d(ctx_w, t, k, m);
    ggml_tensor * t_wk = ggml_new_tensor_2d(ctx_w, t, k, m);
    ggml_tensor * t_wv = ggml_new_tensor_2d(ctx_w, t, k, m);
    ggml_tensor * t_nw = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, k);
    ggml_tensor * t_x  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, k, n);
    ggml_tensor * t_b  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, m, n);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, be);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(t_wq, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(t_wk, wk.data(), 0, wk.size());
    ggml_backend_tensor_set(t_wv, wv.data(), 0, wv.size());
    ggml_backend_tensor_set(t_nw, nw.data(), 0, nw.size()*sizeof(float));
    ggml_backend_tensor_set(t_b,  bias.data(), 0, bias.size()*sizeof(float));

    ggml_init_params ip_g = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(ip_g);
    ggml_tensor * rn  = ggml_rms_norm(ctx_g, t_x, 1e-5f);
    ggml_tensor * cur = ggml_mul(ctx_g, rn, t_nw);
    ggml_tensor * q   = ggml_add(ctx_g, ggml_mul_mat(ctx_g, t_wq, cur), t_b);
    ggml_tensor * kv  = ggml_add(ctx_g, ggml_mul_mat(ctx_g, t_wk, cur), ggml_mul_mat(ctx_g, t_wv, cur));
    ggml_tensor * out = ggml_add(ctx_g, q, kv);

    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, out);

    // Gerçek sched/graph_optimize akışı: convert scratch + alloc_deps aktifleşir (son backend CPU olmalı).
    ggml_backend_t backends[2] = { be, cpu_fallback };
    const int n_backends = (be == cpu_fallback) ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);
    GGML_ASSERT(sched);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));

    // 1. çalışma (x1 -> önbellek/scratch ısınır)
    ggml_backend_tensor_set(t_x, x1.data(), 0, x1.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    // 2. çalışma (aynı t_x adresinde farklı x2 verisi -> generation/clear stale-hit koruması testi)
    ggml_backend_tensor_set(t_x, x2.data(), 0, x2.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
    ggml_backend_sched_free(sched);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return res;
}

// MoE MUL_MAT_ID Gate+Up+SwiGLU grafiği (n_exp uzman, top-k=n_used, n_tok jeton):
// MMVQ (n_tok=1,8) ve füzyonlu/önbellekli MMQ MUL_MAT_ID (n_tok=16,64) yollarını
// iki ardışık farklı girdi + farklı yönlendirme (stale-hit testi) ile doğrular.
static std::vector<float> run_moe_glu(
        ggml_backend_t be, ggml_backend_t cpu_fallback, ggml_type t,
        int64_t m, int64_t k, int64_t n_exp, int64_t n_used, int64_t n_tok,
        const std::vector<uint8_t> & wg, const std::vector<uint8_t> & wu,
        const std::vector<float> & x1, const std::vector<int32_t> & ids1,
        const std::vector<float> & x2, const std::vector<int32_t> & ids2) {
    ggml_init_params ip_w = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx_w = ggml_init(ip_w);
    ggml_tensor * t_wg  = ggml_new_tensor_3d(ctx_w, t, k, m, n_exp);
    ggml_tensor * t_wu  = ggml_new_tensor_3d(ctx_w, t, k, m, n_exp);
    ggml_tensor * t_x   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, k, 1, n_tok);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, be);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(t_wg, wg.data(), 0, wg.size());
    ggml_backend_tensor_set(t_wu, wu.data(), 0, wu.size());

    ggml_init_params ip_g = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(ip_g);
    ggml_tensor * gate = ggml_mul_mat_id(ctx_g, t_wg, t_x, t_ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx_g, t_wu, t_x, t_ids);
    ggml_tensor * out  = ggml_glu_split(ctx_g, gate, up, GGML_GLU_OP_SWIGLU);

    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backends[2] = { be, cpu_fallback };
    const int n_backends = (be == cpu_fallback) ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);
    GGML_ASSERT(sched);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));

    // 1. çalışma (x1, ids1)
    ggml_backend_tensor_set(t_x,   x1.data(),   0, x1.size()*sizeof(float));
    ggml_backend_tensor_set(t_ids, ids1.data(), 0, ids1.size()*sizeof(int32_t));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    // 2. çalışma (farklı aktivasyon + farklı uzman yönlendirmesi)
    ggml_backend_tensor_set(t_x,   x2.data(),   0, x2.size()*sizeof(float));
    ggml_backend_tensor_set(t_ids, ids2.data(), 0, ids2.size()*sizeof(int32_t));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
    ggml_backend_sched_free(sched);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return res;
}

// Tekil MoE MUL_MAT_ID (ffn_down_exps deseni: src1 şekli [k, n_used, n_tok]):
// n_tok in [9..24] iken CUDA mmq-few MoE yolunu (hem ksplit=false hem ksplit=true,
// hem hash hem bitmask çekirdeği ve id=-1 atlanan yuva sıfırlamasını) doğrular.
static std::vector<float> run_moe_down(
        ggml_backend_t be, ggml_backend_t cpu_fallback, ggml_type t,
        int64_t m, int64_t k, int64_t n_exp, int64_t n_used, int64_t n_tok,
        const std::vector<uint8_t> & w,
        const std::vector<float> & x1, const std::vector<int32_t> & ids1,
        const std::vector<float> & x2, const std::vector<int32_t> & ids2) {
    ggml_init_params ip_w = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx_w = ggml_init(ip_w);
    ggml_tensor * t_w   = ggml_new_tensor_3d(ctx_w, t, k, m, n_exp);
    ggml_tensor * t_x   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, k, n_used, n_tok);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, n_used, n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, be);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(t_w, w.data(), 0, w.size());

    ggml_init_params ip_g = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(ip_g);
    ggml_tensor * out = ggml_mul_mat_id(ctx_g, t_w, t_x, t_ids);

    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backends[2] = { be, cpu_fallback };
    const int n_backends = (be == cpu_fallback) ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);
    GGML_ASSERT(sched);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));

    // 1. çalışma (tüm yuvalar aktif -> çıktı tamponu sıfır olmayan değerlerle dolar)
    ggml_backend_tensor_set(t_x,   x1.data(),   0, x1.size()*sizeof(float));
    ggml_backend_tensor_set(t_ids, ids1.data(), 0, ids1.size()*sizeof(int32_t));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    // 2. çalışma (id=-1 atlanan yuvalar içerir -> dst sıfırlama + WHT-32 doğruluğu)
    ggml_backend_tensor_set(t_x,   x2.data(),   0, x2.size()*sizeof(float));
    ggml_backend_tensor_set(t_ids, ids2.data(), 0, ids2.size()*sizeof(int32_t));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
    ggml_backend_sched_free(sched);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return res;
}

static bool check_skipped_zero(const std::vector<float> & y, const std::vector<int32_t> & ids,
                               int64_t m, int64_t n_used, int64_t n_tok, const char * label) {
    float max_nz = 0.0f;
    for (int64_t tok = 0; tok < n_tok; ++tok) {
        for (int64_t s = 0; s < n_used; ++s) {
            if (ids[tok*n_used + s] < 0) {
                const size_t base = (size_t) ((tok*n_used + s) * m);
                for (int64_t r = 0; r < m; ++r) {
                    max_nz = std::max(max_nz, std::fabs(y[base + r]));
                }
            }
        }
    }
    if (max_nz != 0.0f) {
        std::printf("[%-46s] SKIPPED-SLOT NONZERO max=%.3e -> FAIL\n", label, max_nz);
        return false;
    }
    return true;
}

static bool diff(const std::vector<float> & a, const std::vector<float> & b, const char * label) {
    double num=0, den=0, mx=0, refmax=0;
    for (size_t i=0;i<a.size();++i) {
        double d=(double)b[i]-a[i];
        num+=d*d; den+=(double)a[i]*a[i];
        mx=std::max(mx,std::fabs(d));
        refmax=std::max(refmax,std::fabs((double)a[i]));
    }
    double nmse = den > 0 ? num/den : (num > 0 ? INFINITY : 0);
    bool ok = mx <= 0.01 * refmax && std::isfinite(nmse) && nmse <= 1e-2;
    std::printf("[%-46s] n=%zu max=%.3e refmax=%.3e nmse=%.3e -> %s\n", label, a.size(), mx, refmax, nmse, ok?"PASS":"FAIL");
    return ok;
}

static std::vector<uint8_t> quant(ggml_type t, int64_t m, int64_t k, std::vector<float> & f, float phase = 0.0f) {
    f.resize((size_t)m*k);
    for (size_t i=0;i<f.size();++i) f[i]=std::sin(float(i)*0.013f + phase);
    size_t rb=(size_t)(k/ggml_blck_size(t))*ggml_type_size(t);
    std::vector<uint8_t> q((size_t)m*rb);
    size_t w=ggml_quantize_chunk(t, f.data(), q.data(), 0, m, k, nullptr);
    GGML_ASSERT(w==q.size());
    return q;
}

int main(void) {
    ggml_backend_load_all();
    ggml_backend_t cuda=pick("CUDA"), cpu=pick("CPU");
    if (!cuda) { std::puts("CUDA backend not found; skipping"); return 0; }
    if (!cpu) cpu=ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    const ggml_type types[] = {GGML_TYPE_RQ2, GGML_TYPE_RQ3, GGML_TYPE_RQ4, GGML_TYPE_RQFP4, GGML_TYPE_RQ3P16, GGML_TYPE_RQ6, GGML_TYPE_RQ8};
    // n=1 (MMVQ), n=4 (mmq-few ncg=1), n=16 (mmq-few ncg=2), n=64 (tam füzyonlu MMQ) kapsanır.
    const int64_t ns[] = {1,4,16,64};
    bool ok=true;
    for (ggml_type t : types) {
        // 1) Tüm 7 RQ tipi için m=128 non-fallback füzyonlu MMQ Gate+Up+SwiGLU + mmq-few + MMVQ doğrulaması.
        const int64_t m = 128;
        std::vector<float> f1, f2, f3;
        auto wg = quant(t, m, 256, f1, 0.0f);
        auto wu = quant(t, m, 256, f2, 0.7f);
        auto wv = quant(t, m, 256, f3, 1.4f);
        for (int64_t n : ns) {
            g_cfg = {t, m, n, 256};
            std::vector<float> x((size_t)256*n);
            for (size_t i=0;i<x.size();++i) x[i]=std::sin(float(i)*0.017f)+0.1f;
            auto a=run(cpu,wg,wu,x), b=run(cuda,wg,wu,x);
            char label[96]; std::snprintf(label,sizeof(label),"%s GLU split (m=%lld,n=%lld)", ggml_type_name(t), (long long)m, (long long)n);
            ok = diff(a,b,label) && ok;
        }
        // 2) RMSNorm->MUL scratch + 3x MUL_MAT aktivasyon önbelleği + MUL_MAT+ADD bias epilogu (n=1, 16, 64).
        std::vector<float> nw(256);
        for (size_t i=0;i<nw.size();++i) nw[i] = 0.8f + 0.3f*std::cos(float(i)*0.031f);
        const int64_t qkv_ns[] = {1, 16, 64};
        for (int64_t n : qkv_ns) {
            std::vector<float> x1((size_t)256*n), x2((size_t)256*n), bias((size_t)m*n);
            for (size_t i=0;i<x1.size();++i) {
                x1[i] = std::cos(float(i)*0.019f) - 0.15f;
                x2[i] = std::sin(float(i)*0.029f) + 0.35f;
            }
            for (size_t i=0;i<bias.size();++i) bias[i] = 0.25f*std::sin(float(i)*0.023f);
            auto a = run_norm_qkv_bias(cpu,  cpu, t, m, n, 256, wg, wu, wv, nw, x1, x2, bias);
            auto b = run_norm_qkv_bias(cuda, cpu, t, m, n, 256, wg, wu, wv, nw, x1, x2, bias);
            char label[96]; std::snprintf(label,sizeof(label),"%s Norm+QKV+Bias (m=%lld,n=%lld)", ggml_type_name(t), (long long)m, (long long)n);
            ok = diff(a,b,label) && ok;
        }
        // 3) MoE MUL_MAT_ID Gate+Up+SwiGLU (16 uzman, top-4, n_tok=1, 8, 16, 64).
        const int64_t n_exp = 16, n_used = 4;
        std::vector<float> fm1, fm2;
        auto mwg = quant(t, m * n_exp, 256, fm1, 0.3f);
        auto mwu = quant(t, m * n_exp, 256, fm2, 1.1f);
        const int64_t moe_ns[] = {1, 8, 16, 64};
        for (int64_t n_tok : moe_ns) {
            std::vector<float> x1((size_t)256*n_tok), x2((size_t)256*n_tok);
            std::vector<int32_t> ids1((size_t)n_used*n_tok), ids2((size_t)n_used*n_tok);
            for (size_t i=0;i<x1.size();++i) {
                x1[i] = std::sin(float(i)*0.021f) + 0.2f;
                x2[i] = std::cos(float(i)*0.017f) - 0.1f;
            }
            for (int64_t tok=0; tok<n_tok; ++tok) {
                for (int64_t s=0; s<n_used; ++s) {
                    ids1[tok*n_used + s] = (int32_t)((tok*3 + s*5) % n_exp);
                    ids2[tok*n_used + s] = (int32_t)((tok*7 + s*3 + 1) % n_exp);
                }
            }
            auto a = run_moe_glu(cpu,  cpu, t, m, 256, n_exp, n_used, n_tok, mwg, mwu, x1, ids1, x2, ids2);
            auto b = run_moe_glu(cuda, cpu, t, m, 256, n_exp, n_used, n_tok, mwg, mwu, x1, ids1, x2, ids2);
            char label[96]; std::snprintf(label,sizeof(label),"%s MoE GLU (e=%lld,n=%lld)", ggml_type_name(t), (long long)n_exp, (long long)n_tok);
            ok = diff(a,b,label) && ok;
        }
        // 4) Tekil MoE MUL_MAT_ID mmq-few (ffn_down_exps: k=512 ksplit=false, n_tok=9/16/24 + id=-1).
        {
            const int64_t k_down = 512;
            std::vector<float> fd;
            auto mwd = quant(t, m * n_exp, k_down, fd, 0.5f);
            const int64_t down_ns[] = {9, 16, 24};
            for (int64_t n_tok : down_ns) {
                std::vector<float> x1((size_t)k_down*n_used*n_tok), x2((size_t)k_down*n_used*n_tok);
                std::vector<int32_t> ids1((size_t)n_used*n_tok), ids2((size_t)n_used*n_tok);
                for (size_t i=0; i<x1.size(); ++i) {
                    x1[i] = std::sin(float(i)*0.013f) + 0.15f;
                    x2[i] = std::cos(float(i)*0.019f) - 0.25f;
                }
                for (int64_t tok=0; tok<n_tok; ++tok) {
                    for (int64_t s=0; s<n_used; ++s) {
                        ids1[tok*n_used + s] = (int32_t)((tok*3 + s*5) % n_exp);
                        ids2[tok*n_used + s] = ((tok + s) % 5 == 0) ? -1 : (int32_t)((tok*7 + s*3 + 1) % n_exp);
                    }
                }
                auto a = run_moe_down(cpu,  cpu, t, m, k_down, n_exp, n_used, n_tok, mwd, x1, ids1, x2, ids2);
                auto b = run_moe_down(cuda, cpu, t, m, k_down, n_exp, n_used, n_tok, mwd, x1, ids1, x2, ids2);
                char label[96]; std::snprintf(label,sizeof(label),"%s MoE down mmq-few (k=512,n=%lld)", ggml_type_name(t), (long long)n_tok);
                ok = check_skipped_zero(b, ids2, m, n_used, n_tok, label) && ok;
                ok = diff(a,b,label) && ok;
            }
        }
        // 5) Tekil MoE MUL_MAT_ID mmq-few (k=2048 ksplit=true, n_tok=16 + id=-1).
        {
            const int64_t k_big = 2048, n_tok = 16;
            std::vector<float> fd;
            auto mwd = quant(t, m * n_exp, k_big, fd, 0.9f);
            std::vector<float> x1((size_t)k_big*n_used*n_tok), x2((size_t)k_big*n_used*n_tok);
            std::vector<int32_t> ids1((size_t)n_used*n_tok), ids2((size_t)n_used*n_tok);
            for (size_t i=0; i<x1.size(); ++i) {
                x1[i] = std::sin(float(i)*0.011f) - 0.1f;
                x2[i] = std::cos(float(i)*0.017f) + 0.2f;
            }
            for (int64_t tok=0; tok<n_tok; ++tok) {
                for (int64_t s=0; s<n_used; ++s) {
                    ids1[tok*n_used + s] = (int32_t)((tok*5 + s*3) % n_exp);
                    ids2[tok*n_used + s] = ((tok == 3 && s == 2) || (tok == 11 && s == 0)) ? -1 : (int32_t)((tok*2 + s*5 + 3) % n_exp);
                }
            }
            auto a = run_moe_down(cpu,  cpu, t, m, k_big, n_exp, n_used, n_tok, mwd, x1, ids1, x2, ids2);
            auto b = run_moe_down(cuda, cpu, t, m, k_big, n_exp, n_used, n_tok, mwd, x1, ids1, x2, ids2);
            char label[96]; std::snprintf(label,sizeof(label),"%s MoE down mmq-few (k=2048,n=16)", ggml_type_name(t));
            ok = check_skipped_zero(b, ids2, m, n_used, n_tok, label) && ok;
            ok = diff(a,b,label) && ok;
        }
    }
    // 6) Hash-dışı bitmask quantize_mmq_few_id_q8_1 çekirdeği testi (nentries = 20*64 = 1280 > 1024).
    {
        const int64_t m = 64, k = 512, n_exp = 64, n_used = 64, n_tok = 20;
        std::vector<float> fd;
        auto mwd = quant(GGML_TYPE_RQ4, m * n_exp, k, fd, 0.4f);
        std::vector<float> x1((size_t)k*n_used*n_tok), x2((size_t)k*n_used*n_tok);
        std::vector<int32_t> ids1((size_t)n_used*n_tok), ids2((size_t)n_used*n_tok);
        for (size_t i=0; i<x1.size(); ++i) {
            x1[i] = std::sin(float(i)*0.007f) + 0.05f;
            x2[i] = std::cos(float(i)*0.009f) - 0.15f;
        }
        for (int64_t tok=0; tok<n_tok; ++tok) {
            for (int64_t s=0; s<n_used; ++s) {
                ids1[tok*n_used + s] = (int32_t)((tok + s) % n_exp);
                // Her jetonda benzersiz uzman + seyrek -1 atlanan yuva
                ids2[tok*n_used + s] = ((tok + s) % 17 == 0) ? -1 : (int32_t)((tok*3 + s) % n_exp);
            }
        }
        auto a = run_moe_down(cpu,  cpu, GGML_TYPE_RQ4, m, k, n_exp, n_used, n_tok, mwd, x1, ids1, x2, ids2);
        auto b = run_moe_down(cuda, cpu, GGML_TYPE_RQ4, m, k, n_exp, n_used, n_tok, mwd, x1, ids1, x2, ids2);
        const char * label = "rq4 MoE down bitmask (e=64,u=64,n=20)";
        ok = check_skipped_zero(b, ids2, m, n_used, n_tok, label) && ok;
        ok = diff(a,b,label) && ok;
    }
    ggml_backend_free(cuda); ggml_backend_free(cpu);
    return ok?0:1;
}

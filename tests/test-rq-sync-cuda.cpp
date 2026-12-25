// Runtime proof that RQ2/RQ3/RQ4/RQFP4/RQ3P16/RQ8 gate/up + GLU graphs are
// numerically correct on CPU and CUDA. Fused-GLU is disabled for RQ/RQ8; dense
// few-row MMQ is allowed and must match the CPU path within the NMSE bound.
// n=1 exercises MMVQ/fusion eligibility, n=4 the few-row eligibility range,
// n=64 full MMQ.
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
    std::printf("[%-42s] n=%zu max=%.3e refmax=%.3e nmse=%.3e -> %s\n", label, a.size(), mx, refmax, nmse, ok?"PASS":"FAIL");
    return ok;
}

static std::vector<uint8_t> quant(ggml_type t, int64_t m, int64_t k, std::vector<float> & f) {
    f.resize((size_t)m*k);
    for (size_t i=0;i<f.size();++i) f[i]=std::sin(float(i)*0.013f);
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
    // n=1 (MMVQ), n=4 (mmq-few ncg=1), n=16 (mmq-few ncg=2), n=64 (tam MMQ) kapsanır.
    const int64_t ns[] = {1,4,16,64};
    bool ok=true;
    for (ggml_type t : types) for (int64_t n : ns) {
        // m=128 ile gerçek non-fallback MMQ ve RQ6 füzyonlu MMQ/MMVQ yollarını da doğrula.
        const int64_t m = (t == GGML_TYPE_RQ6) ? 128 : 64;
        g_cfg={t,m,n,256};
        std::vector<float> f1,f2;
        auto wg=quant(t,m,256,f1); auto wu=quant(t,m,256,f2);
        std::vector<float> x((size_t)256*n);
        for (size_t i=0;i<x.size();++i) x[i]=std::sin(float(i)*0.017f)+0.1f;
        auto a=run(cpu,wg,wu,x), b=run(cuda,wg,wu,x);
        char label[96]; std::snprintf(label,sizeof(label),"%s GLU split (m=%lld,n=%lld)", ggml_type_name(t), (long long)m, (long long)n);
        ok = diff(a,b,label) && ok;
    }
    ggml_backend_free(cuda); ggml_backend_free(cpu);
    return ok?0:1;
}

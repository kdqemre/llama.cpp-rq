// RQ ailesi (RQ2/RQ3/RQ4/RQ3P16/RQFP4/RQ6/RQ8) blok ölçek/min uydu fitting
// çekirdekleri; ggml-quants.c referans nicemleyicileriyle birebir uyumludur
// (-ffp-contract=off ile derlenir).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cfloat>
#include <algorithm>

static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int32_t i;
    memcpy(&i, &val, sizeof(int32_t));
    return (i & 0x007fffff) - 0x00400000;
}

static inline float fp32_to_fp16_f32(float x) {
    _Float16 h = (_Float16)x;
    return (float)h;
}
static inline uint16_t fp32_to_fp16_bits(float x) {
    _Float16 h = (_Float16)x;
    uint16_t b;
    memcpy(&b, &h, sizeof(uint16_t));
    return b;
}

// Exact generalized copy of make_qkx2_quants (rmin=-1, rdelta=0.1, nstep=20,
// use_mad=false), matching ggml-quants.c for n=16 or 32.
static float make_qkx2_quants_n(int n, int nmax, const float * x, const float * weights,
                                uint8_t * L, float * the_min) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0.f) min = 0.f;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = (float)nmax / (max - min);
    float scale = 1.f / iscale;
    float best_error = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - min));
        L[i] = (uint8_t)std::max(0, std::min(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = diff * diff;
        best_error += weights[i] * diff;
    }
    for (int is = 0; is <= 20; ++is) {
        iscale = (-1.f + 0.1f * is + (float)nmax) / (max - min);
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        uint8_t Laux[64];
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * (x[i] - min));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = (uint8_t)l;
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.f) {
                this_min = 0.f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0.f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

// Exact copy of ggml make_qx_quants for n=16, nmax=32, rmse_type=4 (w=sqrt(|x|)).
static float make_qx_quants_16(int8_t * L, const float * x) {
    const int n = 16;
    const int nmax = 32;
    float max = 0.f, amax = 0.f;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < 1e-15f) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = -(float)nmax / max;
    float sumlx = 0.f, suml2 = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l = std::max(-nmax, std::min(nmax - 1, l));
        L[i] = (int8_t)(l + nmax);
        float w = sqrtf(fabsf(x[i]));
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -((float)nmax + 0.1f * (float)is) / max;
        sumlx = suml2 = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            l = std::max(-nmax, std::min(nmax - 1, l));
            float w = sqrtf(fabsf(x[i]));
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                int l = nearest_int(iscale * x[i]);
                L[i] = (int8_t)(nmax + std::max(-nmax, std::min(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

static inline void h_weights(const float * hdiag, float alpha, int n_groups, int gsz, float * out_rel, int n) {
    if (!(alpha > 0.f && hdiag)) {
        for (int i = 0; i < n; ++i) out_rel[i] = 1.f;
        return;
    }
    for (int g = 0; g < n_groups; ++g) {
        double sum = 0.0;
        for (int l = 0; l < gsz; ++l) sum += (double)hdiag[g * gsz + l];
        float mean = (float)(sum / (double)gsz);
        for (int l = 0; l < gsz; ++l) {
            float ratio = 1.f;
            if (mean > 1e-30f && hdiag[g * gsz + l] > 0.f) ratio = hdiag[g * gsz + l] / mean;
            out_rel[g * gsz + l] = powf(ratio, alpha);
        }
    }
}

// Eski (legacy) RQ2/RQ3/RQ4: 256'lık süperblok, 8 x 32'lik alt-grup, 6-bit sc/mn.
extern "C" void rq_fit_block_batch(
    int nmax, int nrows, const float * Z,
    const float * hdiag, float alpha,
    uint16_t * d_bits, uint16_t * dmin_bits,
    uint8_t * sc_out, uint8_t * mn_out,
    float * step_out, float * off_out)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        const float * z = Z + (size_t) r * 256;
        float hrel[256];
        h_weights(hdiag, alpha, 8, 32, hrel, 256);
        float scales[8], mins[8];
        for (int g = 0; g < 8; ++g) {
            const float * zg = z + g * 32;
            float sum_x2 = 0.f;
            for (int l = 0; l < 32; ++l) sum_x2 += zg[l] * zg[l];
            float av_x = sqrtf(sum_x2 / 32.f);
            float w[32];
            for (int l = 0; l < 32; ++l) {
                w[l] = (av_x + fabsf(zg[l])) * hrel[g * 32 + l];
            }
            uint8_t L[32];
            scales[g] = make_qkx2_quants_n(32, nmax, zg, w, L, &mins[g]);
        }
        float max_scale = 0.f, max_min = 0.f;
        for (int g = 0; g < 8; ++g) {
            if (scales[g] > max_scale) max_scale = scales[g];
            if (mins[g] > max_min) max_min = mins[g];
        }
        float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
        float inv_min = max_min > 0.f ? 63.f / max_min : 0.f;
        float d_raw = max_scale / 63.f;
        float dm_raw = max_min / 63.f;
        uint16_t db = fp32_to_fp16_bits(d_raw);
        uint16_t dmb = fp32_to_fp16_bits(dm_raw);
        float d = fp32_to_fp16_f32(d_raw);
        float dm = fp32_to_fp16_f32(dm_raw);
        d_bits[r] = db;
        dmin_bits[r] = dmb;
        for (int g = 0; g < 8; ++g) {
            int ls = std::max(0, std::min(63, nearest_int(inv_scale * scales[g])));
            int lm = std::max(0, std::min(63, nearest_int(inv_min * mins[g])));
            sc_out[(size_t) r * 8 + g] = (uint8_t) ls;
            mn_out[(size_t) r * 8 + g] = (uint8_t) lm;
            step_out[(size_t) r * 8 + g] = d * (float) ls;
            off_out[(size_t) r * 8 + g] = dm * (float) lm;
        }
    }
}

// RQ3P16: one 256-block per row -> 16 groups of 16, make_qkx2(16,7), 6-bit sc/mn.
extern "C" void rq_fit_rq3p16_batch(
    int nrows, const float * Z, const float * hdiag, float alpha,
    uint16_t * d_bits, uint16_t * dm_bits,
    uint8_t * sc_out, uint8_t * mn_out,
    float * step_out, float * off_out)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        const float * z = Z + (size_t)r * 256;
        float hrel[256];
        h_weights(hdiag, alpha, 16, 16, hrel, 256);
        float scales[16], mins[16];
        float Lf[16], Laux[16];
        for (int g = 0; g < 16; ++g) {
            const float * r16 = z + g * 16;
            float sum2 = 0.f;
            for (int l = 0; l < 16; ++l) sum2 += r16[l] * r16[l];
            float av = sqrtf(sum2 / 16.f);
            float w[16];
            for (int l = 0; l < 16; ++l) w[l] = (av + fabsf(r16[l])) * hrel[g * 16 + l];
            uint8_t L[16];
            scales[g] = make_qkx2_quants_n(16, 7, r16, w, L, &mins[g]);
            (void)Lf; (void)Laux;
        }
        float max_scale = 0.f, max_min = 0.f;
        for (int g = 0; g < 16; ++g) {
            if (scales[g] > max_scale) max_scale = scales[g];
            if (mins[g] > max_min) max_min = mins[g];
        }
        float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
        float inv_min = max_min > 0.f ? 63.f / max_min : 0.f;
        float d_raw = max_scale / 63.f;
        float dm_raw = max_min / 63.f;
        uint16_t db = fp32_to_fp16_bits(d_raw);
        uint16_t dmb = fp32_to_fp16_bits(dm_raw);
        float d = fp32_to_fp16_f32(d_raw);
        float dm = fp32_to_fp16_f32(dm_raw);
        d_bits[r] = db;
        dm_bits[r] = dmb;
        for (int g = 0; g < 16; ++g) {
            int ls = std::max(0, std::min(63, nearest_int(inv_scale * scales[g])));
            int lm = std::max(0, std::min(63, nearest_int(inv_min * mins[g])));
            sc_out[(size_t)r * 16 + g] = (uint8_t)ls;
            mn_out[(size_t)r * 16 + g] = (uint8_t)lm;
            step_out[(size_t)r * 16 + g] = d * (float)ls;
            off_out[(size_t)r * 16 + g] = dm * (float)lm;
        }
    }
}

// RQFP4: one 32-group per row -> exact FP16 (d, dmin), make_qkx2(32,15).
extern "C" void rq_fit_rqfp4_batch(
    int nrows, const float * Z, const float * hdiag, float alpha,
    uint16_t * d_bits, uint16_t * dm_bits,
    float * step_out, float * off_out)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        const float * z = Z + (size_t)r * 32;
        float hrel[32];
        h_weights(hdiag, alpha, 1, 32, hrel, 32);
        float sum2 = 0.f;
        for (int l = 0; l < 32; ++l) sum2 += z[l] * z[l];
        float av = sqrtf(sum2 / 32.f);
        float w[32];
        for (int l = 0; l < 32; ++l) w[l] = (av + fabsf(z[l])) * hrel[l];
        uint8_t L[32];
        float mn = 0.f;
        float sc = make_qkx2_quants_n(32, 15, z, w, L, &mn);
        uint16_t db = fp32_to_fp16_bits(sc);
        uint16_t dmb = fp32_to_fp16_bits(mn);
        float d = fp32_to_fp16_f32(sc);
        float dm = fp32_to_fp16_f32(mn);
        d_bits[r] = db;
        dm_bits[r] = dmb;
        step_out[r] = d;
        off_out[r] = dm;
    }
}

// RQ6: one 256-block per row -> d FP16 + int8 scales[16] matching RQ6 reference.
extern "C" void rq_fit_rq6_batch(
    int nrows, const float * Z,
    uint16_t * d_bits, int8_t * scales_out, float * step_out)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        const float * z = Z + (size_t)r * 256;
        float scales[16];
        int8_t L[16];
        float max_abs_scale = 0.f, max_scale = 0.f;
        for (int ib = 0; ib < 16; ++ib) {
            float sc = make_qx_quants_16(L, z + 16 * ib);
            scales[ib] = sc;
            float abs_sc = fabsf(sc);
            if (abs_sc > max_abs_scale) {
                max_abs_scale = abs_sc;
                max_scale = sc;
            }
        }
        if (max_abs_scale < 1e-15f) {
            d_bits[r] = fp32_to_fp16_bits(0.f);
            for (int ib = 0; ib < 16; ++ib) {
                scales_out[(size_t)r * 16 + ib] = 0;
                step_out[(size_t)r * 16 + ib] = 0.f;
            }
            continue;
        }
        float iscale = -128.f / max_scale;
        float d_raw = 1.f / iscale;
        uint16_t db = fp32_to_fp16_bits(d_raw);
        float d = fp32_to_fp16_f32(d_raw);
        d_bits[r] = db;
        for (int ib = 0; ib < 16; ++ib) {
            int s = nearest_int(iscale * scales[ib]);
            s = std::max(-128, std::min(127, s));
            scales_out[(size_t)r * 16 + ib] = (int8_t)s;
            step_out[(size_t)r * 16 + ib] = d * (float)s;
        }
    }
}

// RQ8: one 32-group per row -> stored FP16 d = FP16(amax / 127).
extern "C" void rq_fit_rq8_batch(
    int nrows, const float * Z, uint16_t * d_bits, float * step_out)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        const float * z = Z + (size_t)r * 32;
        float amax = 0.f;
        for (int l = 0; l < 32; ++l) {
            float v = fabsf(z[l]);
            if (v > amax) amax = v;
        }
        float d_raw = amax / 127.f;
        uint16_t db = fp32_to_fp16_bits(d_raw);
        float d = fp32_to_fp16_f32(d_raw);
        d_bits[r] = db;
        step_out[r] = d;
    }
}

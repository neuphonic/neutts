#include "conv.h"

#include <cstdlib>
#include <cstring>

#if NEURUN_FA_TILES && defined(GGML_SIMD) && GGML_F32_EPR == 4
#define NEURUN_DW_ON 1

#include <algorithm>
#include <atomic>

namespace {

bool neurun_dw_enabled() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return env == nullptr || strcmp(env, "0") != 0;
    }();
    return on;
}

constexpr int64_t neurun_dw_max_taps = 64;

struct neurun_dw_args {
    const char *  k;
    ggml_type     kt;
    int64_t       KW, KH, C;
    const float * x;
    int64_t       W, H;
    float *       y;
    int64_t       OW, OH;
    int           s0, s1, p0, p1, d0, d1;
    const char *  b;
    size_t        bnb2;
};

inline float neurun_dw_term1(float acc, float x, float w, bool fused) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (fused) {
        return __builtin_fmaf(w, x, acc);
    }
    const float m = w * x;
    return acc + m;
}

template <int MODE>
float neurun_dw_one(const neurun_dw_args & a, const float * X, const float * w, uint64_t mask, int64_t dx, int64_t dy) {
    float sum = 0.0f;
    for (int64_t ky = 0; ky < a.KH; ++ky) {
        const int64_t sy = dy * a.s1 + ky * a.d1 - a.p1;
        if (sy < 0 || sy >= a.H) {
            continue;
        }
        for (int64_t kx = 0; kx < a.KW; ++kx) {
            const int64_t sx = dx * a.s0 + kx * a.d0 - a.p0;
            if (sx < 0 || sx >= a.W) {
                continue;
            }
            const int64_t t     = ky * a.KW + kx;
            const bool    fused = MODE == neurun_conv_fused || (MODE == neurun_conv_masked && ((mask >> t) & 1));
            sum                 = neurun_dw_term1(sum, X[sy * a.W + sx], w[t], fused);
        }
    }
    return sum;
}

struct neurun_dw_rows {
    const float * row[neurun_dw_max_taps];
    int64_t       t0[neurun_dw_max_taps];
    int           n;
};

template <int MODE, int S, int NV, bool BIAS>
inline void neurun_dw_block(const neurun_dw_args & a, const neurun_dw_rows & r, const float * w, uint64_t mask,
                            int64_t dx, float * yr, float32x4_t vb) {
    float32x4_t acc[NV];
    for (int v = 0; v < NV; ++v) {
        acc[v] = vdupq_n_f32(0.0f);
    }
    for (int j = 0; j < r.n; ++j) {
        const float * row = r.row[j] + dx * S - a.p0;
        for (int64_t kx = 0; kx < a.KW; ++kx) {
            const int64_t t  = r.t0[j] + kx;
            const float * p  = row + kx * a.d0;
            const float   wt = w[t];
            for (int v = 0; v < NV; ++v) {
                const float32x4_t xv = S == 1 ? vld1q_f32(p + 4 * v) : vld2q_f32(p + 8 * v - 1).val[1];
                acc[v]               = neurun_conv_term<MODE>(acc[v], xv, wt, mask, t);
            }
        }
    }
    for (int v = 0; v < NV; ++v) {
        vst1q_f32(yr + dx + 4 * v, BIAS ? vaddq_f32(acc[v], vb) : acc[v]);
    }
}

template <int MODE, int S, bool BIAS>
void neurun_dw_plane(const neurun_dw_args & a, uint64_t mask, int64_t i) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float * X    = a.x + i * a.W * a.H;
    float *       Y    = a.y + i * a.OW * a.OH;
    const int64_t taps = a.KW * a.KH;
    float         w[neurun_dw_max_taps];
    for (int64_t t = 0; t < taps; ++t) {
        w[t] = ggml_conv_2d_dw_knl_f32(a.k, (i % a.C) * taps + t, a.kt);
    }
    const float       b  = BIAS ? *(const float *) (a.b + (i % a.C) * a.bnb2) : 0.0f;
    const float32x4_t vb = vdupq_n_f32(b);

    const int64_t  lo  = (a.p0 + (S == 2 ? 1 : 0) + S - 1) / S;
    const int64_t  num = a.W - 1 + a.p0 - (a.KW - 1) * a.d0;
    const int64_t  hi  = num < 0 ? -1 : std::min(num / S, a.OW - 1);
    neurun_dw_rows r;
    for (int64_t dy = 0; dy < a.OH; ++dy) {
        r.n = 0;
        for (int64_t ky = 0; ky < a.KH; ++ky) {
            const int64_t sy = dy * a.s1 + ky * a.d1 - a.p1;
            if (sy < 0 || sy >= a.H) {
                continue;
            }
            r.row[r.n] = X + sy * a.W;
            r.t0[r.n]  = ky * a.KW;
            ++r.n;
        }
        float * yr = Y + dy * a.OW;
        int64_t dx = 0;
        if (hi - lo + 1 >= 4) {
            for (; dx < lo; ++dx) {
                const float s = neurun_dw_one<MODE>(a, X, w, mask, dx, dy);
                yr[dx]        = BIAS ? s + b : s;
            }
            for (; dx + 15 <= hi; dx += 16) {
                neurun_dw_block<MODE, S, 4, BIAS>(a, r, w, mask, dx, yr, vb);
            }
            for (; dx + 3 <= hi; dx += 4) {
                neurun_dw_block<MODE, S, 1, BIAS>(a, r, w, mask, dx, yr, vb);
            }
            if (dx <= hi) {

                neurun_dw_block<MODE, S, 1, BIAS>(a, r, w, mask, hi - 3, yr, vb);
                dx = hi + 1;
            }
        }
        for (; dx < a.OW; ++dx) {
            const float s = neurun_dw_one<MODE>(a, X, w, mask, dx, dy);
            yr[dx]        = BIAS ? s + b : s;
        }
    }
}

using neurun_dw_plane_fn = void (*)(const neurun_dw_args &, uint64_t, int64_t);

template <int MODE>
neurun_dw_plane_fn neurun_dw_pick_mode(const neurun_dw_args & a) {
    const bool bias = a.b != nullptr;
    if (a.s0 == 1) {
        return bias ? &neurun_dw_plane<MODE, 1, true> : &neurun_dw_plane<MODE, 1, false>;
    }
    return bias ? &neurun_dw_plane<MODE, 2, true> : &neurun_dw_plane<MODE, 2, false>;
}

neurun_dw_plane_fn neurun_dw_pick(const neurun_dw_args & a, uint64_t mask) {
    switch (neurun_conv_mode(mask, a.KW * a.KH)) {
        case neurun_conv_fused:
            return neurun_dw_pick_mode<neurun_conv_fused>(a);
        case neurun_conv_unfused:
            return neurun_dw_pick_mode<neurun_conv_unfused>(a);
        default:
            return neurun_dw_pick_mode<neurun_conv_masked>(a);
    }
}

void neurun_dw_upstream(const neurun_dw_args & a, int64_t N) {
    ggml_tensor src = {};
    ggml_tensor knl = {};
    ggml_tensor dst = {};
    src.type        = GGML_TYPE_F32;
    src.data        = (void *) a.x;
    knl.type        = a.kt;
    knl.data        = (void *) a.k;
    dst.type        = GGML_TYPE_F32;
    dst.data        = a.y;

    ggml_conv_2d_dw_params p;
    p.channels   = a.C;
    p.batch      = N;
    p.src_w      = a.W;
    p.src_h      = a.H;
    p.dst_w      = a.OW;
    p.dst_h      = a.OH;
    p.knl_w      = a.KW;
    p.knl_h      = a.KH;
    p.stride_x   = a.s0;
    p.stride_y   = a.s1;
    p.pad_x      = a.p0;
    p.pad_y      = a.p1;
    p.dilation_x = a.d0;
    p.dilation_y = a.d1;

    ggml_compute_params t = {};
    t.ith                 = 0;
    t.nth                 = 1;
    ggml_compute_forward_conv_2d_dw_whcn(&t, &src, &knl, &dst, p);
}

int64_t neurun_dw_probe(const neurun_dw_args & g) {
    const int64_t dx   = (g.p0 + g.s0 - 1) / g.s0;
    const int64_t dy   = (g.p1 + g.s1 - 1) / g.s1;
    const int64_t x0   = dx * g.s0 - g.p0;
    const int64_t y0   = dy * g.s1 - g.p1;
    const int64_t taps = g.KW * g.KH;
    neurun_dw_args a   = g;
    a.C                = 1;
    a.W                = x0 + (g.KW - 1) * g.d0 + 1;
    a.H                = y0 + (g.KH - 1) * g.d1 + 1;
    a.OW               = (a.W + 2 * g.p0 - g.d0 * (g.KW - 1) - 1) / g.s0 + 1;
    a.OH               = (a.H + 2 * g.p1 - g.d1 * (g.KH - 1) - 1) / g.s1 + 1;
    uint64_t mask      = 0;
    for (int64_t t = 1; t < taps; ++t) {
        std::vector<float>       x(a.W * a.H, 1.0f);
        std::vector<float>       kf(taps, 0.0f);
        std::vector<ggml_fp16_t> kh(taps);
        std::vector<float>       out(a.OW * a.OH, NAN);
        x[(y0 + t / g.KW * g.d1) * a.W + x0 + t % g.KW * g.d0] = neurun_probe_b;
        kf[0]                                                  = -1.0f;
        kf[t]                                                  = neurun_probe_a;
        for (int64_t j = 0; j < taps; ++j) {
            kh[j] = GGML_CPU_FP32_TO_FP16(kf[j]);
        }
        a.x = x.data();
        a.k = a.kt == GGML_TYPE_F16 ? (const char *) kh.data() : (const char *) kf.data();
        a.y = out.data();
        neurun_dw_upstream(a, 1);
        if (!neurun_probe_read(out[dy * a.OW + dx], t, mask)) {
            return -1;
        }
    }
    return (int64_t) neurun_probe_finish(mask);
}

int64_t neurun_dw_first_use(const neurun_conv_key & key) {
    neurun_dw_args g = {};
    g.KW             = key[1];
    g.KH             = key[2];
    g.s0             = (int) key[3];
    g.s1             = (int) key[4];
    g.p0             = (int) key[5];
    g.p1             = (int) key[6];
    g.d0             = (int) key[7];
    g.d1             = (int) key[8];
    g.kt             = key[9] != 0 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const char *  kn = key[9] != 0 ? "F16" : "F32";

    const int64_t mask = neurun_dw_probe(g);
    if (mask < 0) {
        GGML_LOG_WARN("neutts conv_2d_dw: %lldx%lld %s kernel, stride %d: upstream's sum doesn't round each tap once "
                      "or twice, upstream's path\n",
                      (long long) g.KW, (long long) g.KH, kn, g.s0);
        return -1;
    }

    struct neurun_dw_size {
        int64_t C, N, W, H;
    };

    const neurun_dw_size sizes[] = {
        { 3, 1, g.KW * g.d0 + 41 * g.s0, g.KH * g.d1 + 3 * g.s1 },
        { 2, 2, g.KW * g.d0 + 22 * g.s0 + 1, g.KH * g.d1 + 2 * g.s1 + 1 },
    };
    neurun_conv_rng rng;
    bool            ok = true;
    for (const neurun_dw_size & c : sizes) {
        neurun_dw_args a = g;
        a.C              = c.C;
        a.W              = c.W;
        a.H              = c.H;
        a.OW             = (c.W + 2 * g.p0 - g.d0 * (g.KW - 1) - 1) / g.s0 + 1;
        a.OH             = (c.H + 2 * g.p1 - g.d1 * (g.KH - 1) - 1) / g.s1 + 1;
        if (a.OW < 1 || a.OH < 1) {
            continue;
        }

        std::vector<float>       x(a.W * a.H * c.C * c.N);
        std::vector<float>       kf(g.KW * g.KH * c.C);
        std::vector<ggml_fp16_t> kh(kf.size());
        for (float & v : x) {
            v = rng.value();
        }
        for (size_t j = 0; j < kf.size(); ++j) {
            kf[j] = rng.value();
            kh[j] = GGML_CPU_FP32_TO_FP16(kf[j]);
        }
        a.k = g.kt == GGML_TYPE_F16 ? (const char *) kh.data() : (const char *) kf.data();
        a.x = x.data();

        std::vector<float> ref(a.OW * a.OH * c.C * c.N, NAN);
        std::vector<float> out(ref.size(), NAN);
        a.y = ref.data();
        neurun_dw_upstream(a, c.N);
        a.y                        = out.data();
        const neurun_dw_plane_fn f = neurun_dw_pick(a, (uint64_t) mask);
        for (int64_t i = 0; i < c.C * c.N; ++i) {
            f(a, (uint64_t) mask, i);
        }
        ok = ok && memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) == 0;
    }
    if (!ok) {
        GGML_LOG_WARN("neutts conv_2d_dw: %lldx%lld %s kernel, stride %d: the vector path doesn't match upstream's "
                      "bits, upstream's path\n",
                      (long long) g.KW, (long long) g.KH, kn, g.s0);
        return -1;
    }
    GGML_LOG_DEBUG("neutts conv_2d_dw: %lldx%lld %s kernel, stride %d: upstream rounds taps once where mask %#llx "
                   "(of %lld taps), checked: direct path on\n",
                   (long long) g.KW, (long long) g.KH, kn, g.s0, (unsigned long long) mask, (long long) (g.KW * g.KH));
    return mask;
}

bool neurun_dw_ok(const ggml_compute_params * params, const ggml_tensor * dst, neurun_dw_args & a, uint64_t & mask) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    if (params->use_ref || !neurun_dw_enabled() || kernel == nullptr || src == nullptr || kernel->data == nullptr ||
        src->data == nullptr || dst->data == nullptr ||
        (kernel->type != GGML_TYPE_F32 && kernel->type != GGML_TYPE_F16) || src->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        kernel->ne[3] != src->ne[2] || dst->ne[2] != src->ne[2] || dst->ne[3] != src->ne[3] ||
        kernel->ne[0] * kernel->ne[1] < 2 || kernel->ne[0] * kernel->ne[1] > neurun_dw_max_taps ||
        neurun_conv_overlap(dst, src) || neurun_conv_overlap(dst, kernel)) {
        return false;
    }
    a    = {};
    a.k  = (const char *) kernel->data;
    a.kt = kernel->type;
    a.KW = kernel->ne[0];
    a.KH = kernel->ne[1];
    a.C  = src->ne[2];
    a.x  = (const float *) src->data;
    a.W  = src->ne[0];
    a.H  = src->ne[1];
    a.y  = (float *) dst->data;
    a.OW = dst->ne[0];
    a.OH = dst->ne[1];
    a.s0 = dst->op_params[0];
    a.s1 = dst->op_params[1];
    a.p0 = dst->op_params[2];
    a.p1 = dst->op_params[3];
    a.d0 = dst->op_params[4];
    a.d1 = dst->op_params[5];
    if ((a.s0 != 1 && a.s0 != 2) || a.s1 < 1 || a.p0 < 0 || a.p1 < 0 || a.d0 < 1 || a.d1 < 1) {
        return false;
    }
    const int64_t         f16 = a.kt == GGML_TYPE_F16 ? 1 : 0;
    const neurun_conv_key key = { 2, a.KW, a.KH, a.s0, a.s1, a.p0, a.p1, a.d0, a.d1, f16, 0, 0 };
    const int64_t         v   = neurun_conv_verdict(key, neurun_dw_first_use);
    mask                      = (uint64_t) v;
    return v >= 0;
}

void neurun_dw_run(const ggml_compute_params * params, const ggml_tensor * dst, const neurun_dw_args & a,
                   uint64_t mask) {
    const int64_t            jobs = a.C * dst->ne[3];
    const neurun_dw_plane_fn f    = neurun_dw_pick(a, mask);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        f(a, mask, job);
    }
}

}

#endif

extern "C" {
bool neurun_dw_fusable(const struct ggml_compute_params * params, const struct ggml_tensor * dw);
void neurun_compute_forward_dw_bias(const struct ggml_compute_params * params, const struct ggml_tensor * dw,
                                    const struct ggml_tensor * bias, struct ggml_tensor * out);
}

extern "C" bool neurun_dw_fusable(const struct ggml_compute_params * params, const struct ggml_tensor * dw) {
#if defined(NEURUN_DW_ON)
    neurun_dw_args a    = {};
    uint64_t       mask = 0;
    return dw->op == GGML_OP_CONV_2D_DW && neurun_dw_ok(params, dw, a, mask);
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dw);
    return false;
#endif
}

extern "C" void neurun_compute_forward_dw_bias(const struct ggml_compute_params * params, const struct ggml_tensor * dw,
                                               const struct ggml_tensor * bias, struct ggml_tensor * out) {
#if defined(NEURUN_DW_ON)
    neurun_dw_args a    = {};
    uint64_t       mask = 0;
    if (!neurun_dw_ok(params, dw, a, mask)) {
        GGML_ABORT("neurun_compute_forward_dw_bias: only when neurun_dw_fusable");
    }
    a.y    = (float *) out->data;
    a.b    = (const char *) bias->data;
    a.bnb2 = bias->nb[2];
    static std::atomic<bool> logged{ false };
    if (params->ith == 0 && !logged.exchange(true)) {
        GGML_LOG_DEBUG("neutts conv_2d_dw: %lldx%lld kernel, stride %d, with its bias ADD in the same pass\n",
                       (long long) a.KW, (long long) a.KH, a.s0);
    }
    neurun_dw_run(params, dw, a, mask);
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dw);
    GGML_UNUSED(bias);
    GGML_UNUSED(out);
    GGML_ABORT("neurun_compute_forward_dw_bias: not built for this target");
#endif
}

namespace {

[[maybe_unused]] bool neurun_conv_2d_dw_try(const ggml_compute_params * params, ggml_tensor * dst) {
#if defined(NEURUN_DW_ON)
    neurun_dw_args a    = {};
    uint64_t       mask = 0;
    if (neurun_dw_ok(params, dst, a, mask)) {
        neurun_dw_run(params, dst, a, mask);
        return true;
    }
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
#endif
    return false;
}

}

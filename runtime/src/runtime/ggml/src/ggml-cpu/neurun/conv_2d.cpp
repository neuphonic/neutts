#include "conv.h"

#include <cstdlib>
#include <cstring>

extern "C" {
bool neurun_conv0_ok(const struct ggml_compute_params * params, const struct ggml_tensor * conv);
void neurun_compute_forward_conv0(const struct ggml_compute_params * params, const struct ggml_tensor * conv,
                                  const struct ggml_tensor * bias, struct ggml_tensor * out);
}

#if NEURUN_FA_TILES && defined(GGML_SIMD) && GGML_F32_EPR == 4
#define NEURUN_CONV0_ON 1

#include <arm_neon.h>

#include <algorithm>

namespace {

constexpr int     neurun_conv0_taps = 9;
constexpr int     neurun_conv0_kpad = 12;
constexpr int64_t neurun_conv0_rows = 8;

bool neurun_conv0_enabled() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return env == nullptr || strcmp(env, "0") != 0;
    }();
    return on;
}

int64_t neurun_conv0_owp(int64_t ow) {
    return (ow + 7) & ~(int64_t) 7;
}

size_t neurun_conv0_align(size_t n) {
    return (n + 63) & ~(size_t) 63;
}

size_t neurun_conv0_kernel_bytes(int64_t oc) {
    return neurun_conv0_align((size_t) oc * neurun_conv0_kpad * sizeof(float));
}

size_t neurun_conv0_patch_bytes(int64_t ow) {
    return neurun_conv0_align((size_t) (neurun_conv0_rows * neurun_conv0_taps * neurun_conv0_owp(ow)) * sizeof(float));
}

int neurun_conv0_kind(float s) {
    if (s == 0x1p-11f + 0x1p-24f) {
        return 1;
    }
    if (s == 0x1p-11f) {
        return 0;
    }
    return -1;
}

int neurun_conv0_split() {
    static const int split = [] {
        constexpr int  n  = neurun_conv0_taps;
        volatile float va = 1.0f + 0x1p-12f;
        volatile float vm = -1.0f;
        const float    a  = va;
        const float    m  = vm;
        int            kind[n];
        char           seen[n + 1];
        for (int p = 1; p < n; ++p) {
            float x[n] = {};
            float y[n] = {};
            x[0]       = 1.0f;
            y[0]       = m;
            x[p]       = a;
            y[p]       = a;
            float s    = 0.0f;
            ggml_vec_dot_f32(n, &s, 0, x, 0, y, 0, 1);
            kind[p]     = neurun_conv0_kind(s);
            seen[p - 1] = kind[p] == 1 ? 'f' : kind[p] == 0 ? 'm' : '?';
        }
        seen[n - 1] = '\0';

        int first = n;
        for (int p = n - 1; p >= 1; --p) {
            if (kind[p] == 1) {
                first = p;
            }
        }
        bool fits = true;
        for (int p = 1; p < n; ++p) {
            fits = fits && kind[p] == (p >= first ? 1 : 0);
        }
        const int lead = !fits ? -1 : first == 1 ? 0 : first;
        const int ok   = lead == 0 || lead == 8 || lead == 9 ? lead : -1;
        GGML_LOG_DEBUG("neutts conv0: ggml_vec_dot_f32 over 9 values sums positions 1-8 as %s (f fused, m multiply "
                       "then add): %s\n",
                       seen, ok >= 0 ? "direct path on" : "not a split this build has, upstream's path");
        return ok;
    }();
    return split;
}

bool neurun_conv0_ok_impl(const ggml_compute_params * params, const ggml_tensor * conv) {
    const ggml_tensor * kernel = conv->src[0];
    const ggml_tensor * src    = conv->src[1];
    if (params->use_ref || conv->op != GGML_OP_CONV_2D || kernel == nullptr || src == nullptr ||
        !neurun_conv0_enabled()) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {

        if (conv->op_params[i] < (i == 2 || i == 3 ? 0 : 1)) {
            return false;
        }
    }
    const size_t need =
        neurun_conv0_kernel_bytes(conv->ne[2]) + (size_t) params->nth * neurun_conv0_patch_bytes(conv->ne[0]);
    return kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
           kernel->ne[0] * kernel->ne[1] * kernel->ne[2] == neurun_conv0_taps && src->type == GGML_TYPE_F32 &&
           src->nb[0] == sizeof(float) && src->ne[2] == kernel->ne[2] && conv->type == GGML_TYPE_F32 &&
           conv->nb[0] == sizeof(float) && conv->ne[0] >= 1 && conv->ne[1] >= 1 && conv->ne[2] == kernel->ne[3] &&
           conv->ne[2] % 4 == 0 && conv->ne[3] == src->ne[3] && kernel->data != nullptr && src->data != nullptr &&
           conv->data != nullptr && params->wdata != nullptr && params->wsize >= need &&
           !neurun_conv_overlap(conv, src) && !neurun_conv_overlap(conv, kernel) && neurun_conv0_split() >= 0;
}

void neurun_conv0_kernel_pad(const ggml_tensor * kernel, int64_t oc_n, float * kf) {
    for (int64_t oc = 0; oc < oc_n; ++oc) {
        const float * kr = (const float *) ((const char *) kernel->data + oc * kernel->nb[3]);
        for (int t = 0; t < neurun_conv0_kpad; ++t) {
            kf[oc * neurun_conv0_kpad + t] = t < neurun_conv0_taps ? kr[t] : 0.0f;
        }
    }
}

template <int LEAD, int T>
inline float32x4_t neurun_conv0_mac(float32x4_t acc, float32x4_t x, float32x4_t k) {
    if constexpr (T < LEAD) {
        return vaddq_f32(acc, vmulq_laneq_f32(x, k, T % 4));
    } else {
        return vfmaq_laneq_f32(acc, x, k, T % 4);
    }
}

template <bool fused>
inline float32x4_t neurun_conv0_finish(float32x4_t acc, float32x4_t bias) {
    if (!fused) {
        return acc;
    }
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t v    = vaddq_f32(acc, bias);
    return vbslq_f32(vcgtq_f32(v, zero), v, zero);
}

template <bool fused>
inline void neurun_conv0_store(float * o, int64_t n, float32x4_t a, float32x4_t b, float32x4_t bias) {
    const float32x4_t va = neurun_conv0_finish<fused>(a, bias);
    const float32x4_t vb = neurun_conv0_finish<fused>(b, bias);
    if (n >= 8) {
        vst1q_f32(o, va);
        vst1q_f32(o + 4, vb);
    } else {
        alignas(16) float t[8];
        vst1q_f32(t, va);
        vst1q_f32(t + 4, vb);
        memcpy(o, t, n * sizeof(float));
    }
}

template <int LEAD, bool fused>
void neurun_conv0_job(const ggml_tensor * conv, const ggml_tensor * bias, ggml_tensor * out, const float * kf,
                      float * col, int64_t n, int64_t oy0, int64_t rows) {
    const ggml_tensor * kernel = conv->src[0];
    const ggml_tensor * src    = conv->src[1];

    const int64_t s0 = conv->op_params[0];
    const int64_t s1 = conv->op_params[1];
    const int64_t p0 = conv->op_params[2];
    const int64_t p1 = conv->op_params[3];
    const int64_t d0 = conv->op_params[4];
    const int64_t d1 = conv->op_params[5];

    const int64_t IW  = src->ne[0];
    const int64_t IH  = src->ne[1];
    const int64_t KW  = kernel->ne[0];
    const int64_t KH  = kernel->ne[1];
    const int64_t IC  = kernel->ne[2];
    const int64_t OW  = conv->ne[0];
    const int64_t OC  = conv->ne[2];
    const int64_t OWp = neurun_conv0_owp(OW);

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t oy = oy0 + r;
        for (int64_t ic = 0; ic < IC; ++ic) {
            for (int64_t ky = 0; ky < KH; ++ky) {
                const int64_t sy   = oy * s1 + ky * d1 - p1;
                const float * srow = nullptr;
                if (sy >= 0 && sy < IH) {
                    srow = (const float *) ((const char *) src->data + n * src->nb[3] + ic * src->nb[2] +
                                            sy * src->nb[1]);
                }
                for (int64_t kx = 0; kx < KW; ++kx) {
                    float * c = col + (r * neurun_conv0_taps + (ic * KH + ky) * KW + kx) * OWp;
                    for (int64_t ox = 0; ox < OWp; ++ox) {
                        const int64_t sx = ox * s0 + kx * d0 - p0;
                        c[ox]            = srow != nullptr && ox < OW && sx >= 0 && sx < IW ? srow[sx] : 0.0f;
                    }
                }
            }
        }
    }

    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int64_t oc0 = 0; oc0 < OC; oc0 += 4) {
        const float * k = kf + oc0 * neurun_conv0_kpad;
        float32x4_t   k0[3];
        float32x4_t   k1[3];
        float32x4_t   k2[3];
        float32x4_t   k3[3];
        for (int v = 0; v < 3; ++v) {
            k0[v] = vld1q_f32(k + 0 * neurun_conv0_kpad + 4 * v);
            k1[v] = vld1q_f32(k + 1 * neurun_conv0_kpad + 4 * v);
            k2[v] = vld1q_f32(k + 2 * neurun_conv0_kpad + 4 * v);
            k3[v] = vld1q_f32(k + 3 * neurun_conv0_kpad + 4 * v);
        }
        float32x4_t bias0 = zero;
        float32x4_t bias1 = zero;
        float32x4_t bias2 = zero;
        float32x4_t bias3 = zero;
        if (fused) {
            const char * b = (const char *) bias->data + oc0 * bias->nb[2];
            bias0          = vdupq_n_f32(*(const float *) (b + 0 * bias->nb[2]));
            bias1          = vdupq_n_f32(*(const float *) (b + 1 * bias->nb[2]));
            bias2          = vdupq_n_f32(*(const float *) (b + 2 * bias->nb[2]));
            bias3          = vdupq_n_f32(*(const float *) (b + 3 * bias->nb[2]));
        }

        for (int64_t r = 0; r < rows; ++r) {
            const float * cr = col + r * neurun_conv0_taps * OWp;
            float * o0 = (float *) ((char *) out->data + n * out->nb[3] + (oc0 + 0) * out->nb[2] + (oy0 + r) * out->nb[1]);
            float * o1 = (float *) ((char *) o0 + out->nb[2]);
            float * o2 = (float *) ((char *) o1 + out->nb[2]);
            float * o3 = (float *) ((char *) o2 + out->nb[2]);

            for (int64_t ox = 0; ox < OWp; ox += 8) {
                const float * c  = cr + ox;
                float32x4_t   a0 = zero;
                float32x4_t   b0 = zero;
                float32x4_t   a1 = zero;
                float32x4_t   b1 = zero;
                float32x4_t   a2 = zero;
                float32x4_t   b2 = zero;
                float32x4_t   a3 = zero;
                float32x4_t   b3 = zero;

#define NEURUN_CONV0_TAP(T)                                       \
    {                                                             \
        const float32x4_t xa = vld1q_f32(c + (T) * OWp);          \
        const float32x4_t xb = vld1q_f32(c + (T) * OWp + 4);      \
        a0 = neurun_conv0_mac<LEAD, T>(a0, xa, k0[(T) / 4]);      \
        b0 = neurun_conv0_mac<LEAD, T>(b0, xb, k0[(T) / 4]);      \
        a1 = neurun_conv0_mac<LEAD, T>(a1, xa, k1[(T) / 4]);      \
        b1 = neurun_conv0_mac<LEAD, T>(b1, xb, k1[(T) / 4]);      \
        a2 = neurun_conv0_mac<LEAD, T>(a2, xa, k2[(T) / 4]);      \
        b2 = neurun_conv0_mac<LEAD, T>(b2, xb, k2[(T) / 4]);      \
        a3 = neurun_conv0_mac<LEAD, T>(a3, xa, k3[(T) / 4]);      \
        b3 = neurun_conv0_mac<LEAD, T>(b3, xb, k3[(T) / 4]);      \
    }
                NEURUN_CONV0_TAP(0)
                NEURUN_CONV0_TAP(1)
                NEURUN_CONV0_TAP(2)
                NEURUN_CONV0_TAP(3)
                NEURUN_CONV0_TAP(4)
                NEURUN_CONV0_TAP(5)
                NEURUN_CONV0_TAP(6)
                NEURUN_CONV0_TAP(7)
                NEURUN_CONV0_TAP(8)
#undef NEURUN_CONV0_TAP
                const int64_t m = OW - ox;
                neurun_conv0_store<fused>(o0 + ox, m, a0, b0, bias0);
                neurun_conv0_store<fused>(o1 + ox, m, a1, b1, bias1);
                neurun_conv0_store<fused>(o2 + ox, m, a2, b2, bias2);
                neurun_conv0_store<fused>(o3 + ox, m, a3, b3, bias3);
            }
        }
    }
}

void neurun_conv0_run(const ggml_compute_params * params, const ggml_tensor * conv, const ggml_tensor * bias,
                      ggml_tensor * out) {
    const int64_t OW     = conv->ne[0];
    const int64_t OH     = conv->ne[1];
    const int64_t OC     = conv->ne[2];
    const int64_t blocks = (OH + neurun_conv0_rows - 1) / neurun_conv0_rows;
    const int64_t jobs   = blocks * conv->ne[3];

    float * kf  = (float *) params->wdata;
    float * col = (float *) ((char *) params->wdata + neurun_conv0_kernel_bytes(OC) +
                             (size_t) params->ith * neurun_conv0_patch_bytes(OW));

    using job_t  = void (*)(const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const float *, float *, int64_t,
                           int64_t, int64_t);
    const bool f = bias != nullptr;
    job_t      job_fn;
    switch (neurun_conv0_split()) {
        case 0:
            job_fn = f ? &neurun_conv0_job<0, true> : &neurun_conv0_job<0, false>;
            break;
        case 8:
            job_fn = f ? &neurun_conv0_job<8, true> : &neurun_conv0_job<8, false>;
            break;
        default:
            job_fn = f ? &neurun_conv0_job<9, true> : &neurun_conv0_job<9, false>;
            break;
    }

    if (params->ith == 0) {
        neurun_conv0_kernel_pad(conv->src[0], OC, kf);

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t n    = job / blocks;
        const int64_t oy0  = job % blocks * neurun_conv0_rows;
        const int64_t rows = std::min(neurun_conv0_rows, OH - oy0);
        job_fn(conv, bias, out, kf, col, n, oy0, rows);
    }
}

}

#endif

extern "C" bool neurun_conv0_ok(const struct ggml_compute_params * params, const struct ggml_tensor * conv) {
#if defined(NEURUN_CONV0_ON)
    return neurun_conv0_ok_impl(params, conv);
#else
    GGML_UNUSED(params);
    GGML_UNUSED(conv);
    return false;
#endif
}

extern "C" void neurun_compute_forward_conv0(const struct ggml_compute_params * params, const struct ggml_tensor * conv,
                                             const struct ggml_tensor * bias, struct ggml_tensor * out) {
#if defined(NEURUN_CONV0_ON)
    neurun_conv0_run(params, conv, bias, out);
#else
    GGML_UNUSED(params);
    GGML_UNUSED(conv);
    GGML_UNUSED(bias);
    GGML_UNUSED(out);
    GGML_ABORT("neurun_compute_forward_conv0: not built for this target");
#endif
}

#if NEURUN_FA_TILES
#define NEURUN_CONV 1
#else
#define NEURUN_CONV 0
#endif

#if NEURUN_CONV

#include <algorithm>

namespace {

bool neurun_conv_on() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

struct neurun_conv2d_args {
    const char * k;
    bool         f16;
    int64_t      KW, KH, IC, OC;
    const char * x;
    size_t       xb0, xb1, xb2, xb3;
    int64_t      W, H;
    char *       y;
    size_t       yb1, yb2, yb3;
    int64_t      OW, OH, N;
    int          s0, s1, p0, p1, d0, d1;
};

constexpr int64_t neurun_conv2d_rows = 16;

inline int64_t neurun_conv2d_kn(const neurun_conv2d_args & a) {
    return a.KW * a.KH * a.IC;
}

inline int64_t neurun_conv2d_ow4(const neurun_conv2d_args & a) {
    return (a.OW + 3) / 4 * 4;
}

template <int MODE, int KN>
void neurun_conv2d_block(const neurun_conv2d_args & a, uint64_t mask, int64_t n, int64_t oy0, int64_t oy1, float * P) {
    const int64_t kn  = KN > 0 ? KN : neurun_conv2d_kn(a);
    const int64_t ow4 = neurun_conv2d_ow4(a);
    const int64_t nr  = oy1 - oy0;

    for (int64_t r = 0; r < nr; ++r) {
        const int64_t oy = oy0 + r;
        for (int64_t ic = 0; ic < a.IC; ++ic) {
            for (int64_t ky = 0; ky < a.KH; ++ky) {
                const int64_t sy = oy * a.s1 + ky * a.d1 - a.p1;
                for (int64_t kx = 0; kx < a.KW; ++kx) {
                    float * p = P + (r * kn + (ic * a.KH + ky) * a.KW + kx) * ow4;
                    for (int64_t ox = 0; ox < ow4; ++ox) {
                        const int64_t sx = ox * a.s0 + kx * a.d0 - a.p0;
                        float         v  = 0.0f;
                        if (ox < a.OW && sy >= 0 && sy < a.H && sx >= 0 && sx < a.W) {
                            memcpy(&v, a.x + sx * a.xb0 + sy * a.xb1 + ic * a.xb2 + n * a.xb3, sizeof(float));
                        }
                        p[ox] = v;
                    }
                }
            }
        }
    }

    const float32x4_t zero = vdupq_n_f32(0.0f);
    float             w[16];
    for (int64_t oc = 0; oc < a.OC; ++oc) {

        for (int64_t t = 0; t < kn; ++t) {
            w[t] = a.f16 ? GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) a.k)[oc * kn + t]) :
                           ((const float *) a.k)[oc * kn + t];
        }
        char * yo = a.y + oc * a.yb2 + n * a.yb3;
        for (int64_t r = 0; r < nr; ++r) {
            float *       yr = (float *) (yo + (oy0 + r) * a.yb1);
            const float * pr = P + r * kn * ow4;
            for (int64_t ox = 0; ox < ow4; ox += 4) {
                float32x4_t acc = zero;
                for (int64_t t = 0; t < kn; ++t) {
                    acc = neurun_conv_term<MODE>(acc, vld1q_f32(pr + t * ow4 + ox), w[t], mask, t);
                }
                if (a.f16) {
                    acc = vaddq_f32(acc, zero);
                }
                if (ox + 4 <= a.OW) {
                    vst1q_f32(yr + ox, acc);
                } else {
                    alignas(16) float tail[4];
                    vst1q_f32(tail, acc);
                    for (int64_t j = 0; ox + j < a.OW; ++j) {
                        yr[ox + j] = tail[j];
                    }
                }
            }
        }
    }
}

template <int MODE>
void neurun_conv2d_run_mode(const neurun_conv2d_args & a, uint64_t mask, int64_t n, int64_t oy0, int64_t oy1,
                            float * P) {
    if (neurun_conv2d_kn(a) == 9) {
        neurun_conv2d_block<MODE, 9>(a, mask, n, oy0, oy1, P);
    } else {
        neurun_conv2d_block<MODE, 0>(a, mask, n, oy0, oy1, P);
    }
}

void neurun_conv2d_run(const neurun_conv2d_args & a, uint64_t mask, int64_t n, int64_t oy0, int64_t oy1, float * P) {
    switch (neurun_conv_mode(mask, neurun_conv2d_kn(a))) {
        case neurun_conv_fused:
            neurun_conv2d_run_mode<neurun_conv_fused>(a, mask, n, oy0, oy1, P);
            break;
        case neurun_conv_unfused:
            neurun_conv2d_run_mode<neurun_conv_unfused>(a, mask, n, oy0, oy1, P);
            break;
        default:
            neurun_conv2d_run_mode<neurun_conv_masked>(a, mask, n, oy0, oy1, P);
            break;
    }
}

int64_t neurun_conv2d_probe(int64_t kn, bool f16) {
    uint64_t mask = 0;
    for (int64_t t = 1; t < kn; ++t) {
        float       x[16];
        float       y[16];
        ggml_fp16_t xh[16];
        for (int64_t i = 0; i < kn; ++i) {
            x[i] = 0.0f;
            y[i] = 1.0f;
        }
        x[0]    = -1.0f;
        x[t]    = neurun_probe_a;
        y[t]    = neurun_probe_b;
        float v = 0.0f;
        if (f16) {
            for (int64_t i = 0; i < kn; ++i) {
                xh[i] = GGML_CPU_FP32_TO_FP16(x[i]);
            }
            ggml_vec_dot_f16_f32((int) kn, &v, 0, xh, 0, y, 0, 1);
        } else {
            ggml_vec_dot_f32((int) kn, &v, 0, x, 0, y, 0, 1);
        }
        if (!neurun_probe_read(v, t, mask)) {
            return -1;
        }
    }
    return (int64_t) neurun_probe_finish(mask);
}

int64_t neurun_conv2d_first_use(const neurun_conv_key & key) {
    struct shape {
        int64_t W, H, IC, KW, KH, OC;
        int     s0, s1, p0, p1, d0, d1;
    };
    const int64_t KW = key[1], KH = key[2], IC = key[3];
    const int     s0 = (int) key[4], s1 = (int) key[5], p0 = (int) key[6], p1 = (int) key[7];
    const int     d0 = (int) key[8], d1 = (int) key[9];
    const bool    f16  = key[10] != 0;
    const int64_t mask = neurun_conv2d_probe(KW * KH * IC, f16);
    if (mask < 0) {
        GGML_LOG_WARN("%s: upstream's sum doesn't round each term once or twice, using upstream's\n", __func__);
        return -1;
    }

    const shape shapes[] = {
        { KW * d0 + 7 * s0, KH * d1 + 5 * s1, IC, KW, KH, 5, s0, s1, p0, p1, d0, d1 },
        { KW * d0 + 12 * s0, KH * d1 + 2 * s1, IC, KW, KH, 3, s0, s1, p0, p1, d0, d1 },
    };
    neurun_conv_rng rng;
    bool            ok = true;
    for (const shape & c : shapes) {
        for (int fill = 0; fill < 2; ++fill) {
            const int64_t kn = c.KW * c.KH * c.IC;
            const int64_t OW = (c.W + 2 * c.p0 - c.d0 * (c.KW - 1) - 1) / c.s0 + 1;
            const int64_t OH = (c.H + 2 * c.p1 - c.d1 * (c.KH - 1) - 1) / c.s1 + 1;

            std::vector<float>       x(c.W * c.H * c.IC);
            std::vector<float>       kf(kn * c.OC);
            std::vector<ggml_fp16_t> kh(kn * c.OC);
            for (float & v : x) {
                v = rng.value();
            }
            for (int64_t i = 0; i < kn * c.OC; ++i) {
                kh[i] = GGML_CPU_FP32_TO_FP16(rng.value());
                kf[i] = rng.value();
            }

            std::vector<float> ref(OW * OH * c.OC);
            std::vector<float> patch(kn);
            for (int64_t oy = 0; oy < OH; ++oy) {
                for (int64_t ox = 0; ox < OW; ++ox) {
                    for (int64_t ic = 0; ic < c.IC; ++ic) {
                        for (int64_t ky = 0; ky < c.KH; ++ky) {
                            for (int64_t kx = 0; kx < c.KW; ++kx) {
                                const int64_t sy = oy * c.s1 + ky * c.d1 - c.p1;
                                const int64_t sx = ox * c.s0 + kx * c.d0 - c.p0;
                                const bool    in = sy >= 0 && sy < c.H && sx >= 0 && sx < c.W;
                                patch[ic * (c.KH * c.KW) + ky * c.KW + kx] = in ? x[(ic * c.H + sy) * c.W + sx] : 0.0f;
                            }
                        }
                    }
                    for (int64_t oc = 0; oc < c.OC; ++oc) {
                        float v = 0.0f;
                        if (f16) {
                            ggml_vec_dot_f16_f32((int) kn, &v, 0, kh.data() + oc * kn, 0, patch.data(), 0, 1);
                        } else {
                            ggml_vec_dot_f32((int) kn, &v, 0, kf.data() + oc * kn, 0, patch.data(), 0, 1);
                        }
                        ref[(oc * OH + oy) * OW + ox] = v;
                    }
                }
            }

            neurun_conv2d_args a = {};
            a.k                  = f16 ? (const char *) kh.data() : (const char *) kf.data();
            a.f16                = f16 == 1;
            a.KW                 = c.KW;
            a.KH                 = c.KH;
            a.IC                 = c.IC;
            a.OC                 = c.OC;
            a.x                  = (const char *) x.data();
            a.xb0                = sizeof(float);
            a.xb1                = a.xb0 * c.W;
            a.xb2                = a.xb1 * c.H;
            a.xb3                = a.xb2 * c.IC;
            a.W                  = c.W;
            a.H                  = c.H;
            a.OW                 = OW;
            a.OH                 = OH;
            a.N                  = 1;
            a.s0                 = c.s0;
            a.s1                 = c.s1;
            a.p0                 = c.p0;
            a.p1                 = c.p1;
            a.d0                 = c.d0;
            a.d1                 = c.d1;
            std::vector<float> P(4 * kn * neurun_conv2d_ow4(a));
            std::vector<float> out(OW * OH * c.OC, NAN);
            a.y   = (char *) out.data();
            a.yb1 = sizeof(float) * OW;
            a.yb2 = a.yb1 * OH;
            a.yb3 = a.yb2 * c.OC;
            for (int64_t oy0 = 0; oy0 < OH; oy0 += 4) {
                neurun_conv2d_run(a, (uint64_t) mask, 0, oy0, std::min<int64_t>(oy0 + 4, OH), P.data());
            }
            ok = ok && memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) == 0;
        }
    }
    if (!ok) {
        GGML_LOG_WARN("%s: the vector kernel doesn't match upstream's bits, using upstream's\n", __func__);
        return -1;
    }
    GGML_LOG_DEBUG("neutts conv_2d: %lldx%lldx%lld %s kernel, upstream's terms rounded once where mask %#llx\n",
                   (long long) KW, (long long) KH, (long long) IC, f16 ? "F16" : "F32", (unsigned long long) mask);
    return mask;
}

bool neurun_conv2d_ok(const ggml_compute_params * params, const ggml_tensor * dst, neurun_conv2d_args & a,
                      int64_t & rows, uint64_t & mask) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    if (params->use_ref || !neurun_conv_on() || kernel == nullptr || src == nullptr ||
        (kernel->type != GGML_TYPE_F16 && kernel->type != GGML_TYPE_F32) || !ggml_is_contiguous(kernel) ||
        src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        kernel->ne[2] != src->ne[2] || kernel->ne[3] != dst->ne[2] || src->ne[3] != dst->ne[3] ||
        neurun_conv_overlap(dst, kernel) || neurun_conv_overlap(dst, src)) {
        return false;
    }
    a     = {};
    a.k   = (const char *) kernel->data;
    a.f16 = kernel->type == GGML_TYPE_F16;
    a.KW  = kernel->ne[0];
    a.KH  = kernel->ne[1];
    a.IC  = kernel->ne[2];
    a.OC  = kernel->ne[3];
    a.x   = (const char *) src->data;
    a.xb0 = src->nb[0];
    a.xb1 = src->nb[1];
    a.xb2 = src->nb[2];
    a.xb3 = src->nb[3];
    a.W   = src->ne[0];
    a.H   = src->ne[1];
    a.y   = (char *) dst->data;
    a.yb1 = dst->nb[1];
    a.yb2 = dst->nb[2];
    a.yb3 = dst->nb[3];
    a.OW  = dst->ne[0];
    a.OH  = dst->ne[1];
    a.N   = dst->ne[3];
    a.s0  = dst->op_params[0];
    a.s1  = dst->op_params[1];
    a.p0  = dst->op_params[2];
    a.p1  = dst->op_params[3];
    a.d0  = dst->op_params[4];
    a.d1  = dst->op_params[5];
    const int64_t kn = neurun_conv2d_kn(a);
    if (kn < 1 || kn >= 16 || a.s0 < 1 || a.s1 < 1 || a.p0 < 0 || a.p1 < 0 || a.d0 < 1 || a.d1 < 1 || a.OW < 1 ||
        a.OH < 1 || params->wdata == nullptr) {
        return false;
    }

    const size_t slice = params->wsize / (size_t) params->nth / 64 * 64;
    const size_t row   = (size_t) (kn * neurun_conv2d_ow4(a)) * sizeof(float);
    rows               = std::min<int64_t>(neurun_conv2d_rows, (int64_t) (slice / row));
    if (rows < 1) {
        return false;
    }
    const neurun_conv_key key = { 1, a.KW, a.KH, a.IC, a.s0, a.s1, a.p0, a.p1, a.d0, a.d1, a.f16 ? 1 : 0, 0 };
    const int64_t         v   = neurun_conv_verdict(key, neurun_conv2d_first_use);
    mask                      = (uint64_t) v;
    return v >= 0;
}

void neurun_conv2d(const ggml_compute_params * params, const neurun_conv2d_args & a, int64_t rows, uint64_t mask) {
    const size_t  slice  = params->wsize / (size_t) params->nth / 64 * 64;
    float *       P      = (float *) ((char *) params->wdata + (size_t) params->ith * slice);
    const int64_t blocks = (a.OH + rows - 1) / rows;
    const int64_t jobs   = blocks * a.N;

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t n   = job / blocks;
        const int64_t oy0 = job % blocks * rows;
        neurun_conv2d_run(a, mask, n, oy0, std::min(oy0 + rows, a.OH), P);
    }
}

}

#endif

namespace {

[[maybe_unused]] bool neurun_conv_2d_try(const ggml_compute_params * params, ggml_tensor * dst) {
    if (neurun_conv0_ok(params, dst)) {
        neurun_compute_forward_conv0(params, dst, nullptr, dst);
        return true;
    }
#if NEURUN_CONV
    neurun_conv2d_args a    = {};
    int64_t            rows = 0;
    uint64_t           mask = 0;
    if (neurun_conv2d_ok(params, dst, a, rows, mask)) {
        neurun_conv2d(params, a, rows, mask);
        return true;
    }
#endif
    return false;
}

}

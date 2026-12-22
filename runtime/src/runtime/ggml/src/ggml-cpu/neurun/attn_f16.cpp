extern "C" bool neurun_attn1_f16(const struct ggml_compute_params * params, const struct ggml_tensor * kq,
                                 const struct ggml_tensor * sm, struct ggml_tensor * out, const struct ggml_tensor * vt,
                                 const struct ggml_tensor * qv, struct ggml_tensor * dst);

extern "C" bool neurun_attn1_f16_cat(const struct ggml_compute_params * params, const struct ggml_tensor * const * kq,
                                     const struct ggml_tensor * const * sm, const struct ggml_tensor * const * out,
                                     int n, struct ggml_tensor * cat);

#if NEURUN_F16_F32

#include <vector>

#include "../vec.h"

namespace {

constexpr int64_t neurun_attn1_max_q   = 4096;
constexpr int     neurun_attn1_max_set = 4;
constexpr int64_t neurun_attn_qb       = 8;
constexpr int64_t neurun_attn_max_kv   = 1024;

struct neurun_attn_kv_t {
    int64_t            kh = -1;
    int64_t            kn = 0;
    int64_t            vh = -1;
    int64_t            vk = 0;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> vx;
};
thread_local neurun_attn_kv_t neurun_attn_kv;

bool neurun_attn1_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

bool neurun_attn_kv_enabled() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

bool neurun_attn_softmax_inline() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

inline float neurun_attn_scale_max(float * x, int n, const float * m, float scale) {
    const float32x4_t vs = vdupq_n_f32(scale);
    float32x4_t       m0 = vdupq_n_f32(-INFINITY);
    float32x4_t       m1 = m0;
    int               i  = 0;
    if (m != nullptr) {
        for (; i + 8 <= n; i += 8) {
            const float32x4_t a = vaddq_f32(vmulq_f32(vld1q_f32(x + i), vs), vld1q_f32(m + i));
            const float32x4_t b = vaddq_f32(vmulq_f32(vld1q_f32(x + i + 4), vs), vld1q_f32(m + i + 4));
            vst1q_f32(x + i, a);
            vst1q_f32(x + i + 4, b);
            m0 = vmaxq_f32(m0, a);
            m1 = vmaxq_f32(m1, b);
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            const float32x4_t a = vmulq_f32(vld1q_f32(x + i), vs);
            const float32x4_t b = vmulq_f32(vld1q_f32(x + i + 4), vs);
            vst1q_f32(x + i, a);
            vst1q_f32(x + i + 4, b);
            m0 = vmaxq_f32(m0, a);
            m1 = vmaxq_f32(m1, b);
        }
    }
    float max = vmaxvq_f32(vmaxq_f32(m0, m1));
    for (; i < n; ++i) {
        float v = x[i] * scale;
        if (m != nullptr) {
            v = v + m[i];
        }
        x[i] = v;
        max  = MAX(max, v);
    }
    return max;
}

inline void neurun_attn_scale(float * x, int64_t n, float v) {
    const float32x4_t vv = vdupq_n_f32(v);
    int64_t           i  = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vv));
    }
    for (; i < n; ++i) {
        x[i] *= v;
    }
}

bool neurun_attn1_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const char * a0 = static_cast<const char *>(a->data);
    const char * b0 = static_cast<const char *>(b->data);
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

struct neurun_attn1_set {
    const struct ggml_tensor * K, * q, * V;
    float                      scale;
    int64_t                    dk, n_kv, H, dv, nq;
    const char *               mask;
    size_t                     m_nb1, m_nb2;
    int64_t                    m_ne2;
    const char *               qd;
    size_t                     q_nb1, q_nb2;
    char *                     out;
    size_t                     out_nb1, out_nb2;
    const struct ggml_tensor * K0, * V0;
    int64_t                    n0;

    bool                       vg;
    size_t                     vh;
};

constexpr int32_t neurun_attn1_prefix_magic = 0x3170726e;

void neurun_attn1_prefix(const struct ggml_tensor * kq, neurun_attn1_set * a) {
    int32_t magic = 0;
    int32_t n0    = 0;
    std::memcpy(&magic, kq->op_params, sizeof magic);
    if (magic != neurun_attn1_prefix_magic) {
        return;
    }
    std::memcpy(&n0, reinterpret_cast<const char *>(kq->op_params) + 4, sizeof n0);
    const struct ggml_tensor * K0 = nullptr;
    const struct ggml_tensor * V0 = nullptr;
    std::memcpy(&K0, reinterpret_cast<const char *>(kq->op_params) + 8, sizeof K0);
    std::memcpy(&V0, reinterpret_cast<const char *>(kq->op_params) + 16, sizeof V0);
    if (K0 == nullptr || V0 == nullptr || K0->data == nullptr || V0->data == nullptr || n0 < 1 || n0 > a->n_kv ||
        K0->type != GGML_TYPE_F16 || V0->type != GGML_TYPE_F16 || K0->ne[0] != a->dk || K0->ne[1] < n0 ||
        K0->ne[2] != a->H || K0->nb[0] != sizeof(ggml_fp16_t) || K0->nb[1] != a->K->nb[1]) {
        return;
    }
    if (a->vg ? V0->ne[0] != neurun_f16_g || V0->ne[1] < n0 || V0->ne[2] * neurun_f16_g != a->dv * a->H ||
                    V0->ne[3] != 1 || V0->nb[0] != sizeof(ggml_fp16_t) ||
                    V0->nb[1] != neurun_f16_g * sizeof(ggml_fp16_t) || V0->nb[2] % sizeof(ggml_fp16_t) != 0 ||
                    !neurun_f16_gemv_g_ok(a->n_kv)
              : V0->ne[0] < n0 || V0->ne[1] != a->dv * a->H || V0->nb[0] != sizeof(ggml_fp16_t) ||
                    V0->nb[1] % sizeof(ggml_fp16_t) != 0 || a->V->nb[2] != a->dv * a->V->nb[1] ||
                    !neurun_f16_gemv_split_ok(a->n_kv)) {
        return;
    }
    a->K0 = K0;
    a->V0 = V0;
    a->n0 = n0;
}

bool neurun_attn1_get(const struct ggml_tensor * kq, const struct ggml_tensor * sm, const struct ggml_tensor * out,
                      const struct ggml_tensor * vt, neurun_attn1_set * a, const struct ggml_tensor * qv = nullptr) {
    const struct ggml_tensor * K    = kq->src[0];
    const struct ggml_tensor * q    = qv != nullptr ? qv : kq->src[1];
    const struct ggml_tensor * V    = vt != nullptr ? vt : out->src[0];
    const struct ggml_tensor * mask = sm->src[1];
    if (!neurun_attn1_enabled() || K == nullptr || q == nullptr || V == nullptr || K->type != GGML_TYPE_F16 ||
        V->type != GGML_TYPE_F16 || q->type != GGML_TYPE_F32 || kq->type != GGML_TYPE_F32 ||
        sm->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || sm->src[0] != kq || sm->src[2] != nullptr ||
        out->src[1] != sm || K->data == nullptr || V->data == nullptr || q->data == nullptr) {
        return false;
    }

    const bool    vg = vt != nullptr;
    const int64_t dk = K->ne[0], n_kv = K->ne[1], H = K->ne[2], nq = q->ne[1];
    const int64_t dv = vg ? V->ne[1] * V->ne[2] : V->ne[1];
    if (K->ne[3] != 1 || q->ne[0] != dk || nq < 1 || q->ne[2] != H || q->ne[3] != 1 || V->ne[0] != n_kv ||
        out->ne[0] != dv || out->ne[1] != nq || out->ne[2] != H || out->ne[3] != 1 || K->nb[0] != sizeof(ggml_fp16_t) ||
        q->nb[0] != sizeof(float) || out->nb[0] != sizeof(float) || K->nb[1] % sizeof(ggml_fp16_t) != 0 || H < 1 ||
        dv < 1) {
        return false;
    }
    if (vg ? V->ne[1] != neurun_f16_g || V->ne[3] != H || V->nb[1] != sizeof(ggml_fp16_t) ||
                 V->nb[0] != neurun_f16_g * sizeof(ggml_fp16_t) || V->nb[2] % sizeof(ggml_fp16_t) != 0 ||
                 V->nb[3] % sizeof(ggml_fp16_t) != 0
           : V->ne[2] != H || V->ne[3] != 1 || V->nb[0] != sizeof(ggml_fp16_t) || V->nb[1] % sizeof(ggml_fp16_t) != 0) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F32 || mask->data == nullptr || mask->ne[0] != n_kv ||
                            mask->ne[1] < nq || mask->ne[2] < 1 || H % mask->ne[2] != 0 || mask->ne[3] != 1 ||
                            mask->nb[0] != sizeof(float))) {
        return false;
    }
    float scale    = 1.0f;
    float max_bias = 0.0f;
    std::memcpy(&scale, reinterpret_cast<const float *>(sm->op_params) + 0, sizeof(float));
    std::memcpy(&max_bias, reinterpret_cast<const float *>(sm->op_params) + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (nq == 1 && mask == nullptr) {
        if (!neurun_f16_gemv_ok(dk) || !neurun_f16_gemv_ok(n_kv) || (vg && !neurun_f16_gemv_g_ok(n_kv))) {
            return false;
        }
    } else if (n_kv > neurun_attn_max_kv || dk % neurun_f16_qk != 0 || dk > neurun_attn_max_kv || !neurun_f16_enabled() ||
               (n_kv % neurun_f16_qk != 0 && !neurun_f16_tail_enabled())) {
        return false;
    }
    *a = { K, q, V, scale, dk, n_kv, H, dv, nq,
           mask != nullptr ? static_cast<const char *>(mask->data) : nullptr,
           mask != nullptr ? mask->nb[1] : 0, mask != nullptr ? mask->nb[2] : 0, mask != nullptr ? mask->ne[2] : 1,
           static_cast<const char *>(q->data), q->nb[1], q->nb[2], nullptr, 0, 0, nullptr, nullptr, 0, vg,
           vg ? V->nb[3] : V->nb[2] };
    if (nq == 1 && mask == nullptr) {
        neurun_attn1_prefix(kq, a);
    }
    return true;
}

bool neurun_attn1_prefetch_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

#if defined(__APPLE__)
constexpr size_t neurun_attn1_line = 128;
#else
constexpr size_t neurun_attn1_line = 64;
#endif
constexpr int64_t neurun_attn1_chunk = 32;

inline void neurun_attn1_prefetch(const void * p, size_t bytes) {
    const uintptr_t b = reinterpret_cast<uintptr_t>(p);
    for (uintptr_t c = b & ~static_cast<uintptr_t>(neurun_attn1_line - 1); c < b + bytes; c += neurun_attn1_line) {
        __builtin_prefetch(reinterpret_cast<const void *>(c), 0, 2);
    }
}

void neurun_attn1_prefetch_v(const neurun_attn1_set & b, int64_t h, int64_t r0, int64_t r1) {
    const char * Vh  = static_cast<const char *>(b.V->data) + h * b.vh;
    const size_t run = static_cast<size_t>(b.n_kv - b.n0) * b.V->nb[0];
    const size_t ld  = b.vg ? b.V->nb[2] : b.V->nb[1];
    for (int64_t r = r0; r < r1; ++r) {
        neurun_attn1_prefetch(Vh + r * ld + b.n0 * b.V->nb[0], run);
    }
}

void neurun_attn1_prefetch_k(const neurun_attn1_set & b, int64_t h) {
    const char * Kh = static_cast<const char *>(b.K->data) + h * b.K->nb[2] + b.n0 * b.K->nb[1];
    neurun_attn1_prefetch(Kh, std::min<size_t>(4096, static_cast<size_t>(b.n_kv - b.n0) * b.K->nb[1]));
}

bool neurun_attn1_run(const struct ggml_compute_params * params, const neurun_attn1_set * a, int n, bool copy) {
    const int ith = params->ith;
    const int nth = params->nth;
    int64_t   units = 0;
    for (int s = 0; s < n; ++s) {
        units += a[s].H;
    }
    auto at = [&](int64_t u, int & s, int64_t & h) {
        s = 0;
        h = u;
        while (h >= a[s].H) {
            h -= a[s].H;
            ++s;
        }
    };
    alignas(16) float qc[neurun_attn1_max_q];
    if (copy) {
        int64_t need = 0;
        for (int64_t u = 0; u < units; u += nth) {
            int     s;
            int64_t h;
            at(u, s, h);
            need += a[s].dk;
        }
        if (need > neurun_attn1_max_q) {
            return false;
        }
        int64_t off = 0;
        for (int64_t u = ith; u < units; u += nth) {
            int     s;
            int64_t h;
            at(u, s, h);
            std::memcpy(qc + off, a[s].qd + h * a[s].q_nb2, a[s].dk * sizeof(float));
            off += a[s].dk;
        }
        ggml_barrier(params->threadpool);
    }
    alignas(16) float p[neurun_f16_max_k];
    int64_t           off      = 0;
    const bool        prefetch = neurun_attn1_prefetch_enabled();

    auto chunks = [&](const neurun_attn1_set & b) {
        return prefetch ? std::max<int64_t>(1, (b.n_kv - b.n0 + neurun_attn1_chunk - 1) / neurun_attn1_chunk) : 1;
    };
    if (prefetch && ith < units) {
        int     s;
        int64_t h;
        at(ith, s, h);
        neurun_attn1_prefetch_k(a[s], h);
    }
    for (int64_t u = ith; u < units; u += nth) {
        int     s;
        int64_t h;
        at(u, s, h);
        const neurun_attn1_set & b  = a[s];
        const ggml_fp16_t *      Kh = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(b.K->data) + h * b.K->nb[2]);
        const ggml_fp16_t *      Vh = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(b.V->data) + h * b.vh);
        const float * qh = copy ? qc + off : reinterpret_cast<const float *>(b.qd + h * b.q_nb2);
        off += b.dk;
        const int64_t ldk  = static_cast<int64_t>(b.K->nb[1] / sizeof(ggml_fp16_t));
        const int64_t n0   = b.n0;
        const int64_t runs = b.vg ? b.dv / neurun_f16_g : b.dv;
        if (n0 > 0) {
            const ggml_fp16_t * K0h = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(b.K0->data) + h * b.K0->nb[2]);
            neurun_f16_gemv(n0, b.dk, K0h, ldk, qh, p);
        }

        const int64_t nch = chunks(b);
        for (int64_t i = 0; i < nch; ++i) {
            const int64_t e0 = n0 + (b.n_kv - n0) * i / nch, e1 = n0 + (b.n_kv - n0) * (i + 1) / nch;
            if (prefetch) {
                neurun_attn1_prefetch_v(b, h, runs * i / nch, runs * (i + 1) / nch);
            }
            neurun_f16_gemv(e1 - e0, b.dk, Kh + e0 * ldk, ldk, qh, p + e0);
        }

        float max = -INFINITY;
        if (neurun_attn_softmax_inline()) {
            max = neurun_attn_scale_max(p, static_cast<int>(b.n_kv), nullptr, b.scale);
        } else {
            ggml_vec_scale_f32(static_cast<int>(b.n_kv), p, b.scale);
            ggml_vec_max_f32(static_cast<int>(b.n_kv), &max, p);
        }
        ggml_float sum = ggml_vec_soft_max_f32(static_cast<int>(b.n_kv), p, p, max);
        sum            = 1.0 / sum;
        if (neurun_attn_softmax_inline()) {
            neurun_attn_scale(p, b.n_kv, static_cast<float>(sum));
        } else {
            ggml_vec_scale_f32(static_cast<int>(b.n_kv), p, sum);
        }
        if (prefetch && u + nth < units) {
            int     s1;
            int64_t h1;
            at(u + nth, s1, h1);
            neurun_attn1_prefetch_k(a[s1], h1);
        }
        float * oh = reinterpret_cast<float *>(b.out + h * b.out_nb2);
        if (b.vg) {
            const int64_t ldg = static_cast<int64_t>(b.V->nb[2] / sizeof(ggml_fp16_t));
            if (n0 > 0) {
                const int64_t       ldg0 = static_cast<int64_t>(b.V0->nb[2] / sizeof(ggml_fp16_t));
                const ggml_fp16_t * V0h  = reinterpret_cast<const ggml_fp16_t *>(b.V0->data) + h * runs * ldg0;
                neurun_f16_gemv_g(b.dv, b.n_kv, V0h, ldg0, n0, Vh, ldg, p, oh);
            } else {
                neurun_f16_gemv_g(b.dv, b.n_kv, Vh, ldg, b.n_kv, Vh, ldg, p, oh);
            }
            continue;
        }
        const int64_t ldv = static_cast<int64_t>(b.V->nb[1] / sizeof(ggml_fp16_t));
        if (n0 > 0) {
            const int64_t       ldv0 = static_cast<int64_t>(b.V0->nb[1] / sizeof(ggml_fp16_t));
            const ggml_fp16_t * V0h  = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(b.V0->data)) + h * b.dv * ldv0;
            neurun_f16_gemv_split(b.dv, b.n_kv, V0h, ldv0, n0, b.V0->ne[0], Vh, ldv, p, oh);
        } else {
            neurun_f16_gemv(b.dv, b.n_kv, Vh, ldv, p, oh);
        }
    }
    return true;
}

inline void neurun_attn_rows(const neurun_attn1_set & a, int64_t h, int64_t j0, int64_t jn, int64_t * L,
                             const float ** mrow, int64_t & lmax, int64_t & kmax) {
    const int64_t n_kv    = a.n_kv;
    const int64_t vec_end = n_kv & ~int64_t(3);
    const int64_t whole   = n_kv / neurun_f16_qk * neurun_f16_qk;
    lmax                  = 0;
    kmax                  = 0;
    for (int64_t t = 0; t < jn; ++t) {
        const float * m = a.mask != nullptr ? reinterpret_cast<const float *>(a.mask + (j0 + t) * a.m_nb1 +
                                                                                (h % a.m_ne2) * a.m_nb2)
                                            : nullptr;
        int64_t e = n_kv;
        if (m != nullptr) {
            while (e > 0 && m[e - 1] == -INFINITY) {
                --e;
            }
        }
        int64_t l = n_kv;
        if (e > 0) {
            const int64_t l4 = (e + 3) & ~int64_t(3);
            l                = l4 <= vec_end ? l4 : n_kv;
        }
        const int64_t c = (l + neurun_f16_qk - 1) / neurun_f16_qk * neurun_f16_qk;
        mrow[t]         = m;
        L[t]            = l;
        lmax            = std::max(lmax, l);
        kmax            = std::max(kmax, c <= whole ? c : n_kv);
    }
}

inline void neurun_attn_softmax(float * pr, int64_t l, const float * m, float scale, int64_t to) {
    const int li = static_cast<int>(l);
    float     max;
    if (neurun_attn_softmax_inline()) {
        max = neurun_attn_scale_max(pr, li, m, scale);
    } else {
        ggml_vec_scale_f32(li, pr, scale);
        if (m != nullptr) {
            for (int i = 0; i < li; ++i) {
                pr[i] += m[i];
            }
        }
        max = -INFINITY;
        ggml_vec_max_f32(li, &max, pr);
    }
    ggml_float sum = ggml_vec_soft_max_f32(li, pr, pr, max);
    sum            = 1.0 / sum;
    if (neurun_attn_softmax_inline()) {
        neurun_attn_scale(pr, l, static_cast<float>(sum));
    } else {
        ggml_vec_scale_f32(li, pr, sum);
    }
    for (int64_t i = l; i < to; ++i) {
        pr[i] = 0.0f;
    }
}

NOINLINE void neurun_attn_unit(const neurun_attn1_set & a, int64_t h, int64_t j0, int64_t jn, bool kv = false) {
    constexpr int64_t QB = neurun_attn_qb, MK = neurun_attn_max_kv;
    alignas(16) float p[QB][MK + 4];
    alignas(16) float w[4 * MK];
    alignas(16) float xt[16 * 4];
    const int64_t     dk = a.dk;
    int64_t           L[QB], lmax = 0, kmax = 0;
    const float *     mrow[QB];
    neurun_attn_rows(a, h, j0, jn, L, mrow, lmax, kmax);
    const float * qj[QB];
    for (int64_t t = 0; t < jn; ++t) {
        qj[t] = reinterpret_cast<const float *>(a.qd + (j0 + t) * a.q_nb1 + h * a.q_nb2);
    }

    const ggml_fp16_t * Kh  = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(a.K->data) + h * a.K->nb[2]);
    const int64_t       ldk = static_cast<int64_t>(a.K->nb[1] / sizeof(ggml_fp16_t));
    neurun_attn_kv_t & C = neurun_attn_kv;
    if (kv) {
        const int64_t need = (lmax + 3) / 4 * 4;
        if (C.kh != h) {
            C.kh = h;
            C.kn = 0;
        }
        if (C.kn < need) {
            if (static_cast<int64_t>(C.k.size()) < need * dk) {
                C.k.resize(static_cast<size_t>((a.n_kv + 3) / 4 * 4 + 4) * dk);
            }
            for (int64_t i = C.kn; i < need; ++i) {
                const ggml_fp16_t * k  = Kh + ldk * std::min(i, a.n_kv - 1);
                float *             wr = C.k.data() + dk * i;
                for (int64_t e = 0; e < dk; e += 8) {
                    const float16x8_t hv = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t *>(k + e)));
                    vst1q_f32(wr + e, vcvt_f32_f16(vget_low_f16(hv)));
                    vst1q_f32(wr + e + 4, vcvt_high_f32_f16(hv));
                }
            }
            C.kn = need;
        }
    }
    for (int64_t i0 = 0; i0 < lmax; i0 += 4) {
        const int64_t rm = std::min<int64_t>(4, lmax - i0);
        const float * wk = kv ? C.k.data() + dk * i0 : w;
        for (int64_t r = 0; r < 4 && !kv; ++r) {
            const ggml_fp16_t * k  = Kh + ldk * (i0 + std::min(r, rm - 1));
            float *             wr = w + dk * r;
            for (int64_t e = 0; e < dk; e += 8) {
                const float16x8_t hv = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t *>(k + e)));
                vst1q_f32(wr + e, vcvt_f32_f16(vget_low_f16(hv)));
                vst1q_f32(wr + e + 4, vcvt_high_f32_f16(hv));
            }
        }
        for (int64_t t0 = 0; t0 < jn; t0 += 4) {
            const int64_t rn = std::min<int64_t>(4, jn - t0);
            const float * yc[4];
            for (int64_t c = 0; c < 4; ++c) {
                yc[c] = qj[t0 + std::min(c, rn - 1)];
            }
            float32x4_t o[4];
            neurun_f16_tile<4>(dk, wk, xt, yc, o);
            for (int64_t c = 0; c < rn; ++c) {
                vst1q_f32(&p[t0 + c][i0], o[c]);
            }
        }
    }

    for (int64_t t = 0; t < jn; ++t) {
        neurun_attn_softmax(p[t], L[t], mrow[t], a.scale, kmax);
    }

    const ggml_fp16_t * Vh   = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(a.V->data) + h * a.vh);
    const int64_t       ldv  = static_cast<int64_t>(a.V->nb[a.vg ? 2 : 1] / sizeof(ggml_fp16_t));
    const int64_t       rem0 = kmax / neurun_f16_qk * neurun_f16_qk + (kmax % neurun_f16_qk & ~int64_t(15));
    bool widen_v = true;
    if (kv) {
        widen_v = C.vh != h || C.vk != kmax;
        if (widen_v) {
            const size_t ng = static_cast<size_t>((a.dv + 3) / 4);
            if (C.v.size() < ng * 4 * kmax) {
                C.v.resize(ng * 4 * static_cast<size_t>(std::max<int64_t>(kmax, 128)));
            }
            if (C.vx.size() < ng * 64) {
                C.vx.resize(ng * 64);
            }
            C.vh = h;
            C.vk = kmax;
        }
    }
    for (int64_t c0 = 0; c0 < a.dv; c0 += 4) {
        const int64_t rm = std::min<int64_t>(4, a.dv - c0);
        float * const w_unit = w, * const xt_unit = xt;
        float * const w  = kv ? C.v.data() + 4 * kmax * (c0 / 4) : w_unit;
        float * const xt = kv ? C.vx.data() + 64 * (c0 / 4) : xt_unit;
        if (!widen_v) {
            goto values_ready;
        }
        if (a.vg) {
            const ggml_fp16_t * vc = Vh + ldv * (c0 / neurun_f16_g) + c0 % neurun_f16_g;
            int64_t             e  = 0;
            for (; e + 4 <= kmax; e += 4) {
                uint16x4_t p[4];
                for (int i = 0; i < 4; ++i) {
                    p[i] = vld1_u16(reinterpret_cast<const uint16_t *>(vc + neurun_f16_g * (e + i)));
                }
                const uint16x4x2_t t01 = vtrn_u16(p[0], p[1]);
                const uint16x4x2_t t23 = vtrn_u16(p[2], p[3]);
                const uint32x2x2_t c02 = vtrn_u32(vreinterpret_u32_u16(t01.val[0]), vreinterpret_u32_u16(t23.val[0]));
                const uint32x2x2_t c13 = vtrn_u32(vreinterpret_u32_u16(t01.val[1]), vreinterpret_u32_u16(t23.val[1]));
                const uint16x4_t   ch[4] = { vreinterpret_u16_u32(c02.val[0]), vreinterpret_u16_u32(c13.val[0]),
                                             vreinterpret_u16_u32(c02.val[1]), vreinterpret_u16_u32(c13.val[1]) };
                for (int64_t r = 0; r < 4; ++r) {
                    vst1q_f32(w + kmax * r + e, vcvt_f32_f16(vreinterpret_f16_u16(ch[r])));
                }
            }
            for (; e < kmax; ++e) {
                for (int64_t r = 0; r < 4; ++r) {
                    w[kmax * r + e] = GGML_CPU_FP16_TO_FP32(vc[neurun_f16_g * e + r]);
                }
            }
        }
        for (int64_t r = 0; r < 4 && !a.vg; ++r) {
            const ggml_fp16_t * v  = Vh + ldv * (c0 + std::min(r, rm - 1));
            float *             wr = w + kmax * r;
            int64_t             e  = 0;
            for (; e + 8 <= kmax; e += 8) {
                const float16x8_t hv = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t *>(v + e)));
                vst1q_f32(wr + e, vcvt_f32_f16(vget_low_f16(hv)));
                vst1q_f32(wr + e + 4, vcvt_high_f32_f16(hv));
            }
            for (; e < kmax; ++e) {
                wr[e] = GGML_CPU_FP16_TO_FP32(v[e]);
            }
        }
        for (int64_t e = rem0; e < kmax; ++e) {
            for (int64_t r = 0; r < 4; ++r) {
                xt[4 * (e - rem0) + r] = w[kmax * r + e];
            }
        }
    values_ready:
        for (int64_t t0 = 0; t0 < jn; t0 += 4) {
            const int64_t rn = std::min<int64_t>(4, jn - t0);
            const float * yc[4];
            for (int64_t c = 0; c < 4; ++c) {
                yc[c] = p[t0 + std::min(c, rn - 1)];
            }
            int64_t lim = 0;
            for (int64_t c = 0; c < rn; ++c) {
                lim = std::max(lim, L[t0 + c]);
            }
            float32x4_t o[4];
            neurun_f16_tile<4>(kmax, w, xt, yc, o, lim);
            for (int64_t c = 0; c < rn; ++c) {
                float * dst = reinterpret_cast<float *>(a.out + (j0 + t0 + c) * a.out_nb1 + h * a.out_nb2) + c0;
                if (rm == 4) {
                    vst1q_f32(dst, o[c]);
                } else {
                    float lanes[4];
                    vst1q_f32(lanes, o[c]);
                    for (int64_t r = 0; r < rm; ++r) {
                        dst[r] = lanes[r];
                    }
                }
            }
        }
    }
}

#if NEURUN_F16_SME

constexpr int64_t neurun_attn_sme_qb = NEURUN_F16_SME_T;
static_assert(neurun_attn_sme_qb == 2 * neurun_attn_qb, "an SME unit's NEON form is two NEON units");
constexpr int64_t neurun_attn_sme_kg = 8;
constexpr int64_t neurun_attn_sme_cg = 2;
constexpr int64_t neurun_attn_sme_dk = 256;

thread_local neurun_sme_buf neurun_attn_sme_wbuf;

__arm_locally_streaming __arm_new("za") NEURUN_F16_SME_FN NOINLINE void neurun_attn_sme_kernel(const float * const * wt,
                                                                                               const float * const * xt,
                                                                                               float * const * out,
                                                                                               int64_t ldo, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        neurun_f16_sme_chunk(wt[i], xt[i], out[i], ldo);
    }
}

void neurun_attn_sme_cols(const float * const * col, int64_t kd, int64_t k, float * __restrict__ xt) {
    for (int64_t e0 = 0; e0 < kd; e0 += 16) {
        for (int j4 = 0; j4 < 4; ++j4) {
            for (int w = 0; w < 4; ++w) {
                float32x4_t x[4];
                float32x4_t y[4];
                for (int r = 0; r < 4; ++r) {
                    x[r] = vld1q_f32(col[4 * j4 + r] + e0 + 4 * w);
                }
                neurun_tr4_f32(x, y);
                for (int u = 0; u < 4; ++u) {
                    vst1q_f32(xt + 16 * (e0 + neurun_f16_sme_pos(4 * w + u)) + 4 * j4, y[u]);
                }
            }
        }
    }
    std::memset(xt + 16 * kd, 0, sizeof(float) * static_cast<size_t>(16 * (k - kd)));
}

void neurun_attn_sme_rows(const ggml_fp16_t * const * row, int64_t k, float * __restrict__ wt) {
    for (int64_t e0 = 0; e0 < k; e0 += 16) {
        for (int r4 = 0; r4 < 4; ++r4) {
            for (int hh = 0; hh < 2; ++hh) {
                float16x8_t raw[4];
                for (int r = 0; r < 4; ++r) {
                    raw[r] = vld1q_f16((const float16_t *) (row[4 * r4 + r] + e0 + 8 * hh));
                }
                for (int w = 0; w < 2; ++w) {
                    float32x4_t x[4];
                    float32x4_t y[4];
                    for (int r = 0; r < 4; ++r) {
                        x[r] = w == 0 ? vcvt_f32_f16(vget_low_f16(raw[r])) : vcvt_high_f32_f16(raw[r]);
                    }
                    neurun_tr4_f32(x, y);
                    for (int u = 0; u < 4; ++u) {
                        vst1q_f32(wt + 16 * (e0 + neurun_f16_sme_pos(8 * hh + 4 * w + u)) + 4 * r4, y[u]);
                    }
                }
            }
        }
    }
}

void neurun_attn_sme_vals(const ggml_fp16_t * g0, const ggml_fp16_t * g1, int64_t kd, int64_t k,
                          float * __restrict__ wt) {
    for (int64_t e = 0; e < kd; ++e) {
        float *           d  = wt + 16 * (e - e % 16 + neurun_f16_sme_pos(static_cast<int>(e % 16)));
        const float16x8_t v0 = vld1q_f16((const float16_t *) (g0 + neurun_f16_g * e));
        const float16x8_t v1 = vld1q_f16((const float16_t *) (g1 + neurun_f16_g * e));
        vst1q_f32(d, vcvt_f32_f16(vget_low_f16(v0)));
        vst1q_f32(d + 4, vcvt_high_f32_f16(v0));
        vst1q_f32(d + 8, vcvt_f32_f16(vget_low_f16(v1)));
        vst1q_f32(d + 12, vcvt_high_f32_f16(v1));
    }
    std::memset(wt + 16 * kd, 0, sizeof(float) * static_cast<size_t>(16 * (k - kd)));
}

NOINLINE void neurun_attn_unit_sme(const neurun_attn1_set & a, int64_t h, int64_t j0, int64_t jn, const int64_t * L,
                                   const float * const * mrow, int64_t lmax, int64_t kmax) {
    constexpr int64_t T = NEURUN_F16_SME_T, VQ = NEURUN_F16_SME_VQ, OQ = NEURUN_F16_SME_OQ, QK = neurun_f16_qk;
    const int64_t     n_kv = a.n_kv, dk = a.dk, dv = a.dv;
    const int64_t     whole = n_kv / QK * QK;

    const bool    tail = kmax > whole;
    const int64_t kd   = tail ? whole + ((n_kv - whole) & ~int64_t(15)) : kmax;
    const int64_t nc   = (kd + QK - 1) / QK;
    const int64_t kp   = nc * QK;
    const int64_t nw   = tail ? whole / QK : nc;
    const int64_t nkb  = (lmax + T - 1) / T;
    const int64_t nqk  = dk / QK;
    const int64_t ps   = (n_kv + QK - 1) / QK * QK;
    const int64_t kg   = std::min(nkb, neurun_attn_sme_kg);
    const int64_t nct  = dv / T;
    const int64_t cg   = std::min(nct, neurun_attn_sme_cg);
    const size_t  qk_f = static_cast<size_t>(dk * T + kg * dk * T + kg * nqk * OQ);
    const size_t  pv_f = static_cast<size_t>(kp * T + cg * kp * T + cg * nc * OQ);
    float * const p    = reinterpret_cast<float *>(
        neurun_attn_sme_wbuf.get(sizeof(float) * (static_cast<size_t>(T * ps) + std::max(qk_f, pv_f))));
    float * const rest = p + T * ps;
    const float * wl[32];
    const float * xl[32];
    float *       ol[32];

    const float * qj[T];
    for (int64_t t = 0; t < T; ++t) {
        qj[t] = reinterpret_cast<const float *>(a.qd + (j0 + std::min(t, jn - 1)) * a.q_nb1 + h * a.q_nb2);
    }
    float * const xq  = rest;
    float * const wk  = xq + dk * T;
    float * const oqk = wk + kg * dk * T;
    neurun_attn_sme_cols(qj, dk, dk, xq);
    const ggml_fp16_t * Kh  = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(a.K->data) + h * a.K->nb[2]);
    const int64_t       ldk = static_cast<int64_t>(a.K->nb[1] / sizeof(ggml_fp16_t));
    for (int64_t b0 = 0; b0 < nkb; b0 += kg) {
        const int64_t nb = std::min(kg, nkb - b0);
        for (int64_t b = 0; b < nb; ++b) {
            const ggml_fp16_t * rows[T];
            for (int64_t r = 0; r < T; ++r) {
                rows[r] = Kh + ldk * std::min(T * (b0 + b) + r, lmax - 1);
            }
            neurun_attn_sme_rows(rows, dk, wk + b * dk * T);
            for (int64_t q = 0; q < nqk; ++q) {
                wl[b * nqk + q] = wk + b * dk * T + q * VQ;
                xl[b * nqk + q] = xq + q * VQ;
                ol[b * nqk + q] = nqk == 1 ? p + T * (b0 + b) : oqk + (b * nqk + q) * OQ;
            }
        }

        neurun_attn_sme_kernel(wl, xl, ol, nqk == 1 ? ps : T, nb * nqk);
        for (int64_t b = 0; b < nb && nqk > 1; ++b) {
            for (int64_t t = 0; t < jn; ++t) {
                float * dst = p + ps * t + T * (b0 + b);
                for (int r4 = 0; r4 < 4; ++r4) {
                    float64x2_t lo = vdupq_n_f64(0.0);
                    float64x2_t hi = vdupq_n_f64(0.0);
                    for (int64_t q = 0; q < nqk; ++q) {
                        const float32x4_t f = vld1q_f32(oqk + (b * nqk + q) * OQ + T * t + 4 * r4);
                        lo                  = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(f)));
                        hi                  = vaddq_f64(hi, vcvt_high_f64_f32(f));
                    }
                    vst1q_f32(dst + 4 * r4, vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
                }
            }
        }
    }

    for (int64_t t = 0; t < T; ++t) {
        if (t < jn) {
            neurun_attn_softmax(p + ps * t, L[t], mrow[t], a.scale, ps);
        } else {
            std::memset(p + ps * t, 0, sizeof(float) * static_cast<size_t>(ps));
        }
    }

    const float * pc[T];
    for (int64_t t = 0; t < T; ++t) {
        pc[t] = p + ps * t;
    }
    float * const xp  = rest;
    float * const wv  = xp + kp * T;
    float * const opv = wv + cg * kp * T;
    neurun_attn_sme_cols(pc, kd, kp, xp);
    const ggml_fp16_t * Vh   = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(a.V->data) + h * a.vh);
    const int64_t       ldg  = static_cast<int64_t>(a.V->nb[2] / sizeof(ggml_fp16_t));
    const int64_t       nr   = tail ? n_kv - kd : 0;
    const uint64_t      mask = neurun_f16_rem_mask[nr];
    alignas(16) float   xr[16 * T];
    for (int64_t c0 = 0; c0 < nct; c0 += cg) {
        const int64_t n = std::min(cg, nct - c0);
        for (int64_t ci = 0; ci < n; ++ci) {
            const int64_t g = 2 * (c0 + ci);
            neurun_attn_sme_vals(Vh + ldg * g, Vh + ldg * (g + 1), kd, kp, wv + ci * kp * T);
            for (int64_t q = 0; q < nc; ++q) {
                wl[ci * nc + q] = wv + ci * kp * T + q * VQ;
                xl[ci * nc + q] = xp + q * VQ;
                ol[ci * nc + q] = opv + (ci * nc + q) * OQ;
            }
        }
        neurun_attn_sme_kernel(wl, xl, ol, T, n * nc);
        for (int64_t ci = 0; ci < n; ++ci) {
            const int64_t ct = c0 + ci;
            for (int64_t i = 0; i < nr; ++i) {
                const int64_t     e  = kd + i;
                const float16x8_t v0 = vld1q_f16((const float16_t *) (Vh + ldg * (2 * ct) + neurun_f16_g * e));
                const float16x8_t v1 = vld1q_f16((const float16_t *) (Vh + ldg * (2 * ct + 1) + neurun_f16_g * e));
                vst1q_f32(xr + T * i, vcvt_f32_f16(vget_low_f16(v0)));
                vst1q_f32(xr + T * i + 4, vcvt_high_f32_f16(v0));
                vst1q_f32(xr + T * i + 8, vcvt_f32_f16(vget_low_f16(v1)));
                vst1q_f32(xr + T * i + 12, vcvt_high_f32_f16(v1));
            }
            for (int64_t t = 0; t < jn; ++t) {
                float *       dst = reinterpret_cast<float *>(a.out + (j0 + t) * a.out_nb1 + h * a.out_nb2) + T * ct;
                const float * pr  = p + ps * t + kd;
                const float * oc  = opv + ci * nc * OQ + T * t;
                for (int r4 = 0; r4 < 4; ++r4) {
                    float64x2_t lo = vdupq_n_f64(0.0);
                    float64x2_t hi = vdupq_n_f64(0.0);
                    for (int64_t q = 0; q < nw; ++q) {
                        const float32x4_t f = vld1q_f32(oc + q * OQ + 4 * r4);
                        lo                  = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(f)));
                        hi                  = vaddq_f64(hi, vcvt_high_f64_f32(f));
                    }
                    if (tail) {
                        float32x4_t f = kd > whole ? vld1q_f32(oc + nw * OQ + 4 * r4) : vdupq_n_f32(0.0f);
                        for (int64_t i = 0; i < nr; ++i) {
                            const float32x4_t xi = vld1q_f32(xr + T * i + 4 * r4);
                            f = ((mask >> i) & 1) != 0 ? vfmaq_n_f32(f, xi, pr[i]) : vaddq_f32(f, vmulq_n_f32(xi, pr[i]));
                        }
                        lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(f)));
                        hi = vaddq_f64(hi, vcvt_high_f64_f32(f));
                    }
                    vst1q_f32(dst + 4 * r4, vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
                }
            }
        }
    }
}

struct neurun_attn_sme_pace_t {
    double  sme   = 0.0;
    double  neon  = 0.0;
    int64_t units = 0;
    bool    shown = false;
};

thread_local neurun_attn_sme_pace_t neurun_attn_sme_pace;

void neurun_attn_unit_paced(const neurun_attn1_set & a, int64_t h, int64_t j0, int64_t jn) {
    int64_t       L[neurun_attn_sme_qb];
    const float * mrow[neurun_attn_sme_qb];
    int64_t       lmax = 0;
    int64_t       kmax = 0;
    neurun_attn_rows(a, h, j0, jn, L, mrow, lmax, kmax);
    neurun_attn_sme_pace_t & p = neurun_attn_sme_pace;
    bool                     sme;
    if (p.sme == 0.0) {
        sme = true;
    } else if (p.neon == 0.0) {
        sme = false;
    } else {
        const bool faster = p.sme <= p.neon;
        sme               = (p.units % 64 == 63) ? !faster : faster;
    }
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (sme) {
        neurun_attn_unit_sme(a, h, j0, jn, L, mrow, lmax, kmax);
    } else {
        for (int64_t s = 0; s < jn; s += neurun_attn_qb) {
            neurun_attn_unit(a, h, j0 + s, std::min(neurun_attn_qb, jn - s));
        }
    }
    const double ns   = (double) (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start);
    const double rate = ns / ((double) jn * (double) (lmax * a.dk + kmax * a.dv));
    double &     avg  = sme ? p.sme : p.neon;
    avg               = avg == 0.0 ? rate : 0.75 * avg + 0.25 * rate;
    ++p.units;
    if (!p.shown && p.units >= 256) {
        p.shown = true;
        GGML_LOG_DEBUG("neutts attn sme: a thread's units at %.1f GMAC/s on SME, %.1f on NEON\n", 1.0 / p.sme,
                       1.0 / p.neon);
    }
}

bool neurun_attn_sme_selftest() {
    constexpr int64_t H = 2, D = 64, G = neurun_f16_g;
    uint32_t          state = 0x510e527fu;
    auto              next  = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    auto value = [&next](float range) {
        const uint32_t r = next();
        if (r % 29 == 0) {
            return (r & 64) ? -0.0f : 0.0f;
        }
        return range * ((float) (next() % 65536) / 32768.0f - 1.0f);
    };
    struct tcase {
        int64_t n_kv, nq;
        bool    masked;
        int64_t dk;
    };
    for (const tcase tc : { tcase{ 178, 16, true, 64 }, tcase{ 165, 13, true, 64 }, tcase{ 73, 16, true, 64 },
                            tcase{ 128, 16, true, 64 }, tcase{ 37, 16, true, 64 }, tcase{ 165, 16, false, 64 },
                            tcase{ 178, 16, true, 128 } }) {
        const int64_t            n_kv = tc.n_kv, nq = tc.nq, cap = (n_kv + 63) / 64 * 64, DK = tc.dk;
        std::vector<ggml_fp16_t> Kd(static_cast<size_t>(DK * cap * H));
        std::vector<ggml_fp16_t> Vd(static_cast<size_t>(D * cap * H));
        std::vector<float>       Q(static_cast<size_t>(DK * nq * H));
        std::vector<float>       M(static_cast<size_t>(n_kv * nq));
        std::vector<float>       ref(static_cast<size_t>(D * nq * H), 1.0f);
        std::vector<float>       got(static_cast<size_t>(D * nq * H), -1.0f);
        for (ggml_fp16_t & x : Kd) {
            x = GGML_CPU_FP32_TO_FP16(value(2.0f));
        }
        for (ggml_fp16_t & x : Vd) {
            x = GGML_CPU_FP32_TO_FP16(value(2.0f));
        }
        for (float & x : Q) {
            x = value(1.5f);
        }
        for (int64_t t = 0; t < nq; ++t) {
            const int64_t e = t == nq - 1 ? n_kv : std::max<int64_t>(1, n_kv * (t + 1) / nq - (int64_t) (next() % 5));
            for (int64_t j = 0; j < n_kv; ++j) {
                M[n_kv * t + j] = j < e ? 0.0f : -INFINITY;
            }
        }
        struct ggml_tensor Kt;
        struct ggml_tensor Vt;
        std::memset(&Kt, 0, sizeof Kt);
        std::memset(&Vt, 0, sizeof Vt);
        Kt.data  = Kd.data();
        Kt.nb[1] = DK * sizeof(ggml_fp16_t);
        Kt.nb[2] = DK * cap * sizeof(ggml_fp16_t);
        Vt.data  = Vd.data();
        Vt.nb[0] = G * sizeof(ggml_fp16_t);
        Vt.nb[1] = sizeof(ggml_fp16_t);
        Vt.nb[2] = G * cap * sizeof(ggml_fp16_t);
        Vt.nb[3] = D * cap * sizeof(ggml_fp16_t);
        neurun_attn1_set a = { &Kt, nullptr, &Vt, 0.125f, DK, n_kv, H, D, nq,
                               tc.masked ? reinterpret_cast<const char *>(M.data()) : nullptr,
                               static_cast<size_t>(n_kv) * sizeof(float), 0, 1,
                               reinterpret_cast<const char *>(Q.data()), DK * sizeof(float),
                               static_cast<size_t>(DK * nq) * sizeof(float), nullptr, D * sizeof(float),
                               static_cast<size_t>(D * nq) * sizeof(float), nullptr, nullptr, 0, true, Vt.nb[3] };
        for (int64_t h = 0; h < H; ++h) {
            a.out = reinterpret_cast<char *>(ref.data());
            for (int64_t s = 0; s < nq; s += neurun_attn_qb) {
                neurun_attn_unit(a, h, s, std::min(neurun_attn_qb, nq - s));
            }
            a.out = reinterpret_cast<char *>(got.data());
            int64_t       L[neurun_attn_sme_qb];
            const float * mrow[neurun_attn_sme_qb];
            int64_t       lmax = 0;
            int64_t       kmax = 0;
            neurun_attn_rows(a, h, 0, nq, L, mrow, lmax, kmax);
            neurun_attn_unit_sme(a, h, 0, nq, L, mrow, lmax, kmax);
        }
        if (std::memcmp(ref.data(), got.data(), sizeof(float) * ref.size()) != 0) {
            return false;
        }
    }
    return true;
}

bool neurun_attn_sme_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_f16_enabled() || !neurun_f16_tail_enabled() || !neurun_f16_sme_enabled()) {
            return false;
        }
        if (!neurun_attn_sme_selftest()) {
            GGML_LOG_WARN("neutts: F16 attention: the SME units differ from the NEON units on this build; using NEON\n");
            return false;
        }
        GGML_LOG_INFO("neutts: F16 attention, many queries: units of 16 queries on SME where a thread finds it faster "
                      "(bit-identical to the NEON units)\n");
        return true;
    }();
    return enabled;
}

bool neurun_attn_sme_takes(const neurun_attn1_set & a) {
    return a.vg && a.nq >= neurun_attn_sme_qb && a.dk % neurun_f16_qk == 0 && a.dk <= neurun_attn_sme_dk &&
           a.dv % NEURUN_F16_SME_T == 0 && a.n_kv <= neurun_attn_max_kv && neurun_attn_sme_enabled();
}

#endif

bool neurun_attn_run(const struct ggml_compute_params * params, neurun_attn1_set a, bool copy, bool copy_mask) {
    const int     ith   = params->ith;
    const int     nth   = params->nth;
#if NEURUN_F16_SME
    const bool    sme   = neurun_attn_sme_takes(a);
#else
    const bool    sme   = false;
#endif
    const int64_t qb    = sme ? 2 * neurun_attn_qb : neurun_attn_qb;
    const int64_t nblk  = (a.nq + qb - 1) / qb;
    const int64_t units = nblk * a.H;
    const int64_t qn    = copy ? a.nq * a.H * a.dk : 0;
    const int64_t mrows = copy_mask ? a.nq * a.m_ne2 : 0;
    if (copy || copy_mask) {
        const size_t need = static_cast<size_t>(qn + mrows * a.n_kv) * sizeof(float);
        if (params->wdata == nullptr || params->wsize < need) {
            return false;
        }
        float * qc = static_cast<float *>(params->wdata);
        for (int64_t r = ith; copy && r < a.nq * a.H; r += nth) {
            std::memcpy(qc + r * a.dk, a.qd + (r % a.nq) * a.q_nb1 + (r / a.nq) * a.q_nb2, a.dk * sizeof(float));
        }
        float * mc = qc + qn;
        for (int64_t r = ith; r < mrows; r += nth) {
            std::memcpy(mc + r * a.n_kv, a.mask + (r % a.nq) * a.m_nb1 + (r / a.nq) * a.m_nb2, a.n_kv * sizeof(float));
        }
        if (copy) {
            a.qd    = reinterpret_cast<const char *>(qc);
            a.q_nb1 = a.dk * sizeof(float);
            a.q_nb2 = a.nq * a.dk * sizeof(float);
        }
        if (copy_mask) {
            a.mask  = reinterpret_cast<const char *>(mc);
            a.m_nb1 = a.n_kv * sizeof(float);
            a.m_nb2 = a.nq * a.n_kv * sizeof(float);
        }
    }
    if (ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, nth);
    }
    ggml_barrier(params->threadpool);

    const bool kv = !sme && neurun_attn_kv_enabled();
    neurun_attn_kv.kh = neurun_attn_kv.vh = -1;
    for (int64_t u = ith; u < units; u = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t blk = kv ? nblk - 1 - u % nblk : nblk - 1 - u / a.H;
        const int64_t h   = kv ? u / nblk : u % a.H;
        const int64_t j0  = blk * qb;
        const int64_t jn  = std::min<int64_t>(qb, a.nq - j0);
#if NEURUN_F16_SME
        if (sme) {
            neurun_attn_unit_paced(a, h, j0, jn);
            continue;
        }
#endif
        neurun_attn_unit(a, h, j0, jn, kv);
    }
    return true;
}

}

extern "C" bool neurun_attn1_f16(const struct ggml_compute_params * params, const struct ggml_tensor * kq,
                                 const struct ggml_tensor * sm, struct ggml_tensor * out, const struct ggml_tensor * vt,
                                 const struct ggml_tensor * qv, struct ggml_tensor * dst) {
    neurun_attn1_set           a;
    const struct ggml_tensor * w = dst != nullptr ? dst : out;
    if (w->data == nullptr || !neurun_attn1_get(kq, sm, out, vt, &a, qv) || neurun_attn1_overlap(w, a.K) ||
        neurun_attn1_overlap(w, a.V) || (a.n0 > 0 && (neurun_attn1_overlap(w, a.K0) || neurun_attn1_overlap(w, a.V0)))) {
        return false;
    }
    if (dst != nullptr && (dst->type != GGML_TYPE_F32 || dst->ne[0] != a.dv || dst->ne[1] != a.H ||
                           dst->ne[2] != a.nq || dst->ne[3] != 1 || dst->nb[0] != sizeof(float))) {
        return false;
    }
    a.out     = static_cast<char *>(w->data);
    a.out_nb1 = dst != nullptr ? dst->nb[2] : out->nb[1];
    a.out_nb2 = dst != nullptr ? dst->nb[1] : out->nb[2];

    const bool copy = neurun_attn1_overlap(w, a.q);
    if (a.nq == 1 && a.mask == nullptr) {
        return neurun_attn1_run(params, &a, 1, copy);
    }
    return neurun_attn_run(params, a, copy, sm->src[1] != nullptr && neurun_attn1_overlap(w, sm->src[1]));
}

extern "C" bool neurun_attn1_f16_cat(const struct ggml_compute_params * params, const struct ggml_tensor * const * kq,
                                     const struct ggml_tensor * const * sm, const struct ggml_tensor * const * out,
                                     int n, struct ggml_tensor * cat) {
    if (n < 1 || n > neurun_attn1_max_set || cat->data == nullptr || cat->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(cat) || cat->ne[1] != n || cat->ne[2] != 1 || cat->ne[3] != 1) {
        return false;
    }
    neurun_attn1_set a[neurun_attn1_max_set];
    bool             copy = false;
    for (int s = 0; s < n; ++s) {
        if (!neurun_attn1_get(kq[s], sm[s], out[s], nullptr, &a[s]) || a[s].nq != 1 || a[s].mask != nullptr ||
            a[s].dv * a[s].H != cat->ne[0] || neurun_attn1_overlap(cat, a[s].K) || neurun_attn1_overlap(cat, a[s].V) ||
            (a[s].n0 > 0 && (neurun_attn1_overlap(cat, a[s].K0) || neurun_attn1_overlap(cat, a[s].V0)))) {
            return false;
        }
        a[s].out     = static_cast<char *>(cat->data) + s * cat->nb[1];
        a[s].out_nb2 = a[s].dv * sizeof(float);
        copy         = copy || neurun_attn1_overlap(cat, a[s].q);
    }
    return neurun_attn1_run(params, a, n, copy);
}

#else

extern "C" bool neurun_attn1_f16(const struct ggml_compute_params *, const struct ggml_tensor *,
                                 const struct ggml_tensor *, struct ggml_tensor *, const struct ggml_tensor *,
                                 const struct ggml_tensor *, struct ggml_tensor *) {
    return false;
}

extern "C" bool neurun_attn1_f16_cat(const struct ggml_compute_params *, const struct ggml_tensor * const *,
                                     const struct ggml_tensor * const *, const struct ggml_tensor * const *, int,
                                     struct ggml_tensor *) {
    return false;
}

#endif

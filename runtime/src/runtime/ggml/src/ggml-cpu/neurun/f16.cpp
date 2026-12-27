#if NEURUN_F16_F32

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml-cpu.h"

namespace {

constexpr int64_t neurun_f16_qk    = 64;
constexpr int64_t neurun_f16_max_k = 2048;
constexpr int64_t neurun_f16_bm    = 16;
constexpr int64_t neurun_f16_bn    = 24;
constexpr int     neurun_f16_rn    = 4;

struct neurun_f16_args {
    int64_t             k;
    const ggml_fp16_t * A;
    int64_t             lda;
    const float *       B;
    int64_t             ldb;
    float *             C;
    int64_t             ldc;
};

template <int RN>
inline void neurun_f16_acc(const float * const * x, const float * const * y, int j, float32x4_t (&s)[RN][4],
                           int steps = 4) {
    for (int st = 0; st < steps; ++st) {
        const int   o = 16 * st + 4 * j;
        float32x4_t xv[4];
        float32x4_t yv[RN];
        for (int r = 0; r < 4; ++r) {
            xv[r] = vld1q_f32(x[r] + o);
        }
        for (int c = 0; c < RN; ++c) {
            yv[c] = vld1q_f32(y[c] + o);
        }
        for (int c = 0; c < RN; ++c) {
            for (int r = 0; r < 4; ++r) {
                s[c][r] = st == 0 ? vmulq_f32(xv[r], yv[c]) : vfmaq_f32(s[c][r], xv[r], yv[c]);
            }
        }
    }
}

template <int RN>
inline void neurun_f16_chunk(const float * const * x, const float * const * y, float32x4_t (&v)[RN], int steps = 4) {
    alignas(16) float tm[RN * 4 * 4];
    {
        float32x4_t s0[RN][4];
        float32x4_t s2[RN][4];
        neurun_f16_acc<RN>(x, y, 0, s0, steps);
        neurun_f16_acc<RN>(x, y, 2, s2, steps);
        for (int c = 0; c < RN; ++c) {
            for (int r = 0; r < 4; ++r) {
                vst1q_f32(tm + 4 * (4 * c + r), vaddq_f32(s0[c][r], s2[c][r]));
            }
        }
        __asm__ volatile("" : : "r"(tm) : "memory");
    }
    float32x4_t s1[RN][4];
    float32x4_t s3[RN][4];
    neurun_f16_acc<RN>(x, y, 1, s1, steps);
    neurun_f16_acc<RN>(x, y, 3, s3, steps);
    __asm__ volatile("" : : "r"(tm) : "memory");
    for (int c = 0; c < RN; ++c) {
        float32x4_t u[4];
        for (int r = 0; r < 4; ++r) {
            u[r] = vaddq_f32(vld1q_f32(tm + 4 * (4 * c + r)), vaddq_f32(s1[c][r], s3[c][r]));
        }
        v[c] = vpaddq_f32(vpaddq_f32(u[0], u[1]), vpaddq_f32(u[2], u[3]));
    }
}

uint64_t neurun_f16_rem_mask[16];

template <int RN>
inline void neurun_f16_tail(int64_t r, const float * const * x, const float * xt, const float * const * y,
                            float32x4_t (&v)[RN], int64_t lim = INT64_MAX) {
    const int64_t  r16  = r & ~int64_t(15);
    const uint64_t mask = neurun_f16_rem_mask[r - r16];
    const int64_t  s16  = lim < r16 ? (lim + 15) & ~int64_t(15) : r16;
    const int64_t  rend = lim < r ? std::max(lim, r16) : r;
    for (int c = 0; c < RN; ++c) {
        float32x4_t u[4];
        for (int row = 0; row < 4; ++row) {
            float32x4_t s[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
            for (int64_t st = 0; st < s16; st += 16) {
                for (int j = 0; j < 4; ++j) {
                    s[j] = vfmaq_f32(s[j], vld1q_f32(x[row] + st + 4 * j), vld1q_f32(y[c] + st + 4 * j));
                }
            }
            u[row] = vaddq_f32(vaddq_f32(s[0], s[2]), vaddq_f32(s[1], s[3]));
        }
        float32x4_t sum = vpaddq_f32(vpaddq_f32(u[0], u[1]), vpaddq_f32(u[2], u[3]));
        for (int64_t i = r16; i < rend; ++i) {
            const float32x4_t xi = vld1q_f32(xt + 4 * (i - r16));
            const float       yi = y[c][i];
            sum = ((mask >> (i - r16)) & 1) != 0 ? vfmaq_n_f32(sum, xi, yi) : vaddq_f32(sum, vmulq_n_f32(xi, yi));
        }
        v[c] = sum;
    }
}

template <int RN>
inline void neurun_f16_tile(int64_t k, const float * w, const float * xt, const float * const * yc,
                            float32x4_t (&out)[RN], int64_t lim = INT64_MAX) {
    float32x4_t   part[neurun_f16_max_k / neurun_f16_qk + 1][RN];
    const int64_t nq0 = k / neurun_f16_qk;
    const int64_t nq  = lim < k ? std::min(nq0, (lim + neurun_f16_qk - 1) / neurun_f16_qk) : nq0;
    for (int64_t q = 0; q < nq; ++q) {
        const int64_t e    = q * neurun_f16_qk;
        const float * x[4] = { w + e, w + k + e, w + 2 * k + e, w + 3 * k + e };
        const float * y[RN];
        for (int c = 0; c < RN; ++c) {
            y[c] = yc[c] + e;
        }
        const int steps = lim - e < neurun_f16_qk ? static_cast<int>((lim - e + 15) / 16) : 4;
        neurun_f16_chunk<RN>(x, y, part[q], steps);
    }
    const int64_t np = nq < nq0 ? nq : nq0 + (k % neurun_f16_qk != 0 ? 1 : 0);
    if (np > nq) {
        const int64_t e    = nq * neurun_f16_qk;
        const float * x[4] = { w + e, w + k + e, w + 2 * k + e, w + 3 * k + e };
        const float * y[RN];
        for (int c = 0; c < RN; ++c) {
            y[c] = yc[c] + e;
        }
        neurun_f16_tail<RN>(k - e, x, xt, y, part[nq], lim - e);
    }
    for (int c = 0; c < RN; ++c) {
        float64x2_t lo = vdupq_n_f64(0.0);
        float64x2_t hi = vdupq_n_f64(0.0);
        for (int64_t q = 0; q < np; ++q) {
            lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(part[q][c])));
            hi = vaddq_f64(hi, vcvt_high_f64_f32(part[q][c]));
        }
        out[c] = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);
    }
}

NOINLINE void neurun_f16_job(const neurun_f16_args & g, int64_t i0, int64_t i1, int64_t j0, int64_t j1) {
    constexpr int     RN = neurun_f16_rn;
    alignas(16) float w[4 * neurun_f16_max_k];
    const int64_t     k = g.k;

    for (int64_t ii = i0; ii < i1; ii += 4) {
        const int rm = static_cast<int>(std::min<int64_t>(4, i1 - ii));
        for (int r = 0; r < 4; ++r) {
            const uint16_t * a  = reinterpret_cast<const uint16_t *>(g.A + g.lda * (ii + std::min(r, rm - 1)));
            float *          wr = w + k * r;
            int64_t          e  = 0;
            for (; e + 8 <= k; e += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(a + e));
                vst1q_f32(wr + e, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(wr + e + 4, vcvt_high_f32_f16(h));
            }
            for (; e < k; ++e) {
                wr[e] = GGML_CPU_FP16_TO_FP32(g.A[g.lda * (ii + std::min(r, rm - 1)) + e]);
            }
        }

        alignas(16) float xt[16 * 4];
        const int64_t     rem0 = k / neurun_f16_qk * neurun_f16_qk + (k % neurun_f16_qk & ~int64_t(15));
        for (int64_t e = rem0; e < k; ++e) {
            for (int r = 0; r < 4; ++r) {
                xt[4 * (e - rem0) + r] = w[k * r + e];
            }
        }

        for (int64_t jj = j0; jj < j1; jj += RN) {
            const int64_t rn = std::min<int64_t>(RN, j1 - jj);
            const float * yc[RN];
            for (int c = 0; c < RN; ++c) {
                yc[c] = g.B + g.ldb * (jj + std::min<int64_t>(c, rn - 1));
            }
            float32x4_t out[RN];
            neurun_f16_tile<RN>(k, w, xt, yc, out);
            for (int64_t c = 0; c < rn; ++c) {
                float * dst = g.C + g.ldc * (jj + c) + ii;
                if (rm == 4) {
                    vst1q_f32(dst, out[c]);
                } else {
                    float lanes[4];
                    vst1q_f32(lanes, out[c]);
                    for (int r = 0; r < rm; ++r) {
                        dst[r] = lanes[r];
                    }
                }
            }
        }
    }
}

bool neurun_f16_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_f16_args & g) {
    const int64_t row_jobs = (m + neurun_f16_bm - 1) / neurun_f16_bm;
    const int64_t jobs     = row_jobs * ((n + neurun_f16_bn - 1) / neurun_f16_bn);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * neurun_f16_bm;
        const int64_t j0 = job / row_jobs * neurun_f16_bn;
        neurun_f16_job(g, i0, std::min(i0 + neurun_f16_bm, m), j0, std::min(j0 + neurun_f16_bn, n));
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_f16_matches_upstream(int64_t k) {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    if (tr == nullptr || tr->vec_dot == nullptr || tr->vec_dot_type != GGML_TYPE_F32) {
        return false;
    }
    constexpr int64_t        m = 7, n = 5;
    std::vector<ggml_fp16_t> A(m * k);
    std::vector<float>       B(n * k);
    uint32_t                 state = 0x9e3779b9u;
    auto                     next  = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (auto & a : A) {
        const uint32_t sign = (next() & 1u) << 15;
        const uint32_t expo = next() % 18u;
        a                   = static_cast<ggml_fp16_t>(sign | (expo << 10) | (next() & 0x3ffu));
    }
    for (auto & b : B) {
        const uint32_t bits = ((next() & 1u) << 31) | ((117u + next() % 14u) << 23) | (next() & 0x7fffffu);
        std::memcpy(&b, &bits, sizeof b);
    }
    for (int64_t e = 0; e < neurun_f16_qk; ++e) {
        if (2 * neurun_f16_qk + e < k) {
            A[1 * k + 2 * neurun_f16_qk + e] = static_cast<ggml_fp16_t>(0x8000u);
        }
        if (5 * neurun_f16_qk + e < k) {
            A[3 * k + 5 * neurun_f16_qk + e] = static_cast<ggml_fp16_t>((e & 1) ? 0x8000u : 0u);
        }
    }
    for (int64_t e = 0; e < k; ++e) {
        A[5 * k + e] = static_cast<ggml_fp16_t>((e % 3) ? 0x8000u : 0u);
    }

    std::vector<float> ref(m * n, 0.0f);
    std::vector<float> got(m * n, -1.0f);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            tr->vec_dot(static_cast<int>(k), &ref[j * m + i], 0, A.data() + k * i, 0, B.data() + k * j, 0, 1);
        }
    }
    const neurun_f16_args g = { k, A.data(), k, B.data(), k, got.data(), m };
    neurun_f16_job(g, 0, m, 0, n);
    return std::memcmp(ref.data(), got.data(), sizeof(float) * ref.size()) == 0;
}

bool neurun_f16_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_f16_matches_upstream(9 * neurun_f16_qk)) {
            GGML_LOG_WARN("neutts: F16 x F32 matmul: the tiled kernel differs from ggml_vec_dot_f16_f32 on this build; "
                          "using upstream's\n");
            return false;
        }
        GGML_LOG_INFO("neutts: F16 x F32 matmul: 4x4 tiles from the job counter (bit-identical to "
                      "ggml_vec_dot_f16_f32)\n");
        return true;
    }();
    return enabled;
}

bool neurun_f16_probe_remainders() {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    constexpr float fused = 0x1p-6f + 0x1p-18f + 0x1p-24f, unfused = 0x1p-6f + 0x1p-18f;
    for (int64_t L = 1; L < 16; ++L) {
        uint64_t mask = 0;
        for (int64_t t = 0; t < L; ++t) {
            ggml_fp16_t x[32];
            float       y[32];
            for (int e = 0; e < 32; ++e) {
                x[e] = GGML_CPU_FP32_TO_FP16(0.0f);
                y[e] = 0.0f;
            }
            x[0]      = GGML_CPU_FP32_TO_FP16(-1.0f);
            y[0]      = 1.0f;
            x[16 + t] = GGML_CPU_FP32_TO_FP16(1.0f + 0x1p-6f);
            y[16 + t] = 1.0f + 0x1p-18f;
            float v   = 0.0f;
            tr->vec_dot(static_cast<int>(16 + L), &v, 0, x, 0, y, 0, 1);
            if (v == fused) {
                mask |= uint64_t(1) << t;
            } else if (v != unfused) {
                return false;
            }
        }
        neurun_f16_rem_mask[L] = mask;
    }
    return true;
}

bool neurun_f16_tail_enabled() {
    static const bool enabled = [] {
        if (!neurun_f16_probe_remainders()) {
            GGML_LOG_WARN("neutts: F16 x F32 matmul: ggml_vec_dot_f32's remainder rounds neither way on this build; "
                          "only rows of whole chunks are taken\n");
            return false;
        }
        for (const int64_t k : { 9 * neurun_f16_qk + 37, 6 * neurun_f16_qk + 7, 3 * neurun_f16_qk + 23, int64_t(5),
                                 int64_t(23), int64_t(63) }) {
            if (!neurun_f16_matches_upstream(k)) {
                GGML_LOG_WARN("neutts: F16 x F32 matmul: rows with a short last chunk differ from "
                              "ggml_vec_dot_f16_f32 on this build; only rows of whole chunks are taken\n");
                return false;
            }
        }
        return true;
    }();
    return enabled;
}

template <bool FIRST>
inline void neurun_f16_gemv_step_at(const ggml_fp16_t * const (&hr)[4], const float * yo, float32x4_t (&s)[4][4]) {
    float32x4_t yv[4];
    for (int j = 0; j < 4; ++j) {
        yv[j] = vld1q_f32(yo + 4 * j);
    }
    for (int row = 0; row < 4; ++row) {
        const uint16_t *  h      = reinterpret_cast<const uint16_t *>(hr[row]);
        const float16x8_t h0     = vreinterpretq_f16_u16(vld1q_u16(h));
        const float16x8_t h1     = vreinterpretq_f16_u16(vld1q_u16(h + 8));
        const float32x4_t x[4]   = { vcvt_f32_f16(vget_low_f16(h0)), vcvt_high_f32_f16(h0), vcvt_f32_f16(vget_low_f16(h1)),
                                     vcvt_high_f32_f16(h1) };
        for (int j = 0; j < 4; ++j) {

            s[row][j] = FIRST ? vmulq_f32(x[j], yv[j]) : vfmaq_f32(s[row][j], x[j], yv[j]);
        }
    }
}

template <bool FIRST>
inline void neurun_f16_gemv_step(const ggml_fp16_t * const (&a)[4], int64_t o, const float * y, float32x4_t (&s)[4][4]) {
    const ggml_fp16_t * const h[4] = { a[0] + o, a[1] + o, a[2] + o, a[3] + o };
    neurun_f16_gemv_step_at<FIRST>(h, y + o, s);
}

NOINLINE void neurun_f16_gemv(int64_t m, int64_t k, const ggml_fp16_t * A, int64_t lda, const float * y, float * out) {
    const int64_t  nq   = k / neurun_f16_qk;
    const int64_t  r    = k - nq * neurun_f16_qk;
    const int64_t  r16  = r & ~int64_t(15);
    const uint64_t mask = r > r16 ? neurun_f16_rem_mask[r - r16] : 0;
    for (int64_t i0 = 0; i0 < m; i0 += 4) {
        const int           rm = static_cast<int>(std::min<int64_t>(4, m - i0));
        const ggml_fp16_t * a[4];
        for (int row = 0; row < 4; ++row) {
            a[row] = A + lda * (i0 + std::min(row, rm - 1));
        }
        float64x2_t lo = vdupq_n_f64(0.0);
        float64x2_t hi = vdupq_n_f64(0.0);
        for (int64_t q = 0; q < nq + (r != 0 ? 1 : 0); ++q) {
            const int64_t e   = q * neurun_f16_qk;
            const int64_t n16 = q < nq ? neurun_f16_qk : r16;
            float32x4_t   s[4][4];
            if (n16 > 0) {
                neurun_f16_gemv_step<true>(a, e, y, s);
                for (int64_t st = 16; st < n16; st += 16) {
                    neurun_f16_gemv_step<false>(a, e + st, y, s);
                }
            } else {
                for (int row = 0; row < 4; ++row) {
                    for (int j = 0; j < 4; ++j) {
                        s[row][j] = vdupq_n_f32(0.0f);
                    }
                }
            }
            float32x4_t u[4];
            for (int row = 0; row < 4; ++row) {
                u[row] = vaddq_f32(vaddq_f32(s[row][0], s[row][2]), vaddq_f32(s[row][1], s[row][3]));
            }
            float32x4_t v = vpaddq_f32(vpaddq_f32(u[0], u[1]), vpaddq_f32(u[2], u[3]));
            if (q == nq) {
                for (int64_t t = e + r16; t < k; ++t) {
                    const float32x4_t xt = { GGML_CPU_FP16_TO_FP32(a[0][t]), GGML_CPU_FP16_TO_FP32(a[1][t]),
                                             GGML_CPU_FP16_TO_FP32(a[2][t]), GGML_CPU_FP16_TO_FP32(a[3][t]) };
                    v = ((mask >> (t - e - r16)) & 1) != 0 ? vfmaq_n_f32(v, xt, y[t]) : vaddq_f32(v, vmulq_n_f32(xt, y[t]));
                }
            }
            lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(v)));
            hi = vaddq_f64(hi, vcvt_high_f64_f32(v));
        }
        const float32x4_t res = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);
        if (rm == 4) {
            vst1q_f32(out + i0, res);
        } else {
            float lanes[4];
            vst1q_f32(lanes, res);
            for (int row = 0; row < rm; ++row) {
                out[i0 + row] = lanes[row];
            }
        }
    }
}

bool neurun_f16_gemv_matches_upstream(int64_t k) {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    if (tr == nullptr || tr->vec_dot == nullptr || tr->vec_dot_type != GGML_TYPE_F32) {
        return false;
    }
    constexpr int64_t        m     = 7;
    std::vector<ggml_fp16_t> A(m * k);
    std::vector<float>       y(k);
    uint32_t                 state = 0x7f4a7c15u;
    auto                     next  = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (auto & a : A) {
        const uint32_t sign = (next() & 1u) << 15;
        const uint32_t expo = next() % 18u;
        a                   = static_cast<ggml_fp16_t>(sign | (expo << 10) | (next() & 0x3ffu));
    }
    for (auto & b : y) {
        const uint32_t bits = ((next() & 1u) << 31) | ((117u + next() % 14u) << 23) | (next() & 0x7fffffu);
        std::memcpy(&b, &bits, sizeof b);
    }
    for (int64_t e = 0; e < k; ++e) {
        A[5 * k + e] = static_cast<ggml_fp16_t>((e % 3) ? 0x8000u : 0u);
    }
    std::vector<float> ref(m, 0.0f);
    std::vector<float> got(m, -1.0f);
    for (int64_t i = 0; i < m; ++i) {
        tr->vec_dot(static_cast<int>(k), &ref[i], 0, A.data() + k * i, 0, y.data(), 0, 1);
    }
    neurun_f16_gemv(m, k, A.data(), k, y.data(), got.data());
    return std::memcmp(ref.data(), got.data(), sizeof(float) * m) == 0;
}

bool neurun_f16_gemv_ok(int64_t k) {
    static const bool whole = [] {
        if (!neurun_f16_enabled()) {
            return false;
        }
        for (const int64_t kk : { neurun_f16_qk, 9 * neurun_f16_qk }) {
            if (!neurun_f16_gemv_matches_upstream(kk)) {
                GGML_LOG_WARN("neutts: F16 x F32 one-column kernel differs from ggml_vec_dot_f16_f32 on this build; "
                              "not used\n");
                return false;
            }
        }
        return true;
    }();
    static const bool part = [] {
        if (!whole || !neurun_f16_tail_enabled()) {
            return false;
        }
        for (const int64_t kk : { 9 * neurun_f16_qk + 37, 6 * neurun_f16_qk + 7, 3 * neurun_f16_qk + 23, int64_t(5),
                                  int64_t(23), int64_t(63) }) {
            if (!neurun_f16_gemv_matches_upstream(kk)) {
                GGML_LOG_WARN("neutts: F16 x F32 one-column kernel: rows with a short last chunk differ from "
                              "ggml_vec_dot_f16_f32 on this build; only rows of whole chunks are taken\n");
                return false;
            }
        }
        return true;
    }();
    return k >= 1 && k <= neurun_f16_max_k && whole && (k % neurun_f16_qk == 0 || part);
}

NOINLINE void neurun_f16_gemv_split(int64_t m, int64_t k, const ggml_fp16_t * A0, int64_t lda0, int64_t k0,
                                    int64_t a0_len, const ggml_fp16_t * A1, int64_t lda1, const float * y, float * out) {
    const int64_t  nq   = k / neurun_f16_qk;
    const int64_t  r    = k - nq * neurun_f16_qk;
    const int64_t  r16  = r & ~int64_t(15);
    const uint64_t mask = r > r16 ? neurun_f16_rem_mask[r - r16] : 0;
    const int64_t  o_x  = k0 & ~int64_t(15);
    const uint16x8_t lanes_lo = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const uint16x8_t lanes_hi = { 8, 9, 10, 11, 12, 13, 14, 15 };
    const uint16x8_t from0    = vdupq_n_u16(static_cast<uint16_t>(k0 - o_x));
    const uint16x8_t sel_lo   = vcltq_u16(lanes_lo, from0);
    const uint16x8_t sel_hi   = vcltq_u16(lanes_hi, from0);
    const bool       vsel     = o_x + 16 <= a0_len;
    alignas(16) ggml_fp16_t joined[4][16];
    for (int64_t i0 = 0; i0 < m; i0 += 4) {
        const int           rm = static_cast<int>(std::min<int64_t>(4, m - i0));
        const ggml_fp16_t * a0[4];
        const ggml_fp16_t * a1[4];
        for (int row = 0; row < 4; ++row) {
            a0[row] = A0 + lda0 * (i0 + std::min(row, rm - 1));
            a1[row] = A1 + lda1 * (i0 + std::min(row, rm - 1));
        }
        auto at = [&](int row, int64_t t) { return t < k0 ? a0[row][t] : a1[row][t]; };
        float64x2_t lo = vdupq_n_f64(0.0);
        float64x2_t hi = vdupq_n_f64(0.0);
        for (int64_t q = 0; q < nq + (r != 0 ? 1 : 0); ++q) {
            const int64_t e   = q * neurun_f16_qk;
            const int64_t n16 = q < nq ? neurun_f16_qk : r16;
            float32x4_t   s[4][4];
            if (n16 > 0) {
                for (int64_t st = 0; st < n16; st += 16) {
                    const int64_t       o = e + st;
                    const ggml_fp16_t * h[4];
                    for (int row = 0; row < 4; ++row) {
                        if (o + 16 <= k0) {
                            h[row] = a0[row] + o;
                        } else if (o >= k0) {
                            h[row] = a1[row] + o;
                        } else if (vsel) {
                            const uint16_t * p0 = reinterpret_cast<const uint16_t *>(a0[row] + o);
                            const uint16_t * p1 = reinterpret_cast<const uint16_t *>(a1[row] + o);
                            uint16_t *       j  = reinterpret_cast<uint16_t *>(joined[row]);
                            vst1q_u16(j, vbslq_u16(sel_lo, vld1q_u16(p0), vld1q_u16(p1)));
                            vst1q_u16(j + 8, vbslq_u16(sel_hi, vld1q_u16(p0 + 8), vld1q_u16(p1 + 8)));
                            h[row] = joined[row];
                        } else {
                            for (int64_t t = 0; t < 16; ++t) {
                                joined[row][t] = at(row, o + t);
                            }
                            h[row] = joined[row];
                        }
                    }
                    if (st == 0) {
                        neurun_f16_gemv_step_at<true>(h, y + o, s);
                    } else {
                        neurun_f16_gemv_step_at<false>(h, y + o, s);
                    }
                }
            } else {
                for (int row = 0; row < 4; ++row) {
                    for (int j = 0; j < 4; ++j) {
                        s[row][j] = vdupq_n_f32(0.0f);
                    }
                }
            }
            float32x4_t u[4];
            for (int row = 0; row < 4; ++row) {
                u[row] = vaddq_f32(vaddq_f32(s[row][0], s[row][2]), vaddq_f32(s[row][1], s[row][3]));
            }
            float32x4_t v = vpaddq_f32(vpaddq_f32(u[0], u[1]), vpaddq_f32(u[2], u[3]));
            if (q == nq) {
                for (int64_t t = e + r16; t < k; ++t) {
                    const float32x4_t xt = { GGML_CPU_FP16_TO_FP32(at(0, t)), GGML_CPU_FP16_TO_FP32(at(1, t)),
                                             GGML_CPU_FP16_TO_FP32(at(2, t)), GGML_CPU_FP16_TO_FP32(at(3, t)) };
                    v = ((mask >> (t - e - r16)) & 1) != 0 ? vfmaq_n_f32(v, xt, y[t]) : vaddq_f32(v, vmulq_n_f32(xt, y[t]));
                }
            }
            lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(v)));
            hi = vaddq_f64(hi, vcvt_high_f64_f32(v));
        }
        const float32x4_t res = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);
        if (rm == 4) {
            vst1q_f32(out + i0, res);
        } else {
            float lanes[4];
            vst1q_f32(lanes, res);
            for (int row = 0; row < rm; ++row) {
                out[i0 + row] = lanes[row];
            }
        }
    }
}

bool neurun_f16_gemv_split_ok(int64_t k) {
    static const bool ok = [] {
        for (const int64_t kk : { 9 * neurun_f16_qk + 37, 3 * neurun_f16_qk, 2 * neurun_f16_qk + 23 }) {
            if (!neurun_f16_gemv_ok(kk)) {
                return false;
            }
            constexpr int64_t        m = 7;
            std::vector<ggml_fp16_t> A(m * kk), B(m * kk);
            std::vector<float>       y(kk);
            uint32_t                 state = 0x2c1b3c6du;
            auto                     next  = [&state] {
                state = state * 1664525u + 1013904223u;
                return state >> 8;
            };
            for (auto & a : A) {
                a = static_cast<ggml_fp16_t>(((next() & 1u) << 15) | ((next() % 18u) << 10) | (next() & 0x3ffu));
            }
            for (auto & b : y) {
                const uint32_t bits = ((next() & 1u) << 31) | ((117u + next() % 14u) << 23) | (next() & 0x7fffffu);
                std::memcpy(&b, &bits, sizeof b);
            }
            std::vector<float> ref(m), got(m);
            neurun_f16_gemv(m, kk, A.data(), kk, y.data(), ref.data());
            for (const int64_t k0 : { int64_t(1), int64_t(7), int64_t(16), int64_t(37), neurun_f16_qk, neurun_f16_qk + 9,
                                      kk - 30, kk - 3, kk }) {
                for (int64_t i = 0; i < m * kk; ++i) {
                    B[i] = (i % kk) < k0 ? static_cast<ggml_fp16_t>(0x7e00u) : A[i];
                }
                for (const int64_t a0_len : { kk, k0 }) {
                    std::fill(got.begin(), got.end(), -1.0f);
                    neurun_f16_gemv_split(m, kk, A.data(), kk, k0, a0_len, B.data(), kk, y.data(), got.data());
                    if (std::memcmp(ref.data(), got.data(), sizeof(float) * m) != 0) {
                        GGML_LOG_WARN("neutts: F16 x F32 one-column kernel on split rows differs from the joined rows' "
                                      "on this build; not used\n");
                        return false;
                    }
                }
            }
        }
        return true;
    }();
    return ok && neurun_f16_gemv_ok(k);
}

constexpr int64_t neurun_f16_g = 8;

template <bool FIRST>
__attribute__((always_inline)) inline void neurun_f16_gemv_g_half(const ggml_fp16_t * a, const float * yo,
                                                                  float32x4_t (&s)[2][2][4]) {
    const uint16_t * p = reinterpret_cast<const uint16_t *>(a);
    for (int jj = 0; jj < 2; ++jj) {
        const float32x4_t yv = vld1q_f32(yo + 4 * jj);
        float16x8_t       h[4];
        for (int l = 0; l < 4; ++l) {
            h[l] = vreinterpretq_f16_u16(vld1q_u16(p + neurun_f16_g * (4 * jj + l)));
        }

#define NEURUN_F16_G(l)                                                                                       \
        {                                                                                                     \
            const float32x4_t xl = vcvt_f32_f16(vget_low_f16(h[l])), xh = vcvt_high_f32_f16(h[l]);            \
            s[jj][0][l] = FIRST ? vmulq_laneq_f32(xl, yv, l) : vfmaq_laneq_f32(s[jj][0][l], xl, yv, l);        \
            s[jj][1][l] = FIRST ? vmulq_laneq_f32(xh, yv, l) : vfmaq_laneq_f32(s[jj][1][l], xh, yv, l);        \
        }
        NEURUN_F16_G(0) NEURUN_F16_G(1) NEURUN_F16_G(2) NEURUN_F16_G(3)
#undef NEURUN_F16_G
        __asm__ volatile("" ::: "memory");
    }
}

NOINLINE void neurun_f16_gemv_g_join(ggml_fp16_t * joined, const ggml_fp16_t * a0, int64_t k0, const ggml_fp16_t * a1,
                                     int64_t o) {
    for (int64_t t = 0; t < 8; ++t) {
        const int64_t e = o + t;
        std::memcpy(joined + neurun_f16_g * t, (e < k0 ? a0 : a1) + neurun_f16_g * e, neurun_f16_g * sizeof(ggml_fp16_t));
    }
}

NOINLINE void neurun_f16_gemv_g(int64_t m, int64_t k, const ggml_fp16_t * A0, int64_t ldg0, int64_t k0,
                                const ggml_fp16_t * A1, int64_t ldg1, const float * y, float * out) {
    constexpr int64_t G    = neurun_f16_g;
    const int64_t     nq   = k / neurun_f16_qk;
    const int64_t     r    = k - nq * neurun_f16_qk;
    const int64_t     r16  = r & ~int64_t(15);
    const uint64_t    mask = r > r16 ? neurun_f16_rem_mask[r - r16] : 0;
    alignas(16) ggml_fp16_t joined[8 * G];
    for (int64_t g = 0; g < m / G; ++g) {
        const ggml_fp16_t * a0 = A0 + ldg0 * g;
        const ggml_fp16_t * a1 = A1 + ldg1 * g;

        auto half_at = [&](int64_t o) {
            if (o + 8 <= k0) {
                return a0 + G * o;
            }
            if (o >= k0) {
                return a1 + G * o;
            }
            neurun_f16_gemv_g_join(joined, a0, k0, a1, o);
            return static_cast<const ggml_fp16_t *>(joined);
        };
        float64x2_t lo[2] = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
        float64x2_t hi[2] = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
        for (int64_t q = 0; q < nq + (r != 0 ? 1 : 0); ++q) {
            const int64_t e   = q * neurun_f16_qk;
            const int64_t n16 = q < nq ? neurun_f16_qk : r16;
            float32x4_t   sa[2][2][4], sb[2][2][4];
            for (int64_t st = 0; st < n16; st += 16) {
                if (st == 0) {
                    neurun_f16_gemv_g_half<true>(half_at(e + st), y + e + st, sa);
                } else {
                    neurun_f16_gemv_g_half<false>(half_at(e + st), y + e + st, sa);
                }
            }
            for (int64_t st = 0; st < n16; st += 16) {
                if (st == 0) {
                    neurun_f16_gemv_g_half<true>(half_at(e + st + 8), y + e + st + 8, sb);
                } else {
                    neurun_f16_gemv_g_half<false>(half_at(e + st + 8), y + e + st + 8, sb);
                }
            }
            if (n16 == 0) {
                for (int jj = 0; jj < 2; ++jj) {
                    for (int h = 0; h < 2; ++h) {
                        for (int l = 0; l < 4; ++l) {
                            sa[jj][h][l] = vdupq_n_f32(0.0f);
                            sb[jj][h][l] = vdupq_n_f32(0.0f);
                        }
                    }
                }
            }
            for (int h = 0; h < 2; ++h) {
                float32x4_t u[4];
                for (int l = 0; l < 4; ++l) {
                    u[l] = vaddq_f32(vaddq_f32(sa[0][h][l], sb[0][h][l]), vaddq_f32(sa[1][h][l], sb[1][h][l]));
                }
                float32x4_t v = vaddq_f32(vaddq_f32(u[0], u[1]), vaddq_f32(u[2], u[3]));
                if (q == nq) {
                    for (int64_t t = e + r16; t < k; ++t) {
                        const uint16_t *  pt = reinterpret_cast<const uint16_t *>((t < k0 ? a0 : a1) + G * t + 4 * h);
                        const float32x4_t xt = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(pt)));
                        v = ((mask >> (t - e - r16)) & 1) != 0 ? vfmaq_n_f32(v, xt, y[t]) : vaddq_f32(v, vmulq_n_f32(xt, y[t]));
                    }
                }
                lo[h] = vaddq_f64(lo[h], vcvt_f64_f32(vget_low_f32(v)));
                hi[h] = vaddq_f64(hi[h], vcvt_high_f64_f32(v));
            }
        }
        for (int h = 0; h < 2; ++h) {
            vst1q_f32(out + G * g + 4 * h, vcvt_high_f32_f64(vcvt_f32_f64(lo[h]), hi[h]));
        }
    }
}

bool neurun_f16_gemv_g_ok(int64_t k) {
    static const bool ok = [] {
        for (const int64_t kk : { 9 * neurun_f16_qk + 37, 3 * neurun_f16_qk, 2 * neurun_f16_qk + 23, int64_t(5) }) {
            if (!neurun_f16_gemv_ok(kk)) {
                return false;
            }
            constexpr int64_t        m = 2 * neurun_f16_g;
            const int64_t            ldg = (kk + 3) * neurun_f16_g;
            std::vector<ggml_fp16_t> A(m * kk), T0(2 * ldg), T1(2 * ldg);
            std::vector<float>       y(kk);
            uint32_t                 state = 0x5be0cd19u;
            auto                     next  = [&state] {
                state = state * 1664525u + 1013904223u;
                return state >> 8;
            };
            for (auto & a : A) {
                a = static_cast<ggml_fp16_t>(((next() & 1u) << 15) | ((next() % 18u) << 10) | (next() & 0x3ffu));
            }
            for (int64_t e = 0; e < kk; ++e) {
                A[5 * kk + e] = static_cast<ggml_fp16_t>((e % 3) ? 0x8000u : 0u);
            }
            for (auto & b : y) {
                const uint32_t bits = ((next() & 1u) << 31) | ((117u + next() % 14u) << 23) | (next() & 0x7fffffu);
                std::memcpy(&b, &bits, sizeof b);
            }
            std::vector<float> ref(m), got(m);
            neurun_f16_gemv(m, kk, A.data(), kk, y.data(), ref.data());
            for (const int64_t k0 : { kk, int64_t(1), int64_t(7), int64_t(16), int64_t(37), neurun_f16_qk,
                                      neurun_f16_qk + 9, kk - 30, kk - 3 }) {
                if (k0 < 1 || k0 > kk) {
                    continue;
                }
                std::fill(T0.begin(), T0.end(), static_cast<ggml_fp16_t>(0x7e00u));
                std::fill(T1.begin(), T1.end(), static_cast<ggml_fp16_t>(0x7e00u));
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t t = 0; t < kk; ++t) {
                        const int64_t at = (i / neurun_f16_g) * ldg + t * neurun_f16_g + i % neurun_f16_g;
                        (t < k0 ? T0 : T1)[at] = A[i * kk + t];
                    }
                }
                std::fill(got.begin(), got.end(), -1.0f);
                neurun_f16_gemv_g(m, kk, T0.data(), ldg, k0, T1.data(), ldg, y.data(), got.data());
                if (std::memcmp(ref.data(), got.data(), sizeof(float) * m) != 0) {
                    GGML_LOG_WARN("neutts: F16 x F32 one-column kernel on rows in groups of 8 differs from "
                                  "ggml_vec_dot_f16_f32's on this build; not used\n");
                    return false;
                }
            }
        }
        return true;
    }();
    return ok && neurun_f16_gemv_ok(k);
}

#if NEURUN_F16_SME

size_t neurun_f16_sme_need(int64_t n, int64_t k);
bool   neurun_f16_sme_enabled();
bool   neurun_f16_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_f16_args & g);
#endif

bool neurun_f16_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                    int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                    int Ctype) {

    if (Atype == GGML_TYPE_F16 && Btype == GGML_TYPE_F32 && Ctype == GGML_TYPE_F32 && n >= 2 && m >= 1 && k >= 1 &&
        k <= neurun_f16_max_k && neurun_f16_enabled() && (k % neurun_f16_qk == 0 || neurun_f16_tail_enabled())) {
        const neurun_f16_args g = { k, (const ggml_fp16_t *) A, lda, (const float *) B, ldb, (float *) C, ldc };
#if NEURUN_F16_SME

        if (n >= 16 && m % 16 == 0 && k % neurun_f16_qk == 0 && params->wdata != nullptr &&
            params->wsize >= neurun_f16_sme_need(n, k) && neurun_f16_sme_enabled()) {
            return neurun_f16_sgemm(params, m, n, g);
        }
#endif
        return neurun_f16_gemm(params, m, n, g);
    }
    return false;
}

}

#endif

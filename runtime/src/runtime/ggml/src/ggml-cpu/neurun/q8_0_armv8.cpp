#if NEURUN_Q8_0_SDOT

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <arm_neon.h>
#include <sys/auxv.h>

namespace {

bool neurun_q8_0_sdot_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        return (getauxval(AT_HWCAP) & neurun_hwcap_asimddp) != 0;
    }();
    return enabled;
}

struct neurun_q8_0_args {
    int64_t            k;
    const block_q8_0 * A;
    int64_t            lda;
    const block_q8_0 * B;
    int64_t            ldb;
    float *            C;
    int64_t            ldc;
};

struct neurun_q8_0_lanes {
    int8x16_t lo;
    int8x16_t hi;
};

inline neurun_q8_0_lanes neurun_q8_0_load(const block_q8_0 * b) {
    const int16x8_t h0 = vreinterpretq_s16_s8(vld1q_s8(b->qs));
    const int16x8_t h1 = vreinterpretq_s16_s8(vld1q_s8(b->qs + 16));
    return { vreinterpretq_s8_s16(vzip1q_s16(h0, h1)), vreinterpretq_s8_s16(vzip2q_s16(h0, h1)) };
}

template <int RM, int RN>
inline NEURUN_DOTPROD void neurun_q8_0_block(const block_q8_0 * const * a, const block_q8_0 * const * b, int64_t l,
                                             float32x4_t (&acc)[RN][RM]) {
    neurun_q8_0_lanes x[RM];
    float             dx[RM];
    for (int i = 0; i < RM; ++i) {
        x[i]  = neurun_q8_0_load(a[i] + l);
        dx[i] = GGML_CPU_FP16_TO_FP32(a[i][l].d);
    }
    for (int j = 0; j < RN; ++j) {
        const neurun_q8_0_lanes y  = neurun_q8_0_load(b[j] + l);
        const float             dy = GGML_CPU_FP16_TO_FP32(b[j][l].d);
        for (int i = 0; i < RM; ++i) {
            const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x[i].lo, y.lo), x[i].hi, y.hi);
            acc[j][i] = vmlaq_n_f32(acc[j][i], vcvtq_f32_s32(p), dx[i]*dy);
        }
    }
}

template <int RM, int RN>
inline NEURUN_DOTPROD void neurun_q8_0_tile(const neurun_q8_0_args & g, int64_t ii, int64_t jj) {
    const block_q8_0 * a[RM];
    const block_q8_0 * b[RN];
    for (int i = 0; i < RM; ++i) {
        a[i] = g.A + g.lda * (ii + i);
    }
    for (int j = 0; j < RN; ++j) {
        b[j] = g.B + g.ldb * (jj + j);
    }

    float32x4_t sumv0[RN][RM];
    float32x4_t sumv1[RN][RM];
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            sumv0[j][i] = vdupq_n_f32(0.0f);
            sumv1[j][i] = vdupq_n_f32(0.0f);
        }
    }

    int64_t ib = 0;
    for (; ib + 1 < g.k; ib += 2) {
        neurun_q8_0_block<RM, RN>(a, b, ib + 0, sumv0);
        neurun_q8_0_block<RM, RN>(a, b, ib + 1, sumv1);
    }

    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            float sumf = 0;
            sumf = vaddvq_f32(sumv0[j][i]) + vaddvq_f32(sumv1[j][i]);
            for (int64_t t = ib; t < g.k; ++t) {
                int sumi = 0;

                for (int q = 0; q < QK8_0; q++) {
                    sumi += a[i][t].qs[q]*b[j][t].qs[q];
                }

                sumf += sumi*(GGML_CPU_FP16_TO_FP32(a[i][t].d)*GGML_CPU_FP16_TO_FP32(b[j][t].d));
            }
            g.C[g.ldc * (jj + j) + ii + i] = sumf;
        }
    }
}

template <int RM>
inline NEURUN_DOTPROD void neurun_q8_0_rows(const neurun_q8_0_args & g, int64_t ii, int64_t j0, int64_t j1) {
    int64_t jj = j0;
    for (; jj + 3 <= j1; jj += 3) {
        neurun_q8_0_tile<RM, 3>(g, ii, jj);
    }
    if (j1 - jj == 2) {
        neurun_q8_0_tile<RM, 2>(g, ii, jj);
    } else if (j1 - jj == 1) {
        neurun_q8_0_tile<RM, 1>(g, ii, jj);
    }
}

NOINLINE NEURUN_DOTPROD void neurun_q8_0_job(const neurun_q8_0_args & g, int64_t i0, int64_t i1, int64_t j0,
                                             int64_t j1) {
    int64_t ii = i0;
    for (; ii + 2 <= i1; ii += 2) {
        neurun_q8_0_rows<2>(g, ii, j0, j1);
    }
    if (ii < i1) {
        neurun_q8_0_rows<1>(g, ii, j0, j1);
    }
}

bool neurun_q8_0_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_q8_0_args & g) {
    constexpr int64_t BM = 16;
    constexpr int64_t BN = 12;
    const int64_t row_jobs = (m + BM - 1) / BM;
    const int64_t jobs     = row_jobs * ((n + BN - 1) / BN);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * BM;
        const int64_t j0 = job / row_jobs * BN;
        neurun_q8_0_job(g, i0, std::min(i0 + BM, m), j0, std::min(j0 + BN, n));
    }

    ggml_barrier(params->threadpool);
    return true;
}

constexpr int64_t neurun_q8_0_panel_max_blocks = 128;

bool neurun_q8_0_panel_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

bool neurun_q8_0_panel_ok(const struct ggml_compute_params * params, int64_t n, const neurun_q8_0_args & g) {
    if (!neurun_q8_0_panel_enabled() || g.k < 1 || g.k > neurun_q8_0_panel_max_blocks || g.ldb < g.k ||
        params->wdata == nullptr) {
        return false;
    }
    const uintptr_t w      = reinterpret_cast<uintptr_t>(params->wdata);
    const uintptr_t b0     = reinterpret_cast<uintptr_t>(g.B);
    const uintptr_t nbytes = static_cast<uintptr_t>((n - 1) * g.ldb + g.k) * sizeof(block_q8_0);
    return b0 >= w && b0 - w <= params->wsize && nbytes <= params->wsize - (b0 - w);
}

inline float neurun_lane(float32x4_t v, int r) {
    switch (r) {
        case 0:
            return vgetq_lane_f32(v, 0);
        case 1:
            return vgetq_lane_f32(v, 1);
        case 2:
            return vgetq_lane_f32(v, 2);
        default:
            return vgetq_lane_f32(v, 3);
    }
}

inline void neurun_q8_0_zip_to(const block_q8_0 * src, int8_t * dst) {
    const int16x8_t h0 = vreinterpretq_s16_s8(vld1q_s8(src->qs));
    const int16x8_t h1 = vreinterpretq_s16_s8(vld1q_s8(src->qs + 16));
    vst1q_s8(dst, vreinterpretq_s8_s16(vzip1q_s16(h0, h1)));
    vst1q_s8(dst + 16, vreinterpretq_s8_s16(vzip2q_s16(h0, h1)));
}

template <int RN>
inline NEURUN_DOTPROD void neurun_q8_0_pass(const int8_t * za, const float * da, const block_q8_0 * const * b,
                                            int64_t l0, int64_t nb2, float (&sum)[RN][4]) {
    float32x4_t acc[RN][4];
    for (int j = 0; j < RN; ++j) {
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = vdupq_n_f32(0.0f);
        }
    }
    for (int64_t l = l0; l < nb2; l += 2) {
        const int8_t * xl = za + 4 * QK8_0 * l;
        int8x16_t      xlo[4];
        int8x16_t      xhi[4];
        for (int r = 0; r < 4; ++r) {
            xlo[r] = vld1q_s8(xl + QK8_0 * r);
            xhi[r] = vld1q_s8(xl + QK8_0 * r + 16);
        }
        const float32x4_t dx = vld1q_f32(da + 4 * l);
        for (int j = 0; j < RN; ++j) {
            const block_q8_0 * y   = b[j] + l;
            const int8x16_t    ylo = vld1q_s8(y->qs);
            const int8x16_t    yhi = vld1q_s8(y->qs + 16);
            const float32x4_t  s   = vmulq_n_f32(dx, GGML_CPU_FP16_TO_FP32(y->d));
            int32x4_t          p[4];
            for (int r = 0; r < 4; ++r) {
                p[r] = vdotq_s32(vdupq_n_s32(0), xlo[r], ylo);
            }
            for (int r = 0; r < 4; ++r) {
                p[r] = vdotq_s32(p[r], xhi[r], yhi);
            }
            for (int r = 0; r < 4; ++r) {
                acc[j][r] = vmlaq_n_f32(acc[j][r], vcvtq_f32_s32(p[r]), neurun_lane(s, r));
            }
        }
    }
    for (int j = 0; j < RN; ++j) {
        for (int r = 0; r < 4; ++r) {
            sum[j][r] = vaddvq_f32(acc[j][r]);
        }
    }
}

template <int RN>
inline NEURUN_DOTPROD void neurun_q8_0_panel_tile(const neurun_q8_0_args & g, const int8_t * za, const float * da,
                                                  int64_t ii, int rm, int64_t jj) {
    const block_q8_0 * b[RN];
    for (int j = 0; j < RN; ++j) {
        b[j] = g.B + g.ldb * (jj + j);
    }
    const int64_t nb2 = g.k & ~int64_t(1);

    float even[RN][4];
    float odd[RN][4];
    neurun_q8_0_pass<RN>(za, da, b, 0, nb2, even);
    neurun_q8_0_pass<RN>(za, da, b, 1, nb2, odd);

    for (int j = 0; j < RN; ++j) {
        for (int r = 0; r < rm; ++r) {
            const block_q8_0 * a    = g.A + g.lda * (ii + r);
            float              sumf = 0;
            sumf                    = even[j][r] + odd[j][r];
            for (int64_t t = nb2; t < g.k; ++t) {
                int sumi = 0;

                for (int q = 0; q < QK8_0; q++) {
                    sumi += a[t].qs[q]*b[j][t].qs[q];
                }

                sumf += sumi*(GGML_CPU_FP16_TO_FP32(a[t].d)*GGML_CPU_FP16_TO_FP32(b[j][t].d));
            }
            g.C[g.ldc * (jj + j) + ii + r] = sumf;
        }
    }
}

NOINLINE NEURUN_DOTPROD void neurun_q8_0_panel_job(const neurun_q8_0_args & g, int64_t i0, int64_t i1, int64_t j0,
                                                   int64_t j1) {
    alignas(16) int8_t za[neurun_q8_0_panel_max_blocks * 4 * QK8_0];
    alignas(16) float  da[neurun_q8_0_panel_max_blocks * 4];
    const int64_t      nb2 = g.k & ~int64_t(1);

    for (int64_t ii = i0; ii < i1; ii += 4) {
        const int rm = static_cast<int>(std::min<int64_t>(4, i1 - ii));
        for (int r = 0; r < 4; ++r) {
            int8_t * zr = za + QK8_0 * r;
            if (r < rm) {
                const block_q8_0 * a = g.A + g.lda * (ii + r);
                for (int64_t l = 0; l < nb2; ++l) {
                    neurun_q8_0_zip_to(a + l, zr + 4 * QK8_0 * l);
                    da[4 * l + r] = GGML_CPU_FP16_TO_FP32(a[l].d);
                }
            } else {
                for (int64_t l = 0; l < nb2; ++l) {
                    vst1q_s8(zr + 4 * QK8_0 * l, vdupq_n_s8(0));
                    vst1q_s8(zr + 4 * QK8_0 * l + 16, vdupq_n_s8(0));
                    da[4 * l + r] = 0.0f;
                }
            }
        }

        int64_t jj = j0;
        for (; jj + 3 <= j1; jj += 3) {
            neurun_q8_0_panel_tile<3>(g, za, da, ii, rm, jj);
        }
        if (j1 - jj == 2) {
            neurun_q8_0_panel_tile<2>(g, za, da, ii, rm, jj);
        } else if (j1 - jj == 1) {
            neurun_q8_0_panel_tile<1>(g, za, da, ii, rm, jj);
        }
    }
}

bool neurun_q8_0_panel_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n,
                            const neurun_q8_0_args & g) {
    constexpr int64_t BM = 16;
    constexpr int64_t BN = 24;
    const int64_t row_jobs = (m + BM - 1) / BM;
    const int64_t jobs     = row_jobs * ((n + BN - 1) / BN);
    const int64_t nb2      = g.k & ~int64_t(1);

    block_q8_0 *  act = const_cast<block_q8_0 *>(g.B);
    const int64_t c0  = n * params->ith / params->nth;
    const int64_t c1  = n * (params->ith + 1) / params->nth;
    for (int64_t c = c0; c < c1; ++c) {
        block_q8_0 * col = act + g.ldb * c;
        for (int64_t l = 0; l < nb2; ++l) {
            neurun_q8_0_zip_to(col + l, col[l].qs);
        }
    }

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * BM;
        const int64_t j0 = job / row_jobs * BN;
        neurun_q8_0_panel_job(g, i0, std::min(i0 + BM, m), j0, std::min(j0 + BN, n));
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_q8_0_sdot_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                          int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                          int Ctype) {

    if (Atype == GGML_TYPE_Q8_0 && Btype == GGML_TYPE_Q8_0 && Ctype == GGML_TYPE_F32 && n >= 2 &&
        neurun_q8_0_sdot_enabled()) {
        const neurun_q8_0_args g = { k, (const block_q8_0 *) A, lda, (const block_q8_0 *) B, ldb, (float *) C, ldc };
        if (neurun_q8_0_panel_ok(params, n, g)) {
            return neurun_q8_0_panel_gemm(params, m, n, g);
        }
        return neurun_q8_0_gemm(params, m, n, g);
    }
    return false;
}

}

#endif

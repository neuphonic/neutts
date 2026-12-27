#if NEURUN_Q4_K

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if NEURUN_Q8_0_SDOT
#include <sys/auxv.h>
#endif

#include "../quants.h"
#include "arm.h"

namespace {

struct neurun_q4_K_args {
    int64_t            k;
    const block_q4_K * A;
    int64_t            lda;
    const block_q8_K * B;
    int64_t            ldb;
    float *            C;
    int64_t            ldc;
};

enum class neurun_q4_K_test { tile, ilv, r4 };
bool neurun_q4_K_selftest(neurun_q4_K_test kind);

bool neurun_q4_K_sdot_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
#if NEURUN_Q8_0_SDOT
        return (getauxval(AT_HWCAP) & neurun_hwcap_asimddp) != 0;
#else

        if (!neurun_q4_K_selftest(neurun_q4_K_test::tile)) {
            GGML_LOG_WARN("%s: Q4_K tile differs from ggml_vec_dot_q4_K_q8_K, using upstream's\n", __func__);
            return false;
        }
        GGML_LOG_DEBUG("neutts q4_K: SDOT tiles instead of ggml_vec_dot_q4_K_q8_K\n");
        return true;
#endif
    }();
    return enabled;
}

inline int32x4_t neurun_hsum4(int32x4_t v0, int32x4_t v1, int32x4_t v2, int32x4_t v3) {
    return vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
}

#define NEURUN_MEMORY_BARRIER() __asm__ __volatile__("" ::: "memory")

template <int RM, int RN>
inline NEURUN_DOTPROD void neurun_q4_K_tile(const neurun_q4_K_args & g, int64_t ii, int64_t jj) {
    static_assert(RN >= 1 && RN <= 4, "one float lane per column");
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const block_q4_K * a[RM];
    for (int i = 0; i < RM; ++i) {
        a[i] = g.A + g.lda * (ii + i);
    }

    const block_q8_K * b[4];
    for (int j = 0; j < 4; ++j) {
        b[j] = g.B + g.ldb * (jj + std::min(j, RN - 1));
    }

    float32x4_t sumf[RM];
    for (int i = 0; i < RM; ++i) {
        sumf[i] = vdupq_n_f32(0.0f);
    }

    for (int64_t l = 0; l < g.k; ++l) {

        alignas(16) int32_t sp[RM][8];
        for (int i = 0; i < RM; ++i) {
            uint32_t utmp[4];
            memcpy(utmp, a[i][l].scales, 12);
            const uint32_t  scales_4_7 = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            const uint32_t  scales_0_3 = utmp[0] & kmask1;
            const int16x8_t sc         = vreinterpretq_s16_u16(
                vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) scales_0_3 | ((uint64_t) scales_4_7 << 32)))));

            const int16x8_t odd = vreinterpretq_s16_u32(
                vandq_u32(vreinterpretq_u32_s16(vextq_s16(sc, vdupq_n_s16(0), 1)), vdupq_n_u32(0xffff)));
            const int16x8_t pr = vsubq_s16(sc, odd);
            vst1q_s32(sp[i] + 0, vmovl_s16(vget_low_s16(pr)));
            vst1q_s32(sp[i] + 4, vmovl_high_s16(pr));
        }

        int32x4_t acc[RM];
        for (int i = 0; i < RM; ++i) {
            acc[i] = vdupq_n_s32(0);
        }

#pragma clang loop unroll(disable)
        for (int q = 0; q < QK_K / 64; ++q) {
            int32x4_t run[4][RM];
            int32x2_t dq[RM];
            for (int i = 0; i < RM; ++i) {
                for (int j = 0; j < 4; ++j) {
                    run[j][i] = vdupq_n_s32(0);
                }
                dq[i] = vld1_s32(sp[i] + 2 * q);
            }

            {
                const uint8x16_t m4b = vdupq_n_u8(0xf);
                int8x16_t        x0[RM];
                int8x16_t        x1[RM];
                for (int i = 0; i < RM; ++i) {
                    const uint8x16x2_t raw = vld1q_u8_x2(a[i][l].qs + 32 * q);
                    x0[i]                  = vreinterpretq_s8_u8(vandq_u8(raw.val[0], m4b));
                    x1[i]                  = vreinterpretq_s8_u8(vandq_u8(raw.val[1], m4b));
                }
                for (int j = 0; j < RN; ++j) {
                    const int8x16x2_t y = vld1q_s8_x2(b[j][l].qs + 64 * q);
                    for (int i = 0; i < RM; ++i) {
                        run[j][i] = vdotq_s32(vdotq_s32(run[j][i], x0[i], y.val[0]), x1[i], y.val[1]);
                    }
                }
                for (int i = 0; i < RM; ++i) {
                    acc[i] = vmlaq_lane_s32(acc[i], neurun_hsum4(run[0][i], run[1][i], run[2][i], run[3][i]), dq[i],
                                            0);
                }
            }

            NEURUN_MEMORY_BARRIER();

            {
                int8x16_t x0[RM];
                int8x16_t x1[RM];
                for (int i = 0; i < RM; ++i) {
                    const uint8x16x2_t raw = vld1q_u8_x2(a[i][l].qs + 32 * q);
                    x0[i]                  = vreinterpretq_s8_u8(vshrq_n_u8(raw.val[0], 4));
                    x1[i]                  = vreinterpretq_s8_u8(vshrq_n_u8(raw.val[1], 4));
                }
                for (int j = 0; j < RN; ++j) {
                    const int8x16x2_t y = vld1q_s8_x2(b[j][l].qs + 64 * q + 32);
                    for (int i = 0; i < RM; ++i) {
                        run[j][i] = vdotq_s32(vdotq_s32(run[j][i], x0[i], y.val[0]), x1[i], y.val[1]);
                    }
                }
                for (int i = 0; i < RM; ++i) {
                    acc[i] = vmlaq_lane_s32(acc[i], neurun_hsum4(run[0][i], run[1][i], run[2][i], run[3][i]), dq[i],
                                            1);
                }
            }
        }

        int16x8_t mins[RM];
        float     xd[RM];
        float     xdmin[RM];
        for (int i = 0; i < RM; ++i) {
            const block_q4_K * x = a[i] + l;
            uint32_t           utmp[4];
            memcpy(utmp, x->scales, 12);
            const uint32_t mins_0_3 = utmp[1] & kmask1;
            const uint32_t mins_4_7 = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            mins[i]                 = vreinterpretq_s16_u16(
                vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) mins_0_3 | ((uint64_t) mins_4_7 << 32)))));
            xd[i]    = GGML_CPU_FP16_TO_FP32(x->d);
            xdmin[i] = GGML_CPU_FP16_TO_FP32(x->dmin);
        }

        int32x4_t bias[4][RM];
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < RM; ++i) {
                bias[j][i] = vdupq_n_s32(0);
            }
        }
        for (int j = 0; j < RN; ++j) {
            const block_q8_K * y      = b[j] + l;
            const int16x8_t    q8sums = vpaddq_s16(vld1q_s16(y->bsums), vld1q_s16(y->bsums + 8));
            for (int i = 0; i < RM; ++i) {
                bias[j][i] = vmlal_high_s16(vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins[i])), q8sums, mins[i]);
            }
        }

        float32x4_t yd = vdupq_n_f32(0.0f);
        yd             = vld1q_lane_f32(&b[0][l].d, yd, 0);
        yd             = vld1q_lane_f32(&b[1][l].d, yd, 1);
        yd             = vld1q_lane_f32(&b[2][l].d, yd, 2);
        yd             = vld1q_lane_f32(&b[3][l].d, yd, 3);

        for (int i = 0; i < RM; ++i) {
            const int32x4_t   bsum = neurun_hsum4(bias[0][i], bias[1][i], bias[2][i], bias[3][i]);
            const float32x4_t d    = vmulq_n_f32(yd, xd[i]);
            const float32x4_t dmin = vmulq_n_f32(yd, xdmin[i]);
            sumf[i] -= dmin * vcvtq_f32_s32(bsum);
            sumf[i] += d * vcvtq_f32_s32(acc[i]);
        }
    }

    for (int i = 0; i < RM; ++i) {
        alignas(16) float out[4];
        vst1q_f32(out, sumf[i]);
        for (int j = 0; j < RN; ++j) {
            g.C[g.ldc * (jj + j) + ii + i] = out[j];
        }
    }
}

template <int RN>
inline NEURUN_DOTPROD void neurun_q4_K_rows(const neurun_q4_K_args & g, int64_t i0, int64_t i1, int64_t jj) {
    int64_t ii = i0;
    for (; ii + 2 <= i1; ii += 2) {
        neurun_q4_K_tile<2, RN>(g, ii, jj);
    }
    if (ii < i1) {
        neurun_q4_K_tile<1, RN>(g, ii, jj);
    }
}

NOINLINE NEURUN_DOTPROD void neurun_q4_K_job(const neurun_q4_K_args & g, int64_t i0, int64_t i1, int64_t j0,
                                             int64_t j1) {
    int64_t jj = j0;
    for (; jj + 4 <= j1; jj += 4) {
        neurun_q4_K_rows<4>(g, i0, i1, jj);
    }
    if (j1 - jj == 3) {
        neurun_q4_K_rows<3>(g, i0, i1, jj);
    } else if (j1 - jj == 2) {
        neurun_q4_K_rows<2>(g, i0, i1, jj);
    } else if (j1 - jj == 1) {
        neurun_q4_K_rows<1>(g, i0, i1, jj);
    }
}

bool neurun_q4_K_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_q4_K_args & g) {
    constexpr int64_t BM = 16;
    constexpr int64_t BN = 16;
    const int64_t row_jobs = (m + BM - 1) / BM;
    const int64_t jobs     = row_jobs * ((n + BN - 1) / BN);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * BM;
        const int64_t j0 = job / row_jobs * BN;
        neurun_q4_K_job(g, i0, std::min(i0 + BM, m), j0, std::min(j0 + BN, n));
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_q4_K_itile_selftest();

bool neurun_q4_K_ilv_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_q4_K_itile_selftest()) {
            GGML_LOG_WARN("%s: interleaved Q4_K kernel differs from ggml_vec_dot_q4_K_q8_K, using the 2x4 tile\n",
                          __func__);
            return false;
        }
        return true;
    }();
    return enabled;
}

inline void neurun_q8_K_interleave(block_q8_K * const (&c)[4]) {
    for (int q = 0; q < QK_K / 64; ++q) {
        int32x4_t x[4][4];
        for (int col = 0; col < 4; ++col) {
            const int8x16x4_t v = vld1q_s8_x4(c[col]->qs + 64 * q);
            for (int t = 0; t < 4; ++t) {
                x[col][t] = vreinterpretq_s32_s8(v.val[t]);
            }
        }
        for (int t = 0; t < 4; ++t) {

            const int64x2_t lo01 = vreinterpretq_s64_s32(vtrn1q_s32(x[0][t], x[1][t]));
            const int64x2_t hi01 = vreinterpretq_s64_s32(vtrn2q_s32(x[0][t], x[1][t]));
            const int64x2_t lo23 = vreinterpretq_s64_s32(vtrn1q_s32(x[2][t], x[3][t]));
            const int64x2_t hi23 = vreinterpretq_s64_s32(vtrn2q_s32(x[2][t], x[3][t]));
            int8x16x4_t     out;
            out.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(lo01, lo23));
            out.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(hi01, hi23));
            out.val[2] = vreinterpretq_s8_s64(vtrn2q_s64(lo01, lo23));
            out.val[3] = vreinterpretq_s8_s64(vtrn2q_s64(hi01, hi23));
            vst1q_s8_x4(c[t]->qs + 64 * q, out);
        }
    }

    int16x8_t s[4];
    float     d[4];
    for (int col = 0; col < 4; ++col) {
        s[col] = vpaddq_s16(vld1q_s16(c[col]->bsums), vld1q_s16(c[col]->bsums + 8));
        d[col] = c[col]->d;
    }
    const int32x4_t lo01 = vreinterpretq_s32_s16(vzip1q_s16(s[0], s[1]));
    const int32x4_t lo23 = vreinterpretq_s32_s16(vzip1q_s16(s[2], s[3]));
    const int32x4_t hi01 = vreinterpretq_s32_s16(vzip2q_s16(s[0], s[1]));
    const int32x4_t hi23 = vreinterpretq_s32_s16(vzip2q_s16(s[2], s[3]));
    vst1q_s16(c[0]->bsums + 0, vreinterpretq_s16_s32(vzip1q_s32(lo01, lo23)));
    vst1q_s16(c[0]->bsums + 8, vreinterpretq_s16_s32(vzip2q_s32(lo01, lo23)));
    vst1q_s16(c[1]->bsums + 0, vreinterpretq_s16_s32(vzip1q_s32(hi01, hi23)));
    vst1q_s16(c[1]->bsums + 8, vreinterpretq_s16_s32(vzip2q_s32(hi01, hi23)));
    vst1q_s16(c[2]->bsums, vreinterpretq_s16_f32(vld1q_f32(d)));
}

void neurun_q8_K_interleave_cols(const neurun_q4_K_args & g, int64_t n4, int ith, int nth) {
    const int64_t groups = n4 / 4;
    for (int64_t gi = groups * ith / nth; gi < groups * (ith + 1) / nth; ++gi) {
        block_q8_K * col = const_cast<block_q8_K *>(g.B) + g.ldb * 4 * gi;
        for (int64_t l = 0; l < g.k; ++l) {
            block_q8_K * const c[4] = { col + l, col + g.ldb + l, col + 2 * g.ldb + l, col + 3 * g.ldb + l };
            neurun_q8_K_interleave(c);
        }
    }
}

template <int RM, int G>
inline NEURUN_DOTPROD void neurun_q4_K_isdot(int32x4_t (&run)[RM][G], const int8x16_t (&w)[RM],
                                             const int8x16x4_t (&v)[G]) {
    for (int gi = 0; gi < G; ++gi) {
        for (int i = 0; i < RM; ++i) {
            run[i][gi] = vdotq_laneq_s32(run[i][gi], v[gi].val[0], w[i], 0);
        }
    }
    for (int gi = 0; gi < G; ++gi) {
        for (int i = 0; i < RM; ++i) {
            run[i][gi] = vdotq_laneq_s32(run[i][gi], v[gi].val[1], w[i], 1);
        }
    }
    for (int gi = 0; gi < G; ++gi) {
        for (int i = 0; i < RM; ++i) {
            run[i][gi] = vdotq_laneq_s32(run[i][gi], v[gi].val[2], w[i], 2);
        }
    }
    for (int gi = 0; gi < G; ++gi) {
        for (int i = 0; i < RM; ++i) {
            run[i][gi] = vdotq_laneq_s32(run[i][gi], v[gi].val[3], w[i], 3);
        }
    }
}

template <int RM, int G>
inline NEURUN_DOTPROD void neurun_q4_K_itile(const neurun_q4_K_args & g, int64_t ii, int64_t jj) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const block_q4_K * a[RM];
    for (int i = 0; i < RM; ++i) {
        a[i] = g.A + g.lda * (ii + i);
    }
    const block_q8_K * b[G][4];
    for (int gi = 0; gi < G; ++gi) {
        for (int t = 0; t < 4; ++t) {
            b[gi][t] = g.B + g.ldb * (jj + 4 * gi + t);
        }
    }

    float32x4_t sumf[RM][G];
    for (int i = 0; i < RM; ++i) {
        for (int gi = 0; gi < G; ++gi) {
            sumf[i][gi] = vdupq_n_f32(0.0f);
        }
    }

    for (int64_t l = 0; l < g.k; ++l) {

        alignas(16) int32_t sp[RM][8];
        for (int i = 0; i < RM; ++i) {
            uint32_t utmp[4];
            memcpy(utmp, a[i][l].scales, 12);
            const uint32_t  scales_4_7 = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            const uint32_t  scales_0_3 = utmp[0] & kmask1;
            const int16x8_t sc         = vreinterpretq_s16_u16(
                vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) scales_0_3 | ((uint64_t) scales_4_7 << 32)))));
            const int16x8_t odd = vreinterpretq_s16_u32(
                vandq_u32(vreinterpretq_u32_s16(vextq_s16(sc, vdupq_n_s16(0), 1)), vdupq_n_u32(0xffff)));
            const int16x8_t pr = vsubq_s16(sc, odd);
            vst1q_s32(sp[i] + 0, vmovl_s16(vget_low_s16(pr)));
            vst1q_s32(sp[i] + 4, vmovl_high_s16(pr));
        }

        int32x4_t acc[RM][G];
        for (int i = 0; i < RM; ++i) {
            for (int gi = 0; gi < G; ++gi) {
                acc[i][gi] = vdupq_n_s32(0);
            }
        }

#pragma clang loop unroll(disable)
        for (int q = 0; q < QK_K / 64; ++q) {
            int32x4_t run[RM][G];
            int32x2_t dq[RM];
            for (int i = 0; i < RM; ++i) {
                for (int gi = 0; gi < G; ++gi) {
                    run[i][gi] = vdupq_n_s32(0);
                }
                dq[i] = vld1_s32(sp[i] + 2 * q);
            }

            {
                const uint8x16_t m4b = vdupq_n_u8(0xf);
                int8x16_t        w0[RM];
                int8x16_t        w1[RM];
                for (int i = 0; i < RM; ++i) {
                    const uint8x16x2_t raw = vld1q_u8_x2(a[i][l].qs + 32 * q);
                    w0[i]                  = vreinterpretq_s8_u8(vandq_u8(raw.val[0], m4b));
                    w1[i]                  = vreinterpretq_s8_u8(vandq_u8(raw.val[1], m4b));
                }
                int8x16x4_t v[G];
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = vld1q_s8_x4(b[gi][0][l].qs + 64 * q);
                }
                neurun_q4_K_isdot<RM, G>(run, w0, v);
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = vld1q_s8_x4(b[gi][1][l].qs + 64 * q);
                }
                neurun_q4_K_isdot<RM, G>(run, w1, v);
                for (int i = 0; i < RM; ++i) {
                    for (int gi = 0; gi < G; ++gi) {
                        acc[i][gi] = vmlaq_lane_s32(acc[i][gi], run[i][gi], dq[i], 0);
                    }
                }
            }

            NEURUN_MEMORY_BARRIER();

            {
                int8x16_t w0[RM];
                int8x16_t w1[RM];
                for (int i = 0; i < RM; ++i) {
                    const uint8x16x2_t raw = vld1q_u8_x2(a[i][l].qs + 32 * q);
                    w0[i]                  = vreinterpretq_s8_u8(vshrq_n_u8(raw.val[0], 4));
                    w1[i]                  = vreinterpretq_s8_u8(vshrq_n_u8(raw.val[1], 4));
                }
                int8x16x4_t v[G];
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = vld1q_s8_x4(b[gi][2][l].qs + 64 * q);
                }
                neurun_q4_K_isdot<RM, G>(run, w0, v);
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = vld1q_s8_x4(b[gi][3][l].qs + 64 * q);
                }
                neurun_q4_K_isdot<RM, G>(run, w1, v);
                for (int i = 0; i < RM; ++i) {
                    for (int gi = 0; gi < G; ++gi) {
                        acc[i][gi] = vmlaq_lane_s32(acc[i][gi], run[i][gi], dq[i], 1);
                    }
                }
            }
        }

        int16x8_t mins[RM];
        float     xd[RM];
        float     xdmin[RM];
        for (int i = 0; i < RM; ++i) {
            const block_q4_K * x = a[i] + l;
            uint32_t           utmp[4];
            memcpy(utmp, x->scales, 12);
            const uint32_t mins_0_3 = utmp[1] & kmask1;
            const uint32_t mins_4_7 = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            mins[i]                 = vreinterpretq_s16_u16(
                vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) mins_0_3 | ((uint64_t) mins_4_7 << 32)))));
            xd[i]    = GGML_CPU_FP16_TO_FP32(x->d);
            xdmin[i] = GGML_CPU_FP16_TO_FP32(x->dmin);
        }

        for (int gi = 0; gi < G; ++gi) {
            const int16x8_t   s01 = vld1q_s16(b[gi][0][l].bsums + 0);
            const int16x8_t   s23 = vld1q_s16(b[gi][0][l].bsums + 8);
            const int16x8_t   s45 = vld1q_s16(b[gi][1][l].bsums + 0);
            const int16x8_t   s67 = vld1q_s16(b[gi][1][l].bsums + 8);
            const float32x4_t yd  = vreinterpretq_f32_s16(vld1q_s16(b[gi][2][l].bsums));
            for (int i = 0; i < RM; ++i) {

                int32x4_t bias = vmull_laneq_s16(vget_low_s16(s01), mins[i], 0);
                bias           = vmlal_high_laneq_s16(bias, s01, mins[i], 1);
                bias           = vmlal_laneq_s16(bias, vget_low_s16(s23), mins[i], 2);
                bias           = vmlal_high_laneq_s16(bias, s23, mins[i], 3);
                bias           = vmlal_laneq_s16(bias, vget_low_s16(s45), mins[i], 4);
                bias           = vmlal_high_laneq_s16(bias, s45, mins[i], 5);
                bias           = vmlal_laneq_s16(bias, vget_low_s16(s67), mins[i], 6);
                bias           = vmlal_high_laneq_s16(bias, s67, mins[i], 7);

                const float32x4_t d    = vmulq_n_f32(yd, xd[i]);
                const float32x4_t dmin = vmulq_n_f32(yd, xdmin[i]);
                sumf[i][gi]            = vfmsq_f32(sumf[i][gi], dmin, vcvtq_f32_s32(bias));
                sumf[i][gi]            = vfmaq_f32(sumf[i][gi], d, vcvtq_f32_s32(acc[i][gi]));
            }
        }
    }

    for (int i = 0; i < RM; ++i) {
        for (int gi = 0; gi < G; ++gi) {
            alignas(16) float out[4];
            vst1q_f32(out, sumf[i][gi]);
            for (int c = 0; c < 4; ++c) {
                g.C[g.ldc * (jj + 4 * gi + c) + ii + i] = out[c];
            }
        }
    }
}

bool neurun_q4_K_r4_enabled();

template <int RM, int G, int U>
inline NEURUN_DOTPROD void neurun_q4_K_r4_step(int32x4_t (&run)[RM][G], const int8x16_t (&w)[RM],
                                               const int8_t * const (&v)[G]) {
    for (int gi = 0; gi < G; ++gi) {
        const int8x16_t V = vld1q_s8(v[gi] + 16 * U);
        for (int i = 0; i < RM; ++i) {
            run[i][gi] = vdotq_laneq_s32(run[i][gi], V, w[i], U);
        }
    }
}

template <int RM, int G>
inline NEURUN_DOTPROD void neurun_q4_K_r4_t(int32x4_t (&run)[RM][G], const int8x16_t (&w)[RM],
                                            const int8_t * const (&v)[G]) {
    neurun_q4_K_r4_step<RM, G, 0>(run, w, v);
    neurun_q4_K_r4_step<RM, G, 1>(run, w, v);
    neurun_q4_K_r4_step<RM, G, 2>(run, w, v);
    neurun_q4_K_r4_step<RM, G, 3>(run, w, v);
}

template <int G>
inline NEURUN_DOTPROD void neurun_q4_K_r4tile(const neurun_q4_K_args & g, int64_t ii, int64_t jj) {
    constexpr int         RM     = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const block_q4_K * a[RM];
    for (int i = 0; i < RM; ++i) {
        a[i] = g.A + g.lda * (ii + i);
    }
    const block_q8_K * b[G][4];
    for (int gi = 0; gi < G; ++gi) {
        for (int t = 0; t < 4; ++t) {
            b[gi][t] = g.B + g.ldb * (jj + 4 * gi + t);
        }
    }

    alignas(16) float sumf[RM][G][4];
    for (int i = 0; i < RM; ++i) {
        for (int gi = 0; gi < G; ++gi) {
            vst1q_f32(sumf[i][gi], vdupq_n_f32(0.0f));
        }
    }

    for (int64_t l = 0; l < g.k; ++l) {

        alignas(16) int32_t sp[QK_K / 64][RM][2];
        for (int i = 0; i < RM; ++i) {
            uint32_t utmp[4];
            memcpy(utmp, a[i][l].scales, 12);
            const uint32_t  scales_4_7 = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            const uint32_t  scales_0_3 = utmp[0] & kmask1;
            const int16x8_t sc         = vreinterpretq_s16_u16(
                vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) scales_0_3 | ((uint64_t) scales_4_7 << 32)))));
            const int16x8_t pr = vsubq_s16(sc, vextq_s16(sc, vdupq_n_s16(0), 1));
            const int32x4_t lo = vmovl_s16(vget_low_s16(pr));
            const int32x4_t hi = vmovl_high_s16(pr);
            vst1_s32(sp[0][i], vget_low_s32(lo));
            vst1_s32(sp[1][i], vget_high_s32(lo));
            vst1_s32(sp[2][i], vget_low_s32(hi));
            vst1_s32(sp[3][i], vget_high_s32(hi));
        }

        int32x4_t acc[RM][G];
        int32x4_t run[RM][G];
        for (int i = 0; i < RM; ++i) {
            for (int gi = 0; gi < G; ++gi) {
                acc[i][gi] = vdupq_n_s32(0);
                run[i][gi] = vdupq_n_s32(0);
            }
        }

#pragma clang loop unroll(disable)
        for (int q = 0; q < QK_K / 64; ++q) {

            const int32x4_t dq01 = vld1q_s32(sp[q][0]);
            const int32x4_t dq23 = vld1q_s32(sp[q][2]);

            {
                const uint8x16_t m4b = vdupq_n_u8(0xf);
                int8x16_t        w[RM];
                const int8_t *   v[G];
                for (int i = 0; i < RM; ++i) {
                    w[i] = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(a[i][l].qs + 32 * q), m4b));
                }
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = b[gi][0][l].qs + 64 * q;
                }
                neurun_q4_K_r4_t<RM, G>(run, w, v);
                for (int i = 0; i < RM; ++i) {
                    w[i] = vreinterpretq_s8_u8(vandq_u8(vld1q_u8(a[i][l].qs + 32 * q + 16), m4b));
                }
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = b[gi][1][l].qs + 64 * q;
                }
                neurun_q4_K_r4_t<RM, G>(run, w, v);
                for (int gi = 0; gi < G; ++gi) {
                    acc[0][gi] = vmlaq_laneq_s32(acc[0][gi], run[0][gi], dq01, 0);
                    acc[1][gi] = vmlaq_laneq_s32(acc[1][gi], run[1][gi], dq01, 2);
                    acc[2][gi] = vmlaq_laneq_s32(acc[2][gi], run[2][gi], dq23, 0);
                    acc[3][gi] = vmlaq_laneq_s32(acc[3][gi], run[3][gi], dq23, 2);
                }
            }

            NEURUN_MEMORY_BARRIER();

            {
                int8x16_t      w[RM];
                const int8_t * v[G];
                for (int i = 0; i < RM; ++i) {
                    w[i] = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(a[i][l].qs + 32 * q), 4));
                }
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = b[gi][2][l].qs + 64 * q;
                }
                neurun_q4_K_r4_t<RM, G>(run, w, v);
                for (int i = 0; i < RM; ++i) {
                    w[i] = vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(a[i][l].qs + 32 * q + 16), 4));
                }
                for (int gi = 0; gi < G; ++gi) {
                    v[gi] = b[gi][3][l].qs + 64 * q;
                }
                neurun_q4_K_r4_t<RM, G>(run, w, v);
                for (int gi = 0; gi < G; ++gi) {
                    acc[0][gi] = vmlaq_laneq_s32(acc[0][gi], run[0][gi], dq01, 1);
                    acc[1][gi] = vmlaq_laneq_s32(acc[1][gi], run[1][gi], dq01, 3);
                    acc[2][gi] = vmlaq_laneq_s32(acc[2][gi], run[2][gi], dq23, 1);
                    acc[3][gi] = vmlaq_laneq_s32(acc[3][gi], run[3][gi], dq23, 3);
                }
            }
        }

        int16x8_t mins[RM];
        float     xd[RM];
        float     xdmin[RM];
        for (int i = 0; i < RM; ++i) {
            const block_q4_K * x = a[i] + l;
            uint32_t           utmp[4];
            memcpy(utmp, x->scales, 12);
            const uint32_t mins_0_3 = utmp[1] & kmask1;
            const uint32_t mins_4_7 = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            mins[i]                 = vreinterpretq_s16_u16(
                vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) mins_0_3 | ((uint64_t) mins_4_7 << 32)))));
            xd[i]    = GGML_CPU_FP16_TO_FP32(x->d);
            xdmin[i] = GGML_CPU_FP16_TO_FP32(x->dmin);
        }

        for (int gi = 0; gi < G; ++gi) {
            const int16x8_t   s01 = vld1q_s16(b[gi][0][l].bsums + 0);
            const int16x8_t   s23 = vld1q_s16(b[gi][0][l].bsums + 8);
            const int16x8_t   s45 = vld1q_s16(b[gi][1][l].bsums + 0);
            const int16x8_t   s67 = vld1q_s16(b[gi][1][l].bsums + 8);
            const float32x4_t yd  = vreinterpretq_f32_s16(vld1q_s16(b[gi][2][l].bsums));
            for (int i = 0; i < RM; ++i) {

                int32x4_t bias = vmull_laneq_s16(vget_low_s16(s01), mins[i], 0);
                bias           = vmlal_high_laneq_s16(bias, s01, mins[i], 1);
                bias           = vmlal_laneq_s16(bias, vget_low_s16(s23), mins[i], 2);
                bias           = vmlal_high_laneq_s16(bias, s23, mins[i], 3);
                bias           = vmlal_laneq_s16(bias, vget_low_s16(s45), mins[i], 4);
                bias           = vmlal_high_laneq_s16(bias, s45, mins[i], 5);
                bias           = vmlal_laneq_s16(bias, vget_low_s16(s67), mins[i], 6);
                bias           = vmlal_high_laneq_s16(bias, s67, mins[i], 7);

                const float32x4_t d    = vmulq_n_f32(yd, xd[i]);
                const float32x4_t dmin = vmulq_n_f32(yd, xdmin[i]);
                float32x4_t       s    = vld1q_f32(sumf[i][gi]);
                s                      = vfmsq_f32(s, dmin, vcvtq_f32_s32(bias));
                s                      = vfmaq_f32(s, d, vcvtq_f32_s32(acc[i][gi]));
                vst1q_f32(sumf[i][gi], s);
            }
        }

        __asm__ __volatile__("" : : "r"(&sumf[0][0][0]) : "memory");
    }

    for (int i = 0; i < RM; ++i) {
        for (int gi = 0; gi < G; ++gi) {
            for (int c = 0; c < 4; ++c) {
                g.C[g.ldc * (jj + 4 * gi + c) + ii + i] = sumf[i][gi][c];
            }
        }
    }
}

template <bool R4, int G>
inline NEURUN_DOTPROD void neurun_q4_K_irows(const neurun_q4_K_args & g, int64_t i0, int64_t i1, int64_t jj) {
    int64_t ii = i0;
    if constexpr (R4) {
        for (; ii + 4 <= i1; ii += 4) {
            neurun_q4_K_r4tile<G>(g, ii, jj);
        }
    }
    for (; ii + 2 <= i1; ii += 2) {
        neurun_q4_K_itile<2, G>(g, ii, jj);
    }
    if (ii < i1) {
        neurun_q4_K_itile<1, G>(g, ii, jj);
    }
}

template <bool R4>
NOINLINE NEURUN_DOTPROD void neurun_q4_K_ijob(const neurun_q4_K_args & g, int64_t i0, int64_t i1, int64_t j0,
                                              int64_t j1, int64_t n4) {
    const int64_t jg = std::min(j1, n4);
    int64_t       jj = j0;
    for (; jj + 8 <= jg; jj += 8) {
        neurun_q4_K_irows<R4, 2>(g, i0, i1, jj);
    }
    if (jj + 4 <= jg) {
        neurun_q4_K_irows<R4, 1>(g, i0, i1, jj);
        jj += 4;
    }
    if (jj < j1) {
        neurun_q4_K_job(g, i0, i1, jj, j1);
    }
}

bool neurun_q4_K_igemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_q4_K_args & g) {
    constexpr int64_t BM = 16;
    constexpr int64_t BN = 16;
    const int64_t n4       = n / 4 * 4;
    const int64_t row_jobs = (m + BM - 1) / BM;
    const int64_t jobs     = row_jobs * ((n + BN - 1) / BN);
    const bool    r4       = neurun_q4_K_r4_enabled();

    neurun_q8_K_interleave_cols(g, n4, params->ith, params->nth);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * BM;
        const int64_t j0 = job / row_jobs * BN;
        if (r4) {
            neurun_q4_K_ijob<true>(g, i0, std::min(i0 + BM, m), j0, std::min(j0 + BN, n), n4);
        } else {
            neurun_q4_K_ijob<false>(g, i0, std::min(i0 + BM, m), j0, std::min(j0 + BN, n), n4);
        }
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_q4_K_itile_selftest() {
    return neurun_q4_K_selftest(neurun_q4_K_test::ilv);
}

bool neurun_q4_K_r4_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_q4_K_selftest(neurun_q4_K_test::r4)) {
            GGML_LOG_WARN("%s: 4-row interleaved Q4_K tile differs from ggml_vec_dot_q4_K_q8_K, using the 2-row tile\n",
                          __func__);
            return false;
        }
        GGML_LOG_DEBUG("neutts q4_K: interleaved activations, 4x8 tiles\n");
        return true;
    }();
    return enabled;
}

bool neurun_q4_K_selftest(neurun_q4_K_test kind) {
    constexpr int M  = 7;
    constexpr int N  = 14;
    constexpr int KB = 3;

    uint64_t state = 0x9e3779b97f4a7c15ull;
    auto     next  = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t) (state >> 16);
    };

    auto half = [&next]() -> ggml_half {
        uint16_t h = (uint16_t) next();
        if ((h & 0x7c00) == 0x7c00) {
            h &= 0xbfff;
        }
        ggml_half r;
        memcpy(&r, &h, sizeof(r));
        return r;
    };

    std::vector<block_q4_K> A(M * KB);
    for (block_q4_K & x : A) {
        x.d    = half();
        x.dmin = half();
        for (uint8_t & s : x.scales) {
            s = (uint8_t) next();
        }
        for (uint8_t & q : x.qs) {
            q = (uint8_t) next();
        }
    }
    std::vector<block_q8_K> B(N * KB);
    for (block_q8_K & y : B) {

        y.d = ldexpf((float) (int32_t) (next() % 2000001u) - 1000000.0f, (int) (next() % 40) - 40);
        for (int16_t & bs : y.bsums) {
            bs = 0;
        }
        for (int v = 0; v < QK_K; ++v) {
            y.qs[v] = (int8_t) ((int) (next() % 255u) - 127);
            y.bsums[v / 16] += y.qs[v];
        }
    }

    float ref[N][M];
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            ggml_vec_dot_q4_K_q8_K(KB * QK_K, &ref[j][i], 0, A.data() + i * KB, 0, B.data() + j * KB, 0, 1);
        }
    }

    float                  out[N][M];
    const neurun_q4_K_args g = { KB, A.data(), KB, B.data(), KB, &out[0][0], M };
    if (kind == neurun_q4_K_test::tile) {
        neurun_q4_K_job(g, 0, M, 0, N);
    } else {
        neurun_q8_K_interleave_cols(g, N / 4 * 4, 0, 1);
        if (kind == neurun_q4_K_test::r4) {
            neurun_q4_K_ijob<true>(g, 0, M, 0, N, N / 4 * 4);
        } else {
            neurun_q4_K_ijob<false>(g, 0, M, 0, N, N / 4 * 4);
        }
    }
    return memcmp(ref, out, sizeof(ref)) == 0;
}

#if NEURUN_Q4_K_SME

bool neurun_q4_K_sme_enabled();
bool neurun_q4_K_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_q4_K_args & g);
#endif

bool neurun_q4_K_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                     int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                     int Ctype) {

    if (Atype == GGML_TYPE_Q4_K && Btype == GGML_TYPE_Q8_K && Ctype == GGML_TYPE_F32 && n >= 2 &&
        neurun_q4_K_sdot_enabled()) {
        const neurun_q4_K_args g = { k, (const block_q4_K *) A, lda, (const block_q8_K *) B, ldb, (float *) C, ldc };

        const char * b_first = (const char *) B;
        const char * w_first = (const char *) params->wdata;
        const bool   in_work = params->wdata != nullptr && b_first >= w_first &&
                             (size_t) (b_first - w_first) + (size_t) (n * ldb) * sizeof(block_q8_K) <= params->wsize;
#if NEURUN_Q4_K_SME

        if (n >= 16 && m % 16 == 0 && ldb == k && in_work && neurun_q4_K_ilv_enabled() && neurun_q4_K_sme_enabled()) {
            return neurun_q4_K_sgemm(params, m, n, g);
        }
#endif
        if (n >= 4 && in_work && neurun_q4_K_ilv_enabled()) {
            return neurun_q4_K_igemm(params, m, n, g);
        }
        return neurun_q4_K_gemm(params, m, n, g);
    }
    return false;
}

}

#endif

#if NEURUN_Q4_K_SME

#include "sme.h"

#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../quants.h"

namespace {

constexpr int64_t NEURUN_SME_T     = 16;
constexpr int64_t NEURUN_SME_ACT   = 4672;
constexpr int64_t NEURUN_SME_QS    = 0;
constexpr int64_t NEURUN_SME_BP    = 4096;
constexpr int64_t NEURUN_SME_YD    = 4608;
constexpr int64_t NEURUN_SME_W     = 8832;
constexpr int64_t NEURUN_SME_WH    = 0;
constexpr int64_t NEURUN_SME_WL    = 4096;
constexpr int64_t NEURUN_SME_MN    = 8192;
constexpr int64_t NEURUN_SME_XD    = 8704;
constexpr int64_t NEURUN_SME_XDM   = 8768;
constexpr int64_t NEURUN_SME_TAILM = 64;

static_assert(QK_K == 256 && sizeof(block_q8_K) == 292 && 16 * sizeof(block_q8_K) == NEURUN_SME_ACT,
              "the re-laid out group block must fill the group's 16 blocks exactly");

#define NEURUN_SME_FN __attribute__((target("sme")))

thread_local neurun_sme_buf neurun_sme_wbuf;
thread_local neurun_sme_buf neurun_sme_abuf;

void neurun_sme_relayout(const neurun_q4_K_args & g, int64_t gi) {
    const size_t bytes  = (size_t) (NEURUN_SME_T * g.k) * sizeof(block_q8_K);
    char *       region = (char *) const_cast<block_q8_K *>(g.B + g.ldb * NEURUN_SME_T * gi);
    char *       tmp    = neurun_sme_abuf.get(bytes);
    memcpy(tmp, region, bytes);
    const block_q8_K * src = (const block_q8_K *) tmp;
    for (int64_t l = 0; l < g.k; ++l) {
        uint8_t *          out = (uint8_t *) region + l * NEURUN_SME_ACT;
        const block_q8_K * col[NEURUN_SME_T];
        for (int j = 0; j < NEURUN_SME_T; ++j) {
            col[j] = src + g.k * j + l;
        }
        for (int c4 = 0; c4 < 4; ++c4) {
            for (int p4 = 0; p4 < 16; ++p4) {
                uint8x16_t x[4];
                uint8x16_t y[4];
                for (int r = 0; r < 4; ++r) {
                    x[r] = vld1q_u8((const uint8_t *) col[4 * c4 + r]->qs + 16 * p4);
                }
                neurun_tr4_u32(x, y);
                for (int u = 0; u < 4; ++u) {
                    vst1q_u8(out + NEURUN_SME_QS + 64 * (4 * p4 + u) + 16 * c4, y[u]);
                }
            }
        }
        float * bp = (float *) (out + NEURUN_SME_BP);
        float * yd = (float *) (out + NEURUN_SME_YD);
        for (int j = 0; j < NEURUN_SME_T; ++j) {
            const int16x8_t s = vpaddq_s16(vld1q_s16(col[j]->bsums), vld1q_s16(col[j]->bsums + 8));
            alignas(16) float f[8];
            vst1q_f32(f, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))));
            vst1q_f32(f + 4, vcvtq_f32_s32(vmovl_high_s16(s)));
            for (int s8 = 0; s8 < 8; ++s8) {
                bp[16 * s8 + j] = f[s8];
            }
            yd[j] = col[j]->d;
        }
    }
}

void neurun_sme_prep_rows(const neurun_q4_K_args & g, int64_t i0, char * w) {
    static const uint32_t kmask1  = 0x3f3f3f3f;
    static const uint32_t kmask2  = 0x0f0f0f0f;
    static const uint32_t kmask3  = 0x03030303;
    static const uint8_t  kidx[16] = { 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 16, 24, 24, 24, 24 };
    const uint8x16_t      m4b     = vdupq_n_u8(0xf);
    const uint8x16_t      m7      = vdupq_n_u8(7);
    const uint8x16_t      idx0    = vld1q_u8(kidx);
    const uint32x4_t      mlow    = vdupq_n_u32(0xff);
    for (int64_t l = 0; l < g.k; ++l) {
        uint8_t * wb  = (uint8_t *) w + l * NEURUN_SME_W;
        float *   mn  = (float *) (wb + NEURUN_SME_MN);
        float *   xd  = (float *) (wb + NEURUN_SME_XD);
        float *   xdm = (float *) (wb + NEURUN_SME_XDM);
        for (int i4 = 0; i4 < 4; ++i4) {
            const block_q4_K * x[4];
            uint64_t           sc[4];
            uint64_t           mi[4];
            uint16_t           dh[4];
            uint16_t           dmh[4];
            for (int r = 0; r < 4; ++r) {
                x[r] = g.A + g.lda * (i0 + 4 * i4 + r) + l;
                uint32_t utmp[4];
                memcpy(utmp, x[r]->scales, 12);
                sc[r] = (uint64_t) (utmp[0] & kmask1) |
                        ((uint64_t) ((utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4)) << 32);
                mi[r] = (uint64_t) (utmp[1] & kmask1) |
                        ((uint64_t) (((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4)) << 32);
                memcpy(&dh[r], &x[r]->d, sizeof(uint16_t));
                memcpy(&dmh[r], &x[r]->dmin, sizeof(uint16_t));
            }

            vst1q_f32(xd + 4 * i4, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dh))));
            vst1q_f32(xdm + 4 * i4, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dmh))));
            const uint8x16x2_t sct = { { vcombine_u8(vcreate_u8(sc[0]), vcreate_u8(sc[1])),
                                         vcombine_u8(vcreate_u8(sc[2]), vcreate_u8(sc[3])) } };
            const uint8x16x2_t mit = { { vcombine_u8(vcreate_u8(mi[0]), vcreate_u8(mi[1])),
                                         vcombine_u8(vcreate_u8(mi[2]), vcreate_u8(mi[3])) } };
            uint8x16_t         mh[8];
            uint8x16_t         ml[8];
            for (int s = 0; s < 8; ++s) {
                const uint8x16_t idx = vaddq_u8(idx0, vdupq_n_u8((uint8_t) s));
                const uint8x16_t scs = vqtbl2q_u8(sct, idx);
                mh[s]                = vshrq_n_u8(scs, 3);
                ml[s]                = vandq_u8(scs, m7);
                const uint32x4_t mns = vandq_u32(vreinterpretq_u32_u8(vqtbl2q_u8(mit, idx)), mlow);
                vst1q_f32(mn + 16 * s + 4 * i4, vcvtq_f32_u32(mns));
            }

            for (int q = 0; q < 4; ++q) {
                for (int h = 0; h < 2; ++h) {
                    const int        s  = 2 * q + h;
                    const uint8x16_t vh = mh[s];
                    const uint8x16_t vl = ml[s];
                    for (int t = 0; t < 2; ++t) {
                        uint8x16_t xx[4];
                        uint8x16_t yy[4];
                        for (int r = 0; r < 4; ++r) {
                            const uint8x16_t raw = vld1q_u8(x[r]->qs + 32 * q + 16 * t);
                            xx[r]                = h ? vshrq_n_u8(raw, 4) : vandq_u8(raw, m4b);
                        }
                        neurun_tr4_u32(xx, yy);
                        for (int u = 0; u < 4; ++u) {
                            const int p = 16 * q + 8 * h + 4 * t + u;
                            vst1q_u8(wb + NEURUN_SME_WH + 64 * p + 16 * i4, vmulq_u8(yy[u], vh));
                            vst1q_u8(wb + NEURUN_SME_WL + 64 * p + 16 * i4, vmulq_u8(yy[u], vl));
                        }
                    }
                }
            }
        }
    }
}

constexpr int64_t NEURUN_SME_OUT = 6144;

template <bool TWO>
NEURUN_SME_FN __attribute__((always_inline)) inline void neurun_sme_tiles(const char * w, const char * x0,
                                                                          int64_t act_step, int64_t k, char * out)
    __arm_streaming __arm_inout("za") {
    const svbool_t pb = svptrue_b8();
    const svbool_t pw = svptrue_b32();
    const char *   x1 = x0 + act_step;
    for (int64_t l = 0; l < k; ++l) {
        const char * wb = w + l * NEURUN_SME_W;
        const char * b0 = x0 + l * NEURUN_SME_ACT;
        const char * b1 = x1 + l * NEURUN_SME_ACT;
        char *       o  = out + l * NEURUN_SME_OUT;

        svzero_za();
        for (int s = 0; s < 8; ++s) {
            const svfloat32_t mn = svld1_f32(pw, (const float *) (wb + NEURUN_SME_MN) + 16 * s);
            svmopa_za32_f32_m(0, pw, pw, svld1_f32(pw, (const float *) (b0 + NEURUN_SME_BP) + 16 * s), mn);
            if constexpr (TWO) {
                svmopa_za32_f32_m(2, pw, pw, svld1_f32(pw, (const float *) (b1 + NEURUN_SME_BP) + 16 * s), mn);
            }
        }
        for (uint32_t c = 0; c < NEURUN_SME_T; ++c) {
            svst1_hor_za32(0, c, pw, o + 4096 + 64 * c);
            if constexpr (TWO) {
                svst1_hor_za32(2, c, pw, o + 5120 + 64 * c);
            }
        }

        svzero_za();
        const int8_t * wh = (const int8_t *) (wb + NEURUN_SME_WH);
        const int8_t * wl = (const int8_t *) (wb + NEURUN_SME_WL);
        const int8_t * q0 = (const int8_t *) (b0 + NEURUN_SME_QS);
        const int8_t * q1 = (const int8_t *) (b1 + NEURUN_SME_QS);
        for (int p = 0; p < 64; ++p) {
            const svint8_t vh = svld1_s8(pb, wh + 64 * p);
            const svint8_t vl = svld1_s8(pb, wl + 64 * p);
            const svint8_t v0 = svld1_s8(pb, q0 + 64 * p);
            svmopa_za32_s8_m(0, pb, pb, v0, vh);
            svmopa_za32_s8_m(1, pb, pb, v0, vl);
            if constexpr (TWO) {
                const svint8_t v1 = svld1_s8(pb, q1 + 64 * p);
                svmopa_za32_s8_m(2, pb, pb, v1, vh);
                svmopa_za32_s8_m(3, pb, pb, v1, vl);
            }
        }

        for (uint32_t c = 0; c < NEURUN_SME_T; ++c) {
            svst1_hor_za32(0, c, pw, o + 64 * c);
            svst1_hor_za32(1, c, pw, o + 1024 + 64 * c);
            if constexpr (TWO) {
                svst1_hor_za32(2, c, pw, o + 2048 + 64 * c);
                svst1_hor_za32(3, c, pw, o + 3072 + 64 * c);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") NEURUN_SME_FN NOINLINE void neurun_sme_kernel(const char * w, const char * x0,
                                                                                      int64_t act_step, int64_t k,
                                                                                      char * out, bool two) {
    if (two) {
        neurun_sme_tiles<true>(w, x0, act_step, k, out);
    } else {
        neurun_sme_tiles<false>(w, x0, act_step, k, out);
    }
}

void neurun_sme_epilogue(const char * w, const char * x, int64_t step, int64_t k, const char * out, int nt, float * C,
                         int64_t ldc) {
    alignas(64) float sum[2][NEURUN_SME_T][NEURUN_SME_T];
    memset(sum, 0, sizeof(sum));
    for (int64_t l = 0; l < k; ++l) {
        const char *  o   = out + l * NEURUN_SME_OUT;
        const float * xdp = (const float *) (w + l * NEURUN_SME_W + NEURUN_SME_XD);
        const float * xmp = (const float *) (w + l * NEURUN_SME_W + NEURUN_SME_XDM);
        float32x4_t   xd[4];
        float32x4_t   xdm[4];
        for (int v = 0; v < 4; ++v) {
            xd[v]  = vld1q_f32(xdp + 4 * v);
            xdm[v] = vld1q_f32(xmp + 4 * v);
        }
        if (l + 1 < k) {
            for (int b = 0; b < (int) NEURUN_SME_OUT; b += 256) {
                __builtin_prefetch(o + NEURUN_SME_OUT + b);
            }
        }
        for (int t = 0; t < nt; ++t) {
            const int32_t * hi = (const int32_t *) (o + 2048 * t);
            const int32_t * lo = (const int32_t *) (o + 2048 * t + 1024);
            const float *   bi = (const float *) (o + 4096 + 1024 * t);
            const float *   yd = (const float *) (x + t * step + l * NEURUN_SME_ACT + NEURUN_SME_YD);
            for (int c = 0; c < NEURUN_SME_T; ++c) {
                float * sc = sum[t][c];
                for (int v = 0; v < 4; ++v) {
                    const int32x4_t   sumi = vmlaq_n_s32(vld1q_s32(lo + 16 * c + 4 * v), vld1q_s32(hi + 16 * c + 4 * v), 8);
                    const float32x4_t d    = vmulq_n_f32(xd[v], yd[c]);
                    const float32x4_t dmin = vmulq_n_f32(xdm[v], yd[c]);
                    float32x4_t       s    = vld1q_f32(sc + 4 * v);
                    s                      = vfmsq_f32(s, dmin, vld1q_f32(bi + 16 * c + 4 * v));
                    s                      = vfmaq_f32(s, d, vcvtq_f32_s32(sumi));
                    vst1q_f32(sc + 4 * v, s);
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        for (int c = 0; c < NEURUN_SME_T; ++c) {
            float * dst = C + ldc * (NEURUN_SME_T * t + c);
            for (int v = 0; v < 4; ++v) {
                vst1q_f32(dst + 4 * v, vld1q_f32(sum[t][c] + 4 * v));
            }
        }
    }
}

NEURUN_SME_FN uint64_t neurun_sme_words() {
    return svcntsw();
}

int64_t neurun_sme_jobs(int64_t m, int64_t n, int64_t * tail_jobs) {
    const int64_t nct = n / NEURUN_SME_T;
    *tail_jobs        = nct * NEURUN_SME_T < n ? (m + NEURUN_SME_TAILM - 1) / NEURUN_SME_TAILM : 0;
    int64_t chunks = 0;
    int64_t t0     = 0;
    int64_t t1     = 0;
    while (neurun_sme_chunk(nct, chunks, &t0, &t1)) {
        ++chunks;
    }
    return *tail_jobs + m / NEURUN_SME_T * chunks;
}

void neurun_sme_prepare(const neurun_q4_K_args & g, int64_t n, int ith, int nth) {
    const int64_t nct = n / NEURUN_SME_T;
    for (int64_t gi = nct * ith / nth; gi < nct * (ith + 1) / nth; ++gi) {
        neurun_sme_relayout(g, gi);
    }
    const int64_t g0 = 4 * nct;
    const int64_t ng = n / 4 - g0;
    for (int64_t gi = g0 + ng * ith / nth; gi < g0 + ng * (ith + 1) / nth; ++gi) {
        block_q8_K * col = const_cast<block_q8_K *>(g.B) + g.ldb * 4 * gi;
        for (int64_t l = 0; l < g.k; ++l) {
            block_q8_K * const c[4] = { col + l, col + g.ldb + l, col + 2 * g.ldb + l, col + 3 * g.ldb + l };
            neurun_q8_K_interleave(c);
        }
    }
}

void neurun_sme_job(const neurun_q4_K_args & g, int64_t m, int64_t n, int64_t job, int64_t tail_jobs, bool r4) {
    const int64_t nct = n / NEURUN_SME_T;
    if (job < tail_jobs) {
        const int64_t i0 = job * NEURUN_SME_TAILM;
        const int64_t i1 = std::min(i0 + NEURUN_SME_TAILM, m);
        if (r4) {
            neurun_q4_K_ijob<true>(g, i0, i1, nct * NEURUN_SME_T, n, n / 4 * 4);
        } else {
            neurun_q4_K_ijob<false>(g, i0, i1, nct * NEURUN_SME_T, n, n / 4 * 4);
        }
        return;
    }
    job -= tail_jobs;
    const int64_t row_tiles = m / NEURUN_SME_T;
    const int64_t i0        = job % row_tiles * NEURUN_SME_T;
    int64_t       t0        = 0;
    int64_t       t1        = 0;
    GGML_ASSERT(neurun_sme_chunk(nct, job / row_tiles, &t0, &t1));
    char *        w    = neurun_sme_wbuf.get((size_t) (g.k * (NEURUN_SME_W + 2 * NEURUN_SME_OUT)));
    const int64_t step = NEURUN_SME_T * g.ldb * (int64_t) sizeof(block_q8_K);
    neurun_sme_prep_rows(g, i0, w);

    int64_t prev = -1;
    for (int64_t t = t0;; t += 2) {
        if (t < t1) {
            char * out = w + g.k * (NEURUN_SME_W + NEURUN_SME_OUT * ((t - t0) / 2 % 2));
            neurun_sme_kernel(w, (const char *) (g.B + g.ldb * NEURUN_SME_T * t), step, g.k, out, t + 1 < t1);
        }
        if (prev >= 0) {
            const char * out = w + g.k * (NEURUN_SME_W + NEURUN_SME_OUT * ((prev - t0) / 2 % 2));
            neurun_sme_epilogue(w, (const char *) (g.B + g.ldb * NEURUN_SME_T * prev), step, g.k, out,
                                prev + 1 < t1 ? 2 : 1, g.C + g.ldc * NEURUN_SME_T * prev + i0, g.ldc);
        }
        if (t >= t1) {
            break;
        }
        prev = t;
    }
}

bool neurun_q4_K_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_q4_K_args & g) {
    int64_t       tail_jobs = 0;
    const int64_t jobs      = neurun_sme_jobs(m, n, &tail_jobs);
    const bool    r4        = neurun_q4_K_r4_enabled();

    neurun_sme_prepare(g, n, params->ith, params->nth);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        neurun_sme_job(g, m, n, job, tail_jobs, r4);
    }

    ggml_barrier(params->threadpool);
    return true;
}

void neurun_sme_gen(int M, int N, int KB, std::vector<block_q4_K> & A, std::vector<block_q8_K> & B, uint64_t seed) {
    uint64_t state = seed;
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
    A.assign((size_t) M * KB, block_q4_K{});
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
    B.assign((size_t) N * KB, block_q8_K{});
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
}

bool neurun_sme_selftest() {
    constexpr int M  = 32;
    constexpr int N  = 55;
    constexpr int KB = 3;

    std::vector<block_q4_K> A;
    std::vector<block_q8_K> B;
    neurun_sme_gen(M, N, KB, A, B, 0x9e3779b97f4a7c15ull);

    std::vector<float> ref((size_t) N * M);
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            ggml_vec_dot_q4_K_q8_K(KB * QK_K, &ref[(size_t) j * M + i], 0, A.data() + i * KB, 0, B.data() + j * KB, 0,
                                   1);
        }
    }

    std::vector<float>     out((size_t) N * M, NAN);
    const neurun_q4_K_args g = { KB, A.data(), KB, B.data(), KB, out.data(), M };
    neurun_sme_prepare(g, N, 0, 1);
    int64_t       tail_jobs = 0;
    const int64_t jobs      = neurun_sme_jobs(M, N, &tail_jobs);
    for (int64_t job = 0; job < jobs; ++job) {
        neurun_sme_job(g, M, N, job, tail_jobs, neurun_q4_K_r4_enabled());
    }
    return memcmp(ref.data(), out.data(), ref.size() * sizeof(float)) == 0;
}

bool neurun_q4_K_sme_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        int    sme  = 0;
        size_t size = sizeof(sme);
        if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, nullptr, 0) != 0 || sme == 0) {
            return false;
        }
        const uint64_t words = neurun_sme_words();
        if (words != (uint64_t) NEURUN_SME_T) {
            GGML_LOG_DEBUG("neutts q4_K: %d-bit SME vectors, not 512: SDOT tiles\n", (int) (32 * words));
            return false;
        }
        if (!neurun_sme_selftest()) {
            GGML_LOG_WARN("%s: SME Q4_K kernel differs from ggml_vec_dot_q4_K_q8_K, using the SDOT tiles\n", __func__);
            return false;
        }
        GGML_LOG_DEBUG("neutts q4_K: SME tiles (SMOPA) instead of the SDOT tiles\n");
        return true;
    }();
    return enabled;
}

}

#endif

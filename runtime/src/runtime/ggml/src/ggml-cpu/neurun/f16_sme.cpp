#if NEURUN_F16_SME

#include <cmath>

#include "sme.h"

namespace {

#define NEURUN_F16_SME_FN __attribute__((target("sme2")))

constexpr int64_t NEURUN_F16_SME_T     = 16;
constexpr int64_t NEURUN_F16_SME_CHUNK = 64;
constexpr int64_t NEURUN_F16_SME_VQ    = NEURUN_F16_SME_T * NEURUN_F16_SME_CHUNK;
constexpr int64_t NEURUN_F16_SME_OQ    = NEURUN_F16_SME_T * NEURUN_F16_SME_T;

thread_local neurun_sme_buf neurun_f16_sme_wbuf;

constexpr int neurun_f16_sme_pos(int c) {
    return 4 * (c % 4) + (c / 4 == 0 ? 0 : c / 4 == 2 ? 1 : c / 4 == 1 ? 2 : 3);
}

inline void neurun_tr4_f32(const float32x4_t (&x)[4], float32x4_t (&y)[4]) {
    const uint8x16_t xi[4] = { vreinterpretq_u8_f32(x[0]), vreinterpretq_u8_f32(x[1]), vreinterpretq_u8_f32(x[2]),
                               vreinterpretq_u8_f32(x[3]) };
    uint8x16_t       yi[4];
    neurun_tr4_u32(xi, yi);
    for (int u = 0; u < 4; ++u) {
        y[u] = vreinterpretq_f32_u8(yi[u]);
    }
}

void neurun_f16_sme_xt(const neurun_f16_args & g, int64_t gi, float * __restrict__ xt) {
    for (int64_t e0 = 0; e0 < g.k; e0 += 16) {
        for (int j4 = 0; j4 < 4; ++j4) {
            const float * col = g.B + g.ldb * (NEURUN_F16_SME_T * gi + 4 * j4) + e0;
            for (int w = 0; w < 4; ++w) {
                float32x4_t x[4];
                float32x4_t y[4];
                for (int r = 0; r < 4; ++r) {
                    x[r] = vld1q_f32(col + g.ldb * r + 4 * w);
                }
                neurun_tr4_f32(x, y);
                for (int u = 0; u < 4; ++u) {
                    vst1q_f32(xt + 16 * (e0 + neurun_f16_sme_pos(4 * w + u)) + 4 * j4, y[u]);
                }
            }
        }
    }
}

void neurun_f16_sme_wt(const neurun_f16_args & g, int64_t i0, float * __restrict__ wt) {
    for (int64_t e0 = 0; e0 < g.k; e0 += 16) {
        for (int r4 = 0; r4 < 4; ++r4) {
            const ggml_fp16_t * row = g.A + g.lda * (i0 + 4 * r4) + e0;
            for (int h = 0; h < 2; ++h) {
                float16x8_t raw[4];
                for (int r = 0; r < 4; ++r) {
                    raw[r] = vld1q_f16((const float16_t *) (row + g.lda * r + 8 * h));
                }
                for (int w = 0; w < 2; ++w) {
                    float32x4_t x[4];
                    float32x4_t y[4];
                    for (int r = 0; r < 4; ++r) {
                        x[r] = w == 0 ? vcvt_f32_f16(vget_low_f16(raw[r])) : vcvt_high_f32_f16(raw[r]);
                    }
                    neurun_tr4_f32(x, y);
                    for (int u = 0; u < 4; ++u) {
                        vst1q_f32(wt + 16 * (e0 + neurun_f16_sme_pos(8 * h + 4 * w + u)) + 4 * r4, y[u]);
                    }
                }
            }
        }
    }
}

template <uint32_t X, uint32_t Y>
NEURUN_F16_SME_FN __attribute__((always_inline)) inline void neurun_f16_sme_add() __arm_streaming __arm_inout("za") {
    for (uint32_t m = 0; m < 4; ++m) {
        svadd_za32_f32_vg1x4(X + 4 * m, svread_za32_f32_vg1x4(Y + 4 * m));
    }
}

template <int L>
NEURUN_F16_SME_FN __attribute__((always_inline)) inline void neurun_f16_sme_phase(const float * wt, const float * xt)
    __arm_streaming __arm_inout("za") {
    const svbool_t  pw = svptrue_b32();
    const svcount_t pc = svptrue_c32();
    svzero_za();
    for (int t = 0; t < 4; ++t) {
        const svfloat32x4_t a = svld1_f32_x4(pc, wt + NEURUN_F16_SME_T * (16 * t + 4 * L));
        const svfloat32x4_t b = svld1_f32_x4(pc, xt + NEURUN_F16_SME_T * (16 * t + 4 * L));

        svmopa_za32_f32_m(0, pw, pw, svget4_f32(b, 0), svget4_f32(a, 0));
        svmopa_za32_f32_m(1, pw, pw, svget4_f32(b, 1), svget4_f32(a, 1));
        svmopa_za32_f32_m(2, pw, pw, svget4_f32(b, 2), svget4_f32(a, 2));
        svmopa_za32_f32_m(3, pw, pw, svget4_f32(b, 3), svget4_f32(a, 3));
    }
    neurun_f16_sme_add<0, 1>();
    neurun_f16_sme_add<2, 3>();
    neurun_f16_sme_add<0, 2>();
}

NEURUN_F16_SME_FN __attribute__((always_inline)) inline void neurun_f16_sme_chunk(const float * wt, const float * xt,
                                                                                  float * out,
                                                                                  int64_t ldo = NEURUN_F16_SME_T)
    __arm_streaming __arm_inout("za") {
    const svbool_t  pw = svptrue_b32();
    const svcount_t pc = svptrue_c32();

    neurun_f16_sme_phase<0>(wt, xt);
    svfloat32x4_t park0 = svread_za32_f32_vg1x4(0);
    svfloat32x4_t park1 = svread_za32_f32_vg1x4(4);
    svfloat32x4_t park2 = svread_za32_f32_vg1x4(8);
    svfloat32x4_t park3 = svread_za32_f32_vg1x4(12);
    neurun_f16_sme_phase<1>(wt, xt);
    svadd_za32_f32_vg1x4(0, park0);
    svadd_za32_f32_vg1x4(4, park1);
    svadd_za32_f32_vg1x4(8, park2);
    svadd_za32_f32_vg1x4(12, park3);
    park0 = svread_za32_f32_vg1x4(0);
    park1 = svread_za32_f32_vg1x4(4);
    park2 = svread_za32_f32_vg1x4(8);
    park3 = svread_za32_f32_vg1x4(12);
    neurun_f16_sme_phase<2>(wt, xt);

    svzero_mask_za(0xEE);
    for (int t = 0; t < 4; ++t) {
        const svfloat32x2_t a = svld1_f32_x2(pc, wt + NEURUN_F16_SME_T * (16 * t + 12));
        const svfloat32x2_t b = svld1_f32_x2(pc, xt + NEURUN_F16_SME_T * (16 * t + 12));
        svmopa_za32_f32_m(1, pw, pw, svget2_f32(b, 0), svget2_f32(a, 0));
        svmopa_za32_f32_m(2, pw, pw, svget2_f32(b, 1), svget2_f32(a, 1));
    }
    neurun_f16_sme_add<1, 2>();
    svzero_mask_za(0x44);
    for (int t = 0; t < 4; ++t) {
        const svfloat32x2_t a = svld1_f32_x2(pc, wt + NEURUN_F16_SME_T * (16 * t + 14));
        const svfloat32x2_t b = svld1_f32_x2(pc, xt + NEURUN_F16_SME_T * (16 * t + 14));
        svmopa_za32_f32_m(2, pw, pw, svget2_f32(b, 0), svget2_f32(a, 0));
        svmopa_za32_f32_m(3, pw, pw, svget2_f32(b, 1), svget2_f32(a, 1));
    }
    neurun_f16_sme_add<2, 3>();
    neurun_f16_sme_add<1, 2>();
    neurun_f16_sme_add<0, 1>();
    svadd_za32_f32_vg1x4(0, park0);
    svadd_za32_f32_vg1x4(4, park1);
    svadd_za32_f32_vg1x4(8, park2);
    svadd_za32_f32_vg1x4(12, park3);
    for (uint32_t c = 0; c < NEURUN_F16_SME_T; ++c) {
        svst1_hor_za32(0, c, pw, out + ldo * c);
    }
}

__arm_locally_streaming __arm_new("za") NEURUN_F16_SME_FN NOINLINE void neurun_f16_sme_kernel(const float * wt,
                                                                                              const float * xt,
                                                                                              int64_t nq, int64_t nt,
                                                                                              float * out) {
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t q = 0; q < nq; ++q) {
            neurun_f16_sme_chunk(wt + NEURUN_F16_SME_VQ * q, xt + NEURUN_F16_SME_VQ * (nq * t + q),
                                 out + NEURUN_F16_SME_OQ * (nq * t + q));
        }
    }
}

void neurun_f16_sme_epilogue(const float * __restrict__ out, int64_t nq, float * __restrict__ C, int64_t ldc) {
    for (int c = 0; c < NEURUN_F16_SME_T; ++c) {
        float64x2_t d[8];
        for (int p = 0; p < 8; ++p) {
            d[p] = vdupq_n_f64(0.0);
        }
        for (int64_t q = 0; q < nq; ++q) {
            const float * v = out + NEURUN_F16_SME_OQ * q + NEURUN_F16_SME_T * c;
            for (int u = 0; u < 4; ++u) {
                const float32x4_t f = vld1q_f32(v + 4 * u);
                d[2 * u]            = vaddq_f64(d[2 * u], vcvt_f64_f32(vget_low_f32(f)));
                d[2 * u + 1]        = vaddq_f64(d[2 * u + 1], vcvt_high_f64_f32(f));
            }
        }
        float * dst = C + ldc * c;
        for (int u = 0; u < 4; ++u) {
            vst1q_f32(dst + 4 * u, vcvt_high_f32_f64(vcvt_f32_f64(d[2 * u]), d[2 * u + 1]));
        }
    }
}

NEURUN_F16_SME_FN uint64_t neurun_f16_sme_words() {
    return svcntsw();
}

struct neurun_f16_sme_pace {
    double  sme   = 0.0;
    double  neon  = 0.0;
    int64_t jobs  = 0;
    bool    shown = false;
};

thread_local neurun_f16_sme_pace neurun_f16_pace;

void neurun_f16_sme_tiles(const neurun_f16_args & g, const float * xt, int64_t i0, int64_t t0, int64_t t1) {
    const int64_t nq    = g.k / NEURUN_F16_SME_CHUNK;
    const int64_t group = std::max<int64_t>(1, 256 / nq);
    float *       wt    = (float *) neurun_f16_sme_wbuf.get(
        sizeof(float) * (size_t) (NEURUN_F16_SME_T * g.k + NEURUN_F16_SME_OQ * nq * std::min(group, t1 - t0)));
    float * out = wt + NEURUN_F16_SME_T * g.k;
    neurun_f16_sme_wt(g, i0, wt);
    for (int64_t ta = t0; ta < t1; ta += group) {
        const int64_t nt = std::min(group, t1 - ta);
        neurun_f16_sme_kernel(wt, xt + NEURUN_F16_SME_T * g.k * ta, nq, nt, out);
        for (int64_t t = 0; t < nt; ++t) {
            neurun_f16_sme_epilogue(out + NEURUN_F16_SME_OQ * nq * t, nq, g.C + g.ldc * NEURUN_F16_SME_T * (ta + t) + i0,
                                    g.ldc);
        }
    }
}

int64_t neurun_f16_sme_jobs(int64_t m, int64_t n, int64_t * tail_jobs) {
    const int64_t nct = n / NEURUN_F16_SME_T;
    *tail_jobs        = nct * NEURUN_F16_SME_T < n ? m / NEURUN_F16_SME_T : 0;
    int64_t chunks    = 0;
    int64_t t0        = 0;
    int64_t t1        = 0;
    while (neurun_sme_chunk(nct, chunks, &t0, &t1)) {
        ++chunks;
    }
    return *tail_jobs + m / NEURUN_F16_SME_T * chunks;
}

void neurun_f16_sme_job(const neurun_f16_args & g, const float * xt, int64_t m, int64_t n, int64_t job,
                        int64_t tail_jobs, bool paced) {
    const int64_t nct = n / NEURUN_F16_SME_T;
    if (job < tail_jobs) {
        const int64_t i0 = job * NEURUN_F16_SME_T;
        neurun_f16_job(g, i0, i0 + NEURUN_F16_SME_T, nct * NEURUN_F16_SME_T, n);
        return;
    }
    job -= tail_jobs;
    const int64_t row_tiles = m / NEURUN_F16_SME_T;
    const int64_t i0        = job % row_tiles * NEURUN_F16_SME_T;
    int64_t       t0        = 0;
    int64_t       t1        = 0;
    GGML_ASSERT(neurun_sme_chunk(nct, job / row_tiles, &t0, &t1));
    if (!paced) {
        neurun_f16_sme_tiles(g, xt, i0, t0, t1);
        return;
    }

    neurun_f16_sme_pace & p = neurun_f16_pace;
    bool                  sme;
    if (p.sme == 0.0) {
        sme = true;
    } else if (p.neon == 0.0) {
        sme = false;
    } else {
        const bool faster = p.sme <= p.neon;
        sme               = (p.jobs % 128 == 127) ? !faster : faster;
    }
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (sme) {
        neurun_f16_sme_tiles(g, xt, i0, t0, t1);
    } else {
        for (int64_t j = NEURUN_F16_SME_T * t0; j < NEURUN_F16_SME_T * t1; j += neurun_f16_bn) {
            neurun_f16_job(g, i0, i0 + NEURUN_F16_SME_T, j, std::min(j + neurun_f16_bn, NEURUN_F16_SME_T * t1));
        }
    }
    const double ns   = (double) (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start);
    const double rate = ns / ((double) (NEURUN_F16_SME_T * NEURUN_F16_SME_T * (t1 - t0)) * (double) g.k);
    double &     avg  = sme ? p.sme : p.neon;
    avg               = avg == 0.0 ? rate : 0.75 * avg + 0.25 * rate;
    ++p.jobs;
    if (!p.shown && p.jobs >= 256) {
        p.shown = true;
        GGML_LOG_DEBUG("neutts f16 sme: a thread's jobs at %.1f GMAC/s on SME, %.1f on NEON\n", 1.0 / p.sme,
                       1.0 / p.neon);
    }
}

size_t neurun_f16_sme_need(int64_t n, int64_t k) {
    return 64 + sizeof(float) * (size_t) (n / NEURUN_F16_SME_T * NEURUN_F16_SME_T * k);
}

float * neurun_f16_sme_xt_base(const struct ggml_compute_params * params) {
    return (float *) (((uintptr_t) params->wdata + 63) & ~(uintptr_t) 63);
}

bool neurun_f16_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_f16_args & g) {
    const int64_t nct = n / NEURUN_F16_SME_T;
    float *       xt  = neurun_f16_sme_xt_base(params);
    for (int64_t gi = nct * params->ith / params->nth; gi < nct * (params->ith + 1) / params->nth; ++gi) {
        neurun_f16_sme_xt(g, gi, xt + NEURUN_F16_SME_T * g.k * gi);
    }

    int64_t       tail_jobs = 0;
    const int64_t jobs      = neurun_f16_sme_jobs(m, n, &tail_jobs);
    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        neurun_f16_sme_job(g, xt, m, n, job, tail_jobs, true);
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_f16_sme_selftest() {
    constexpr int64_t M   = 32;
    constexpr int64_t N   = 37;
    constexpr int64_t K   = 3 * NEURUN_F16_SME_CHUNK;
    constexpr int64_t LDA = K + 8;
    constexpr int64_t LDB = K + 4;

    uint64_t state = 0x6a09e667f3bcc909ull;
    auto     next  = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t) (state >> 16);
    };

    auto weight = [&next]() -> ggml_fp16_t {
        uint16_t h = (uint16_t) next();
        if ((h & 0x7c00) == 0x7c00) {
            h &= 0xbfff;
        }
        if (next() % 23 == 0) {
            h &= 0x8000;
        }
        ggml_fp16_t r;
        memcpy(&r, &h, sizeof(r));
        return r;
    };

    auto activation = [&next]() -> float {
        const uint32_t r = next();
        if (r % 41 == 0) {
            return (r & 64) ? -0.0f : 0.0f;
        }
        const int   e = (r % 7 == 0) ? (int) (next() % 20) - 150 : (int) (r % 25) - 12;
        const float v = ldexpf(1.0f + (float) (next() >> 9) / 8388608.0f, e);
        return (r & 2) ? -v : v;
    };

    std::vector<ggml_fp16_t> A(M * LDA);
    std::vector<float>       B(N * LDB);
    for (ggml_fp16_t & x : A) {
        x = weight();
    }
    for (float & x : B) {
        x = activation();
    }
    for (int64_t j = 0; j < N; j += 5) {
        for (int64_t e = 0; e < K; e += 3) {
            B[LDB * j + e] = -B[LDB * ((j + 7) % N) + e];
        }
    }

    const ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    std::vector<float>           ref(N * M);
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t i = 0; i < M; ++i) {
            tr->vec_dot((int) K, &ref[M * j + i], 0, A.data() + LDA * i, 0, B.data() + LDB * j, 0, 1);
        }
    }

    std::vector<float>    out(N * M, NAN);
    const neurun_f16_args g   = { K, A.data(), LDA, B.data(), LDB, out.data(), M };
    const int64_t         nct = N / NEURUN_F16_SME_T;
    std::vector<float>    xt_store(NEURUN_F16_SME_T * K * nct + 16);
    float *               xt = (float *) (((uintptr_t) xt_store.data() + 63) & ~(uintptr_t) 63);
    for (int64_t gi = 0; gi < nct; ++gi) {
        neurun_f16_sme_xt(g, gi, xt + NEURUN_F16_SME_T * K * gi);
    }
    int64_t       tail_jobs = 0;
    const int64_t jobs      = neurun_f16_sme_jobs(M, N, &tail_jobs);
    for (int64_t job = 0; job < jobs; ++job) {
        neurun_f16_sme_job(g, xt, M, N, job, tail_jobs, false);
    }
    return memcmp(ref.data(), out.data(), sizeof(float) * ref.size()) == 0;
}

bool neurun_f16_sme_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        int    sme2 = 0;
        size_t size = sizeof(sme2);
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &size, nullptr, 0) != 0 || sme2 == 0) {
            return false;
        }
        const uint64_t words = neurun_f16_sme_words();
        if (words != (uint64_t) NEURUN_F16_SME_T) {
            GGML_LOG_DEBUG("neutts f16: %d-bit SME vectors, not 512: NEON tiles\n", (int) (32 * words));
            return false;
        }
        if (!neurun_f16_sme_selftest()) {
            GGML_LOG_WARN("%s: SME F16 x F32 kernel differs from ggml_vec_dot_f16_f32, using the NEON tiles\n",
                          __func__);
            return false;
        }
        GGML_LOG_DEBUG("neutts f16: SME tiles (FMOPA, tree in ZA) where faster than the NEON tiles\n");
        return true;
    }();
    return enabled;
}

}

#endif

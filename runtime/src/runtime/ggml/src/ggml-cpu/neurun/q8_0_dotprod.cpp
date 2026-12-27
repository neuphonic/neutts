#if NEURUN_Q8_0_DYN

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <arm_neon.h>

namespace {

constexpr int64_t neurun_dyn_max_blocks = 128;
constexpr int64_t neurun_dyn_bm         = 16;
constexpr int64_t neurun_dyn_bn         = 24;

struct neurun_dyn_args {
    int64_t            k;
    const block_q8_0 * A;
    int64_t            lda;
    const block_q8_0 * B;
    int64_t            ldb;
    float *            C;
    int64_t            ldc;
};

inline float neurun_dyn_lane(float32x4_t v, int r) {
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

template <int RN>
inline void neurun_dyn_tile(int64_t k, const block_q8_0 * const * a, const float * dx, const block_q8_0 * const * b,
                            const float * const * dy, float32x4_t (&acc)[RN][4]) {
    for (int j = 0; j < RN; ++j) {
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = vdupq_n_f32(0.0f);
        }
    }
    for (int64_t l = 0; l < k; ++l) {
        int8x16_t xlo[4];
        int8x16_t xhi[4];
        for (int r = 0; r < 4; ++r) {
            xlo[r] = vld1q_s8(a[r][l].qs);
            xhi[r] = vld1q_s8(a[r][l].qs + 16);
        }
        const float32x4_t d = vld1q_f32(dx + 4 * l);
        for (int j = 0; j < RN; ++j) {
            const int8x16_t   ylo = vld1q_s8(b[j][l].qs);
            const int8x16_t   yhi = vld1q_s8(b[j][l].qs + 16);
            const float32x4_t s   = vmulq_n_f32(d, dy[j][l]);
            for (int r = 0; r < 4; ++r) {
                const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), xlo[r], ylo), xhi[r], yhi);
                acc[j][r]         = vmlaq_n_f32(acc[j][r], vcvtq_f32_s32(p), neurun_dyn_lane(s, r));
            }
        }
    }
}

NOINLINE void neurun_dyn_job(const neurun_dyn_args & g, int64_t i0, int64_t i1, int64_t j0, int64_t j1) {
    alignas(16) float dx[neurun_dyn_max_blocks * 4];
    alignas(16) float dyb[neurun_dyn_bn * neurun_dyn_max_blocks];
    const int64_t     k = g.k;

    for (int64_t c = 0; c < j1 - j0; ++c) {
        const block_q8_0 * col = g.B + g.ldb * (j0 + c);
        float *            d   = dyb + k * c;
        for (int64_t l = 0; l < k; ++l) {
            d[l] = GGML_CPU_FP16_TO_FP32(col[l].d);
        }
    }

    for (int64_t ii = i0; ii < i1; ii += 4) {
        const int          rm = static_cast<int>(std::min<int64_t>(4, i1 - ii));
        const block_q8_0 * a[4];
        for (int r = 0; r < 4; ++r) {
            a[r] = g.A + g.lda * (ii + std::min(r, rm - 1));
        }
        for (int64_t l = 0; l < k; ++l) {
            for (int r = 0; r < 4; ++r) {
                dx[4 * l + r] = GGML_CPU_FP16_TO_FP32(a[r][l].d);
            }
        }

        for (int64_t jj = j0; jj < j1; jj += 3) {
            const int          rn = static_cast<int>(std::min<int64_t>(3, j1 - jj));
            const block_q8_0 * b[3];
            const float *      dy[3];
            for (int j = 0; j < 3; ++j) {
                const int64_t c = jj - j0 + std::min(j, rn - 1);
                b[j]            = g.B + g.ldb * (j0 + c);
                dy[j]           = dyb + k * c;
            }
            float32x4_t acc[3][4];
            neurun_dyn_tile<3>(k, a, dx, b, dy, acc);
            for (int j = 0; j < rn; ++j) {
                for (int r = 0; r < rm; ++r) {
                    g.C[g.ldc * (jj + j) + ii + r] = hsum(acc[j][r]);
                }
            }
        }
    }
}

bool neurun_dyn_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_dyn_args & g) {
    const int64_t row_jobs = (m + neurun_dyn_bm - 1) / neurun_dyn_bm;
    const int64_t jobs     = row_jobs * ((n + neurun_dyn_bn - 1) / neurun_dyn_bn);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * neurun_dyn_bm;
        const int64_t j0 = job / row_jobs * neurun_dyn_bn;
        neurun_dyn_job(g, i0, std::min(i0 + neurun_dyn_bm, m), j0, std::min(j0 + neurun_dyn_bn, n));
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_dyn_matches_upstream() {
    constexpr int64_t m = 7, n = 5, k = 9;
    block_q8_0        A[m * k];
    block_q8_0        B[n * k];
    uint32_t          state = 0x2545f491u;
    auto              next  = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    auto fill = [&next](block_q8_0 & blk) {
        const uint32_t sign = (next() & 1u) << 15;
        const uint32_t expo = 7u + next() % 16u;
        blk.d               = static_cast<ggml_half>(sign | (expo << 10) | (next() & 0x3ffu));
        for (int q = 0; q < QK8_0; ++q) {
            blk.qs[q] = static_cast<int8_t>(static_cast<int>(next() & 0xffu) - 128);
        }
    };
    for (auto & blk : A) {
        fill(blk);
    }
    for (auto & blk : B) {
        fill(blk);
    }

    float ref[m * n];
    float got[m * n];
    std::memset(ref, 0, sizeof ref);
    std::memset(got, 0xff, sizeof got);
    tinyBLAS_Q0_ARM<block_q8_0> tb{ k, A, k, B, k, ref, m, 0, 1 };
    tb.matmul(m, n);
    const neurun_dyn_args g = { k, A, k, B, k, got, m };
    neurun_dyn_job(g, 0, m, 0, n);
    return std::memcmp(ref, got, sizeof ref) == 0;
}

bool neurun_dyn_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_dyn_matches_upstream()) {
            GGML_LOG_WARN("neutts: Q8_0 GEMM: the shared-counter kernel differs from tinyBLAS_Q0_ARM on this build; "
                          "using upstream's\n");
            return false;
        }
        GGML_LOG_INFO("neutts: Q8_0 GEMM: shared job counter, 4x3 tiles (bit-identical to tinyBLAS_Q0_ARM)\n");
        return true;
    }();
    return enabled;
}

#if NEURUN_Q8_0_MMLA

bool neurun_mmla_ok(const struct ggml_compute_params * params, int64_t n, const neurun_dyn_args & g);
bool neurun_mmla_enabled();
bool neurun_mmla_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_dyn_args & g);
bool neurun_mmla_f32_ok(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, int64_t lda,
                        const void * B, int64_t ldb);
bool neurun_mmla_quant_enabled();
bool neurun_mmla_gemm_f32(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_dyn_args & g,
                          const float * X, int64_t ldx);

#endif

bool neurun_dyn_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                    int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                    int Ctype) {

    if (Atype == GGML_TYPE_Q8_0 && Btype == GGML_TYPE_Q8_0 && Ctype == GGML_TYPE_F32 && n >= 2 && m >= 1 &&
        k >= 1 && k <= neurun_dyn_max_blocks && neurun_dyn_enabled()) {
        const neurun_dyn_args g = { k, (const block_q8_0 *) A, lda, (const block_q8_0 *) B, ldb, (float *) C, ldc };
#if NEURUN_Q8_0_MMLA
        if (neurun_mmla_ok(params, n, g) && neurun_mmla_enabled()) {
            return neurun_mmla_gemm(params, m, n, g);
        }
#endif
        return neurun_dyn_gemm(params, m, n, g);
    }
    return false;
}

bool neurun_dyn_f32_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                        int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                        int Ctype) {
#if NEURUN_Q8_0_MMLA
    if (Atype == GGML_TYPE_Q8_0 && Btype == GGML_TYPE_F32 && Ctype == GGML_TYPE_F32 &&
        neurun_mmla_f32_ok(params, m, n, k, lda, B, ldb) && neurun_dyn_enabled() && neurun_mmla_enabled() &&
        neurun_mmla_quant_enabled()) {
        const neurun_dyn_args g = { k,  (const block_q8_0 *) A, lda, (const block_q8_0 *) params->wdata,
                                    k,  (float *) C,            ldc };
        return neurun_mmla_gemm_f32(params, m, n, g, (const float *) B, ldb);
    }
#else
    (void) params, (void) m, (void) n, (void) k, (void) A, (void) lda, (void) B, (void) ldb, (void) C, (void) ldc;
    (void) Atype, (void) Btype, (void) Ctype;
#endif
    return false;
}

constexpr int64_t neurun_few_max_cols   = 8;
constexpr int64_t neurun_few_max_blocks = 128;

struct neurun_few_args {
    int64_t            k;
    const block_q8_0 * A;
    int64_t            lda;
    const block_q8_0 * B;
    int64_t            ldb;
    const float *      dB;
    float *            C;
    int64_t            ldc;
    int64_t            n;
};

inline float32x4_t neurun_few_row_scales(const block_q8_0 * const (&a)[4], int64_t l) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    uint16x4_t h = vdup_n_u16(0);
    h            = vld1_lane_u16(reinterpret_cast<const uint16_t *>(&a[0][l].d), h, 0);
    h            = vld1_lane_u16(reinterpret_cast<const uint16_t *>(&a[1][l].d), h, 1);
    h            = vld1_lane_u16(reinterpret_cast<const uint16_t *>(&a[2][l].d), h, 2);
    h            = vld1_lane_u16(reinterpret_cast<const uint16_t *>(&a[3][l].d), h, 3);
    return vcvt_f32_f16(vreinterpret_f16_u16(h));
#else
    return float32x4_t{ GGML_CPU_FP16_TO_FP32(a[0][l].d), GGML_CPU_FP16_TO_FP32(a[1][l].d),
                        GGML_CPU_FP16_TO_FP32(a[2][l].d), GGML_CPU_FP16_TO_FP32(a[3][l].d) };
#endif
}

template <int NC>
inline NEURUN_DOTPROD void neurun_few_tile(const neurun_few_args & g, const block_q8_0 * const (&a)[4], int64_t j0,
                                           float32x4_t (&acc)[NC][4]) {
    const block_q8_0 * b[NC];
    const float *      db[NC];
    for (int j = 0; j < NC; ++j) {
        b[j]  = g.B + g.ldb * (j0 + j);
        db[j] = g.dB + g.k * (j0 + j);
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = vdupq_n_f32(0.0f);
        }
    }
    for (int64_t l = 0; l < g.k; ++l) {
        int8x16_t xlo[4];
        int8x16_t xhi[4];
        for (int r = 0; r < 4; ++r) {
            xlo[r] = vld1q_s8(a[r][l].qs);
            xhi[r] = vld1q_s8(a[r][l].qs + 16);
        }
        const float32x4_t dx = neurun_few_row_scales(a, l);
        for (int j = 0; j < NC; ++j) {
            const int8x16_t   ylo = vld1q_s8(b[j][l].qs);
            const int8x16_t   yhi = vld1q_s8(b[j][l].qs + 16);
            const float32x4_t s   = vmulq_n_f32(dx, db[j][l]);
            for (int r = 0; r < 4; ++r) {
                const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), xlo[r], ylo), xhi[r], yhi);
                acc[j][r]         = vmlaq_n_f32(acc[j][r], vcvtq_f32_s32(p), neurun_dyn_lane(s, r));
            }
        }
    }
}

template <int NC>
inline NEURUN_DOTPROD void neurun_few_cols(const neurun_few_args & g, const block_q8_0 * const (&a)[4], int64_t ii,
                                           int rm, int64_t j0) {
    float32x4_t acc[NC][4];
    neurun_few_tile<NC>(g, a, j0, acc);
    for (int j = 0; j < NC; ++j) {
        for (int r = 0; r < rm; ++r) {
            g.C[g.ldc * (j0 + j) + ii + r] = vaddvq_f32(acc[j][r]);
        }
    }
}

inline NEURUN_DOTPROD void neurun_few_block1(const block_q8_0 * const (&a)[4], const block_q8_0 * y, const float * dy,
                                             int64_t l, float32x4_t (&acc)[4]) {
    const int8x16_t   ylo = vld1q_s8(y[l].qs);
    const int8x16_t   yhi = vld1q_s8(y[l].qs + 16);
    const float32x4_t s   = vmulq_n_f32(neurun_few_row_scales(a, l), dy[l]);
    for (int r = 0; r < 4; ++r) {
        const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a[r][l].qs), ylo), vld1q_s8(a[r][l].qs + 16),
                                      yhi);
        acc[r]            = vmlaq_n_f32(acc[r], vcvtq_f32_s32(p), neurun_dyn_lane(s, r));
    }
}

inline NEURUN_DOTPROD void neurun_few_rows1(const neurun_few_args & g, const block_q8_0 * const (&a)[4], int64_t ii,
                                            int rm) {
    const block_q8_0 * y = g.B;
    float32x4_t        sumv0[4];
    float32x4_t        sumv1[4];
    for (int r = 0; r < 4; ++r) {
        sumv0[r] = vdupq_n_f32(0.0f);
        sumv1[r] = vdupq_n_f32(0.0f);
    }
    int64_t ib = 0;
    for (; ib + 1 < g.k; ib += 2) {
        neurun_few_block1(a, y, g.dB, ib + 0, sumv0);
        neurun_few_block1(a, y, g.dB, ib + 1, sumv1);
    }
    for (int r = 0; r < rm; ++r) {
        float sumf = 0;
        sumf       = vaddvq_f32(sumv0[r]) + vaddvq_f32(sumv1[r]);
        for (int64_t t = ib; t < g.k; ++t) {
            int sumi = 0;

            for (int q = 0; q < QK8_0; q++) {
                sumi += a[r][t].qs[q]*y[t].qs[q];
            }

            sumf += sumi*(GGML_CPU_FP16_TO_FP32(a[r][t].d)*GGML_CPU_FP16_TO_FP32(y[t].d));
        }
        g.C[ii + r] = sumf;
    }
}

NOINLINE NEURUN_DOTPROD void neurun_few_job(const neurun_few_args & g, int64_t i0, int64_t i1) {
    for (int64_t ii = i0; ii < i1; ii += 4) {
        const int          rm = static_cast<int>(std::min<int64_t>(4, i1 - ii));
        const block_q8_0 * a[4];
        for (int r = 0; r < 4; ++r) {
            a[r] = g.A + g.lda * (ii + std::min(r, rm - 1));
        }
        if (g.n == 1) {
            neurun_few_rows1(g, a, ii, rm);
            continue;
        }
        for (int64_t j0 = 0; j0 < g.n; j0 += 4) {
            switch (std::min<int64_t>(4, g.n - j0)) {
                case 4:
                    neurun_few_cols<4>(g, a, ii, rm, j0);
                    break;
                case 3:
                    neurun_few_cols<3>(g, a, ii, rm, j0);
                    break;
                case 2:
                    neurun_few_cols<2>(g, a, ii, rm, j0);
                    break;
                default:
                    neurun_few_cols<1>(g, a, ii, rm, j0);
                    break;
            }
        }
    }
}

bool neurun_few_matches_upstream() {
    constexpr int64_t m = 7, kmax = 9, nmax = neurun_few_max_cols;
    block_q8_0        A[m * kmax];
    block_q8_0        B[nmax * kmax];
    uint32_t          state = 0x510e527fu;
    auto              next  = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    auto fill = [&next](block_q8_0 & blk) {
        const uint32_t sign = (next() & 1u) << 15;
        const uint32_t expo = 7u + next() % 16u;
        blk.d               = static_cast<ggml_half>(sign | (expo << 10) | (next() & 0x3ffu));
        for (int q = 0; q < QK8_0; ++q) {
            blk.qs[q] = static_cast<int8_t>(static_cast<int>(next() & 0xffu) - 128);
        }
    };
    for (auto & blk : A) {
        fill(blk);
    }
    for (auto & blk : B) {
        fill(blk);
    }
    const ggml_vec_dot_t vec_dot = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
    for (const int64_t k : { kmax, kmax - 1 }) {
        float dB[nmax * kmax];
        for (int64_t j = 0; j < nmax; ++j) {
            for (int64_t l = 0; l < k; ++l) {
                dB[k * j + l] = GGML_CPU_FP16_TO_FP32(B[kmax * j + l].d);
            }
        }
        for (const int64_t n : { 1, 2, 3, 5, 8 }) {
            float ref[m * nmax];
            float got[m * nmax];
            std::memset(ref, 0, sizeof ref);
            std::memset(got, 0xff, sizeof got);
            if (n == 1) {
                for (int64_t r = 0; r < m; ++r) {
                    vec_dot(static_cast<int>(QK8_0 * k), &ref[r], 0, A + kmax * r, 0, B, 0, 1);
                }
            } else {
                tinyBLAS_Q0_ARM<block_q8_0> tb{ k, A, kmax, B, kmax, ref, m, 0, 1 };
                tb.matmul(m, n);
            }
            const neurun_few_args g = { k, A, kmax, B, kmax, dB, got, m, n };
            neurun_few_job(g, 0, m);
            if (std::memcmp(ref, got, sizeof(float) * m * n) != 0) {
                return false;
            }
        }
    }
    return true;
}

bool neurun_few_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_few_matches_upstream()) {
            GGML_LOG_WARN("neutts: Q8_0 few-column products: the kernel differs from ggml_vec_dot_q8_0_q8_0 or "
                          "tinyBLAS_Q0_ARM on this build; using upstream's path\n");
            return false;
        }
        GGML_LOG_INFO("neutts: Q8_0 products of up to 8 columns: rows from the job counter, each weight read once "
                      "(bit-identical to ggml_vec_dot_q8_0_q8_0 and tinyBLAS_Q0_ARM)\n");
        return true;
    }();
    return enabled;
}

constexpr int neurun_few_max_threads = 16;
constexpr int neurun_few_n_counters  = 32;

struct alignas(64) neurun_few_seq {
    uint32_t n = 0;
};

struct neurun_few_counter {
    alignas(64) std::atomic<uint64_t> key{ 0 };
    alignas(64) std::atomic<uint64_t> next{ 0 };
    neurun_few_seq seq[neurun_few_max_threads];
};

neurun_few_counter neurun_few_counters[neurun_few_n_counters];

neurun_few_counter * neurun_few_counter_for(const void * pool, int nth) {
    const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pool)) | (static_cast<uint64_t>(nth) << 56);
    if (pool == nullptr || nth < 2 || nth > neurun_few_max_threads ||
        (reinterpret_cast<uintptr_t>(pool) >> 56) != 0) {
        return nullptr;
    }
    for (neurun_few_counter & c : neurun_few_counters) {
        uint64_t k = c.key.load(std::memory_order_acquire);
        if (k == 0 && c.key.compare_exchange_strong(k, key, std::memory_order_acq_rel)) {
            return &c;
        }
        if (k == key) {
            return &c;
        }
    }
    return nullptr;
}

int64_t neurun_few_next(neurun_few_counter * c, uint32_t p, int64_t jobs) {
    uint64_t cur = c->next.load(std::memory_order_relaxed);
    for (;;) {
        const int32_t ahead = static_cast<int32_t>(static_cast<uint32_t>(cur >> 32) - p);
        if (ahead > 0) {
            return -1;
        }
        const int64_t job = ahead < 0 ? 0 : static_cast<int64_t>(static_cast<uint32_t>(cur));
        if (job >= jobs) {
            return -1;
        }
        const uint64_t want = (static_cast<uint64_t>(p) << 32) | static_cast<uint64_t>(job + 1);
        if (c->next.compare_exchange_weak(cur, want, std::memory_order_relaxed)) {
            return job;
        }
    }
}

bool neurun_few_ok(int64_t n, int64_t k, int64_t lda, int64_t ldx) {
    return n >= 1 && n <= neurun_few_max_cols && k >= 1 && k <= neurun_few_max_blocks && lda >= k && ldx >= QK8_0 * k;
}

bool neurun_few_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const block_q8_0 * A,
                     int64_t lda, const float * X, int64_t ldx, float * C, int64_t ldc) {
    static const ggml_from_float_t from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const int                      ith        = params->ith;
    const int                      nth        = params->nth;

    alignas(16) block_q8_0 Bq[neurun_few_max_cols * neurun_few_max_blocks];
    alignas(16) float      dB[neurun_few_max_cols * neurun_few_max_blocks];
    const neurun_few_args  g     = { k, A, lda, Bq, k, dB, C, ldc, n };
    bool                   ready = false;
    auto                   rows  = [&](int64_t i0, int64_t i1) {
        if (!ready) {
            for (int64_t j = 0; j < n; ++j) {
                from_float(X + ldx * j, Bq + k * j, QK8_0 * k);
                for (int64_t l = 0; l < k; ++l) {
                    dB[k * j + l] = GGML_CPU_FP16_TO_FP32(Bq[k * j + l].d);
                }
            }
            ready = true;
        }
        neurun_few_job(g, i0, i1);
    };

    const int64_t        run  = std::max<int64_t>(16, (m / ((nth <= 2 ? 1 : 2) * nth) + 3) / 4 * 4);
    const int64_t        jobs = (m + run - 1) / run;
    neurun_few_counter * c    = neurun_few_counter_for(params->threadpool, nth);
    if (c != nullptr) {
        const uint32_t p = ++c->seq[ith].n;
        for (int64_t job; (job = neurun_few_next(c, p, jobs)) >= 0;) {
            rows(job * run, std::min(m, (job + 1) * run));
        }
    } else {
        for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
            rows(job * run, std::min(m, (job + 1) * run));
        }
    }
    return true;
}

#if NEURUN_Q8_0_SME

bool neurun_q8_sme_few_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                           const block_q8_0 * A, int64_t lda, const float * X, int64_t ldx, float * C, int64_t ldc);
#endif

bool neurun_few_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                    int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype, int Ctype) {
    if (Atype == GGML_TYPE_Q8_0 && Btype == GGML_TYPE_F32 && Ctype == GGML_TYPE_F32 && m >= 1 &&
        neurun_few_ok(n, k, lda, ldb) && neurun_few_enabled()) {
#if NEURUN_Q8_0_SME
        if (neurun_q8_sme_few_try(params, m, n, k, static_cast<const block_q8_0 *>(A), lda,
                                  static_cast<const float *>(B), ldb, static_cast<float *>(C), ldc)) {
            return true;
        }
#endif
        return neurun_few_gemm(params, m, n, k, static_cast<const block_q8_0 *>(A), lda, static_cast<const float *>(B),
                               ldb, static_cast<float *>(C), ldc);
    }
    return false;
}

}

#endif

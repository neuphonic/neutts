#if NEURUN_Q8_0_SDOT

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct neurun_f32_args {
    int64_t       k;
    const float * A;
    int64_t       lda;
    const float * B;
    int64_t       ldb;
    float *       C;
    int64_t       ldc;
};

constexpr int     NEURUN_F32_RN = 6;
constexpr int64_t NEURUN_F32_BM = 16;
constexpr int64_t NEURUN_F32_BN = 72;
constexpr int64_t NEURUN_F32_KC = 256;
constexpr int64_t NEURUN_F32_TM = NEURUN_F32_BM / 4;
constexpr int64_t NEURUN_F32_TN = NEURUN_F32_BN / NEURUN_F32_RN;

bool neurun_f32_selftest();

bool neurun_f32_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        if (env != nullptr && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        if (!neurun_f32_selftest()) {
            GGML_LOG_WARN("%s: blocked F32 kernel differs from tinyBLAS's arithmetic, using tinyBLAS\n", __func__);
            return false;
        }
        return true;
    }();
    return enabled;
}

template <int RN, bool SRC_A, bool SRC_B>
inline void neurun_f32_tile(const float * const (&a)[4], float * __restrict__ apk,
                            const float * const (&b)[NEURUN_F32_RN], float * __restrict__ bpk, int64_t ns,
                            float32x4_t * __restrict__ acc, bool first, bool last, float * __restrict__ c,
                            int64_t ldc) {
    if (SRC_A || SRC_B) {

        for (int q = 0; q < 4; ++q) {
            if (SRC_A) {
                for (int i = 0; i < 4; ++i) {
                    __builtin_prefetch(a[i] + 16 * q, 0, 3);
                }
            }
            if (SRC_B) {
                for (int j = 0; j < RN; ++j) {
                    __builtin_prefetch(b[j] + 16 * q, 0, 3);
                }
            }
        }
    }

    float32x4_t cv[RN][4];
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < 4; ++i) {
            cv[j][i] = first ? vdupq_n_f32(0.0f) : acc[4 * j + i];
        }
    }

    for (int64_t s = 0; s < ns; ++s) {
        if ((SRC_A || SRC_B) && (s & 3) == 0) {
            if (SRC_A) {
                for (int i = 0; i < 4; ++i) {
                    __builtin_prefetch(a[i] + 4 * s + 64, 0, 3);
                }
            }
            if (SRC_B) {
                for (int j = 0; j < RN; ++j) {
                    __builtin_prefetch(b[j] + 4 * s + 64, 0, 3);
                }
            }
        }
        float32x4_t av[4];
        for (int i = 0; i < 4; ++i) {
            if (SRC_A) {
                av[i] = vld1q_f32(a[i] + 4 * s);
                vst1q_f32(apk + 16 * s + 4 * i, av[i]);
            } else {
                av[i] = vld1q_f32(apk + 16 * s + 4 * i);
            }
        }
        for (int j = 0; j < RN; ++j) {
            float32x4_t bv;
            if (SRC_B) {
                bv = vld1q_f32(b[j] + 4 * s);
                vst1q_f32(bpk + 4 * (RN * s + j), bv);
            } else {
                bv = vld1q_f32(bpk + 4 * (RN * s + j));
            }
            for (int i = 0; i < 4; ++i) {
                cv[j][i] = vfmaq_f32(cv[j][i], bv, av[i]);
            }
        }
    }

    if (last) {
        for (int j = 0; j < RN; ++j) {
            for (int i = 0; i < 4; ++i) {
                c[ldc * j + i] = vaddvq_f32(cv[j][i]);
            }
        }
    } else {
        for (int j = 0; j < RN; ++j) {
            for (int i = 0; i < 4; ++i) {
                acc[4 * j + i] = cv[j][i];
            }
        }
    }
}

template <int RN>
inline void neurun_f32_tile_any(bool src_a, bool src_b, const float * const (&a)[4], float * apk,
                                const float * const (&b)[NEURUN_F32_RN], float * bpk, int64_t ns, float32x4_t * acc,
                                bool first, bool last, float * c, int64_t ldc) {
    if (src_a) {
        if (src_b) {
            neurun_f32_tile<RN, true, true>(a, apk, b, bpk, ns, acc, first, last, c, ldc);
        } else {
            neurun_f32_tile<RN, true, false>(a, apk, b, bpk, ns, acc, first, last, c, ldc);
        }
    } else {
        if (src_b) {
            neurun_f32_tile<RN, false, true>(a, apk, b, bpk, ns, acc, first, last, c, ldc);
        } else {
            neurun_f32_tile<RN, false, false>(a, apk, b, bpk, ns, acc, first, last, c, ldc);
        }
    }
}

NOINLINE void neurun_f32_job(const neurun_f32_args & g, int64_t i0, int64_t i1, int64_t j0, int64_t j1) {
    alignas(64) float       apk[NEURUN_F32_TM][NEURUN_F32_KC * 4];
    alignas(64) float       bpk[NEURUN_F32_KC * NEURUN_F32_RN];
    alignas(64) float32x4_t acc[NEURUN_F32_TN][NEURUN_F32_TM][4 * NEURUN_F32_RN];

    const int64_t tm = (i1 - i0) / 4;
    const int64_t tn = (j1 - j0 + NEURUN_F32_RN - 1) / NEURUN_F32_RN;

    for (int64_t l0 = 0; l0 < g.k; l0 += NEURUN_F32_KC) {
        const int64_t ns    = std::min(NEURUN_F32_KC, g.k - l0) / 4;
        const bool    first = l0 == 0;
        const bool    last  = l0 + NEURUN_F32_KC >= g.k;
        for (int64_t jt = 0; jt < tn; ++jt) {
            const int64_t jj = j0 + NEURUN_F32_RN * jt;
            const int     rn = (int) std::min<int64_t>(NEURUN_F32_RN, j1 - jj);
            const float * b[NEURUN_F32_RN];
            for (int j = 0; j < NEURUN_F32_RN; ++j) {
                b[j] = g.B + g.ldb * (jj + std::min(j, rn - 1)) + l0;
            }
            for (int64_t it = 0; it < tm; ++it) {
                const int64_t ii = i0 + 4 * it;
                const float * a[4];
                for (int i = 0; i < 4; ++i) {
                    a[i] = g.A + g.lda * (ii + i) + l0;
                }
                const bool    src_a = jt == 0;
                const bool    src_b = it == 0;
                float *       c     = g.C + g.ldc * jj + ii;
                float32x4_t * tacc  = acc[jt][it];
                switch (rn) {
                    case 6: neurun_f32_tile_any<6>(src_a, src_b, a, apk[it], b, bpk, ns, tacc, first, last, c, g.ldc); break;
                    case 5: neurun_f32_tile_any<5>(src_a, src_b, a, apk[it], b, bpk, ns, tacc, first, last, c, g.ldc); break;
                    case 4: neurun_f32_tile_any<4>(src_a, src_b, a, apk[it], b, bpk, ns, tacc, first, last, c, g.ldc); break;
                    case 3: neurun_f32_tile_any<3>(src_a, src_b, a, apk[it], b, bpk, ns, tacc, first, last, c, g.ldc); break;
                    case 2: neurun_f32_tile_any<2>(src_a, src_b, a, apk[it], b, bpk, ns, tacc, first, last, c, g.ldc); break;
                    default: neurun_f32_tile_any<1>(src_a, src_b, a, apk[it], b, bpk, ns, tacc, first, last, c, g.ldc); break;
                }
            }
        }
    }
}

bool neurun_f32_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_f32_args & g) {
    const int64_t row_jobs = (m + NEURUN_F32_BM - 1) / NEURUN_F32_BM;
    const int64_t jobs     = row_jobs * ((n + NEURUN_F32_BN - 1) / NEURUN_F32_BN);

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * NEURUN_F32_BM;
        const int64_t j0 = job / row_jobs * NEURUN_F32_BN;
        neurun_f32_job(g, i0, std::min(i0 + NEURUN_F32_BM, m), j0, std::min(j0 + NEURUN_F32_BN, n));
    }

    ggml_barrier(params->threadpool);
    return true;
}

bool neurun_f32_selftest() {
    constexpr int64_t M = 20;
    constexpr int64_t N = 93;
    constexpr int64_t K = 2 * NEURUN_F32_KC + 8;
    constexpr int64_t LDA = K + 4;
    constexpr int64_t LDB = K + 12;

    uint64_t state = 0x2545f4914f6cdd1dull;
    auto     next  = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t) (state >> 16);
    };

    auto value = [&next]() -> float {
        const uint32_t r = next();
        if (r % 61 == 0) {
            return 0.0f;
        }
        const float mant = 1.0f + (float) (r >> 9 & 0x7fff) / 32768.0f;
        const float v    = ldexpf(mant, (int) (next() % 49) - 24);
        return (r & 1) ? -v : v;
    };

    std::vector<float> A(M * LDA);
    std::vector<float> B(N * LDB);
    for (float & x : A) {
        x = value();
    }
    for (float & x : B) {
        x = value();
    }

    std::vector<float> ref(N * M);
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t i = 0; i < M; ++i) {
            float32x4_t cv = vdupq_n_f32(0.0f);
            for (int64_t l = 0; l + 4 <= K; l += 4) {
                cv = vfmaq_f32(cv, vld1q_f32(B.data() + LDB * j + l), vld1q_f32(A.data() + LDA * i + l));
            }
            ref[M * j + i] = vaddvq_f32(cv);
        }
    }

    std::vector<float>    out(N * M, NAN);
    const neurun_f32_args g        = { K, A.data(), LDA, B.data(), LDB, out.data(), M };
    const int64_t         cuts[]   = { 0, 72, 77, 81, 84, 86, 87, 93 };
    const int64_t         rcuts[]  = { 0, 16, 20 };
    for (int r = 0; r + 1 < (int) (sizeof(rcuts) / sizeof(rcuts[0])); ++r) {
        for (int q = 0; q + 1 < (int) (sizeof(cuts) / sizeof(cuts[0])); ++q) {
            neurun_f32_job(g, rcuts[r], rcuts[r + 1], cuts[q], cuts[q + 1]);
        }
    }
    return memcmp(ref.data(), out.data(), sizeof(float) * ref.size()) == 0;
}

bool neurun_f32_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                    int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                    int Ctype) {

    if (Atype == GGML_TYPE_F32 && Btype == GGML_TYPE_F32 && Ctype == GGML_TYPE_F32 && n >= 4 && k >= 4 &&
        k % 4 == 0 && m % 4 == 0 && neurun_f32_enabled()) {
        const neurun_f32_args g = { k, (const float *) A, lda, (const float *) B, ldb, (float *) C, ldc };
        return neurun_f32_gemm(params, m, n, g);
    }
    return false;
}

}

#endif

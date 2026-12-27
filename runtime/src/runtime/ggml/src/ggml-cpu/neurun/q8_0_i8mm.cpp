#if NEURUN_Q8_0_MMLA

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#endif

namespace {

#define NEURUN_I8MM __attribute__((target("i8mm")))

constexpr int64_t neurun_mmla_db_cap = 1536;

inline int64_t neurun_mmla_bn(int64_t k) {
    return k <= 32 ? 48 : 24;
}

#if NEURUN_Q8_0_SME

constexpr int64_t neurun_q8_sme_blk = 576;
bool              neurun_q8_sme_enabled();
void neurun_q8_sme_job(const neurun_dyn_args & g, const float32x4_t * wt, bool mapped, const float32x4_t * db,
                       const uint8_t * few, int64_t i0, int64_t i1, int64_t j0, int64_t j1, const uint8_t * acts);
#endif

struct neurun_q8_copies {
    char            magic[8];
    int64_t         rows;
    int64_t         blocks;
    const uint8_t * tiles;
    const uint8_t * sme;
    int64_t         flags;
};

constexpr char neurun_q8_copies_magic[8] = { 'N', 'R', 'Q', '8', 'C', 'P', 'Y', '1' };

extern "C" const struct ggml_tensor * neurun_current_node(void);

const neurun_q8_copies * neurun_q8_copies_of(const void * A, int64_t m, int64_t k, int64_t lda) {
    const ggml_tensor *      node = neurun_current_node();
    const ggml_tensor *      wt   = node != nullptr && node->op == GGML_OP_MUL_MAT ? node->src[0] : nullptr;
    const neurun_q8_copies * L    = wt != nullptr ? static_cast<const neurun_q8_copies *>(wt->extra) : nullptr;
    if (L == nullptr || std::memcmp(L->magic, neurun_q8_copies_magic, sizeof L->magic) != 0 || wt->data != A ||
        wt->type != GGML_TYPE_Q8_0 || L->rows != m || L->blocks != k || lda != k) {
        return nullptr;
    }
    return L;
}

bool neurun_cpu_has_i8mm() {
#if defined(__APPLE__)
    int    v   = 0;
    size_t len = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &len, nullptr, 0) == 0 && v != 0;
#else
    return (getauxval(AT_HWCAP2) & (1ul << 13)) != 0;
#endif
}

inline void neurun_mmla_pack(const int8_t * u, const int8_t * v, int8x16_t (&op)[4]) {
    const int32x4_t ulo = vreinterpretq_s32_s8(vld1q_s8(u));
    const int32x4_t uhi = vreinterpretq_s32_s8(vld1q_s8(u + 16));
    const int32x4_t vlo = vreinterpretq_s32_s8(vld1q_s8(v));
    const int32x4_t vhi = vreinterpretq_s32_s8(vld1q_s8(v + 16));
    const int64x2_t ua  = vreinterpretq_s64_s32(vzip1q_s32(ulo, uhi));
    const int64x2_t ub  = vreinterpretq_s64_s32(vzip2q_s32(ulo, uhi));
    const int64x2_t va  = vreinterpretq_s64_s32(vzip1q_s32(vlo, vhi));
    const int64x2_t vb  = vreinterpretq_s64_s32(vzip2q_s32(vlo, vhi));
    op[0]               = vreinterpretq_s8_s64(vzip1q_s64(ua, va));
    op[1]               = vreinterpretq_s8_s64(vzip2q_s64(ua, va));
    op[2]               = vreinterpretq_s8_s64(vzip1q_s64(ub, vb));
    op[3]               = vreinterpretq_s8_s64(vzip2q_s64(ub, vb));
}

void neurun_mmla_pack_columns(block_q8_0 * B, int64_t ldb, int64_t k, int64_t n, int64_t p0, int64_t p1,
                              bool odd_last) {
    for (int64_t p = p0; p < p1; ++p) {
        block_q8_0 * cu = B + ldb * (2 * p);
        block_q8_0 * cv = B + ldb * (2 * p + 1);
        for (int64_t l = 0; l < k; ++l) {
            int8x16_t op[4];
            neurun_mmla_pack(cu[l].qs, cv[l].qs, op);
            vst1q_s8(cu[l].qs, op[0]);
            vst1q_s8(cu[l].qs + 16, op[1]);
            vst1q_s8(cv[l].qs, op[2]);
            vst1q_s8(cv[l].qs + 16, op[3]);
        }
    }
    if (odd_last) {
        block_q8_0 * c = B + ldb * (n - 1);
        for (int64_t l = 0; l < k; ++l) {
            const int32x4_t lo = vreinterpretq_s32_s8(vld1q_s8(c[l].qs));
            const int32x4_t hi = vreinterpretq_s32_s8(vld1q_s8(c[l].qs + 16));
            vst1q_s8(c[l].qs, vreinterpretq_s8_s32(vzip1q_s32(lo, hi)));
            vst1q_s8(c[l].qs + 16, vreinterpretq_s8_s32(vzip2q_s32(lo, hi)));
        }
    }
}

template <int NP, bool HALF>
inline NEURUN_I8MM void neurun_mmla_tile(int64_t k, const int8x16_t * za, const float32x4_t * da,
                                         const block_q8_0 * const (&col)[2][2], const float32x4_t * const (&db)[2],
                                         float32x4_t (&acc)[2][2][4]) {
    for (int q = 0; q < 2; ++q) {
        for (int p = 0; p < NP; ++p) {
            for (int i = 0; i < 4; ++i) {
                acc[q][p][i] = vdupq_n_f32(0.0f);
            }
        }
    }
    for (int64_t l = 0; l < k; ++l) {
        float32x4_t s[2][NP];
        for (int q = 0; q < 2; ++q) {
            const float32x4_t sa = da[2 * l + q];
            for (int p = 0; p < NP; ++p) {
                s[q][p] = vmulq_f32(sa, db[p][l]);
            }
        }
        for (int i = 0; i < 4; ++i) {
            const int8x16_t a[2] = { za[8 * l + 2 * i], za[8 * l + 2 * i + 1] };
            int8x16_t       b[NP];
            for (int p = 0; p < NP; ++p) {
                if (HALF && p == NP - 1) {
                    b[p] = vreinterpretq_s8_s64(
                        vld1q_dup_s64(reinterpret_cast<const int64_t *>(col[p][0][l].qs + 8 * i)));
                } else {
                    b[p] = vld1q_s8(col[p][i >> 1][l].qs + 16 * (i & 1));
                }
            }
            for (int q = 0; q < 2; ++q) {
                for (int p = 0; p < NP; ++p) {
                    const int32x4_t r = vmmlaq_s32(vdupq_n_s32(0), a[q], b[p]);
                    acc[q][p][i]      = vmlaq_f32(acc[q][p][i], vcvtq_f32_s32(r), s[q][p]);
                }
            }
        }
    }
}

#define NEURUN_MMLA_LANE(A0, A1, B0, B1, I0, I1, I2, I3)                \
    "movi v28.2d, #0\n smmla v28.4s, " A0 ".16b, " B0 ".16b\n"          \
    "movi v29.2d, #0\n smmla v29.4s, " A0 ".16b, " B1 ".16b\n"          \
    "movi v30.2d, #0\n smmla v30.4s, " A1 ".16b, " B0 ".16b\n"          \
    "movi v31.2d, #0\n smmla v31.4s, " A1 ".16b, " B1 ".16b\n"          \
    "scvtf v28.4s, v28.4s\n fmla " I0 ".4s, v28.4s, v16.4s\n"           \
    "scvtf v29.4s, v29.4s\n fmla " I1 ".4s, v29.4s, v17.4s\n"           \
    "scvtf v30.4s, v30.4s\n fmla " I2 ".4s, v30.4s, v18.4s\n"           \
    "scvtf v31.4s, v31.4s\n fmla " I3 ".4s, v31.4s, v19.4s\n"

inline NEURUN_I8MM void neurun_mmla_tile4_asm(int64_t k, const int8x16_t * za, const float32x4_t * da,
                                              const block_q8_0 * const (&col)[2][2],
                                              const float32x4_t * const (&db)[2], float32x4_t (&acc)[2][2][4]) {
    const int8_t *      p00 = col[0][0]->qs;
    const int8_t *      p01 = col[0][1]->qs;
    const int8_t *      p10 = col[1][0]->qs;
    const int8_t *      p11 = col[1][1]->qs;
    const float32x4_t * d0  = db[0];
    const float32x4_t * d1  = db[1];
    const int64_t       bs  = sizeof(block_q8_0);
    int64_t             n   = k;
    __asm__ volatile(
        ".arch_extension i8mm\n"
        "movi v0.2d, #0\n movi v1.2d, #0\n movi v2.2d, #0\n movi v3.2d, #0\n"
        "movi v4.2d, #0\n movi v5.2d, #0\n movi v6.2d, #0\n movi v7.2d, #0\n"
        "movi v8.2d, #0\n movi v9.2d, #0\n movi v10.2d, #0\n movi v11.2d, #0\n"
        "movi v12.2d, #0\n movi v13.2d, #0\n movi v14.2d, #0\n movi v15.2d, #0\n"
        "1:\n"
        "ldp q20, q21, [%[da]], #32\n"
        "ldr q22, [%[d0]], #16\n"
        "ldr q23, [%[d1]], #16\n"
        "fmul v16.4s, v20.4s, v22.4s\n"
        "fmul v17.4s, v20.4s, v23.4s\n"
        "fmul v18.4s, v21.4s, v22.4s\n"
        "fmul v19.4s, v21.4s, v23.4s\n"
        "ld1 {v24.16b, v25.16b}, [%[p00]], %[bs]\n"
        "ld1 {v26.16b, v27.16b}, [%[p10]], %[bs]\n"
        "ldp q20, q21, [%[za]], #32\n"
        "ldp q22, q23, [%[za]], #32\n"
        NEURUN_MMLA_LANE("v20", "v21", "v24", "v26", "v0", "v4", "v8", "v12")
        NEURUN_MMLA_LANE("v22", "v23", "v25", "v27", "v1", "v5", "v9", "v13")
        "ld1 {v24.16b, v25.16b}, [%[p01]], %[bs]\n"
        "ld1 {v26.16b, v27.16b}, [%[p11]], %[bs]\n"
        "ldp q20, q21, [%[za]], #32\n"
        "ldp q22, q23, [%[za]], #32\n"
        NEURUN_MMLA_LANE("v20", "v21", "v24", "v26", "v2", "v6", "v10", "v14")
        NEURUN_MMLA_LANE("v22", "v23", "v25", "v27", "v3", "v7", "v11", "v15")
        "subs %[n], %[n], #1\n"
        "b.ne 1b\n"
        "stp q0, q1, [%[out]]\n stp q2, q3, [%[out], #32]\n"
        "stp q4, q5, [%[out], #64]\n stp q6, q7, [%[out], #96]\n"
        "stp q8, q9, [%[out], #128]\n stp q10, q11, [%[out], #160]\n"
        "stp q12, q13, [%[out], #192]\n stp q14, q15, [%[out], #224]\n"
        : [n] "+r"(n), [za] "+r"(za), [da] "+r"(da), [d0] "+r"(d0), [d1] "+r"(d1), [p00] "+r"(p00), [p01] "+r"(p01),
          [p10] "+r"(p10), [p11] "+r"(p11)
        : [bs] "r"(bs), [out] "r"(&acc[0][0][0])
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
          "v31");
}

#undef NEURUN_MMLA_LANE

bool neurun_mmla_asm = false;

inline void neurun_mmla_pack_rows(const neurun_dyn_args & g, int64_t ii, int64_t i1, int8x16_t * za,
                                  float32x4_t * da) {
    const int          rm = static_cast<int>(std::min<int64_t>(4, i1 - ii));
    const block_q8_0 * a[4];
    for (int r = 0; r < 4; ++r) {
        a[r] = g.A + g.lda * (ii + std::min(r, rm - 1));
    }
    for (int64_t l = 0; l < g.k; ++l) {
        int8x16_t op0[4];
        int8x16_t op1[4];
        neurun_mmla_pack(a[0][l].qs, a[1][l].qs, op0);
        neurun_mmla_pack(a[2][l].qs, a[3][l].qs, op1);
        for (int i = 0; i < 4; ++i) {
            za[8 * l + 2 * i]     = op0[i];
            za[8 * l + 2 * i + 1] = op1[i];
        }
        const float d0 = GGML_CPU_FP16_TO_FP32(a[0][l].d);
        const float d1 = GGML_CPU_FP16_TO_FP32(a[1][l].d);
        const float d2 = GGML_CPU_FP16_TO_FP32(a[2][l].d);
        const float d3 = GGML_CPU_FP16_TO_FP32(a[3][l].d);
        da[2 * l]      = float32x4_t{ d0, d0, d1, d1 };
        da[2 * l + 1]  = float32x4_t{ d2, d2, d3, d3 };
    }
}

inline void neurun_mmla_pack_scales(const neurun_dyn_args & g, int64_t j0, int64_t j1, int64_t p0, int64_t p1,
                                    float32x4_t * db) {
    const int64_t k = g.k;
    for (int64_t p = p0; p < p1; ++p) {
        const block_q8_0 * c0 = g.B + g.ldb * (j0 + 2 * p);
        const block_q8_0 * c1 = g.B + g.ldb * std::min(j0 + 2 * p + 1, j1 - 1);
        for (int64_t l = 0; l < k; ++l) {
            const float d0 = GGML_CPU_FP16_TO_FP32(c0[l].d);
            const float d1 = GGML_CPU_FP16_TO_FP32(c1[l].d);
            db[k * p + l]  = float32x4_t{ d0, d1, d0, d1 };
        }
    }
}

NEURUN_I8MM void neurun_mmla_cols(const neurun_dyn_args & g, int64_t ii, int rm, const int8x16_t * za,
                                  const float32x4_t * da, const float32x4_t * db, int64_t j0, int64_t j1) {
    const int64_t k  = g.k;
    const int64_t np = (j1 - j0 + 1) / 2;
    {
        for (int64_t jj = j0; jj < j1; jj += 4) {
            const int64_t      rc = std::min<int64_t>(4, j1 - jj);
            const int64_t      p  = (jj - j0) / 2;
            const block_q8_0 * col[2][2];
            const float32x4_t * dbp[2] = { db + k * p, db + k * std::min(p + 1, np - 1) };
            for (int t = 0; t < 2; ++t) {
                const int64_t c0 = std::min(jj + 2 * t, j1 - 1);
                const int64_t c1 = std::min(jj + 2 * t + 1, j1 - 1);
                col[t][0]        = g.B + g.ldb * c0;
                col[t][1]        = g.B + g.ldb * c1;
            }
            float32x4_t acc[2][2][4];
            switch (rc) {
                case 4:
                    if (neurun_mmla_asm) {
                        neurun_mmla_tile4_asm(k, za, da, col, dbp, acc);
                    } else {
                        neurun_mmla_tile<2, false>(k, za, da, col, dbp, acc);
                    }
                    break;
                case 3:
                    neurun_mmla_tile<2, true>(k, za, da, col, dbp, acc);
                    break;
                case 2:
                    neurun_mmla_tile<1, false>(k, za, da, col, dbp, acc);
                    break;
                default:
                    neurun_mmla_tile<1, true>(k, za, da, col, dbp, acc);
                    break;
            }
            const int np_tile = static_cast<int>((rc + 1) / 2);
            for (int t = 0; t < np_tile; ++t) {
                float32x4_t o[2];
                for (int q = 0; q < 2; ++q) {
                    o[q] = vaddq_f32(vaddq_f32(acc[q][t][0], acc[q][t][1]), vaddq_f32(acc[q][t][2], acc[q][t][3]));
                }
                const float32x4_t cv[2] = { vuzp1q_f32(o[0], o[1]), vuzp2q_f32(o[0], o[1]) };
                const int         nc    = static_cast<int>(std::min<int64_t>(2, rc - 2 * t));
                for (int c = 0; c < nc; ++c) {
                    float * dst = g.C + g.ldc * (jj + 2 * t + c) + ii;
                    if (rm == 4) {
                        vst1q_f32(dst, cv[c]);
                    } else {
                        float lanes[4];
                        vst1q_f32(lanes, cv[c]);
                        for (int r = 0; r < rm; ++r) {
                            dst[r] = lanes[r];
                        }
                    }
                }
            }
        }
    }
}

NOINLINE NEURUN_I8MM void neurun_mmla_job(const neurun_dyn_args & g, int64_t i0, int64_t i1, int64_t j0,
                                          int64_t j1) {
    alignas(16) int8x16_t   za[neurun_dyn_max_blocks * 8];
    alignas(16) float32x4_t da[neurun_dyn_max_blocks * 2];
    alignas(16) float32x4_t db[neurun_mmla_db_cap];
    neurun_mmla_pack_scales(g, j0, j1, 0, (j1 - j0 + 1) / 2, db);
    for (int64_t ii = i0; ii < i1; ii += 4) {
        neurun_mmla_pack_rows(g, ii, i1, za, da);
        neurun_mmla_cols(g, ii, static_cast<int>(std::min<int64_t>(4, i1 - ii)), za, da, db, j0, j1);
    }
}

inline int64_t neurun_mmla_packed_vectors(int64_t m, int64_t n, int64_t k) {
    return k * (10 * ((m + 3) / 4) + (n + 1) / 2);
}

inline void neurun_mmla_prefetch_rows(const float32x4_t * wt, int64_t k, int64_t i0, int64_t i1) {
    const char * p = reinterpret_cast<const char *>(wt + k * 10 * (i0 / 4));
    const char * e = reinterpret_cast<const char *>(wt + k * 10 * ((i1 + 3) / 4));
    for (; p < e; p += 128) {
        __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(p));
    }
}

NOINLINE NEURUN_I8MM void neurun_mmla_job_packed(const neurun_dyn_args & g, const float32x4_t * wt,
                                                 const float32x4_t * db, int64_t i0, int64_t i1, int64_t j0,
                                                 int64_t j1) {
    const int64_t k  = g.k;
    const int64_t bh = neurun_mmla_bn(k);
    for (int64_t jh = j0; jh < j1; jh += bh) {
        const float32x4_t * dbj = db + k * (jh / 2);
        for (int64_t ii = i0; ii < i1; ii += 4) {
            const float32x4_t * t = wt + k * 10 * (ii / 4);
            neurun_mmla_cols(g, ii, static_cast<int>(std::min<int64_t>(4, i1 - ii)),
                             reinterpret_cast<const int8x16_t *>(t), t + 8 * k, dbj, jh, std::min(j1, jh + bh));
        }
    }
}

void neurun_mmla_pack_product(const neurun_dyn_args & g, int64_t m, int64_t n, int64_t t0, int64_t t1, int64_t p0,
                              int64_t p1, float32x4_t * pk) {
    const int64_t k = g.k;
    for (int64_t t = t0; t < t1; ++t) {
        float32x4_t * tile = pk + k * 10 * t;
        neurun_mmla_pack_rows(g, 4 * t, m, reinterpret_cast<int8x16_t *>(tile), tile + 8 * k);
    }
    neurun_mmla_pack_scales(g, 0, n, p0, p1, pk + k * 10 * ((m + 3) / 4));
}

constexpr size_t neurun_mmla_scratch_cap = size_t(32) << 20;

struct neurun_mmla_scratch_t {
    std::atomic<int>          busy{ 0 };
    std::atomic<const void *> owner{ nullptr };
    void *                    ptr  = nullptr;
    size_t                    size = 0;
};

neurun_mmla_scratch_t neurun_mmla_scratch;

void * neurun_mmla_scratch_take(size_t bytes, const void * owner) {
    int expected = 0;
    if (bytes > neurun_mmla_scratch_cap ||
        !neurun_mmla_scratch.busy.compare_exchange_strong(expected, 1, std::memory_order_acquire)) {
        return nullptr;
    }
    if (neurun_mmla_scratch.size < bytes) {
        free(neurun_mmla_scratch.ptr);
        neurun_mmla_scratch.ptr  = nullptr;
        neurun_mmla_scratch.size = 0;
        const size_t want        = (bytes + 65535) & ~size_t(65535);
        void *       p           = nullptr;
        if (posix_memalign(&p, 64, want) != 0) {
            neurun_mmla_scratch.busy.store(0, std::memory_order_release);
            return nullptr;
        }
        neurun_mmla_scratch.ptr  = p;
        neurun_mmla_scratch.size = want;
    }
    neurun_mmla_scratch.owner.store(owner, std::memory_order_relaxed);
    return neurun_mmla_scratch.ptr;
}

float32x4_t * neurun_mmla_scratch_of(const void * owner) {
    return neurun_mmla_scratch.owner.load(std::memory_order_relaxed) == owner ?
               static_cast<float32x4_t *>(neurun_mmla_scratch.ptr) :
               nullptr;
}

void neurun_mmla_scratch_give() {
    neurun_mmla_scratch.owner.store(nullptr, std::memory_order_relaxed);
    neurun_mmla_scratch.busy.store(0, std::memory_order_release);
}

bool neurun_mmla_pack_once = false;

bool neurun_mmla_ok(const struct ggml_compute_params * params, int64_t n, const neurun_dyn_args & g) {
    if (n < 2 || g.k < 1 || g.k > neurun_dyn_max_blocks || g.ldb < g.k || params->wdata == nullptr ||
        (neurun_mmla_bn(g.k) / 2) * g.k > neurun_mmla_db_cap) {
        return false;
    }
    const uintptr_t w      = reinterpret_cast<uintptr_t>(params->wdata);
    const uintptr_t b0     = reinterpret_cast<uintptr_t>(g.B);
    const uintptr_t nbytes = static_cast<uintptr_t>((n - 1) * g.ldb + g.k) * sizeof(block_q8_0);
    return b0 >= w && b0 - w <= params->wsize && nbytes <= params->wsize - (b0 - w);
}

bool neurun_mmla_gemm(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_dyn_args & g) {
    const int64_t bn       = neurun_mmla_bn(g.k);
    const int64_t row_jobs = (m + neurun_dyn_bm - 1) / neurun_dyn_bm;
    const int64_t jobs     = row_jobs * ((n + bn - 1) / bn);
    const int64_t pairs    = n / 2;
    const int     ith      = params->ith;
    const int     nth      = params->nth;
    const void *  owner    = params->threadpool;
    const bool    pack     = neurun_mmla_pack_once && owner != nullptr;
    const int64_t tiles    = (m + 3) / 4;
    const int64_t np       = (n + 1) / 2;

    const neurun_q8_copies *  cp     = neurun_q8_copies_of(g.A, m, g.k, g.lda);
    const float32x4_t * const mapped = cp != nullptr ? reinterpret_cast<const float32x4_t *>(cp->tiles) : nullptr;
    const int64_t             wvecs  = mapped != nullptr ? 0 : g.k * 10 * tiles;

    neurun_mmla_pack_columns(const_cast<block_q8_0 *>(g.B), g.ldb, g.k, n, pairs * ith / nth,
                             pairs * (ith + 1) / nth, (n & 1) != 0 && ith == nth - 1);

    if (ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, nth);
        if (pack) {
            neurun_mmla_scratch_take(sizeof(float32x4_t) * static_cast<size_t>(wvecs + g.k * np), owner);
        }
    }
    ggml_barrier(params->threadpool);

    float32x4_t * const pk = pack ? neurun_mmla_scratch_of(owner) : nullptr;
    if (pk != nullptr) {
        if (mapped != nullptr) {
            neurun_mmla_pack_scales(g, 0, n, np * ith / nth, np * (ith + 1) / nth, pk);
        } else {
            neurun_mmla_pack_product(g, m, n, tiles * ith / nth, tiles * (ith + 1) / nth, np * ith / nth,
                                     np * (ith + 1) / nth, pk);
        }
        ggml_barrier(params->threadpool);
    }

    for (int64_t job = ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i0 = job % row_jobs * neurun_dyn_bm;
        const int64_t j0 = job / row_jobs * bn;
        const int64_t i1 = std::min(i0 + neurun_dyn_bm, m);
        const int64_t j1 = std::min(j0 + bn, n);
        if (pk != nullptr) {
            if (mapped != nullptr) {
                neurun_mmla_prefetch_rows(mapped, g.k, i0, i1);
            }
            neurun_mmla_job_packed(g, mapped != nullptr ? mapped : pk, pk + wvecs, i0, i1, j0, j1);
        } else {
            neurun_mmla_job(g, i0, i1, j0, j1);
        }
    }

    ggml_barrier(params->threadpool);
    if (ith == 0 && pk != nullptr) {
        neurun_mmla_scratch_give();
    }
    return true;
}

inline float neurun_mmla_quant_block(const float * x, int32x4_t (&q)[8]) {
    float32x4_t srcv[8];
    float32x4_t asrcv[8];
    float32x4_t amaxv[8];
    for (int j = 0; j < 8; j++) {
        srcv[j] = vld1q_f32(x + 4 * j);
    }
    for (int j = 0; j < 8; j++) {
        asrcv[j] = vabsq_f32(srcv[j]);
    }
    for (int j = 0; j < 4; j++) {
        amaxv[2 * j] = vmaxq_f32(asrcv[2 * j], asrcv[2 * j + 1]);
    }
    for (int j = 0; j < 2; j++) {
        amaxv[4 * j] = vmaxq_f32(amaxv[4 * j], amaxv[4 * j + 2]);
    }
    amaxv[0]         = vmaxq_f32(amaxv[0], amaxv[4]);
    const float amax = vmaxvq_f32(amaxv[0]);
    const float d    = amax / ((1 << 7) - 1);
    const float id   = d ? 1.0f / d : 0.0f;
    for (int j = 0; j < 8; j++) {
        q[j] = vcvtnq_s32_f32(vmulq_n_f32(srcv[j], id));
    }
    return d;
}

inline int8x16_t neurun_mmla_narrow4(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    const int16x8_t ab = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
    const int16x8_t cd = vuzp1q_s16(vreinterpretq_s16_s32(c), vreinterpretq_s16_s32(d));
    return vuzp1q_s8(vreinterpretq_s8_s16(ab), vreinterpretq_s8_s16(cd));
}

#if NEURUN_Q8_0_SME

inline uint32_t * neurun_mmla_sme_at(uint8_t * acts, int64_t k, int64_t c, int64_t l) {
    return reinterpret_cast<uint32_t *>(acts + (c / 16 * k + l) * neurun_q8_sme_blk + 4 * (c % 16));
}

inline void neurun_mmla_sme_pair(uint32_t * a0, uint32_t * a1, int i, int8x16_t q) {
    const uint32x4_t w = vreinterpretq_u32_s8(q);
    vst1q_lane_u32(a0 + 32 * i, w, 0);
    vst1q_lane_u32(a0 + 32 * i + 16, w, 1);
    vst1q_lane_u32(a1 + 32 * i, w, 2);
    vst1q_lane_u32(a1 + 32 * i + 16, w, 3);
}
#endif

void neurun_mmla_quant_pairs(const float * X, int64_t ldx, block_q8_0 * Bq, int64_t k, int64_t n, int64_t p0,
                             int64_t p1, float32x4_t * db, uint8_t * sme = nullptr) {
#if !NEURUN_Q8_0_SME
    (void) sme;
#endif
    for (int64_t p = p0; p < p1; ++p) {
        const int64_t c0 = 2 * p;
        if (c0 + 1 < n) {
            const float * x0 = X + ldx * c0;
            const float * x1 = X + ldx * (c0 + 1);
            block_q8_0 *  b0 = Bq + k * c0;
            block_q8_0 *  b1 = Bq + k * (c0 + 1);
            for (int64_t l = 0; l < k; ++l) {
                int32x4_t       u[8];
                int32x4_t       v[8];
                const ggml_half hu = GGML_CPU_FP32_TO_FP16(neurun_mmla_quant_block(x0 + 32 * l, u));
                const ggml_half hv = GGML_CPU_FP32_TO_FP16(neurun_mmla_quant_block(x1 + 32 * l, v));
                b0[l].d            = hu;
                b1[l].d            = hv;
                const int8x16_t op[4] = { neurun_mmla_narrow4(u[0], u[4], v[0], v[4]),
                                          neurun_mmla_narrow4(u[1], u[5], v[1], v[5]),
                                          neurun_mmla_narrow4(u[2], u[6], v[2], v[6]),
                                          neurun_mmla_narrow4(u[3], u[7], v[3], v[7]) };
                vst1q_s8(b0[l].qs, op[0]);
                vst1q_s8(b0[l].qs + 16, op[1]);
                vst1q_s8(b1[l].qs, op[2]);
                vst1q_s8(b1[l].qs + 16, op[3]);
                const float fu = GGML_CPU_FP16_TO_FP32(hu);
                const float fv = GGML_CPU_FP16_TO_FP32(hv);
                if (db != nullptr) {
                    db[k * p + l] = float32x4_t{ fu, fv, fu, fv };
                }
#if NEURUN_Q8_0_SME
                if (sme != nullptr) {
                    uint32_t * a0 = neurun_mmla_sme_at(sme, k, c0, l);
                    uint32_t * a1 = neurun_mmla_sme_at(sme, k, c0 + 1, l);
                    for (int i = 0; i < 4; ++i) {
                        neurun_mmla_sme_pair(a0, a1, i, op[i]);
                    }
                    std::memcpy(a0 + 128, &fu, sizeof fu);
                    std::memcpy(a1 + 128, &fv, sizeof fv);
                }
#endif
            }
        } else {
            const float * x0 = X + ldx * c0;
            block_q8_0 *  b0 = Bq + k * c0;
            for (int64_t l = 0; l < k; ++l) {
                int32x4_t       u[8];
                const ggml_half hu = GGML_CPU_FP32_TO_FP16(neurun_mmla_quant_block(x0 + 32 * l, u));
                b0[l].d            = hu;
                const int8x16_t op[2] = { neurun_mmla_narrow4(u[0], u[4], u[1], u[5]),
                                          neurun_mmla_narrow4(u[2], u[6], u[3], u[7]) };
                vst1q_s8(b0[l].qs, op[0]);
                vst1q_s8(b0[l].qs + 16, op[1]);
                const float fu = GGML_CPU_FP16_TO_FP32(hu);
                if (db != nullptr) {
                    db[k * p + l] = float32x4_t{ fu, fu, fu, fu };
                }
#if NEURUN_Q8_0_SME
                if (sme != nullptr) {
                    uint32_t * a0 = neurun_mmla_sme_at(sme, k, c0, l);
                    for (int h = 0; h < 2; ++h) {
                        neurun_mmla_sme_pair(a0 + 64 * h, a0 + 64 * h + 32, 0, op[h]);
                    }
                    std::memcpy(a0 + 128, &fu, sizeof fu);
                }
#endif
            }
        }
    }
}

bool neurun_mmla_gemm_f32(const struct ggml_compute_params * params, int64_t m, int64_t n, const neurun_dyn_args & g,
                          const float * X, int64_t ldx) {
    const int64_t k        = g.k;
    const int64_t row_jobs = (m + neurun_dyn_bm - 1) / neurun_dyn_bm;
    const int64_t np       = (n + 1) / 2;
    const int64_t tiles    = (m + 3) / 4;
    const int64_t tpj      = std::max<int64_t>(1, 128 / k);
    const int     ith      = params->ith;
    const int     nth      = params->nth;
    const void *  owner    = params->threadpool;
    const bool    pack     = neurun_mmla_pack_once && owner != nullptr;
    block_q8_0 *  Bq       = const_cast<block_q8_0 *>(g.B);

    const neurun_q8_copies *  cp     = neurun_q8_copies_of(g.A, m, k, g.lda);
    const float32x4_t * const mapped = cp != nullptr ? reinterpret_cast<const float32x4_t *>(cp->tiles) : nullptr;
    const int64_t             wvecs  = mapped != nullptr ? 0 : k * 10 * tiles;

    const size_t  pk_bytes = (sizeof(float32x4_t) * static_cast<size_t>(wvecs + k * np) + 63) & ~static_cast<size_t>(63);
#if NEURUN_Q8_0_SME
    const bool   sme_ok    = pack && m >= 16 && n >= 32 && (k <= 32 || (k <= 64 && mapped != nullptr)) &&
                        neurun_q8_sme_enabled();
    const size_t sme_bytes = sme_ok ? static_cast<size_t>((n + 15) / 16 * k * neurun_q8_sme_blk) : 0;
#else
    const bool   sme_ok    = false;
    const size_t sme_bytes = 0;
#endif
    const int64_t bn    = sme_ok ? 48 : neurun_mmla_bn(k);
    const int64_t jobs2 = row_jobs * ((n + bn - 1) / bn);

    if (ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, nth);
        if (pack) {
            neurun_mmla_scratch_take(pk_bytes + sme_bytes, owner);
        }
    }
    ggml_barrier(params->threadpool);

    float32x4_t * const       pk    = pack ? neurun_mmla_scratch_of(owner) : nullptr;
    const float32x4_t * const wt    = mapped != nullptr ? mapped : pk;
    float32x4_t * const       db    = pk != nullptr ? pk + wvecs : nullptr;
    const bool                sme   = sme_ok && pk != nullptr;
    uint8_t * const           acts  = sme ? reinterpret_cast<uint8_t *>(pk) + pk_bytes : nullptr;

    const int64_t             ppj   = sme ? 8 : std::max<int64_t>(1, 64 / k);
    const int64_t             qjobs = (np + ppj - 1) / ppj;
    const int64_t             jobs1 = qjobs + (pk != nullptr && mapped == nullptr ? (tiles + tpj - 1) / tpj : 0);
    int64_t                   job   = ith;
    for (; job < jobs1; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        if (job < qjobs) {
            const int64_t p0 = job * ppj;
            neurun_mmla_quant_pairs(X, ldx, Bq, k, n, p0, std::min(np, p0 + ppj), db, acts);
        } else {
            const int64_t t0 = (job - qjobs) * tpj;
            const int64_t t1 = std::min(tiles, t0 + tpj);
            for (int64_t t = t0; t < t1; ++t) {
                float32x4_t * tile = pk + k * 10 * t;
                neurun_mmla_pack_rows(g, 4 * t, m, reinterpret_cast<int8x16_t *>(tile), tile + 8 * k);
            }
        }
    }
    ggml_barrier(params->threadpool);

    for (int64_t gj = job - jobs1; gj < jobs2; gj = ggml_threadpool_chunk_add(params->threadpool, 1) - jobs1) {
        const int64_t i0 = gj % row_jobs * neurun_dyn_bm;
        const int64_t j0 = gj / row_jobs * bn;
        const int64_t i1 = std::min(i0 + neurun_dyn_bm, m);
        const int64_t j1 = std::min(j0 + bn, n);
#if NEURUN_Q8_0_SME
        if (sme) {
            neurun_q8_sme_job(g, wt, mapped != nullptr, db, cp != nullptr ? cp->sme : nullptr, i0, i1, j0, j1, acts);
            continue;
        }
#endif
        if (pk != nullptr) {
            if (mapped != nullptr) {
                neurun_mmla_prefetch_rows(mapped, k, i0, i1);
            }
            neurun_mmla_job_packed(g, wt, db, i0, i1, j0, j1);
        } else {
            neurun_mmla_job(g, i0, i1, j0, j1);
        }
    }

    ggml_barrier(params->threadpool);
    if (ith == 0 && pk != nullptr) {
        neurun_mmla_scratch_give();
    }
    return true;
}

void neurun_mmla_fill(block_q8_0 * blk, int64_t count, uint32_t & state) {
    auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (int64_t b = 0; b < count; ++b) {
        const uint32_t sign = (next() & 1u) << 15;
        const uint32_t expo = 7u + next() % 16u;
        blk[b].d            = static_cast<ggml_half>(sign | (expo << 10) | (next() & 0x3ffu));
        for (int q = 0; q < QK8_0; ++q) {
            blk[b].qs[q] = static_cast<int8_t>(static_cast<int>(next() & 0xffu) - 128);
        }
    }
}

bool neurun_mmla_matches_upstream(bool packed) {
    constexpr int64_t m = 7, k = 9, n_max = 13;
    block_q8_0        A[m * k];
    block_q8_0        B[n_max * k];
    block_q8_0        Bp[n_max * k];
    uint32_t          state = 0x6a09e667u;
    neurun_mmla_fill(A, m * k, state);
    neurun_mmla_fill(B, n_max * k, state);
    for (const int64_t n : { 5, 6, 7, 13 }) {
        float ref[m * n_max];
        float got[m * n_max];
        std::memset(ref, 0, sizeof ref);
        std::memset(got, 0xff, sizeof got);
        tinyBLAS_Q0_ARM<block_q8_0> tb{ k, A, k, B, k, ref, m, 0, 1 };
        tb.matmul(m, n);
        std::memcpy(Bp, B, sizeof B);
        neurun_mmla_pack_columns(Bp, k, k, n, 0, n / 2, (n & 1) != 0);
        const neurun_dyn_args g = { k, A, k, Bp, k, got, m };
        if (packed) {
            std::vector<float32x4_t> pk(static_cast<size_t>(neurun_mmla_packed_vectors(m, n, k)));
            neurun_mmla_pack_product(g, m, n, 0, (m + 3) / 4, 0, (n + 1) / 2, pk.data());
            neurun_mmla_job_packed(g, pk.data(), pk.data() + k * 10 * ((m + 3) / 4), 0, m, 0, n);
        } else {
            neurun_mmla_job(g, 0, m, 0, n);
        }
        if (std::memcmp(ref, got, sizeof(float) * m * n) != 0) {
            return false;
        }
    }
    return true;
}

bool neurun_env_off(const char * name) {
    const char * env = nullptr;
    (void) name;
    return env != nullptr && env[0] == '0' && env[1] == '\0';
}

bool neurun_mmla_enabled() {
    static const bool enabled = [] {
        if (false || !neurun_cpu_has_i8mm()) {
            return false;
        }
        neurun_mmla_asm = !false;
        if (neurun_mmla_asm && !neurun_mmla_matches_upstream(false)) {
            GGML_LOG_WARN("neutts: Q8_0 GEMM: the SMMLA asm tile differs from tinyBLAS_Q0_ARM on this build; using "
                          "the intrinsic tile\n");
            neurun_mmla_asm = false;
        }
        if (!neurun_mmla_asm && !neurun_mmla_matches_upstream(false)) {
            GGML_LOG_WARN("neutts: Q8_0 GEMM: the SMMLA kernel differs from tinyBLAS_Q0_ARM on this build; using the "
                          "SDOT kernel\n");
            return false;
        }
        neurun_mmla_pack_once = !false && neurun_mmla_matches_upstream(true);
        GGML_LOG_INFO("neutts: Q8_0 GEMM: SMMLA (i8mm), 4x4 tiles from the job counter%s%s (bit-identical to "
                      "tinyBLAS_Q0_ARM)\n",
                      neurun_mmla_asm ? ", asm tile" : "", neurun_mmla_pack_once ? ", packed once per product" : "");
        return true;
    }();
    return enabled;
}

bool neurun_mmla_quant_matches() {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (tr == nullptr || tr->from_float == nullptr) {
        return false;
    }
    constexpr int64_t  k = 3, n_max = 6, K = 32 * k;
    std::vector<float> X(n_max * K);
    uint32_t           state = 0x3c6ef372u;
    auto               next  = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (float & f : X) {
        const uint32_t bits = ((next() & 1u) << 31) | ((104u + next() % 24u) << 23) | (next() & 0x7fffffu);
        std::memcpy(&f, &bits, sizeof f);
    }
    for (int64_t e = 0; e < 32; ++e) {
        X[1 * K + 32 + e] = 0.0f;
        X[2 * K + e]      = (e & 1) ? -0.0f : 0.0f;
        X[4 * K + 64 + e] = e == 7 ? -3.5f : 0.0f;
    }
    for (const int64_t n : { 5, 6 }) {
        const int64_t            np = (n + 1) / 2;
        std::vector<block_q8_0>  ref(n * k);
        std::vector<block_q8_0>  got(n * k);
        std::vector<float32x4_t> dref(k * np);
        std::vector<float32x4_t> dgot(k * np);
        std::memset(got.data(), 0x5a, sizeof(block_q8_0) * got.size());
        for (int64_t j = 0; j < n; ++j) {
            tr->from_float(X.data() + K * j, ref.data() + k * j, K);
        }
        neurun_mmla_pack_columns(ref.data(), k, k, n, 0, n / 2, (n & 1) != 0);
        const neurun_dyn_args g = { k, nullptr, k, ref.data(), k, nullptr, 0 };
        neurun_mmla_pack_scales(g, 0, n, 0, np, dref.data());
        neurun_mmla_quant_pairs(X.data(), K, got.data(), k, n, 0, np, dgot.data());
        if (std::memcmp(ref.data(), got.data(), sizeof(block_q8_0) * ref.size()) != 0 ||
            std::memcmp(dref.data(), dgot.data(), sizeof(float32x4_t) * dref.size()) != 0) {
            return false;
        }
    }
    return true;
}

bool neurun_mmla_quant_enabled() {
    static const bool enabled = [] {
        if (false) {
            return false;
        }
        if (!neurun_mmla_quant_matches()) {
            GGML_LOG_WARN("neutts: Q8_0 GEMM: the fused quantization differs from quantize_row_q8_0 on this build; "
                          "ggml quantizes the activations\n");
            return false;
        }
        GGML_LOG_INFO("neutts: Q8_0 GEMM: activations quantized into the SMMLA layout by jobs from the job counter "
                      "(bit-identical to quantize_row_q8_0)\n");
        return true;
    }();
    return enabled;
}

bool neurun_mmla_f32_ok(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, int64_t lda,
                        const void * B, int64_t ldb) {
    if (n < 2 || m < 1 || k < 1 || k > neurun_dyn_max_blocks || lda < k || ldb < 32 * k || params->wdata == nullptr ||
        (neurun_mmla_bn(k) / 2) * k > neurun_mmla_db_cap) {
        return false;
    }
    const uintptr_t w      = reinterpret_cast<uintptr_t>(params->wdata);
    const uintptr_t qbytes = static_cast<uintptr_t>(n * k) * sizeof(block_q8_0);
    const uintptr_t x0     = reinterpret_cast<uintptr_t>(B);
    const uintptr_t x1     = x0 + static_cast<uintptr_t>((n - 1) * ldb + 32 * k) * sizeof(float);
    return qbytes <= params->wsize && (x1 <= w || x0 >= w + qbytes);
}

}

#endif

#if NEURUN_Q8_0_SME

#include <pthread.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sme.h"

namespace {

#define NEURUN_Q8_SME_FN __attribute__((target("sme2")))

thread_local neurun_sme_buf neurun_q8_sme_wbuf;

constexpr int64_t neurun_q8_sme_few_rows = 64;
constexpr int64_t neurun_q8_sme_few_blk  = 2176;

template <bool FEW>
__arm_locally_streaming __arm_new("za") NEURUN_Q8_SME_FN NOINLINE void neurun_q8_sme_kernel(int64_t k, const uint8_t * wt,
                                                                                            int64_t sub,
                                                                                            const uint8_t * acts, int ncg,
                                                                                            int ncols_last, float * C,
                                                                                            int64_t ldc, float * tmp) {
    const svbool_t pb   = svptrue_b8();
    const svbool_t pw   = svptrue_b32();
    const int64_t  wblk = FEW ? neurun_q8_sme_few_blk : neurun_q8_sme_blk;
    for (int cg = 0; cg < ncg; ++cg) {
        const int       nc  = cg + 1 == ncg ? ncols_last : 16;
        const svbool_t  pc  = svwhilelt_b8_s32(0, 4 * nc);
        const svbool_t  pcw = svwhilelt_b32_s32(0, nc);
        const uint8_t * B   = acts + (int64_t) cg * k * neurun_q8_sme_blk;
        float *         Cg  = C + ldc * 16 * cg;
        for (int p = 0; p < 2; ++p) {
            svzero_mask_za(0x44 | 0x88);
            for (int64_t l = 0; l < k; ++l) {
                const uint8_t * b = B + l * neurun_q8_sme_blk;
                const uint8_t * a = wt + l * wblk;
                svfloat32_t     ds;
                if constexpr (FEW) {
                    ds = svcvt_f32_f16_x(pw, svreinterpret_f16_u32(svld1uh_u32(pw, (const uint16_t *) (a + 2048 + 32 * sub))));
                } else {
                    ds = svld1_f32(pw, (const float *) (a + 512));
                }

                svzero_mask_za(0x11);
                svmopa_za32_f32_m(0, pcw, pw, svld1_f32(pw, (const float *) (b + 512)), ds);
                const svfloat32x4_t s0 = svread_za32_f32_vg1x4(0);
                const svfloat32x4_t s1 = svread_za32_f32_vg1x4(4);
                const svfloat32x4_t s2 = svread_za32_f32_vg1x4(8);
                const svfloat32x4_t s3 = svread_za32_f32_vg1x4(12);

                svzero_mask_za(0x11 | 0x22);
                const int8_t * x = (const int8_t *) b + 256 * p;
                const int8_t * w = (const int8_t *) a + (FEW ? 512 * p + 64 * sub : 256 * p);
                const int64_t  w1 = FEW ? 1024 : 64, w2 = FEW ? 256 : 128, w3 = FEW ? 1280 : 192;
                svmopa_za32_s8_m(0, pc, pb, svld1_s8(pb, x), svld1_s8(pb, w));
                svmopa_za32_s8_m(0, pc, pb, svld1_s8(pb, x + 64), svld1_s8(pb, w + w1));
                svmopa_za32_s8_m(1, pc, pb, svld1_s8(pb, x + 128), svld1_s8(pb, w + w2));
                svmopa_za32_s8_m(1, pc, pb, svld1_s8(pb, x + 192), svld1_s8(pb, w + w3));

                svmla_za32_f32_vg1x4(2, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(0)), s0);
                svmla_za32_f32_vg1x4(3, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(1)), s0);
                svmla_za32_f32_vg1x4(6, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4)), s1);
                svmla_za32_f32_vg1x4(7, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(5)), s1);
                svmla_za32_f32_vg1x4(10, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(8)), s2);
                svmla_za32_f32_vg1x4(11, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(9)), s2);
                svmla_za32_f32_vg1x4(14, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(12)), s3);
                svmla_za32_f32_vg1x4(15, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(13)), s3);
            }

            for (int g = 0; g < 4; ++g) {
                svadd_za32_f32_vg1x4(4 * g + 2, svread_za32_f32_vg1x4(4 * g + 3));
                if (p == 1) {
                    svadd_za32_f32_vg1x4(4 * g + 2,
                                         svcreate4_f32(svld1_f32(pw, tmp + 16 * g), svld1_f32(pw, tmp + 16 * (g + 4)),
                                                       svld1_f32(pw, tmp + 16 * (g + 8)),
                                                       svld1_f32(pw, tmp + 16 * (g + 12))));
                }
                const svfloat32x4_t r  = svread_za32_f32_vg1x4(4 * g + 2);
                float *             o  = p == 0 ? tmp : Cg;
                const int64_t       lo = p == 0 ? 16 : ldc;
                if (p == 0 || g < nc) {
                    svst1_f32(pw, o + lo * g, svget4_f32(r, 0));
                }
                if (p == 0 || g + 4 < nc) {
                    svst1_f32(pw, o + lo * (g + 4), svget4_f32(r, 1));
                }
                if (p == 0 || g + 8 < nc) {
                    svst1_f32(pw, o + lo * (g + 8), svget4_f32(r, 2));
                }
                if (p == 0 || g + 12 < nc) {
                    svst1_f32(pw, o + lo * (g + 12), svget4_f32(r, 3));
                }
            }
        }
    }
}

void neurun_q8_sme_regroup(int64_t k, const uint8_t * tiles, int64_t tstride, uint8_t * wt) {
    for (int t = 0; t < 4; ++t) {
        const uint8_t * T  = tiles + t * tstride;
        const float *   ds = (const float *) (T + 128 * k);
        for (int64_t l = 0; l < k; ++l) {
            uint8_t * o = wt + l * neurun_q8_sme_blk + 16 * t;
            for (int i = 0; i < 4; ++i) {
                const uint32x4_t q0 = vreinterpretq_u32_u8(vld1q_u8(T + 128 * l + 32 * i));
                const uint32x4_t q1 = vreinterpretq_u32_u8(vld1q_u8(T + 128 * l + 32 * i + 16));
                vst1q_u8(o + 128 * i, vreinterpretq_u8_u32(vuzp1q_u32(q0, q1)));
                vst1q_u8(o + 128 * i + 64, vreinterpretq_u8_u32(vuzp2q_u32(q0, q1)));
            }
            vst1q_f32((float *) (wt + l * neurun_q8_sme_blk + 512) + 4 * t,
                      vuzp1q_f32(vld1q_f32(ds + 8 * l), vld1q_f32(ds + 8 * l + 4)));
        }
    }
}

void neurun_q8_sme_tiles(const neurun_dyn_args & g, const float32x4_t * pw, const uint8_t * few, int64_t i0, int64_t j0,
                         int64_t j1, const uint8_t * acts) {
    const int64_t   k   = g.k;
    const int64_t   ncg = (j1 - j0 + 15) / 16;
    const int       nl  = (int) (j1 - j0 - 16 * (ncg - 1));
    const uint8_t * B   = acts + (j0 / 16) * k * neurun_q8_sme_blk;
    float *         Cj  = g.C + g.ldc * j0 + i0;
    if (few != nullptr) {
        float * tmp = (float *) neurun_q8_sme_wbuf.get(1024);
        neurun_q8_sme_kernel<true>(k, few + i0 / neurun_q8_sme_few_rows * k * neurun_q8_sme_few_blk,
                                   i0 % neurun_q8_sme_few_rows / 16, B, (int) ncg, nl, Cj, g.ldc, tmp);
        return;
    }
    uint8_t * wt  = (uint8_t *) neurun_q8_sme_wbuf.get((size_t) (k * neurun_q8_sme_blk + 1024));
    float *   tmp = (float *) (wt + k * neurun_q8_sme_blk);
    neurun_q8_sme_regroup(k, (const uint8_t *) (pw + k * 10 * (i0 / 4)), k * 160, wt);
    neurun_q8_sme_kernel<false>(k, wt, 0, B, (int) ncg, nl, Cj, g.ldc, tmp);
}

inline void neurun_q8_sme_prefetch_few(const uint8_t * few, int64_t k, int64_t i0) {
    const uint8_t * a   = few + i0 / neurun_q8_sme_few_rows * k * neurun_q8_sme_few_blk;
    const int64_t   sub = i0 % neurun_q8_sme_few_rows / 16;
    for (int64_t l = 0; l < k; ++l, a += neurun_q8_sme_few_blk) {
        for (int part = 0; part < 8; ++part) {
            __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(a + 256 * part + 64 * sub));
        }
        __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(a + 2048 + 32 * sub));
    }
}

constexpr int neurun_q8_sme_max_cpus     = 64;
constexpr int neurun_q8_sme_max_clusters = 16;

struct neurun_q8_sme_topo_t {
    int    clusters = 1;
    int    cap      = 2;
    int8_t cluster_of[neurun_q8_sme_max_cpus] = {};
    char   desc[160] = "unknown";
};

const neurun_q8_sme_topo_t & neurun_q8_sme_topo() {
    static const neurun_q8_sme_topo_t topo = [] {
        neurun_q8_sme_topo_t t;
        int    levels = 0;
        size_t size   = sizeof levels;
        if (sysctlbyname("hw.nperflevels", &levels, &size, nullptr, 0) != 0 || levels < 1 || levels > 8) {
            return t;
        }
        int order[8], no = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int lv = 0; lv < levels; ++lv) {
                char key[64], name[32] = { 0 };
                size_t len = sizeof name - 1;
                std::snprintf(key, sizeof key, "hw.perflevel%d.name", lv);
                const bool eff = sysctlbyname(key, name, &len, nullptr, 0) == 0 && !std::strcmp(name, "Efficiency");
                if (eff == (pass == 0)) {
                    order[no++] = lv;
                }
            }
        }
        int  cpu = 0, clusters = 0;
        char desc[160] = "";
        for (int oi = 0; oi < no; ++oi) {
            const int lv = order[oi];
            char key[64];
            int  n = 0, per = 0;
            size = sizeof n;
            std::snprintf(key, sizeof key, "hw.perflevel%d.logicalcpu", lv);
            if (sysctlbyname(key, &n, &size, nullptr, 0) != 0 || n <= 0) {
                return neurun_q8_sme_topo_t{};
            }
            size = sizeof per;
            std::snprintf(key, sizeof key, "hw.perflevel%d.cpusperl2", lv);
            if (sysctlbyname(key, &per, &size, nullptr, 0) != 0 || per <= 0 || per > n) {
                per = n;
            }
            for (int c0 = 0; c0 < n; c0 += per, ++clusters) {
                const int c1 = std::min(n, c0 + per);
                if (clusters >= neurun_q8_sme_max_clusters || cpu + (c1 - c0) > neurun_q8_sme_max_cpus) {
                    return neurun_q8_sme_topo_t{};
                }
                for (int c = c0; c < c1; ++c) {
                    t.cluster_of[cpu++] = (int8_t) clusters;
                }
                const size_t used = std::strlen(desc);
                std::snprintf(desc + used, sizeof desc - used, "%s%d-%d (level %d)", used ? ", " : "", cpu - (c1 - c0),
                              cpu - 1, lv);
            }
        }
        t.clusters = clusters;
        t.cap      = 1;
        for (int c = cpu; c < neurun_q8_sme_max_cpus; ++c) {
            t.cluster_of[c] = -1;
        }
        std::snprintf(t.desc, sizeof t.desc, "%s", desc);
        return t;
    }();
    return topo;
}

int neurun_q8_sme_cluster() {
    const neurun_q8_sme_topo_t & t = neurun_q8_sme_topo();
    if (t.clusters <= 1) {
        return 0;
    }
    size_t cpu = 0;
    if (pthread_cpu_number_np(&cpu) != 0 || cpu >= (size_t) neurun_q8_sme_max_cpus || t.cluster_of[cpu] < 0) {
        return 0;
    }
    return t.cluster_of[cpu];
}

struct neurun_q8_sme_rates_t {
    double  sme  = 0.0;
    double  neon = 0.0;
    int64_t jobs = 0;
};

struct neurun_q8_sme_pace_t {
    neurun_q8_sme_rates_t on[neurun_q8_sme_max_clusters];
    int64_t               jobs  = 0;
    bool                  warm  = false;
    bool                  shown = false;
};

thread_local neurun_q8_sme_pace_t neurun_q8_sme_pace;

std::atomic<int> neurun_q8_sme_active[neurun_q8_sme_max_clusters];

void neurun_q8_sme_job(const neurun_dyn_args & g, const float32x4_t * wt, bool mapped, const float32x4_t * db,
                       const uint8_t * few, int64_t i0, int64_t i1, int64_t j0, int64_t j1, const uint8_t * acts) {
    if (i1 - i0 != 16) {
        if (mapped) {
            neurun_mmla_prefetch_rows(wt, g.k, i0, i1);
        }
        neurun_mmla_job_packed(g, wt, db, i0, i1, j0, j1);
        return;
    }
    neurun_q8_sme_pace_t &  p  = neurun_q8_sme_pace;
    const int               cl = neurun_q8_sme_cluster();
    neurun_q8_sme_rates_t & r  = p.on[cl];
    bool                    sme;
    if (r.sme == 0.0) {
        sme = true;
    } else if (r.neon == 0.0) {
        sme = false;
    } else {
        const bool faster = r.sme <= r.neon;
        sme               = (r.jobs % 64 == 63) ? !faster : faster;
    }
    std::atomic<int> & unit = neurun_q8_sme_active[cl];
    if (sme && unit.fetch_add(1, std::memory_order_relaxed) >= neurun_q8_sme_topo().cap) {
        unit.fetch_sub(1, std::memory_order_relaxed);
        sme = false;
    }
    const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (sme) {
        if (few != nullptr) {
            neurun_q8_sme_prefetch_few(few, g.k, i0);
        } else if (mapped) {
            neurun_mmla_prefetch_rows(wt, g.k, i0, i1);
        }
        neurun_q8_sme_tiles(g, wt, few, i0, j0, j1, acts);
        unit.fetch_sub(1, std::memory_order_relaxed);
        if (!p.warm) {
            p.warm = true;
            return;
        }
    } else {
        if (mapped) {
            neurun_mmla_prefetch_rows(wt, g.k, i0, i1);
        }
        neurun_mmla_job_packed(g, wt, db, i0, i1, j0, j1);
    }
    const double ns   = (double) (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start);
    const double rate = ns / ((double) (16 * (j1 - j0)) * (double) g.k);
    double &     avg  = sme ? r.sme : r.neon;
    avg               = avg == 0.0 ? rate : 0.75 * avg + 0.25 * rate;
    ++r.jobs;
    if (!p.shown && ++p.jobs >= 256) {
        p.shown = true;
        char         line[256] = "";
        const size_t nc        = (size_t) neurun_q8_sme_topo().clusters;
        for (size_t c = 0; c < nc && c < (size_t) neurun_q8_sme_max_clusters; ++c) {
            const neurun_q8_sme_rates_t & q = p.on[c];
            if (q.jobs == 0) {
                continue;
            }
            const size_t used = std::strlen(line);
            std::snprintf(line + used, sizeof line - used, "%scluster %zu: %lld jobs, %.1f GMAC/s on SME, %.1f on NEON",
                          used ? "; " : "", c, (long long) q.jobs, q.sme > 0.0 ? 32.0 / q.sme : 0.0,
                          q.neon > 0.0 ? 32.0 / q.neon : 0.0);
        }
        GGML_LOG_DEBUG("neutts q8_0 sme: a thread's jobs: %s\n", line);
    }
}

void neurun_q8_sme_few_repack(const block_q8_0 * A, int64_t lda, int64_t rows, int64_t k, uint8_t * out);

bool neurun_q8_sme_selftest() {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (tr == nullptr || tr->from_float == nullptr) {
        return false;
    }
    constexpr int64_t m = 64, n = 37, k = 9, K = 32 * k;
    uint32_t          state = 0x9b05688cu;
    std::vector<block_q8_0> A(m * k);
    neurun_mmla_fill(A.data(), m * k, state);
    auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    std::vector<float> X(n * K);
    for (float & f : X) {
        const uint32_t bits = ((next() & 1u) << 31) | ((104u + next() % 24u) << 23) | (next() & 0x7fffffu);
        std::memcpy(&f, &bits, sizeof f);
    }
    for (int64_t e = 0; e < 32; ++e) {
        X[3 * K + 64 + e]  = 0.0f;
        X[20 * K + 32 + e] = (e & 1) ? -0.0f : 0.0f;
    }

    std::vector<block_q8_0> Bref(n * k);
    for (int64_t j = 0; j < n; ++j) {
        tr->from_float(X.data() + K * j, Bref.data() + k * j, K);
    }
    std::vector<float> ref(m * n, 0.0f);
    tinyBLAS_Q0_ARM<block_q8_0> tb{ k, A.data(), k, Bref.data(), k, ref.data(), m, 0, 1 };
    tb.matmul(m, n);

    const int64_t            tiles = m / 4, np = (n + 1) / 2, ncg = (n + 15) / 16;
    std::vector<float32x4_t> pk(static_cast<size_t>(neurun_mmla_packed_vectors(m, n, k)));
    std::vector<block_q8_0>  Bq(n * k);
    std::vector<uint8_t>     acts((size_t) (ncg * k * neurun_q8_sme_blk), 0x5a);
    const neurun_dyn_args    g = { k, A.data(), k, Bq.data(), k, nullptr, m };
    neurun_mmla_quant_pairs(X.data(), K, Bq.data(), k, n, 0, np, pk.data() + k * 10 * tiles, acts.data());
    for (int64_t t = 0; t < tiles; ++t) {
        neurun_mmla_pack_rows(g, 4 * t, m, reinterpret_cast<int8x16_t *>(pk.data() + k * 10 * t),
                              pk.data() + k * 10 * t + 8 * k);
    }
    std::vector<uint8_t> few((size_t) (m * k * sizeof(block_q8_0)));
    neurun_q8_sme_few_repack(A.data(), k, m, k, few.data());
    for (int split = 0; split < 4; ++split) {
        std::vector<float>    got(m * n, NAN);
        const neurun_dyn_args gs = { k, A.data(), k, Bq.data(), k, got.data(), m };
        const uint8_t *       fw = split >= 2 ? few.data() : nullptr;
        for (int64_t i0 = 0; i0 < m; i0 += 16) {
            if (split % 2 == 0) {
                neurun_q8_sme_tiles(gs, pk.data(), fw, i0, 0, n, acts.data());
            } else {
                neurun_q8_sme_tiles(gs, pk.data(), fw, i0, 0, 16, acts.data());
                neurun_q8_sme_tiles(gs, pk.data(), fw, i0, 16, n, acts.data());
            }
        }
        if (std::memcmp(ref.data(), got.data(), sizeof(float) * ref.size()) != 0) {
            return false;
        }
    }
    return true;
}

NEURUN_Q8_SME_FN uint64_t neurun_q8_sme_words() {
    return svcntsw();
}

bool neurun_q8_sme_enabled() {
    static const bool enabled = [] {
        if (false) {
            return false;
        }
        int    sme2 = 0;
        size_t size = sizeof(sme2);
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &size, nullptr, 0) != 0 || sme2 == 0) {
            return false;
        }
        if (neurun_q8_sme_words() != 16) {
            return false;
        }
        if (!neurun_q8_sme_selftest()) {
            GGML_LOG_WARN("neutts: Q8_0 GEMM: the SME tiles differ from tinyBLAS_Q0_ARM on this build; using the "
                          "SMMLA tile alone\n");
            return false;
        }
        const neurun_q8_sme_topo_t & t = neurun_q8_sme_topo();
        GGML_LOG_INFO("neutts: Q8_0 GEMM: SME tiles where a thread finds them faster than the SMMLA tile, %d job%s at a "
                      "time on each cluster's unit (clusters: CPUs %s) (bit-identical to tinyBLAS_Q0_ARM)\n",
                      t.cap, t.cap == 1 ? "" : "s", t.desc);
        return true;
    }();
    return enabled;
}

constexpr int64_t neurun_q8_sme_few_ahead = 32768;

constexpr int64_t neurun_q8_sme_reused = 1;

struct neurun_q8_sme_few_args {
    int64_t            k;
    const uint8_t *    w;
    const block_q8_0 * B;
    const float *      dB;
    float *            C;
    int64_t            ldc;
    int64_t            n;
    bool               keep;
};

template <bool KEEP>
NEURUN_Q8_SME_FN __attribute__((always_inline)) inline svint8x4_t neurun_q8_sme_few_load(svcount_t pc, const int8_t * p)
    __arm_streaming {
    if constexpr (KEEP) {
        return svld1_s8_x4(pc, p);
    } else {
        return svldnt1_s8_x4(pc, p);
    }
}

template <bool KEEP> __attribute__((always_inline)) inline void neurun_q8_sme_few_prefetch(const void * p) {
    if constexpr (KEEP) {
        __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(p));
    } else {
        __asm__ volatile("prfm pldl2strm, [%0]" ::"r"(p));
    }
}

#define NEURUN_Q8_SME_FEW_SDOT(H, Q, Y0, Y1)                                                  \
    {                                                                                       \
        const svint8x4_t wt = neurun_q8_sme_few_load<KEEP>(pc, wb + (4 * (H) + (Q)) * 256); \
        svdot_lane_za32_s8_vg1x4(4 * (Q), wt, Y0, (Q));                                     \
        if (NC > 1) {                                                                       \
            svdot_lane_za32_s8_vg1x4(4 * (Q) + 1, wt, Y1, (Q));                             \
        }                                                                                   \
    }

#define NEURUN_Q8_SME_FEW_FMLA(c, dc, acc)                                                                            \
    {                                                                                                                \
        const svfloat32x4_t s = svcreate4_f32(svmul_n_f32_x(pw, r0, dc), svmul_n_f32_x(pw, r1, dc),                    \
                                              svmul_n_f32_x(pw, r2, dc), svmul_n_f32_x(pw, r3, dc));                   \
        svmla_za32_f32_vg1x4((acc) + 0, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(0 + (c))), s);                         \
        svmla_za32_f32_vg1x4((acc) + 4, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 + (c))), s);                         \
        svmla_za32_f32_vg1x4((acc) + 8, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(8 + (c))), s);                         \
        svmla_za32_f32_vg1x4((acc) + 12, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(12 + (c))), s);                       \
    }

template <int NC, bool VD, bool KEEP>
NEURUN_Q8_SME_FN __attribute__((always_inline)) inline void neurun_q8_sme_few_group(const neurun_q8_sme_few_args & a,
                                                                                   const uint8_t * wg, int64_t j0,
                                                                                   int64_t row0, const uint8_t * pf_end)
    __arm_streaming __arm_inout("za") {
    const int64_t      k   = a.k;
    const svbool_t     pb  = svptrue_b8();
    const svbool_t     pw  = svptrue_b32();
    const svcount_t    pc  = svptrue_c8();
    const block_q8_0 * b0  = a.B + k * j0;
    const block_q8_0 * b1  = a.B + k * (j0 + (NC > 1 ? 1 : 0));
    const float *      db0 = a.dB + k * j0;
    const float *      db1 = a.dB + k * (j0 + (NC > 1 ? 1 : 0));
    svzero_mask_za(0x44 | 0x88);
    for (int64_t l = 0; l < k; ++l) {
        const int8_t *  wb = (const int8_t *) (wg + l * neurun_q8_sme_few_blk);
        const uint8_t * pf = (const uint8_t *) wb + neurun_q8_sme_few_ahead;
        if (pf + 17 * 128 <= pf_end) {
            for (int i = 0; i < 17; ++i) {
                neurun_q8_sme_few_prefetch<KEEP>(pf + 128 * i);
            }
        } else {
            for (; pf < pf_end; pf += 128) {
                neurun_q8_sme_few_prefetch<KEEP>(pf);
            }
        }
        svzero_mask_za(0x11 | 0x22);
        const svint8_t lo0 = svld1rq_s8(pb, b0[l].qs);
        const svint8_t hi0 = svld1rq_s8(pb, b0[l].qs + 16);
        const svint8_t lo1 = NC > 1 ? svld1rq_s8(pb, b1[l].qs) : lo0;
        const svint8_t hi1 = NC > 1 ? svld1rq_s8(pb, b1[l].qs + 16) : hi0;
        NEURUN_Q8_SME_FEW_SDOT(0, 0, lo0, lo1)
        NEURUN_Q8_SME_FEW_SDOT(0, 1, lo0, lo1)
        NEURUN_Q8_SME_FEW_SDOT(0, 2, lo0, lo1)
        NEURUN_Q8_SME_FEW_SDOT(0, 3, lo0, lo1)
        NEURUN_Q8_SME_FEW_SDOT(1, 0, hi0, hi1)
        NEURUN_Q8_SME_FEW_SDOT(1, 1, hi0, hi1)
        NEURUN_Q8_SME_FEW_SDOT(1, 2, hi0, hi1)
        NEURUN_Q8_SME_FEW_SDOT(1, 3, hi0, hi1)
        const uint16_t *  ws = (const uint16_t *) (wb + 2048);
        const svfloat32_t r0 = svcvt_f32_f16_x(pw, svreinterpret_f16_u32(svld1uh_u32(pw, ws)));
        const svfloat32_t r1 = svcvt_f32_f16_x(pw, svreinterpret_f16_u32(svld1uh_u32(pw, ws + 16)));
        const svfloat32_t r2 = svcvt_f32_f16_x(pw, svreinterpret_f16_u32(svld1uh_u32(pw, ws + 32)));
        const svfloat32_t r3 = svcvt_f32_f16_x(pw, svreinterpret_f16_u32(svld1uh_u32(pw, ws + 48)));
        NEURUN_Q8_SME_FEW_FMLA(0, db0[l], VD ? 2 + (uint32_t) (l & 1) : 2)
        if (NC > 1) {
            NEURUN_Q8_SME_FEW_FMLA(1, db1[l], 3)
        }
    }

    if (VD) {
        const svfloat32x4_t e0 = svread_za32_f32_vg1x4(2), e1 = svread_za32_f32_vg1x4(6);
        const svfloat32x4_t e2 = svread_za32_f32_vg1x4(10), e3 = svread_za32_f32_vg1x4(14);
        const svfloat32x4_t o0 = svread_za32_f32_vg1x4(3), o1 = svread_za32_f32_vg1x4(7);
        const svfloat32x4_t o2 = svread_za32_f32_vg1x4(11), o3 = svread_za32_f32_vg1x4(15);
        float *             out = a.C + a.ldc * j0 + row0;
#define NEURUN_Q8_SME_FEW_VD(i)                                                                                     \
        svst1_f32(pw, out + 16 * (i),                                                                               \
                  svadd_f32_x(pw,                                                                                   \
                              svadd_f32_x(pw, svadd_f32_x(pw, svget4_f32(e0, i), svget4_f32(e1, i)),                \
                                          svadd_f32_x(pw, svget4_f32(e2, i), svget4_f32(e3, i))),                   \
                              svadd_f32_x(pw, svadd_f32_x(pw, svget4_f32(o0, i), svget4_f32(o1, i)),                \
                                          svadd_f32_x(pw, svget4_f32(o2, i), svget4_f32(o3, i)))));
        NEURUN_Q8_SME_FEW_VD(0)
        NEURUN_Q8_SME_FEW_VD(1)
        NEURUN_Q8_SME_FEW_VD(2)
        NEURUN_Q8_SME_FEW_VD(3)
#undef NEURUN_Q8_SME_FEW_VD
        return;
    }
    for (int c = 0; c < NC; ++c) {
        const svfloat32x4_t a0 = svread_za32_f32_vg1x4(2 + c), a1 = svread_za32_f32_vg1x4(6 + c);
        const svfloat32x4_t a2 = svread_za32_f32_vg1x4(10 + c), a3 = svread_za32_f32_vg1x4(14 + c);
        float *             out = a.C + a.ldc * (j0 + c) + row0;
#define NEURUN_Q8_SME_FEW_TB(i)                                                                                     \
        svst1_f32(pw, out + 16 * (i),                                                                               \
                  svadd_f32_x(pw, svadd_f32_x(pw, svget4_f32(a0, i), svget4_f32(a1, i)),                            \
                              svadd_f32_x(pw, svget4_f32(a2, i), svget4_f32(a3, i))));
        NEURUN_Q8_SME_FEW_TB(0)
        NEURUN_Q8_SME_FEW_TB(1)
        NEURUN_Q8_SME_FEW_TB(2)
        NEURUN_Q8_SME_FEW_TB(3)
#undef NEURUN_Q8_SME_FEW_TB
    }
}

#undef NEURUN_Q8_SME_FEW_SDOT
#undef NEURUN_Q8_SME_FEW_FMLA

template <bool KEEP>
NEURUN_Q8_SME_FN __attribute__((always_inline)) inline void neurun_q8_sme_few_groups(const neurun_q8_sme_few_args & a,
                                                                                    int64_t g0, int64_t g1,
                                                                                    const uint8_t * pf_end)
    __arm_streaming __arm_inout("za") {
    for (int64_t g = g0; g < g1; ++g) {
        const uint8_t * wg   = a.w + g * a.k * neurun_q8_sme_few_blk;
        const int64_t   row0 = g * neurun_q8_sme_few_rows;
        if (a.n == 1) {
            neurun_q8_sme_few_group<1, true, KEEP>(a, wg, 0, row0, pf_end);
            continue;
        }
        int64_t j0 = 0;
        for (; j0 + 2 <= a.n; j0 += 2) {
            neurun_q8_sme_few_group<2, false, KEEP>(a, wg, j0, row0, pf_end);
        }
        if (j0 < a.n) {
            neurun_q8_sme_few_group<1, false, KEEP>(a, wg, j0, row0, pf_end);
        }
    }
}

NEURUN_Q8_SME_FN inline bool neurun_q8_sme_take(std::atomic<uint64_t> & next, uint32_t p, int64_t units, int nth,
                                                bool front, int64_t * u0, int64_t * u1,
                                                int64_t * back = nullptr) __arm_streaming_compatible {
    uint64_t cur = next.load(std::memory_order_relaxed);
    for (;;) {
        const int32_t ahead = static_cast<int32_t>(static_cast<uint32_t>(cur >> 32) - p);
        if (ahead > 0) {
            return false;
        }
        int64_t lo = 0, hi = units;
        if (ahead == 0) {
            lo = static_cast<int64_t>((cur >> 16) & 0xffff);
            hi = static_cast<int64_t>(cur & 0xffff);
        }
        const int64_t left = hi - lo;
        if (front) {
            const int64_t whole = left / 4 * 4;
            if (whole < 4) {
                return false;
            }
            const int64_t s = std::min(whole, std::max<int64_t>(4, left / (2 * nth) / 4 * 4));
            *u0             = lo;
            *u1             = lo + s;
            lo += s;
        } else {
            if (left <= 0) {
                return false;
            }
            const int64_t s = std::max<int64_t>(1, left / (2 * nth));
            *u0             = hi - s;
            *u1             = hi;
            hi -= s;
        }
        const uint64_t want = (static_cast<uint64_t>(p) << 32) | (static_cast<uint64_t>(lo) << 16) | static_cast<uint64_t>(hi);
        if (next.compare_exchange_weak(cur, want, std::memory_order_relaxed)) {
            if (back != nullptr) {
                *back = hi;
            }
            return true;
        }
    }
}

template <bool KEEP>
NEURUN_Q8_SME_FN __attribute__((always_inline)) inline int64_t neurun_q8_sme_few_front_on(
    const neurun_q8_sme_few_args & a, std::atomic<uint64_t> & next, uint32_t p, int64_t units, int nth) __arm_streaming
    __arm_inout("za") {
    int64_t u0 = 0, u1 = 0, hi = units, taken = 0;
    while (neurun_q8_sme_take(next, p, units, nth, true, &u0, &u1, &hi)) {
        const int64_t g1  = u1 / 4;
        const int64_t gf  = hi / 4;
        const int64_t gpf = nth > 1 ? g1 + (gf - g1) / 2 : gf;
        neurun_q8_sme_few_groups<KEEP>(a, u0 / 4, g1, a.w + gpf * a.k * neurun_q8_sme_few_blk);
        taken += u1 - u0;
    }
    return taken;
}

__arm_locally_streaming __arm_new("za") NEURUN_Q8_SME_FN NOINLINE int64_t neurun_q8_sme_few_front(
    const neurun_q8_sme_few_args & a, std::atomic<uint64_t> & next, uint32_t p, int64_t units, int nth) {
    return a.keep ? neurun_q8_sme_few_front_on<true>(a, next, p, units, nth) :
                    neurun_q8_sme_few_front_on<false>(a, next, p, units, nth);
}

__arm_locally_streaming __arm_new("za") NEURUN_Q8_SME_FN NOINLINE void neurun_q8_sme_few_span(
    const neurun_q8_sme_few_args & a, int64_t g0, int64_t g1) {
    const uint8_t * end = a.w + g1 * a.k * neurun_q8_sme_few_blk;
    if (a.keep) {
        neurun_q8_sme_few_groups<true>(a, g0, g1, end);
    } else {
        neurun_q8_sme_few_groups<false>(a, g0, g1, end);
    }
}

void neurun_q8_sme_few_repack(const block_q8_0 * A, int64_t lda, int64_t rows, int64_t k, uint8_t * out) {
    for (int64_t g = 0; g < rows / neurun_q8_sme_few_rows; ++g) {
        for (int64_t l = 0; l < k; ++l) {
            uint8_t * o = out + (g * k + l) * neurun_q8_sme_few_blk;
            for (int64_t r = 0; r < neurun_q8_sme_few_rows; ++r) {
                const block_q8_0 & b = A[lda * (g * neurun_q8_sme_few_rows + r) + l];
                for (int part = 0; part < 8; ++part) {
                    std::memcpy(o + 256 * part + 64 * (r / 16) + 4 * (r % 16), b.qs + 16 * (part / 4) + 4 * (part % 4), 4);
                }
                std::memcpy(o + 2048 + 2 * r, &b.d, 2);
            }
        }
    }
}

bool neurun_q8_sme_few_selftest() {
    constexpr int64_t m = 128, kmax = 9, nmax = 8;
    uint32_t          state = 0x6a09e667u;
    std::vector<block_q8_0> A(m * kmax), B(nmax * kmax);
    neurun_mmla_fill(A.data(), m * kmax, state);
    neurun_mmla_fill(B.data(), nmax * kmax, state);
    for (const int64_t k : { kmax, kmax - 1 }) {
        std::vector<block_q8_0> Bk(nmax * k);
        std::vector<float>      dB(nmax * k);
        for (int64_t j = 0; j < nmax; ++j) {
            for (int64_t l = 0; l < k; ++l) {
                Bk[k * j + l] = B[kmax * j + l];
                dB[k * j + l] = GGML_CPU_FP16_TO_FP32(Bk[k * j + l].d);
            }
        }
        std::vector<uint8_t> w((size_t) (m * k * 34));
        neurun_q8_sme_few_repack(A.data(), kmax, m, k, w.data());
        for (int64_t n = 1; n <= nmax; ++n) {
            if (n == 1 && k % 2 != 0) {
                continue;
            }
            std::vector<float> ref(m * n, 0.0f);
            const neurun_few_args g = { k, A.data(), kmax, Bk.data(), k, dB.data(), ref.data(), m, n };
            neurun_few_job(g, 0, m);
            for (const bool keep : { false, true }) {
                std::vector<float>           got(m * n, NAN);
                const neurun_q8_sme_few_args a = { k, w.data(), Bk.data(), dB.data(), got.data(), m, n, keep };
                neurun_q8_sme_few_span(a, 0, m / neurun_q8_sme_few_rows);
                if (std::memcmp(ref.data(), got.data(), sizeof(float) * ref.size()) != 0) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool neurun_q8_sme_few_enabled() {
    static const bool enabled = [] {
        if (false || false) {
            return false;
        }
        int    sme2 = 0;
        size_t size = sizeof(sme2);
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &size, nullptr, 0) != 0 || sme2 == 0 ||
            neurun_q8_sme_words() != 16) {
            return false;
        }
        if (!neurun_q8_sme_few_selftest()) {
            GGML_LOG_WARN("neutts: Q8_0 products of up to 8 columns: the SME kernel differs from the NEON kernel on this "
                          "build; using NEON alone\n");
            return false;
        }
        GGML_LOG_INFO("neutts: Q8_0 products of up to 8 columns: SME from the weights' repacked copy where they have one, "
                      "one thread on each cluster's unit and the others on NEON (bit-identical to "
                      "ggml_vec_dot_q8_0_q8_0 and tinyBLAS_Q0_ARM)\n");
        return true;
    }();
    return enabled;
}

struct neurun_q8_sme_few_tally_t {
    int64_t products = 0;
    int64_t count[3] = {}, sme[3] = {}, all[3] = {};
    bool    shown    = false;
};

thread_local neurun_q8_sme_few_tally_t neurun_q8_sme_few_tally;

bool neurun_q8_sme_few_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                           const block_q8_0 * A, int64_t lda, const float * X, int64_t ldx, float * C, int64_t ldc) {
    const neurun_q8_copies * L = neurun_q8_copies_of(A, m, k, lda);
    if (L == nullptr || L->sme == nullptr || m % neurun_q8_sme_few_rows != 0 || m / 16 > 0xffff ||
        (n == 1 && k % 2 != 0) || !neurun_q8_sme_few_enabled()) {
        return false;
    }
    const int            ith = params->ith;
    const int            nth = params->nth;
    neurun_few_counter * c   = neurun_few_counter_for(params->threadpool, nth);
    if (c == nullptr && nth > 1) {
        return false;
    }
    std::atomic<uint64_t>   solo{ 0 };
    std::atomic<uint64_t> & next  = c != nullptr ? c->next : solo;
    const uint32_t          p     = c != nullptr ? ++c->seq[ith].n : 1u;
    const int64_t           units = m / 16;

    static const ggml_from_float_t from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    alignas(16) block_q8_0         Bq[neurun_few_max_cols * neurun_few_max_blocks];
    alignas(16) float              dB[neurun_few_max_cols * neurun_few_max_blocks];
    bool                           ready    = false;
    auto                           quantize = [&] {
        if (!ready) {
            for (int64_t j = 0; j < n; ++j) {
                from_float(X + ldx * j, Bq + k * j, QK8_0 * k);
                for (int64_t l = 0; l < k; ++l) {
                    dB[k * j + l] = GGML_CPU_FP16_TO_FP32(Bq[k * j + l].d);
                }
            }
            ready = true;
        }
    };

    std::atomic<int> & unit = neurun_q8_sme_active[neurun_q8_sme_cluster()];
    if (unit.fetch_add(1, std::memory_order_relaxed) < neurun_q8_sme_topo().cap) {
        quantize();
        const neurun_q8_sme_few_args a     = { k, L->sme, Bq, dB, C, ldc, n, (L->flags & neurun_q8_sme_reused) != 0 };
        const int64_t                taken = neurun_q8_sme_few_front(a, next, p, units, nth);
        neurun_q8_sme_few_tally_t &  t     = neurun_q8_sme_few_tally;
        if (!t.shown) {
            const int b = n == 1 ? 0 : n == 2 ? 1 : 2;
            t.sme[b] += taken;
            t.all[b] += units;
            ++t.count[b];
            if (++t.products == 4096) {
                t.shown = true;
                auto pc = [&](int i) { return t.all[i] > 0 ? 100.0 * (double) t.sme[i] / (double) t.all[i] : 0.0; };
                GGML_LOG_DEBUG("neutts q8_0 sme few: a thread's first %lld products on a unit: it took %.0f%% of the rows "
                               "of %lld of 1 column, %.0f%% of %lld of 2, %.0f%% of %lld of 3 to 8 (the other threads "
                               "the rest, on NEON)\n",
                               (long long) t.products, pc(0), (long long) t.count[0], pc(1), (long long) t.count[1],
                               pc(2), (long long) t.count[2]);
            }
        }
    }
    unit.fetch_sub(1, std::memory_order_relaxed);

    const neurun_few_args g  = { k, A, lda, Bq, k, dB, C, ldc, n };
    int64_t               u0 = 0, u1 = 0;
    while (neurun_q8_sme_take(next, p, units, nth, false, &u0, &u1)) {
        quantize();
        neurun_few_job(g, 16 * u0, 16 * u1);
    }
    return true;
}

}

#endif

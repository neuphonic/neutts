#if defined(NEURUN_FA_TILES_ON)
#if NEURUN_FA_SME

#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define NEURUN_FA_SME_FN __attribute__((target("sme")))

template <bool LOAD>
NEURUN_FA_SME_FN __attribute__((always_inline)) inline void neurun_fa_sme_32x32(const float * AT, int lda,
                                                                                const float * B, int ldb, float * C,
                                                                                int ldc, int K)
    __arm_streaming __arm_inout("za") {
    const svbool_t pw = svptrue_b32();
    if constexpr (LOAD) {
        for (uint32_t r = 0; r < 16; ++r) {
            svld1_hor_za32(0, r, pw, C + r * ldc);
            svld1_hor_za32(1, r, pw, C + r * ldc + 16);
            svld1_hor_za32(2, r, pw, C + (r + 16) * ldc);
            svld1_hor_za32(3, r, pw, C + (r + 16) * ldc + 16);
        }
    } else {
        svzero_za();
    }
    for (int k = 0; k < K; ++k) {
        const svfloat32_t a0 = svld1_f32(pw, AT + k * lda);
        const svfloat32_t a1 = svld1_f32(pw, AT + k * lda + 16);
        const svfloat32_t b0 = svld1_f32(pw, B + k * ldb);
        const svfloat32_t b1 = svld1_f32(pw, B + k * ldb + 16);
        svmopa_za32_f32_m(0, pw, pw, a0, b0);
        svmopa_za32_f32_m(1, pw, pw, a0, b1);
        svmopa_za32_f32_m(2, pw, pw, a1, b0);
        svmopa_za32_f32_m(3, pw, pw, a1, b1);
    }
    for (uint32_t r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, pw, C + r * ldc);
        svst1_hor_za32(1, r, pw, C + r * ldc + 16);
        svst1_hor_za32(2, r, pw, C + (r + 16) * ldc);
        svst1_hor_za32(3, r, pw, C + (r + 16) * ldc + 16);
    }
}

template <bool LOAD>
NEURUN_FA_SME_FN __attribute__((always_inline)) inline void neurun_fa_sme_16x64(const float * AT, int lda,
                                                                                const float * B, int ldb, float * C,
                                                                                int ldc, int K)
    __arm_streaming __arm_inout("za") {
    const svbool_t pw = svptrue_b32();
    if constexpr (LOAD) {
        for (uint32_t r = 0; r < 16; ++r) {
            svld1_hor_za32(0, r, pw, C + r * ldc);
            svld1_hor_za32(1, r, pw, C + r * ldc + 16);
            svld1_hor_za32(2, r, pw, C + r * ldc + 32);
            svld1_hor_za32(3, r, pw, C + r * ldc + 48);
        }
    } else {
        svzero_za();
    }
    for (int k = 0; k < K; ++k) {
        const svfloat32_t a  = svld1_f32(pw, AT + k * lda);
        const svfloat32_t b0 = svld1_f32(pw, B + k * ldb);
        const svfloat32_t b1 = svld1_f32(pw, B + k * ldb + 16);
        const svfloat32_t b2 = svld1_f32(pw, B + k * ldb + 32);
        const svfloat32_t b3 = svld1_f32(pw, B + k * ldb + 48);
        svmopa_za32_f32_m(0, pw, pw, a, b0);
        svmopa_za32_f32_m(1, pw, pw, a, b1);
        svmopa_za32_f32_m(2, pw, pw, a, b2);
        svmopa_za32_f32_m(3, pw, pw, a, b3);
    }
    for (uint32_t r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, pw, C + r * ldc);
        svst1_hor_za32(1, r, pw, C + r * ldc + 16);
        svst1_hor_za32(2, r, pw, C + r * ldc + 32);
        svst1_hor_za32(3, r, pw, C + r * ldc + 48);
    }
}

template <bool LOAD>
NEURUN_FA_SME_FN __attribute__((always_inline)) inline void neurun_fa_sme_mm(const float * AT, int lda, const float * B,
                                                                             int ldb, float * C, int ldc, int rows,
                                                                             int N, int K)
    __arm_streaming __arm_inout("za") {
    int q = 0;
    for (; q + 32 <= rows; q += 32) {
        for (int j = 0; j < N; j += 32) {
            neurun_fa_sme_32x32<LOAD>(AT + q, lda, B + j, ldb, C + q * ldc + j, ldc, K);
        }
    }
    if (q < rows) {
        for (int j = 0; j < N; j += 64) {
            neurun_fa_sme_16x64<LOAD>(AT + q, lda, B + j, ldb, C + q * ldc + j, ldc, K);
        }
    }
}

__arm_locally_streaming __arm_new("za") NEURUN_FA_SME_FN __attribute__((noinline)) void neurun_fa_sme_step(
    const float * PT, const float * V32, float * VKQ, int DV, const float * QT, const float * K_f32, float * KQ, int DK,
    int rows) {
    if (PT != nullptr) {
        neurun_fa_sme_mm<true>(PT, neurun_fa_q, V32, DV, VKQ, DV, rows, DV, neurun_fa_kv);
    }
    if (QT != nullptr) {
        neurun_fa_sme_mm<false>(QT, neurun_fa_q, K_f32, neurun_fa_kv, KQ, neurun_fa_kv, rows, neurun_fa_kv, DK);
    }
}

NEURUN_FA_SME_FN uint64_t neurun_fa_sme_words() {
    return svcntsw();
}

inline void neurun_fa_st4x4t(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3, float * o, int64_t ld) {
    const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(a0, a1));
    const float64x2_t t1 = vreinterpretq_f64_f32(vtrn2q_f32(a0, a1));
    const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(a2, a3));
    const float64x2_t t3 = vreinterpretq_f64_f32(vtrn2q_f32(a2, a3));
    vst1q_f32(o + 0 * ld, vreinterpretq_f32_f64(vzip1q_f64(t0, t2)));
    vst1q_f32(o + 1 * ld, vreinterpretq_f32_f64(vzip1q_f64(t1, t3)));
    vst1q_f32(o + 2 * ld, vreinterpretq_f32_f64(vzip2q_f64(t0, t2)));
    vst1q_f32(o + 3 * ld, vreinterpretq_f32_f64(vzip2q_f64(t1, t3)));
}

void neurun_fa_pack_qt(const char * q0, size_t nbq1, int tile_rows, int rows, int64_t DK, float * QT) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int tq = 0; tq < rows; tq += 4) {
        const float * r[4];
        for (int i = 0; i < 4; ++i) {
            r[i] = tq + i < tile_rows ? (const float *) (q0 + (tq + i) * nbq1) : nullptr;
        }
        for (int64_t dk = 0; dk < DK; dk += 4) {
            neurun_fa_st4x4t(r[0] ? vld1q_f32(r[0] + dk) : zero, r[1] ? vld1q_f32(r[1] + dk) : zero,
                             r[2] ? vld1q_f32(r[2] + dk) : zero, r[3] ? vld1q_f32(r[3] + dk) : zero,
                             QT + dk * neurun_fa_q + tq, neurun_fa_q);
        }
    }
}

void neurun_fa_transpose_p(const float * KQ, int rows, float * PT) {
    for (int tq = 0; tq < rows; tq += 4) {
        const float * r = KQ + tq * neurun_fa_kv;
        for (int kv = 0; kv < neurun_fa_kv; kv += 4) {
            neurun_fa_st4x4t(vld1q_f32(r + kv), vld1q_f32(r + neurun_fa_kv + kv), vld1q_f32(r + 2 * neurun_fa_kv + kv),
                             vld1q_f32(r + 3 * neurun_fa_kv + kv), PT + kv * neurun_fa_q + tq, neurun_fa_q);
        }
    }
}

void neurun_fa_tile_sme(const ggml_compute_params * params, ggml_tensor * dst, int64_t ir0, int64_t ir1) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t neq1 = q->ne[1], neq2 = q->ne[2], neq3 = q->ne[3];
    const size_t  nbq1 = q->nb[1], nbq2 = q->nb[2], nbq3 = q->nb[3];
    const int64_t DK = k->ne[0], nek1 = k->ne[1], nek2 = k->ne[2], nek3 = k->ne[3];
    const size_t  nbk1 = k->nb[1], nbk2 = k->nb[2], nbk3 = k->nb[3];
    const int64_t DV = v->ne[0], nev2 = v->ne[2], nev3 = v->ne[3];
    const size_t  nbv1 = v->nb[1], nbv2 = v->nb[2], nbv3 = v->nb[3];
    const int64_t ne1 = dst->ne[1], ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    GGML_ASSERT(q->ne[0] == DK && dst->ne[0] == DV && ne2 == neq1);

    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;
    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int iq3 = ir0 / (neq2 * neq1);
    const int iq2 = (ir0 - iq3 * neq2 * neq1) / neq1;
    const int iq1 = (ir0 - iq3 * neq2 * neq1 - iq2 * neq1);

    const int tile_rows = (int) (ir1 - ir0);
    const int rows      = (tile_rows + 15) & ~15;
    GGML_ASSERT(tile_rows > 0 && rows <= neurun_fa_q && iq1 + tile_rows <= neq1);

    float S[neurun_fa_q];
    float M[neurun_fa_q];
    float row_max[neurun_fa_q];
    for (int i = 0; i < tile_rows; ++i) {
        S[i] = 0.;
        M[i] = -INFINITY;
    }

    float * base  = (float *) params->wdata +
                   params->ith * (neurun_fa_q * DK + 2 * neurun_fa_q * neurun_fa_kv + neurun_fa_q * DV +
                                  neurun_fa_kv * DV + neurun_fa_kv * DK + CACHE_LINE_SIZE_F32);
    float * QT    = base;
    float * KQ    = QT + neurun_fa_q * DK;
    float * PT    = KQ + neurun_fa_q * neurun_fa_kv;
    float * VKQ32 = PT + neurun_fa_q * neurun_fa_kv;
    float * V32   = VKQ32 + neurun_fa_q * DV;
    float * K_f32 = V32 + neurun_fa_kv * DV;

    memset(VKQ32, 0, rows * DV * sizeof(float));

    const int ik3 = iq3 / rk3;
    const int ik2 = iq2 / rk2;

    const int iv3 = iq3 / rv3;
    const int iv2 = iq2 / rv2;

    neurun_fa_pack_qt((const char *) q->data + iq1 * nbq1 + iq2 * nbq2 + iq3 * nbq3, nbq1, tile_rows, rows, DK, QT);

    memset(K_f32, 0, DK * neurun_fa_kv * sizeof(float));
    memset(V32, 0, neurun_fa_kv * DV * sizeof(float));

    const char * mask_head = (const char *) mask->data + (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3];
    const char * k_head    = (const char *) k->data + ik2 * nbk2 + ik3 * nbk3;
    const char * v_head    = (const char *) v->data + iv2 * nbv2 + iv3 * nbv3;

    const auto kv_tile_at = [&](int64_t ic) { return (int) std::min((int64_t) neurun_fa_kv, nek1 - ic); };

    const auto next_live  = [&](int64_t ic) {
        for (; ic < nek1; ic += neurun_fa_kv) {
            if (neurun_fa_live(mask_head, mask->nb[1], iq1, tile_rows, ic, kv_tile_at(ic))) {
                break;
            }
        }
        return ic;
    };

    const auto sme_step = [&](const float * pt, const float * qt) {
        neurun_fa_sme_step(pt, V32, VKQ32, (int) DV, qt, K_f32, KQ, (int) DK, rows);
    };

    int64_t ic = next_live(0);
    if (ic < nek1) {

        neurun_fa_pack_k(k_head, nbk1, ic, kv_tile_at(ic), DK, K_f32);
        sme_step(nullptr, QT);
    }
    while (ic < nek1) {
        const int kv_tile = kv_tile_at(ic);

        for (int tk = 0; tk < kv_tile; tk++) {
            const ggml_fp16_t * vr  = (const ggml_fp16_t *) (v_head + (ic + tk) * nbv1);
            float *             out = V32 + tk * DV;
            for (int64_t d = 0; d < DV; d += 4) {
                vst1q_f32(out + d, neurun_f16x4(vr + d));
            }
        }

        const int64_t icn = next_live(ic + neurun_fa_kv);
        if (icn < nek1) {
            neurun_fa_pack_k(k_head, nbk1, icn, kv_tile_at(icn), DK, K_f32);
        }

        neurun_fa_scores(KQ, mask_head, mask->nb[1], iq1, tile_rows, ic, kv_tile, scale, row_max);

        bool skip[neurun_fa_q] = {};

        for (int tq = 0; tq < tile_rows; tq++) {
            float * kq_row = KQ + tq * neurun_fa_kv;

            const float tile_max = row_max[tq];

            if (tile_max == -INFINITY) {
                skip[tq] = true;
                continue;
            }

            const float Mold = M[tq];
            const float Mnew = fmaxf(Mold, tile_max);

            if (Mnew > Mold) {
                const float ms = expf(Mold - Mnew);
                ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                S[tq] *= ms;
            }
            M[tq] = Mnew;

            S[tq] += ggml_vec_soft_max_f32(neurun_fa_kv, kq_row, kq_row, Mnew);
        }

        for (int tq = 0; tq < rows; tq++) {
            if (tq >= tile_rows || skip[tq]) {
                memset(KQ + tq * neurun_fa_kv, 0, neurun_fa_kv * sizeof(float));
            }
        }

        neurun_fa_transpose_p(KQ, rows, PT);
        sme_step(PT, icn < nek1 ? QT : nullptr);
        ic = icn;
    }

    for (int tq = 0; tq < tile_rows; tq++) {

        const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
        ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);

        const int i1 = iq1 + tq;
        const int i2 = iq2;
        const int i3 = iq3;

        memcpy((char *) dst->data + (i3 * ne2 * ne1 + i2 + i1 * ne1) * nb1, VKQ32 + tq * DV, nb1);
    }
}

bool neurun_fa_sme_selftest() {
    constexpr int R  = 48;
    constexpr int DK = 72;
    constexpr int DV = 128;
    constexpr int KV = neurun_fa_kv;

    uint64_t   state = 0x2545f4914f6cdd1dull;
    const auto next  = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t) (state >> 16);
    };
    const auto val = [&next](int e2) -> float {
        const uint32_t r   = next();
        const uint32_t sel = next() % 64;
        uint32_t       bits;
        if (sel == 0) {
            bits = r & 0x80000000u;
        } else if (sel < 3) {
            bits = r & 0x807fffffu;
        } else {
            bits = (r & 0x807fffffu) | ((uint32_t) (127 + e2 + (int) (next() % 10) - 6) << 23);
        }
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    };
    const auto sc = [](int i) { return i % 3 == 0 ? 0 : i % 3 == 1 ? -40 : -70; };

    std::vector<float> Q(R * DK), K(DK * KV), P(R * KV), V(KV * DV), C0(R * DV);
    for (int i = 0; i < R; ++i) {
        for (int d = 0; d < DK; ++d) {
            Q[i * DK + d] = val(sc(i));
        }
        for (int j = 0; j < KV; ++j) {
            P[i * KV + j] = val(sc(i));
        }
        for (int j = 0; j < DV; ++j) {
            C0[i * DV + j] = val(std::max(sc(i) + sc(j), -100));
        }
    }
    for (int d = 0; d < DK; ++d) {
        for (int j = 0; j < KV; ++j) {
            K[d * KV + j] = val(sc(j));
        }
    }
    for (int k = 0; k < KV; ++k) {
        for (int j = 0; j < DV; ++j) {
            V[k * DV + j] = val(sc(j));
        }
    }

    std::vector<float> kq_ref(R * KV, 0.0f);
    std::vector<float> vkq_ref(C0);
    simd_gemm(kq_ref.data(), Q.data(), K.data(), R, DK, KV);
    simd_gemm(vkq_ref.data(), P.data(), V.data(), R, KV, DV);

    std::vector<float> QT(DK * neurun_fa_q, 0.0f);
    std::vector<float> PT(KV * neurun_fa_q, 0.0f);
    for (int i = 0; i < R; ++i) {
        for (int d = 0; d < DK; ++d) {
            QT[d * neurun_fa_q + i] = Q[i * DK + d];
        }
        for (int j = 0; j < KV; ++j) {
            PT[j * neurun_fa_q + i] = P[i * KV + j];
        }
    }
    std::vector<float> kq(R * KV, NAN);
    std::vector<float> vkq(C0);
    neurun_fa_sme_step(PT.data(), V.data(), vkq.data(), DV, QT.data(), K.data(), kq.data(), DK, R);

    return memcmp(kq_ref.data(), kq.data(), kq.size() * sizeof(float)) == 0 &&
           memcmp(vkq_ref.data(), vkq.data(), vkq.size() * sizeof(float)) == 0;
}

bool neurun_fa_sme_enabled() {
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
        const uint64_t words = neurun_fa_sme_words();
        if (words != 16) {
            GGML_LOG_DEBUG("neutts fa: %d-bit SME vectors, not 512: products on NEON\n", (int) (32 * words));
            return false;
        }
        if (!neurun_fa_sme_selftest()) {
            GGML_LOG_WARN("%s: SME products differ from simd_gemm, flash attention stays on NEON\n", __func__);
            return false;
        }
        GGML_LOG_DEBUG("neutts fa: QK and PV products on SME (FMOPA) instead of simd_gemm\n");
        return true;
    }();
    return enabled;
}

}

#endif
#endif

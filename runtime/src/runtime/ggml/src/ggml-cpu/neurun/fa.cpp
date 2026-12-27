#ifndef NEURUN_FA_TILES
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE) && !defined(_MSC_VER)
#define NEURUN_FA_TILES 1
#else
#define NEURUN_FA_TILES 0
#endif
#endif

#if NEURUN_FA_TILES

#include <arm_neon.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(GGML_SIMD) && GGML_F32_EPR == 4
#define NEURUN_FA_TILES_ON 1

#if defined(__APPLE__) && defined(__clang__) && __clang_major__ >= 17 && defined(__ARM_FEATURE_DOTPROD) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__has_include)
#if __has_include(<arm_sme.h>)
#define NEURUN_FA_SME 1
#endif
#endif
#ifndef NEURUN_FA_SME
#define NEURUN_FA_SME 0
#endif

namespace {

constexpr int neurun_fa_q  = ggml_fa_tile_config::Q;
constexpr int neurun_fa_kv = ggml_fa_tile_config::KV;

static_assert(neurun_fa_q % 4 == 0 && neurun_fa_kv % 4 == 0, "tiles must be whole 4-float vectors");

constexpr uint16_t neurun_f16_ninf = 0xFC00;

inline float32x4_t neurun_f16x4(const ggml_fp16_t * p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

bool neurun_fa_ok(const ggml_compute_params * params, const ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (ggml_prec_get_acc(dst)) {
        case GGML_PREC_UNDEFINED:
        case GGML_PREC_F32:
        case GGML_PREC_BF16:
            break;
        default:
            return false;
    }

    float scale         = 0.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    return !params->use_ref && !ggml_is_numa() && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 &&
           v->type == GGML_TYPE_F16 && q->ne[1] >= neurun_fa_q && v->ne[0] % GGML_F32_EPR == 0 &&
           mask != nullptr && mask->type == GGML_TYPE_F16 && dst->src[4] == nullptr && dst->src[5] == nullptr &&
           max_bias == 0.0f && logit_softcap == 0.0f && scale > 0.0f && scale <= FLT_MAX &&
           q->nb[0] == sizeof(float) && k->nb[0] == sizeof(ggml_fp16_t) && v->nb[0] == sizeof(ggml_fp16_t) &&
           mask->nb[0] == sizeof(ggml_fp16_t) && dst->nb[0] == sizeof(float);
}

bool neurun_fa_live(const char * mask_head, size_t nbm1, int64_t q0, int rows, int64_t ic, int kv_tile) {
    const uint16x8_t ninf = vdupq_n_u16(neurun_f16_ninf);
    for (int tq = 0; tq < rows; tq++) {
        const uint16_t * mp = (const uint16_t *) (mask_head + (q0 + tq) * nbm1) + ic;
        int              tk = 0;
        for (; tk + 8 <= kv_tile; tk += 8) {
            if (vmaxvq_u16(veorq_u16(vld1q_u16(mp + tk), ninf)) != 0) {
                return true;
            }
        }
        for (; tk < kv_tile; tk++) {
            if (mp[tk] != neurun_f16_ninf) {
                return true;
            }
        }
    }
    return false;
}

void neurun_fa_scores(float * KQ, const char * mask_head, size_t nbm1, int64_t q0, int rows, int64_t ic,
                      int kv_tile, float scale, float * row_max) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (int tq = 0; tq < rows; tq++) {
        const ggml_fp16_t * mp = (const ggml_fp16_t *) (mask_head + (q0 + tq) * nbm1) + ic;
        float *             kq = KQ + tq * neurun_fa_kv;
        float32x4_t         mx = vdupq_n_f32(-INFINITY);
        int                 tk = 0;
        for (; tk + 4 <= kv_tile; tk += 4) {
            const float32x4_t s = vmulq_f32(vld1q_f32(kq + tk), vscale);
            const float32x4_t x = vaddq_f32(s, neurun_f16x4(mp + tk));
            vst1q_f32(kq + tk, x);
            mx = vmaxq_f32(mx, x);
        }
        float m = vmaxvq_f32(mx);
        for (; tk < kv_tile; tk++) {
            const float s = kq[tk] * scale;
            const float x = s + GGML_CPU_FP16_TO_FP32(mp[tk]);
            kq[tk]        = x;
            m             = MAX(m, x);
        }
        for (; tk < neurun_fa_kv; tk++) {
            kq[tk] = -INFINITY;
        }
        row_max[tq] = m;
    }
}

void neurun_fa_pack_k(const char * k_head, size_t nbk1, int64_t ic, int kv_tile, int64_t DK, float * K_f32) {
    int tk = 0;
    for (; tk + 4 <= kv_tile; tk += 4) {
        const ggml_fp16_t * r0 = (const ggml_fp16_t *) (k_head + (ic + tk + 0) * nbk1);
        const ggml_fp16_t * r1 = (const ggml_fp16_t *) (k_head + (ic + tk + 1) * nbk1);
        const ggml_fp16_t * r2 = (const ggml_fp16_t *) (k_head + (ic + tk + 2) * nbk1);
        const ggml_fp16_t * r3 = (const ggml_fp16_t *) (k_head + (ic + tk + 3) * nbk1);
        int64_t             dk = 0;
        for (; dk + 4 <= DK; dk += 4) {
            const float32x4_t a0 = neurun_f16x4(r0 + dk);
            const float32x4_t a1 = neurun_f16x4(r1 + dk);
            const float32x4_t a2 = neurun_f16x4(r2 + dk);
            const float32x4_t a3 = neurun_f16x4(r3 + dk);

            const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(a0, a1));
            const float64x2_t t1 = vreinterpretq_f64_f32(vtrn2q_f32(a0, a1));
            const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(a2, a3));
            const float64x2_t t3 = vreinterpretq_f64_f32(vtrn2q_f32(a2, a3));
            float *           o  = K_f32 + dk * neurun_fa_kv + tk;
            vst1q_f32(o + 0 * neurun_fa_kv, vreinterpretq_f32_f64(vzip1q_f64(t0, t2)));
            vst1q_f32(o + 1 * neurun_fa_kv, vreinterpretq_f32_f64(vzip1q_f64(t1, t3)));
            vst1q_f32(o + 2 * neurun_fa_kv, vreinterpretq_f32_f64(vzip2q_f64(t0, t2)));
            vst1q_f32(o + 3 * neurun_fa_kv, vreinterpretq_f32_f64(vzip2q_f64(t1, t3)));
        }
        for (; dk < DK; dk++) {
            K_f32[dk * neurun_fa_kv + tk + 0] = GGML_CPU_FP16_TO_FP32(r0[dk]);
            K_f32[dk * neurun_fa_kv + tk + 1] = GGML_CPU_FP16_TO_FP32(r1[dk]);
            K_f32[dk * neurun_fa_kv + tk + 2] = GGML_CPU_FP16_TO_FP32(r2[dk]);
            K_f32[dk * neurun_fa_kv + tk + 3] = GGML_CPU_FP16_TO_FP32(r3[dk]);
        }
    }
    for (; tk < kv_tile; tk++) {
        const ggml_fp16_t * r = (const ggml_fp16_t *) (k_head + (ic + tk) * nbk1);
        for (int64_t dk = 0; dk < DK; dk++) {
            K_f32[dk * neurun_fa_kv + tk] = GGML_CPU_FP16_TO_FP32(r[dk]);
        }
    }
}

void neurun_fa_tile(const ggml_compute_params * params, ggml_tensor * dst, int64_t ir0, int64_t ir1) {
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
    const int rows      = (tile_rows + 3) & ~3;
    GGML_ASSERT(tile_rows > 0 && rows <= neurun_fa_q && iq1 + tile_rows <= neq1);

    float S[neurun_fa_q];
    float M[neurun_fa_q];
    float row_max[neurun_fa_q];
    for (int i = 0; i < tile_rows; ++i) {
        S[i] = 0.;
        M[i] = -INFINITY;
    }

    float * base   = (float *) params->wdata +
                   params->ith * (neurun_fa_q * DK + 2 * neurun_fa_q * neurun_fa_kv + neurun_fa_q * DV +
                                  neurun_fa_kv * DV + neurun_fa_kv * DK + CACHE_LINE_SIZE_F32);
    float * Q_f32  = base;
    float * KQ     = Q_f32 + neurun_fa_q * DK;
    float * mask32 = KQ + neurun_fa_q * neurun_fa_kv;
    float * VKQ32  = mask32 + neurun_fa_q * neurun_fa_kv;
    float * V32    = VKQ32 + neurun_fa_q * DV;
    float * K_f32  = V32 + neurun_fa_kv * DV;

    memset(VKQ32, 0, rows * DV * sizeof(float));

    const int ik3 = iq3 / rk3;
    const int ik2 = iq2 / rk2;

    const int iv3 = iq3 / rv3;
    const int iv2 = iq2 / rv2;

    for (int tq = 0; tq < tile_rows; tq++) {
        const float * pq = (const float *) ((const char *) q->data + ((iq1 + tq) * nbq1 + iq2 * nbq2 + iq3 * nbq3));
        memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
    }
    for (int tq = tile_rows; tq < rows; tq++) {
        memset(Q_f32 + tq * DK, 0, DK * sizeof(float));
    }

    memset(K_f32, 0, DK * neurun_fa_kv * sizeof(float));
    memset(V32, 0, neurun_fa_kv * DV * sizeof(float));

    const char * mask_head = (const char *) mask->data + (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3];
    const char * k_head    = (const char *) k->data + ik2 * nbk2 + ik3 * nbk3;
    const char * v_head    = (const char *) v->data + iv2 * nbv2 + iv3 * nbv3;

    for (int64_t ic = 0; ic < nek1; ic += neurun_fa_kv) {
        const int kv_tile = (int) std::min((int64_t) neurun_fa_kv, nek1 - ic);

        if (!neurun_fa_live(mask_head, mask->nb[1], iq1, tile_rows, ic, kv_tile)) {
            continue;
        }

        neurun_fa_pack_k(k_head, nbk1, ic, kv_tile, DK, K_f32);

        memset(KQ, 0, rows * neurun_fa_kv * sizeof(float));
        simd_gemm(KQ, Q_f32, K_f32, rows, DK, neurun_fa_kv);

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

        for (int tk = 0; tk < kv_tile; tk++) {
            const ggml_fp16_t * vr  = (const ggml_fp16_t *) (v_head + (ic + tk) * nbv1);
            float *             out = V32 + tk * DV;
            int64_t             d   = 0;
            for (; d + 4 <= DV; d += 4) {
                vst1q_f32(out + d, neurun_f16x4(vr + d));
            }
            for (; d < DV; d++) {
                out[d] = GGML_CPU_FP16_TO_FP32(vr[d]);
            }
        }
        for (int tq = 0; tq < rows; tq++) {
            if (tq >= tile_rows || skip[tq]) {
                memset(KQ + tq * neurun_fa_kv, 0, neurun_fa_kv * sizeof(float));
            }
        }
        simd_gemm(VKQ32, KQ, V32, rows, neurun_fa_kv, DV);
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

#if NEURUN_FA_SME

void neurun_fa_tile_sme(const ggml_compute_params * params, ggml_tensor * dst, int64_t ir0, int64_t ir1);
bool neurun_fa_sme_enabled();
#endif

void neurun_fa(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const int64_t       neq1  = q->ne[1];
    const int64_t       tiles = (neq1 + neurun_fa_q - 1) / neurun_fa_q;
    const int64_t       jobs  = tiles * q->ne[2] * q->ne[3];
#if NEURUN_FA_SME
    const bool sme = dst->src[2]->ne[0] % 64 == 0 && q->ne[0] % 4 == 0 && neurun_fa_sme_enabled();
#endif

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t head = job / tiles;
        const int64_t ir0  = head * neq1 + job % tiles * neurun_fa_q;
        const int64_t ir1  = std::min(ir0 + neurun_fa_q, (head + 1) * neq1);
#if NEURUN_FA_SME
        if (sme) {
            neurun_fa_tile_sme(params, dst, ir0, ir1);
            continue;
        }
#endif
        neurun_fa_tile(params, dst, ir0, ir1);
    }
}

}

#endif

#endif

namespace {

[[maybe_unused]] bool neurun_fa_try(const ggml_compute_params * params, ggml_tensor * dst) {
#if defined(NEURUN_FA_TILES_ON)
    if (neurun_fa_ok(params, dst)) {
        neurun_fa(params, dst);
        return true;
    }
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
#endif
    return false;
}

}

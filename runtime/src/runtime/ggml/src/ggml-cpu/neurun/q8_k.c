#if NEURUN_Q8_K_NEON

#include <arm_neon.h>

void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);

void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    block_q8_K * GGML_RESTRICT y = vy;

    for (int64_t i = 0; i < nb; i++, x += QK_K) {

        float32x4_t hi0 = vld1q_f32(x + 0);
        float32x4_t hi1 = vld1q_f32(x + 4);
        float32x4_t lo0 = hi0;
        float32x4_t lo1 = hi1;
        for (int j = 8; j < QK_K; j += 8) {
            const float32x4_t v0 = vld1q_f32(x + j + 0);
            const float32x4_t v1 = vld1q_f32(x + j + 4);
            hi0 = vmaxq_f32(hi0, v0);
            hi1 = vmaxq_f32(hi1, v1);
            lo0 = vminq_f32(lo0, v0);
            lo1 = vminq_f32(lo1, v1);
        }
        const float hi = vmaxvq_f32(vmaxq_f32(hi0, hi1));
        const float lo = vminvq_f32(vminq_f32(lo0, lo1));

        if (hi != hi || lo != lo) {
            quantize_row_q8_K_ref(x, y + i, QK_K);
            continue;
        }
        const float amax = hi >= -lo ? hi : -lo;
        if (!(amax > 0.0f && amax <= FLT_MAX)) {
            quantize_row_q8_K_ref(x, y + i, QK_K);
            continue;
        }

        float max;
        if (hi == amax && -lo == amax) {
            int j = 0;
            while (fabsf(x[j]) != amax) {
                j++;
            }
            max = x[j];
        } else {
            max = hi == amax ? hi : lo;
        }

        const float iscale = -127.f/max;
        if (!(fabsf(iscale) <= FLT_MAX)) {
            quantize_row_q8_K_ref(x, y + i, QK_K);
            continue;
        }

        const float32x4_t vis  = vdupq_n_f32(iscale);
        const int32x4_t   v127 = vdupq_n_s32(127);
        for (int j = 0; j < QK_K; j += 16) {
            const int32x4_t q0 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + j +  0), vis)), v127);
            const int32x4_t q1 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + j +  4), vis)), v127);
            const int32x4_t q2 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + j +  8), vis)), v127);
            const int32x4_t q3 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + j + 12), vis)), v127);
            const int16x8_t h0 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            const int16x8_t h1 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            const int8x16_t q8 = vcombine_s8(vmovn_s16(h0), vmovn_s16(h1));
            vst1q_s8(y[i].qs + j, q8);
            y[i].bsums[j/16] = vaddlvq_s8(q8);
        }
        y[i].d = 1/iscale;
    }
}

#endif

// vmath.h - exp and sin of several floats at once: 4 with Arm's NEON, 8 with AVX2. The GELU and snake activations
// use them on every value, and calling std::exp and std::sin one value at a time is much slower.
//
// The method and the constants are Arm's, from https://github.com/ARM-software/optimized-routines (the AdvSIMD expf and
// sinf; expf through ggml's ggml_v_expf):
//   Copyright (c) 1999-2022, Arm Limited. SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
//
//   v_expf  x = n ln 2 + b, so e^x = 2^n e^b. A polynomial gives e^b, and n goes straight into the float's exponent
//           bits. Within 2 units in the last place; above 88.38 it gives infinity, below -103.97 zero.
//   v_sinf  x = n pi + r, with r between -pi/2 and pi/2. An odd polynomial gives sin r, and the sign flips when n is
//           odd. Within 2 units in the last place; values from 2^20 up go to std::sin.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON)
#define MTTS_OPS_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define MTTS_OPS_AVX2 1
#include <immintrin.h>
#endif

namespace minitts::ops {

#if defined(MTTS_OPS_NEON)

inline float32x4_t v_expf(float32x4_t x) {
    const float32x4_t r = vdupq_n_f32(0x1.8p23f);
    const float32x4_t z = vfmaq_f32(r, x, vdupq_n_f32(0x1.715476p+0f));
    const float32x4_t n = vsubq_f32(z, r);
    const float32x4_t b = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0x1.62e4p-1f)), n, vdupq_n_f32(0x1.7f7d1cp-20f));
    const uint32x4_t e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    const float32x4_t k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1))));
    const uint32x4_t c = vcagtq_f32(n, vdupq_n_f32(126));
    const float32x4_t u = vmulq_f32(b, b);
    const float32x4_t j = vfmaq_f32(vmulq_f32(vdupq_n_f32(0x1.ffffecp-1f), b),
                                    vfmaq_f32(vfmaq_f32(vdupq_n_f32(0x1.fffdb6p-2f), vdupq_n_f32(0x1.555e66p-3f), b),
                                              vfmaq_f32(vdupq_n_f32(0x1.573e2ep-5f), vdupq_n_f32(0x1.0e4020p-7f), b), u),
                                    u);
    if (!vpaddd_u64(vreinterpretq_u64_u32(c))) return vfmaq_f32(k, j, k);
    const uint32x4_t d = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x82000000));
    const float32x4_t s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f000000)));
    const float32x4_t s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    return vbslq_f32(vcagtq_f32(n, vdupq_n_f32(192)), vmulq_f32(s1, s1),
                     vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)));
}

inline float32x4_t v_sinf(float32x4_t x) {
    const float32x4_t n = vrndaq_f32(vmulq_f32(x, vdupq_n_f32(0x1.45f306p-2f)));
    const uint32x4_t odd = vshlq_n_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(n)), 31);
    float32x4_t r = vfmsq_f32(x, vdupq_n_f32(0x1.921fb6p+1f), n);
    r = vfmsq_f32(r, vdupq_n_f32(-0x1.777a5cp-24f), n);
    r = vfmsq_f32(r, vdupq_n_f32(-0x1.ee59dap-49f), n);
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t y = vfmaq_f32(vdupq_n_f32(-0x1.9f42eap-13f), vdupq_n_f32(0x1.5b2e76p-19f), r2);
    y = vfmaq_f32(vdupq_n_f32(0x1.110df4p-7f), y, r2);
    y = vfmaq_f32(vdupq_n_f32(-0x1.555548p-3f), y, r2);
    y = vfmaq_f32(r, vmulq_f32(y, r2), r);
    y = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(y), odd));
    const uint32x4_t big = vcageq_f32(x, vdupq_n_f32(0x1p20f));
    if (vmaxvq_u32(big) != 0) {
        float xs[4], ys[4];
        uint32_t bs[4];
        vst1q_f32(xs, x);
        vst1q_f32(ys, y);
        vst1q_u32(bs, big);
        for (int i = 0; i < 4; ++i)
            if (bs[i]) ys[i] = std::sin(xs[i]);
        y = vld1q_f32(ys);
    }
    return y;
}

#elif defined(MTTS_OPS_AVX2)

inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f), mag = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256 an = _mm256_and_ps(n, mag), c = _mm256_cmp_ps(an, _mm256_set1_ps(126), _CMP_GT_OQ);
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 lo = _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f));
    const __m256 hi = _mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f));
    const __m256 j = _mm256_fmadd_ps(_mm256_fmadd_ps(hi, u, lo), u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(c)) return _mm256_fmadd_ps(j, k, k);
    const __m256i d = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                       _mm256_set1_epi32((int) 0x82000000));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(d, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, d));
    const __m256 far = _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1);
    const __m256 y = _mm256_blendv_ps(_mm256_fmadd_ps(k, j, k), far, c);
    return _mm256_blendv_ps(y, _mm256_mul_ps(s1, s1), _mm256_cmp_ps(an, _mm256_set1_ps(192), _CMP_GT_OQ));
}

inline __m256 v_sinf(__m256 x) {
    const __m256 sign = _mm256_set1_ps(-0.0f), p = _mm256_mul_ps(x, _mm256_set1_ps(0x1.45f306p-2f));
    // to the nearest integer; a half may round the other way from NEON's, which leaves r at +-pi/2 all the same
    const __m256 n = _mm256_round_ps(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i odd = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 31);
    __m256 r = _mm256_fnmadd_ps(_mm256_set1_ps(0x1.921fb6p+1f), n, x);
    r = _mm256_fnmadd_ps(_mm256_set1_ps(-0x1.777a5cp-24f), n, r);
    r = _mm256_fnmadd_ps(_mm256_set1_ps(-0x1.ee59dap-49f), n, r);
    const __m256 r2 = _mm256_mul_ps(r, r);
    __m256 y = _mm256_fmadd_ps(_mm256_set1_ps(0x1.5b2e76p-19f), r2, _mm256_set1_ps(-0x1.9f42eap-13f));
    y = _mm256_fmadd_ps(y, r2, _mm256_set1_ps(0x1.110df4p-7f));
    y = _mm256_fmadd_ps(y, r2, _mm256_set1_ps(-0x1.555548p-3f));
    y = _mm256_fmadd_ps(_mm256_mul_ps(y, r2), r, r);
    y = _mm256_xor_ps(y, _mm256_castsi256_ps(odd));
    const int big = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign, x), _mm256_set1_ps(0x1p20f), _CMP_GE_OQ));
    if (big) {
        float xs[8], ys[8];
        _mm256_storeu_ps(xs, x);
        _mm256_storeu_ps(ys, y);
        for (int i = 0; i < 8; ++i)
            if (big >> i & 1) ys[i] = std::sin(xs[i]);
        y = _mm256_loadu_ps(ys);
    }
    return y;
}

#endif

}   // namespace minitts::ops

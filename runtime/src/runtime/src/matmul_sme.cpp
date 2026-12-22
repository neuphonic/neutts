#include "matmul_chain.h"

#if NEURUN_CHAIN_SME

#include <arm_sme.h>
#include <sys/sysctl.h>

#include <cstdlib>

namespace neurun::chain {

namespace {

#define NEURUN_CHAIN_SME_FN __attribute__((target("sme")))

template <bool LOAD>
NEURUN_CHAIN_SME_FN __attribute__((always_inline)) inline void block32(const Seg * segs, int nseg, int64_t ldx,
                                                                       int64_t t0, float * out)
    __arm_streaming __arm_inout("za") {
    const svbool_t pw = svptrue_b32();
    if constexpr (LOAD) {
        for (uint32_t r = 0; r < 16; ++r) {
            svld1_hor_za32(0, r, pw, out + r * 32);
            svld1_hor_za32(1, r, pw, out + r * 32 + 16);
            svld1_hor_za32(2, r, pw, out + (r + 16) * 32);
            svld1_hor_za32(3, r, pw, out + (r + 16) * 32 + 16);
        }
    } else {
        svzero_za();
    }
    for (int s = 0; s < nseg; ++s) {
        const float * xt = segs[s].XT + t0, * wt = segs[s].WT;
        for (int64_t k = 0; k < segs[s].K; ++k, xt += ldx, wt += 32) {
            const svfloat32_t a0 = svld1_f32(pw, xt);
            const svfloat32_t a1 = svld1_f32(pw, xt + 16);
            const svfloat32_t b0 = svld1_f32(pw, wt);
            const svfloat32_t b1 = svld1_f32(pw, wt + 16);
            svmopa_za32_f32_m(0, pw, pw, a0, b0);
            svmopa_za32_f32_m(1, pw, pw, a0, b1);
            svmopa_za32_f32_m(2, pw, pw, a1, b0);
            svmopa_za32_f32_m(3, pw, pw, a1, b1);
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, pw, out + r * 32);
        svst1_hor_za32(1, r, pw, out + r * 32 + 16);
        svst1_hor_za32(2, r, pw, out + (r + 16) * 32);
        svst1_hor_za32(3, r, pw, out + (r + 16) * 32 + 16);
    }
}

template <bool LOAD>
NEURUN_CHAIN_SME_FN __attribute__((always_inline)) inline void block16(const Seg * segs, int nseg, int64_t ldx,
                                                                       int64_t t0, float * out)
    __arm_streaming __arm_inout("za") {
    const svbool_t pw = svptrue_b32();
    if constexpr (LOAD) {
        for (uint32_t r = 0; r < 16; ++r) {
            svld1_hor_za32(0, r, pw, out + r * 32);
            svld1_hor_za32(1, r, pw, out + (r + 16) * 32);
            svld1_hor_za32(2, r, pw, out + (r + 32) * 32);
            svld1_hor_za32(3, r, pw, out + (r + 48) * 32);
        }
    } else {
        svzero_za();
    }
    for (int s = 0; s < nseg; ++s) {
        const float * xt = segs[s].XT + t0, * wt = segs[s].WT;
        for (int64_t k = 0; k < segs[s].K; ++k, xt += ldx, wt += 32) {
            const svfloat32_t b = svld1_f32(pw, wt);
            svmopa_za32_f32_m(0, pw, pw, svld1_f32(pw, xt), b);
            svmopa_za32_f32_m(1, pw, pw, svld1_f32(pw, xt + 16), b);
            svmopa_za32_f32_m(2, pw, pw, svld1_f32(pw, xt + 32), b);
            svmopa_za32_f32_m(3, pw, pw, svld1_f32(pw, xt + 48), b);
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, pw, out + r * 32);
        svst1_hor_za32(1, r, pw, out + (r + 16) * 32);
        svst1_hor_za32(2, r, pw, out + (r + 32) * 32);
        svst1_hor_za32(3, r, pw, out + (r + 48) * 32);
    }
}

#define NEURUN_CHAIN_SME2_FN __attribute__((target("sme2")))

NEURUN_CHAIN_SME2_FN __attribute__((always_inline)) inline void mopa32(svbool_t pw, svfloat32x2_t a, svfloat32x2_t b)
    __arm_streaming __arm_inout("za") {
    svmopa_za32_f32_m(0, pw, pw, svget2_f32(a, 0), svget2_f32(b, 0));
    svmopa_za32_f32_m(1, pw, pw, svget2_f32(a, 0), svget2_f32(b, 1));
    svmopa_za32_f32_m(2, pw, pw, svget2_f32(a, 1), svget2_f32(b, 0));
    svmopa_za32_f32_m(3, pw, pw, svget2_f32(a, 1), svget2_f32(b, 1));
}

NEURUN_CHAIN_SME2_FN __attribute__((always_inline)) inline void mopa16(svbool_t pw, svfloat32x4_t a, svfloat32_t b)
    __arm_streaming __arm_inout("za") {
    svmopa_za32_f32_m(0, pw, pw, svget4_f32(a, 0), b);
    svmopa_za32_f32_m(1, pw, pw, svget4_f32(a, 1), b);
    svmopa_za32_f32_m(2, pw, pw, svget4_f32(a, 2), b);
    svmopa_za32_f32_m(3, pw, pw, svget4_f32(a, 3), b);
}

template <bool LOAD>
NEURUN_CHAIN_SME2_FN __attribute__((always_inline)) inline void block32_x(const Seg * segs, int nseg, int64_t ldx,
                                                                          int64_t t0, float * out)
    __arm_streaming __arm_inout("za") {
    const svbool_t  pw = svptrue_b32();
    const svcount_t pc = svptrue_c32();
    if constexpr (LOAD) {
        for (uint32_t r = 0; r < 16; ++r) {
            svld1_hor_za32(0, r, pw, out + r * 32);
            svld1_hor_za32(1, r, pw, out + r * 32 + 16);
            svld1_hor_za32(2, r, pw, out + (r + 16) * 32);
            svld1_hor_za32(3, r, pw, out + (r + 16) * 32 + 16);
        }
    } else {
        svzero_za();
    }
    for (int s = 0; s < nseg; ++s) {
        const float * xt = segs[s].XT + t0, * wt = segs[s].WT;
        const int64_t K = segs[s].K;
        int64_t k = 0;
        for (; k + 4 <= K; k += 4, xt += 4 * ldx, wt += 4 * 32) {
            const svfloat32x2_t a0 = svld1_f32_x2(pc, xt), b0 = svld1_f32_x2(pc, wt);
            const svfloat32x2_t a1 = svld1_f32_x2(pc, xt + ldx), b1 = svld1_f32_x2(pc, wt + 32);
            const svfloat32x2_t a2 = svld1_f32_x2(pc, xt + 2 * ldx), b2 = svld1_f32_x2(pc, wt + 64);
            const svfloat32x2_t a3 = svld1_f32_x2(pc, xt + 3 * ldx), b3 = svld1_f32_x2(pc, wt + 96);
            mopa32(pw, a0, b0);
            mopa32(pw, a1, b1);
            mopa32(pw, a2, b2);
            mopa32(pw, a3, b3);
        }
        for (; k < K; ++k, xt += ldx, wt += 32) mopa32(pw, svld1_f32_x2(pc, xt), svld1_f32_x2(pc, wt));
    }
    for (uint32_t r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, pw, out + r * 32);
        svst1_hor_za32(1, r, pw, out + r * 32 + 16);
        svst1_hor_za32(2, r, pw, out + (r + 16) * 32);
        svst1_hor_za32(3, r, pw, out + (r + 16) * 32 + 16);
    }
}

template <bool LOAD>
NEURUN_CHAIN_SME2_FN __attribute__((always_inline)) inline void block16_x(const Seg * segs, int nseg, int64_t ldx,
                                                                          int64_t t0, float * out)
    __arm_streaming __arm_inout("za") {
    const svbool_t  pw = svptrue_b32();
    const svcount_t pc = svptrue_c32();
    if constexpr (LOAD) {
        for (uint32_t r = 0; r < 16; ++r) {
            svld1_hor_za32(0, r, pw, out + r * 32);
            svld1_hor_za32(1, r, pw, out + (r + 16) * 32);
            svld1_hor_za32(2, r, pw, out + (r + 32) * 32);
            svld1_hor_za32(3, r, pw, out + (r + 48) * 32);
        }
    } else {
        svzero_za();
    }
    for (int s = 0; s < nseg; ++s) {
        const float * xt = segs[s].XT + t0, * wt = segs[s].WT;
        const int64_t K = segs[s].K;
        int64_t k = 0;
        for (; k + 2 <= K; k += 2, xt += 2 * ldx, wt += 2 * 32) {
            const svfloat32x4_t a0 = svld1_f32_x4(pc, xt);
            const svfloat32_t   b0 = svld1_f32(pw, wt);
            const svfloat32x4_t a1 = svld1_f32_x4(pc, xt + ldx);
            const svfloat32_t   b1 = svld1_f32(pw, wt + 32);
            mopa16(pw, a0, b0);
            mopa16(pw, a1, b1);
        }
        for (; k < K; ++k, xt += ldx, wt += 32) mopa16(pw, svld1_f32_x4(pc, xt), svld1_f32(pw, wt));
    }
    for (uint32_t r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, pw, out + r * 32);
        svst1_hor_za32(1, r, pw, out + (r + 16) * 32);
        svst1_hor_za32(2, r, pw, out + (r + 32) * 32);
        svst1_hor_za32(3, r, pw, out + (r + 48) * 32);
    }
}

NEURUN_CHAIN_SME_FN uint64_t streaming_words() {
    return svcntsw();
}

__arm_locally_streaming __arm_new("za") NEURUN_CHAIN_SME_FN void sme1_panel(const Seg * segs, int nseg, int64_t ldx,
                                                                            float * out, int64_t ncols, int64_t rows,
                                                                            bool load) {
    if (rows <= 16 && ncols % 64 == 0) {
        for (int64_t t = 0; t < ncols; t += 64) {
            if (load) block16<true>(segs, nseg, ldx, t, out + t * 32);
            else block16<false>(segs, nseg, ldx, t, out + t * 32);
        }
    } else {
        for (int64_t t = 0; t < ncols; t += 32) {
            if (load) block32<true>(segs, nseg, ldx, t, out + t * 32);
            else block32<false>(segs, nseg, ldx, t, out + t * 32);
        }
    }
}

__arm_locally_streaming __arm_new("za") NEURUN_CHAIN_SME2_FN void sme2_panel(const Seg * segs, int nseg, int64_t ldx,
                                                                             float * out, int64_t ncols, int64_t rows,
                                                                             bool load) {
    if (rows <= 16 && ncols % 64 == 0) {
        for (int64_t t = 0; t < ncols; t += 64) {
            if (load) block16_x<true>(segs, nseg, ldx, t, out + t * 32);
            else block16_x<false>(segs, nseg, ldx, t, out + t * 32);
        }
    } else {
        for (int64_t t = 0; t < ncols; t += 32) {
            if (load) block32_x<true>(segs, nseg, ldx, t, out + t * 32);
            else block32_x<false>(segs, nseg, ldx, t, out + t * 32);
        }
    }
}

}

bool sme_present() {
    int sme = 0;
    size_t size = sizeof sme;
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, nullptr, 0) != 0 || sme == 0) return false;
    return streaming_words() == 16;
}

bool sme2_loads() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        if (env && env[0] == '0' && env[1] == '\0') return false;
        int sme2 = 0;
        size_t size = sizeof sme2;
        return sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &size, nullptr, 0) == 0 && sme2 != 0;
    }();
    return on;
}

void sme_panel(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows, bool load) {
    if (sme2_loads()) sme2_panel(segs, nseg, ldx, out, ncols, rows, load);
    else sme1_panel(segs, nseg, ldx, out, ncols, rows, load);
}

}

#endif

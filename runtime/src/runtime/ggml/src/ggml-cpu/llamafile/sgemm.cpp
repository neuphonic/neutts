#if defined(__clang__) && __clang_major__ >= 18 && defined(__aarch64__) && defined(__linux__) &&           \
    defined(__ARM_NEON) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ &&             \
    !defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_SVE)
#define NEURUN_Q8_0_SDOT 1
#else
#define NEURUN_Q8_0_SDOT 0
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD) &&                        \
    !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_SVE) && !defined(_MSC_VER) &&                \
    !defined(__AVX__) && !defined(__AVX2__) && !defined(__AVX512F__)
#define NEURUN_Q8_0_DYN 1
#else
#define NEURUN_Q8_0_DYN 0
#endif

#if NEURUN_Q8_0_DYN && defined(__clang__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && \
    (defined(__APPLE__) || (defined(__linux__) && __clang_major__ >= 18))
#define NEURUN_Q8_0_MMLA 1
#else
#define NEURUN_Q8_0_MMLA 0
#endif

#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__) && defined(__ARM_NEON) &&                     \
    defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && defined(__ARM_FEATURE_DOTPROD) &&      \
    !defined(__ARM_FEATURE_MATMUL_INT8) && !defined(__ARM_FEATURE_SVE)
#define NEURUN_Q4_K_APPLE 1
#else
#define NEURUN_Q4_K_APPLE 0
#endif

#define NEURUN_Q4_K (NEURUN_Q8_0_SDOT || NEURUN_Q4_K_APPLE)

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__ARM_FP16_FORMAT_IEEE) &&  \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(__ARM_FEATURE_SVE) && !defined(_MSC_VER) &&           \
    defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define NEURUN_F16_F32 1
#else
#define NEURUN_F16_F32 0
#endif

#if defined(__APPLE__) && defined(__clang__) && __clang_major__ >= 17 && defined(__ARM_FEATURE_DOTPROD) && \
    defined(__has_include)
#if __has_include(<arm_sme.h>)
#define NEURUN_SME 1
#endif
#endif
#ifndef NEURUN_SME
#define NEURUN_SME 0
#endif
#define NEURUN_Q4_K_SME (NEURUN_Q4_K_APPLE && NEURUN_SME)
#define NEURUN_F16_SME  (NEURUN_F16_F32 && NEURUN_SME)
#define NEURUN_Q8_0_SME (NEURUN_Q8_0_MMLA && NEURUN_SME)

#ifndef NEURUN_SGEMM_QUANT_ONLY
#define NEURUN_SGEMM_QUANT_ONLY 0
#endif

#if defined(NEURUN_X86_KERNELS) && (defined(__x86_64__) || defined(_M_X64))
#define NEURUN_Q8_0_X86 1
#else
#define NEURUN_Q8_0_X86 0
#endif

#define NEURUN_SGEMM (NEURUN_Q8_0_SDOT || NEURUN_Q8_0_DYN || NEURUN_Q4_K || NEURUN_F16_F32 || NEURUN_SGEMM_QUANT_ONLY || \
                      NEURUN_Q8_0_X86)

#if NEURUN_SGEMM
#define llamafile_sgemm llamafile_sgemm_upstream
#endif

#include "sgemm.upstream.cpp"

#if NEURUN_SGEMM
#undef llamafile_sgemm

#include "../quants.h"
#include "ggml-cpu.h"

#include "../neurun/arm.h"
#if NEURUN_Q4_K_SME || NEURUN_F16_SME || NEURUN_Q8_0_SME
#include "../neurun/sme.h"
#endif

#include "../neurun/q8_0_armv8.cpp"
#include "../neurun/q8_0_dotprod.cpp"
#include "../neurun/q8_0_panels.cpp"
#include "../neurun/q8_0_i8mm.cpp"
#include "../neurun/q8_0_sme.cpp"
#include "../neurun/q8_0_x86.cpp"
#include "../neurun/f16_x86.cpp"
#include "../neurun/q4_k.cpp"
#include "../neurun/q4_k_sme.cpp"
#include "../neurun/f32.cpp"
#include "../neurun/f16.cpp"
#include "../neurun/f16_sme.cpp"

extern "C" bool llamafile_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                                const void * A, int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc,
                                int Atype, int Btype, int Ctype);

extern "C" bool llamafile_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                                const void * A, int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc,
                                int Atype, int Btype, int Ctype) {
#if NEURUN_SGEMM_QUANT_ONLY
    if (Atype == GGML_TYPE_F32 || Atype == GGML_TYPE_BF16) {
        return false;
    }
    if (Atype == GGML_TYPE_F16) {
#if NEURUN_F16_F32
        return neurun_f16_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype);
#elif NEURUN_Q8_0_X86
        return neurun_f16_x86_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype);
#else
        return false;
#endif
    }
#endif
#if NEURUN_Q8_0_X86
    if (neurun_q8_0_x86_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype) ||
        neurun_f16_x86_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
#endif
#if NEURUN_Q8_0_SDOT
    if (neurun_q8_0_sdot_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
#endif
#if NEURUN_Q8_0_DYN
    if (neurun_pnl_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
    if (neurun_pnl_owns(m, k, A, lda, Atype)) {
        return false;
    }
    if (neurun_few_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
    if (neurun_dyn_f32_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
    if (neurun_dyn_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
#endif
#if NEURUN_Q4_K
    if (neurun_q4_K_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
#endif
#if NEURUN_Q8_0_SDOT
    if (neurun_f32_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
#endif
#if NEURUN_F16_F32
    if (neurun_f16_try(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype)) {
        return true;
    }
#endif
    return llamafile_sgemm_upstream(params, m, n, k, A, lda, B, ldb, C, ldc, Atype, Btype, Ctype);
}

#endif

#include "../neurun/attn_f16.cpp"

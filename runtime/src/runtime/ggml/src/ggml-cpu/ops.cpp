#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE) && !defined(_MSC_VER)
#define NEURUN_FA_TILES 1
#else
#define NEURUN_FA_TILES 0
#endif

#if NEURUN_FA_TILES
#define ggml_compute_forward_flash_attn_ext ggml_compute_forward_flash_attn_ext_upstream
#define ggml_compute_forward_conv_2d        ggml_compute_forward_conv_2d_upstream
#define ggml_compute_forward_conv_2d_dw     ggml_compute_forward_conv_2d_dw_upstream
#define ggml_compute_forward_dup            ggml_compute_forward_dup_upstream
#define ggml_compute_forward_cpy            ggml_compute_forward_cpy_upstream
#define ggml_compute_forward_cont           ggml_compute_forward_cont_upstream
#define ggml_compute_forward_im2col         ggml_compute_forward_im2col_upstream
#endif
#define ggml_compute_forward_add            ggml_compute_forward_add_upstream
#define ggml_compute_forward_unary          ggml_compute_forward_unary_upstream
#define ggml_compute_forward_soft_max       ggml_compute_forward_soft_max_upstream

#include "ops.upstream.cpp"

#undef ggml_compute_forward_add
#undef ggml_compute_forward_unary
#undef ggml_compute_forward_soft_max
#if NEURUN_FA_TILES
#undef ggml_compute_forward_flash_attn_ext
#undef ggml_compute_forward_conv_2d
#undef ggml_compute_forward_conv_2d_dw
#undef ggml_compute_forward_dup
#undef ggml_compute_forward_cpy
#undef ggml_compute_forward_cont
#undef ggml_compute_forward_im2col
#endif

#include "neurun/rows.h"
#include "neurun/softmax.cpp"
#include "neurun/chains.cpp"
#include "neurun/fa.cpp"
#include "neurun/fa_sme.cpp"
#include "neurun/copies.cpp"
#include "neurun/conv_2d.cpp"
#include "neurun/conv_dw.cpp"

extern "C" void ggml_compute_forward_add(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_unary(const struct ggml_compute_params * params, struct ggml_tensor * dst);

extern "C" void ggml_compute_forward_add(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_add_try(params, dst)) {
        ggml_compute_forward_add_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_unary(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_unary_try(params, dst)) {
        ggml_compute_forward_unary_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_soft_max(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_soft_max_try(params, dst)) {
        ggml_compute_forward_soft_max_upstream(params, dst);
    }
}

#if NEURUN_FA_TILES

extern "C" void ggml_compute_forward_flash_attn_ext(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_dup(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_cpy(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_cont(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_im2col(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_conv_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
extern "C" void ggml_compute_forward_conv_2d_dw(const struct ggml_compute_params * params, struct ggml_tensor * dst);

extern "C" void ggml_compute_forward_flash_attn_ext(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_fa_try(params, dst)) {
        ggml_compute_forward_flash_attn_ext_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_dup(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_copy(params, dst)) {
        ggml_compute_forward_dup_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_cpy(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_copy(params, dst)) {
        ggml_compute_forward_cpy_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_cont(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_copy(params, dst)) {
        ggml_compute_forward_cont_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_im2col(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_im2col_1x1(params, dst)) {
        ggml_compute_forward_im2col_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_conv_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_conv_2d_try(params, dst)) {
        ggml_compute_forward_conv_2d_upstream(params, dst);
    }
}

extern "C" void ggml_compute_forward_conv_2d_dw(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!neurun_conv_2d_dw_try(params, dst)) {
        ggml_compute_forward_conv_2d_dw_upstream(params, dst);
    }
}

#endif

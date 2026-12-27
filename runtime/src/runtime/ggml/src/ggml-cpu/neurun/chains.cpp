#include "rows.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

extern "C" void neurun_compute_forward_norm_mul_add(const struct ggml_compute_params * params, struct ggml_tensor * norm,
                                                    struct ggml_tensor * mul, struct ggml_tensor * add);

extern "C" void neurun_compute_forward_norm_mul_add(const struct ggml_compute_params * params, struct ggml_tensor * norm,
                                                    struct ggml_tensor * mul, struct ggml_tensor * add) {
    const ggml_tensor * src0 = norm->src[0];
    const float *       g    = (const float *) mul->src[1]->data;
    const float *       b    = (const float *) add->src[1]->data;
    ggml_tensor *       dst  = add;

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    neurun_rows(params, ne01 * ne02 * ne03, ne00, [&](int64_t ir0, int64_t ir1) {
            for (int64_t ir = ir0; ir < ir1; ir++) {
                const int64_t i03 = ir / (ne02 * ne01);
                const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
                const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;
                const float * xf = (const float *) ((const char *) src0->data + i01*src0->nb[1] + i02*src0->nb[2] + i03*src0->nb[3]);
                float *       yf = (float *) ((char *) dst->data + i01*dst->nb[1] + i02*dst->nb[2] + i03*dst->nb[3]);

                float sum = 0.0;
                ggml_vec_sum_f32(ne00, &sum, xf);
                float mean = sum/ne00;

                float variance = 0;

#ifdef GGML_USE_ACCELERATE
                mean = -mean;
                vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                vDSP_measqv(yf, 1, &variance, ne00);
#else
                variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif

                const float scale = 1.0f/sqrtf(variance + eps);
                ggml_vec_scale_f32(ne00, yf, scale);

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float m = yf[i00] * g[i00];
                    yf[i00]       = m + b[i00];
                }
            }
        });
}

#include "chain.h"

namespace {
template <bool scalar> void neurun_chain_apply(int kind, float * v, const float * b, int n);
}

extern "C" void neurun_compute_forward_norm_mul_add_chain(const struct ggml_compute_params * params,
                                                          struct ggml_tensor * norm, struct ggml_tensor * mul,
                                                          struct ggml_tensor * add, struct ggml_tensor * dst,
                                                          const struct neurun_chain_step * steps, int n_steps);

extern "C" void neurun_compute_forward_norm_mul_add_chain(const struct ggml_compute_params * params,
                                                          struct ggml_tensor * norm, struct ggml_tensor * mul,
                                                          struct ggml_tensor * add, struct ggml_tensor * dst,
                                                          const struct neurun_chain_step * steps, int n_steps) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const ggml_tensor * src0 = norm->src[0];
    const float *       g    = (const float *) mul->src[1]->data;
    const float *       b    = (const float *) add->src[1]->data;

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    neurun_rows(params, ne01 * ne02 * ne03, ne00, [&](int64_t ir0, int64_t ir1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (int64_t ir = ir0; ir < ir1; ir++) {
                const int64_t i03 = ir / (ne02 * ne01);
                const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
                const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;
                const float * xf = (const float *) ((const char *) src0->data + i01*src0->nb[1] + i02*src0->nb[2] + i03*src0->nb[3]);
                float *       yf = (float *) ((char *) dst->data + i01*dst->nb[1] + i02*dst->nb[2] + i03*dst->nb[3]);

                float sum = 0.0;
                ggml_vec_sum_f32(ne00, &sum, xf);
                float mean = sum/ne00;

                float variance = 0;

#ifdef GGML_USE_ACCELERATE
                mean = -mean;
                vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                vDSP_measqv(yf, 1, &variance, ne00);
#else
                variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif

                const float scale = 1.0f/sqrtf(variance + eps);
                ggml_vec_scale_f32(ne00, yf, scale);

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float m = yf[i00] * g[i00];
                    yf[i00]       = m + b[i00];
                }

                for (int k = 0; k < n_steps; ++k) {
                    const neurun_chain_step & st = steps[k];
                    if (st.kind == NEURUN_CHAIN_SCALE) {
                        const float s = st.s;
                        for (int64_t j = 0; j < ne00; ++j) {
                            yf[j] = yf[j] * s;
                        }
                        continue;
                    }
                    const ggml_tensor * o  = st.operand;
                    const float *       ob = (const float *) ((const char *) o->data + (i01 % o->ne[1]) * o->nb[1] +
                                                        (i02 % o->ne[2]) * o->nb[2] + (i03 % o->ne[3]) * o->nb[3]);
                    if (o->ne[0] == 1) {
                        neurun_chain_apply<true>(st.kind, yf, ob, (int) ne00);
                    } else {
                        neurun_chain_apply<false>(st.kind, yf, ob, (int) ne00);
                    }
                }
            }
        });
}

#include "chain.h"

namespace {

template <bool scalar>
void neurun_chain_apply(int kind, float * v, const float * b, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    switch (kind) {
        case NEURUN_CHAIN_ADD:
            for (int j = 0; j < n; ++j) {
                v[j] = v[j] + b[scalar ? 0 : j];
            }
            break;
        case NEURUN_CHAIN_RADD:
            for (int j = 0; j < n; ++j) {
                v[j] = b[scalar ? 0 : j] + v[j];
            }
            break;
        case NEURUN_CHAIN_MUL:
            for (int j = 0; j < n; ++j) {
                v[j] = v[j] * b[scalar ? 0 : j];
            }
            break;
        default:
            for (int j = 0; j < n; ++j) {
                v[j] = b[scalar ? 0 : j] * v[j];
            }
            break;
    }
}

bool neurun_chain_f32_rows(const ggml_tensor * t) {
    return t != nullptr && t->data != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

bool neurun_chain_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool neurun_chain_read_ok(const ggml_tensor * t, const ggml_tensor * dst) {
    if (!neurun_chain_overlap(t, dst)) {
        return true;
    }
    if (t->data != dst->data || !ggml_are_same_shape(t, dst)) {
        return false;
    }
    for (int d = 0; d < 4; d++) {
        if (t->nb[d] != dst->nb[d]) {
            return false;
        }
    }
    return true;
}

bool neurun_add_col_ok(const ggml_compute_params * params, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (params->use_ref || !neurun_fuse_chain_enabled() || !neurun_chain_f32_rows(dst) || !neurun_chain_f32_rows(src0) ||
        !neurun_chain_f32_rows(src1) || src1->ne[0] != 1 || src0->ne[0] < 4 || !ggml_are_same_shape(src0, dst)) {
        return false;
    }
    for (int d = 1; d < 4; d++) {
        if (src1->ne[d] < 1 || src0->ne[d] % src1->ne[d] != 0) {
            return false;
        }
    }
    return neurun_chain_read_ok(src0, dst) && neurun_chain_read_ok(src1, dst);
}

}

extern "C" bool neurun_fuse_chain_enabled(void) {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && strcmp(env, "0") == 0);
    }();
    return enabled;
}

extern "C" void neurun_compute_forward_chain(const struct ggml_compute_params * params, const struct ggml_tensor * src,
                                             struct ggml_tensor * dst, const struct neurun_chain_step * steps,
                                             int n_steps, int last_unary) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t nr  = ggml_nrows(dst);

    neurun_rows(params, nr, ne0, [&](int64_t ir0, int64_t ir1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int64_t piece = 256;
    alignas(16) float v[piece];

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir - i3 * ne2 * ne1) / ne1;
        const int64_t i1 = ir - i3 * ne2 * ne1 - i2 * ne1;

        const float * x =
            (const float *) ((const char *) src->data + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
        float * y = (float *) ((char *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        for (int64_t c0 = 0; c0 < ne0; c0 += piece) {
            const int n = (int) std::min(piece, ne0 - c0);
            if (n_steps == 0 && last_unary == NEURUN_CHAIN_SILU) {
                ggml_vec_silu_f32(n, y + c0, x + c0);
                continue;
            }
            memcpy(v, x + c0, n * sizeof(float));

            for (int k = 0; k < n_steps; ++k) {
                const neurun_chain_step & st = steps[k];
                if (st.kind == NEURUN_CHAIN_SCALE) {
                    const float s = st.s;
                    for (int j = 0; j < n; ++j) {
                        v[j] = v[j] * s;
                    }
                    continue;
                }
                if (st.kind == NEURUN_CHAIN_SIGMOID) {
                    ggml_vec_sigmoid_f32(n, v, v);
                    continue;
                }
                const ggml_tensor * o = st.operand;
                const float *       b = (const float *) ((const char *) o->data + (i1 % o->ne[1]) * o->nb[1] +
                                                   (i2 % o->ne[2]) * o->nb[2] + (i3 % o->ne[3]) * o->nb[3]);
                if (o->ne[0] == 1) {
                    neurun_chain_apply<true>(st.kind, v, b, n);
                } else {
                    neurun_chain_apply<false>(st.kind, v, b + c0, n);
                }
            }

            if (last_unary == NEURUN_CHAIN_SILU) {
                ggml_vec_silu_f32(n, y + c0, v);
            } else if (last_unary == NEURUN_CHAIN_RELU) {
                for (int j = 0; j < n; ++j) {
                    y[c0 + j] = (v[j] > 0.f) ? v[j] : 0.f;
                }
            } else {
                memcpy(y + c0, v, n * sizeof(float));
            }
        }
    }
    });
}

namespace {

bool neurun_add_try(const ggml_compute_params * params, ggml_tensor * dst) {
    if (neurun_add_col_ok(params, dst)) {
        const neurun_chain_step step = { NEURUN_CHAIN_ADD, dst->src[1], 0.0f };
        neurun_compute_forward_chain(params, dst->src[0], dst, &step, 1, 0);
        return true;
    }
    return false;
}

bool neurun_unary_try(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor *   src = dst->src[0];
    const ggml_unary_op   op  = ggml_get_unary_op(dst);
    if ((op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SILU) || params->use_ref || !neurun_fuse_chain_enabled() ||
        !neurun_chain_f32_rows(dst) || !neurun_chain_f32_rows(src) || !ggml_are_same_shape(src, dst) ||
        !neurun_chain_read_ok(src, dst)) {
        return false;
    }
    if (op == GGML_UNARY_OP_SILU) {
        neurun_compute_forward_chain(params, src, dst, nullptr, 0, NEURUN_CHAIN_SILU);
    } else {
        const neurun_chain_step step = { NEURUN_CHAIN_SIGMOID, nullptr, 0.0f };
        neurun_compute_forward_chain(params, src, dst, &step, 1, 0);
    }
    return true;
}

}

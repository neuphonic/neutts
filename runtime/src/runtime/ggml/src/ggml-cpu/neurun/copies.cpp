#if NEURUN_FA_TILES

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

bool neurun_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

inline void neurun_tr4(const uint32x4_t (&a)[4], uint32x4_t (&b)[4]) {
    const uint32x4_t t0 = vtrn1q_u32(a[0], a[1]);
    const uint32x4_t t1 = vtrn2q_u32(a[0], a[1]);
    const uint32x4_t t2 = vtrn1q_u32(a[2], a[3]);
    const uint32x4_t t3 = vtrn2q_u32(a[2], a[3]);
    b[0] = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    b[1] = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    b[2] = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    b[3] = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}

struct neurun_tr_args {
    const char * src;
    int64_t      src_nb2;
    int64_t      src_nb3;
    char *       dst;
    int64_t      dst_nb2;
    int64_t      dst_nb3;
    int64_t      n2;
    int64_t      n3;
    int64_t      ni;
    int64_t      nj;
    int64_t      ss;
    int64_t      ds;
};

constexpr int64_t neurun_tr_tile = 16;
constexpr int64_t neurun_tr_job  = 256;

template <bool F16OUT> inline void neurun_tr_store4(char * dst, int64_t at, uint32x4_t v) {
    if constexpr (F16OUT) {
        vst1_u16((uint16_t *) dst + at, vreinterpret_u16_f16(vcvt_f16_f32(vreinterpretq_f32_u32(v))));
    } else {
        vst1q_u32((uint32_t *) dst + at, v);
    }
}

template <bool F16OUT> inline void neurun_tr_store1(char * dst, int64_t at, uint32_t v) {
    if constexpr (F16OUT) {
        float f;
        memcpy(&f, &v, sizeof(f));
        ((ggml_fp16_t *) dst)[at] = GGML_CPU_FP32_TO_FP16(f);
    } else {
        ((uint32_t *) dst)[at] = v;
    }
}

template <bool F16OUT>
void neurun_tr_block(const uint32_t * src, int64_t ss, char * dst, int64_t ds, int64_t i0, int64_t i1, int64_t j0,
                     int64_t j1) {
    alignas(16) uint32_t buf[neurun_tr_tile][neurun_tr_tile];
    const int64_t        ni = i1 - i0;
    for (int64_t jb = j0; jb < j1; jb += neurun_tr_tile) {
        const int64_t nj = std::min(neurun_tr_tile, j1 - jb);
        if (ni == neurun_tr_tile && nj == neurun_tr_tile) {
            if (jb + 2 * neurun_tr_tile <= j1) {
                for (int64_t r = 0; r < neurun_tr_tile; ++r) {
                    __builtin_prefetch(src + (i0 + r) * ss + jb + neurun_tr_tile);
                }
            }
            for (int64_t r = 0; r < neurun_tr_tile; ++r) {
                const uint32_t * s  = src + (i0 + r) * ss + jb;
                const uint32x4_t v0 = vld1q_u32(s + 0);
                const uint32x4_t v1 = vld1q_u32(s + 4);
                const uint32x4_t v2 = vld1q_u32(s + 8);
                const uint32x4_t v3 = vld1q_u32(s + 12);
                vst1q_u32(buf[r] + 0, v0);
                vst1q_u32(buf[r] + 4, v1);
                vst1q_u32(buf[r] + 8, v2);
                vst1q_u32(buf[r] + 12, v3);
            }
            for (int64_t jq = 0; jq < neurun_tr_tile; jq += 4) {
                for (int64_t iq = 0; iq < neurun_tr_tile; iq += 4) {
                    const uint32x4_t a[4] = { vld1q_u32(buf[iq + 0] + jq), vld1q_u32(buf[iq + 1] + jq),
                                              vld1q_u32(buf[iq + 2] + jq), vld1q_u32(buf[iq + 3] + jq) };
                    uint32x4_t       b[4];
                    neurun_tr4(a, b);
                    for (int64_t k = 0; k < 4; ++k) {
                        neurun_tr_store4<F16OUT>(dst, (jb + jq + k) * ds + i0 + iq, b[k]);
                    }
                }
            }
        } else {
            for (int64_t c = 0; c < nj; ++c) {
                for (int64_t r = 0; r < ni; ++r) {
                    neurun_tr_store1<F16OUT>(dst, (jb + c) * ds + i0 + r, src[(i0 + r) * ss + jb + c]);
                }
            }
        }
    }
}

template <bool F16OUT> void neurun_tr_run(const ggml_compute_params * params, const neurun_tr_args & a) {
    const int64_t n_i       = (a.ni + neurun_tr_tile - 1) / neurun_tr_tile;
    const int64_t n_j       = (a.nj + neurun_tr_job - 1) / neurun_tr_job;
    const int64_t per_plane = n_i * n_j;
    const int64_t jobs      = per_plane * a.n2 * a.n3;

    if (params->ith == 0) {

        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    for (int64_t job = params->ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t plane = job / per_plane;
        const int64_t ib    = job % per_plane / n_j;
        const int64_t jb    = job % per_plane % n_j;
        const int64_t p2    = plane % a.n2;
        const int64_t p3    = plane / a.n2;
        const auto *  src   = (const uint32_t *) (a.src + p2 * a.src_nb2 + p3 * a.src_nb3);
        char *        dst   = a.dst + p2 * a.dst_nb2 + p3 * a.dst_nb3;
        const int64_t i0    = ib * neurun_tr_tile;
        const int64_t j0    = jb * neurun_tr_job;
        neurun_tr_block<F16OUT>(src, a.ss, dst, a.ds, i0, std::min(i0 + neurun_tr_tile, a.ni), j0,
                                std::min(j0 + neurun_tr_job, a.nj));
    }
}

bool neurun_copy_transpose(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    if (params->use_ref || src == nullptr || src->data == nullptr || dst->data == nullptr || src->type != dst->type ||
        ggml_type_size(src->type) != 4 || ggml_blck_size(src->type) != 1 || !ggml_are_same_shape(src, dst) ||
        !ggml_is_contiguous(dst) || src->nb[1] != 4 || src->nb[0] <= 4 || src->nb[0] % 4 != 0 ||
        src->nb[2] % 4 != 0 || src->nb[3] % 4 != 0 || src->ne[0] < neurun_tr_tile || src->ne[1] < neurun_tr_tile ||
        neurun_overlap(src, dst)) {
        return false;
    }
    neurun_tr_args a;
    a.src     = (const char *) src->data;
    a.src_nb2 = (int64_t) src->nb[2];
    a.src_nb3 = (int64_t) src->nb[3];
    a.dst     = (char *) dst->data;
    a.dst_nb2 = (int64_t) dst->nb[2];
    a.dst_nb3 = (int64_t) dst->nb[3];
    a.n2      = src->ne[2];
    a.n3      = src->ne[3];
    a.ni      = src->ne[0];
    a.nj      = src->ne[1];
    a.ss      = (int64_t) src->nb[0] / 4;
    a.ds      = (int64_t) dst->nb[1] / 4;
    neurun_tr_run<false>(params, a);
    return true;
}

bool neurun_copy_f32_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    if (params->use_ref || src == nullptr || src->data == nullptr || dst->data == nullptr ||
        src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F16 || !ggml_are_same_shape(src, dst) ||
        !ggml_is_contiguous(dst) || src->nb[0] != sizeof(float) || src->ne[0] < 16 || ggml_nrows(src) < 16 ||
        neurun_overlap(src, dst)) {
        return false;
    }
    const int64_t ne0 = src->ne[0];
    const int64_t ne1 = src->ne[1];
    const int64_t ne2 = src->ne[2];

    neurun_rows(params, ggml_nrows(src), ne0, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = r / ne1 % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * x  = (const float *) ((const char *) src->data + i1 * src->nb[1] + i2 * src->nb[2] +
                                               i3 * src->nb[3]);
            ggml_fp16_t * y  = (ggml_fp16_t *) dst->data + r * ne0;
            int64_t       k  = 0;
            for (; k + 4 <= ne0; k += 4) {
                vst1_u16((uint16_t *) y + k, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x + k))));
            }
            for (; k < ne0; ++k) {
                y[k] = GGML_CPU_FP32_TO_FP16(x[k]);
            }
        }
    });
    return true;
}

bool neurun_copy(const ggml_compute_params * params, ggml_tensor * dst) {
    return neurun_copy_transpose(params, dst) || neurun_copy_f32_f16(params, dst);
}

bool neurun_im2col_1x1(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * knl = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    const int32_t *     op  = (const int32_t *) dst->op_params;
    if (params->use_ref || knl == nullptr || src == nullptr || src->data == nullptr || dst->data == nullptr ||
        op[6] != 1 || src->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) ||
        src->nb[0] != sizeof(float) || !ggml_is_contiguous(dst) || neurun_overlap(src, dst)) {
        return false;
    }
    const int64_t N  = src->ne[3];
    const int64_t IC = src->ne[2];
    const int64_t IH = src->ne[1];
    const int64_t IW = src->ne[0];
    const int64_t P  = IH * IW;
    if (knl->ne[0] != 1 || knl->ne[1] != 1 || op[0] != 1 || op[1] != 1 || op[2] != 0 || op[3] != 0 ||
        dst->ne[0] != IC || dst->ne[1] != IW || dst->ne[2] != IH || dst->ne[3] != N || src->nb[1] != IW * 4 ||
        src->nb[2] % 4 != 0 || src->nb[3] % 4 != 0 || IC < neurun_tr_tile || P < neurun_tr_tile) {
        return false;
    }
    neurun_tr_args a;
    a.src     = (const char *) src->data;
    a.src_nb2 = (int64_t) src->nb[3];
    a.src_nb3 = 0;
    a.dst     = (char *) dst->data;
    a.dst_nb2 = (int64_t) dst->nb[3];
    a.dst_nb3 = 0;
    a.n2      = N;
    a.n3      = 1;
    a.ni      = IC;
    a.nj      = P;
    a.ss      = (int64_t) src->nb[2] / 4;
    a.ds      = IC;
    if (dst->type == GGML_TYPE_F16) {
        neurun_tr_run<true>(params, a);
    } else {
        neurun_tr_run<false>(params, a);
    }
    return true;
}

}

#endif

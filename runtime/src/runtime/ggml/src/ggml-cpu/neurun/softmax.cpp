namespace {

bool neurun_soft_max_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

bool neurun_soft_max_try(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    if (params->use_ref || !neurun_soft_max_enabled() || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        max_bias != 0.0f || !ggml_is_contiguous(dst) || !ggml_are_same_shape(src0, dst) || src0->nb[0] != sizeof(float) ||
        (src1 != nullptr && src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
        (src2 != nullptr && src2->type != GGML_TYPE_F32)) {
        return false;
    }

    const int ith = params->ith;

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const size_t nb01 = src0->nb[1];
    const size_t nb02 = src0->nb[2];
    const size_t nb03 = src0->nb[3];
    const size_t nb1  = dst->nb[1];
    const size_t nb2  = dst->nb[2];
    const size_t nb3  = dst->nb[3];

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    float * wp = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    const float * sk = src2 ? (float *) ((char *) src2->data) : nullptr;

    neurun_rows(params, ne01 * ne02 * ne03, ne00, [&](int64_t ir0, int64_t ir1) {
        for (int64_t ir = ir0; ir < ir1; ir++) {
            const int64_t i03 = ir / (ne02 * ne01);
            const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
            const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;

            const int64_t i11 = i01;
            const int64_t i12 = i02 % ne12;
            const int64_t i13 = i03 % ne13;

            float * sp = (float *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);
            float * dp = (float *) ((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

            ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *) ((char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13) : NULL;
            float *       mp_f32 = src1 ? (float *) ((char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13) : NULL;

            ggml_vec_cpy_f32(ne00, wp, sp);
            ggml_vec_scale_f32(ne00, wp, scale);
            if (mp_f32) {
                if (use_f16) {
                    for (int i = 0; i < ne00; ++i) {
                        wp[i] += GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                    }
                } else {
                    for (int i = 0; i < ne00; ++i) {
                        wp[i] += mp_f32[i];
                    }
                }
            }

            float max = -INFINITY;
            ggml_vec_max_f32(ne00, &max, wp);

            if (sk) {
                max = MAX(max, sk[i02]);
            }

            ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, wp, max);

            if (sk) {
                sum += (ggml_float) expf(sk[i02] - max);
            }

            sum = 1.0 / sum;
            ggml_vec_scale_f32(ne00, dp, sum);
        }
    });
    return true;
}

}

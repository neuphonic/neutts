#include "minitts/ops.h"
#include "minitts/vmath.h"
#include "neurun/work.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

namespace minitts::ops {

namespace {

#ifdef MTTS_OPS_AVX2
constexpr int64_t LANES = 8;
#else
constexpr int64_t LANES = 4;
#endif

template <typename F>
void units(ggml_tensor * dst, int nth, int64_t n_rows, int64_t row_len, F && f) {
    const int64_t align = row_len == 1 ? LANES : 1;
    const int64_t most = std::max<int64_t>(align, 4096 / std::max<int64_t>(1, row_len) / align * align);
    const int64_t want = (n_rows + 4 * nth - 1) / (4 * nth);
    const int64_t per = std::min(most, std::max<int64_t>(align, (want + align - 1) / align * align));
    neurun::WorkUnits w(dst, nth, (int) ((n_rows + per - 1) / per));
    for (int u; w.next(u);) f((int64_t) u * per, std::min(n_rows, ((int64_t) u + 1) * per));
}

void rope_angles(const float * inv, int64_t half, int32_t p, float * cs) {
    const float fp = (float) p;
    for (int64_t i = 0; i < half; ++i) {
        const float ang = fp * inv[i];
        cs[2 * i] = std::cos(ang);
        cs[2 * i + 1] = std::sin(ang);
    }
}

void rope_op(ggml_tensor * dst, const ggml_tensor * x, const ggml_tensor * pos, int, int nth, void * ud) {
    const Rope & R = *static_cast<const Rope *>(ud);
    const int64_t D = x->ne[0], H = x->ne[1], T = x->ne[2], half = D / 2;
    const int32_t * p = static_cast<const int32_t *>(pos->data);
    std::vector<float> own;
    units(dst, nth, H * T, D, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t h = r % H, t = r / H;
        const char * src = static_cast<const char *>(x->data) + h * x->nb[1] + t * x->nb[2];
        float * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + h * dst->nb[1] + t * dst->nb[2]);
        const float * cs;
        if (p[t] >= 0 && p[t] < R.n_pos) {
            cs = &R.cs[(size_t) p[t] * half * 2];
        } else {
            own.resize((size_t) half * 2);
            rope_angles(R.inv.data(), half, p[t], own.data());
            cs = own.data();
        }
        int64_t i = 0;
#ifdef MTTS_OPS_NEON
        if (x->nb[0] == sizeof(float))
            for (const float * xs = reinterpret_cast<const float *>(src); i + 4 <= half; i += 4) {
                const float32x4x2_t c_s = vld2q_f32(cs + 2 * i);
                const float32x4_t x1 = vld1q_f32(xs + i), x2 = vld1q_f32(xs + i + half);
                vst1q_f32(out + i, vsubq_f32(vmulq_f32(x1, c_s.val[0]), vmulq_f32(x2, c_s.val[1])));
                vst1q_f32(out + i + half, vaddq_f32(vmulq_f32(x1, c_s.val[1]), vmulq_f32(x2, c_s.val[0])));
            }
#endif
        for (; i < half; ++i) {
            const float c = cs[2 * i], s = cs[2 * i + 1];
            const float x1 = *reinterpret_cast<const float *>(src + i * x->nb[0]);
            const float x2 = *reinterpret_cast<const float *>(src + (i + half) * x->nb[0]);
            const float a1 = x1 * c, b1 = x2 * s, a2 = x1 * s, b2 = x2 * c;
            out[i] = a1 - b1;
            out[i + half] = a2 + b2;
        }
    }
    });
}

void gelu_op(ggml_tensor * dst, const ggml_tensor * x, int, int nth, void *) {
    const float kBeta = (float) (1.41421356237309504880 * 1.12837916709551257390 * 0.5), kKappa = 0.044715f;
    const float * in = static_cast<const float *>(x->data);
    float * out = static_cast<float *>(dst->data);
    units(dst, nth, ggml_nelements(x), 1, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) {
        const float v = in[i];
        const float cube = v * v * v;
        const float inner = kBeta * (v + kKappa * cube);
        out[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
    });
}

void gelu_fast_op(ggml_tensor * dst, const ggml_tensor * x, int, int nth, void *) {
    const float kBeta = (float) (1.41421356237309504880 * 1.12837916709551257390 * 0.5), kKappa = 0.044715f;
    const float * in = static_cast<const float *>(x->data);
    float * out = static_cast<float *>(dst->data);
    units(dst, nth, ggml_nelements(x), 1, [&](int64_t a, int64_t b) {
    int64_t i = a;
#ifdef MTTS_OPS_NEON
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= b; i += 4) {
        const float32x4_t v = vld1q_f32(in + i);
        const float32x4_t cube = vmulq_f32(vmulq_f32(v, v), v);
        const float32x4_t inner = vmulq_n_f32(vaddq_f32(v, vmulq_n_f32(cube, kKappa)), kBeta);
        vst1q_f32(out + i, vdivq_f32(v, vaddq_f32(one, v_expf(vmulq_n_f32(inner, -2.0f)))));
    }
#elif defined(MTTS_OPS_AVX2)
    const __m256 one = _mm256_set1_ps(1.0f), beta = _mm256_set1_ps(kBeta), kappa = _mm256_set1_ps(kKappa);
    for (; i + 8 <= b; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        const __m256 cube = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
        const __m256 inner = _mm256_mul_ps(_mm256_add_ps(v, _mm256_mul_ps(cube, kappa)), beta);
        const __m256 e = v_expf(_mm256_mul_ps(inner, _mm256_set1_ps(-2.0f)));
        _mm256_storeu_ps(out + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
    }
#endif
    for (; i < b; ++i) {
        const float v = in[i];
        const float inner = kBeta * (v + kKappa * (v * v * v));
        out[i] = v / (1.0f + std::exp(-2.0f * inner));
    }
    });
}

void snake_op(ggml_tensor * dst, const ggml_tensor * x, const ggml_tensor * alpha, const ggml_tensor * inv, int,
              int nth, void * fast) {
    const int64_t C = x->ne[0], T = ggml_nelements(x) / C;
    const float * in = static_cast<const float *>(x->data);
    const float * al = static_cast<const float *>(alpha->data);
    const float * iv = static_cast<const float *>(inv->data);
    float * out = static_cast<float *>(dst->data);
    units(dst, nth, T, C, [&](int64_t a, int64_t b) {
    for (int64_t t = a; t < b; ++t) {
        int64_t c = 0;
#ifdef MTTS_OPS_NEON
        if (fast)
            for (; c + 4 <= C; c += 4) {
                const float32x4_t v = vld1q_f32(in + t * C + c);
                const float32x4_t s = v_sinf(vmulq_f32(vld1q_f32(al + c), v));
                vst1q_f32(out + t * C + c, vaddq_f32(v, vmulq_f32(vld1q_f32(iv + c), vmulq_f32(s, s))));
            }
#elif defined(MTTS_OPS_AVX2)
        if (fast)
            for (; c + 8 <= C; c += 8) {
                const __m256 v = _mm256_loadu_ps(in + t * C + c);
                const __m256 s = v_sinf(_mm256_mul_ps(_mm256_loadu_ps(al + c), v));
                _mm256_storeu_ps(out + t * C + c, _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(iv + c), _mm256_mul_ps(s, s))));
            }
#endif
        for (; c < C; ++c) {
            const float v = in[t * C + c];
            const float s = std::sin(al[c] * v);
            const float s2 = s * s;
            out[t * C + c] = v + iv[c] * s2;
        }
    }
    });
}

void overlap_add_op(ggml_tensor * dst, int, int nth, void *) {
    const ggml_tensor * Z = dst->src[0], * tail = dst->src[1], * b = dst->src[2];
    const int64_t C = Z->ne[0], r = Z->ne[1] / 2, T = Z->ne[2];
    const float * z = static_cast<const float *>(Z->data), * tl = static_cast<const float *>(tail->data);
    const float * bd = b ? static_cast<const float *>(b->data) : nullptr;
    float * out = static_cast<float *>(dst->data);
    units(dst, nth, r * T, C, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
        const int64_t t = j / r, i = j % r;
        const float * f = z + (t * 2 * r + i) * C;
        const float * p = t > 0 ? z + ((t - 1) * 2 * r + r + i) * C : tl + i * C;
        float * o = out + j * C;
        int64_t c = 0;
#ifdef MTTS_OPS_NEON
        if (bd)
            for (; c + 4 <= C; c += 4)
                vst1q_f32(o + c, vaddq_f32(vaddq_f32(vld1q_f32(f + c), vld1q_f32(p + c)), vld1q_f32(bd + c)));
        else
            for (; c + 4 <= C; c += 4) vst1q_f32(o + c, vaddq_f32(vld1q_f32(f + c), vld1q_f32(p + c)));
#endif
        for (; c < C; ++c) {
            const float s = f[c] + p[c];
            o[c] = bd ? s + bd[c] : s;
        }
    }
    });
}

void kv_store_channels(ggml_tensor * dst, const KvStore & st, int64_t c0, int64_t c1) {
    const ggml_tensor * k = dst->src[0], * v = dst->src[1];
    for (int s = 0; s < st.ns; ++s) {
        ggml_tensor * K = dst->src[2 + 2 * s], * V = dst->src[3 + 2 * s];
        const bool f16 = K->type == GGML_TYPE_F16;
        for (int j = 0; j < st.n[s]; ++j) {
            const int64_t p = st.n_past[s] + j;
            const float * kj = reinterpret_cast<const float *>(static_cast<const char *>(k->data) + (st.col0[s] + j) * k->nb[1]);
            const float * vj = reinterpret_cast<const float *>(static_cast<const char *>(v->data) + (st.col0[s] + j) * v->nb[1]);
            char * Kp = static_cast<char *>(K->data) + p * K->nb[1];
            char * Vp = static_cast<char *>(V->data) + p * V->nb[st.v_rows ? 1 : 0];
            const int64_t dk = K->ne[0];
            const int64_t vg = V->ne[0];
            const size_t kes = ggml_element_size(K);
            auto kat = [&](int64_t c) { return Kp + (c / dk) * K->nb[2] + (c % dk) * kes; };

            auto vat = [&](int64_t c) { return st.v_rows ? Vp + (c / vg) * V->nb[2] + (c % vg) * kes : Vp + c * V->nb[1]; };
            if (!f16) {
                for (int64_t c = c0; c < c1;) {
                    const int64_t e = std::min(c1, (c / dk + 1) * dk);
                    std::memcpy(kat(c), kj + c, (size_t) (e - c) * sizeof(float));
                    c = e;
                }
                for (int64_t c = c0; c < c1; ++c) *reinterpret_cast<float *>(vat(c)) = vj[c];
                continue;
            }
            int64_t c = c0;
#ifdef MTTS_OPS_NEON
            for (; c + 4 <= c1; c += 4) {
                vst1_u16(reinterpret_cast<uint16_t *>(kat(c)), vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(kj + c))));
                const uint16x4_t hv = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(vj + c)));
                if (st.v_rows) {
                    vst1_u16(reinterpret_cast<uint16_t *>(vat(c)), hv);
                    continue;
                }
                uint16_t h[4];
                vst1_u16(h, hv);
                for (int i = 0; i < 4; ++i) std::memcpy(vat(c + i), &h[i], sizeof h[i]);
            }
#elif defined(MTTS_OPS_AVX2)
            for (; c + 4 <= c1; c += 4) {
                _mm_storel_epi64(reinterpret_cast<__m128i *>(kat(c)),
                                 _mm_cvtps_ph(_mm_loadu_ps(kj + c), _MM_FROUND_TO_NEAREST_INT));
                const __m128i hv = _mm_cvtps_ph(_mm_loadu_ps(vj + c), _MM_FROUND_TO_NEAREST_INT);
                if (st.v_rows) {
                    _mm_storel_epi64(reinterpret_cast<__m128i *>(vat(c)), hv);
                    continue;
                }
                uint16_t h[4];
                _mm_storel_epi64(reinterpret_cast<__m128i *>(h), hv);
                for (int i = 0; i < 4; ++i) std::memcpy(vat(c + i), &h[i], sizeof h[i]);
            }
#endif
            for (; c < c1; ++c) {
                *reinterpret_cast<ggml_fp16_t *>(kat(c)) = ggml_fp32_to_fp16(kj[c]);
                *reinterpret_cast<ggml_fp16_t *>(vat(c)) = ggml_fp32_to_fp16(vj[c]);
            }
        }
    }
}

void kv_store_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const KvStore & st = *static_cast<const KvStore *>(ud);
    const int64_t D = dst->src[0]->ne[0], g = D % 32 == 0 ? 32 : 4;
    int64_t cols = 0;
    for (int s = 0; s < st.ns; ++s) cols += st.n[s];
    if (cols < 16) {
        const int64_t per = (D / 4 + nth - 1) / nth * 4;
        const int64_t c0 = std::min(D, per * ith), c1 = ith == nth - 1 ? D : std::min(D, c0 + per);
        kv_store_channels(dst, st, c0, c1);
        return;
    }
    units(dst, nth, D / g, g * cols, [&](int64_t u0, int64_t u1) { kv_store_channels(dst, st, u0 * g, u1 * g); });
}

}

ggml_tensor * kv_store(ggml_context * ctx, ggml_tensor * k, ggml_tensor * v, ggml_tensor * const * kc,
                       ggml_tensor * const * vc, const KvStore & st) {
    GGML_ASSERT(st.ns >= 1 && st.ns <= 4 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
                k->ne[0] == v->ne[0] && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float) && k->ne[0] % 4 == 0);
    ggml_tensor * args[10] = {k, v};
    for (int s = 0; s < st.ns; ++s) {
        GGML_ASSERT(kc[s]->type == vc[s]->type && (kc[s]->type == GGML_TYPE_F32 || kc[s]->type == GGML_TYPE_F16) &&
                    kc[s]->ne[0] * kc[s]->ne[2] == k->ne[0] && kc[s]->ne[0] % 4 == 0 &&
                    st.n_past[s] + st.n[s] <= kc[s]->ne[1] &&
                    (st.v_rows ? vc[s]->ne[0] % 4 == 0 && vc[s]->ne[0] * vc[s]->ne[2] == k->ne[0] && vc[s]->ne[3] == 1 &&
                                     st.n_past[s] + st.n[s] <= vc[s]->ne[1]
                               : vc[s]->ne[1] == k->ne[0] && st.n_past[s] + st.n[s] <= vc[s]->ne[0]));
        args[2 + 2 * s] = kc[s];
        args[3 + 2 * s] = vc[s];
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 2 + 2 * st.ns, kv_store_op, GGML_N_TASKS_MAX,
                          const_cast<KvStore *>(&st));
}

void Rope::set(std::vector<float> f, int np) {
    inv = std::move(f);
    n_pos = np;
    const int64_t half = (int64_t) inv.size();
    cs.resize((size_t) n_pos * half * 2);
    for (int p = 0; p < n_pos; ++p) rope_angles(inv.data(), half, p, &cs[(size_t) p * half * 2]);
}

ggml_tensor * rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos, const Rope & r) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && pos->type == GGML_TYPE_I32 && pos->ne[0] == x->ne[2] && x->ne[3] == 1);
    GGML_ASSERT(x->ne[0] == 2 * (int64_t) r.inv.size());
    return ggml_map_custom2(ctx, x, pos, rope_op, GGML_N_TASKS_MAX, const_cast<Rope *>(&r));
}

ggml_tensor * gelu_tanh(ggml_context * ctx, ggml_tensor * x, bool fast) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    return ggml_map_custom1(ctx, x, fast ? gelu_fast_op : gelu_op, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor * overlap_add(ggml_context * ctx, ggml_tensor * Z, ggml_tensor * tail, ggml_tensor * b) {
    GGML_ASSERT(Z->type == GGML_TYPE_F32 && ggml_is_contiguous(Z) && Z->ne[1] % 2 == 0 && Z->ne[3] == 1);
    GGML_ASSERT(tail->type == GGML_TYPE_F32 && ggml_is_contiguous(tail) && ggml_nelements(tail) == Z->ne[0] * Z->ne[1] / 2);
    GGML_ASSERT(!b || (b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == Z->ne[0]));
    ggml_tensor * args[3] = {Z, tail, b};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, Z->ne[0], Z->ne[1] / 2 * Z->ne[2], 1, 1, args, b ? 3 : 2, overlap_add_op,
                          GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor * snake(ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha, ggml_tensor * inv, bool fast) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && alpha->ne[0] == x->ne[0] && inv->ne[0] == x->ne[0]);
    static int on = 1;
    return ggml_map_custom3(ctx, x, alpha, inv, snake_op, GGML_N_TASKS_MAX, fast ? &on : nullptr);
}

}

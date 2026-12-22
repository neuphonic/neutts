#if NEURUN_Q8_0_DYN

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <arm_neon.h>

extern "C" const struct ggml_tensor * neurun_current_node(void);

struct neurun_q8_panels {
    char            magic[8];
    int64_t         rows;
    int64_t         blocks;
    const uint8_t * data;
};

namespace {

constexpr int64_t neurun_pnl_rows  = 32;
constexpr int64_t neurun_pnl_block = 1088;

int64_t neurun_pnl_count(int64_t rows) {
    return (rows + neurun_pnl_rows - 1) / neurun_pnl_rows;
}

void neurun_pnl_pack(const block_q8_0 * A, int64_t lda, int64_t rows, int64_t k, int64_t p, uint8_t * dst) {
    for (int64_t l = 0; l < k; ++l, dst += neurun_pnl_block) {
        std::memset(dst, 0, neurun_pnl_block);
        for (int64_t r = 0; r < neurun_pnl_rows && p * neurun_pnl_rows + r < rows; ++r) {
            const block_q8_0 & b = A[(p * neurun_pnl_rows + r) * lda + l];
            for (int g = 0; g < 8; ++g) {
                std::memcpy(dst + 128 * g + 4 * r, b.qs + 4 * g, 4);
            }
            std::memcpy(dst + 1024 + 2 * r, &b.d, 2);
        }
    }
}

inline float32x4_t neurun_pnl_scales(const uint8_t * h) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t *>(h))));
#else
    ggml_fp16_t s[4];
    std::memcpy(s, h, sizeof s);
    const float f[4] = { GGML_CPU_FP16_TO_FP32(s[0]), GGML_CPU_FP16_TO_FP32(s[1]), GGML_CPU_FP16_TO_FP32(s[2]),
                         GGML_CPU_FP16_TO_FP32(s[3]) };
    return vld1q_f32(f);
#endif
}

template <int Q, int N>
inline NEURUN_DOTPROD void neurun_pnl_tile(const uint8_t * w, int q0, int64_t k, const block_q8_0 * const * b,
                                           const float * const * dc, float * const * out) {
    float32x4_t acc[N][Q];
    for (int j = 0; j < N; ++j) {
        for (int q = 0; q < Q; ++q) {
            acc[j][q] = vdupq_n_f32(0.0f);
        }
    }
    const uint8_t * wq = w + 16 * q0;
    for (int64_t l = 0; l < k; ++l, wq += neurun_pnl_block) {
        int8x16_t x[N][2];
        int32x4_t s[N][Q];
        for (int j = 0; j < N; ++j) {
            x[j][0] = vld1q_s8(b[j][l].qs);
            x[j][1] = vld1q_s8(b[j][l].qs + 16);
            for (int q = 0; q < Q; ++q) {
                s[j][q] = vdupq_n_s32(0);
            }
        }

#define NEURUN_PNL_GROUP(g)                                                                                    \
    for (int q = 0; q < Q; ++q) {                                                                              \
        const int8x16_t wv = vld1q_s8(reinterpret_cast<const int8_t *>(wq + 128 * (g) + 16 * q));              \
        for (int j = 0; j < N; ++j) {                                                                          \
            s[j][q] = vdotq_laneq_s32(s[j][q], wv, x[j][(g) >> 2], (g) & 3);                                   \
        }                                                                                                      \
    }
        NEURUN_PNL_GROUP(0)
        NEURUN_PNL_GROUP(1)
        NEURUN_PNL_GROUP(2)
        NEURUN_PNL_GROUP(3)
        NEURUN_PNL_GROUP(4)
        NEURUN_PNL_GROUP(5)
        NEURUN_PNL_GROUP(6)
        NEURUN_PNL_GROUP(7)
#undef NEURUN_PNL_GROUP
        const uint8_t * sc = wq - 16 * q0 + 1024 + 8 * q0;
        for (int q = 0; q < Q; ++q) {
            const float32x4_t d = neurun_pnl_scales(sc + 8 * q);
            for (int j = 0; j < N; ++j) {
                acc[j][q] = vfmaq_f32(acc[j][q], vcvtq_f32_s32(s[j][q]), vmulq_n_f32(d, dc[j][l]));
            }
        }
    }
    for (int j = 0; j < N; ++j) {
        for (int q = 0; q < Q; ++q) {
            vst1q_f32(out[j] + 4 * q, acc[j][q]);
        }
    }
}

NOINLINE NEURUN_DOTPROD void neurun_pnl_job(const uint8_t * w, int64_t rows, int64_t k, const block_q8_0 * B,
                                            int64_t ldb, const float * dB, int64_t n, float * C, int64_t ldc,
                                            int64_t p0, int64_t p1) {
    for (int64_t p = p0; p < p1; ++p) {
        const uint8_t * wp = w + p * k * neurun_pnl_block;
        const int64_t   i  = p * neurun_pnl_rows;
        const int64_t   m  = std::min(neurun_pnl_rows, rows - i);
        const bool wide = n > 2;
        for (int64_t j = 0; j < n; j += 4) {
            const int          nj = static_cast<int>(std::min<int64_t>(4, n - j));
            const block_q8_0 * b[4];
            const float *      dc[4];
            float              tmp[4][neurun_pnl_rows];
            for (int c = 0; c < nj; ++c) {
                b[c]  = B + ldb * (j + c);
                dc[c] = dB + k * (j + c);
            }
            for (int q0 = 0; q0 < 8; q0 += wide ? 2 : 4) {
                if (4 * q0 >= m) {
                    break;
                }
                float * out[4];
                for (int c = 0; c < nj; ++c) {
                    out[c] = m == neurun_pnl_rows ? C + ldc * (j + c) + i + 4 * q0 : tmp[c] + 4 * q0;
                }
                switch (wide ? nj : -nj) {
                    case -1:
                        neurun_pnl_tile<4, 1>(wp, q0, k, b, dc, out);
                        break;
                    case -2:
                        neurun_pnl_tile<4, 2>(wp, q0, k, b, dc, out);
                        break;
                    case 1:
                        neurun_pnl_tile<2, 1>(wp, q0, k, b, dc, out);
                        break;
                    case 2:
                        neurun_pnl_tile<2, 2>(wp, q0, k, b, dc, out);
                        break;
                    case 3:
                        neurun_pnl_tile<2, 3>(wp, q0, k, b, dc, out);
                        break;
                    default:
                        neurun_pnl_tile<2, 4>(wp, q0, k, b, dc, out);
                        break;
                }
            }
            if (m != neurun_pnl_rows) {
                for (int c = 0; c < nj; ++c) {
                    std::memcpy(C + ldc * (j + c) + i, tmp[c], static_cast<size_t>(m) * sizeof(float));
                }
            }
        }
    }
}

float neurun_pnl_ref(const block_q8_0 * a, const block_q8_0 * b, int64_t k) {
    float acc = 0.0f;
    for (int64_t l = 0; l < k; ++l) {
        int32_t s = 0;
        for (int q = 0; q < QK8_0; ++q) {
            s += static_cast<int32_t>(a[l].qs[q]) * static_cast<int32_t>(b[l].qs[q]);
        }
        acc = std::fma(static_cast<float>(s), GGML_CPU_FP16_TO_FP32(a[l].d) * GGML_CPU_FP16_TO_FP32(b[l].d), acc);
    }
    return acc;
}

bool neurun_pnl_matches_ref() {
    constexpr int64_t rows = 40, cols = 9;
    uint32_t          seed = 12345u;
    auto              rnd  = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
    };
    for (int64_t k = 3; k <= 4; ++k) {
        std::vector<block_q8_0> A(rows * k), B(cols * k);
        for (block_q8_0 & blk : A) {
            blk.d = GGML_CPU_FP32_TO_FP16(1e-3f * static_cast<float>(rnd() % 1000 + 1));
            for (int8_t & q : blk.qs) {
                q = static_cast<int8_t>(static_cast<int>(rnd() % 255) - 127);
            }
        }
        for (block_q8_0 & blk : B) {
            blk.d = GGML_CPU_FP32_TO_FP16(1e-2f * static_cast<float>(rnd() % 1000 + 1));
            for (int8_t & q : blk.qs) {
                q = static_cast<int8_t>(static_cast<int>(rnd() % 255) - 127);
            }
        }
        std::vector<uint8_t> w(static_cast<size_t>(neurun_pnl_count(rows) * k * neurun_pnl_block));
        for (int64_t p = 0; p < neurun_pnl_count(rows); ++p) {
            neurun_pnl_pack(A.data(), k, rows, k, p, w.data() + p * k * neurun_pnl_block);
        }
        std::vector<float> dB(cols * k);
        for (int64_t i = 0; i < cols * k; ++i) {
            dB[i] = GGML_CPU_FP16_TO_FP32(B[i].d);
        }
        for (int64_t n = 1; n <= cols; ++n) {
            std::vector<float> C(rows * n, -1.0f);
            neurun_pnl_job(w.data(), rows, k, B.data(), k, dB.data(), n, C.data(), rows, 0, neurun_pnl_count(rows));
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t i = 0; i < rows; ++i) {
                    const float want = neurun_pnl_ref(A.data() + k * i, B.data() + k * j, k);
                    if (std::memcmp(&want, &C[rows * j + i], sizeof want) != 0) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool neurun_pnl_env_off() {
    const char * env = ((const char *) 0);
    return env != nullptr && env[0] == '0' && env[1] == '\0';
}

bool neurun_pnl_enabled() {
    static const bool enabled = [] {
        if (neurun_pnl_env_off()) {
            return false;
        }
        if (!neurun_pnl_matches_ref()) {
            GGML_LOG_WARN("neutts: Q8_0 panels: the kernel differs from its definition on this build; not used\n");
            return false;
        }
        GGML_LOG_INFO("neutts: Q8_0 products on the weights' panels (whole-block SDOT sums, one multiply-add per "
                      "output and block: q8_0_x86.h's values)\n");
        return true;
    }();
    return enabled;
}

int64_t neurun_rows_panel_bytes(int64_t k) {
    return 1024 * k + 256;
}

void neurun_rows_pack(const block_q8_0 * A, int64_t lda, int64_t rows, int64_t k, int64_t p, uint8_t * dst) {
    std::memset(dst, 0, static_cast<size_t>(neurun_rows_panel_bytes(k)));
    float *   sc = reinterpret_cast<float *>(dst + 1024 * k);
    int32_t * su = reinterpret_cast<int32_t *>(dst + 1024 * k + 128);
    for (int64_t r = 0; r < neurun_pnl_rows && p * neurun_pnl_rows + r < rows; ++r) {
        const block_q8_0 * row  = A + (p * neurun_pnl_rows + r) * lda;
        float              amax = 0.0f;
        for (int64_t l = 0; l < k; ++l) {
            const int8x16_t a0 = vld1q_s8(row[l].qs), a1 = vld1q_s8(row[l].qs + 16);
            const int       m  = vmaxvq_u8(vmaxq_u8(vreinterpretq_u8_s8(vabsq_s8(a0)), vreinterpretq_u8_s8(vabsq_s8(a1))));
            amax = std::max(amax, std::fabs(GGML_CPU_FP16_TO_FP32(row[l].d)) * static_cast<float>(m));
        }
        const float s   = amax / 127.0f;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        int32x4_t   sum = vdupq_n_s32(0);
        const float32x4_t lo = vdupq_n_f32(-127.0f), hi = vdupq_n_f32(127.0f);
        for (int64_t l = 0; l < k; ++l) {
            const float d = GGML_CPU_FP16_TO_FP32(row[l].d);
            int8x16_t   out[2];
            for (int h = 0; h < 2; ++h) {
                const int8x16_t q  = vld1q_s8(row[l].qs + 16 * h);
                const int16x8_t w0 = vmovl_s8(vget_low_s8(q)), w1 = vmovl_s8(vget_high_s8(q));
                const int32x4_t v[4] = { vmovl_s16(vget_low_s16(w0)), vmovl_s16(vget_high_s16(w0)),
                                         vmovl_s16(vget_low_s16(w1)), vmovl_s16(vget_high_s16(w1)) };
                int32x4_t r4[4];
                for (int i = 0; i < 4; ++i) {
                    const float32x4_t f = vmulq_n_f32(vmulq_n_f32(vcvtq_f32_s32(v[i]), d), inv);
                    r4[i]               = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(f, lo), hi));
                    sum                 = vaddq_s32(sum, r4[i]);
                }
                const int16x8_t n0 = vcombine_s16(vmovn_s32(r4[0]), vmovn_s32(r4[1]));
                const int16x8_t n1 = vcombine_s16(vmovn_s32(r4[2]), vmovn_s32(r4[3]));
                out[h]             = vcombine_s8(vmovn_s16(n0), vmovn_s16(n1));
            }
            uint32_t g4[8];
            std::memcpy(g4, out, sizeof g4);
            for (int g = 0; g < 8; ++g) {
                std::memcpy(dst + 1024 * l + 128 * g + 4 * r, &g4[g], 4);
            }
        }
        sc[r] = s;
        su[r] = vaddvq_s32(sum);
    }
}

int8_t neurun_rows_pack_ref(const block_q8_0 * row, int64_t k, int64_t i, float * s_out) {
    float amax = 0.0f;
    for (int64_t l = 0; l < k; ++l) {
        const float d = GGML_CPU_FP16_TO_FP32(row[l].d);
        for (int q = 0; q < QK8_0; ++q) {
            amax = std::max(amax, std::fabs(d * static_cast<float>(row[l].qs[q])));
        }
    }
    const float s   = amax / 127.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    *s_out          = s;
    const float d   = GGML_CPU_FP16_TO_FP32(row[i / QK8_0].d);
    const float v   = std::nearbyint(std::max(-127.0f, std::min(127.0f, d * static_cast<float>(row[i / QK8_0].qs[i % QK8_0]) * inv)));
    return static_cast<int8_t>(v);
}

inline void neurun_rows_quant_col(const float * a, int64_t K, int8_t * q, float * s_out, int32_t * z_out) {
    int64_t i  = 0;
    float32x4_t mn = vdupq_n_f32(0.0f), mx = vdupq_n_f32(0.0f);
    for (; i + 4 <= K; i += 4) {
        const float32x4_t v = vld1q_f32(a + i);
        mn                  = vminq_f32(mn, v);
        mx                  = vmaxq_f32(mx, v);
    }
    float lo = vminvq_f32(mn), hi = vmaxvq_f32(mx);
    for (; i < K; ++i) {
        lo = std::min(lo, a[i]);
        hi = std::max(hi, a[i]);
    }
    float s = (hi - lo) / 255.0f;
    if (!(s > 0.0f)) {
        s = 1.0f;
    }
    const float   inv = 1.0f / s;
    const int32_t z   = static_cast<int32_t>(std::max(-128.0f, std::min(127.0f, std::nearbyint(-128.0f - lo / s))));
    const int32x4_t zv = vdupq_n_s32(z), lov = vdupq_n_s32(-128), hiv = vdupq_n_s32(127);
    for (i = 0; i + 8 <= K; i += 8) {
        const int32x4_t a0 = vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(a + i), inv)), zv), lov), hiv);
        const int32x4_t a1 =
            vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(a + i + 4), inv)), zv), lov), hiv);
        const int16x8_t h = vcombine_s16(vmovn_s32(a0), vmovn_s32(a1));
        vst1_s8(q + i, vmovn_s16(h));
    }
    for (; i < K; ++i) {
        q[i] = static_cast<int8_t>(std::max(-128.0f, std::min(127.0f, std::nearbyint(a[i] * inv) + static_cast<float>(z))));
    }
    *s_out = s;
    *z_out = z;
}

struct neurun_rows_cols {
    const int8_t *  q;
    const float *   s;
    const int32_t * z;
    int64_t         K;
};

template <int Q, int N>
inline NEURUN_DOTPROD void neurun_rows_tile(const uint8_t * w, int q0, int64_t k, const neurun_rows_cols & cl,
                                            int64_t j0, float * const * out) {
    int32x4_t acc[N][Q];
    for (int j = 0; j < N; ++j) {
        for (int q = 0; q < Q; ++q) {
            acc[j][q] = vdupq_n_s32(0);
        }
    }
    const uint8_t * wq = w + 16 * q0;
    const int8_t *  xb[N];
    for (int j = 0; j < N; ++j) {
        xb[j] = cl.q + cl.K * (j0 + j);
    }
    for (int64_t l = 0; l < k; ++l, wq += 1024) {
        int8x16_t x[N][2];
        for (int j = 0; j < N; ++j) {
            x[j][0] = vld1q_s8(xb[j] + 32 * l);
            x[j][1] = vld1q_s8(xb[j] + 32 * l + 16);
        }
#define NEURUN_ROWS_GROUP(g)                                                                                   \
    for (int q = 0; q < Q; ++q) {                                                                              \
        const int8x16_t wv = vld1q_s8(reinterpret_cast<const int8_t *>(wq + 128 * (g) + 16 * q));              \
        for (int j = 0; j < N; ++j) {                                                                          \
            acc[j][q] = vdotq_laneq_s32(acc[j][q], wv, x[j][(g) >> 2], (g) & 3);                               \
        }                                                                                                      \
    }
        NEURUN_ROWS_GROUP(0)
        NEURUN_ROWS_GROUP(1)
        NEURUN_ROWS_GROUP(2)
        NEURUN_ROWS_GROUP(3)
        NEURUN_ROWS_GROUP(4)
        NEURUN_ROWS_GROUP(5)
        NEURUN_ROWS_GROUP(6)
        NEURUN_ROWS_GROUP(7)
#undef NEURUN_ROWS_GROUP
    }
    const float *   sr = reinterpret_cast<const float *>(w + 1024 * k) + 4 * q0;
    const int32_t * su = reinterpret_cast<const int32_t *>(w + 1024 * k + 128) + 4 * q0;
    for (int j = 0; j < N; ++j) {
        const float   sa = cl.s[j0 + j];
        const int32_t z  = cl.z[j0 + j];
        for (int q = 0; q < Q; ++q) {
            const int32x4_t c = vmlsq_n_s32(acc[j][q], vld1q_s32(su + 4 * q), z);
            vst1q_f32(out[j] + 4 * q, vmulq_f32(vcvtq_f32_s32(c), vmulq_n_f32(vld1q_f32(sr + 4 * q), sa)));
        }
    }
}

NOINLINE NEURUN_DOTPROD void neurun_rows_job(const uint8_t * w, int64_t rows, int64_t k, const neurun_rows_cols & cl,
                                             int64_t n, float * C, int64_t ldc, int64_t p0, int64_t p1) {
    const int64_t pb = neurun_rows_panel_bytes(k);
    for (int64_t p = p0; p < p1; ++p) {
        const uint8_t * wp   = w + p * pb;
        const int64_t   i    = p * neurun_pnl_rows;
        const int64_t   m    = std::min(neurun_pnl_rows, rows - i);
        for (int64_t j = 0; j < n; j += 4) {
            const int nj = static_cast<int>(std::min<int64_t>(4, n - j));
            float     tmp[4][neurun_pnl_rows];
            for (int q0 = 0; q0 < 8; q0 += 4) {
                if (4 * q0 >= m) {
                    break;
                }
                float * out[4];
                for (int c = 0; c < nj; ++c) {
                    out[c] = m == neurun_pnl_rows ? C + ldc * (j + c) + i + 4 * q0 : tmp[c] + 4 * q0;
                }
                switch (nj) {
                    case 1:
                        neurun_rows_tile<4, 1>(wp, q0, k, cl, j, out);
                        break;
                    case 2:
                        neurun_rows_tile<4, 2>(wp, q0, k, cl, j, out);
                        break;
                    case 3:
                        neurun_rows_tile<4, 3>(wp, q0, k, cl, j, out);
                        break;
                    default:
                        neurun_rows_tile<4, 4>(wp, q0, k, cl, j, out);
                        break;
                }
            }
            if (m != neurun_pnl_rows) {
                for (int c = 0; c < nj; ++c) {
                    std::memcpy(C + ldc * (j + c) + i, tmp[c], static_cast<size_t>(m) * sizeof(float));
                }
            }
        }
    }
}

float neurun_rows_ref(const uint8_t * panel, int64_t k, int r, const float * a, int64_t K) {
    float lo = 0.0f, hi = 0.0f;
    for (int64_t i = 0; i < K; ++i) {
        lo = std::min(lo, a[i]);
        hi = std::max(hi, a[i]);
    }
    float s = (hi - lo) / 255.0f;
    if (!(s > 0.0f)) {
        s = 1.0f;
    }
    const float   inv = 1.0f / s;
    const int32_t z   = static_cast<int32_t>(std::max(-128.0f, std::min(127.0f, std::nearbyint(-128.0f - lo / s))));
    int32_t       acc = 0;
    for (int64_t i = 0; i < K; ++i) {
        const int qa = static_cast<int>(std::max(-128.0f, std::min(127.0f, std::nearbyint(a[i] * inv) + static_cast<float>(z))));
        const int qw = static_cast<int8_t>(panel[1024 * (i / 32) + 128 * ((i % 32) / 4) + 4 * r + i % 4]);
        acc += qa * qw;
    }
    const float   sr = reinterpret_cast<const float *>(panel + 1024 * k)[r];
    const int32_t su = reinterpret_cast<const int32_t *>(panel + 1024 * k + 128)[r];
    return static_cast<float>(acc - z * su) * (sr * s);
}

bool neurun_rows_matches_ref() {
    constexpr int64_t rows = 40, cols = 9;
    uint32_t          seed = 54321u;
    auto              rnd  = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
    };
    for (int64_t k = 3; k <= 4; ++k) {
        const int64_t           K = 32 * k;
        std::vector<block_q8_0> A(rows * k);
        for (block_q8_0 & blk : A) {
            blk.d = GGML_CPU_FP32_TO_FP16(1e-3f * static_cast<float>(rnd() % 1000 + 1));
            for (int8_t & q : blk.qs) {
                q = static_cast<int8_t>(static_cast<int>(rnd() % 255) - 127);
            }
        }
        std::vector<float> X(cols * K);
        for (float & v : X) {
            v = 1e-3f * (static_cast<float>(rnd() % 4001) - 1500.0f);
        }
        const int64_t        pb = neurun_rows_panel_bytes(k);
        std::vector<uint8_t> w(static_cast<size_t>(neurun_pnl_count(rows) * pb));
        for (int64_t p = 0; p < neurun_pnl_count(rows); ++p) {
            neurun_rows_pack(A.data(), k, rows, k, p, w.data() + p * pb);
        }
        for (int64_t i = 0; i < rows; ++i) {
            const uint8_t * panel = w.data() + (i / 32) * pb;
            int32_t         sum   = 0;
            float           s     = 0.0f;
            for (int64_t e = 0; e < K; ++e) {
                const int8_t want = neurun_rows_pack_ref(A.data() + k * i, k, e, &s);
                const int8_t got  = static_cast<int8_t>(panel[1024 * (e / 32) + 128 * ((e % 32) / 4) + 4 * (i % 32) + e % 4]);
                if (want != got) {
                    return false;
                }
                sum += want;
            }
            const float   ps = reinterpret_cast<const float *>(panel + 1024 * k)[i % 32];
            const int32_t pu = reinterpret_cast<const int32_t *>(panel + 1024 * k + 128)[i % 32];
            if (std::memcmp(&ps, &s, sizeof s) != 0 || pu != sum) {
                return false;
            }
        }
        std::vector<int8_t>  q(cols * K);
        std::vector<float>   sa(cols);
        std::vector<int32_t> za(cols);
        for (int64_t j = 0; j < cols; ++j) {
            neurun_rows_quant_col(X.data() + K * j, K, q.data() + K * j, &sa[j], &za[j]);
        }
        const neurun_rows_cols cl = { q.data(), sa.data(), za.data(), K };
        for (int64_t n = 1; n <= cols; ++n) {
            std::vector<float> C(rows * n, -1.0f);
            neurun_rows_job(w.data(), rows, k, cl, n, C.data(), rows, 0, neurun_pnl_count(rows));
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t i = 0; i < rows; ++i) {
                    const float want = neurun_rows_ref(w.data() + (i / 32) * pb, k, static_cast<int>(i % 32),
                                                       X.data() + K * j, K);
                    if (std::memcmp(&want, &C[rows * j + i], sizeof want) != 0) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool neurun_rows_enabled() {
    static const bool enabled = [] {
        if (neurun_pnl_env_off()) {
            return false;
        }
        if (!neurun_rows_matches_ref()) {
            GGML_LOG_WARN("neutts: Q8_0 rows: the kernel differs from its definition on this build; not used\n");
            return false;
        }
        GGML_LOG_INFO("neutts: Q8_0 products on the weights' rows (one int8 scale per row, int8 activations per column: "
                      "KleidiAI's arithmetic, whole-row SDOT sums)\n");
        return true;
    }();
    return enabled;
}

const uint8_t * neurun_rows_copy_of(const ggml_tensor * node, const void * A, int64_t m, int64_t k, int64_t lda) {
    const ggml_tensor * wt = node != nullptr && node->op == GGML_OP_MUL_MAT ? node->src[0] : nullptr;
    const auto *        L  = wt != nullptr ? static_cast<const neurun_q8_panels *>(wt->extra) : nullptr;
    if (L == nullptr || std::memcmp(L->magic, "NRQ8ROW1", 8) != 0 || wt->data != A || wt->type != GGML_TYPE_Q8_0 ||
        L->rows != m || L->blocks != k || lda != k) {
        return nullptr;
    }
    return L->data;
}

bool neurun_rows_try(const struct ggml_compute_params * params, const uint8_t * w, int64_t m, int64_t n, int64_t k,
                     const void * B, int64_t ldb, int Btype, float * C, int64_t ldc, bool one) {
    const int     ith = params->ith, nth = params->nth;
    const int64_t K = QK8_0 * k, np = neurun_pnl_count(m);
    auto          col = [&](int64_t j, std::vector<float> & tmp) -> const float * {
        if (Btype == GGML_TYPE_F32) {
            return static_cast<const float *>(B) + ldb * j;
        }
        tmp.resize(static_cast<size_t>(K));
        const block_q8_0 * b = static_cast<const block_q8_0 *>(B) + ldb * j;
        for (int64_t l = 0; l < k; ++l) {
            const float d = GGML_CPU_FP16_TO_FP32(b[l].d);
            for (int q = 0; q < QK8_0; ++q) {
                tmp[QK8_0 * l + q] = d * static_cast<float>(b[l].qs[q]);
            }
        }
        return tmp.data();
    };
    static thread_local std::vector<float> wide_tmp;
    if (n <= neurun_few_max_cols && K <= QK8_0 * neurun_few_max_blocks) {

        alignas(16) int8_t q[neurun_few_max_cols * QK8_0 * neurun_few_max_blocks];
        float              sa[neurun_few_max_cols];
        int32_t            za[neurun_few_max_cols];
        bool               ready = false;
        auto               run   = [&](int64_t p0, int64_t p1) {
            if (!ready) {
                for (int64_t j = 0; j < n; ++j) {
                    neurun_rows_quant_col(col(j, wide_tmp), K, q + K * j, &sa[j], &za[j]);
                }
                ready = true;
            }
            const neurun_rows_cols cl = { q, sa, za, K };
            neurun_rows_job(w, m, k, cl, n, C, ldc, p0, p1);
        };
        const int64_t        f    = nth <= 2 ? 1 : 2;
        const int64_t        step = std::max<int64_t>(1, (np + f * nth - 1) / (f * nth));
        const int64_t        jobs = (np + step - 1) / step;
        neurun_few_counter * ctr  = neurun_few_counter_for(params->threadpool, nth);
        if (ctr != nullptr) {
            const uint32_t p = ++ctr->seq[ith].n;
            for (int64_t job; (job = neurun_few_next(ctr, p, jobs)) >= 0;) {
                run(job * step, std::min(np, (job + 1) * step));
            }
        } else {
            for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
                run(job * step, std::min(np, (job + 1) * step));
            }
        }
        return true;
    }

    const size_t need = static_cast<size_t>(n * K) + static_cast<size_t>(n) * 8;
    static thread_local std::vector<uint8_t> own;
    uint8_t *                                buf = nullptr;
    if (params->wdata != nullptr && params->wsize >= need) {
        buf = static_cast<uint8_t *>(params->wdata);
    } else {
        if (ith == 0) {
            if (own.size() < need) {
                own.resize(need);
            }
            buf = own.data();
            std::memcpy(static_cast<void *>(C), &buf, sizeof buf);
        }
        if (nth > 1) {
            ggml_barrier(params->threadpool);
        }
        std::memcpy(&buf, static_cast<const void *>(C), sizeof buf);
        if (nth > 1) {
            ggml_barrier(params->threadpool);
        }
    }
    int8_t *  q  = reinterpret_cast<int8_t *>(buf);
    float *   sa = reinterpret_cast<float *>(buf + n * K);
    int32_t * za = reinterpret_cast<int32_t *>(buf + n * K + 4 * n);
    for (int64_t j = n * ith / nth; j < n * (ith + 1) / nth; ++j) {
        neurun_rows_quant_col(col(j, wide_tmp), K, q + K * j, &sa[j], &za[j]);
    }
    if (nth > 1) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
    }
    const neurun_rows_cols cl = { q, sa, za, K };
    for (int64_t job = ith; job < np; job = nth > 1 ? ggml_threadpool_chunk_add(params->threadpool, 1) : job + 1) {
        neurun_rows_job(w, m, k, cl, n, C, ldc, job, job + 1);
    }
    if (nth > 1 && !one) {
        ggml_barrier(params->threadpool);
    }
    return true;
}

const uint8_t * neurun_pnl_copy_of(const ggml_tensor * node, const void * A, int64_t m, int64_t k, int64_t lda) {
    const ggml_tensor * wt = node != nullptr && node->op == GGML_OP_MUL_MAT ? node->src[0] : nullptr;
    const auto *        L  = wt != nullptr ? static_cast<const neurun_q8_panels *>(wt->extra) : nullptr;
    if (L == nullptr || std::memcmp(L->magic, "NRQ8PNL1", 8) != 0 || wt->data != A || wt->type != GGML_TYPE_Q8_0 ||
        L->rows != m || L->blocks != k || lda != k) {
        return nullptr;
    }
    return L->data;
}

bool neurun_pnl_owns(int64_t m, int64_t k, const void * A, int64_t lda, int Atype) {
    if (Atype != GGML_TYPE_Q8_0) {
        return false;
    }
    const ggml_tensor * node = neurun_current_node();
    return (neurun_pnl_copy_of(node, A, m, k, lda) != nullptr && neurun_pnl_enabled()) ||
           (neurun_rows_copy_of(node, A, m, k, lda) != nullptr && neurun_rows_enabled());
}

bool neurun_pnl_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                    int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype, int Ctype) {
    if (Atype != GGML_TYPE_Q8_0 || Ctype != GGML_TYPE_F32 || m < 1 || n < 1 || k < 1) {
        return false;
    }
    const ggml_tensor * node = neurun_current_node();
    if (Btype == GGML_TYPE_F32 || Btype == GGML_TYPE_Q8_0) {
        if (const uint8_t * wr = neurun_rows_copy_of(node, A, m, k, lda); wr != nullptr && neurun_rows_enabled()) {
            return neurun_rows_try(params, wr, m, n, k, B, ldb, Btype, static_cast<float *>(C), ldc,
                                   node->ne[2] * node->ne[3] == 1);
        }
    }
    const bool few = Btype == GGML_TYPE_F32;
    if (few ? !neurun_few_ok(n, k, lda, ldb) : Btype != GGML_TYPE_Q8_0) {
        return false;
    }
    const uint8_t *     w    = neurun_pnl_copy_of(node, A, m, k, lda);
    if (w == nullptr || !neurun_pnl_enabled()) {
        return false;
    }
    const int     ith = params->ith;
    const int     nth = params->nth;
    float *       c   = static_cast<float *>(C);
    const int64_t np  = neurun_pnl_count(m);

    if (few) {

        static const ggml_from_float_t from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        alignas(16) block_q8_0         Bq[neurun_few_max_cols * neurun_few_max_blocks];
        alignas(16) float              dB[neurun_few_max_cols * neurun_few_max_blocks];
        const float *                  X     = static_cast<const float *>(B);
        bool                           ready = false;
        auto                           run   = [&](int64_t p0, int64_t p1) {
            if (!ready) {
                for (int64_t j = 0; j < n; ++j) {
                    from_float(X + ldb * j, Bq + k * j, QK8_0 * k);
                    for (int64_t l = 0; l < k; ++l) {
                        dB[k * j + l] = GGML_CPU_FP16_TO_FP32(Bq[k * j + l].d);
                    }
                }
                ready = true;
            }
            neurun_pnl_job(w, m, k, Bq, k, dB, n, c, ldc, p0, p1);
        };

        const int64_t        step = std::max<int64_t>(1, (np + (nth <= 2 ? 1 : 2) * nth - 1) / ((nth <= 2 ? 1 : 2) * nth));
        const int64_t        jobs = (np + step - 1) / step;
        neurun_few_counter * ctr  = neurun_few_counter_for(params->threadpool, nth);
        if (ctr != nullptr) {
            const uint32_t p = ++ctr->seq[ith].n;
            for (int64_t job; (job = neurun_few_next(ctr, p, jobs)) >= 0;) {
                run(job * step, std::min(np, (job + 1) * step));
            }
        } else {
            for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
                run(job * step, std::min(np, (job + 1) * step));
            }
        }
        return true;
    }

    const auto * b   = static_cast<const block_q8_0 *>(B);
    const bool   one = node->ne[2] * node->ne[3] == 1;
    if (nth > 1 && !one) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
    }
    static thread_local std::vector<float> dbuf;
    bool                                   ready = false;
    for (int64_t job = ith; job < np; job = nth > 1 ? ggml_threadpool_chunk_add(params->threadpool, 1) : job + 1) {
        if (!ready) {
            if (static_cast<int64_t>(dbuf.size()) < n * k) {
                dbuf.resize(static_cast<size_t>(n * k));
            }
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t l = 0; l < k; ++l) {
                    dbuf[k * j + l] = GGML_CPU_FP16_TO_FP32(b[ldb * j + l].d);
                }
            }
            ready = true;
        }
        neurun_pnl_job(w, m, k, b, ldb, dbuf.data(), n, c, ldc, job, job + 1);
    }
    if (nth > 1 && !one) {
        ggml_barrier(params->threadpool);
    }
    return true;
}

}

#endif

#include "matmul_chain.h"
#include "neurun/work.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
#define NEURUN_CHAIN_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#define NEURUN_CHAIN_AVX2 1
#include <immintrin.h>

#if defined(NEURUN_X86_KERNELS) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NEURUN_CHAIN_AVX512 1
#if defined(_MSC_VER) && defined(__clang__)

#include <avx512fintrin.h>
#endif
extern "C" int neurun_q8_0_x86_isa(void);
#define NEURUN_CHAIN_T_Z __attribute__((target("avx512f")))
#endif
#endif

namespace neurun::chain {

namespace {

constexpr int64_t CHAIN_COLS = 128;
constexpr int CHAIN_TAPS = 16;

constexpr int64_t CHAIN_WT_MAX = 16 * 1024;

void pack_k_major(const float * src, int64_t ss, int64_t n, int64_t npad, int64_t K, float * dst, int64_t ldd) {
    int64_t t = 0;
#ifdef NEURUN_CHAIN_NEON
    for (; t + 4 <= n; t += 4) {
        const float * s0 = src + t * ss, * s1 = s0 + ss, * s2 = s1 + ss, * s3 = s2 + ss;
        int64_t k = 0;
        for (; k + 4 <= K; k += 4) {
            const float32x4_t r0 = vld1q_f32(s0 + k), r1 = vld1q_f32(s1 + k), r2 = vld1q_f32(s2 + k), r3 = vld1q_f32(s3 + k);
            const float64x2_t l01 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1)), h01 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
            const float64x2_t l23 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3)), h23 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
            vst1q_f32(dst + (k + 0) * ldd + t, vreinterpretq_f32_f64(vtrn1q_f64(l01, l23)));
            vst1q_f32(dst + (k + 1) * ldd + t, vreinterpretq_f32_f64(vtrn1q_f64(h01, h23)));
            vst1q_f32(dst + (k + 2) * ldd + t, vreinterpretq_f32_f64(vtrn2q_f64(l01, l23)));
            vst1q_f32(dst + (k + 3) * ldd + t, vreinterpretq_f32_f64(vtrn2q_f64(h01, h23)));
        }
        for (; k < K; ++k) {
            float * d = dst + k * ldd + t;
            d[0] = s0[k];
            d[1] = s1[k];
            d[2] = s2[k];
            d[3] = s3[k];
        }
    }
#elif defined(NEURUN_CHAIN_AVX2)
    for (; t + 4 <= n; t += 4) {
        const float * s0 = src + t * ss, * s1 = s0 + ss, * s2 = s1 + ss, * s3 = s2 + ss;
        int64_t k = 0;
        for (; k + 4 <= K; k += 4) {
            __m128 r0 = _mm_loadu_ps(s0 + k), r1 = _mm_loadu_ps(s1 + k), r2 = _mm_loadu_ps(s2 + k), r3 = _mm_loadu_ps(s3 + k);
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            _mm_storeu_ps(dst + (k + 0) * ldd + t, r0);
            _mm_storeu_ps(dst + (k + 1) * ldd + t, r1);
            _mm_storeu_ps(dst + (k + 2) * ldd + t, r2);
            _mm_storeu_ps(dst + (k + 3) * ldd + t, r3);
        }
        for (; k < K; ++k) {
            float * d = dst + k * ldd + t;
            d[0] = s0[k];
            d[1] = s1[k];
            d[2] = s2[k];
            d[3] = s3[k];
        }
    }
#endif
    for (; t < n; ++t)
        for (int64_t k = 0; k < K; ++k) dst[k * ldd + t] = src[t * ss + k];
    for (int64_t k = 0; k < K && t < npad; ++k) std::memset(dst + k * ldd + t, 0, (size_t) (npad - t) * sizeof(float));
}

void panel_scalar(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows) {
    for (int64_t t = 0; t < ncols; ++t)
        for (int64_t o = 0; o < rows; ++o) {
            float v = out[t * 32 + o];
            for (int s = 0; s < nseg; ++s)
                for (int64_t k = 0; k < segs[s].K; ++k) v = std::fma(segs[s].XT[k * ldx + t], segs[s].WT[k * 32 + o], v);
            out[t * 32 + o] = v;
        }
}

#ifdef NEURUN_CHAIN_NEON

void panel_neon(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows) {
    for (int64_t t0 = 0; t0 < ncols; t0 += 8)
        for (int64_t o0 = 0; o0 < rows; o0 += 8) {
            float32x4_t a[8][2];
            for (int c = 0; c < 8; ++c)
                for (int v = 0; v < 2; ++v) a[c][v] = vld1q_f32(out + (t0 + c) * 32 + o0 + 4 * v);
            for (int s = 0; s < nseg; ++s) {
                const float * xp = segs[s].XT + t0, * wp = segs[s].WT + o0;
                for (int64_t k = 0; k < segs[s].K; ++k, xp += ldx, wp += 32) {
                    const float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
                    const float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4);
#define NEURUN_CHAIN_FMA(c, xv, lane)                          \
    a[c][0] = vfmaq_laneq_f32(a[c][0], w0, xv, lane);         \
    a[c][1] = vfmaq_laneq_f32(a[c][1], w1, xv, lane);
                    NEURUN_CHAIN_FMA(0, x0, 0)
                    NEURUN_CHAIN_FMA(1, x0, 1)
                    NEURUN_CHAIN_FMA(2, x0, 2)
                    NEURUN_CHAIN_FMA(3, x0, 3)
                    NEURUN_CHAIN_FMA(4, x1, 0)
                    NEURUN_CHAIN_FMA(5, x1, 1)
                    NEURUN_CHAIN_FMA(6, x1, 2)
                    NEURUN_CHAIN_FMA(7, x1, 3)
#undef NEURUN_CHAIN_FMA
                }
            }
            for (int c = 0; c < 8; ++c)
                for (int v = 0; v < 2; ++v) vst1q_f32(out + (t0 + c) * 32 + o0 + 4 * v, a[c][v]);
        }
}
#endif

#ifdef NEURUN_CHAIN_AVX2

template <int C, int V>
inline void block_avx2(const Seg * segs, int nseg, int64_t ldx, float * out) {
    __m256 a[C][V];
    for (int c = 0; c < C; ++c)
        for (int v = 0; v < V; ++v) a[c][v] = _mm256_loadu_ps(out + c * 32 + 8 * v);
    for (int s = 0; s < nseg; ++s) {
        const float * xp = segs[s].XT, * wp = segs[s].WT;
        for (int64_t k = 0; k < segs[s].K; ++k, xp += ldx, wp += 32) {
            __m256 w[V];
            for (int v = 0; v < V; ++v) w[v] = _mm256_loadu_ps(wp + 8 * v);
            for (int c = 0; c < C; ++c) {
                const __m256 x = _mm256_broadcast_ss(xp + c);
                for (int v = 0; v < V; ++v) a[c][v] = _mm256_fmadd_ps(w[v], x, a[c][v]);
            }
        }
    }
    for (int c = 0; c < C; ++c)
        for (int v = 0; v < V; ++v) _mm256_storeu_ps(out + c * 32 + 8 * v, a[c][v]);
}

void panel_avx2(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows) {
    std::vector<Seg> at(segs, segs + nseg);
    for (int64_t o0 = 0; o0 < rows; o0 += 16) {
        const bool two = o0 + 8 < rows;
        for (int64_t t0 = 0; t0 < ncols;) {
            const int64_t left = ncols - t0, c = left >= 6 ? 6 : left >= 4 ? 4 : 2;
            for (int s = 0; s < nseg; ++s) at[s] = {segs[s].XT + t0, segs[s].WT + o0, segs[s].K};
            float * o = out + t0 * 32 + o0;
            if (c == 6) two ? block_avx2<6, 2>(at.data(), nseg, ldx, o) : block_avx2<6, 1>(at.data(), nseg, ldx, o);
            else if (c == 4) two ? block_avx2<4, 2>(at.data(), nseg, ldx, o) : block_avx2<4, 1>(at.data(), nseg, ldx, o);
            else two ? block_avx2<2, 2>(at.data(), nseg, ldx, o) : block_avx2<2, 1>(at.data(), nseg, ldx, o);
            t0 += c;
        }
    }
}

#ifdef NEURUN_CHAIN_AVX512

template <int C, int V>
NEURUN_CHAIN_T_Z inline void block_avx512(const Seg * segs, int nseg, int64_t ldx, int64_t t0, float * out) {
    __m512 a[C][V];
#pragma GCC unroll 16
    for (int c = 0; c < C; ++c) {
#pragma GCC unroll 2
        for (int v = 0; v < V; ++v) a[c][v] = _mm512_loadu_ps(out + c * 32 + 16 * v);
    }
    for (int s = 0; s < nseg; ++s) {
        const float * xp = segs[s].XT + t0, * wp = segs[s].WT;
        for (int64_t k = 0; k < segs[s].K; ++k, xp += ldx, wp += 32) {
            __m512 w[V];
#pragma GCC unroll 2
            for (int v = 0; v < V; ++v) w[v] = _mm512_loadu_ps(wp + 16 * v);
#pragma GCC unroll 16
            for (int c = 0; c < C; ++c) {
                const __m512 x = _mm512_set1_ps(xp[c]);
#pragma GCC unroll 2
                for (int v = 0; v < V; ++v) a[c][v] = _mm512_fmadd_ps(w[v], x, a[c][v]);
            }
        }
    }
#pragma GCC unroll 16
    for (int c = 0; c < C; ++c) {
#pragma GCC unroll 2
        for (int v = 0; v < V; ++v) _mm512_storeu_ps(out + c * 32 + 16 * v, a[c][v]);
    }
}

void panel_avx512(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows) {
    const bool two = rows > 16;
    for (int64_t t0 = 0; t0 < ncols;) {
        const int64_t c = std::min<int64_t>(12, ncols - t0);
        float * o = out + t0 * 32;
        switch (c) {
#define NEURUN_C(n) case n: two ? block_avx512<n, 2>(segs, nseg, ldx, t0, o) : block_avx512<n, 1>(segs, nseg, ldx, t0, o); break;
            NEURUN_C(1) NEURUN_C(2) NEURUN_C(3) NEURUN_C(4) NEURUN_C(5) NEURUN_C(6)
            NEURUN_C(7) NEURUN_C(8) NEURUN_C(9) NEURUN_C(10) NEURUN_C(11) NEURUN_C(12)
#undef NEURUN_C
        }
        t0 += c;
    }
}
#endif

template <int V>
inline void thin_avx2(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t t, int64_t o) {
    float v[8 * V];
    for (int i = 0; i < 8 * V; ++i) v[i] = out[(t + i) * 32 + o];
    __m256 a[V];
    for (int i = 0; i < V; ++i) a[i] = _mm256_loadu_ps(v + 8 * i);
    for (int s = 0; s < nseg; ++s) {
        const float * xp = segs[s].XT + t, * wp = segs[s].WT + o;
        for (int64_t k = 0; k < segs[s].K; ++k, xp += ldx, wp += 32) {
            const __m256 w = _mm256_broadcast_ss(wp);
            for (int i = 0; i < V; ++i) a[i] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 8 * i), a[i]);
        }
    }
    for (int i = 0; i < V; ++i) _mm256_storeu_ps(v + 8 * i, a[i]);
    for (int i = 0; i < 8 * V; ++i) out[(t + i) * 32 + o] = v[i];
}
#endif

void panel_thin(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows) {
    for (int64_t o = 0; o < rows; ++o) {
        int64_t t = 0;
#ifdef NEURUN_CHAIN_NEON
        for (; t + 64 <= ncols; t += 64) {
            float v[64];
            for (int i = 0; i < 64; ++i) v[i] = out[(t + i) * 32 + o];
            float32x4_t a[16];
            for (int i = 0; i < 16; ++i) a[i] = vld1q_f32(v + 4 * i);
            for (int s = 0; s < nseg; ++s) {
                const float * xp = segs[s].XT + t, * wp = segs[s].WT + o;
                for (int64_t k = 0; k < segs[s].K; ++k, xp += ldx, wp += 32) {
                    const float wv = *wp;
                    for (int i = 0; i < 16; ++i) a[i] = vfmaq_n_f32(a[i], vld1q_f32(xp + 4 * i), wv);
                }
            }
            for (int i = 0; i < 16; ++i) vst1q_f32(v + 4 * i, a[i]);
            for (int i = 0; i < 64; ++i) out[(t + i) * 32 + o] = v[i];
        }
        for (; t + 16 <= ncols; t += 16) {
            float v[16];
            for (int i = 0; i < 16; ++i) v[i] = out[(t + i) * 32 + o];
            float32x4_t a0 = vld1q_f32(v), a1 = vld1q_f32(v + 4), a2 = vld1q_f32(v + 8), a3 = vld1q_f32(v + 12);
            for (int s = 0; s < nseg; ++s) {
                const float * xp = segs[s].XT + t, * wp = segs[s].WT + o;
                for (int64_t k = 0; k < segs[s].K; ++k, xp += ldx, wp += 32) {
                    const float wv = *wp;
                    a0 = vfmaq_n_f32(a0, vld1q_f32(xp), wv);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(xp + 4), wv);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(xp + 8), wv);
                    a3 = vfmaq_n_f32(a3, vld1q_f32(xp + 12), wv);
                }
            }
            vst1q_f32(v, a0);
            vst1q_f32(v + 4, a1);
            vst1q_f32(v + 8, a2);
            vst1q_f32(v + 12, a3);
            for (int i = 0; i < 16; ++i) out[(t + i) * 32 + o] = v[i];
        }
        for (; t + 4 <= ncols; t += 4) {
            const float v0[4] = {out[t * 32 + o], out[(t + 1) * 32 + o], out[(t + 2) * 32 + o], out[(t + 3) * 32 + o]};
            float32x4_t a = vld1q_f32(v0);
            for (int s = 0; s < nseg; ++s)
                for (int64_t k = 0; k < segs[s].K; ++k)
                    a = vfmaq_n_f32(a, vld1q_f32(segs[s].XT + k * ldx + t), segs[s].WT[k * 32 + o]);
            float v[4];
            vst1q_f32(v, a);
            for (int i = 0; i < 4; ++i) out[(t + i) * 32 + o] = v[i];
        }
#elif defined(NEURUN_CHAIN_AVX2)
        for (; t + 64 <= ncols; t += 64) thin_avx2<8>(segs, nseg, ldx, out, t, o);
        for (; t + 8 <= ncols; t += 8) thin_avx2<1>(segs, nseg, ldx, out, t, o);
#endif
        for (; t < ncols; ++t) {
            float v = out[t * 32 + o];
            for (int s = 0; s < nseg; ++s)
                for (int64_t k = 0; k < segs[s].K; ++k) v = std::fma(segs[s].XT[k * ldx + t], segs[s].WT[k * 32 + o], v);
            out[t * 32 + o] = v;
        }
    }
}

enum class Panel { scalar, neon, avx2, avx512, sme, thin };

void run_panel(Panel p, const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows, bool load) {
#if NEURUN_CHAIN_SME
    if (p == Panel::sme) {
        sme_panel(segs, nseg, ldx, out, ncols, rows, load);
        return;
    }
#endif
    if (!load) std::memset(out, 0, (size_t) ncols * 32 * sizeof(float));
    switch (p) {
#ifdef NEURUN_CHAIN_NEON
        case Panel::neon: panel_neon(segs, nseg, ldx, out, ncols, rows); return;
#endif
#ifdef NEURUN_CHAIN_AVX2
        case Panel::avx2: panel_avx2(segs, nseg, ldx, out, ncols, rows); return;
#endif
#ifdef NEURUN_CHAIN_AVX512
        case Panel::avx512: panel_avx512(segs, nseg, ldx, out, ncols, rows); return;
#endif
        case Panel::thin: panel_thin(segs, nseg, ldx, out, ncols, rows); return;
        default: panel_scalar(segs, nseg, ldx, out, ncols, rows); return;
    }
}

bool panel_matches(Panel p) {
    uint64_t state = 0x2545f4914f6cdd1dull;
    auto next = [&state] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t) (state >> 16);
    };
    auto value = [&next] {
        const uint32_t r = next();
        if (r % 11 == 0) return (r & 64) ? -0.0f : 0.0f;
        const float v = std::ldexp(1.0f + (float) (next() & 0xffffff) / 16777216.0f, (int) (next() % 93) - 80);
        return (r & 2) ? -v : v;
    };
    for (const int64_t K0 : {int64_t(1), int64_t(19)})
        for (const int64_t rows : {int64_t(32), int64_t(16), int64_t(3)})
            for (const bool load : {true, false}) {
                if ((p == Panel::thin) != (rows < 8)) continue;
                constexpr int64_t n = 64, ldx = n + 3;
                const int64_t K1 = K0 == 1 ? 19 : 70, K = std::max(K0, K1);
                std::vector<float> XT((size_t) (K * ldx)), W0((size_t) (K0 * 32)), W1((size_t) (K1 * 32));
                std::vector<float> ref((size_t) (n * 32)), got;
                for (float & v : XT) v = value();
                for (float & v : W0) v = value();
                for (float & v : W1) v = value();
                for (float & v : ref) v = value();
                const Seg segs[2] = {{XT.data(), W0.data(), K0}, {XT.data() + 3, W1.data(), K1}};
                got = ref;
                run_panel(Panel::scalar, segs, 2, ldx, ref.data(), n, rows, load);
                run_panel(p, segs, 2, ldx, got.data(), n, rows, load);
                for (int64_t t = 0; t < n; ++t)
                    if (std::memcmp(&ref[t * 32], &got[t * 32], (size_t) rows * sizeof(float)) != 0) return false;
            }
    return true;
}

Panel chain_panel() {
    static const Panel p = [] {
#if NEURUN_CHAIN_SME
        const char * env = ((const char *) 0);
        if (!(env && env[0] == '0' && env[1] == '\0') && sme_present()) {
            if (panel_matches(Panel::sme)) {
                (void) 0;
                return Panel::sme;
            }
            (void) 0;
        }
#endif
#ifdef NEURUN_CHAIN_NEON
        if (panel_matches(Panel::neon)) {
            (void) 0;
            return Panel::neon;
        }
        (void) 0;
#endif
#ifdef NEURUN_CHAIN_AVX512
        if (neurun_q8_0_x86_isa() == 3 && panel_matches(Panel::avx512)) return Panel::avx512;
#endif
#ifdef NEURUN_CHAIN_AVX2
        if (panel_matches(Panel::avx2)) return Panel::avx2;
#endif
        return Panel::scalar;
    }();
    return p;
}

bool chain_thin_ok() {
    static const bool ok = [] {
        if (panel_matches(Panel::thin)) return true;
        (void) 0;
        return false;
    }();
    return ok;
}

struct Packed {
    char magic[8];
    int64_t R;
    std::unique_ptr<float[]> data;
};
constexpr char PACKED_MAGIC[8] = {'N', 'R', 'C', 'H', 'A', 'I', 'N', '1'};

const float * packed_of(const ggml_tensor * w, int64_t R) {
    const auto * p = static_cast<const Packed *>(w->extra);
    return p && std::memcmp(p->magic, PACKED_MAGIC, sizeof p->magic) == 0 && p->R == R ? p->data.get() : nullptr;
}

void pack_weights(const ggml_tensor * w, int64_t R, int64_t M, int64_t o0, int64_t no, int64_t j, int64_t npad, float * wt) {
    const float * wd = static_cast<const float *>(w->data);
    const int64_t K = w->ne[0], ws = w->nb[1] / sizeof(float), wj = w->nb[2] / sizeof(float);
    if (R) {
        pack_k_major(wd + o0 * ws, ws, no, 16, K, wt, 32);
        pack_k_major(wd + (o0 + M) * ws, ws, no, 16, K, wt + 16, 32);
    } else {
        pack_k_major(wd + j * wj + o0 * ws, ws, no, npad, K, wt, 32);
    }
}

void chain_run(ggml_tensor * dst, int nth, int64_t dil, const ggml_tensor * w, const ggml_tensor * x,
               const ggml_tensor * b, const ggml_tensor * acc, const ggml_tensor * hist, const ggml_tensor * res,
               int64_t R, const ggml_tensor * tail, ggml_tensor * tail_out) {
    const float * rd = res ? static_cast<const float *>(res->data) : nullptr;
    const int64_t rs = res ? res->nb[1] / sizeof(float) : 0;
    const int64_t K = w->ne[0], M = R ? w->ne[1] / 2 : w->ne[1], J = w->ne[2], N = R ? x->ne[1] : dst->ne[1];
    const int64_t halo = (J - 1) * dil, C = R ? M / R : 0;
    const int64_t prow = R ? 16 : 32;
    const float * td = tail ? static_cast<const float *>(tail->data) : nullptr;
    float * tod = tail_out ? static_cast<float *>(tail_out->data) : nullptr;
    const int64_t xs = x->nb[1] / sizeof(float);
    const int64_t ds = dst->nb[1] / sizeof(float), as = acc ? acc->nb[1] / sizeof(float) : 0;
    const float * xd = static_cast<const float *>(x->data);
    const float * hd = hist ? static_cast<const float *>(hist->data) : nullptr;
    const int64_t hs = hist ? hist->nb[1] / sizeof(float) : 0;

    auto pack_input = [&](int64_t c, int64_t n, int64_t npad, float * XT, int64_t ldx) {
        if (!hd) {
            pack_k_major(xd + c * xs, xs, n, npad, K, XT, ldx);
            return;
        }
        const int64_t nh = std::max<int64_t>(0, std::min(n, halo - c));
        if (nh > 0) pack_k_major(hd + c * hs, hs, nh, nh, K, XT, ldx);
        pack_k_major(n > nh ? xd + (c + nh - halo) * xs : xd, xs, n - nh, npad - nh, K, XT + nh, ldx);
    };
    const float * bd = b ? static_cast<const float *>(b->data) : nullptr;
    const float * ad = acc ? static_cast<const float *>(acc->data) : nullptr;
    float * dd = static_cast<float *>(dst->data);
    const bool thin = !R && M < 8 && chain_thin_ok();
    const Panel p = thin ? Panel::thin : chain_panel();
    const int64_t ucols = R ? CHAIN_COLS - 1 : CHAIN_COLS;
    const int64_t ncc = (N + ucols - 1) / ucols;

    const int64_t cround = p == Panel::sme ? (!R && M <= 16 ? 64 : 32) : p == Panel::avx512 ? 1 : 8;
    const float * packed = packed_of(w, R);
    int64_t rows = thin ? M : prow;
    if (p == Panel::sme) {
        const int64_t want = std::max<int64_t>(1, (2 * nth + ncc - 1) / ncc);
        rows = std::max<int64_t>(prow, ((M + want - 1) / want + prow - 1) / prow * prow);
    }
    const int64_t nrg = (M + rows - 1) / rows;
    const int64_t G = packed ? J : std::min(J, std::max<int64_t>(1, CHAIN_WT_MAX / (K * 32)));
    thread_local std::vector<float> buf;
    WorkUnits work(dst, nth, (int) (nrg * ncc));
    for (int u; work.next(u);) {
        const int64_t r0 = (u % nrg) * rows, r1 = std::min(M, r0 + rows), npan = (r1 - r0 + prow - 1) / prow;
        const int64_t c0 = (u / nrg) * ucols, nc = std::min(N, c0 + ucols) - c0;
        const int64_t e = R && c0 > 0 ? 1 : 0;
        const int64_t ncp = (nc + e + cround - 1) / cround * cround, ldx = ncp + halo;
        const int64_t wfloats = packed ? 0 : G * K * 32;
        const size_t need = (size_t) (K * ldx + wfloats + npan * ncp * 32);
        if (buf.capacity() < need) {
            std::vector<float>().swap(buf);
            buf.reserve(need);
        }
        buf.resize(need);
        float * XT = buf.data(), * WT = XT + K * ldx, * outs = WT + wfloats;
        pack_input(c0 - e, std::min(nc + e + halo, ncp + halo), ldx, XT, ldx);
        for (int64_t q = 0; q < npan; ++q) {
            const int64_t o0 = r0 + prow * q, no = std::min<int64_t>(prow, r1 - o0);
            float * out = outs + q * ncp * 32;
            if (ad) {
                for (int64_t t = 0; t < ncp; ++t) {
                    float * ot = out + t * 32;
                    std::memset(ot, 0, 32 * sizeof(float));
                    if (t < nc) std::memcpy(ot, ad + (c0 + t) * as + o0, (size_t) no * sizeof(float));
                }
            }
            for (int64_t j0 = 0; j0 < J; j0 += G) {
                const int64_t g = std::min(G, J - j0);
                Seg segs[CHAIN_TAPS];
                for (int64_t j = 0; j < g; ++j) {
                    const float * wt = packed ? packed + (o0 / prow * J + j) * K * 32 : WT + j * K * 32;
                    if (!packed) pack_weights(w, R, M, o0, no, j0 + j, thin ? no : 32, WT + j * K * 32);
                    segs[j] = {XT + (j0 + j) * dil, wt, K};
                }
                run_panel(p, segs, (int) g, ldx, out, ncp, R ? 32 : no, j0 > 0 || ad != nullptr);
            }
            if (R) {
                const int64_t i = o0 / C, c = o0 % C;
                for (int64_t t = 0; t < nc; ++t) {
                    const float * ot = out + (t + e) * 32;
                    const float * pv = c0 + t > 0 ? out + (t + e - 1) * 32 + 16 : td + o0;
                    float * d = dd + ((c0 + t) * R + i) * ds + c;
                    if (bd) {
                        for (int64_t o = 0; o < no; ++o) {
                            const float s = ot[o] + pv[o];
                            d[o] = s + bd[c + o];
                        }
                    } else {
                        for (int64_t o = 0; o < no; ++o) d[o] = ot[o] + pv[o];
                    }
                }
                if (c0 + nc == N) std::memcpy(tod + o0, out + (nc - 1 + e) * 32 + 16, (size_t) no * sizeof(float));
                continue;
            }
            for (int64_t t = 0; t < nc; ++t) {
                const float * ot = out + t * 32;
                float * d = dd + (c0 + t) * ds + o0;
                if (rd) {
                    const float * r = rd + (c0 + t) * rs + o0;
                    for (int64_t o = 0; o < no; ++o) {
                        const float y = bd ? ot[o] + bd[o0 + o] : ot[o];
                        d[o] = r[o] + y;
                    }
                } else if (bd) {
                    for (int64_t o = 0; o < no; ++o) d[o] = ot[o] + bd[o0 + o];
                } else {
                    std::memcpy(d, ot, (size_t) no * sizeof(float));
                }
            }
        }
    }
}

void chain_op(ggml_tensor * dst, int, int nth, void * ud) {
    chain_run(dst, nth, (int64_t) reinterpret_cast<intptr_t>(ud), dst->src[0], dst->src[1], dst->src[2], dst->src[3],
              dst->src[4], dst->src[5], 0, nullptr, nullptr);
}

void tconv_op(ggml_tensor * dst, int, int nth, void * ud) {
    chain_run(dst, nth, 1, dst->src[0], dst->src[1], dst->src[2], nullptr, nullptr, nullptr,
              (int64_t) reinterpret_cast<intptr_t>(ud), dst->src[3], dst->src[4]);
}

}

std::shared_ptr<void> prepack(ggml_tensor * w, int r) {
    if (!w || !w->data || w->type != GGML_TYPE_F32 || w->extra || w->ne[3] != 1 || w->ne[2] > CHAIN_TAPS) return nullptr;
    const int64_t K = w->ne[0], J = w->ne[2], M = r ? w->ne[1] / 2 : w->ne[1], prow = r ? 16 : 32;
    const int64_t np = (M + prow - 1) / prow;
    std::shared_ptr<Packed> p(new Packed{{}, r, std::unique_ptr<float[]>(new float[(size_t) (np * J * K * 32)])});
    std::memcpy(p->magic, PACKED_MAGIC, sizeof p->magic);
    for (int64_t q = 0; q < np; ++q)
        for (int64_t j = 0; j < J; ++j)
            pack_weights(w, r, M, q * prow, std::min(prow, M - q * prow), j, 32, p->data.get() + (q * J + j) * K * 32);
    w->extra = p.get();
    return p;
}

ggml_tensor * node(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int dil, ggml_tensor * b, ggml_tensor * acc,
                   ggml_tensor * hist, ggml_tensor * res) {
    const int64_t halo = (w->ne[2] - 1) * dil, N = hist ? x->ne[1] : x->ne[1] - halo;
    GGML_ASSERT(w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && w->ne[0] == x->ne[0] && w->ne[3] == 1 &&
                w->ne[2] <= CHAIN_TAPS && x->ne[2] == 1 && x->ne[3] == 1 && w->nb[0] == sizeof(float) &&
                x->nb[0] == sizeof(float) && w->nb[1] % sizeof(float) == 0 && w->nb[2] % sizeof(float) == 0 &&
                x->nb[1] % sizeof(float) == 0 && dil >= 1 && N >= 1);
    GGML_ASSERT(!b || (b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == w->ne[1]));
    GGML_ASSERT(!acc || (acc->type == GGML_TYPE_F32 && acc->ne[0] == w->ne[1] && acc->ne[1] == N &&
                         acc->ne[2] == 1 && acc->ne[3] == 1 && acc->nb[0] == sizeof(float) &&
                         acc->nb[1] % sizeof(float) == 0));
    GGML_ASSERT(!hist || (hist->type == GGML_TYPE_F32 && hist->ne[0] == w->ne[0] && hist->ne[1] == halo &&
                          hist->ne[2] == 1 && hist->ne[3] == 1 && hist->nb[0] == sizeof(float) &&
                          hist->nb[1] % sizeof(float) == 0 && halo > 0));
    GGML_ASSERT(!res || (res->type == GGML_TYPE_F32 && res->ne[0] == w->ne[1] && res->ne[1] == N &&
                         res->ne[2] == 1 && res->ne[3] == 1 && res->nb[0] == sizeof(float) &&
                         res->nb[1] % sizeof(float) == 0));
    ggml_tensor * args[6] = {w, x, b, acc, hist, res};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], N, 1, 1, args, res ? 6 : hist ? 5 : acc ? 4 : b ? 3 : 2,
                          chain_op, GGML_N_TASKS_MAX, reinterpret_cast<void *>((intptr_t) dil));
}

ggml_tensor * tnode(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int r, ggml_tensor * b, ggml_tensor * tail,
                    ggml_tensor * tail_out) {
    const int64_t C = r > 0 && w->ne[1] % (2 * r) == 0 ? w->ne[1] / (2 * r) : 0;
    GGML_ASSERT(w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && w->ne[0] == x->ne[0] && w->ne[2] == 1 &&
                w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 && w->nb[0] == sizeof(float) && x->nb[0] == sizeof(float) &&
                w->nb[1] % sizeof(float) == 0 && x->nb[1] % sizeof(float) == 0 && x->ne[1] >= 1 && C > 0 && C % 16 == 0);
    GGML_ASSERT(!b || (b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == C));
    for (const ggml_tensor * t : {tail, tail_out})
        GGML_ASSERT(t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == C && ggml_nelements(t) == C * r);
    ggml_tensor * args[5] = {w, x, b, tail, tail_out};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, C, (int64_t) r * x->ne[1], 1, 1, args, 5, tconv_op, GGML_N_TASKS_MAX,
                          reinterpret_cast<void *>((intptr_t) r));
}

}

#include "neurun/matmul.h"
#include "neurun/work.h"
#include "matmul_chain.h"

#include <algorithm>
#include <cstddef>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && !defined(__ARM_FEATURE_SVE)
#define NEURUN_MATMUL_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#define NEURUN_MATMUL_AVX2 1
#include <immintrin.h>
#endif

namespace neurun {

#if defined(NEURUN_MATMUL_NEON) || defined(NEURUN_MATMUL_AVX2)

namespace {

inline __attribute__((always_inline)) float finish(float v, const float * acc, const float * bias) {
    if (acc) v = *acc + v;
    return bias ? v + *bias : v;
}

using TileFn = void (*)(int, const float *, size_t, const float *, size_t, float *, size_t, const float *, const float *);

#ifdef NEURUN_MATMUL_NEON

template <int R, int C>
inline __attribute__((always_inline)) void tile(int K, const float * w, size_t ws, const float * x, size_t xs, float * d,
                                                size_t ds, const float * bias, const float * a) {
    float32x4_t acc[R][C][4];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            for (int j = 0; j < 4; ++j) acc[r][c][j] = vdupq_n_f32(0.0f);
    for (int k = 0; k < K; k += 16) {
        for (int j = 0; j < 4; ++j) {
            float32x4_t wv[R], xv[C];
            for (int r = 0; r < R; ++r) wv[r] = vld1q_f32(w + r * ws + k + 4 * j);
            for (int c = 0; c < C; ++c) xv[c] = vld1q_f32(x + c * xs + k + 4 * j);
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c) acc[r][c][j] = vfmaq_f32(acc[r][c][j], wv[r], xv[c]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            const float32x4_t s0 = vaddq_f32(acc[r][c][0], acc[r][c][2]);
            const float32x4_t s1 = vaddq_f32(acc[r][c][1], acc[r][c][3]);
            const float v = vaddvq_f32(vaddq_f32(s0, s1));

            d[c * ds + r] = finish(v, a ? a + c * ds + r : nullptr, bias ? bias + r : nullptr);
        }
}

template <int R, int C>
inline __attribute__((always_inline)) void tile_chains(int K, const float * w, size_t ws, const float * x, size_t xs,
                                                       float * d, size_t ds, const float * bias, const float * a) {
    float32x4_t part[4][R][C];
#pragma nounroll
    for (int j = 0; j < 4; ++j) {
        float32x4_t acc[R][C];
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) acc[r][c] = vdupq_n_f32(0.0f);
        for (int k = 4 * j; k < K; k += 16) {
            float32x4_t wv[R], xv[C];
            for (int r = 0; r < R; ++r) wv[r] = vld1q_f32(w + r * ws + k);
            for (int c = 0; c < C; ++c) xv[c] = vld1q_f32(x + c * xs + k);
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c) acc[r][c] = vfmaq_f32(acc[r][c], wv[r], xv[c]);
        }
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) part[j][r][c] = acc[r][c];
    }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            const float32x4_t s0 = vaddq_f32(part[0][r][c], part[2][r][c]);
            const float32x4_t s1 = vaddq_f32(part[1][r][c], part[3][r][c]);
            const float v = vaddvq_f32(vaddq_f32(s0, s1));
            d[c * ds + r] = finish(v, a ? a + c * ds + r : nullptr, bias ? bias + r : nullptr);
        }
}

template <int R, int C>
void tile_fn(int K, const float * w, size_t ws, const float * x, size_t xs, float * d, size_t ds, const float * bias,
             const float * a) {
    tile<R, C>(K, w, ws, x, xs, d, ds, bias, a);
}

template <int R, int C>
void chains_fn(int K, const float * w, size_t ws, const float * x, size_t xs, float * d, size_t ds, const float * bias,
               const float * a) {
    tile_chains<R, C>(K, w, ws, x, xs, d, ds, bias, a);
}

const TileFn TILES[5][4] = {
    {nullptr, nullptr, nullptr, nullptr},
    {nullptr, tile_fn<1, 1>, tile_fn<1, 2>, tile_fn<1, 3>},
    {nullptr, tile_fn<2, 1>, tile_fn<2, 2>, tile_fn<2, 3>},
    {nullptr, tile_fn<3, 1>, tile_fn<3, 2>, nullptr},
    {nullptr, tile_fn<4, 1>, nullptr, nullptr},
};

const TileFn CHAINS[5][6] = {
    {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
    {nullptr, chains_fn<1, 1>, chains_fn<1, 2>, chains_fn<1, 3>, chains_fn<1, 4>, chains_fn<1, 5>},
    {nullptr, chains_fn<2, 1>, chains_fn<2, 2>, chains_fn<2, 3>, chains_fn<2, 4>, chains_fn<2, 5>},
    {nullptr, chains_fn<3, 1>, chains_fn<3, 2>, chains_fn<3, 3>, chains_fn<3, 4>, chains_fn<3, 5>},
    {nullptr, chains_fn<4, 1>, chains_fn<4, 2>, chains_fn<4, 3>, chains_fn<4, 4>, chains_fn<4, 5>},
};
constexpr int CHAIN_COLUMNS = 5;
#else

inline float across(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template <int R, int C>
void tile_fn(int K, const float * w, size_t ws, const float * x, size_t xs, float * d, size_t ds, const float * bias,
             const float * a) {
    __m256 acc[R][C][2];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) acc[r][c][0] = acc[r][c][1] = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 16)
        for (int j = 0; j < 2; ++j)
            for (int c = 0; c < C; ++c) {
                const __m256 xv = _mm256_loadu_ps(x + c * xs + k + 8 * j);
                for (int r = 0; r < R; ++r)
                    acc[r][c][j] = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w + r * ws + k + 8 * j), acc[r][c][j]);
            }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            d[c * ds + r] = finish(across(_mm256_add_ps(acc[r][c][0], acc[r][c][1])), a ? a + c * ds + r : nullptr,
                                   bias ? bias + r : nullptr);
}

template <int R, int C>
void chains_fn(int K, const float * w, size_t ws, const float * x, size_t xs, float * d, size_t ds, const float * bias,
               const float * a) {
    __m256 part[2][R][C];
    for (int j = 0; j < 2; ++j) {
        __m256 acc[R][C];
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) acc[r][c] = _mm256_setzero_ps();
        for (int k = 8 * j; k < K; k += 16) {
            __m256 xv[C];
            for (int c = 0; c < C; ++c) xv[c] = _mm256_loadu_ps(x + c * xs + k);
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < C; ++c) acc[r][c] = _mm256_fmadd_ps(xv[c], _mm256_loadu_ps(w + r * ws + k), acc[r][c]);
        }
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) part[j][r][c] = acc[r][c];
    }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            d[c * ds + r] = finish(across(_mm256_add_ps(part[0][r][c], part[1][r][c])), a ? a + c * ds + r : nullptr,
                                   bias ? bias + r : nullptr);
}

const TileFn TILES[5][4] = {
    {nullptr, nullptr, nullptr, nullptr},
    {nullptr, tile_fn<1, 1>, tile_fn<1, 2>, nullptr},
    {nullptr, tile_fn<2, 1>, tile_fn<2, 2>, nullptr},
    {nullptr, tile_fn<3, 1>, tile_fn<3, 2>, nullptr},
    {nullptr, tile_fn<4, 1>, nullptr, nullptr},
};
const TileFn CHAINS[5][4] = {
    {nullptr, nullptr, nullptr, nullptr},
    {nullptr, chains_fn<1, 1>, chains_fn<1, 2>, chains_fn<1, 3>},
    {nullptr, chains_fn<2, 1>, chains_fn<2, 2>, chains_fn<2, 3>},
    {nullptr, chains_fn<3, 1>, chains_fn<3, 2>, chains_fn<3, 3>},
    {nullptr, chains_fn<4, 1>, chains_fn<4, 2>, chains_fn<4, 3>},
};
constexpr int CHAIN_COLUMNS = 3;
#endif

void mul_mat_op(ggml_tensor * dst, int, int nth, void *) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1], * b = dst->src[2], * acc = dst->src[3];
    const float * bd = b ? static_cast<const float *>(b->data) : nullptr;
    const float * ad = acc ? static_cast<const float *>(acc->data) : nullptr;
    const int K = (int) w->ne[0], M = (int) w->ne[1], N = (int) x->ne[1], P = (int) w->ne[2];
    const size_t ws = w->nb[1] / sizeof(float), xs = x->nb[1] / sizeof(float), ds = dst->nb[1] / sizeof(float);

    const bool chains = N >= 3;
    const int R = N == 1 ? 4 : N == 2 ? 3 : 4, C = N == 1 ? 1 : N == 2 ? 2 : CHAIN_COLUMNS;

    const int MB = N <= 2 && P == 1 ? std::max(R, (M + 4 * nth - 1) / (4 * nth) + R - 1) / R * R
                                    : std::max(R, (int) (32768 / ((size_t) K * sizeof(float))) / R * R);
    const int NB = N <= 2 ? N : 4 * C;
    const int nbr = (M + MB - 1) / MB, nbc = (N + NB - 1) / NB, units = nbr * nbc * P;
    auto unit = [&](int u) {
        const int p = u / (nbr * nbc), up = u % (nbr * nbc);
        const float * wd = reinterpret_cast<const float *>(static_cast<const char *>(w->data) + (size_t) p * w->nb[2]);
        const float * xd = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + (size_t) p * x->nb[2]);
        float * dd = reinterpret_cast<float *>(static_cast<char *>(dst->data) + (size_t) p * dst->nb[2]);
        const int r0 = (up % nbr) * MB, r1 = std::min(M, r0 + MB);
        const int c0 = (up / nbr) * NB, c1 = std::min(N, c0 + NB);
        for (int c = c0; c < c1; c += C) {
            const int cc = std::min(C, c1 - c);
            for (int r = r0; r < r1; r += R) {
                const int rr = std::min(R, r1 - r);
                (chains ? CHAINS[rr][cc] : TILES[rr][cc])(K, wd + (size_t) r * ws, ws, xd + (size_t) c * xs, xs,
                                                          dd + (size_t) c * ds + r, ds, bd ? bd + r : nullptr,
                                                          ad ? ad + (size_t) c * ds + r : nullptr);
            }
        }
    };
    WorkUnits work(dst, nth, units);
    for (int u; work.next(u);) unit(u);
}

}

static ggml_tensor * mul_mat_vec_dot(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * b,
                                     ggml_tensor * acc) {
    const bool fast = w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && w->ne[0] == x->ne[0] && w->ne[0] % 16 == 0 &&
                      w->ne[2] == x->ne[2] && w->ne[3] == 1 && x->ne[3] == 1 &&
                      w->nb[0] == sizeof(float) && x->nb[0] == sizeof(float) &&
                      w->nb[1] % sizeof(float) == 0 && x->nb[1] % sizeof(float) == 0 &&
                      (!b || (w->ne[2] == 1 && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_nelements(b) == w->ne[1])) &&
                      (!acc || (w->ne[2] == 1 && acc->type == GGML_TYPE_F32 && ggml_is_contiguous(acc) &&
                                acc->ne[0] == w->ne[1] && acc->ne[1] == x->ne[1] && acc->ne[2] == 1 && acc->ne[3] == 1));
    if (!fast) {
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        if (acc) y = ggml_add(ctx, acc, y);
        return b ? ggml_add(ctx, y, b) : y;
    }
    ggml_tensor * args[4] = {w, x, b, acc};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], w->ne[2], 1, args, acc ? 4 : b ? 3 : 2, mul_mat_op,
                          GGML_N_TASKS_MAX, nullptr);
}

#else

static ggml_tensor * mul_mat_vec_dot(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * b,
                                     ggml_tensor * acc) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (acc) y = ggml_add(ctx, acc, y);
    return b ? ggml_add(ctx, y, b) : y;
}

#endif

ggml_tensor * mul_mat_f32(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * b, ggml_tensor * acc,
                          Sum sum, ggml_tensor * res) {
    if (sum == Sum::chain) {
        GGML_ASSERT(w->ne[2] == 1);
        return chain::node(ctx, w, x, 1, b, acc, nullptr, res);
    }
    ggml_tensor * y = mul_mat_vec_dot(ctx, w, x, b, acc);
    return res ? ggml_add(ctx, res, y) : y;
}

ggml_tensor * conv_f32_chain(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int dil, ggml_tensor * b,
                             ggml_tensor * hist) {
    return chain::node(ctx, w, x, dil, b, nullptr, hist, nullptr);
}

ggml_tensor * tconv_f32_chain(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int r, ggml_tensor * b,
                              ggml_tensor * tail, ggml_tensor * tail_out) {
    return chain::tnode(ctx, w, x, r, b, tail, tail_out);
}

std::shared_ptr<void> chain_prepack(ggml_tensor * w, int r) {
#if defined(__x86_64__) || defined(_M_X64)
    return chain::prepack(w, r);
#else
    (void) w;
    (void) r;
    return nullptr;
#endif
}

}

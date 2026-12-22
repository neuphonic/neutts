#pragma once

#include "q8_0_x86.h"

#include <algorithm>
#include <vector>

namespace neurun_x86 {

constexpr int64_t F16_ROWS = 16;

NEURUN_T_AVX2 inline void f16_pack(const uint16_t * A, int64_t lda, int64_t m, int64_t r0, int64_t k, float * dst) {
    alignas(32) static const uint16_t zeros[8] = {0};
    for (int h = 0; h < 2; ++h) {
        const uint16_t * a[8];
        for (int r = 0; r < 8; ++r) a[r] = r0 + 8 * h + r < m ? A + (r0 + 8 * h + r) * lda : nullptr;
        int64_t e = 0;
        for (; e + 8 <= k; e += 8) {
            __m128i v[8], t[8];
            for (int r = 0; r < 8; ++r) v[r] = _mm_loadu_si128((const __m128i *) (a[r] ? a[r] + e : zeros));
            for (int i = 0; i < 4; ++i) {
                t[2 * i] = _mm_unpacklo_epi16(v[2 * i], v[2 * i + 1]);
                t[2 * i + 1] = _mm_unpackhi_epi16(v[2 * i], v[2 * i + 1]);
            }
            for (int i = 0; i < 2; ++i) {
                v[4 * i + 0] = _mm_unpacklo_epi32(t[4 * i + 0], t[4 * i + 2]);
                v[4 * i + 1] = _mm_unpackhi_epi32(t[4 * i + 0], t[4 * i + 2]);
                v[4 * i + 2] = _mm_unpacklo_epi32(t[4 * i + 1], t[4 * i + 3]);
                v[4 * i + 3] = _mm_unpackhi_epi32(t[4 * i + 1], t[4 * i + 3]);
            }
            for (int i = 0; i < 4; ++i) {
                _mm256_storeu_ps(dst + 16 * (e + 2 * i) + 8 * h, _mm256_cvtph_ps(_mm_unpacklo_epi64(v[i], v[4 + i])));
                _mm256_storeu_ps(dst + 16 * (e + 2 * i + 1) + 8 * h, _mm256_cvtph_ps(_mm_unpackhi_epi64(v[i], v[4 + i])));
            }
        }
        for (; e < k; ++e) {
            alignas(16) uint16_t c[8];
            for (int r = 0; r < 8; ++r) c[r] = a[r] ? a[r][e] : 0;
            _mm256_storeu_ps(dst + 16 * e + 8 * h, _mm256_cvtph_ps(_mm_load_si128((const __m128i *) c)));
        }
    }
}

NEURUN_T_AVX2 inline int64_t f16_nonzero(const float * b, int64_t k) {
    const __m256 z = _mm256_setzero_ps();
    while (k >= 8 && _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(b + k - 8), z, _CMP_NEQ_UQ)) == 0) k -= 8;
    while (k > 0 && k % 8 != 0 && b[k - 1] == 0.0f) --k;
    return k;
}

template <int V, int N>
NEURUN_T_Z inline void f16_tile_z(const float * w, int64_t k, const float * const * b, int64_t lim, float * const * out) {
    __m512 a[N][V];
    NEURUN_UNROLL
    for (int j = 0; j < N; ++j) {
        NEURUN_UNROLL
        for (int v = 0; v < V; ++v) a[j][v] = _mm512_setzero_ps();
    }
    for (int64_t e = 0; e < lim; ++e) {
        __m512 x[V];
        NEURUN_UNROLL
        for (int v = 0; v < V; ++v) x[v] = _mm512_loadu_ps(w + 16 * k * v + 16 * e);
        NEURUN_UNROLL
        for (int j = 0; j < N; ++j) {
            const __m512 y = _mm512_set1_ps(b[j][e]);
            NEURUN_UNROLL
            for (int v = 0; v < V; ++v) a[j][v] = _mm512_fmadd_ps(x[v], y, a[j][v]);
        }
    }
    NEURUN_UNROLL
    for (int j = 0; j < N; ++j) {
        NEURUN_UNROLL
        for (int v = 0; v < V; ++v) _mm512_storeu_ps(out[j] + 16 * v, a[j][v]);
    }
}
template <int N>
NEURUN_T_AVX2 inline void f16_tile_y(const float * w, int64_t k, const float * const * b, int64_t lim, float * const * out) {
    (void) k;
    __m256 a[N][2];
    NEURUN_UNROLL
    for (int j = 0; j < N; ++j) a[j][0] = a[j][1] = _mm256_setzero_ps();
    for (int64_t e = 0; e < lim; ++e) {
        const __m256 x0 = _mm256_loadu_ps(w + 16 * e), x1 = _mm256_loadu_ps(w + 16 * e + 8);
        NEURUN_UNROLL
        for (int j = 0; j < N; ++j) {
            const __m256 y = _mm256_broadcast_ss(b[j] + e);
            a[j][0] = _mm256_fmadd_ps(x0, y, a[j][0]);
            a[j][1] = _mm256_fmadd_ps(x1, y, a[j][1]);
        }
    }
    NEURUN_UNROLL
    for (int j = 0; j < N; ++j) {
        _mm256_storeu_ps(out[j], a[j][0]);
        _mm256_storeu_ps(out[j] + 8, a[j][1]);
    }
}

inline void f16_columns(Isa isa, const float * w, int64_t m, int64_t k, const float * B, int64_t ldb, float * C,
                        int64_t ldc, int64_t j0, int64_t j1) {
    const bool z = isa == AVX512VNNI;
    const int64_t np = (m + F16_ROWS - 1) / F16_ROWS, nmax = z ? 12 : 6;
    for (int64_t j = j0; j < j1;) {
        const int n = (int) std::min(nmax, j1 - j);
        const float * b[12];
        int64_t lim = 0;
        for (int q = 0; q < n; ++q) {
            b[q] = B + (j + q) * ldb;
            if (lim < k) lim = std::max(lim, f16_nonzero(b[q], k));
        }
        for (int64_t p = 0; p < np;) {
            const int v = z && p + 2 <= np ? 2 : 1;
            const int64_t i = p * F16_ROWS, rows = std::min<int64_t>(m - i, F16_ROWS * v);
            float tmp[12][2 * F16_ROWS];
            float * out[12];
            for (int q = 0; q < n; ++q) out[q] = rows == F16_ROWS * v ? C + (j + q) * ldc + i : tmp[q];
            const float * wp = w + p * F16_ROWS * k;
#define NEURUN_C(N) case N: if (v == 2) f16_tile_z<2, N>(wp, k, b, lim, out); else f16_tile_z<1, N>(wp, k, b, lim, out); break;
            if (z) {
                switch (n) {
                    NEURUN_C(1) NEURUN_C(2) NEURUN_C(3) NEURUN_C(4) NEURUN_C(5) NEURUN_C(6)
                    NEURUN_C(7) NEURUN_C(8) NEURUN_C(9) NEURUN_C(10) NEURUN_C(11) NEURUN_C(12)
                }
            }
#undef NEURUN_C
#define NEURUN_C(N) case N: f16_tile_y<N>(wp, k, b, lim, out); break;
            else {
                switch (n) { NEURUN_C(1) NEURUN_C(2) NEURUN_C(3) NEURUN_C(4) NEURUN_C(5) NEURUN_C(6) }
            }
#undef NEURUN_C
            if (rows != F16_ROWS * v)
                for (int q = 0; q < n; ++q) std::memcpy(C + (j + q) * ldc + i, tmp[q], (size_t) rows * sizeof(float));
            p += v;
        }
        j += n;
    }
}

NEURUN_T_AVX2 NEURUN_X86_INLINE __m128 f16_reduce4(const __m256 (&s)[4]) {
    __m128 t[4];
    for (int r = 0; r < 4; ++r) t[r] = _mm_add_ps(_mm256_castps256_ps128(s[r]), _mm256_extractf128_ps(s[r], 1));
    return _mm_hadd_ps(_mm_hadd_ps(t[0], t[1]), _mm_hadd_ps(t[2], t[3]));
}

NEURUN_T_Z inline void f16_dot4_z(const uint16_t * const * a, const float * b, const float * tb, int64_t k, int64_t ahead, float * out) {
    __m512 s[4];
    for (int r = 0; r < 4; ++r) s[r] = _mm512_setzero_ps();
    int64_t e = 0;
    for (; e + 16 <= k; e += 16) {
        const __m512 y = _mm512_loadu_ps(b + e);
        if (e % 32 == 0)
            for (int r = 0; r < 4; ++r) _mm_prefetch((const char *) (a[r] + ahead + e), _MM_HINT_T0);
        for (int r = 0; r < 4; ++r) s[r] = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (a[r] + e))), y, s[r]);
    }
    if (e < k) {
        const __mmask16 mk = (__mmask16) ((1u << (k - e)) - 1);
        const __m512 y = _mm512_loadu_ps(tb);
        for (int r = 0; r < 4; ++r) s[r] = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mk, a[r] + e)), y, s[r]);
    }
    __m256 h[4];
    for (int r = 0; r < 4; ++r) h[r] = _mm256_add_ps(_mm512_castps512_ps256(s[r]), _mm512_extractf32x8_ps(s[r], 1));
    _mm_storeu_ps(out, f16_reduce4(h));
}
NEURUN_T_AVX2 inline void f16_dot4_y(const uint16_t * const * a, const float * b, const float * tb, int64_t k, int64_t ahead, float * out) {
    __m256 h[4];
    for (int r0 = 0; r0 < 4; r0 += 2) {
        __m256 s[2][2];
        for (int r = 0; r < 2; ++r) s[r][0] = s[r][1] = _mm256_setzero_ps();
        int64_t e = 0;
        for (; e + 16 <= k; e += 16) {
            const __m256 y0 = _mm256_loadu_ps(b + e), y1 = _mm256_loadu_ps(b + e + 8);
            for (int r = 0; r < 2; ++r) {
                const uint16_t * p = a[r0 + r] + e;
                if (e % 32 == 0) _mm_prefetch((const char *) (p + ahead), _MM_HINT_T0);
                s[r][0] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p)), y0, s[r][0]);
                s[r][1] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (p + 8))), y1, s[r][1]);
            }
        }
        if (e < k) {
            const __m256 y0 = _mm256_loadu_ps(tb), y1 = _mm256_loadu_ps(tb + 8);
            for (int r = 0; r < 2; ++r) {
                uint16_t p[16] = {0};
                std::memcpy(p, a[r0 + r] + e, (size_t) (k - e) * 2);
                s[r][0] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p)), y0, s[r][0]);
                s[r][1] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (p + 8))), y1, s[r][1]);
            }
        }
        for (int r = 0; r < 2; ++r) h[r0 + r] = _mm256_add_ps(s[r][0], s[r][1]);
    }
    _mm_storeu_ps(out, f16_reduce4(h));
}

inline void f16_rows_dot(Isa isa, const uint16_t * A, int64_t lda, int64_t k, const float * b, float * c, int64_t i0, int64_t i1) {
    float tb[16] = {0};
    const int64_t e = k / 16 * 16;
    if (e < k) std::memcpy(tb, b + e, (size_t) (k - e) * sizeof(float));
    for (int64_t i = i0; i < i1; i += 4) {
        const uint16_t * a[4];
        float t[4];
        for (int r = 0; r < 4; ++r) a[r] = A + std::min(i + r, i1 - 1) * lda;
        float * out = i + 4 <= i1 ? c + i : t;
        if (isa == AVX512VNNI) f16_dot4_z(a, b, tb, k, 8 * lda, out);
        else f16_dot4_y(a, b, tb, k, 8 * lda, out);
        if (out == t) std::memcpy(c + i, t, (size_t) (i1 - i) * sizeof(float));
    }
}

}

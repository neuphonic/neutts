#pragma once

#include <immintrin.h>
#if defined(_MSC_VER) && defined(__clang__)

#include <avx512fintrin.h>
#include <avx512vlintrin.h>
#include <avx512bwintrin.h>
#include <avx512vlbwintrin.h>
#include <avx512dqintrin.h>
#include <avx512vldqintrin.h>
#include <avx512vnniintrin.h>
#include <avx512vlvnniintrin.h>
#include <avxvnniintrin.h>
#endif

#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define NEURUN_X86_TARGET(t)
#define NEURUN_X86_INLINE __forceinline
#else
#include <cpuid.h>
#define NEURUN_X86_TARGET(t) __attribute__((target(t)))
#define NEURUN_X86_INLINE inline __attribute__((always_inline))
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NEURUN_UNROLL _Pragma("GCC unroll 16")
#else
#define NEURUN_UNROLL
#endif
#define NEURUN_T_AVX2 NEURUN_X86_TARGET("avx2,fma,f16c")
#define NEURUN_T_VNNI NEURUN_X86_TARGET("avx2,fma,f16c,avxvnni")
#define NEURUN_T_Z    NEURUN_X86_TARGET("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")

namespace neurun_x86 {

enum Isa { NONE = 0, AVX2 = 1, AVXVNNI = 2, AVX512VNNI = 3 };

inline void cpuid_(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
#if defined(_MSC_VER) && !defined(__clang__)
    int v[4];
    __cpuidex(v, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) r[i] = (uint32_t) v[i];
#else
    if (!__get_cpuid_count(leaf, sub, &r[0], &r[1], &r[2], &r[3])) r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

inline uint64_t xcr0_() {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    uint32_t a, d;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return ((uint64_t) d << 32) | a;
#endif
}

inline Isa detect() {
    uint32_t r1[4], r7[4], r71[4];
    cpuid_(1, 0, r1);
    const bool osxsave = r1[2] >> 27 & 1, avx = r1[2] >> 28 & 1, fma = r1[2] >> 12 & 1, f16c = r1[2] >> 29 & 1;
    if (!osxsave || !avx || !fma || !f16c) return NONE;
    const uint64_t x = xcr0_();
    if ((x & 0x6) != 0x6) return NONE;
    cpuid_(7, 0, r7);
    if (!(r7[1] >> 5 & 1)) return NONE;
    const bool z = (x & 0xe6) == 0xe6 && (r7[1] >> 16 & 1) && (r7[1] >> 17 & 1) && (r7[1] >> 30 & 1) && (r7[1] >> 31 & 1);
    if (z && (r7[2] >> 11 & 1)) return AVX512VNNI;
    if (r7[0] >= 1) {
        cpuid_(7, 1, r71);
        if (r71[0] >> 4 & 1) return AVXVNNI;
    }
    return AVX2;
}

struct Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Block) == 34, "Q8_0 blocks are 34 bytes");

constexpr int64_t PANEL_ROWS = 32;
constexpr int64_t PANEL_BLOCK = 1088;

struct Col {
    int32_t bias;
    float d;
};

inline int64_t panels(int64_t rows) { return (rows + PANEL_ROWS - 1) / PANEL_ROWS; }
inline int64_t packed_bytes(int64_t rows, int64_t k) { return panels(rows) * k * PANEL_BLOCK; }

inline void pack_panel(const Block * A, int64_t lda, int64_t rows, int64_t k, int64_t p, bool plus128, uint8_t * dst) {
    const uint8_t flip = plus128 ? 0x80 : 0;
    for (int64_t l = 0; l < k; ++l, dst += PANEL_BLOCK) {
        std::memset(dst, flip, 1024);
        std::memset(dst + 1024, 0, 64);
        for (int64_t r = 0; r < PANEL_ROWS && p * PANEL_ROWS + r < rows; ++r) {
            const Block & b = A[(p * PANEL_ROWS + r) * lda + l];
            for (int g = 0; g < 8; ++g) {
                uint32_t v;
                std::memcpy(&v, b.qs + 4 * g, 4);
                v ^= 0x01010101u * flip;
                std::memcpy(dst + 128 * g + 4 * r, &v, 4);
            }
            std::memcpy(dst + 1024 + 2 * r, &b.d, 2);
        }
    }
}

NEURUN_T_AVX2 inline void prep_cols(const Block * B, int64_t ldb, int64_t n, int64_t k, bool plus128, Col * c) {
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t l = 0; l < k; ++l, ++c) {
            const Block & b = B[j * ldb + l];
            c->d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b.d)));
            c->bias = 0;
            if (plus128) {
                const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, _mm256_loadu_si256((const __m256i *) b.qs)), one16);
                __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e));
                t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1));
                c->bias = -128 * _mm_cvtsi128_si32(t);
            }
        }
    }
}

template <int N>
NEURUN_T_Z inline void tile_z(const uint8_t * w, int64_t k, const Block * const * b, const Col * const * c, float * const * out) {
    __m512 f0[N], f1[N];
    NEURUN_UNROLL
    for (int j = 0; j < N; ++j) f0[j] = f1[j] = _mm512_setzero_ps();
    for (int64_t l = 0; l < k; ++l, w += PANEL_BLOCK) {
        __m512i s0[N], s1[N];
        NEURUN_UNROLL
        for (int j = 0; j < N; ++j) s0[j] = s1[j] = _mm512_set1_epi32(c[j][l].bias);
#define NEURUN_G(g)                                                                                                  \
        {                                                                                                            \
            const __m512i w0 = _mm512_load_si512(w + 128 * (g)), w1 = _mm512_load_si512(w + 128 * (g) + 64);          \
            NEURUN_UNROLL                                                                                           \
            for (int j = 0; j < N; ++j) {                                                                            \
                int32_t v;                                                                                           \
                std::memcpy(&v, b[j][l].qs + 4 * (g), 4);                                                            \
                const __m512i x = _mm512_set1_epi32(v);                                                              \
                s0[j] = _mm512_dpbusd_epi32(s0[j], w0, x);                                                           \
                s1[j] = _mm512_dpbusd_epi32(s1[j], w1, x);                                                           \
            }                                                                                                        \
        }
        NEURUN_G(0) NEURUN_G(1) NEURUN_G(2) NEURUN_G(3) NEURUN_G(4) NEURUN_G(5) NEURUN_G(6) NEURUN_G(7)
#undef NEURUN_G
        const __m512 d0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *) (w + 1024)));
        const __m512 d1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *) (w + 1056)));
        NEURUN_UNROLL
        for (int j = 0; j < N; ++j) {
            const __m512 d = _mm512_set1_ps(c[j][l].d);
            f0[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s0[j]), _mm512_mul_ps(d0, d), f0[j]);
            f1[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1[j]), _mm512_mul_ps(d1, d), f1[j]);
        }
    }
    NEURUN_UNROLL
    for (int j = 0; j < N; ++j) {
        _mm512_storeu_ps(out[j], f0[j]);
        _mm512_storeu_ps(out[j] + 16, f1[j]);
    }
}

#define NEURUN_TILE_Y(NAME, TARGET, STEP)                                                                            \
template <int N>                                                                                                     \
TARGET inline void NAME(const uint8_t * w, int64_t k, const Block * const * b, const Col * const * c, float * const * out) { \
    alignas(32) float f[N][32];                                                                                      \
    std::memset(f, 0, sizeof f);                                                                                     \
    const __m256i one16 = _mm256_set1_epi16(1);                                                                      \
    (void) one16;                                                                                                    \
    for (int64_t l = 0; l < k; ++l, w += PANEL_BLOCK) {                                                              \
        for (int h = 0; h < 2; ++h) {                                                                                \
            __m256i s0[N], s1[N];                                                                                    \
            for (int j = 0; j < N; ++j) s0[j] = s1[j] = _mm256_set1_epi32(c[j][l].bias);                             \
            for (int g = 0; g < 8; ++g) {                                                                            \
                const __m256i w0 = _mm256_load_si256((const __m256i *) (w + 128 * g + 64 * h));                      \
                const __m256i w1 = _mm256_load_si256((const __m256i *) (w + 128 * g + 64 * h + 32));                 \
                for (int j = 0; j < N; ++j) {                                                                        \
                    int32_t v;                                                                                       \
                    std::memcpy(&v, b[j][l].qs + 4 * g, 4);                                                          \
                    const __m256i x = _mm256_set1_epi32(v);                                                          \
                    STEP                                                                                             \
                }                                                                                                    \
            }                                                                                                        \
            const __m256 d0 = _mm256_cvtph_ps(_mm_load_si128((const __m128i *) (w + 1024 + 32 * h)));                \
            const __m256 d1 = _mm256_cvtph_ps(_mm_load_si128((const __m128i *) (w + 1040 + 32 * h)));                \
            for (int j = 0; j < N; ++j) {                                                                            \
                const __m256 d = _mm256_set1_ps(c[j][l].d);                                                          \
                float * a = f[j] + 16 * h;                                                                           \
                _mm256_store_ps(a, _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0[j]), _mm256_mul_ps(d0, d), _mm256_load_ps(a))); \
                _mm256_store_ps(a + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1[j]), _mm256_mul_ps(d1, d), _mm256_load_ps(a + 8))); \
            }                                                                                                        \
        }                                                                                                            \
    }                                                                                                                \
    for (int j = 0; j < N; ++j) std::memcpy(out[j], f[j], sizeof f[j]);                                              \
}

NEURUN_TILE_Y(tile_v, NEURUN_T_VNNI,
              s0[j] = _mm256_dpbusd_avx_epi32(s0[j], w0, x);
              s1[j] = _mm256_dpbusd_avx_epi32(s1[j], w1, x);)

NEURUN_TILE_Y(tile_y, NEURUN_T_AVX2,
              const __m256i ax = _mm256_abs_epi8(x);
              s0[j] = _mm256_add_epi32(s0[j], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(w0, x)), one16));
              s1[j] = _mm256_add_epi32(s1[j], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(w1, x)), one16));)
#undef NEURUN_TILE_Y

#define NEURUN_PANELS(NAME, TARGET, TILE, NMAX, CASES)                                                               \
TARGET inline void NAME(const uint8_t * w, int64_t rows, int64_t k, const Block * B, int64_t ldb, const Col * cols,  \
                        int64_t n, float * C, int64_t ldc, int64_t p0, int64_t p1) {                                 \
    for (int64_t p = p0; p < p1; ++p) {                                                                              \
        const uint8_t * wp = w + p * k * PANEL_BLOCK;                                                                \
        const int64_t i = p * PANEL_ROWS, m = rows - i < PANEL_ROWS ? rows - i : PANEL_ROWS;                         \
        for (int64_t j = 0; j < n;) {                                                                                \
            const int nj = (int) (n - j < NMAX ? n - j : NMAX);                                                      \
            const Block * b[NMAX];                                                                                   \
            const Col * c[NMAX];                                                                                     \
            float * out[NMAX];                                                                                       \
            float tmp[NMAX][PANEL_ROWS];                                                                             \
            for (int q = 0; q < nj; ++q) {                                                                           \
                b[q] = B + (j + q) * ldb;                                                                            \
                c[q] = cols + (j + q) * k;                                                                           \
                out[q] = m == PANEL_ROWS ? C + (j + q) * ldc + i : tmp[q];                                           \
            }                                                                                                        \
            switch (nj) { CASES }                                                                                    \
            if (m != PANEL_ROWS)                                                                                     \
                for (int q = 0; q < nj; ++q) std::memcpy(C + (j + q) * ldc + i, tmp[q], (size_t) m * sizeof(float)); \
            j += nj;                                                                                                 \
        }                                                                                                            \
    }                                                                                                                \
}
#define NEURUN_C(T, N) case N: T<N>(wp, k, b, c, out); break;
NEURUN_PANELS(panels_z, NEURUN_T_Z, tile_z, 6,
              NEURUN_C(tile_z, 1) NEURUN_C(tile_z, 2) NEURUN_C(tile_z, 3) NEURUN_C(tile_z, 4) NEURUN_C(tile_z, 5) NEURUN_C(tile_z, 6))
NEURUN_PANELS(panels_v, NEURUN_T_VNNI, tile_v, 4,
              NEURUN_C(tile_v, 1) NEURUN_C(tile_v, 2) NEURUN_C(tile_v, 3) NEURUN_C(tile_v, 4))
NEURUN_PANELS(panels_y, NEURUN_T_AVX2, tile_y, 4,
              NEURUN_C(tile_y, 1) NEURUN_C(tile_y, 2) NEURUN_C(tile_y, 3) NEURUN_C(tile_y, 4))
#undef NEURUN_C
#undef NEURUN_PANELS

inline void run_panels(Isa isa, const uint8_t * w, int64_t rows, int64_t k, const Block * B, int64_t ldb, const Col * cols,
                       int64_t n, float * C, int64_t ldc, int64_t p0, int64_t p1) {
    if (isa == AVX512VNNI) panels_z(w, rows, k, B, ldb, cols, n, C, ldc, p0, p1);
    else if (isa == AVXVNNI) panels_v(w, rows, k, B, ldb, cols, n, C, ldc, p0, p1);
    else panels_y(w, rows, k, B, ldb, cols, n, C, ldc, p0, p1);
}

}

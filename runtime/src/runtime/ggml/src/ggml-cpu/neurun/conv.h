#pragma once

#if NEURUN_FA_TILES

#include <arm_neon.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace {

bool neurun_conv_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

struct neurun_conv_rng {
    uint64_t state = 0x9e3779b97f4a7c15ull;

    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t) (state >> 16);
    }

    float value() {
        const uint32_t r = next();
        if (r % 13 == 0) {
            return 0.0f;
        }
        return ldexpf((float) (int32_t) (r >> 16) - 32768.0f, (int) (next() % 28) - 29);
    }
};

enum { neurun_conv_unfused, neurun_conv_fused, neurun_conv_masked };

inline int neurun_conv_mode(uint64_t mask, int64_t terms) {
    const uint64_t all = terms >= 64 ? ~0ull : (1ull << terms) - 1;
    if (((mask | 1) & all) == all) {
        return neurun_conv_fused;
    }
    return (mask & all & ~1ull) == 0 ? neurun_conv_unfused : neurun_conv_masked;
}

template <int MODE>
inline float32x4_t neurun_conv_term(float32x4_t acc, float32x4_t x, float w, uint64_t mask, int64_t t) {
    if (MODE == neurun_conv_fused || (MODE == neurun_conv_masked && ((mask >> t) & 1))) {
        return vfmaq_n_f32(acc, x, w);
    }
    return vaddq_f32(acc, vmulq_n_f32(x, w));
}

constexpr float neurun_probe_a       = 1.0f + 0x1p-6f;
constexpr float neurun_probe_b       = 1.0f + 0x1p-18f;
constexpr float neurun_probe_fused   = 0x1p-6f + 0x1p-18f + 0x1p-24f;
constexpr float neurun_probe_unfused = 0x1p-6f + 0x1p-18f;

bool neurun_probe_read(float v, int64_t t, uint64_t & mask) {
    if (v == neurun_probe_fused) {
        mask |= 1ull << t;
        return true;
    }
    return v == neurun_probe_unfused;
}

inline uint64_t neurun_probe_finish(uint64_t mask) {
    return (mask & ~1ull) | ((mask >> 1) & 1);
}

using neurun_conv_key = std::array<int64_t, 12>;

int64_t neurun_conv_verdict(const neurun_conv_key & key, int64_t (*first_use)(const neurun_conv_key &)) {
    static std::mutex                                       m;
    static std::vector<std::pair<neurun_conv_key, int64_t>> seen;
    std::lock_guard<std::mutex>                             lock(m);
    for (const auto & e : seen) {
        if (e.first == key) {
            return e.second;
        }
    }
    const int64_t v = first_use(key);
    seen.emplace_back(key, v);
    return v;
}

}

#endif

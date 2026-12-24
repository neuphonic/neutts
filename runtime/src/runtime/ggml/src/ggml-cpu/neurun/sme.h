#pragma once

#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>
#include <time.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int64_t NEURUN_SME_CT = 16;

struct neurun_sme_buf {
    char * p   = nullptr;
    size_t cap = 0;

    ~neurun_sme_buf() { free(p); }

    char * get(size_t n) {
        if (n > cap) {
            free(p);
            p        = nullptr;
            cap      = 0;
            void * q = nullptr;
            GGML_ASSERT(posix_memalign(&q, 64, n) == 0);
            p   = (char *) q;
            cap = n;
        }
        return p;
    }
};

inline void neurun_tr4_u32(const uint8x16_t (&x)[4], uint8x16_t (&y)[4]) {
    const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u8(x[0]), vreinterpretq_u32_u8(x[1])));
    const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u8(x[0]), vreinterpretq_u32_u8(x[1])));
    const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u8(x[2]), vreinterpretq_u32_u8(x[3])));
    const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u8(x[2]), vreinterpretq_u32_u8(x[3])));
    y[0]                = vreinterpretq_u8_u64(vtrn1q_u64(t0, t2));
    y[1]                = vreinterpretq_u8_u64(vtrn1q_u64(t1, t3));
    y[2]                = vreinterpretq_u8_u64(vtrn2q_u64(t0, t2));
    y[3]                = vreinterpretq_u8_u64(vtrn2q_u64(t1, t3));
}

bool neurun_sme_chunk(int64_t nct, int64_t c, int64_t * t0, int64_t * t1) {
    int64_t start = 0;
    for (int64_t i = 0; start < nct; ++i) {
        const int64_t rem  = nct - start;
        const int64_t size = std::min(rem, rem > 2 * NEURUN_SME_CT ? NEURUN_SME_CT : std::max<int64_t>(2, (rem + 1) / 2));
        if (i == c) {
            *t0 = start;
            *t1 = start + size;
            return true;
        }
        start += size;
    }
    return false;
}

}

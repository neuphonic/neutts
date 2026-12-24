#if NEURUN_Q8_0_X86

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "q8_0_x86.h"

static_assert(sizeof(neurun_x86::Block) == sizeof(block_q8_0) && QK8_0 == 32, "q8_0_x86.h's block is ggml's");

extern "C" const struct ggml_tensor * neurun_current_node(void);

struct neurun_q8_x86_copy {
    char            magic[8];
    int64_t         rows;
    int64_t         blocks;
    const uint8_t * data;
};

extern "C" int     neurun_q8_0_x86_isa(void);
extern "C" int64_t neurun_q8_0_x86_bytes(int64_t rows, int64_t blocks);
extern "C" void    neurun_q8_0_x86_pack(const void * weights, int64_t rows, int64_t blocks, uint8_t * dst);

namespace {

neurun_x86::Isa neurun_x86_isa() {
    static const neurun_x86::Isa isa = [] {
        const neurun_x86::Isa best = neurun_x86::detect();
        const char *          env  = ((const char *) 0);
        const int             most = env != nullptr && env[0] >= '0' && env[0] <= '3' ? env[0] - '0' : 3;
        if (most >= best) {
            return best;
        }
        if (most == neurun_x86::AVXVNNI) {
            uint32_t r[4];
            neurun_x86::cpuid_(7, 1, r);
            return (r[0] >> 4 & 1) != 0 ? neurun_x86::AVXVNNI : neurun_x86::AVX2;
        }
        return static_cast<neurun_x86::Isa>(most);
    }();
    return isa;
}

const uint8_t * neurun_x86_copy_of(const ggml_tensor * node, const void * A, int64_t m, int64_t k, int64_t lda) {
    const ggml_tensor * wt = node != nullptr && node->op == GGML_OP_MUL_MAT ? node->src[0] : nullptr;
    const auto *        L  = wt != nullptr ? static_cast<const neurun_q8_x86_copy *>(wt->extra) : nullptr;
    if (L == nullptr || std::memcmp(L->magic, "NRQ8X861", 8) != 0 || wt->data != A || wt->type != GGML_TYPE_Q8_0 ||
        L->rows != m || L->blocks != k || lda != k) {
        return nullptr;
    }
    return L->data;
}

bool neurun_q8_0_x86_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                         int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype,
                         int Ctype) {
    if (Atype != GGML_TYPE_Q8_0 || Btype != GGML_TYPE_Q8_0 || Ctype != GGML_TYPE_F32 || m < 2 || n < 1 || k < 1) {
        return false;
    }
    const ggml_tensor * node = neurun_current_node();
    const uint8_t *     w    = neurun_x86_copy_of(node, A, m, k, lda);
    if (w == nullptr) {
        return false;
    }
    const neurun_x86::Isa isa    = neurun_x86_isa();
    const bool            vnni   = isa != neurun_x86::AVX2;
    const int             ith    = params->ith;
    const int             nth    = params->nth;
    const auto *          b      = static_cast<const neurun_x86::Block *>(B);
    float *               c      = static_cast<float *>(C);
    const int64_t         blocks = n * k;
    const bool            share  = nth > 1 && blocks > 256;
    const bool            one    = node->ne[2] * node->ne[3] == 1;

    static thread_local std::vector<neurun_x86::Col> buf;
    neurun_x86::Col *                                cols = nullptr;
    if (!share || ith == 0) {
        if (static_cast<int64_t>(buf.size()) < blocks) {
            buf.resize(static_cast<size_t>(blocks));
        }
        cols = buf.data();
    }
    if (nth > 1 && (share || !one)) {
        if (ith == 0) {
            if (share) {
                std::memcpy(static_cast<void *>(c), &cols, sizeof cols);
            }
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
    }
    if (share) {
        std::memcpy(&cols, static_cast<const void *>(c), sizeof cols);
        const int64_t j0 = n * ith / nth, j1 = n * (ith + 1) / nth;
        neurun_x86::prep_cols(b + j0 * ldb, ldb, j1 - j0, k, vnni, cols + j0 * k);
        ggml_barrier(params->threadpool);
    } else {
        neurun_x86::prep_cols(b, ldb, n, k, vnni, cols);
    }

    const int64_t np   = neurun_x86::panels(m);
    const int64_t step = n >= 8 ? 1 : std::max<int64_t>(1, np / (4 * nth));
    const int64_t jobs = (np + step - 1) / step;
    if (nth == 1) {
        neurun_x86::run_panels(isa, w, m, k, b, ldb, cols, n, c, ldc, 0, np);
    } else {
        for (int64_t job = ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
            neurun_x86::run_panels(isa, w, m, k, b, ldb, cols, n, c, ldc, job * step, std::min(np, (job + 1) * step));
        }
        if (!one) {
            ggml_barrier(params->threadpool);
        }
    }
    return true;
}

}

extern "C" int neurun_q8_0_x86_isa(void) {
    return neurun_x86_isa();
}

extern "C" int64_t neurun_q8_0_x86_bytes(int64_t rows, int64_t blocks) {
    return neurun_x86::packed_bytes(rows, blocks);
}

extern "C" void neurun_q8_0_x86_pack(const void * weights, int64_t rows, int64_t blocks, uint8_t * dst) {
    const bool vnni = neurun_x86_isa() != neurun_x86::AVX2;
    for (int64_t p = 0; p < neurun_x86::panels(rows); ++p) {
        neurun_x86::pack_panel(static_cast<const neurun_x86::Block *>(weights), blocks, rows, blocks, p, vnni,
                               dst + p * blocks * neurun_x86::PANEL_BLOCK);
    }
}

#endif

#if NEURUN_Q8_0_X86

#include "f16_x86.h"

namespace {

bool neurun_f16_x86_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0') && neurun_x86_isa() != neurun_x86::NONE;
    }();
    return enabled;
}

bool neurun_f16_x86_try(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A,
                        int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype, int Ctype) {
    if (Atype != GGML_TYPE_F16 || Btype != GGML_TYPE_F32 || Ctype != GGML_TYPE_F32 || k < 1 || k > 4096 ||
        !neurun_f16_x86_enabled()) {
        return false;
    }
    const neurun_x86::Isa isa  = neurun_x86_isa();
    const ggml_tensor *   node = neurun_current_node();
    const auto *          a    = static_cast<const uint16_t *>(A);
    const auto *          b    = static_cast<const float *>(B);
    auto *                c    = static_cast<float *>(C);
    const int             ith  = params->ith;
    const int             nth  = params->nth;
    const int64_t         H    = node != nullptr && node->op == GGML_OP_MUL_MAT ? node->ne[2] : 1;
    int64_t               i0 = 0, i1 = m, j0 = 0, j1 = n;
    if (nth > 1 && H % nth == 0 && node->ne[3] == 1) {
        if ((static_cast<const char *>(C) - static_cast<const char *>(node->data)) / static_cast<int64_t>(node->nb[2]) % nth != ith) {
            return true;
        }
    } else if (nth > 1 && n >= 4 * nth) {
        j0 = n * ith / nth;
        j1 = n * (ith + 1) / nth;
    } else if (nth > 1) {
        const int64_t u = (m + 15) / 16;
        i0              = std::min(m, u * ith / nth * 16);
        i1              = std::min(m, u * (ith + 1) / nth * 16);
    }
    if (i0 >= i1 || j0 >= j1) {
        return true;
    }
    if (n < 4) {
        for (int64_t j = j0; j < j1; ++j) {
            neurun_x86::f16_rows_dot(isa, a, lda, k, b + j * ldb, c + j * ldc, i0, i1);
        }
        return true;
    }
    static thread_local std::vector<float> pack;
    const int64_t                          rows = i1 - i0, np = (rows + neurun_x86::F16_ROWS - 1) / neurun_x86::F16_ROWS;
    const size_t                           need = static_cast<size_t>(np * neurun_x86::F16_ROWS * k);
    if (pack.size() < need) {
        pack.resize(need);
    }
    for (int64_t p = 0; p < np; ++p) {
        neurun_x86::f16_pack(a + i0 * lda, lda, rows, p * neurun_x86::F16_ROWS, k, pack.data() + p * neurun_x86::F16_ROWS * k);
    }
    neurun_x86::f16_columns(isa, pack.data(), rows, k, b, ldb, c + i0, ldc, j0, j1);
    return true;
}

}

#endif

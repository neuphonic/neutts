#pragma once

#include "ggml.h"

#include <vector>

namespace minitts::ops {

struct Rope {
    std::vector<float> inv;
    std::vector<float> cs;
    int n_pos = 0;
    void set(std::vector<float> inv, int n_pos);
};

ggml_tensor * rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos, const Rope & r);

ggml_tensor * gelu_tanh(ggml_context * ctx, ggml_tensor * x, bool fast = false);

ggml_tensor * snake(ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha, ggml_tensor * inv, bool fast = false);

ggml_tensor * overlap_add(ggml_context * ctx, ggml_tensor * Z, ggml_tensor * tail, ggml_tensor * b);

struct KvStore {
    int ns = 0;
    int col0[4] = {}, n[4] = {}, n_past[4] = {};
    bool v_rows = false;
};
ggml_tensor * kv_store(ggml_context * ctx, ggml_tensor * k, ggml_tensor * v, ggml_tensor * const * kc,
                       ggml_tensor * const * vc, const KvStore & st);

}

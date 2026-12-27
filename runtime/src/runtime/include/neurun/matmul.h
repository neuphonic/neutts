#pragma once

#include "ggml.h"

#include <memory>

namespace neurun {

enum class Sum {

    vec_dot,

    chain,
};

ggml_tensor * mul_mat_f32(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * b = nullptr,
                          ggml_tensor * acc = nullptr, Sum sum = Sum::vec_dot, ggml_tensor * res = nullptr);

ggml_tensor * conv_f32_chain(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int dil, ggml_tensor * b = nullptr,
                             ggml_tensor * hist = nullptr);

ggml_tensor * tconv_f32_chain(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int r, ggml_tensor * b,
                              ggml_tensor * tail, ggml_tensor * tail_out);

std::shared_ptr<void> chain_prepack(ggml_tensor * w, int r = 0);

ggml_tensor * mul_mat_accelerate(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x);

bool accelerate_on();

}

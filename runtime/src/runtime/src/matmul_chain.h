#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>

#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && __clang_major__ >= 17 && defined(__has_include)
#if __has_include(<arm_sme.h>)
#define NEURUN_CHAIN_SME 1
#endif
#endif
#ifndef NEURUN_CHAIN_SME
#define NEURUN_CHAIN_SME 0
#endif

namespace neurun::chain {

struct Seg {
    const float * XT;
    const float * WT;
    int64_t K;
};

ggml_tensor * node(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int dil, ggml_tensor * b, ggml_tensor * acc,
                   ggml_tensor * hist, ggml_tensor * res);

ggml_tensor * tnode(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int r, ggml_tensor * b, ggml_tensor * tail,
                    ggml_tensor * tail_out);

std::shared_ptr<void> prepack(ggml_tensor * w, int r);

#if NEURUN_CHAIN_SME

bool sme_present();

void sme_panel(const Seg * segs, int nseg, int64_t ldx, float * out, int64_t ncols, int64_t rows, bool load);

bool sme2_loads();
#endif

}

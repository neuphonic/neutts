#pragma once

#include "ggml.h"

#include <stdbool.h>

#define NEURUN_CHAIN_ADD     0
#define NEURUN_CHAIN_RADD    1
#define NEURUN_CHAIN_MUL     2
#define NEURUN_CHAIN_RMUL    3
#define NEURUN_CHAIN_SCALE   4
#define NEURUN_CHAIN_SIGMOID 5
#define NEURUN_CHAIN_SILU    1
#define NEURUN_CHAIN_RELU    2
#define NEURUN_CHAIN_MAX     8

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

struct neurun_chain_step {
    int                        kind;
    const struct ggml_tensor * operand;
    float                      s;
};

bool neurun_fuse_chain_enabled(void);
void neurun_compute_forward_chain(const struct ggml_compute_params * params, const struct ggml_tensor * src,
                                  struct ggml_tensor * dst, const struct neurun_chain_step * steps, int n_steps,
                                  int last_unary);

#ifdef __cplusplus
}
#endif

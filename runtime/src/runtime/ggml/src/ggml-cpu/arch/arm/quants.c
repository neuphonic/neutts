#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
#define NEURUN_Q8_K_NEON 1
#else
#define NEURUN_Q8_K_NEON 0
#endif

#if NEURUN_Q8_K_NEON
#define quantize_row_q8_K quantize_row_q8_K_upstream
#endif

#include "quants.upstream.c"

#if NEURUN_Q8_K_NEON
#undef quantize_row_q8_K
#endif

#include "../../neurun/q8_k.c"

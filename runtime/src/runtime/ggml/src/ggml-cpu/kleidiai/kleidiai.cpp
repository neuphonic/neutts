#include "ggml-feats.h"

static inline ggml_feats_arch64_runtime_t neurun_feats_without_sme() {
    ggml_feats_arch64_runtime_t f = ggml_feats_get_arch64_runtime();
    f.has_sme  = false;
    f.has_sme2 = false;
    return f;
}

#define ggml_feats_get_arch64_runtime neurun_feats_without_sme
#define ggml_backend_cpu_kleidiai_buffer_type ggml_backend_cpu_kleidiai_buffer_type_upstream
#include "kleidiai.upstream.cpp"
#undef ggml_backend_cpu_kleidiai_buffer_type
#undef ggml_feats_get_arch64_runtime

extern "C" ggml_backend_buffer_type_t ggml_backend_cpu_kleidiai_buffer_type(void) {
    static const bool has_i8mm = ggml_feats_get_arch64_runtime().has_i8mm;
    return has_i8mm ? ggml_backend_cpu_kleidiai_buffer_type_upstream() : nullptr;
}

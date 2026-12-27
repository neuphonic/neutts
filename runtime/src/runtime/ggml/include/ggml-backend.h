#pragma once

#include "ggml-backend.upstream.h"

#ifdef __cplusplus
extern "C" {
#endif

    typedef bool (*ggml_backend_reg_filter_t)(const char * name);
    GGML_API void ggml_backend_set_reg_filter(ggml_backend_reg_filter_t filter);

    GGML_API void ggml_backend_defer_metal(void);

    GGML_API void ggml_backend_register_deferred(void);

#ifdef __cplusplus
}
#endif

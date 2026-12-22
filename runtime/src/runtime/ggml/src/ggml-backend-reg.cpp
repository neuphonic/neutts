#include "ggml-backend-impl.h"
#include "ggml-backend.h"

#ifdef GGML_USE_CPU
#include "ggml-cpu.h"
#endif
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif
#ifdef GGML_USE_SYCL
#include "ggml-sycl.h"
#endif
#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef GGML_USE_WEBGPU
#include "ggml-webgpu.h"
#endif
#ifdef GGML_USE_ZDNN
#include "ggml-zdnn.h"
#endif
#ifdef GGML_USE_OPENCL
#include "ggml-opencl.h"
#endif
#ifdef GGML_USE_HEXAGON
#include "ggml-hexagon.h"
#endif
#ifdef GGML_USE_BLAS
#include "ggml-blas.h"
#endif
#ifdef GGML_USE_RPC
#include "ggml-rpc.h"
#endif
#ifdef GGML_USE_VIRTGPU_FRONTEND
#include "ggml-virtgpu.h"
#endif
#ifdef GGML_USE_CANN
#include "ggml-cann.h"
#endif
#ifdef GGML_USE_ZENDNN
#include "ggml-zendnn.h"
#endif
#ifdef GGML_USE_OPENVINO
#include "ggml-openvino.h"
#endif
#ifdef GGML_USE_ET
#include "ggml-et.h"
#endif

#include <atomic>
#include <mutex>

static std::atomic<ggml_backend_reg_filter_t> g_reg_filter{nullptr};
static std::atomic<bool>                      g_defer_metal{false};

static bool reg_allowed(const char * name) {
    const ggml_backend_reg_filter_t filter = g_reg_filter.load();
    return filter == nullptr || filter(name);
}

void ggml_backend_set_reg_filter(ggml_backend_reg_filter_t filter) {
    g_reg_filter.store(filter);
}

void ggml_backend_defer_metal(void) {
    g_defer_metal.store(true);
}

void ggml_backend_register_deferred(void) {
#ifdef GGML_USE_METAL
    static std::once_flag once;
    std::call_once(once, [] {
        if (g_defer_metal.load() && reg_allowed("metal")) {
            ggml_backend_register(ggml_backend_metal_reg());
        }
    });
#endif
}

static ggml_backend_reg_t at_startup(const char * name, ggml_backend_reg_t (*reg)(void), bool deferred = false) {
    return !deferred && reg_allowed(name) ? reg() : nullptr;
}

#define ggml_backend_cpu_reg()      at_startup("cpu", ggml_backend_cpu_reg)
#define ggml_backend_cuda_reg()     at_startup("cuda", ggml_backend_cuda_reg)
#define ggml_backend_metal_reg()    at_startup("metal", ggml_backend_metal_reg, g_defer_metal.load())
#define ggml_backend_sycl_reg()     at_startup("sycl", ggml_backend_sycl_reg)
#define ggml_backend_vk_reg()       at_startup("vulkan", ggml_backend_vk_reg)
#define ggml_backend_webgpu_reg()   at_startup("webgpu", ggml_backend_webgpu_reg)
#define ggml_backend_zdnn_reg()     at_startup("zdnn", ggml_backend_zdnn_reg)
#define ggml_backend_virtgpu_reg()  at_startup("virtgpu", ggml_backend_virtgpu_reg)
#define ggml_backend_opencl_reg()   at_startup("opencl", ggml_backend_opencl_reg)
#define ggml_backend_zendnn_reg()   at_startup("zendnn", ggml_backend_zendnn_reg)
#define ggml_backend_hexagon_reg()  at_startup("hexagon", ggml_backend_hexagon_reg)
#define ggml_backend_cann_reg()     at_startup("cann", ggml_backend_cann_reg)
#define ggml_backend_blas_reg()     at_startup("blas", ggml_backend_blas_reg)
#define ggml_backend_rpc_reg()      at_startup("rpc", ggml_backend_rpc_reg)
#define ggml_backend_openvino_reg() at_startup("openvino", ggml_backend_openvino_reg)
#define ggml_backend_et_reg()       at_startup("et", ggml_backend_et_reg)

#include "ggml-backend-reg.upstream.cpp"

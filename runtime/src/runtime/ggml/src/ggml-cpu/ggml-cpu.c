#if defined(_WIN32)
#include <windows.h>
#define yield_core() SwitchToThread()
#else
#include <sched.h>
#define yield_core() sched_yield()
#endif

static inline void upstream_thread_cpu_relax(void);

static inline void relax_or_yield(void) {
    static _Thread_local unsigned spins;
    if (++spins < 4096) {
        upstream_thread_cpu_relax();
    } else {
        spins = 0;
        yield_core();
    }
}

#define ggml_thread_cpu_relax(arg) thread_cpu_relax_##arg
#define thread_cpu_relax_void      upstream_thread_cpu_relax(void)
#define thread_cpu_relax_          relax_or_yield()

struct ggml_cgraph;
struct ggml_compute_params;
struct ggml_cplan;

static int neurun_cpu_try_fuse_ops(const struct ggml_cgraph * cgraph, const int node_n,
                                   const struct ggml_compute_params * params, const struct ggml_cplan * cplan);

#define ggml_cpu_try_fuse_ops(a, b, c, d) NEURUN_TRY_FUSE_##a, b, c, d)
#define NEURUN_TRY_FUSE_const             upstream_cpu_try_fuse_ops(const
#define NEURUN_TRY_FUSE_cgraph            neurun_cpu_try_fuse_ops(cgraph

#include "ggml-cpu.upstream.c"

static bool neurun_env_on(atomic_int * state, const char * name) {
    int s = atomic_load_explicit(state, memory_order_relaxed);
    if (s == 0) {
        const char * env = NULL;
        (void) name;
        s = (env != NULL && strcmp(env, "0") == 0) ? 2 : 1;
        atomic_store_explicit(state, s, memory_order_relaxed);
    }
    return s == 1;
}

#include "neurun/fuse.c"
#include "neurun/profile.c"

static _Thread_local const struct ggml_tensor * neurun_node_now;

const struct ggml_tensor * neurun_current_node(void);

const struct ggml_tensor * neurun_current_node(void) {
    return neurun_node_now;
}

static int neurun_cpu_try_fuse_ops(const struct ggml_cgraph * cgraph, const int node_n,
                                   const struct ggml_compute_params * params, const struct ggml_cplan * cplan) {
    neurun_node_now = cgraph->nodes[node_n];
    if (params->ith == 0 && neurun_profile_enabled()) {
        neurun_prof_node(cgraph, node_n);
    }
    if (!ggml_cpu_disable_fusion && !cplan->use_ref) {
        const int n_fused = neurun_fuse_ops(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    return upstream_cpu_try_fuse_ops(cgraph, node_n, params, cplan);
}

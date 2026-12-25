#include "neurun/backend.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <cstring>
#endif

#if defined(__linux__) && !defined(__ANDROID__)
#include <sched.h>
#endif

namespace neurun {

namespace {
#if defined(__APPLE__)
void set_qos(ggml_tensor *, int ith, int, void *) {
    if (ith > 0) pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}
#endif

struct CpuBackend {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_set_n_threads_t set_n_threads = nullptr;
    ggml_threadpool_t (*threadpool_new)(ggml_threadpool_params *) = nullptr;
    void (*threadpool_free)(ggml_threadpool_t) = nullptr;
    void (*set_threadpool)(ggml_backend_t, ggml_threadpool_t) = nullptr;
};

const CpuBackend & cpu_backend() {
    static const CpuBackend b = [] {
        CpuBackend c;
        c.dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!c.dev) throw std::runtime_error("ggml: no CPU backend");
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(c.dev);
        auto proc = [&](const char * name) {
            void * f = reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
            if (!f) throw std::runtime_error(std::string("ggml: the CPU backend has no ") + name);
            return f;
        };
        c.set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(proc("ggml_backend_set_n_threads"));
        c.threadpool_new = reinterpret_cast<ggml_threadpool_t (*)(ggml_threadpool_params *)>(proc("ggml_threadpool_new"));
        c.threadpool_free = reinterpret_cast<void (*)(ggml_threadpool_t)>(proc("ggml_threadpool_free"));
        c.set_threadpool = reinterpret_cast<void (*)(ggml_backend_t, ggml_threadpool_t)>(proc("ggml_backend_cpu_set_threadpool"));
        return c;
    }();
    return b;
}

struct Cores {
    int fast = 0, efficiency = 0;
};

const Cores & cores() {
    static const Cores c = [] {
        Cores r;
#if defined(__APPLE__)
        int levels = 0;
        size_t size = sizeof levels;
        if (sysctlbyname("hw.nperflevels", &levels, &size, nullptr, 0) != 0) levels = 0;
        for (int i = 0; i < levels; ++i) {
            char key[64], name[64] = {0};
            size_t len = sizeof name - 1;
            std::snprintf(key, sizeof key, "hw.perflevel%d.name", i);
            const bool eff = sysctlbyname(key, name, &len, nullptr, 0) == 0 && !std::strcmp(name, "Efficiency");
            int n = 0;
            size = sizeof n;
            std::snprintf(key, sizeof key, "hw.perflevel%d.physicalcpu", i);
            if (sysctlbyname(key, &n, &size, nullptr, 0) != 0 || n <= 0) continue;
            (eff ? r.efficiency : r.fast) += n;
        }
#endif
        return r;
    }();
    return c;
}

#if defined(__linux__) && !defined(__ANDROID__)

int usable_cpus() {
    cpu_set_t set;
    int n = (int) std::thread::hardware_concurrency();
    if (sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0) n = CPU_COUNT(&set);
    const int quota = cpu_quota();
    return quota > 0 ? std::min(n, quota) : n;
}
#endif
}

int performance_cores() { return cores().fast; }

int cpu_quota(const char * cgroup) {
    const auto read = [&](const char * name, const char * format, long long * a, long long * b) {
        std::FILE * f = std::fopen((std::string(cgroup) + "/" + name).c_str(), "r");
        if (!f) return 0;
        const int n = std::fscanf(f, format, a, b);
        std::fclose(f);
        return n;
    };
    long long quota = 0, period = 0, unused = 0;

    if (read("cpu.max", "%lld %lld", &quota, &period) != 2 &&
        (read("cpu/cpu.cfs_quota_us", "%lld", &quota, &unused) != 1 ||
         read("cpu/cpu.cfs_period_us", "%lld", &period, &unused) != 1))
        return 0;
    return quota > 0 && period > 0 ? (int) std::min((quota + period - 1) / period, 1LL << 20) : 0;
}

int default_threads() {

    const Cores & c = cores();
    int n = c.fast < 4 ? c.fast + c.efficiency : c.fast;
#if defined(__linux__) && !defined(__ANDROID__)
    if (n <= 0) n = std::min(usable_cpus(), 4);
#else
    if (n <= 0) n = std::min((int) std::thread::hardware_concurrency(), 4);
#endif
    return std::max(1, std::min(n, 8));
}

int step_threads(int threads) {
    const int fast = performance_cores();
    return std::max(1, fast > 0 ? std::min(threads, fast) : threads);
}

Compute::Compute(int threads) {
    const CpuBackend & cpu = cpu_backend();
    threads_ = threads > 0 ? threads : default_threads();
    backend_ = ggml_backend_dev_init(cpu.dev, nullptr);
    if (!backend_) throw std::runtime_error("ggml: can't create the CPU backend");
    galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (!galloc_) throw std::runtime_error("ggml: can't create the graph allocator");
    pools_.reserve((size_t) threads_);
    use_threads(threads_);
}

Compute::~Compute() {
    if (ctx_) ggml_free(ctx_);
    if (galloc_) ggml_gallocr_free(galloc_);
    if (backend_) ggml_backend_free(backend_);
    for (Pool & p : pools_) cpu_backend().threadpool_free(p.tp);
}

Compute::Pool * Compute::pool(int n) {
    for (Pool & p : pools_)
        if (p.threads == n) return &p;
    const CpuBackend & cpu = cpu_backend();
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n);
    Pool p;
    p.threads = n;
    p.tp = cpu.threadpool_new(&tpp);
    if (!p.tp) throw std::runtime_error("ggml: can't create the compute threads");
    pools_.push_back(p);
    return &pools_.back();
}

void Compute::use_threads(int n) {
    n = n > 0 ? std::min(n, threads_) : threads_;
    if (active_ && active_->threads == n) return;
    const CpuBackend & cpu = cpu_backend();
    const size_t had = pools_.size();
    active_ = pool(n);
    const bool made = pools_.size() > had;

    cpu.set_threadpool(backend_, active_->tp);
    cpu.set_n_threads(backend_, n);
#if defined(__APPLE__)

    if (made && n > 1) {
        ggml_context * ctx = graph_ctx(4);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4, false);
        ggml_tensor * t = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, nullptr, 0, set_qos, GGML_N_TASKS_MAX, nullptr);
        ggml_build_forward_expand(gf, t);
        alloc(gf);
        run(gf);
    }
#else
    (void) made;
#endif
}

KeptGraph::~KeptGraph() { release(); }

void KeptGraph::release() {
    if (galloc_) ggml_gallocr_free(galloc_);
    if (ctx_) ggml_free(ctx_);
    galloc_ = nullptr;
    ctx_ = nullptr;
    gf_ = nullptr;
    ready_ = false;
}

ggml_context * KeptGraph::begin(Compute & c, size_t max_nodes) {
    release();
    const size_t size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    meta_.reset(new uint8_t[size]);
    ggml_init_params p = {  size,   meta_.get(),   true};
    ctx_ = ggml_init(p);
    if (!ctx_) throw std::runtime_error("ggml: can't create a graph context");
    gf_ = ggml_new_graph_custom(ctx_, max_nodes, false);
    galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c.backend()));
    if (!galloc_) throw std::runtime_error("ggml: can't create the graph allocator");
    return ctx_;
}

void KeptGraph::end() {
    if (!ggml_gallocr_alloc_graph(galloc_, gf_)) throw std::runtime_error("ggml: can't allocate the graph");
    ready_ = true;
}

void KeptGraph::run(Compute & c, int threads) { c.run(gf_, threads); }

void label_graph(ggml_cgraph * gf, const char * label) {
    if (ggml_graph_n_nodes(gf) > 0) ggml_format_name(ggml_graph_node(gf, -1), "prof:%s", label);
}

ggml_context * Compute::graph_ctx(size_t max_nodes) {
    ++graphs_;
    if (ctx_) ggml_free(ctx_);
    const size_t size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size_ < size) {
        meta_.reset(new uint8_t[size]);
        meta_size_ = size;
    }
    ggml_init_params p = {  meta_size_,   meta_.get(),   true};
    ctx_ = ggml_init(p);
    if (!ctx_) throw std::runtime_error("ggml: can't create a graph context");
    return ctx_;
}

void Compute::alloc(ggml_cgraph * gf) {
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) throw std::runtime_error("ggml: can't allocate the graph");
}

void Compute::run(ggml_cgraph * gf, int threads) {
    const int all = active_->threads, n = threads > 0 ? std::min(threads, all) : all;
    if (n != all) cpu_backend().set_n_threads(backend_, n);
    const ggml_status st = ggml_backend_graph_compute(backend_, gf);
    if (n != all) cpu_backend().set_n_threads(backend_, all);
    if (st != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml: graph compute failed");
}

}

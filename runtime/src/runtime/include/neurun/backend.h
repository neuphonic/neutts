#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace neurun {

int performance_cores();

int default_threads();

int cpu_quota(const char * cgroup = "/sys/fs/cgroup");

int step_threads(int threads);

class Compute {
public:

    explicit Compute(int threads);
    ~Compute();
    Compute(const Compute &) = delete;
    Compute & operator=(const Compute &) = delete;

    ggml_context * graph_ctx(size_t max_nodes);

    void alloc(ggml_cgraph * gf);

    uint64_t graphs() const { return graphs_; }

    void run(ggml_cgraph * gf, int threads = 0);

    void use_threads(int n);

    ggml_backend_t backend() const { return backend_; }
    int threads() const { return threads_; }
    int active_threads() const { return active_->threads; }

private:
    struct Pool {
        int threads = 0;
        ggml_threadpool_t tp = nullptr;
    };
    Pool * pool(int n);

    ggml_backend_t backend_ = nullptr;
    std::vector<Pool> pools_;
    Pool * active_ = nullptr;
    ggml_gallocr_t galloc_ = nullptr;
    ggml_context * ctx_ = nullptr;
    std::unique_ptr<uint8_t[]> meta_;
    size_t meta_size_ = 0;
    uint64_t graphs_ = 0;
    int threads_ = 0;
};

class KeptGraph {
public:
    KeptGraph() = default;
    ~KeptGraph();
    KeptGraph(const KeptGraph &) = delete;
    KeptGraph & operator=(const KeptGraph &) = delete;

    ggml_context * begin(Compute & c, size_t max_nodes);
    ggml_cgraph * graph() const { return gf_; }
    void end();
    bool ready() const { return ready_; }
    void run(Compute & c, int threads = 0);

private:
    void release();
    std::unique_ptr<uint8_t[]> meta_;
    ggml_context * ctx_ = nullptr;
    ggml_cgraph * gf_ = nullptr;
    ggml_gallocr_t galloc_ = nullptr;
    bool ready_ = false;
};

void label_graph(ggml_cgraph * gf, const char * label);

class ScopedThreads {
public:
    ScopedThreads(Compute & c, int n) : c_(c) { c_.use_threads(n); }
    ~ScopedThreads() { c_.use_threads(0); }
    ScopedThreads(const ScopedThreads &) = delete;
    ScopedThreads & operator=(const ScopedThreads &) = delete;

private:
    Compute & c_;
};

}

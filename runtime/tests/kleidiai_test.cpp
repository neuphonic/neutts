// kleidiai_test.cpp - on a Linux arm64 CPU with the dot product: KleidiAI's int8 products, close to the exact products,
// on the kernels the CPU's features select (SME ones where it reports SME). With the argument no-i8mm the CPU's i8mm,
// SVE's i8mm, SME and SME2 are hidden, and the products must run on the dot-product kernels.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <elf.h>
#include <sys/auxv.h>

static bool hide_i8mm = false;
static const unsigned long sme_bits = 1ul << 23 | 1ul << 37;

// In place of libc's: this CPU's features; with no-i8mm, without SVE's i8mm (bit 9), i8mm (bit 13), SME (bit 23) and
// SME2 (bit 37).
extern "C" unsigned long getauxval(unsigned long type) {
    unsigned long value = 0;
    if (FILE * f = std::fopen("/proc/self/auxv", "rb")) {
        Elf64_auxv_t entry;
        while (std::fread(&entry, sizeof entry, 1, f) == 1)
            if (entry.a_type == type) value = entry.a_un.a_val;
        std::fclose(f);
    }
    return type == AT_HWCAP2 && hide_i8mm ? value & ~(1ul << 9 | 1ul << 13 | sme_bits) : value;
}

static std::string logged;

int main(int argc, char ** argv) {
    hide_i8mm = argc > 1 && !std::strcmp(argv[1], "no-i8mm");
    const bool sme = getauxval(AT_HWCAP2) & sme_bits;
    ggml_log_set([](ggml_log_level, const char * text, void *) { logged += text; }, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    auto bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t kai = nullptr;
    for (ggml_backend_buffer_type_t * b = bufts ? bufts(dev) : nullptr; b && *b; ++b)
        if (!std::strcmp(ggml_backend_buft_name(*b), "CPU_KLEIDIAI")) kai = *b;
    if (!kai) {
        std::puts("FAIL: no KleidiAI in this build");
        return 1;
    }

    int bad = 0;
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    const int64_t K = 256, M = 70;
    for (int threads : {1, 4}) {
        for (int64_t N : {1, 2, 5, 33, 160}) {   // 160: on some CPUs, SME and other kernels share it
            ggml_backend_cpu_set_n_threads(cpu, threads);
            ggml_context * weights = ggml_init({ggml_tensor_overhead(), nullptr, true});
            ggml_context * graph = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor * w = ggml_new_tensor_2d(weights, GGML_TYPE_Q8_0, K, M);
            ggml_tensor * x = ggml_new_tensor_2d(graph, GGML_TYPE_F32, K, N);
            ggml_tensor * y = ggml_mul_mat(graph, w, x);
            ggml_backend_buffer_t held = ggml_backend_alloc_ctx_tensors_from_buft(weights, kai);
            ggml_backend_buffer_t rest = ggml_backend_alloc_ctx_tensors(graph, cpu);
            std::vector<float> wf(K * M), xf(K * N), yf(M * N);
            for (float & v : wf) v = normal(random);
            for (float & v : xf) v = normal(random);
            std::vector<uint8_t> q(ggml_nbytes(w));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), q.data(), 0, M, K, nullptr);
            ggml_backend_tensor_set(w, q.data(), 0, q.size());
            ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
            ggml_cgraph * g = ggml_new_graph(graph);
            ggml_build_forward_expand(g, y);
            const bool ran = ggml_backend_dev_supports_op(dev, y) && ggml_backend_graph_compute(cpu, g) == GGML_STATUS_SUCCESS;
            ggml_backend_tensor_get(y, yf.data(), 0, ggml_nbytes(y));
            double error = 0, size = 0;
            for (int64_t n = 0; n < N; ++n)
                for (int64_t m = 0; m < M; ++m) {
                    double exact = 0;
                    for (int64_t k = 0; k < K; ++k) exact += (double) wf[m * K + k] * xf[n * K + k];
                    error += (yf[n * M + m] - exact) * (yf[n * M + m] - exact);
                    size += exact * exact;
                }
            const double relative = std::sqrt(error / size);
            const bool ok = ran && relative < 0.03;
            std::printf("%s: %d threads, %d columns, relative error %.4f\n", ok ? "ok" : "FAIL", threads, (int) N, relative);
            bad += !ok;
            ggml_backend_buffer_free(held);
            ggml_backend_buffer_free(rest);
            ggml_free(weights);
            ggml_free(graph);
        }
    }
    ggml_backend_free(cpu);
    const size_t at = logged.find("primary q8 kernel feature ");
    const std::string kernel = at == std::string::npos ? "none" : logged.substr(at + 26, logged.find('\n', at) - at - 26);
    const bool expected = hide_i8mm ? kernel == "DOTPROD"
                          : sme     ? kernel == "SME" || kernel == "SME2"
                                    : kernel != "none";
    const char * cpu_kind = hide_i8mm ? "with the dot product only" : sme ? "that reports SME" : "without SME";
    std::printf("%s: %s kernels on a CPU %s\n", expected ? "ok" : "FAIL", kernel.c_str(), cpu_kind);
    return bad || !expected;
}

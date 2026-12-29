#include "neurun/gguf_file.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#if !defined(_WIN32)
#define NEURUN_MMAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(NEURUN_MMAP) && defined(__APPLE__) && defined(__aarch64__)
#define NEURUN_Q8_COPIES 1
#include <limits.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#endif

#ifdef NEURUN_Q8_COPIES
extern "C" void ggml_log_internal(enum ggml_log_level level, const char * format, ...);
#endif

#if defined(NEURUN_X86_KERNELS) && (defined(__x86_64__) || defined(_M_X64))
#define NEURUN_Q8_X86 1
#include <new>
extern "C" int neurun_q8_0_x86_isa(void);
extern "C" int64_t neurun_q8_0_x86_bytes(int64_t rows, int64_t blocks);
extern "C" void neurun_q8_0_x86_pack(const void * weights, int64_t rows, int64_t blocks, uint8_t * dst);
struct neurun_q8_x86_copy {
    char magic[8];
    int64_t rows, blocks;
    const uint8_t * data;
};
#endif

#if defined(NEURUN_MMAP) && defined(__aarch64__) && (defined(NEURUN_Q8_PANELS) || defined(NEURUN_CPU_TIERS))
#define NEURUN_PANELS 1
#include <arm_neon.h>
#include <chrono>
#ifdef NEURUN_CPU_TIERS
extern "C" int neutts_cpu_tier_active_dotprod(void);
#endif
#ifndef NEURUN_Q8_COPIES
extern "C" void ggml_log_internal(enum ggml_log_level level, const char * format, ...);
#endif
#include "neurun/matmul.h"
struct neurun_q8_panels {
    char magic[8];
    int64_t rows, blocks;
    const uint8_t * data;
};
#endif

namespace neurun {

#ifdef NEURUN_PANELS

struct PanelCopies {
    uint8_t * mem = nullptr;
    size_t bytes = 0;
    std::vector<std::unique_ptr<neurun_q8_panels>> copies;
    ~PanelCopies() { if (mem) munmap(mem, bytes); }
};
#endif

#ifdef NEURUN_Q8_X86

struct X86Copies {
    static constexpr size_t ALIGN = size_t(2) << 20;
    uint8_t * mem = nullptr;
    std::vector<std::unique_ptr<neurun_q8_x86_copy>> copies;
    ~X86Copies() { if (mem) ::operator delete(mem, std::align_val_t(ALIGN)); }
};
#endif

namespace {
[[noreturn]] void fail(const std::string & where, const std::string & what) {
    throw std::runtime_error(where + ": " + what);
}
}

GgufFile GgufFile::from_file(const std::string & path) {
    GgufFile f;
    f.name_ = path;
    f.path_ = path;
    gguf_init_params p = {  true,   &f.ctx_};
    f.gguf_ = gguf_init_from_file(path.c_str(), p);
    if (!f.gguf_) fail(path, "not a readable GGUF file");
    return f;
}

GgufFile GgufFile::from_memory(const void * data, size_t size, const std::string & name) {
    GgufFile f;
    f.name_ = name;
    f.mem_ = static_cast<const uint8_t *>(data);
    f.mem_size_ = size;
    gguf_init_params p = {  true,   &f.ctx_};
    f.gguf_ = gguf_init_from_buffer(data, size, p);
    if (!f.gguf_) fail(name, "not a valid GGUF buffer");
    return f;
}

GgufFile::GgufFile(GgufFile && o) noexcept { *this = std::move(o); }

GgufFile & GgufFile::operator=(GgufFile && o) noexcept {
    if (this != &o) {
        this->~GgufFile();
        name_ = std::move(o.name_); path_ = std::move(o.path_);
        mem_ = o.mem_; mem_size_ = o.mem_size_; gguf_ = o.gguf_; ctx_ = o.ctx_; buf_ = o.buf_;
        map_ = o.map_; map_size_ = o.map_size_;
        kai_buf_ = o.kai_buf_; o.kai_buf_ = nullptr;
        for (int i = 0; i < 2; ++i) {
            copy_map_[i] = o.copy_map_[i]; copy_map_size_[i] = o.copy_map_size_[i];
            o.copy_map_[i] = nullptr; o.copy_map_size_[i] = 0;
        }
        x86_copies_ = std::move(o.x86_copies_);
        o.x86_copies_.clear();
        panel_copies_ = std::move(o.panel_copies_); panel_tensors_ = std::move(o.panel_tensors_);
        o.panel_copies_.clear(); o.panel_tensors_.clear();
        copies_ = std::move(o.copies_); copy_tensors_ = std::move(o.copy_tensors_);
        o.mem_ = nullptr; o.mem_size_ = 0; o.gguf_ = nullptr; o.ctx_ = nullptr; o.buf_ = nullptr;
        o.map_ = nullptr; o.map_size_ = 0;
        o.copies_.clear(); o.copy_tensors_.clear();
    }
    return *this;
}

GgufFile::~GgufFile() {
    unmap_q8_0_copies();
    if (kai_buf_) ggml_backend_buffer_free(kai_buf_);
    kai_buf_ = nullptr;
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
    if (gguf_) gguf_free(gguf_);
#ifdef NEURUN_MMAP
    if (map_) munmap(map_, map_size_);
#endif
    buf_ = nullptr; ctx_ = nullptr; gguf_ = nullptr; map_ = nullptr; map_size_ = 0;
}

bool GgufFile::has(const std::string & key) const { return gguf_find_key(gguf_, key.c_str()) >= 0; }

uint32_t GgufFile::u32(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf_, id);
        case GGUF_TYPE_INT32:  return (uint32_t) gguf_get_val_i32(gguf_, id);
        default: fail(name_, "metadata " + key + " isn't a 32-bit integer");
    }
}

uint32_t GgufFile::u32_or(const std::string & key, uint32_t fallback) const { return has(key) ? u32(key) : fallback; }

float GgufFile::f32(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_FLOAT32) fail(name_, "metadata " + key + " isn't a float");
    return gguf_get_val_f32(gguf_, id);
}

float GgufFile::f32_or(const std::string & key, float fallback) const { return has(key) ? f32(key) : fallback; }

bool GgufFile::bool_or(const std::string & key, bool fallback) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) return fallback;
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_BOOL) fail(name_, "metadata " + key + " isn't a bool");
    return gguf_get_val_bool(gguf_, id);
}

std::string GgufFile::str(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING) fail(name_, "metadata " + key + " isn't a string");
    return gguf_get_val_str(gguf_, id);
}

std::string GgufFile::str_or(const std::string & key, const std::string & fallback) const {
    return has(key) ? str(key) : fallback;
}

std::vector<std::string> GgufFile::arr_str(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING)
        fail(name_, "metadata " + key + " isn't an array of strings");
    const size_t n = gguf_get_arr_n(gguf_, id);
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.emplace_back(gguf_get_arr_str(gguf_, id, i));
    return out;
}

std::vector<int32_t> GgufFile::arr_i32(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    const gguf_type t = gguf_get_kv_type(gguf_, id) == GGUF_TYPE_ARRAY ? gguf_get_arr_type(gguf_, id) : GGUF_TYPE_COUNT;
    if (t != GGUF_TYPE_INT32 && t != GGUF_TYPE_UINT32) fail(name_, "metadata " + key + " isn't an array of 32-bit integers");
    const size_t n = gguf_get_arr_n(gguf_, id);
    const auto * d = static_cast<const int32_t *>(gguf_get_arr_data(gguf_, id));
    return std::vector<int32_t>(d, d + n);
}

std::vector<float> GgufFile::arr_f32(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_FLOAT32)
        fail(name_, "metadata " + key + " isn't an array of floats");
    const size_t n = gguf_get_arr_n(gguf_, id);
    const auto * d = static_cast<const float *>(gguf_get_arr_data(gguf_, id));
    return std::vector<float>(d, d + n);
}

double GgufFile::f64(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(gguf_, id);
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gguf_, id);
        default: fail(name_, "metadata " + key + " isn't a float");
    }
}

double GgufFile::f64_or(const std::string & key, double fallback) const { return has(key) ? f64(key) : fallback; }

std::vector<double> GgufFile::arr_f64(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) fail(name_, "missing metadata " + key);
    const gguf_type t = gguf_get_kv_type(gguf_, id) == GGUF_TYPE_ARRAY ? gguf_get_arr_type(gguf_, id) : GGUF_TYPE_COUNT;
    const size_t n = gguf_get_arr_n(gguf_, id);
    if (t == GGUF_TYPE_FLOAT64) {
        const auto * d = static_cast<const double *>(gguf_get_arr_data(gguf_, id));
        return std::vector<double>(d, d + n);
    }
    if (t == GGUF_TYPE_FLOAT32) {
        const auto * d = static_cast<const float *>(gguf_get_arr_data(gguf_, id));
        return std::vector<double>(d, d + n);
    }
    fail(name_, "metadata " + key + " isn't an array of floats");
}

ggml_tensor * GgufFile::tensor_or_null(const std::string & name) const { return ggml_get_tensor(ctx_, name.c_str()); }

ggml_tensor * GgufFile::tensor(const std::string & name) const {
    ggml_tensor * t = tensor_or_null(name);
    if (!t) fail(name_, "missing tensor " + name);
    return t;
}

void GgufFile::read_at(std::FILE * f, uint64_t offset, void * dst, size_t n) const {
    if (mem_) {
        if (offset + n > mem_size_) fail(name_, "tensor data past the end of the buffer");
        std::memcpy(dst, mem_ + offset, n);
        return;
    }
#if defined(_WIN32)
    const int seek = _fseeki64(f, (long long) offset, SEEK_SET);
#else
    const int seek = fseeko(f, (off_t) offset, SEEK_SET);
#endif
    if (seek != 0 || std::fread(dst, 1, n, f) != n) fail(name_, "short read of tensor data");
}

bool GgufFile::load_mapped() {
#ifdef NEURUN_MMAP
    const int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    void * p = MAP_FAILED;
    if (fstat(fd, &st) == 0 && st.st_size > 0) p = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    const size_t size = (size_t) st.st_size, data_offset = gguf_get_data_offset(gguf_);
    uint8_t * base = static_cast<uint8_t *>(p) + data_offset;

    bool ok = data_offset <= size && (uintptr_t) base % 32 == 0;
    for (int64_t i = 0; ok && i < gguf_get_n_tensors(gguf_); ++i) {
        const ggml_tensor * t = ggml_get_tensor(ctx_, gguf_get_tensor_name(gguf_, i));
        const size_t off = gguf_get_tensor_offset(gguf_, i);
        ok = t && off % 32 == 0 && off + ggml_nbytes(t) <= size - data_offset;
    }
    if (!ok) {
        munmap(p, size);
        return false;
    }
    map_ = p;
    map_size_ = size;
    buf_ = ggml_backend_cpu_buffer_from_ptr(base, size - data_offset);
    if (!buf_) fail(name_, "can't wrap the mapped weights in a buffer");
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) {
        ggml_tensor * t = ggml_get_tensor(ctx_, gguf_get_tensor_name(gguf_, i));
        if (ggml_backend_tensor_alloc(buf_, t, base + gguf_get_tensor_offset(gguf_, i)) != GGML_STATUS_SUCCESS)
            fail(name_, std::string("can't place tensor ") + ggml_get_name(t));
    }
    ggml_backend_buffer_set_usage(buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    madvise(p, size, MADV_WILLNEED);
    const long page = sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096;
    volatile uint8_t sink = 0;
    for (size_t o = data_offset; o < size; o += (size_t) page) sink = sink ^ static_cast<const uint8_t *>(p)[o];
    (void) sink;
    return true;
#else
    return false;
#endif
}

void GgufFile::load(ggml_backend_buffer_type_t buft) {
    if (buf_) fail(name_, "load() called twice");
    if (!buft) buft = ggml_backend_cpu_buffer_type();
    if (!mem_ && buft == ggml_backend_cpu_buffer_type() && load_mapped()) return;
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, buft);
    if (!buf_) fail(name_, "can't allocate the weights buffer");
    ggml_backend_buffer_set_usage(buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const bool host = ggml_backend_buffer_is_host(buf_);
    const size_t data_offset = gguf_get_data_offset(gguf_);
    std::FILE * f = nullptr;
    if (!mem_) {
        f = std::fopen(path_.c_str(), "rb");
        if (!f) fail(name_, "can't reopen for reading");
    }
    struct Closer { std::FILE * f; ~Closer() { if (f) std::fclose(f); } } closer{f};
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) {
        const char * name = gguf_get_tensor_name(gguf_, i);
        ggml_tensor * t = ggml_get_tensor(ctx_, name);
        const size_t n = ggml_nbytes(t);
        const uint64_t at = data_offset + gguf_get_tensor_offset(gguf_, i);
        if (host) {
            read_at(f, at, t->data, n);
        } else {
            staging.resize(n);
            read_at(f, at, staging.data(), n);
            ggml_backend_tensor_set(t, staging.data(), 0, n);
        }
    }
}

size_t GgufFile::weights_bytes() const { return buf_ ? ggml_backend_buffer_get_size(buf_) : 0; }

int GgufFile::use_kleidiai(const std::vector<ggml_tensor *> & mats, std::string * note) {
    auto say = [&](const std::string & s) { if (note) *note = s; };
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto get_extra = reg ? (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
                               reg, "ggml_backend_dev_get_extra_bufts")
                         : nullptr;
    ggml_backend_buffer_type_t kai = nullptr;
    for (ggml_backend_buffer_type_t * p = get_extra ? get_extra(dev) : nullptr; p && *p; ++p)
        if (std::strcmp(ggml_backend_buft_name(*p), "CPU_KLEIDIAI") == 0) kai = *p;
    if (!kai) return 0;
    if (const char * env = ((const char *) 0); env && std::strcmp(env, "0") == 0) {
        say("KleidiAI off: ggml's kernels");
        return 0;
    }
    if (!buf_ || kai_buf_ || !ggml_backend_buffer_is_host(buf_)) {
        say("KleidiAI not used: the weights aren't loaded in CPU memory, or were moved already");
        return 0;
    }
    std::vector<ggml_tensor *> take;
    for (ggml_tensor * t : mats)
        if (t && t->type == GGML_TYPE_Q8_0 && ggml_n_dims(t) == 2 && t->buffer == buf_ && !t->view_src &&
            std::find(take.begin(), take.end(), t) == take.end())
            take.push_back(t);
    if (take.empty()) {
        say("KleidiAI not used: no Q8_0 matrices");
        return 0;
    }
    const size_t align = ggml_backend_buft_get_alignment(kai);
    std::vector<size_t> at;
    size_t total = 0;
    for (ggml_tensor * t : take) {
        total = (total + align - 1) / align * align;
        at.push_back(total);
        total += ggml_backend_buft_get_alloc_size(kai, t);
    }
    ggml_backend_buffer_t kb = ggml_backend_buft_alloc_buffer(kai, total);
    if (!kb) {
        say("KleidiAI not used: can't allocate its buffer");
        return 0;
    }
    ggml_backend_buffer_set_usage(kb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(kb));
    struct Was { ggml_tensor * t; ggml_backend_buffer_t buffer; void * data; void * extra; };
    std::vector<Was> was;
    auto undo = [&] {
        for (const Was & w : was) {
            w.t->buffer = w.buffer;
            w.t->data = w.data;
            w.t->extra = w.extra;
        }
        ggml_backend_buffer_free(kb);
    };
    std::vector<uint8_t> bytes;
    for (size_t i = 0; i < take.size(); ++i) {
        ggml_tensor * t = take[i];
        was.push_back({t, t->buffer, t->data, t->extra});
        const uint8_t * src = static_cast<const uint8_t *>(t->data);
        bytes.assign(src, src + ggml_nbytes(t));
        t->buffer = nullptr;
        t->data = nullptr;
        t->extra = nullptr;
        if (ggml_backend_tensor_alloc(kb, t, base + at[i]) != GGML_STATUS_SUCCESS) {
            undo();
            say(std::string("KleidiAI not used: can't place ") + ggml_get_name(t));
            return 0;
        }
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
    }
    const ggml_init_params ip = {ggml_tensor_overhead() * 2 * take.size() + 1024, nullptr, true};
    ggml_context * c = ggml_init(ip);
    bool ok = c != nullptr;
    for (size_t i = 0; ok && i < take.size(); ++i) {
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, take[i]->ne[0], 2);
        ok = ggml_backend_dev_supports_op(dev, ggml_mul_mat(c, take[i], x));
    }
    if (c) ggml_free(c);
    if (!ok) {
        undo();
        say("KleidiAI not used: no kernels for these products on this CPU (ggml's kernels)");
        return 0;
    }

    double tol = 0.1;
    if (const char * env = ((const char *) 0); env && *env) tol = std::atof(env);
    double worst = 0;
    std::string worst_name;
    bool ran = false;
    {
        const size_t n_t = take.size();
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        const ggml_init_params cp = {ggml_tensor_overhead() * (2 * n_t + 8) +
                                         ggml_graph_overhead_custom(2 * n_t + 8, false),
                                     nullptr, true};
        ggml_context * cc = be ? ggml_init(cp) : nullptr;
        ggml_backend_buffer_t cb = nullptr;
        ggml_cgraph * gf = nullptr;
        std::vector<ggml_tensor *> xs(n_t), ys(n_t);
        if (cc) {
            gf = ggml_new_graph_custom(cc, 2 * n_t + 8, false);
            for (size_t i = 0; i < n_t; ++i) {
                xs[i] = ggml_new_tensor_2d(cc, GGML_TYPE_F32, take[i]->ne[0], 2);
                ys[i] = ggml_mul_mat(cc, take[i], xs[i]);
                ggml_build_forward_expand(gf, ys[i]);
            }
            cb = ggml_backend_alloc_ctx_tensors(cc, be);
            if (cb) {
                uint32_t s = 0x9E3779B9u;
                std::vector<float> v;
                for (size_t i = 0; i < n_t; ++i) {
                    v.resize((size_t) ggml_nelements(xs[i]));
                    for (float & f : v) {
                        s = s * 1664525u + 1013904223u;
                        f = (float) ((double) (s >> 8) / 8388608.0 - 1.0);
                    }
                    ggml_backend_tensor_set(xs[i], v.data(), 0, v.size() * sizeof(float));
                }
            }
        }
        const auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_set_n_threads");
        for (const int threads : {1, 4}) {
            if (!cb || (ran && std::isnan(worst))) break;
            if (set_n_threads) set_n_threads(be, threads);
            ran = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
            if (!ran) break;
            const ggml_type_traits * q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
            std::vector<float> x, y, w;
            for (size_t i = 0; i < n_t; ++i) {
                const ggml_tensor * t = take[i];
                const int64_t K = t->ne[0], M = t->ne[1];
                x.resize((size_t) (2 * K));
                y.resize((size_t) (2 * M));
                w.resize((size_t) K);
                ggml_backend_tensor_get(xs[i], x.data(), 0, x.size() * sizeof(float));
                ggml_backend_tensor_get(ys[i], y.data(), 0, y.size() * sizeof(float));
                const int64_t step = std::max<int64_t>(1, M / 64);
                double num = 0, den = 0;
                for (int64_t m = 0; m < M; m += step) {
                    q8->to_float(static_cast<const uint8_t *>(was[i].data) + (size_t) m * t->nb[1], w.data(), K);
                    for (int64_t n = 0; n < 2; ++n) {
                        double ref = 0;
                        for (int64_t k = 0; k < K; ++k) ref += (double) w[(size_t) k] * x[(size_t) (n * K + k)];
                        const double d = (double) y[(size_t) (n * M + m)] - ref;
                        num += d * d;
                        den += ref * ref;
                    }
                }
                const double rel = den > 0 ? std::sqrt(num / den) : (num > 0 ? HUGE_VAL : 0.0);
                if (std::isnan(rel) || rel > worst) {
                    worst = rel;
                    worst_name = ggml_get_name(t);
                }
                if (std::isnan(worst)) break;
            }
        }
        if (cb) ggml_backend_buffer_free(cb);
        if (cc) ggml_free(cc);
        if (be) ggml_backend_free(be);
    }
    if (!ran || !(worst <= tol)) {
        undo();
        char why[200];
        if (!ran)
            std::snprintf(why, sizeof why, "KleidiAI not used: its check against the model's values couldn't run (ggml's kernels)");
        else
            std::snprintf(why, sizeof why, "KleidiAI not used: its products differ from the model's (%s: %.3g > %.3g; ggml's kernels)",
                          worst_name.c_str(), worst, tol);
        say(why);
        return 0;
    }
    kai_buf_ = kb;
    char line[240];
    std::snprintf(line, sizeof line,
                  "KleidiAI: %zu Q8_0 matrices in its packed layout (%.1f MB); checked against the model's values: "
                  "largest difference %.2f%% (%s)",
                  take.size(), (double) total / 1048576.0, 100.0 * worst, worst_name.c_str());
    say(line);
    return (int) take.size();
}

void GgufFile::unmap_q8_0_copies() {
    for (ggml_tensor * t : copy_tensors_) t->extra = nullptr;
    copy_tensors_.clear();
    copies_.clear();
    x86_copies_.clear();
    for (ggml_tensor * t : panel_tensors_) t->extra = nullptr;
    panel_tensors_.clear();
    panel_copies_.clear();
    for (int i = 0; i < 2; ++i) {
#ifdef NEURUN_MMAP
        if (copy_map_[i]) munmap(copy_map_[i], copy_map_size_[i]);
#endif
        copy_map_[i] = nullptr;
        copy_map_size_[i] = 0;
    }
}

#ifdef NEURUN_Q8_COPIES

namespace {

constexpr int64_t SME_ROWS = 64;
constexpr int64_t SME_BLOCK = 2176;
constexpr uint64_t SME_ALIGN = 16384;
constexpr size_t SME_PIECE = 256 * 1024;
constexpr char COPIES_MAGIC[8] = {'N', 'R', 'Q', '8', 'C', 'P', 'Y', '1'};
constexpr int64_t SME_REUSED = 1;

struct SmeHeader {
    char magic[16];
    uint64_t dev, ino, size, mtime_ns;
    uint64_t source_hash;
    uint64_t data_hash;
    uint64_t file_size;
    uint64_t count;
};

struct SmeEntry {
    uint64_t source_offset;
    uint64_t rows, blocks;
    uint64_t offset;
};

constexpr uint64_t SME_MAX = (SME_ALIGN - sizeof(SmeHeader)) / sizeof(SmeEntry);

struct block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "Q8_0 blocks are 34 bytes");
constexpr int64_t QK8_0 = 32;

struct Hash64 {
    uint64_t h[4] = {0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0x27d4eb2f165667c5ull};
    uint64_t n = 0;
    void add(const uint8_t * p, size_t len) {
        for (size_t i = 0; i + 32 <= len; i += 32) {
            for (int j = 0; j < 4; ++j) {
                uint64_t w;
                std::memcpy(&w, p + i + 8 * j, 8);
                const uint64_t x = h[j] + w * 0xc2b2ae3d27d4eb4full;
                h[j] = ((x << 31) | (x >> 33)) * 0x9e3779b97f4a7c15ull;
            }
        }
        n += len;
    }
    void add_u64(uint64_t v) {
        uint8_t b[32] = {0};
        std::memcpy(b, &v, 8);
        add(b, 32);
    }
    uint64_t done() const {
        uint64_t r = n * 0x165667b19e3779f9ull;
        for (int j = 0; j < 4; ++j) r = ((r ^ h[j]) * 0x9e3779b97f4a7c15ull) ^ (r >> 29);
        return r;
    }
};

void sme_log(ggml_log_level level, const char * fmt, ...) {
    char line[768];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    ggml_log_internal(level, "%s\n", line);
}

bool env_off(const char * name) {
    const char * v = nullptr;
    (void) name;
    return v && v[0] == '0' && v[1] == '\0';
}

void sme_unit(const block_q8_0 * src, int64_t blocks, int64_t u, uint8_t * out) {
    const int64_t g = u / blocks, l = u % blocks;
    for (int64_t r = 0; r < SME_ROWS; ++r) {
        const block_q8_0 & b = src[blocks * (g * SME_ROWS + r) + l];
        for (int part = 0; part < 8; ++part)
            std::memcpy(out + 256 * part + 64 * (r / 16) + 4 * (r % 16), b.qs + 16 * (part / 4) + 4 * (part % 4), 4);
        std::memcpy(out + 2048 + 2 * r, &b.d, 2);
    }
}

void tiles_unit(const block_q8_0 * src, int64_t blocks, int64_t u, uint8_t * out) {
    const block_q8_0 * rows[4];
    for (int r = 0; r < 4; ++r) rows[r] = src + blocks * (4 * u + r);
    for (int64_t l = 0; l < blocks; ++l) {
        for (int i = 0; i < 4; ++i)
            for (int q = 0; q < 2; ++q) {
                uint8_t * o = out + 128 * l + 16 * (2 * i + q);
                for (int r = 0; r < 2; ++r) {
                    const block_q8_0 & b = rows[2 * q + r][l];
                    std::memcpy(o + 8 * r, b.qs + 4 * i, 4);
                    std::memcpy(o + 8 * r + 4, b.qs + 16 + 4 * i, 4);
                }
            }
        float d[4];
        for (int r = 0; r < 4; ++r) {
            __fp16 h;
            std::memcpy(&h, &rows[r][l].d, 2);
            d[r] = (float) h;
        }
        const float s[8] = {d[0], d[0], d[1], d[1], d[2], d[2], d[3], d[3]};
        std::memcpy(out + 128 * blocks + 32 * l, s, sizeof s);
    }
}

struct CopyLayout {
    const char * what;
    const char * suffix;
    char magic[16];
    int64_t rows_mult;
    int64_t (*units)(int64_t rows, int64_t blocks);
    int64_t (*unit_bytes)(int64_t blocks);
    void (*unit)(const block_q8_0 * src, int64_t blocks, int64_t u, uint8_t * out);
};

const CopyLayout COPY_LAYOUTS[2] = {
    {"SME layout", ".neutts-sme", {'n', 'e', 'u', 'r', 'u', 'n', '-', 'q', '8', 's', 'm', 'e', '-', 'v', '1', 0}, SME_ROWS,
     [](int64_t rows, int64_t blocks) { return rows / SME_ROWS * blocks; }, [](int64_t) { return SME_BLOCK; }, sme_unit},
    {"SMMLA tiles' layout", ".neutts-tiles", {'n', 'e', 'u', 'r', 'u', 'n', '-', 'q', '8', 't', 'i', 'l', 'e', '-', '1', 0},
     16, [](int64_t rows, int64_t) { return rows / 4; }, [](int64_t blocks) { return 160 * blocks; }, tiles_unit},
};

bool sme_write(const std::string & path, const SmeHeader & head0, const std::vector<SmeEntry> & entries,
               const std::vector<const block_q8_0 *> & srcs, const CopyLayout & lay) {
    static std::atomic<unsigned> serial{0};
    const std::string tmp = path + ".tmp" + std::to_string((long) getpid()) + "." + std::to_string(serial++);
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    void * mem = mmap(nullptr, SME_PIECE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    bool ok = mem != MAP_FAILED;
    uint8_t * buf = ok ? static_cast<uint8_t *>(mem) : nullptr;
    size_t used = 0;
    uint64_t at = SME_ALIGN;
    Hash64 data;
    auto flush = [&] {
        if (ok && used) {
            data.add(buf, used);
            ok = ::pwrite(fd, buf, used, (off_t) at) == (ssize_t) used;
            at += used;
            used = 0;
        }
    };
    auto zeros_to = [&](uint64_t end) {
        while (ok && at + used < end) {
            const size_t n = std::min<size_t>((size_t) (end - at - used), SME_PIECE - used);
            std::memset(buf + used, 0, n);
            used += n;
            if (used == SME_PIECE) flush();
        }
    };
    for (size_t i = 0; ok && i < entries.size(); ++i) {
        const SmeEntry & e = entries[i];
        zeros_to(e.offset);
        const int64_t units = lay.units((int64_t) e.rows, (int64_t) e.blocks);
        const size_t ub = (size_t) lay.unit_bytes((int64_t) e.blocks);
        for (int64_t u = 0; ok && u < units; ++u) {
            if (used + ub > SME_PIECE) flush();
            lay.unit(srcs[i], (int64_t) e.blocks, u, buf + used);
            used += ub;
        }
    }
    zeros_to(head0.file_size);
    flush();
    if (ok) {
        SmeHeader head = head0;
        head.data_hash = data.done();
        std::memset(buf, 0, SME_ALIGN);
        std::memcpy(buf, &head, sizeof head);
        std::memcpy(buf + sizeof head, entries.data(), entries.size() * sizeof(SmeEntry));
        ok = ::pwrite(fd, buf, SME_ALIGN, 0) == (ssize_t) SME_ALIGN && ::fsync(fd) == 0;
    }
    if (mem != MAP_FAILED) munmap(mem, SME_PIECE);
    ok = (::close(fd) == 0) && ok;
    ok = ok && std::rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) ::unlink(tmp.c_str());
    return ok;
}

void * sme_open(const std::string & path, const SmeHeader & want, const std::vector<SmeEntry> & entries, size_t * size) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st;
    void * p = MAP_FAILED;
    if (fstat(fd, &st) == 0 && (uint64_t) st.st_size == want.file_size && want.file_size > SME_ALIGN)
        p = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return nullptr;
    const auto * b = static_cast<const uint8_t *>(p);
    SmeHeader got;
    std::memcpy(&got, b, sizeof got);
    bool ok = std::memcmp(got.magic, want.magic, sizeof got.magic) == 0 && got.dev == want.dev && got.ino == want.ino &&
              got.size == want.size && got.mtime_ns == want.mtime_ns && got.source_hash == want.source_hash &&
              got.file_size == want.file_size && got.count == want.count &&
              std::memcmp(b + sizeof got, entries.data(), entries.size() * sizeof(SmeEntry)) == 0;
    if (ok) {
        madvise(p, want.file_size, MADV_WILLNEED);
        Hash64 data;
        data.add(b + SME_ALIGN, (size_t) (want.file_size - SME_ALIGN));
        ok = data.done() == got.data_hash;
    }
    if (!ok) {
        munmap(p, (size_t) st.st_size);
        return nullptr;
    }
    *size = (size_t) st.st_size;
    return p;
}

std::string dir_of(const std::string & path) {
    const size_t s = path.find_last_of('/');
    return s == std::string::npos ? "." : s == 0 ? "/" : path.substr(0, s);
}

std::string base_of(const std::string & path) {
    const size_t s = path.find_last_of('/');
    return s == std::string::npos ? path : path.substr(s + 1);
}

}

#endif

#ifdef NEURUN_PANELS
namespace {

struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "ggml's block_q8_0");

constexpr int64_t PNL_ROWS = 32, PNL_BLOCK = 1088;

int64_t pnl_panels(int64_t rows) { return (rows + PNL_ROWS - 1) / PNL_ROWS; }
int64_t pnl_bytes(int64_t rows, int64_t blocks) { return pnl_panels(rows) * blocks * PNL_BLOCK; }
int64_t rows_panel_bytes(int64_t blocks) { return 1024 * blocks + 256; }
int64_t rows_bytes(int64_t rows, int64_t blocks) { return pnl_panels(rows) * rows_panel_bytes(blocks); }

void pnl_pack(const Q8Block * A, int64_t rows, int64_t k, uint8_t * dst) {
    for (int64_t p = 0; p < pnl_panels(rows); ++p) {
        for (int64_t l = 0; l < k; ++l, dst += PNL_BLOCK) {
            std::memset(dst, 0, PNL_BLOCK);
            for (int64_t r = 0; r < PNL_ROWS && p * PNL_ROWS + r < rows; ++r) {
                const Q8Block & b = A[(p * PNL_ROWS + r) * k + l];
                for (int g = 0; g < 8; ++g) std::memcpy(dst + 128 * g + 4 * r, b.qs + 4 * g, 4);
                std::memcpy(dst + 1024 + 2 * r, &b.d, 2);
            }
        }
    }
}

void rows_pack(const Q8Block * A, int64_t rows, int64_t k, uint8_t * dst) {
    const int64_t pb = rows_panel_bytes(k);
    for (int64_t p = 0; p < pnl_panels(rows); ++p, dst += pb) {
        std::memset(dst, 0, (size_t) pb);
        float * sc = reinterpret_cast<float *>(dst + 1024 * k);
        int32_t * su = reinterpret_cast<int32_t *>(dst + 1024 * k + 128);
        for (int64_t r = 0; r < PNL_ROWS && p * PNL_ROWS + r < rows; ++r) {
            const Q8Block * row = A + (p * PNL_ROWS + r) * k;
            float amax = 0.0f;
            for (int64_t l = 0; l < k; ++l) {
                const int8x16_t a0 = vld1q_s8(row[l].qs), a1 = vld1q_s8(row[l].qs + 16);
                const int m = vmaxvq_u8(vmaxq_u8(vreinterpretq_u8_s8(vabsq_s8(a0)), vreinterpretq_u8_s8(vabsq_s8(a1))));
                amax = std::max(amax, std::fabs(ggml_fp16_to_fp32(row[l].d)) * (float) m);
            }
            const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
            const float32x4_t lo = vdupq_n_f32(-127.0f), hi = vdupq_n_f32(127.0f);
            int32x4_t sum = vdupq_n_s32(0);
            for (int64_t l = 0; l < k; ++l) {
                const float d = ggml_fp16_to_fp32(row[l].d);
                int8x16_t out[2];
                for (int h = 0; h < 2; ++h) {
                    const int8x16_t q = vld1q_s8(row[l].qs + 16 * h);
                    const int16x8_t w0 = vmovl_s8(vget_low_s8(q)), w1 = vmovl_s8(vget_high_s8(q));
                    const int32x4_t v[4] = {vmovl_s16(vget_low_s16(w0)), vmovl_s16(vget_high_s16(w0)),
                                            vmovl_s16(vget_low_s16(w1)), vmovl_s16(vget_high_s16(w1))};
                    int32x4_t r4[4];
                    for (int i = 0; i < 4; ++i) {
                        const float32x4_t f = vmulq_n_f32(vmulq_n_f32(vcvtq_f32_s32(v[i]), d), inv);
                        r4[i] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(f, lo), hi));
                        sum = vaddq_s32(sum, r4[i]);
                    }
                    out[h] = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(r4[0]), vmovn_s32(r4[1]))),
                                         vmovn_s16(vcombine_s16(vmovn_s32(r4[2]), vmovn_s32(r4[3]))));
                }
                uint32_t g4[8];
                std::memcpy(g4, out, sizeof g4);
                for (int g = 0; g < 8; ++g) std::memcpy(dst + 1024 * l + 128 * g + 4 * r, &g4[g], 4);
            }
            sc[r] = s;
            su[r] = vaddvq_s32(sum);
        }
    }
}

bool panel_kernels() {
#ifdef NEURUN_CPU_TIERS
    return neutts_cpu_tier_active_dotprod() != 0;
#else
    return true;
#endif
}

}
#endif

int GgufFile::map_q8_0_panels(const std::vector<ggml_tensor *> & weights, std::string * note) {
    return map_q8_0_mem(0, weights, note);
}

int GgufFile::map_q8_0_rows(const std::vector<ggml_tensor *> & weights, std::string * note) {
    return map_q8_0_mem(1, weights, note);
}

int GgufFile::map_q8_0_mem(int layout, const std::vector<ggml_tensor *> & weights, std::string * note) {
    std::string why;
    struct Note {
        std::string & why;
        std::string * out;
        ~Note() { if (out) *out = why; }
    } report{why, note};
#ifdef NEURUN_PANELS
    const auto t0 = std::chrono::steady_clock::now();
    const char * env = ((const char *) 0);
#if defined(__APPLE__)

    if (!env || std::strcmp(env, "1") != 0) { why = "not on Apple"; return 0; }
    if (accelerate_on()) { why = "Accelerate takes the products"; return 0; }
#endif
    if (env && std::strcmp(env, "0") == 0) { why = "off (environment)"; return 0; }
    if (layout == 1) {
        const char * re = ((const char *) 0);
#if defined(__APPLE__)
        if (!re || std::strcmp(re, "1") != 0) { why = "rows not on Apple"; return 0; }
#else
        if (re && std::strcmp(re, "0") == 0) { why = "rows off (environment)"; return 0; }
#endif
    }
    if (!map_) { why = "the model isn't a mapped file"; return 0; }
    if (!panel_kernels()) { why = "this CPU's code has no panel kernels (no dotprod)"; return 0; }
    auto lay_bytes = [&](int64_t rows, int64_t blocks) {
        return layout == 1 ? rows_bytes(rows, blocks) : pnl_bytes(rows, blocks);
    };
    const auto * base = static_cast<const uint8_t *>(map_);
    std::vector<ggml_tensor *> ts;
    std::vector<size_t> at;
    size_t bytes = 0;
    for (ggml_tensor * t : weights) {
        if (!t || !t->data || t->type != GGML_TYPE_Q8_0 || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] % 32 != 0 ||
            !ggml_is_contiguous(t) || t->extra || static_cast<const uint8_t *>(t->data) < base ||
            static_cast<const uint8_t *>(t->data) + ggml_nbytes(t) > base + map_size_ ||
            std::find(ts.begin(), ts.end(), t) != ts.end())
            continue;
        ts.push_back(t);
        at.push_back(bytes);
        bytes += ((size_t) lay_bytes(t->ne[1], t->ne[0] / 32) + 63) / 64 * 64;
    }
    if (ts.empty()) { why = "nothing to repack"; return 0; }
    std::shared_ptr<PanelCopies> c(new PanelCopies);
    const long page = sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096;
    c->bytes = (bytes + (size_t) page - 1) / (size_t) page * (size_t) page;
    void * mem = mmap(nullptr, c->bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem == MAP_FAILED) { why = "no memory"; return 0; }
    c->mem = static_cast<uint8_t *>(mem);
    size_t dropped = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const int64_t rows = ts[i]->ne[1], blocks = ts[i]->ne[0] / 32;
        if (layout == 1) rows_pack(static_cast<const Q8Block *>(ts[i]->data), rows, blocks, c->mem + at[i]);
        else pnl_pack(static_cast<const Q8Block *>(ts[i]->data), rows, blocks, c->mem + at[i]);
        c->copies.emplace_back(new neurun_q8_panels{{'N', 'R', 'Q', '8', 'P', 'N', 'L', '1'}, rows, blocks, c->mem + at[i]});
        if (layout == 1) std::memcpy(c->copies.back()->magic, "NRQ8ROW1", 8);
        ts[i]->extra = c->copies.back().get();
        panel_tensors_.push_back(ts[i]);

        const uintptr_t lo = ((uintptr_t) ts[i]->data + (uintptr_t) page - 1) / (uintptr_t) page * (uintptr_t) page;
        const uintptr_t hi = ((uintptr_t) ts[i]->data + ggml_nbytes(ts[i])) / (uintptr_t) page * (uintptr_t) page;
        if (hi > lo && madvise(reinterpret_cast<void *>(lo), hi - lo, MADV_DONTNEED) == 0) dropped += hi - lo;
    }
    panel_copies_.push_back(c);
    char line[160];
    std::snprintf(line, sizeof line, "%zu matrices in %s (%.1f MB, the model's %.1f MB dropped) in %.0f ms",
                  ts.size(), layout == 1 ? "rows (one scale per row)" : "panels", (double) bytes / 1048576.0,
                  (double) dropped / 1048576.0,
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    why = line;
    ggml_log_internal(GGML_LOG_LEVEL_INFO, "neutts: %s: Q8_0 weights: %s\n", name_.c_str(), why.c_str());
    return (int) ts.size();
#else
    (void) layout;
    (void) weights;
    why = "not built for this platform";
    return 0;
#endif
}

int GgufFile::map_q8_0_sme(const std::vector<ggml_tensor *> & weights, const std::vector<ggml_tensor *> & reused,
                           std::string * note) {
    return map_q8_0_copy(0, weights, reused, note);
}

int GgufFile::map_q8_0_tiles(const std::vector<ggml_tensor *> & weights, std::string * note) {
    return map_q8_0_copy(1, weights, {}, note);
}

int GgufFile::map_q8_0_copy(int layout, const std::vector<ggml_tensor *> & weights,
                            const std::vector<ggml_tensor *> & reused, std::string * note) {
    std::string why;
    struct Note {
        std::string & why;
        std::string * out;
        ~Note() { if (out) *out = why; }
    } report{why, note};
#ifdef NEURUN_Q8_COPIES
    const auto t0 = std::chrono::steady_clock::now();
    auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    const CopyLayout & lay = COPY_LAYOUTS[layout];
    if (copy_map_[layout]) { why = "already mapped"; return 0; }
    if (layout == 0 ? false || false
                    : false || false || false) {
        why = "off (environment)";
        return 0;
    }
    const char * feat = layout == 0 ? "hw.optional.arm.FEAT_SME2" : "hw.optional.arm.FEAT_I8MM";
    int has = 0;
    size_t len = sizeof has;
    if (sysctlbyname(feat, &has, &len, nullptr, 0) != 0 || !has) {
        why = layout == 0 ? "no SME2" : "no i8mm";
        return 0;
    }
    if (!map_ || path_.empty()) { why = "the model isn't a mapped file"; return 0; }

    std::vector<ggml_tensor *> ts, all = weights;
    all.insert(all.end(), reused.begin(), reused.end());
    std::vector<SmeEntry> entries;
    std::vector<const block_q8_0 *> srcs;
    const auto * base = static_cast<const uint8_t *>(map_);
    uint64_t offset = SME_ALIGN;
    for (ggml_tensor * t : all) {
        if (!t || t->type != GGML_TYPE_Q8_0 || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] % QK8_0 != 0 ||
            t->ne[1] % lay.rows_mult != 0 || t->ne[1] / 16 > 0xffff || !ggml_is_contiguous(t) ||
            (size_t) lay.unit_bytes(t->ne[0] / QK8_0) > SME_PIECE || static_cast<const uint8_t *>(t->data) < base ||
            static_cast<const uint8_t *>(t->data) + ggml_nbytes(t) > base + map_size_ ||
            std::find(ts.begin(), ts.end(), t) != ts.end())
            continue;
        if (t->extra && std::find(copy_tensors_.begin(), copy_tensors_.end(), t) == copy_tensors_.end())
            continue;
        if (entries.size() == SME_MAX) break;
        const uint64_t blocks = (uint64_t) (t->ne[0] / QK8_0), rows = (uint64_t) t->ne[1];
        entries.push_back({(uint64_t) (static_cast<const uint8_t *>(t->data) - base), rows, blocks, offset});
        srcs.push_back(static_cast<const block_q8_0 *>(t->data));
        ts.push_back(t);
        const uint64_t bytes = (uint64_t) lay.units((int64_t) rows, (int64_t) blocks) * (uint64_t) lay.unit_bytes((int64_t) blocks);
        offset += (bytes + SME_ALIGN - 1) / SME_ALIGN * SME_ALIGN;
    }
    if (ts.empty()) {
        why = layout == 0 ? "no Q8_0 matrix with rows in groups of 64" : "no Q8_0 matrix with rows in groups of 16";
        return 0;
    }

    struct stat st;
    if (::stat(path_.c_str(), &st) != 0) { why = "can't stat the model"; return 0; }
    SmeHeader head{};
    std::memcpy(head.magic, lay.magic, sizeof head.magic);
    head.dev = (uint64_t) st.st_dev;
    head.ino = (uint64_t) st.st_ino;
    head.size = (uint64_t) st.st_size;
    head.mtime_ns = (uint64_t) st.st_mtimespec.tv_sec * 1000000000ull + (uint64_t) st.st_mtimespec.tv_nsec;
    head.file_size = offset;
    head.count = entries.size();
    Hash64 src;
    for (size_t i = 0; i < ts.size(); ++i) {
        src.add_u64(entries[i].source_offset);
        src.add_u64(entries[i].rows);
        src.add_u64(entries[i].blocks);
        src.add(reinterpret_cast<const uint8_t *>(srcs[i]), (size_t) (entries[i].rows * entries[i].blocks * sizeof(block_q8_0)));
    }
    head.source_hash = src.done();

    std::vector<std::string> paths = {path_ + lay.suffix};
    {
        char real[PATH_MAX];
        const std::string abs = realpath(path_.c_str(), real) ? std::string(real) : path_;
        Hash64 h;
        std::string padded = abs;
        padded.resize((abs.size() + 31) / 32 * 32, '\0');
        h.add(reinterpret_cast<const uint8_t *>(padded.data()), padded.size());
        char tag[48];
        std::snprintf(tag, sizeof tag, ".%016llx%s", (unsigned long long) h.done(), lay.suffix);
        char dir[PATH_MAX];
        for (int name : {_CS_DARWIN_USER_CACHE_DIR, _CS_DARWIN_USER_TEMP_DIR}) {
            const size_t n = confstr(name, dir, sizeof dir);
            if (n > 0 && n <= sizeof dir) {
                std::string d = dir;
                if (!d.empty() && d.back() != '/') d += '/';
                paths.push_back(d + base_of(path_) + tag);
            }
        }
        if (const char * t = std::getenv("TMPDIR")) {
            std::string d = t;
            if (!d.empty() && d.back() != '/') d += '/';
            paths.push_back(d + base_of(path_) + tag);
        }
    }
    void * p = nullptr;
    size_t size = 0;
    std::string used;
    bool wrote = false;
    for (const std::string & at : paths)
        if ((p = sme_open(at, head, entries, &size))) { used = at; break; }
    for (size_t i = 0; !p && i < paths.size(); ++i) {
        if (::access(dir_of(paths[i]).c_str(), W_OK) != 0) continue;
        if (sme_write(paths[i], head, entries, srcs, lay) && (p = sme_open(paths[i], head, entries, &size))) {
            used = paths[i];
            wrote = true;
        }
    }
    if (!p) {
        why = "can't write or read a copy next to the model or in the caches or temporary directory";
        sme_log(GGML_LOG_LEVEL_INFO, "neutts: %s: Q8_0 weights in the %s: %s", name_.c_str(), lay.what, why.c_str());
        return 0;
    }
    copy_map_[layout] = p;
    copy_map_size_[layout] = size;
    for (size_t i = 0; i < ts.size(); ++i) {
        Q8Copies * L = nullptr;
        for (size_t j = 0; j < copy_tensors_.size() && !L; ++j)
            if (copy_tensors_[j] == ts[i]) L = copies_[j].get();
        if (!L) {
            copies_.emplace_back(new Q8Copies{});
            copy_tensors_.push_back(ts[i]);
            L = copies_.back().get();
            std::memcpy(L->magic, COPIES_MAGIC, sizeof L->magic);
            L->rows = (int64_t) entries[i].rows;
            L->blocks = (int64_t) entries[i].blocks;
        }
        const uint8_t * data = static_cast<const uint8_t *>(p) + entries[i].offset;
        if (layout == 0) {
            L->sme = data;
            L->flags = std::find(reused.begin(), reused.end(), ts[i]) != reused.end() ? SME_REUSED : 0;
        } else {
            L->tiles = data;
        }
        ts[i]->extra = L;
    }
    char line[256];
    std::snprintf(line, sizeof line, "%s %zu matrices (%.1f MB) in %.0f ms", wrote ? "wrote" : "mapped", ts.size(),
                  (double) size / 1048576.0, ms());
    why = std::string(line) + ": " + used;
    sme_log(GGML_LOG_LEVEL_INFO, "neutts: %s: Q8_0 weights in the %s: %s", name_.c_str(), lay.what, why.c_str());
    return (int) ts.size();
#elif defined(NEURUN_Q8_X86)

    (void) layout;
    if (neurun_q8_0_x86_isa() == 0) { why = "no AVX2, or off (environment)"; return 0; }
    std::vector<ggml_tensor *> all = weights, ts;
    all.insert(all.end(), reused.begin(), reused.end());
    size_t bytes = 0;
    std::vector<size_t> at;
    for (ggml_tensor * t : all) {
        if (!t || !t->data || t->type != GGML_TYPE_Q8_0 || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[1] < 2 ||
            !ggml_is_contiguous(t) || t->extra || std::find(ts.begin(), ts.end(), t) != ts.end())
            continue;
        ts.push_back(t);
        at.push_back(bytes);
        bytes += ((size_t) neurun_q8_0_x86_bytes(t->ne[1], t->ne[0] / 32) + 4095) / 4096 * 4096;
    }
    if (ts.empty()) { why = "nothing to repack"; return 0; }
    std::shared_ptr<X86Copies> c(new X86Copies);
    c->mem = static_cast<uint8_t *>(::operator new(bytes, std::align_val_t(X86Copies::ALIGN), std::nothrow));
    if (!c->mem) { why = "no memory"; return 0; }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(c->mem, bytes, MADV_HUGEPAGE);
#endif
    for (size_t i = 0; i < ts.size(); ++i) {
        const int64_t rows = ts[i]->ne[1], blocks = ts[i]->ne[0] / 32;
        neurun_q8_0_x86_pack(ts[i]->data, rows, blocks, c->mem + at[i]);
        c->copies.emplace_back(new neurun_q8_x86_copy{{'N', 'R', 'Q', '8', 'X', '8', '6', '1'}, rows, blocks, c->mem + at[i]});
        ts[i]->extra = c->copies.back().get();
        copy_tensors_.push_back(ts[i]);
    }
    x86_copies_.push_back(c);
    why = "repacked " + std::to_string(ts.size()) + " matrices for x86-64";
    return (int) ts.size();
#else
    (void) layout;
    (void) weights;
    (void) reused;
    why = "not built for this platform";
    return 0;
#endif
}

}

#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace neurun {

class GgufFile {
public:
    static GgufFile from_file(const std::string & path);

    static GgufFile from_memory(const void * data, size_t size, const std::string & name = "memory");

    GgufFile(GgufFile &&) noexcept;
    GgufFile & operator=(GgufFile &&) noexcept;
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;
    ~GgufFile();

    const std::string & name() const { return name_; }
    gguf_context * meta() const { return gguf_; }
    ggml_context * tensors() const { return ctx_; }

    bool has(const std::string & key) const;
    uint32_t u32(const std::string & key) const;
    uint32_t u32_or(const std::string & key, uint32_t fallback) const;
    float f32(const std::string & key) const;
    float f32_or(const std::string & key, float fallback) const;
    bool bool_or(const std::string & key, bool fallback) const;
    std::string str(const std::string & key) const;
    std::string str_or(const std::string & key, const std::string & fallback) const;
    std::vector<std::string> arr_str(const std::string & key) const;
    std::vector<int32_t> arr_i32(const std::string & key) const;
    std::vector<float> arr_f32(const std::string & key) const;
    double f64(const std::string & key) const;
    double f64_or(const std::string & key, double fallback) const;
    std::vector<double> arr_f64(const std::string & key) const;

    ggml_tensor * tensor(const std::string & name) const;
    ggml_tensor * tensor_or_null(const std::string & name) const;

    void load(ggml_backend_buffer_type_t buft = nullptr);
    size_t weights_bytes() const;
    bool mapped() const { return map_ != nullptr; }

    int map_q8_0_sme(const std::vector<ggml_tensor *> & weights, const std::vector<ggml_tensor *> & reused = {},
                     std::string * note = nullptr);

    int map_q8_0_tiles(const std::vector<ggml_tensor *> & weights, std::string * note = nullptr);

    int map_q8_0_panels(const std::vector<ggml_tensor *> & weights, std::string * note = nullptr);

    int map_q8_0_rows(const std::vector<ggml_tensor *> & weights, std::string * note = nullptr);

    int use_kleidiai(const std::vector<ggml_tensor *> & mats, std::string * note = nullptr);

private:
    GgufFile() = default;
    void read_at(std::FILE * f, uint64_t offset, void * dst, size_t n) const;
    bool load_mapped();
    void unmap_q8_0_copies();
    int map_q8_0_copy(int layout, const std::vector<ggml_tensor *> & weights, const std::vector<ggml_tensor *> & reused,
                      std::string * note);
    int map_q8_0_mem(int layout, const std::vector<ggml_tensor *> & weights, std::string * note);

    std::string name_;
    std::string path_;
    const uint8_t * mem_ = nullptr;
    size_t mem_size_ = 0;
    gguf_context * gguf_ = nullptr;
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    ggml_backend_buffer_t kai_buf_ = nullptr;
    void * map_ = nullptr;
    size_t map_size_ = 0;

    struct Q8Copies {
        char magic[8];
        int64_t rows, blocks;
        const uint8_t * tiles;
        const uint8_t * sme;
        int64_t flags;
    };
    void * copy_map_[2] = {nullptr, nullptr};
    size_t copy_map_size_[2] = {0, 0};
    std::vector<std::unique_ptr<Q8Copies>> copies_;
    std::vector<std::shared_ptr<struct X86Copies>> x86_copies_;
    std::vector<std::shared_ptr<struct PanelCopies>> panel_copies_;
    std::vector<ggml_tensor *> panel_tensors_;
    std::vector<ggml_tensor *> copy_tensors_;
};

}

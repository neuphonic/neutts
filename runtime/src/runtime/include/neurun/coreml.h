#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace neurun {

class CoreMLModel {
public:
    enum class Units { cpu, ane, gpu, all };

    struct Tensor {
        std::string name;
        void * data = nullptr;
        std::vector<int64_t> shape, strides;
        bool f32 = false;
    };

    CoreMLModel();
    ~CoreMLModel();
    CoreMLModel(const CoreMLModel &) = delete;
    CoreMLModel & operator=(const CoreMLModel &) = delete;

    static bool available();

    bool load(const std::string & path, Units units, std::string * why = nullptr, const std::string & function = "");
    bool loaded() const;

    int off_ane_ops(std::string * which = nullptr) const;

    std::vector<int64_t> shape(const std::string & name, bool output) const;

    bool predict(const std::vector<Tensor> & in, const std::vector<Tensor> & out, std::string * why = nullptr);

    struct View {
        std::string name;
        const void * data = nullptr;
        std::vector<int64_t> shape, strides;
        bool f32 = false;
    };

    bool predict(const std::vector<Tensor> & in, const std::vector<Tensor> & out, std::string * why,
                 const std::function<void(const std::vector<View> &)> & read);

    bool own_outputs(const std::vector<std::string> & names, std::string * why = nullptr);

    bool own_inputs(const std::vector<std::string> & names, std::string * why = nullptr);

    bool with_input(const std::string & name, const std::function<void(uint16_t * data, int64_t row_stride)> & f);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

CoreMLModel::Units coreml_units_from_env(const char * name, CoreMLModel::Units def);

}

#include "neurun/coreml.h"

namespace neurun {

struct CoreMLModel::Impl {};

CoreMLModel::CoreMLModel() = default;
CoreMLModel::~CoreMLModel() = default;
bool CoreMLModel::available() { return false; }
bool CoreMLModel::loaded() const { return false; }
bool CoreMLModel::load(const std::string &, Units, std::string * why, const std::string &) {
    if (why) *why = "no Core ML on this platform";
    return false;
}
std::vector<int64_t> CoreMLModel::shape(const std::string &, bool) const { return {}; }
int CoreMLModel::off_ane_ops(std::string *) const { return -1; }
bool CoreMLModel::predict(const std::vector<Tensor> &, const std::vector<Tensor> &, std::string * why) {
    if (why) *why = "no Core ML on this platform";
    return false;
}
bool CoreMLModel::predict(const std::vector<Tensor> &, const std::vector<Tensor> &, std::string * why,
                          const std::function<void(const std::vector<View> &)> &) {
    if (why) *why = "no Core ML on this platform";
    return false;
}
bool CoreMLModel::own_inputs(const std::vector<std::string> &, std::string * why) {
    if (why) *why = "no Core ML on this platform";
    return false;
}
bool CoreMLModel::with_input(const std::string &, const std::function<void(uint16_t *, int64_t)> &) { return false; }
bool CoreMLModel::own_outputs(const std::vector<std::string> &, std::string * why) {
    if (why) *why = "no Core ML on this platform";
    return false;
}
CoreMLModel::Units coreml_units_from_env(const char *, CoreMLModel::Units def) { return def; }

}

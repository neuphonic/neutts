#pragma once

#include "neurun/gguf_file.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace neurun {

class UnigramTokenizer {
public:
    enum Type : int32_t { NORMAL = 1, UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4, UNUSED = 5, BYTE = 6 };

    void load(const GgufFile & gguf, const std::string & prefix);

    std::vector<int32_t> encode(const std::string & text) const;
    size_t size() const { return pieces_.size(); }
    const std::string & piece(int32_t id) const { return pieces_.at(id); }

private:
    std::string normalize(const std::string & text) const;

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> matchable_;
    int32_t byte_id_[256] = {};
    size_t max_len_ = 0;
    int32_t unk_id_ = 0;
    float min_score_ = 0, max_score_ = 0;
    bool byte_fallback_ = false, add_dummy_prefix_ = false, remove_extra_ws_ = false, escape_ws_ = true;
};

}

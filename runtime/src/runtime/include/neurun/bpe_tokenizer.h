#pragma once

#include "neurun/gguf_file.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace neurun {

class BpeTokenizer {
public:

    void load(const GgufFile & gguf, const std::string & prefix = "tokenizer.ggml.");

    std::vector<int32_t> tokenize(const std::string & text, bool parse_special = false) const;

    int32_t token_id(const std::string & text) const;
    const std::string & token_text(int32_t id) const { return id_to_text_.at(id); }
    size_t n_vocab() const { return id_to_text_.size(); }

private:
    enum TokenType : int32_t { NORMAL = 1, UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4, UNUSED = 5, BYTE = 6 };
    void bpe_fragment(const std::string & text, std::vector<int32_t> & out) const;
    int rank(const std::string & left, const std::string & right) const;

    std::vector<std::string> id_to_text_;
    std::vector<int32_t> type_;
    std::unordered_map<std::string, int32_t> text_to_id_;
    std::unordered_map<std::string, int> ranks_;
    std::vector<std::string> regex_;
    std::vector<int32_t> added_;
};

}

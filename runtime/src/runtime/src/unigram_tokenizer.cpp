// Adapted from SentencePiece's src/unigram_model.cc (Model::EncodeOptimized), with changes.
// Copyright 2016 Google Inc. Licensed under the Apache License, Version 2.0: licenses/sentencepiece.txt.
#include "neurun/unigram_tokenizer.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <iterator>
#include <stdexcept>

namespace neurun {

namespace {

constexpr float UNK_PENALTY = 10.0f;
const char * const WS = "\xE2\x96\x81";

int one_char_len(unsigned char c) { return "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4"[c >> 4]; }

}

void UnigramTokenizer::load(const GgufFile & g, const std::string & p) {
    const std::string norm = g.str_or(p + "normalizer", "identity");
    if (norm != "identity") throw std::runtime_error(g.name() + ": SentencePiece normaliser " + norm + " isn't supported (identity only)");
    pieces_ = g.arr_str(p + "pieces");
    scores_ = g.arr_f32(p + "scores");
    types_ = g.arr_i32(p + "types");
    if (scores_.size() != pieces_.size() || types_.size() != pieces_.size())
        throw std::runtime_error(g.name() + ": " + p + "pieces, scores and types differ in length");
    unk_id_ = (int32_t) g.u32_or(p + "unk_id", 0);
    byte_fallback_ = g.bool_or(p + "byte_fallback", false);
    add_dummy_prefix_ = g.bool_or(p + "add_dummy_prefix", false);
    remove_extra_ws_ = g.bool_or(p + "remove_extra_whitespaces", false);
    escape_ws_ = g.bool_or(p + "escape_whitespaces", true);

    min_score_ = FLT_MAX;
    max_score_ = FLT_MIN;
    matchable_.clear();
    std::fill(std::begin(byte_id_), std::end(byte_id_), -1);
    for (int32_t i = 0; i < (int32_t) pieces_.size(); ++i) {
        const int32_t t = types_[i];
        if (t == NORMAL) {
            min_score_ = std::min(min_score_, scores_[i]);
            max_score_ = std::max(max_score_, scores_[i]);
        }
        if (t == NORMAL || t == USER_DEFINED || t == UNUSED) {
            matchable_.emplace(pieces_[i], i);
            max_len_ = std::max(max_len_, pieces_[i].size());
        } else if (t == BYTE) {
            unsigned v = 0;
            if (std::sscanf(pieces_[i].c_str(), "<0x%02X>", &v) == 1 && v < 256) byte_id_[v] = i;
        }
    }
    if (byte_fallback_)
        for (int b = 0; b < 256; ++b)
            if (byte_id_[b] < 0) throw std::runtime_error(g.name() + ": byte fallback without a piece for every byte");
}

std::string UnigramTokenizer::normalize(const std::string & text) const {
    std::string out;
    const auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    size_t i = 0, n = text.size();
    if (remove_extra_ws_) {
        while (i < n && is_ws(text[i])) ++i;
        while (n > i && is_ws(text[n - 1])) --n;
    }
    if (i == n) return out;
    if (add_dummy_prefix_) out += escape_ws_ ? WS : " ";
    bool prev_ws = false;
    for (; i < n; ++i) {
        const char c = text[i];
        if (c == ' ') {
            if (remove_extra_ws_ && prev_ws) continue;
            out += escape_ws_ ? WS : " ";
            prev_ws = true;
        } else {
            out += c;
            prev_ws = false;
        }
    }
    return out;
}

std::vector<int32_t> UnigramTokenizer::encode(const std::string & text) const {
    const std::string s = normalize(text);
    std::vector<int32_t> out;
    if (s.empty()) return out;
    struct Node { int32_t id = -1; float score = 0; int start = -1; };
    const int size = (int) s.size();
    const float unk_score = min_score_ - UNK_PENALTY;
    std::vector<Node> best(size + 1);
    std::string key;
    for (int start = 0; start < size;) {
        const float here = best[start].score;
        const int mblen = std::min(one_char_len((unsigned char) s[start]), size - start);
        bool single = false;

        for (int len = 1; len <= (int) max_len_ && start + len <= size; ++len) {
            key.assign(s, start, len);
            const auto it = matchable_.find(key);
            if (it == matchable_.end()) continue;
            const int32_t id = it->second;
            if (types_[id] == UNUSED) continue;
            const float score = types_[id] == USER_DEFINED ? (float) len * max_score_ - 0.1f : scores_[id];
            const float cand = score + here;
            Node & t = best[start + len];
            if (t.start == -1 || cand > t.score) { t.score = cand; t.start = start; t.id = id; }
            if (len == mblen) single = true;
        }
        if (!single) {
            Node & t = best[start + mblen];
            const float cand = unk_score + here;
            if (t.start == -1 || cand > t.score) { t.score = cand; t.start = start; t.id = unk_id_; }
        }
        start += mblen;
    }
    std::vector<std::pair<int, int32_t>> path;
    for (int end = size; end > 0; end = best[end].start) path.emplace_back(best[end].start, best[end].id);
    std::reverse(path.begin(), path.end());
    for (size_t k = 0; k < path.size(); ++k) {
        const int a = path[k].first, b = k + 1 < path.size() ? path[k + 1].first : size;
        const int32_t id = path[k].second;
        if (id == unk_id_ && byte_fallback_) {
            for (int j = a; j < b; ++j) out.push_back(byte_id_[(unsigned char) s[j]]);
        } else {
            out.push_back(id);
        }
    }
    return out;
}

}

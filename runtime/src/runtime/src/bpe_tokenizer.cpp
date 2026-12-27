#include "neurun/bpe_tokenizer.h"

#include "unicode/unicode.h"

#include <algorithm>
#include <queue>
#include <stdexcept>
#include <string_view>

namespace neurun {

namespace {

const char * QWEN2_REGEX =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

struct Symbol {
    int prev, next;
    const char * text;
    size_t n;
};

struct Bigram {
    int left, right;
    std::string text;
    int rank;
};

struct BigramOrder {
    bool operator()(const Bigram & l, const Bigram & r) const {
        return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
    }
};

}

void BpeTokenizer::load(const GgufFile & gguf, const std::string & prefix) {
    const std::string model = gguf.str(prefix + "model");
    if (model != "gpt2") throw std::runtime_error(gguf.name() + ": tokenizer " + model + " isn't supported (gpt2 only)");
    const std::string pre = gguf.str_or(prefix + "pre", "default");
    if (pre == "qwen2") {
        regex_ = {QWEN2_REGEX};
    } else {
        throw std::runtime_error(gguf.name() + ": pre-tokenizer " + pre + " isn't supported yet (qwen2 only)");
    }

    id_to_text_ = gguf.arr_str(prefix + "tokens");
    type_ = gguf.has(prefix + "token_type") ? gguf.arr_i32(prefix + "token_type")
                                             : std::vector<int32_t>(id_to_text_.size(), NORMAL);
    if (type_.size() != id_to_text_.size()) throw std::runtime_error(gguf.name() + ": token_type size mismatch");
    text_to_id_.reserve(id_to_text_.size());
    for (int32_t i = 0; i < (int32_t) id_to_text_.size(); ++i) text_to_id_.emplace(id_to_text_[i], i);

    const std::vector<std::string> merges = gguf.arr_str(prefix + "merges");
    ranks_.reserve(merges.size());
    for (int i = 0; i < (int) merges.size(); ++i) {
        const std::string & m = merges[i];
        const size_t sp = m.find(' ', 1);
        if (sp == std::string::npos) throw std::runtime_error(gguf.name() + ": bad merge '" + m + "'");
        ranks_.emplace(m, i);
    }

    added_.clear();
    for (int32_t i = 0; i < (int32_t) type_.size(); ++i)
        if (type_[i] == CONTROL || type_[i] == USER_DEFINED || type_[i] == UNKNOWN) added_.push_back(i);

    std::sort(added_.begin(), added_.end(), [this](int32_t a, int32_t b) {
        const size_t la = id_to_text_[a].size(), lb = id_to_text_[b].size();
        return la != lb ? la > lb : a < b;
    });
}

int32_t BpeTokenizer::token_id(const std::string & text) const {
    const auto it = text_to_id_.find(text);
    return it == text_to_id_.end() ? -1 : it->second;
}

int BpeTokenizer::rank(const std::string & left, const std::string & right) const {
    const auto it = ranks_.find(left + " " + right);
    return it == ranks_.end() ? -1 : it->second;
}

std::vector<int32_t> BpeTokenizer::tokenize(const std::string & text, bool parse_special) const {

    struct Fragment { bool is_token; int32_t id; size_t off, len; };
    std::vector<Fragment> frags = {{false, -1, 0, text.size()}};
    for (const int32_t id : added_) {
        if (!parse_special && (type_[id] == CONTROL || type_[id] == UNKNOWN)) continue;
        const std::string & tok = id_to_text_[id];
        if (tok.empty() || text.find(tok) == std::string::npos) continue;
        std::vector<Fragment> next;
        for (const Fragment & f : frags) {
            if (f.is_token) { next.push_back(f); continue; }
            size_t off = f.off;
            const size_t end = f.off + f.len;
            while (true) {
                const size_t m = std::string_view(text.data(), end).find(tok, off);
                if (m == std::string::npos) break;
                if (m > off) next.push_back({false, -1, off, m - off});
                next.push_back({true, id, 0, 0});
                off = m + tok.size();
            }
            if (off < end) next.push_back({false, -1, off, end - off});
        }
        frags.swap(next);
    }

    std::vector<int32_t> out;
    for (const Fragment & f : frags) {
        if (f.is_token) out.push_back(f.id);
        else if (f.len) bpe_fragment(text.substr(f.off, f.len), out);
    }
    return out;
}

void BpeTokenizer::bpe_fragment(const std::string & text, std::vector<int32_t> & out) const {
    const std::vector<std::string> words = unicode_regex_split(text, regex_,   true);
    for (const std::string & word : words) {
        std::vector<Symbol> sym;
        std::priority_queue<Bigram, std::vector<Bigram>, BigramOrder> queue;
        size_t off = 0;
        int index = 0;
        while (off < word.size()) {
            const size_t len = std::min(word.size() - off, (size_t) unicode_len_utf8(word[off]));
            Symbol s{index - 1, off + len == word.size() ? -1 : index + 1, word.c_str() + off, len};
            off += len;
            ++index;
            sym.push_back(s);
        }
        auto add_bigram = [&](int left, int right) {
            if (left == -1 || right == -1) return;
            const std::string l(sym[left].text, sym[left].n), r(sym[right].text, sym[right].n);
            const int rk = rank(l, r);
            if (rk >= 0) queue.push({left, right, l + r, rk});
        };
        for (int i = 1; i < (int) sym.size(); ++i) add_bigram(i - 1, i);
        while (!queue.empty()) {
            const Bigram b = queue.top();
            queue.pop();
            Symbol & l = sym[b.left];
            Symbol & r = sym[b.right];
            if (l.n == 0 || r.n == 0) continue;
            if (std::string(l.text, l.n) + std::string(r.text, r.n) != b.text) continue;
            l.n += r.n;
            r.n = 0;
            l.next = r.next;
            if (r.next >= 0) sym[r.next].prev = b.left;
            add_bigram(l.prev, b.left);
            add_bigram(b.left, l.next);
        }
        for (const Symbol & s : sym) {
            if (s.n == 0) continue;
            const std::string str(s.text, s.n);
            const int32_t id = token_id(str);
            if (id >= 0) {
                out.push_back(id);
                continue;
            }
            for (const char c : str) {
                const int32_t b = token_id(std::string(1, c));
                if (b >= 0) out.push_back(b);
            }
        }
    }
}

}

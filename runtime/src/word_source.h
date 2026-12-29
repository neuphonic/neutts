// Where each spoken word comes from in the text as written.
#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace normaliser {
class Normaliser;
}

namespace neutts_source {

using Range = std::pair<size_t, size_t>;   // bytes [first, second) of the text as written

// For each of `words` (the engine's words for `norm`, the front-end's output for `raw`): the bytes of `raw` it reads.
// Ranges start and end at character boundaries, and neither end is ever before the previous word's. `n` (may be NULL)
// is the front-end that made `norm`; Chinese and Japanese use it to read `raw` again. Never throws.
std::vector<Range> word_sources(const std::string & raw, const std::string & norm, const std::string & iso,
                                const normaliser::Normaliser * n, const std::vector<std::string> & words) noexcept;

}  // namespace neutts_source

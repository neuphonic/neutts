#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace normaliser::number_words {

std::string GermanCardinal(std::string_view digits);
std::string GermanOrdinal(std::string_view digits);
std::string SpanishCardinal(std::string_view digits);
std::string PortugueseCardinal(std::string_view digits);
std::string PortugueseOrdinal(std::string_view digits);
std::string EnglishCardinal(std::string_view digits);
std::string EnglishOrdinal(std::string_view digits);
std::string ItalianCardinal(std::string_view digits);

namespace detail {

inline std::vector<int> Groups(std::string_view digits, std::size_t max_digits = 27) {
  if (digits.empty() || !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) {
    throw std::invalid_argument("number words: expected ASCII digits");
  }
  digits.remove_prefix(std::min(digits.find_first_not_of('0'), digits.size()));
  if (digits.size() > max_digits) throw std::overflow_error("number words: number too large");

  std::vector<int> groups((digits.size() + 2) / 3);
  for (std::size_t i = 0; i < digits.size(); ++i) {
    int& group = groups[(digits.size() - 1 - i) / 3];
    group = group * 10 + (digits[i] - '0');
  }
  return groups;
}

struct Block {
  int thousands;
  int units;
  bool empty() const { return thousands == 0 && units == 0; }
  bool is_one() const { return thousands == 0 && units == 1; }
};

inline std::vector<Block> Blocks(std::string_view digits) {
  std::vector<int> groups = Groups(digits);
  if (groups.size() % 2 != 0) groups.push_back(0);
  std::vector<Block> blocks;
  for (std::size_t i = 0; i < groups.size(); i += 2) blocks.push_back({groups[i + 1], groups[i]});
  return blocks;
}

inline void Append(std::string& out, std::string_view separator, std::string_view words) {
  if (!out.empty() && !words.empty()) out += separator;
  out += words;
}

}
}

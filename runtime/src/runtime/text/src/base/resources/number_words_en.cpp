#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::number_words {
namespace {

constexpr std::string_view kSmall[] = {
    "",    "one",    "two",    "three",    "four",     "five",    "six",     "seven",     "eight",    "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
constexpr std::string_view kTens[] = {"",      "",      "twenty",  "thirty", "forty",
                                      "fifty", "sixty", "seventy", "eighty", "ninety"};
constexpr std::string_view kPowers[] = {"",         "thousand",    "million",     "billion",   "trillion",
                                        "quadrillion", "quintillion", "sextillion", "septillion"};

constexpr std::string_view kIrregularOrdinals[][2] = {{"one", "first"},    {"two", "second"}, {"three", "third"},
                                                      {"five", "fifth"},   {"eight", "eighth"}, {"nine", "ninth"},
                                                      {"twelve", "twelfth"}};

std::string BelowThousand(int n) {
  std::string out;
  if (n >= 100) out.append(kSmall[n / 100]).append(" hundred");
  n %= 100;
  if (n < 20) {
    detail::Append(out, " and ", kSmall[n]);
  } else {
    detail::Append(out, " and ", kTens[n / 10]);
    detail::Append(out, "-", kSmall[n % 10]);
  }
  return out;
}

std::string OrdinalWord(std::string_view word) {
  for (const auto& [cardinal, ordinal] : kIrregularOrdinals) {
    if (word == cardinal) return std::string(ordinal);
  }
  if (word.back() == 'y') return std::string(word.substr(0, word.size() - 1)) + "ieth";
  return std::string(word) + "th";
}

}

std::string EnglishCardinal(std::string_view digits) {
  const std::vector<int> groups = detail::Groups(digits);
  if (groups.empty()) return "zero";
  std::string out;
  for (std::size_t i = groups.size(); i-- > 0;) {

    detail::Append(out, i == 0 && groups[i] < 100 ? " and " : ", ", BelowThousand(groups[i]));
    if (groups[i] != 0) detail::Append(out, " ", kPowers[i]);
  }
  return out;
}

std::string EnglishOrdinal(std::string_view digits) {
  const std::string cardinal = EnglishCardinal(digits);
  const std::size_t last = cardinal.find_last_of(" -") + 1;
  return cardinal.substr(0, last) + OrdinalWord(std::string_view(cardinal).substr(last));
}

}

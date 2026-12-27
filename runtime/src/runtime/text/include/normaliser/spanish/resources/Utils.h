#pragma once

#include <cstdint>
#include <string>

#include "normaliser/base/resources/Utils.h"

namespace normaliser::spanish {

std::string SpanishCardinal(int64_t n);

std::string SpanishCardinalDigits(const std::string& digits);

std::string SpanishNumberToWords(int64_t n);

std::string SpanishNumberToWordsDigits(const std::string& digits);

class SpanishUtils : public normaliser::Utils {
 public:
  SpanishUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;

  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;

  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;

  std::string ExpandDecimal(const std::string& text) const;
  std::string ExpandOrdinal(const std::string& text) const;
  std::string RemoveCommas(const std::string& text) const;

 private:

  IcuRegex spanish_decimal_re_;

  IcuRegex masc_ordinal_re_;
  IcuRegex fem_ordinal_re_;

  IcuRegex trailing_period_re_;

  IcuRegex number_period_space_re_;

  icu::UnicodeString ExpandMascOrdinalMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFemOrdinalMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandSpanishDecimalMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandOrdinalHandRolledMatch(icu::RegexMatcher& m) const;
};

}

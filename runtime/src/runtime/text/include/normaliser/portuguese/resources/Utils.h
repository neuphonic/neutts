#pragma once

#include <cstdint>
#include <string>

#include "normaliser/base/resources/Utils.h"

namespace normaliser::portuguese {

std::string PortugueseCardinal(int64_t n);

std::string PortugueseCardinalDigits(const std::string& digits);

std::string PortugueseOrdinal(int64_t n);

std::string PortugueseOrdinalDigits(const std::string& digits);

std::string PortugueseNumberToWords(int64_t n);

std::string PortugueseNumberToWordsDigits(const std::string& digits);

class PortugueseUtils : public normaliser::Utils {
 public:
  PortugueseUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;

  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;

  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;

  std::string ExpandDecimal(const std::string& text) const;
  std::string ExpandOrdinal(const std::string& text) const;
  std::string RemoveCommas(const std::string& text) const;

 private:

  IcuRegex portuguese_decimal_re_;

  IcuRegex masc_ordinal_re_;
  IcuRegex fem_ordinal_re_;

  icu::UnicodeString ExpandMascOrdinalMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFemOrdinalMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPortugueseDecimalMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandComposedOrdinalMatch(icu::RegexMatcher& m) const;
};

}

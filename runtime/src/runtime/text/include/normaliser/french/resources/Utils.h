#pragma once

#include <string>

#include "normaliser/base/resources/Utils.h"

namespace normaliser::french {

std::string FrenchNumberToWords(int64_t n);

std::string FrenchNumberToWordsDigits(const std::string& digits);

std::string FrenchOrdinal(int64_t n, bool feminine = false);

std::string FrenchOrdinalDigits(const std::string& digits, bool feminine = false);

class FrenchUtils : public normaliser::Utils {
 public:
  FrenchUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;

  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;
  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;

  std::string ExpandDecimal(const std::string& text) const;
  std::string ExpandOrdinal(const std::string& text) const;
  std::string RemoveCommas(const std::string& text) const;

 private:

  IcuRegex space_number_re_;

  IcuRegex french_decimal_re_;

  IcuRegex masc_ord_re_;
  IcuRegex fem_ord_re_;

  icu::UnicodeString ExpandFrenchDecimalMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandOrdinalGeneralMatch(icu::RegexMatcher& m) const;
};

}

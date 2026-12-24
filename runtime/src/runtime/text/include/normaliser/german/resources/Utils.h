#pragma once

#include <cstdint>
#include <string>

#include "normaliser/base/resources/Utils.h"

namespace normaliser::german {

std::string GermanCardinal(int64_t n);

std::string GermanOrdinal(int64_t n);

std::string GermanExpandNumberWord(int64_t n);

std::string GermanCardinalDigits(const std::string& digits);
std::string GermanOrdinalDigits(const std::string& digits);

std::string GermanExpandNumberWordDigits(const std::string& digits);

std::string GermanHandRolledCardinal(int64_t n);

std::string GermanHandRolledOrdinal(int64_t n);

bool GermanOrdinalTakesN(icu::RegexMatcher& m);

class GermanUtils : public normaliser::Utils {
 public:
  GermanUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;

  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;

  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;

  std::string ExpandDecimal(const std::string& text) const;
  std::string ExpandOrdinal(const std::string& text) const;
  std::string RemoveCommas(const std::string& text) const;

 private:

  IcuRegex ordinal_dative_re_;

  IcuRegex ordinal_end_re_;

  IcuRegex german_decimal_re_;

  icu::UnicodeString ExpandOrdinalDativeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandOrdinalGermanMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandGermanDecimalMatch(icu::RegexMatcher& m) const;
};

}

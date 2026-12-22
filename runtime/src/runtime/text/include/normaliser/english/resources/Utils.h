#pragma once

#include "normaliser/base/resources/Utils.h"

namespace normaliser::english {

class EnglishUtils : public Utils {
 public:
  EnglishUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;
  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;
  icu::UnicodeString ExpandAlphaNumericMatch(icu::RegexMatcher& m) const override;
  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;

  std::string ExpandNumberPlain(const std::string& num_str) const;

  std::string ExpandLargeCommaNumbers(const std::string& text) const;

  std::string ExpandLargeNumber(const std::string& digits) const;
  std::string ExpandLargeNumber(int64_t n) const;

  std::string ExpandNumberRawAndKept(const std::string& digits) const;
  std::string ExpandNumberRawAndKept(int64_t n) const;

 private:
  IcuRegex large_comma_re_;
};

}

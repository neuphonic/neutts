#pragma once

#include <cstdint>
#include <string>

#include "normaliser/base/resources/Utils.h"

namespace normaliser::chinese {

std::string IntToChinese(int64_t n);

icu::UnicodeString PyIntToChinese(const icu::UnicodeString& s);

std::string YearToChinese(int year);

class ChineseUtils : public normaliser::Utils {
 public:
  ChineseUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;

  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;

  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;

  std::string ExpandOrdinal(const std::string& text) const;

 private:

  IcuRegex di_ordinal_re_;

  icu::UnicodeString ExpandDiOrdinalMatch(icu::RegexMatcher& m) const;

};

}

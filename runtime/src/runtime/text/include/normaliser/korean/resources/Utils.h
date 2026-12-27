#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/Utils.h"

namespace normaliser::korean {

icu::UnicodeString SinoKorean(const std::string& canonical);

icu::UnicodeString SinoKoreanOf(const icu::UnicodeString& digits);

icu::UnicodeString LatinLetterName(UChar32 c);

icu::UnicodeString NativeAttributive(long long n);

class KoreanUtils : public normaliser::Utils {
 public:
  KoreanUtils();

  std::string ConvertNumberToOrdinal(const std::string& number) const override;
  icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const override;
  icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const override;
  icu::UnicodeString ExpandAlphaNumericMatch(icu::RegexMatcher& m) const override;

  std::string ExpandOrdinal(const std::string& text) const { return text; }

  std::string ExpandCounters(const std::string& text) const;

  std::string BracketsToComma(const std::string& text) const;

 private:
  IcuRegex counter_re_;
  IcuRegex brackets_re_;
  IcuRegex comma_comma_re_;
};

}

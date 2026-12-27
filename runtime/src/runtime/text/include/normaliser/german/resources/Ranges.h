#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::german {

class GermanRanges : public normaliser::Ranges {
 public:
  GermanRanges();

  std::string ExpandRanges(const std::string& text) const override;

 private:
  IcuRegex range_days_re_;
  IcuRegex range_months_re_;
  IcuRegex range_number_re_;
  IcuRegex range_ordinal_re_;
  IcuRegex range_letters_re_;
  IcuRegex negative_number_re_;
  IcuRegex hyphened_number_re_;

  IcuRegex score_re_;

  std::unordered_map<std::string, std::string> day_expand_;

  icu::UnicodeString ExpandRangeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandNegativeNumberMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandScoreMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const;
};

}

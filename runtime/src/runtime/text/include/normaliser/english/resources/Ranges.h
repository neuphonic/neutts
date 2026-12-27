#pragma once

#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::english {

class EnglishRanges : public normaliser::Ranges {
 public:
  EnglishRanges();

  std::string ExpandRanges(const std::string& text) const override;

 private:
  IcuRegex score_re_;
  IcuRegex range_number_re_;
  IcuRegex range_ordinal_re_;
  IcuRegex range_letters_re_;
  IcuRegex range_days_re_;
  IcuRegex range_months_re_;
  IcuRegex negative_number_re_;
  IcuRegex hyphened_number_re_;

  icu::UnicodeString ExpandRangeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandScoreMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandNegativeNumberMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const;
};

}

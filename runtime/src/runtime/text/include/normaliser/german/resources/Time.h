#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::german {

class GermanTime : public normaliser::Time {
 public:
  GermanTime();

  std::string Normalise(const std::string& text) const override;

 private:

  IcuRegex time_re_;

  IcuRegex time_no_time_phrase_re_;

  IcuRegex time_no_minutes_re_;

  icu::UnicodeString ExpandTimeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const;
};

}

#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::portuguese {

class PortugueseTime : public normaliser::Time {
 public:
  PortugueseTime();

  std::string Normalise(const std::string& text) const override;

 private:

  IcuRegex time_hhmm_re_;

  IcuRegex time_re_;

  IcuRegex time_no_time_phrase_re_;

  IcuRegex time_no_minutes_re_;

  std::string ExpandTimeNatural(int hour, int minute, bool hasMarker) const;

  icu::UnicodeString ExpandHhmmMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const;
};

}

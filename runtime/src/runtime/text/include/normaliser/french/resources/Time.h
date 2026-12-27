#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::french {

class FrenchTime : public normaliser::Time {
 public:
  FrenchTime();

  std::string Normalise(const std::string& text) const override;

 private:

  IcuRegex time_re_;

  IcuRegex time_no_time_phrase_re_;

  IcuRegex time_no_minutes_re_;

  static std::string HourWord(int hour_int);
  static std::string Heures(int hour_int);
  static std::string ExpandTimeNatural(int hour_int, int minute_int);

  icu::UnicodeString ExpandTimeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const;
};

}

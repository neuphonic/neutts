#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/english/resources/Utils.h"

namespace normaliser::english {

class EnglishTime : public normaliser::Time {
 public:

  explicit EnglishTime(const std::string& locale = "en-US");

  std::string Normalise(const std::string& text) const override;
  icu::UnicodeString Normalise(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandTimeRanges(const icu::UnicodeString& text) const;

 private:
  EnglishUtils utils_;
  bool clock12_ = true;

  IcuRegex time_range_re_;
  IcuRegex midnight_re_;
  IcuRegex time_with_seconds_re_;
  IcuRegex time_re_;
  IcuRegex time_no_time_phrase_re_;
  IcuRegex time_no_minutes_re_;

  std::string ExpandMinutes(int mins) const;
  std::string Clock24(int hour, int minute) const;
  static const char* TimePhrase(const icu::UnicodeString& raw);

  icu::UnicodeString ExpandTimeRangeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandWithSecondsMatch(icu::RegexMatcher& m) const;
};

}

#include "normaliser/german/resources/Time.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/german/resources/Utils.h"

namespace normaliser::german {

namespace {

int64_t PyInt(const icu::UnicodeString& s) { return std::stoll(py::IntDigits(s)); }
}

GermanTime::GermanTime()
    : time_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})[ ]{0,}(Uhr|uhr)(\\b|\\.|,)")),
      time_no_time_phrase_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})(\\b|\\.|,|$)")),
      time_no_minutes_re_(py::CompileRegex(u"([0-9]{1,2})[ ]{0,}(Uhr|uhr)(\\b|\\.|,)")) {}

icu::UnicodeString GermanTime::ExpandTimeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int64_t hour = PyInt(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString minuteStr = m.group(2, s2);

  std::string hourWord = GermanExpandNumberWord(hour);

  std::string timePhrase = "Uhr";

  if (minuteStr == u"00") {
    return FromUtf8(hourWord + " " + timePhrase);
  }
  int64_t minute = PyInt(minuteStr);
  std::string minuteWord = GermanExpandNumberWord(minute);
  return FromUtf8(hourWord + " " + timePhrase + " " + minuteWord);
}

icu::UnicodeString GermanTime::ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int64_t hour = PyInt(m.group(1, status));
  std::string hourWord = GermanExpandNumberWord(hour);
  return FromUtf8(hourWord + " Uhr");
}

icu::UnicodeString GermanTime::ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int64_t hour = PyInt(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString minuteStr = m.group(2, s2);

  std::string hourWord = GermanExpandNumberWord(hour);
  if (minuteStr == u"00") return FromUtf8(hourWord + " Uhr");
  int64_t minute = PyInt(minuteStr);
  std::string minuteWord = GermanExpandNumberWord(minute);
  return FromUtf8(hourWord + " Uhr " + minuteWord);
}

std::string GermanTime::Normalise(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = time_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeMatch(m); });
  t = time_no_minutes_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeNoMinutesMatch(m); });
  t = time_no_time_phrase_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandTimeNoTimePhraseMatch(m); });
  return ToUtf8(t);
}

}

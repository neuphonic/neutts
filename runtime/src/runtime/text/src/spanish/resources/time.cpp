#include "normaliser/spanish/resources/Time.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/spanish/resources/Utils.h"

namespace normaliser::spanish {

namespace {

std::string HourWords(int hour) {
  std::string w = SpanishNumberToWords(hour);
  if (w.size() >= 3 && w.compare(w.size() - 3, 3, "uno") == 0) w.replace(w.size() - 3, 3, "una");
  return w;
}
}

SpanishTime::SpanishTime()

    : time_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})[ ]{0,1}[hH]\\b[.,]?")),
      time_no_time_phrase_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})(\\b|\\.|,|$)")),
      time_no_minutes_re_(py::CompileRegex(u"([0-9]{1,2})[ ]{0,1}[hH]\\b[.,]?")) {}

std::string SpanishTime::ExpandTimeNatural(int hour, int minute, bool hasMarker) const {
  std::string hourWord = HourWords(hour);

  if (minute == 0) {
    return hasMarker ? (hourWord + " horas") : hourWord;
  }

  if (hour == 0 || (hour >= 13 && hour <= 23)) {
    return hourWord + (hasMarker ? " horas " : " ") + SpanishNumberToWords(minute);
  }
  if (minute == 15) {
    return hourWord + " y cuarto";
  }
  if (minute == 30) {
    return hourWord + " y media";
  }
  if (minute == 45) {
    int nextHour = (hour + 1) % 24;
    std::string nextWord = HourWords(nextHour);
    return nextWord + " menos cuarto";
  }
  std::string minWord = SpanishNumberToWords(minute);
  if (hasMarker) return hourWord + " horas " + minWord;
  return hourWord + " y " + minWord;
}

icu::UnicodeString SpanishTime::ExpandTimeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, status)));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = std::stoi(ToUtf8(m.group(2, s2)));
  return FromUtf8(ExpandTimeNatural(hour, minute,  true));
}

icu::UnicodeString SpanishTime::ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, status)));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = std::stoi(ToUtf8(m.group(2, s2)));
  return FromUtf8(ExpandTimeNatural(hour, minute,  false));
}

icu::UnicodeString SpanishTime::ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, status)));
  return FromUtf8(HourWords(hour) + " horas");
}

std::string SpanishTime::Normalise(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  static const IcuRegex hourRange = py::CompileRegex(u"(?<![\\d:.,])([0-9]{1,2})\\s?[hH]?\\s?[-–]\\s?([0-9]{1,2})\\s?[hH]\\b\\.?");
  t = hourRange.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    UErrorCode s = U_ZERO_ERROR;
    return FromUtf8(HourWords(std::stoi(ToUtf8(m.group(1, s)))) + " a " + HourWords(std::stoi(ToUtf8(m.group(2, s)))) + " horas");
  });
  t = time_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeMatch(m); });
  t = time_no_minutes_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeNoMinutesMatch(m); });
  t = time_no_time_phrase_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandTimeNoTimePhraseMatch(m); });
  return ToUtf8(t);
}

}

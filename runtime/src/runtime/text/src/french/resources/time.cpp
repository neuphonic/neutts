#include "normaliser/french/resources/Time.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/french/resources/Utils.h"

namespace normaliser::french {

namespace {

int PyInt(const icu::UnicodeString& s) { return std::stoi(py::IntDigits(s)); }
}

FrenchTime::FrenchTime()

    : time_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})[ ]{0,1}[hH]\\b")),
      time_no_time_phrase_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})(?=\\b|\\.|,|$)")),
      time_no_minutes_re_(py::CompileRegex(u"([0-9]{1,2})\\s*[hH](?:\\s?([0-9]{2}))?\\b")) {}

std::string FrenchTime::HourWord(int hour_int) {
  std::string w = FrenchNumberToWords(hour_int);
  if (w.size() >= 2 && w.compare(w.size() - 2, 2, "un") == 0) w += "e";
  return w;
}

std::string FrenchTime::Heures(int hour_int) { return hour_int <= 1 ? "heure" : "heures"; }

std::string FrenchTime::ExpandTimeNatural(int hour_int, int minute_int) {
  std::string hourWord = HourWord(hour_int);
  std::string heures = Heures(hour_int);

  if (minute_int == 0) return hourWord + " " + heures;

  if (hour_int == 0 || (hour_int >= 13 && hour_int <= 23)) return hourWord + " " + heures + " " + FrenchNumberToWords(minute_int);
  if (minute_int == 15) return hourWord + " " + heures + " et quart";
  if (minute_int == 30) return hourWord + " " + heures + " et demie";
  if (minute_int == 45) {
    int nextHour = (hour_int + 1) % 24;
    std::string nextWord = HourWord(nextHour);
    std::string nextHeures = Heures(nextHour);
    return nextWord + " " + nextHeures + " moins le quart";
  }
  std::string minWord = FrenchNumberToWords(minute_int);
  return hourWord + " " + heures + " " + minWord;
}

icu::UnicodeString FrenchTime::ExpandTimeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int hour = PyInt(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = PyInt(m.group(2, s2));
  return FromUtf8(ExpandTimeNatural(hour, minute));
}

icu::UnicodeString FrenchTime::ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int hour = PyInt(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = PyInt(m.group(2, s2));
  return FromUtf8(ExpandTimeNatural(hour, minute));
}

icu::UnicodeString FrenchTime::ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  int hour = PyInt(m.group(1, status));
  std::string hourWord = HourWord(hour);
  std::string heures = Heures(hour);

  UErrorCode s2 = U_ZERO_ERROR;
  int32_t g2Start = m.start(2, s2);
  if (U_SUCCESS(s2) && g2Start >= 0) {
    UErrorCode s3 = U_ZERO_ERROR;
    std::string g2 = ToUtf8(m.group(2, s3));

    if (!g2.empty() && g2[0] == '0' && g2.size() > 1) {
      return FromUtf8(hourWord + " " + heures + (g2 == "00" ? "" : " " + g2.substr(1, 1)));
    }
    return FromUtf8(hourWord + " " + heures + " " + g2);
  }
  return FromUtf8(hourWord + " " + heures);
}

std::string FrenchTime::Normalise(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = time_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeMatch(m); });
  t = time_no_minutes_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeNoMinutesMatch(m); });
  t = time_no_time_phrase_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandTimeNoTimePhraseMatch(m); });
  return ToUtf8(t);
}

}

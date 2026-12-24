#include "normaliser/english/resources/Time.h"

#include "EnglishTables.h"
#include "normaliser/base/PyUnicode.h"

namespace normaliser::english {

namespace {

constexpr char16_t kAmPm[] = u"A\\.M\\.|P\\.M\\.|am|pm|a\\.m\\.|p\\.m\\.|AM|PM";

icu::UnicodeString Group(icu::RegexMatcher& m, int g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(g, status);
}

int ToInt(const icu::UnicodeString& s) { return std::stoi(py::IntDigits(s)); }

bool IsGb(const std::string& locale) {
  icu::UnicodeString l = py::Lower(FromUtf8(locale));
  l.findAndReplace(u"_", u"-");
  return l == u"en-gb";
}

}

EnglishTime::EnglishTime(const std::string& locale)
    : clock12_(!IsGb(locale)),
      time_range_re_(tables::Compile(tables::kTimeRangeRe)),
      midnight_re_(py::CompileRegex(u"\\b00:00\\b")),
      time_with_seconds_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2}):([0-9]{2})\\b")),
      time_re_(py::CompileRegex(icu::UnicodeString(u"([0-9]{1,2}):([0-9]{2})[ ]{0,}(") + kAmPm +
                                icu::UnicodeString(u")(\\b|\\.|,|$)"))),
      time_no_time_phrase_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})(\\b|\\.|,|$)")),
      time_no_minutes_re_(py::CompileRegex(icu::UnicodeString(u"([0-9]{1,2})[ ]{0,}(") + kAmPm +
                                           icu::UnicodeString(u")(\\b|\\.|,|$)"))) {}

const char* EnglishTime::TimePhrase(const icu::UnicodeString& raw) {

  if (raw == u"A.M." || raw == u"a.m." || raw == u"am" || raw == u"AM") return "A M";
  if (raw == u"P.M." || raw == u"p.m." || raw == u"pm" || raw == u"PM") return "P M";
  return "";
}

std::string EnglishTime::ExpandMinutes(int mins) const {
  if (mins == 0) return "";
  if (mins < 10) return "oh " + utils_.ExpandNumber(std::to_string(mins));
  return utils_.ExpandNumber(std::to_string(mins));
}

std::string EnglishTime::Clock24(int hour, int minute) const {
  int h12 = hour % 12 == 0 ? 12 : hour % 12;
  std::string min = ExpandMinutes(minute);
  std::string words = utils_.ExpandNumber(std::to_string(h12)) + (min.empty() ? "" : " " + min);
  return words + (hour < 12 ? " A M" : " P M");
}

icu::UnicodeString EnglishTime::ExpandTimeRangeMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString h1 = Group(m, 1), m1 = Group(m, 2), p1 = Group(m, 3);
  icu::UnicodeString h2 = Group(m, 4), m2 = Group(m, 5), p2 = Group(m, 6);

  if (!((!m1.isEmpty() || !p1.isEmpty()) && (!m2.isEmpty() || !p2.isEmpty()))) {
    UErrorCode s = U_ZERO_ERROR;
    return m.group(s);
  }
  int ih1 = ToInt(h1), ih2 = ToInt(h2);
  if (ih1 > 23 || ih2 > 23) {
    UErrorCode s = U_ZERO_ERROR;
    return m.group(s);
  }
  if (clock12_ && !m1.isEmpty() && !m2.isEmpty() &&
      (ih1 >= 13 || ih2 >= 13 || (h1[0] == u'0' && h2[0] == u'0'))) {
    return FromUtf8(Clock24(ih1, ToInt(m1)) + " to " + Clock24(ih2, ToInt(m2)));
  }

  const auto undotted = [](icu::UnicodeString p) {
    p.findAndReplace(u".", u"");
    return p;
  };
  icu::UnicodeString out = h1;
  if (!m1.isEmpty()) out += icu::UnicodeString(u":") + m1;
  out += undotted(p1);
  out += u" to ";
  out += h2;
  if (!m2.isEmpty()) out += icu::UnicodeString(u":") + m2;
  out += undotted(p2);
  return out;
}

icu::UnicodeString EnglishTime::ExpandTimeMatch(icu::RegexMatcher& m) const {
  int hour = ToInt(Group(m, 1));
  std::string minute = ExpandMinutes(ToInt(Group(m, 2)));
  std::string timePhrase = TimePhrase(Group(m, 3));
  std::string hourWord = utils_.ExpandNumber(std::to_string(hour));
  if (!timePhrase.empty() && !minute.empty()) return FromUtf8(hourWord + " " + minute + " " + timePhrase);
  if (!timePhrase.empty()) return FromUtf8(hourWord + " " + timePhrase);
  if (!minute.empty()) return FromUtf8(hourWord + " " + minute);
  return FromUtf8(hourWord);
}

icu::UnicodeString EnglishTime::ExpandTimeNoMinutesMatch(icu::RegexMatcher& m) const {
  std::string hourWord = utils_.ExpandNumber(std::to_string(ToInt(Group(m, 1))));
  return FromUtf8(hourWord + " " + TimePhrase(Group(m, 2)));
}

icu::UnicodeString EnglishTime::ExpandTimeNoTimePhraseMatch(icu::RegexMatcher& m) const {
  int hour = ToInt(Group(m, 1));
  icu::UnicodeString tail = Group(m, 3);
  if (clock12_ && hour >= 13 && hour <= 23) {
    return FromUtf8(Clock24(hour, ToInt(Group(m, 2)))) + tail;
  }
  std::string hourWord = utils_.ExpandNumber(std::to_string(hour));
  std::string minute = ExpandMinutes(ToInt(Group(m, 2)));
  return FromUtf8(minute.empty() ? hourWord : hourWord + " " + minute) + tail;
}

icu::UnicodeString EnglishTime::ExpandWithSecondsMatch(icu::RegexMatcher& m) const {
  std::string hourWord = utils_.ExpandNumber(std::to_string(ToInt(Group(m, 1))));
  std::string minute = ExpandMinutes(ToInt(Group(m, 2)));
  std::string secsWord = utils_.ExpandNumber(std::to_string(ToInt(Group(m, 3))));
  if (!minute.empty()) return FromUtf8(hourWord + " " + minute + " and " + secsWord + " seconds");
  return FromUtf8(hourWord + " and " + secsWord + " seconds");
}

icu::UnicodeString EnglishTime::ExpandTimeRanges(const icu::UnicodeString& text) const {

  static const IcuRegex verse = py::CompileRegex(
      u"\\b((?:[1-3] )?(?:Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|Samuel|Kings|Chronicles"
      u"|Ezra|Nehemiah|Esther|Job|Psalms?|Proverbs|Ecclesiastes|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea"
      u"|Joel|Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi|Matthew|Mark|Luke|John"
      u"|Acts|Romans|Corinthians|Galatians|Ephesians|Philippians|Colossians|Thessalonians|Timothy|Titus|Philemon"
      u"|Hebrews|James|Peter|Jude|Revelations?))\\s+(\\d{1,3}):(\\d{1,3})(?:\\s*[-–]\\s*(\\d{1,3}))?(?![\\d:])");
  const icu::UnicodeString t = verse.ReplaceAllFn(text, [this](icu::RegexMatcher& m) {
    const auto words = [this](const icu::UnicodeString& d) { return FromUtf8(utils_.ExpandNumber(py::IntDigits(d))); };
    icu::UnicodeString out = Group(m, 1) + u" " + words(Group(m, 2)) + u" " + words(Group(m, 3));
    UErrorCode status = U_ZERO_ERROR;
    if (m.start(4, status) >= 0) out += u" to " + words(Group(m, 4));
    return out;
  });
  return time_range_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeRangeMatch(m); });
}

icu::UnicodeString EnglishTime::Normalise(const icu::UnicodeString& text) const {
  icu::UnicodeString t = ExpandTimeRanges(text);
  t = midnight_re_.ReplaceAll(t, u"midnight");
  t = time_with_seconds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandWithSecondsMatch(m); });
  t = time_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeMatch(m); });
  t = time_no_minutes_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeNoMinutesMatch(m); });
  t = time_no_time_phrase_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeNoTimePhraseMatch(m); });
  return t;
}

std::string EnglishTime::Normalise(const std::string& text) const {
  return ToUtf8(Normalise(FromUtf8(text)));
}

}

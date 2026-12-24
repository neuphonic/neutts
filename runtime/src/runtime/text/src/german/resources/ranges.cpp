#include "normaliser/german/resources/Ranges.h"

#include <algorithm>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::german {

namespace {

icu::UnicodeString BuildAlternation(const std::vector<std::string>& itemsUtf8) {
  std::vector<icu::UnicodeString> items;
  for (const auto& s : itemsUtf8) items.push_back(FromUtf8(s));
  std::stable_sort(items.begin(), items.end(), [](const icu::UnicodeString& a, const icu::UnicodeString& b) {
    return a.countChar32() > b.countChar32();
  });
  icu::UnicodeString out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += u"|";
    out += items[i];
  }
  return out;
}

const std::vector<std::string>& MonthsInOrder() {
  static const std::vector<std::string> v = {
      "Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez",
      "jan", "feb", "mär", "apr", "mai", "jun", "jul", "aug", "sep", "okt", "nov", "dez",
      "Jan.", "Feb.", "Mär.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.", "Okt.", "Nov.", "Dez.",
      "jan.", "feb.", "mär.", "apr.", "jun.", "jul.", "aug.", "sep.", "okt.", "nov.", "dez.",
      "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
      "Oktober", "November", "Dezember",
      "januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september",
      "oktober", "november", "dezember",
  };
  return v;
}

const std::vector<std::string>& DaysInOrder() {
  static const std::vector<std::string> v = {
      "Mo", "Di", "Mi", "Do", "Fr", "Sa", "So",
      "mo", "di", "mi", "do", "fr", "sa", "so",
      "Mo.", "Di.", "Mi.", "Do.", "Fr.", "Sa.", "So.",
      "mo.", "di.", "mi.", "do.", "fr.", "sa.", "so.",
      "Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag",
      "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag",
  };
  return v;
}

icu::UnicodeString SpaceCodeHyphens(const icu::UnicodeString& text) {
  static const IcuRegex code = py::CompileRegex(u"(?<![\\p{L}\\p{N}\\-\\–])[\\p{Lu}\\p{N}]+(?:[\\-\\–][\\p{Lu}\\p{N}]+)+(?![\\p{L}\\p{N}\\-\\–])");
  static const IcuRegex twoNumbers = py::CompileRegex(u"^[0-9]+[\\-\\–][0-9]+$");
  static const IcuRegex digit = py::CompileRegex(u"[0-9]");
  static const IcuRegex hyphen = py::CompileRegex(u"[\\-\\–]");
  return code.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString tok = m.group(status);
    if (!twoNumbers.FindAll(tok).empty() || digit.FindAll(tok).empty()) return tok;

    static const IcuRegex digitLetter = py::CompileRegex(u"(?<=[0-9])(?=\\p{Lu})");
    return digitLetter.ReplaceAll(hyphen.ReplaceAll(tok, u", "), u", ");
  });
}

}

GermanRanges::GermanRanges()

    : range_days_re_(py::CompileRegex(u"(?!)")),
      range_months_re_(py::CompileRegex(u"(?!)")),

      range_number_re_(py::CompileRegex(u"(?<![\\-\\–\\—\\p{L}\\p{N}])([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)(?![\\-\\–\\—][\\p{L}\\p{N}])")),
      range_ordinal_re_(py::CompileRegex(u"([0-9]+(st|nd|rd|th))[ ]*[\\-\\–\\—][ ]*([0-9]+(st|nd|rd|th))")),
      range_letters_re_(py::CompileRegex(u"(?<![a-zA-Z])([A-Z]+)[ ]*[\\-\\–\\—][ ]*([A-Z]+)(?![a-z])")),
      negative_number_re_(py::CompileRegex(u"((?:^|[ ]))[\\-\\–\\—][ ]*([0-9]+)")),
      hyphened_number_re_(py::CompileRegex(u"([A-Za-z]+)[\\-\\–\\—][ ]*([0-9]+)")),

      score_re_(py::CompileRegex(u"(?<![\\-\\–\\—\\p{L}\\p{N}])([0-9]{1,2})[ ]*[\\-\\–\\—][ ]*([0-9]{1,2})(?=[.!])")) {
  day_expand_ = {
      {"Mo", "Montag"}, {"Di", "Dienstag"}, {"Mi", "Mittwoch"}, {"Do", "Donnerstag"},
      {"Fr", "Freitag"}, {"Sa", "Samstag"}, {"So", "Sonntag"},
  };
  icu::UnicodeString daysAlt = BuildAlternation(DaysInOrder());
  icu::UnicodeString monthsAlt = BuildAlternation(MonthsInOrder());
  range_days_re_ = py::CompileRegex(icu::UnicodeString(u"(") + daysAlt + u")[ ]*[\\-\\–\\—][ ]*(" + daysAlt + u")");
  range_months_re_ = py::CompileRegex(icu::UnicodeString(u"(") + monthsAlt + u")[ ]*[\\-\\–\\—][ ]*(" + monthsAlt + u")");
}

icu::UnicodeString GermanRanges::ExpandRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string a = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string b = ToUtf8(m.group(2, s2));

  auto resolve = [this](const std::string& s) -> std::string {
    auto it = day_expand_.find(s);
    return (it != day_expand_.end()) ? it->second : s;
  };
  return FromUtf8(resolve(a) + " bis " + resolve(b));
}

icu::UnicodeString GermanRanges::ExpandNegativeNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString leading = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return leading + u"minus " + number;
}

icu::UnicodeString GermanRanges::ExpandScoreMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString a = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString b = m.group(2, s2);
  return a + u" zu " + b;
}

icu::UnicodeString GermanRanges::ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString start = m.group(1, status);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString end = m.group(3, s3);
  return start + u" to " + end;
}

icu::UnicodeString GermanRanges::ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return text + u" " + number;
}

std::string GermanRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = SpaceCodeHyphens(FromUtf8(text));

  t = score_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandScoreMatch(m); });
  t = range_days_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_months_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_letters_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_ordinal_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandOrdinalRangeMatch(m); });
  t = range_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = negative_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandNegativeNumberMatch(m); });
  t = hyphened_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandHyphenedNumberMatch(m); });
  return ToUtf8(t);
}

}

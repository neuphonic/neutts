#include "normaliser/german/resources/Date.h"

#include <stdexcept>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/german/resources/Utils.h"

namespace normaliser::german {

namespace {

const icu::UnicodeString& MonthsPattern() {
  static const icu::UnicodeString pattern =
      u"Jan|Feb|Mär|Apr|Mai|Jun|Jul|Aug|Sep|Sept|Okt|Nov|Dez|"
      u"jan|feb|mär|apr|mai|jun|jul|aug|sep|sept|okt|nov|dez|"
      u"Jan\\.|Feb\\.|Mär\\.|Apr\\.|Jun\\.|Jul\\.|Aug\\.|Sep\\.|Okt\\.|Nov\\.|Dez\\.|"
      u"jan\\.|feb\\.|mär\\.|apr\\.|jun\\.|jul\\.|aug\\.|sep\\.|okt\\.|nov\\.|dez\\.|"
      u"Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|"
      u"januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember";
  return pattern;
}

icu::UnicodeString NamedGroup(icu::RegexMatcher& m, const char16_t* name) {
  UErrorCode status = U_ZERO_ERROR;
  int32_t g = m.pattern().groupNumberFromName(icu::UnicodeString(name), status);
  UErrorCode s2 = U_ZERO_ERROR;
  return m.group(g, s2);
}

int64_t PyInt(const icu::UnicodeString& s) { return std::stoll(py::IntDigits(s)); }

icu::UnicodeString RStripDots(const icu::UnicodeString& s) {
  int32_t end = s.length();
  while (end > 0 && s.charAt(end - 1) == u'.') --end;
  return icu::UnicodeString(s, 0, end);
}

}

GermanDate::GermanDate()
    : day_month_re_(py::CompileRegex(icu::UnicodeString(u"(?P<day>[0-9]{1,2}) (?P<month>") +
                                     MonthsPattern() + u")(\\b|\\.|,|$)")),
      month_day_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<month>") + MonthsPattern() +
                                     u") (?P<day>[0-9]{1,2})(?!\\d)")),
      month_day_year_re_(py::CompileRegex(
          icu::UnicodeString(u"\\b(?P<month>") + MonthsPattern() +
          u") (?P<day>[0-9]{1,2})(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2}|[0-9]{0})")),
      day_month_year_re_(py::CompileRegex(
          icu::UnicodeString(u"\\b(?P<day>[0-9]{1,2}) (?P<month>") + MonthsPattern() +
          u")(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2}|[0-9]{0})")),
      year_month_day_re_(py::CompileRegex(
          icu::UnicodeString(u"\\b(?P<year>[0-9]{1,4})(?:[\\s\\-\\/])(?P<month>") + MonthsPattern() +
          u")(?:[\\s\\-\\/])(?P<day>[0-9]{1,2})")),
      year_month_day_numerical_re_(py::CompileRegex(

          u"\\b(?P<year>[0-9]{4})[\\.\\-\\/](?P<month>0?[1-9]|1[0-2])[\\.\\-\\/](?P<day>0?[1-9]|[12][0-9]|3[01])(?![0-9])")),
      day_month_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<day>[0-9]{1,2})[\\.\\-\\/]"
          u"(?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))"
          u"[\\.\\-\\/](?P<year>[0-9]{4}|[0-9]{2})")),
      month_day_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))"
          u"[\\/](?P<day>[0-9]{1,2})[\\/](?P<year>[0-9]{4}|[0-9]{2}|[0-9]{0})")) {
  month_number_dict_ = {
      {"1", "Januar"}, {"01", "Januar"}, {"2", "Februar"}, {"02", "Februar"},
      {"3", "März"}, {"03", "März"}, {"4", "April"}, {"04", "April"},
      {"5", "Mai"}, {"05", "Mai"}, {"6", "Juni"}, {"06", "Juni"},
      {"7", "Juli"}, {"07", "Juli"}, {"8", "August"}, {"08", "August"},
      {"9", "September"}, {"09", "September"}, {"10", "Oktober"}, {"11", "November"},
      {"12", "Dezember"},
  };

  month_dict_ = {
      {"jan", "Januar"}, {"jan.", "Januar"}, {"feb", "Februar"}, {"feb.", "Februar"},
      {"mär", "März"}, {"mär.", "März"}, {"märz", "März"}, {"apr", "April"}, {"apr.", "April"},
      {"mai", "Mai"}, {"jun", "Juni"}, {"jun.", "Juni"}, {"jul", "Juli"}, {"jul.", "Juli"},
      {"aug", "August"}, {"aug.", "August"}, {"sep", "September"}, {"sep.", "September"},
      {"sept", "September"}, {"sept.", "September"}, {"okt", "Oktober"}, {"okt.", "Oktober"},
      {"nov", "November"}, {"nov.", "November"}, {"dez", "Dezember"}, {"dez.", "Dezember"},
      {"januar", "Januar"}, {"februar", "Februar"}, {"april", "April"}, {"juni", "Juni"},
      {"juli", "Juli"}, {"august", "August"}, {"september", "September"}, {"oktober", "Oktober"},
      {"november", "November"}, {"dezember", "Dezember"},
  };
}

std::string GermanDate::DayToWord(int64_t dayInt) const {

  return GermanHandRolledOrdinal(dayInt);
}

icu::UnicodeString GermanDate::MonthToWord(const icu::UnicodeString& month) const {

  auto it = month_number_dict_.find(ToUtf8(month));
  if (it != month_number_dict_.end()) return FromUtf8(it->second);

  std::string key = ToUtf8(RStripDots(py::Lower(month)));
  for (const auto& [abbr, full] : month_dict_) {
    if (abbr == key) return FromUtf8(full);
  }
  return month;
}

icu::UnicodeString GermanDate::MonthDictLookup(const icu::UnicodeString& month) const {
  std::string key = ToUtf8(RStripDots(py::Lower(month)));
  for (const auto& [abbr, full] : month_dict_) {
    if (abbr == key) return FromUtf8(full);
  }
  throw std::out_of_range("month_dict KeyError");
}

std::string GermanDate::YearToWords(const icu::UnicodeString& year) const {

  if (year.isEmpty()) return "";
  return GermanExpandNumberWord(PyInt(year));
}

icu::UnicodeString GermanDate::ExpandDateMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString day = NamedGroup(m, u"day");
  icu::UnicodeString month = NamedGroup(m, u"month");
  icu::UnicodeString year = NamedGroup(m, u"year");
  std::string yearWord = YearToWords(year);
  icu::UnicodeString monthWord = MonthToWord(month);
  std::string dayWord = DayToWord(PyInt(day)) + (GermanOrdinalTakesN(m) ? "n" : "");

  return FromUtf8(dayWord) + u" " + monthWord + u" " + FromUtf8(yearWord);
}

icu::UnicodeString GermanDate::ExpandDayMonthTextMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString month = MonthDictLookup(NamedGroup(m, u"month"));
  std::string day = DayToWord(PyInt(NamedGroup(m, u"day"))) + (GermanOrdinalTakesN(m) ? "n" : "");
  return FromUtf8(day) + u" " + month;
}

std::string GermanDate::ExpandDate(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  static const IcuRegex day_month_numerical = py::CompileRegex(
      u"(?<![a-zA-ZäöüÄÖÜß])(am|vom|zum|bis|dem|den|der|ab|seit) ([0-9]{1,2}\\.) ?(0?[1-9]|1[0-2])\\.(?![0-9])", py::kIgnoreCase);
  t = day_month_numerical.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    return m.group(1, status) + u" " + m.group(2, status) + u" " + MonthToWord(m.group(3, status));
  });

  static const IcuRegex day_month_padded = py::CompileRegex(u"(?<![\\w.,])(0[1-9]|[12][0-9]|3[01])\\.(0[1-9]|1[0-2])\\.(?![0-9])");
  t = day_month_padded.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    return m.group(1, status) + u". " + MonthToWord(m.group(2, status));
  });

  auto expand = [this](icu::RegexMatcher& m) { return ExpandDateMatch(m); };
  t = month_day_year_re_.ReplaceAllFn(t, expand);
  t = day_month_year_re_.ReplaceAllFn(t, expand);
  t = year_month_day_re_.ReplaceAllFn(t, expand);
  t = year_month_day_numerical_re_.ReplaceAllFn(t, expand);
  t = day_month_year_numerical_re_.ReplaceAllFn(t, expand);
  t = month_day_year_numerical_re_.ReplaceAllFn(t, expand);
  return ToUtf8(t);
}

std::string GermanDate::ExpandMonth(const std::string& text) const {

  icu::UnicodeString t = FromUtf8(text);
  auto expand = [this](icu::RegexMatcher& m) { return ExpandDayMonthTextMatch(m); };
  t = day_month_re_.ReplaceAllFn(t, expand);
  t = month_day_re_.ReplaceAllFn(t, expand);
  return ToUtf8(t);
}

std::string GermanDate::ExpandDecade(const std::string& text) const { return text; }

}

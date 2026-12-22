#include "normaliser/french/resources/Date.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/french/resources/Utils.h"

namespace normaliser::french {

namespace {

const icu::UnicodeString& MonthsPattern() {
  static const icu::UnicodeString pattern =
      u"jan|fév|fev|mar|avr|mai|jun|jul|août|aou|sep|sept|oct|nov|déc|dec|"
      u"jan\\.|fév\\.|fev\\.|mar\\.|avr\\.|jun\\.|jul\\.|aou\\.|sep\\.|oct\\.|nov\\.|déc\\.|dec\\.|"
      u"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre";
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

FrenchDate::FrenchDate()
    : day_month_re_(py::CompileRegex(
          icu::UnicodeString(u"(?P<day>[0-9]{1,2}) (?P<month>") + MonthsPattern() + u")(\\b|\\.|,|$)",
          py::kIgnoreCase)),
      month_day_re_(py::CompileRegex(
          icu::UnicodeString(u"\\b(?P<month>") + MonthsPattern() + u") (?P<day>[0-9]{1,2})(?!\\d)",
          py::kIgnoreCase)),
      month_day_year_re_(py::CompileRegex(
          icu::UnicodeString(u"\\b(?P<month>") + MonthsPattern() +
              u") (?P<day>[0-9]{1,2})(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2})",
          py::kIgnoreCase)),
      day_month_year_re_(py::CompileRegex(
          icu::UnicodeString(u"\\b(?P<day>[0-9]{1,2}) (?P<month>") + MonthsPattern() +
              u")(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2})",
          py::kIgnoreCase)),
      year_month_day_numerical_re_(py::CompileRegex(

          u"\\b(?P<year>[0-9]{4})[\\.\\-\\/](?P<month>0?[1-9]|1[0-2])[\\.\\-\\/](?P<day>0?[1-9]|[12][0-9]|3[01])(?![0-9])")),

      day_month_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<day>[0-9]{1,2})[\\.\\-\\/](?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))"
          u"[\\.\\-\\/](?P<year>[0-9]{4}|[0-9]{2})")),
      month_day_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))[\\/](?P<day>[0-9]{1,2})"
          u"[\\/](?P<year>[0-9]{4}|[0-9]{2})")) {
  month_number_dict_ = {
      {"1", "janvier"}, {"01", "janvier"}, {"2", "février"}, {"02", "février"},
      {"3", "mars"}, {"03", "mars"}, {"4", "avril"}, {"04", "avril"},
      {"5", "mai"}, {"05", "mai"}, {"6", "juin"}, {"06", "juin"},
      {"7", "juillet"}, {"07", "juillet"}, {"8", "août"}, {"08", "août"},
      {"9", "septembre"}, {"09", "septembre"}, {"10", "octobre"}, {"11", "novembre"},
      {"12", "décembre"},
  };

  month_dict_ = {
      {"jan", "janvier"}, {"jan.", "janvier"}, {"fév", "février"}, {"fév.", "février"},
      {"fev", "février"}, {"fev.", "février"}, {"mar", "mars"}, {"mar.", "mars"},
      {"avr", "avril"}, {"avr.", "avril"}, {"mai", "mai"}, {"jun", "juin"},
      {"jun.", "juin"}, {"jul", "juillet"}, {"jul.", "juillet"}, {"août", "août"},
      {"aou", "août"}, {"aou.", "août"}, {"sep", "septembre"}, {"sep.", "septembre"},
      {"sept", "septembre"}, {"sept.", "septembre"}, {"oct", "octobre"}, {"oct.", "octobre"},
      {"nov", "novembre"}, {"nov.", "novembre"}, {"déc", "décembre"}, {"déc.", "décembre"},
      {"dec", "décembre"}, {"dec.", "décembre"}, {"janvier", "janvier"}, {"février", "février"},
      {"mars", "mars"}, {"avril", "avril"}, {"mai", "mai"}, {"juin", "juin"},
      {"juillet", "juillet"}, {"août", "août"}, {"septembre", "septembre"}, {"octobre", "octobre"},
      {"novembre", "novembre"}, {"décembre", "décembre"},
  };
  for (const auto& [abbr, full] : month_dict_) {
    if (abbr == full) continue;

    if (abbr == "sept" || abbr == "sept.") {

      month_abbr_res_.emplace_back(
          py::CompileRegex(u"(?<=\\d\\s)sept\\.?(?=\\s|[,;!?]|$)|(?<![a-zA-ZÀ-ÿ0-9-])sept\\.?(?=\\s+\\d{2,4}(?!\\d))",
                           py::kIgnoreCase),
          FromUtf8(full));
      continue;
    }
    month_abbr_res_.emplace_back(
        py::CompileRegex(icu::UnicodeString(u"(?<![a-zA-ZÀ-ÿ0-9-])") + py::EscapeRegex(FromUtf8(abbr)) +
                             u"\\.?(?=\\s|[,;!?]|$)",
                         py::kIgnoreCase),
        FromUtf8(full));
  }
}

std::string FrenchDate::DayToWord(int64_t day_int) const {
  if (day_int == 1) return "premier";
  return FrenchNumberToWords(day_int);
}

icu::UnicodeString FrenchDate::MonthToWord(const icu::UnicodeString& month_str) const {
  auto it = month_number_dict_.find(ToUtf8(month_str));
  if (it != month_number_dict_.end()) return FromUtf8(it->second);

  icu::UnicodeString lower = py::Lower(month_str);
  std::string key = ToUtf8(RStripDots(lower));
  for (const auto& [abbr, full] : month_dict_) {
    if (abbr == key) return FromUtf8(full);
  }
  return lower;
}

std::string FrenchDate::YearToWords(const std::string& year_str) const {
  if (year_str.empty()) return "";
  int64_t y = PyInt(FromUtf8(year_str));

  if (y >= 2000) {
    std::string start = year_str.substr(0, 1);
    std::string end = year_str.substr(year_str.size() - 2);
    return FrenchNumberToWords(PyInt(FromUtf8(start))) + " mille " + FrenchNumberToWords(PyInt(FromUtf8(end)));
  }
  if (y >= 1100) {
    return FrenchNumberToWords(y);
  }
  if (y >= 1000) {
    std::string start = year_str.substr(0, 1);
    std::string end = year_str.substr(year_str.size() - 2);
    return FrenchNumberToWords(PyInt(FromUtf8(start))) + " mille " + FrenchNumberToWords(PyInt(FromUtf8(end)));
  }
  return FrenchNumberToWords(y);
}

std::string FrenchDate::FormatDate(const std::string& day_word, const std::string& month_word,
                                    const std::string& year_word) {
  if (!year_word.empty()) return day_word + " " + month_word + " " + year_word;
  return day_word + " " + month_word;
}

icu::UnicodeString FrenchDate::ExpandDayMonthYearMatch(icu::RegexMatcher& m) const {
  int64_t day = PyInt(NamedGroup(m, u"day"));
  std::string month = ToUtf8(MonthToWord(NamedGroup(m, u"month")));
  std::string year = YearToWords(ToUtf8(NamedGroup(m, u"year")));
  return FromUtf8(FormatDate(DayToWord(day), month, year));
}

icu::UnicodeString FrenchDate::ExpandDayMonthTextMatch(icu::RegexMatcher& m) const {
  int64_t day = PyInt(NamedGroup(m, u"day"));
  icu::UnicodeString month = MonthToWord(NamedGroup(m, u"month"));
  return FromUtf8(DayToWord(day) + " ") + month;
}

std::string FrenchDate::ExpandDate(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  auto dmy = [this](icu::RegexMatcher& m) { return ExpandDayMonthYearMatch(m); };
  auto dm = [this](icu::RegexMatcher& m) { return ExpandDayMonthTextMatch(m); };
  t = month_day_year_re_.ReplaceAllFn(t, dmy);
  t = day_month_year_re_.ReplaceAllFn(t, dmy);
  t = year_month_day_numerical_re_.ReplaceAllFn(t, dmy);
  t = day_month_year_numerical_re_.ReplaceAllFn(t, dmy);
  t = month_day_year_numerical_re_.ReplaceAllFn(t, dmy);
  t = day_month_re_.ReplaceAllFn(t, dm);
  t = month_day_re_.ReplaceAllFn(t, dm);
  return ToUtf8(t);
}

std::string FrenchDate::ExpandMonth(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  for (const auto& [pattern, full] : month_abbr_res_) t = pattern.ReplaceAll(t, full);
  return ToUtf8(t);
}

std::string FrenchDate::ExpandDecade(const std::string& text) const { return text; }

}

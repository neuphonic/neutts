#include "normaliser/spanish/resources/Date.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::spanish {

namespace {

const icu::UnicodeString& MonthsPattern() {
  static const icu::UnicodeString pattern =
      u"Ene|Feb|Mar|Abr|May|Jun|Jul|Ago|Sep|Sept|Oct|Nov|Dic|"
      u"ene|feb|mar|abr|may|jun|jul|ago|sep|sept|oct|nov|dic|"
      u"Ene\\.|Feb\\.|Mar\\.|Abr\\.|Jun\\.|Jul\\.|Ago\\.|Sep\\.|Oct\\.|Nov\\.|Dic\\.|"
      u"ene\\.|feb\\.|mar\\.|abr\\.|jun\\.|jul\\.|ago\\.|sep\\.|oct\\.|nov\\.|dic\\.|"
      u"Enero|Febrero|Marzo|Abril|Mayo|Junio|Julio|Agosto|Septiembre|Octubre|Noviembre|Diciembre|"
      u"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre";
  return pattern;
}

icu::UnicodeString RStripDots(const icu::UnicodeString& s) {
  int32_t end = s.length();
  while (end > 0 && s[end - 1] == u'.') --end;
  return icu::UnicodeString(s, 0, end);
}

icu::UnicodeString Group(icu::RegexMatcher& m, const char16_t* name) {
  UErrorCode status = U_ZERO_ERROR;
  int32_t n = m.pattern().groupNumberFromName(icu::UnicodeString(name), status);
  return m.group(n, status);
}

const std::string* MonthLookup(const std::unordered_map<std::string, std::string>& dict,
                               const icu::UnicodeString& month) {
  auto it = dict.find(ToUtf8(RStripDots(py::Lower(month))));
  return it == dict.end() ? nullptr : &it->second;
}

}

SpanishDate::SpanishDate()
    : day_month_re_(py::CompileRegex(icu::UnicodeString(u"(?P<day>[0-9]{1,2})\\.? (?P<month>") +
                                     MonthsPattern() + u")(\\b|\\.|,|$)")),
      month_day_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<month>") + MonthsPattern() +
                                     u") (?P<day>[0-9]{1,2})(?!\\d)")),
      month_day_year_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<month>") + MonthsPattern() +
                                          u") (?P<day>[0-9]{1,2})(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2})")),
      day_month_year_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<day>[0-9]{1,2}) (?P<month>") +
                                          MonthsPattern() + u")(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2})")),
      day_dot_month_year_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<day>[0-9]{1,2})\\.? (?P<month>") +
                                              MonthsPattern() +
                                              u")(?:[\\s\\-\\/])(?P<year>[0-9]{4}|[0-9]{2})")),
      year_month_day_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<year>[0-9]{1,4})(?:[\\s\\-\\/])(?P<month>") +
                                          MonthsPattern() + u")(?:[\\s\\-\\/])(?P<day>[0-9]{1,2})")),
      year_month_day_numerical_re_(py::CompileRegex(

          u"\\b(?P<year>[0-9]{4})[\\.\\-\\/](?P<month>0?[1-9]|1[0-2])[\\.\\-\\/](?P<day>0?[1-9]|[12][0-9]|3[01])(?![0-9])")),

      day_month_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<day>[0-9]{1,2})[\\.\\-\\/](?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))"
          u"[\\.\\-\\/](?P<year>[0-9]{4}|[0-9]{2})")),

      month_day_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))[\\/](?P<day>[0-9]{1,2})"
          u"[\\/](?P<year>[0-9]{4}|[0-9]{2})")) {
  month_number_dict_ = {
      {"1", "enero"}, {"01", "enero"}, {"2", "febrero"}, {"02", "febrero"},
      {"3", "marzo"}, {"03", "marzo"}, {"4", "abril"}, {"04", "abril"},
      {"5", "mayo"}, {"05", "mayo"}, {"6", "junio"}, {"06", "junio"},
      {"7", "julio"}, {"07", "julio"}, {"8", "agosto"}, {"08", "agosto"},
      {"9", "septiembre"}, {"09", "septiembre"}, {"10", "octubre"},
      {"11", "noviembre"}, {"12", "diciembre"},
  };
  month_dict_ = {
      {"ene", "enero"}, {"ene.", "enero"}, {"feb", "febrero"}, {"feb.", "febrero"},
      {"mar", "marzo"}, {"mar.", "marzo"}, {"abr", "abril"}, {"abr.", "abril"},
      {"may", "mayo"}, {"may.", "mayo"}, {"jun", "junio"}, {"jun.", "junio"},
      {"jul", "julio"}, {"jul.", "julio"}, {"ago", "agosto"}, {"ago.", "agosto"},
      {"sep", "septiembre"}, {"sep.", "septiembre"}, {"sept", "septiembre"}, {"sept.", "septiembre"},
      {"oct", "octubre"}, {"oct.", "octubre"}, {"nov", "noviembre"}, {"nov.", "noviembre"},
      {"dic", "diciembre"}, {"dic.", "diciembre"},
      {"enero", "enero"}, {"febrero", "febrero"}, {"marzo", "marzo"}, {"abril", "abril"},
      {"mayo", "mayo"}, {"junio", "junio"}, {"julio", "julio"}, {"agosto", "agosto"},
      {"septiembre", "septiembre"}, {"octubre", "octubre"}, {"noviembre", "noviembre"},
      {"diciembre", "diciembre"},
  };
}

icu::UnicodeString SpanishDate::ExpandDateMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString day = Group(m, u"day");
  icu::UnicodeString month = Group(m, u"month");
  icu::UnicodeString year = Group(m, u"year");

  std::string yearWords = utils_.ExpandNumber(ToUtf8(year));

  std::string monthWord;
  auto numIt = month_number_dict_.find(ToUtf8(month));
  if (numIt != month_number_dict_.end()) {
    monthWord = numIt->second;
  } else {
    const std::string* found = MonthLookup(month_dict_, month);
    monthWord = found ? *found : ToUtf8(month);
  }

  std::string dayWords = utils_.ExpandNumber(ToUtf8(day));
  return FromUtf8(dayWords + " de " + monthWord + " de " + yearWords);
}

icu::UnicodeString SpanishDate::ExpandMonthSecondMatch(icu::RegexMatcher& m) const {
  const std::string& monthWord = *MonthLookup(month_dict_, Group(m, u"month"));
  std::string dayWords = utils_.ExpandNumber(ToUtf8(Group(m, u"day")));
  return FromUtf8(dayWords + " de " + monthWord);
}

icu::UnicodeString SpanishDate::ExpandMonthFirstMatch(icu::RegexMatcher& m) const {
  const std::string& monthWord = *MonthLookup(month_dict_, Group(m, u"month"));
  std::string dayWords = utils_.ExpandNumber(ToUtf8(Group(m, u"day")));
  return FromUtf8(dayWords + " de " + monthWord);
}

std::string SpanishDate::ExpandDate(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  auto expand = [this](icu::RegexMatcher& m) { return ExpandDateMatch(m); };
  t = month_day_year_re_.ReplaceAllFn(t, expand);
  t = day_dot_month_year_re_.ReplaceAllFn(t, expand);
  t = day_month_year_re_.ReplaceAllFn(t, expand);
  t = year_month_day_re_.ReplaceAllFn(t, expand);
  t = year_month_day_numerical_re_.ReplaceAllFn(t, expand);
  t = day_month_year_numerical_re_.ReplaceAllFn(t, expand);
  t = month_day_year_numerical_re_.ReplaceAllFn(t, expand);
  return ToUtf8(t);
}

std::string SpanishDate::ExpandMonth(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = day_month_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMonthSecondMatch(m); });
  t = month_day_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMonthFirstMatch(m); });
  return ToUtf8(t);
}

std::string SpanishDate::ExpandDecade(const std::string& text) const { return text; }

}

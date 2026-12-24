#include "normaliser/portuguese/resources/Date.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::portuguese {

namespace {

const icu::UnicodeString& MonthsPattern() {
  static const icu::UnicodeString pattern =
      u"Jan|Fev|Mar|Abr|Mai|Jun|Jul|Ago|Set|Out|Nov|Dez|"
      u"jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez|"
      u"Jan\\.|Fev\\.|Mar\\.|Abr\\.|Jun\\.|Jul\\.|Ago\\.|Set\\.|Out\\.|Nov\\.|Dez\\.|"
      u"jan\\.|fev\\.|mar\\.|abr\\.|jun\\.|jul\\.|ago\\.|set\\.|out\\.|nov\\.|dez\\.|"
      u"Janeiro|Fevereiro|Março|Abril|Maio|Junho|Julho|Agosto|Setembro|Outubro|Novembro|Dezembro|"
      u"janeiro|fevereiro|março|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro";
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

PortugueseDate::PortugueseDate()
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
      year_month_day_re_(py::CompileRegex(icu::UnicodeString(u"\\b(?P<year>[0-9]{4})(?:[\\s\\-\\/])(?P<month>") +
                                          MonthsPattern() + u")(?:[\\s\\-\\/])(?P<day>[0-9]{1,2})")),
      year_month_day_numerical_re_(py::CompileRegex(

          u"\\b(?P<year>[0-9]{4})[\\.\\-\\/](?P<month>0?[1-9]|1[0-2])[\\.\\-\\/](?P<day>0?[1-9]|[12][0-9]|3[01])(?![0-9])")),
      day_month_year_numerical_re_(py::CompileRegex(
          u"\\b(?P<day>[0-9]{1,2})[\\.\\-\\/](?P<month>(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12))"
          u"[\\.\\-\\/](?P<year>[0-9]{4}|[0-9]{2})")) {
  month_number_dict_ = {
      {"1", "janeiro"}, {"01", "janeiro"}, {"2", "fevereiro"}, {"02", "fevereiro"},
      {"3", "março"}, {"03", "março"}, {"4", "abril"}, {"04", "abril"},
      {"5", "maio"}, {"05", "maio"}, {"6", "junho"}, {"06", "junho"},
      {"7", "julho"}, {"07", "julho"}, {"8", "agosto"}, {"08", "agosto"},
      {"9", "setembro"}, {"09", "setembro"}, {"10", "outubro"},
      {"11", "novembro"}, {"12", "dezembro"},
  };
  month_dict_ = {
      {"jan", "janeiro"}, {"jan.", "janeiro"}, {"fev", "fevereiro"}, {"fev.", "fevereiro"},
      {"mar", "março"}, {"mar.", "março"}, {"abr", "abril"}, {"abr.", "abril"},
      {"mai", "maio"}, {"mai.", "maio"}, {"jun", "junho"}, {"jun.", "junho"},
      {"jul", "julho"}, {"jul.", "julho"}, {"ago", "agosto"}, {"ago.", "agosto"},
      {"set", "setembro"}, {"set.", "setembro"}, {"out", "outubro"}, {"out.", "outubro"},
      {"nov", "novembro"}, {"nov.", "novembro"}, {"dez", "dezembro"}, {"dez.", "dezembro"},
      {"janeiro", "janeiro"}, {"fevereiro", "fevereiro"}, {"março", "março"}, {"abril", "abril"},
      {"maio", "maio"}, {"junho", "junho"}, {"julho", "julho"}, {"agosto", "agosto"},
      {"setembro", "setembro"}, {"outubro", "outubro"}, {"novembro", "novembro"},
      {"dezembro", "dezembro"},
  };
}

icu::UnicodeString PortugueseDate::ExpandDateMatch(icu::RegexMatcher& m) const {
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

icu::UnicodeString PortugueseDate::ExpandMonthSecondMatch(icu::RegexMatcher& m) const {
  const std::string& monthWord = *MonthLookup(month_dict_, Group(m, u"month"));
  std::string dayWords = utils_.ExpandNumber(ToUtf8(Group(m, u"day")));
  return FromUtf8(dayWords + " de " + monthWord);
}

icu::UnicodeString PortugueseDate::ExpandMonthFirstMatch(icu::RegexMatcher& m) const {
  const std::string& monthWord = *MonthLookup(month_dict_, Group(m, u"month"));
  std::string dayWords = utils_.ExpandNumber(ToUtf8(Group(m, u"day")));
  return FromUtf8(dayWords + " de " + monthWord);
}

std::string PortugueseDate::ExpandDate(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  auto expand = [this](icu::RegexMatcher& m) { return ExpandDateMatch(m); };
  t = month_day_year_re_.ReplaceAllFn(t, expand);
  t = day_dot_month_year_re_.ReplaceAllFn(t, expand);
  t = day_month_year_re_.ReplaceAllFn(t, expand);
  t = year_month_day_re_.ReplaceAllFn(t, expand);
  t = year_month_day_numerical_re_.ReplaceAllFn(t, expand);
  t = day_month_year_numerical_re_.ReplaceAllFn(t, expand);
  return ToUtf8(t);
}

std::string PortugueseDate::ExpandMonth(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = day_month_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMonthSecondMatch(m); });
  t = month_day_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMonthFirstMatch(m); });
  return ToUtf8(t);
}

std::string PortugueseDate::ExpandDecade(const std::string& text) const { return text; }

}

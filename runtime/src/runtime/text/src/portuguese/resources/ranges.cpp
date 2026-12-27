#include "normaliser/portuguese/resources/Ranges.h"

#include <unordered_map>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::portuguese {

namespace {

std::string PyLowerUtf8(const std::string& s) { return ToUtf8(py::Lower(FromUtf8(s))); }

const std::unordered_map<std::string, std::string>& RangeExpand() {
  static const std::unordered_map<std::string, std::string> m = {
      {"seg", "segunda-feira"}, {"ter", "terça-feira"}, {"qua", "quarta-feira"},
      {"qui", "quinta-feira"}, {"sex", "sexta-feira"}, {"sáb", "sábado"}, {"dom", "domingo"},
      {"jan", "janeiro"}, {"fev", "fevereiro"}, {"mar", "março"}, {"abr", "abril"},
      {"mai", "maio"}, {"jun", "junho"}, {"jul", "julho"}, {"ago", "agosto"},
      {"set", "setembro"}, {"out", "outubro"}, {"nov", "novembro"}, {"dez", "dezembro"},
  };
  return m;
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

PortugueseRanges::PortugueseRanges()
    : ratio_re_(py::CompileRegex(u"([0-9]+)\\s*:\\s*([0-9]+)")),
      range_days_re_(py::CompileRegex(
          u"(Segunda-feira|Quarta-feira|Quinta-feira|Terça-feira|Sexta-feira|Segunda|Domingo|"
          u"segunda|domingo|Quarta|Quinta|Sábado|quarta|quinta|sábado|Terça|Sexta|terça|sexta|"
          u"seg|ter|qua|qui|sex|sáb|dom|Seg|Ter|Qua|Qui|Sex|Sáb|Dom)[ ]*[\\-\\–\\—][ ]*"
          u"(Segunda-feira|Quarta-feira|Quinta-feira|Terça-feira|Sexta-feira|Segunda|Domingo|"
          u"segunda|domingo|Quarta|Quinta|Sábado|quarta|quinta|sábado|Terça|Sexta|terça|sexta|"
          u"seg|ter|qua|qui|sex|sáb|dom|Seg|Ter|Qua|Qui|Sex|Sáb|Dom)")),
      range_months_re_(py::CompileRegex(
          u"(Fevereiro|fevereiro|Setembro|Novembro|Dezembro|setembro|novembro|dezembro|Janeiro|"
          u"Outubro|janeiro|outubro|Agosto|agosto|Março|Abril|Junho|Julho|março|abril|junho|julho|"
          u"Maio|maio|Jan|Fev|Mar|Abr|Mai|Jun|Jul|Ago|Set|Out|Nov|Dez|jan|fev|mar|abr|mai|jun|jul|"
          u"ago|set|out|nov|dez)[ ]*[\\-\\–\\—][ ]*"
          u"(Fevereiro|fevereiro|Setembro|Novembro|Dezembro|setembro|novembro|dezembro|Janeiro|"
          u"Outubro|janeiro|outubro|Agosto|agosto|Março|Abril|Junho|Julho|março|abril|junho|julho|"
          u"Maio|maio|Jan|Fev|Mar|Abr|Mai|Jun|Jul|Ago|Set|Out|Nov|Dez|jan|fev|mar|abr|mai|jun|jul|"
          u"ago|set|out|nov|dez)")),

      range_number_re_(py::CompileRegex(u"(?<![\\-\\–\\—\\p{L}\\p{N}])([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)(?![\\-\\–\\—][\\p{L}\\p{N}])")),
      range_ordinal_re_(py::CompileRegex(u"([0-9]+(st|nd|rd|th))[ ]*[\\-\\–\\—][ ]*([0-9]+(st|nd|rd|th))")),

      range_letters_re_(py::CompileRegex(u"(?<![a-zA-Z])([A-Z]+)[ ]*[\\-\\–\\—][ ]*([A-Z]+)(?![a-z])")),
      negative_number_re_(py::CompileRegex(u"((?:^|[ ]))[\\-\\–\\—][ ]*([0-9]+)")),
      hyphened_number_re_(py::CompileRegex(u"([A-Za-z]+)[\\-\\–\\—][ ]*([0-9]+)")) {}

icu::UnicodeString PortugueseRanges::ExpandRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string a = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string b = ToUtf8(m.group(2, s2));

  auto resolve = [](const std::string& s) -> std::string {
    auto it = RangeExpand().find(PyLowerUtf8(s));
    return (it != RangeExpand().end()) ? it->second : s;
  };
  return FromUtf8(resolve(a) + " a " + resolve(b));
}

icu::UnicodeString PortugueseRanges::ExpandNegativeNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString leading = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return leading + u"menos " + number;
}

icu::UnicodeString PortugueseRanges::ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString start = m.group(1, status);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString end = m.group(3, s3);
  return start + u" to " + end;
}

icu::UnicodeString PortugueseRanges::ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return text + u" " + number;
}

std::string PortugueseRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = SpaceCodeHyphens(FromUtf8(text));

  t = ratio_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString g1 = m.group(1, status);
    UErrorCode s2 = U_ZERO_ERROR;
    icu::UnicodeString g2 = m.group(2, s2);
    return g1 + u" vírgula " + g2;
  });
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

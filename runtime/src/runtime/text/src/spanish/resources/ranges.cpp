#include "normaliser/spanish/resources/Ranges.h"

#include <unordered_map>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::spanish {

namespace {

std::string PyLowerUtf8(const std::string& s) { return ToUtf8(py::Lower(FromUtf8(s))); }

const std::unordered_map<std::string, std::string>& RangeExpand() {
  static const std::unordered_map<std::string, std::string> m = {
      {"lu", "lunes"}, {"ma", "martes"}, {"mi", "miércoles"}, {"ju", "jueves"},
      {"vi", "viernes"}, {"sá", "sábado"}, {"do", "domingo"},
      {"ene", "enero"}, {"feb", "febrero"}, {"mar", "marzo"}, {"abr", "abril"},
      {"may", "mayo"}, {"jun", "junio"}, {"jul", "julio"}, {"ago", "agosto"},
      {"sep", "septiembre"}, {"oct", "octubre"}, {"nov", "noviembre"}, {"dic", "diciembre"},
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

SpanishRanges::SpanishRanges()
    : ratio_re_(py::CompileRegex(u"([0-9]+)\\s*:\\s*([0-9]+)")),
      range_days_re_(py::CompileRegex(
          u"(Miércoles|miércoles|Viernes|Domingo|viernes|domingo|Martes|Jueves|Sábado|"
          u"martes|jueves|sábado|Lunes|lunes|lun|mar|mié|jue|vie|sáb|dom|lu|ma|mi|ju|vi|"
          u"sá|do|Lu|Ma|Mi|Ju|Vi|Sá|Do)[ ]*[\\-\\–\\—][ ]*(Miércoles|miércoles|Viernes|"
          u"Domingo|viernes|domingo|Martes|Jueves|Sábado|martes|jueves|sábado|Lunes|lunes|"
          u"lun|mar|mié|jue|vie|sáb|dom|lu|ma|mi|ju|vi|sá|do|Lu|Ma|Mi|Ju|Vi|Sá|Do)")),
      range_months_re_(py::CompileRegex(
          u"(Septiembre|septiembre|Noviembre|Diciembre|noviembre|diciembre|Febrero|Octubre|"
          u"febrero|octubre|Agosto|agosto|Enero|Marzo|Abril|Junio|Julio|enero|marzo|abril|"
          u"junio|julio|Ene.|Feb.|Mar.|Abr.|Jun.|Jul.|Ago.|Sep.|Oct.|Nov.|Dic.|ene.|feb.|"
          u"mar.|abr.|jun.|jul.|ago.|sep.|oct.|nov.|dic.|Mayo|mayo|Ene|Feb|Mar|Abr|May|Jun|"
          u"Jul|Ago|Sep|Oct|Nov|Dic|ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)"
          u"[ ]*[\\-\\–\\—][ ]*"
          u"(Septiembre|septiembre|Noviembre|Diciembre|noviembre|diciembre|Febrero|Octubre|"
          u"febrero|octubre|Agosto|agosto|Enero|Marzo|Abril|Junio|Julio|enero|marzo|abril|"
          u"junio|julio|Ene.|Feb.|Mar.|Abr.|Jun.|Jul.|Ago.|Sep.|Oct.|Nov.|Dic.|ene.|feb.|"
          u"mar.|abr.|jun.|jul.|ago.|sep.|oct.|nov.|dic.|Mayo|mayo|Ene|Feb|Mar|Abr|May|Jun|"
          u"Jul|Ago|Sep|Oct|Nov|Dic|ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)")),

      range_number_re_(py::CompileRegex(u"(?<![\\-\\–\\—\\p{L}\\p{N}])([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)(?![\\-\\–\\—][\\p{L}\\p{N}])")),
      range_ordinal_re_(py::CompileRegex(u"([0-9]+(st|nd|rd|th))[ ]*[\\-\\–\\—][ ]*([0-9]+(st|nd|rd|th))")),
      range_letters_re_(py::CompileRegex(u"(?<![a-zA-Z])([A-Z]+)[ ]*[\\-\\–\\—][ ]*([A-Z]+)(?![a-z])")),
      negative_number_re_(py::CompileRegex(u"((?:^|[ ]))[\\-\\–\\—][ ]*([0-9]+)")),
      hyphened_number_re_(py::CompileRegex(u"([A-Za-z]+)[\\-\\–\\—][ ]*([0-9]+)")) {}

icu::UnicodeString SpanishRanges::ExpandRangeMatch(icu::RegexMatcher& m) const {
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

icu::UnicodeString SpanishRanges::ExpandNegativeNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString leading = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return leading + u"menos " + number;
}

icu::UnicodeString SpanishRanges::ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString start = m.group(1, status);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString end = m.group(3, s3);
  return start + u" to " + end;
}

icu::UnicodeString SpanishRanges::ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return text + u" " + number;
}

std::string SpanishRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = SpaceCodeHyphens(FromUtf8(text));

  t = ratio_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString g1 = m.group(1, status);
    UErrorCode s2 = U_ZERO_ERROR;
    icu::UnicodeString g2 = m.group(2, s2);
    return g1 + u" a " + g2;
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

#include "normaliser/spanish/resources/Book.h"

#include <algorithm>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::spanish {

SpanishBook::SpanishBook()

    : book_re_(py::CompileRegex(
          u"\\b(capítulo|capitulo|volumen|cap\\.|vol\\.|pág\\.|págs|art\\.|fig\\.|"
          u"cap|vol|pág|art|fig)(?:\\.[ ]?|[ ]+)([0-9]+|[MDCLXVI]{2,})\\b",
          py::kIgnoreCase)) {
  book_unit_dict_ = {
      {"cap", "capítulo"}, {"cap.", "capítulo"}, {"capítulo", "capítulo"}, {"capitulo", "capítulo"},
      {"vol", "volumen"}, {"vol.", "volumen"}, {"volumen", "volumen"},
      {"pág", "página"}, {"pág.", "página"}, {"págs", "páginas"},
      {"art", "artículo"}, {"art.", "artículo"},
      {"fig", "figura"}, {"fig.", "figura"},
  };
}

icu::UnicodeString SpanishBook::ExpandBookMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString unit = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString numberU = m.group(2, s2);
  std::string number = ToUtf8(numberU);

  bool isNumeric = !number.empty() &&
      std::all_of(number.begin(), number.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
  if (!isNumeric) {

    number = utils_.ConvertRomanToNumber(ToUtf8(py::Upper(numberU)));
  }
  number = utils_.ExpandDecimal(number);
  number = utils_.ExpandNumber(number);

  icu::UnicodeString keyU = py::Lower(unit);
  while (!keyU.isEmpty() && keyU[keyU.length() - 1] == u'.') keyU.truncate(keyU.length() - 1);
  std::string unitKey = ToUtf8(keyU);

  auto it = book_unit_dict_.find(unitKey);
  const std::string& unitWord = (it != book_unit_dict_.end()) ? it->second : unitKey;

  return FromUtf8(unitWord + " " + number);
}

std::string SpanishBook::ExpandBook(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = book_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBookMatch(m); });
  return ToUtf8(t);
}

}

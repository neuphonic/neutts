#include "normaliser/french/resources/Book.h"

#include <algorithm>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::french {

FrenchBook::FrenchBook()
    : book_re_(py::CompileRegex(
          u"\\b(chap|Chap|chapitre|Chapitre|vol|Vol|volume|Volume|p|P|fig|Fig|"
          u"figure|Figure|art|Art)(?:\\. ?| )([0-9]+|[MDCLXVI]+)(?=\\b)")) {

  book_unit_dict_ = {
      {"chap", "chapitre"}, {"chap.", "chapitre"}, {"chapitre", "chapitre"},
      {"vol", "volume"}, {"vol.", "volume"}, {"volume", "volume"},
      {"p", "page"}, {"p.", "page"}, {"page", "page"},
      {"fig", "figure"}, {"fig.", "figure"}, {"figure", "figure"},
      {"art", "article"}, {"art.", "article"},
  };
}

icu::UnicodeString FrenchBook::ExpandBookMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string number = ToUtf8(m.group(2, s2));

  bool isNumeric = !number.empty() &&
      std::all_of(number.begin(), number.end(), [](char c) { return c >= '0' && c <= '9'; });
  if (!isNumeric) {
    number = utils_.ConvertRomanToNumber(number);
  }
  number = utils_.ExpandDecimal(number);
  number = utils_.ExpandNumber(number);

  std::string unitLower = ToUtf8(py::Lower(FromUtf8(unit)));
  std::string unitKey = unitLower;
  while (!unitKey.empty() && unitKey.back() == '.') unitKey.pop_back();

  auto it = book_unit_dict_.find(unitKey);
  const std::string& unitWord = (it != book_unit_dict_.end()) ? it->second : unitLower;

  return FromUtf8(unitWord + " " + number);
}

std::string FrenchBook::ExpandBook(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = book_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBookMatch(m); });
  return ToUtf8(t);
}

}

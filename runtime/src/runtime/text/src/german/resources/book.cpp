#include "normaliser/german/resources/Book.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::german {

namespace {
std::string RStripDot(const std::string& s) {
  size_t end = s.size();
  while (end > 0 && s[end - 1] == '.') --end;
  return s.substr(0, end);
}
}

GermanBook::GermanBook()
    : book_re_(py::CompileRegex(
          u"\\b(Kap|kap|Kapitel|kapitel|Bd|bd|Band|band|Aufl|aufl|Auflage|auflage|"
          u"Hrsg|hrsg|Abs|abs|Art|art)(?:\\.[ ]?|[ ]+)([0-9]+|[MDCLXVI]+)\\b")) {

  book_unit_dict_ = {
      {"kap", "Kapitel"}, {"kap.", "Kapitel"}, {"kapitel", "Kapitel"},
      {"bd", "Band"}, {"bd.", "Band"}, {"band", "Band"},
      {"s", "Seite"}, {"s.", "Seite"}, {"seite", "Seite"},
      {"aufl", "Auflage"}, {"aufl.", "Auflage"}, {"auflage", "Auflage"},
      {"hrsg", "Herausgeber"}, {"hrsg.", "Herausgeber"},
      {"abs", "Absatz"}, {"abs.", "Absatz"},
      {"art", "Artikel"}, {"art.", "Artikel"},
  };
}

icu::UnicodeString GermanBook::ExpandBookMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString unitU = m.group(1, status);
  std::string unit = ToUtf8(unitU);
  UErrorCode s2 = U_ZERO_ERROR;
  std::string number = ToUtf8(m.group(2, s2));

  bool isNumeric = !number.empty();
  for (char c : number) isNumeric = isNumeric && c >= '0' && c <= '9';
  if (!isNumeric) {
    number = utils_.ConvertRomanToNumber(number);
  }
  number = utils_.ExpandDecimal(number);
  number = utils_.ExpandNumber(number);

  std::string unitLower = ToUtf8(py::Lower(unitU));
  std::string unitKey = RStripDot(unitLower);
  if (book_unit_dict_.find(unitKey) == book_unit_dict_.end()) unitKey = unitLower;
  auto it = book_unit_dict_.find(unitKey);
  const std::string& unitWord = (it != book_unit_dict_.end()) ? it->second : unit;

  return FromUtf8(unitWord + " " + number);
}

std::string GermanBook::ExpandBook(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = book_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBookMatch(m); });
  return ToUtf8(t);
}

}

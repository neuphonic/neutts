#include "normaliser/english/resources/Book.h"

#include <algorithm>
#include <cctype>

namespace normaliser::english {

EnglishBook::EnglishBook()
    : book_re_(
          u"\\b(ch|chapter|Chapter|vol|volume|Volume|pg|page|Page|ed|edition|Edition)"
          u"(?:\\.[ ]?|[ ]+)([0-9]+|[MDCLXVI]+)\\b") {
  book_unit_dict_ = {
      {"ch.", "chapter"}, {"ch", "chapter"}, {"chapter", "chapter"},
      {"vol", "volume"}, {"vol.", "volume"}, {"volume", "volume"},
      {"pg.", "page"}, {"pg", "page"}, {"page", "page"},
      {"ed", "edition"}, {"ed.", "edition"}, {"edition", "edition"},
  };
}

icu::UnicodeString EnglishBook::ExpandBookMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string number = ToUtf8(m.group(2, s2));

  bool isNumeric = !number.empty() &&
      std::all_of(number.begin(), number.end(), [](unsigned char c) { return std::isdigit(c); });
  if (!isNumeric) {
    number = utils_.ConvertRomanToNumber(number);
  }
  number = utils_.ExpandDecimal(number);
  number = utils_.ExpandNumber(number);

  std::string unitLower;
  unitLower.reserve(unit.size());
  for (char c : unit) unitLower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  const std::string& unitWord = book_unit_dict_.at(unitLower);

  return FromUtf8(unitWord + " " + number);
}

std::string EnglishBook::ExpandBook(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = book_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBookMatch(m); });
  return ToUtf8(t);
}

}

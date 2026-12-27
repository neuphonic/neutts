#include "normaliser/chinese/resources/Book.h"

#include <algorithm>
#include <cctype>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::chinese {

ChineseBook::ChineseBook()
    : book_re_(py::CompileRegex(u"\\b(p|p\\.|ch|ch\\.|vol|vol\\.)[ ]{0,1}([0-9]+|[MDCLXVI]+)\\b")),
      cn_section_re_(py::CompileRegex(u"第([0-9]+)(章|卷|页|节|部|回)")) {
  book_unit_dict_ = {
      {"p", "页"}, {"p.", "页"}, {"ch", "章"}, {"ch.", "章"}, {"vol", "卷"}, {"vol.", "卷"},
  };
}

icu::UnicodeString ChineseBook::ExpandBookMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(1, s1));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string number = ToUtf8(m.group(2, s2));

  std::string unitKey = unit;
  while (!unitKey.empty() && unitKey.back() == '.') unitKey.pop_back();

  bool isNumeric = !number.empty() &&
      std::all_of(number.begin(), number.end(), [](unsigned char c) { return std::isdigit(c); });
  if (!isNumeric) {
    number = utils_.ConvertRomanToNumber(number);
  }
  number = utils_.ExpandNumber(number);

  auto it = book_unit_dict_.find(unitKey);
  const std::string& unitWord = (it != book_unit_dict_.end()) ? it->second : unitKey;

  return FromUtf8(unitWord + number);
}

icu::UnicodeString ChineseBook::ExpandCnSectionMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString n = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString unit = m.group(2, s2);
  return icu::UnicodeString(u"第") + PyIntToChinese(n) + unit;
}

std::string ChineseBook::ExpandBook(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = cn_section_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnSectionMatch(m); });
  t = book_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBookMatch(m); });
  return ToUtf8(t);
}

}
